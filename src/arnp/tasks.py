"""Controlled binary-rule tasks with independently generated held-out examples.

The first four coordinates are a shared canonical representation. Source
nuisance coordinates occupy [-0.25, 0.25], whereas transfer nuisances occupy
[0.5, 1.0]: this is an observable, disjoint covariate shift with a fixed canonical
representation. Success measures robustness to this context shift; it does not
establish symbol remapping or representation-independent abstraction.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np
import torch
from torch import Tensor


RULES = ("bit0", "bit1", "xor", "and")
SPLITS = {"train": 0, "validation": 1, "val": 1, "test": 2,
          "transfer": 3, "support": 4, "query": 5}
INPUT_DIM = 12


@dataclass(frozen=True)
class TaskSpec:
    rule: str = "bit0"
    context: str = "source"
    delay: int = 0
    seed: int = 7
    task_cue: bool = False

    def __post_init__(self) -> None:
        if self.rule not in RULES:
            raise ValueError(f"Unknown rule {self.rule!r}; choose from {RULES}")
        if self.delay < 0:
            raise ValueError("delay must be non-negative")


def _context_key(context: str) -> int:
    return int.from_bytes(hashlib.blake2s(context.encode(), digest_size=4).digest(), "little")


def example_ids(spec: TaskSpec, n: int, split: str = "train", offset: int = 0) -> list[str]:
    """Identifiers are disjoint by seed/rule/context/split/index namespaces."""
    canonical_split = "validation" if split == "val" else split
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    if n < 0 or offset < 0:
        raise ValueError("n and offset must be non-negative")
    return [f"{spec.seed}:{spec.rule}:{spec.context}:{canonical_split}:{index}"
            for index in range(offset, offset + n)]


def _uniform_examples(spec: TaskSpec, n: int, split: str, offset: int) -> np.ndarray:
    # Independent SeedSequence namespaces avoid shifted/reused raw streams across
    # splits. Philox produces four float64 samples per counter; each 12-feature
    # row consumes exactly three counters, so slicing does not change examples.
    seed = np.random.SeedSequence([int(spec.seed) & 0xFFFFFFFF,
                                   _context_key(spec.context), SPLITS[split]])
    bit_generator = np.random.Philox(seed)
    bit_generator.advance(offset * (INPUT_DIM // 4))
    return np.random.Generator(bit_generator).random((n, INPUT_DIM))


def sample_batch(spec: TaskSpec, n: int, split: str = "train", offset: int = 0) -> tuple[Tensor, Tensor]:
    """Return CPU tensors [N, 12] and binary labels [N].

    Labels depend only on the canonical bits. The final nuisance coordinate is a
    uniform identity fingerprint with disjoint float32 values across train,
    validation, test, transfer, support and query. Reusing an offset within the
    same namespace deliberately reproduces the same examples.
    """
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    if n < 0 or offset < 0 or offset + n > (1 << 20):
        raise ValueError("Require 0 <= offset, n and offset+n <= 2**20")
    values = _uniform_examples(spec, n, split, offset)
    bits = values[:, :4] >= 0.5
    x = (values * 2.0 - 1.0).astype(np.float32)
    x[:, :4] = np.where(bits, 1.0, -1.0)
    if spec.context != "source":
        # Changed location, scale and ordering; unlike a sign/permutation alone
        # on symmetric noise, this creates a real out-of-distribution context.
        x[:, 4:11] = 0.75 - 0.25 * x[:, 4:11][:, ::-1]
    else:
        x[:, 4:11] *= 0.25
    if spec.task_cue:
        # Public rule identifier, identical for every label of that rule. The
        # answer is never an input. Coordinate 10 is excluded from OOD noise.
        x[:, 10] = {"bit0": -1.0, "bit1": 1.0, "xor": -0.3333333, "and": 0.3333333}[spec.rule]
    indices = np.arange(offset, offset + n, dtype=np.uint64)
    permutation = (indices * np.uint64(741103) + np.uint64(spec.seed & ((1 << 20) - 1))) & np.uint64((1 << 20) - 1)
    namespace = SPLITS[split] * 2 + int(spec.context != "source")
    identity = (permutation << np.uint64(4)) | np.uint64(namespace)
    x[:, 11] = (identity.astype(np.float64) / float(1 << 23) - 1.0).astype(np.float32)
    if spec.rule == "bit0":
        y = bits[:, 0]
    elif spec.rule == "bit1":
        y = bits[:, 1]
    elif spec.rule == "xor":
        y = bits[:, 0] ^ bits[:, 1]
    else:
        y = bits[:, 0] & bits[:, 1]
    return torch.from_numpy(x), torch.from_numpy(y.astype(np.int64))


def sequence_batch(spec: TaskSpec, n: int, split: str = "train", offset: int = 0) -> tuple[Tensor, Tensor]:
    """Cue, ``delay`` blank frames and query, with no target in the sequence.

    Coordinate 10 indicates cue (+1) or query (-1). Score only the final step.
    Delay is therefore an actual memory challenge when this helper is used;
    sample_batch itself remains a static rule-learning task regardless of delay.
    """
    x, y = sample_batch(spec, n, split, offset)
    sequence = torch.zeros(n, spec.delay + 2, INPUT_DIM)
    sequence[:, 0] = x
    sequence[:, 0, 10] = 1.0
    sequence[:, -1, 10] = -1.0
    return sequence, y
