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
TEMPORAL_RULES = ("match_01", "match_23")
ALL_RULES = RULES + TEMPORAL_RULES
SPLITS = {"train": 0, "validation": 1, "val": 1, "test": 2,
          "transfer": 3, "support": 4, "query": 5}
INPUT_DIM = 12


def is_temporal_rule(rule: str) -> bool:
    return rule in TEMPORAL_RULES


@dataclass(frozen=True)
class TaskSpec:
    rule: str = "bit0"
    context: str = "source"
    delay: int = 0
    seed: int = 7
    task_cue: bool = False

    def __post_init__(self) -> None:
        if self.rule not in ALL_RULES:
            raise ValueError(f"Unknown rule {self.rule!r}; choose from {ALL_RULES}")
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


def _uniform_examples(spec: TaskSpec, n: int, split: str, offset: int, stream_tag: int | None = None) -> np.ndarray:
    # Independent SeedSequence namespaces avoid shifted/reused raw streams across
    # splits. Philox produces four float64 samples per counter; each 12-feature
    # row consumes exactly three counters, so slicing does not change examples.
    entropy = [int(spec.seed) & 0xFFFFFFFF, _context_key(spec.context), SPLITS[split]]
    if stream_tag is not None:
        entropy.append(int(stream_tag) & 0xFFFFFFFF)
    seed = np.random.SeedSequence(entropy)
    bit_generator = np.random.Philox(seed)
    bit_generator.advance(offset * (INPUT_DIM // 4))
    return np.random.Generator(bit_generator).random((n, INPUT_DIM))


def _identity_coordinate(spec: TaskSpec, n: int, split: str, offset: int) -> np.ndarray:
    indices = np.arange(offset, offset + n, dtype=np.uint64)
    permutation = (indices * np.uint64(741103) + np.uint64(spec.seed & ((1 << 20) - 1))) & np.uint64((1 << 20) - 1)
    namespace = SPLITS[split] * 2 + int(spec.context != "source")
    identity = (permutation << np.uint64(4)) | np.uint64(namespace)
    return (identity.astype(np.float64) / float(1 << 23) - 1.0).astype(np.float32)


def sample_batch(spec: TaskSpec, n: int, split: str = "train", offset: int = 0) -> tuple[Tensor, Tensor]:
    """Return CPU tensors [N, 12] and binary labels [N].

    Labels depend only on the canonical bits. The final nuisance coordinate is a
    uniform identity fingerprint with disjoint float32 values across train,
    validation, test, transfer, support and query. Reusing an offset within the
    same namespace deliberately reproduces the same examples.
    """
    if is_temporal_rule(spec.rule):
        raise ValueError(f"Temporal rule {spec.rule!r} requires temporal_match_batch")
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
    x[:, 11] = _identity_coordinate(spec, n, split, offset)
    if spec.rule == "bit0":
        y = bits[:, 0]
    elif spec.rule == "bit1":
        y = bits[:, 1]
    elif spec.rule == "xor":
        y = bits[:, 0] ^ bits[:, 1]
    else:
        y = bits[:, 0] & bits[:, 1]
    return torch.from_numpy(x), torch.from_numpy(y.astype(np.int64))


def temporal_match_batch(spec: TaskSpec, n: int, split: str = "train", offset: int = 0) -> tuple[Tensor, Tensor]:
    """Return CPU sequence tensors [N, 2 + delay, 12] and binary labels [N].

    Phase 2 calibrated temporal cross-bit comparison task (d4_3cue):
    - Frame 0 (cue): 4 independent binary bits u in {-1, +1}^4 on coords 0:4,
      role marker +1 on coord 10.
    - Frames 1..delay (optional distractors): independent 4-bit distractor frames
      on coords 0:4, role marker 0 on coord 10.
    - Final frame (query): 4 independent binary bits v in {-1, +1}^4 on coords 0:4,
      role marker -1 on coord 10.
    - Coords 4:7 carry 3 context nuisance coordinates (source [-0.25, 0.25],
      transfer [0.5, 1.0]).
    - Coords 7:10 carry 3 public task_cue coordinates (-1 for match_01, +1 for
      match_23) when spec.task_cue is True, otherwise act as context nuisances.
    - Coord 11 carries a split/context-disjoint identity fingerprint.
    - Labels compare cross-channel bits: y = I[u_0 == v_1] (match_01) or
      y = I[u_2 == v_3] (match_23), removing diagonal single-unit memory shortcuts.
    """
    if not is_temporal_rule(spec.rule):
        raise ValueError(f"Expected temporal rule in {TEMPORAL_RULES}, got {spec.rule!r}")
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    if n < 0 or offset < 0 or offset + n > (1 << 20):
        raise ValueError("Require 0 <= offset, n and offset+n <= 2**20")

    steps = 2 + spec.delay
    sequence = np.zeros((n, steps, INPUT_DIM), dtype=np.float32)
    identity = _identity_coordinate(spec, n, split, offset)
    cue_value = -1.0 if spec.rule == "match_01" else 1.0

    def _fill_frame(frame_pos: int, stream_tag: int, role_marker: float) -> np.ndarray:
        vals = _uniform_examples(spec, n, split, offset, stream_tag=stream_tag)
        bits = vals[:, :4] >= 0.5
        frame = np.zeros((n, INPUT_DIM), dtype=np.float32)
        frame[:, :4] = np.where(bits, 1.0, -1.0)
        nuis = (vals[:, 4:10] * 2.0 - 1.0).astype(np.float32)
        if spec.context != "source":
            frame[:, 4:10] = 0.75 - 0.25 * nuis[:, ::-1]
        else:
            frame[:, 4:10] = 0.25 * nuis
        if spec.task_cue:
            frame[:, 7:10] = cue_value
        frame[:, 10] = role_marker
        frame[:, 11] = identity
        sequence[:, frame_pos] = frame
        return bits

    # Cue (tag 0) and query (tag 1) stay identical regardless of delay; distractors use tags 2+.
    cue_bits = _fill_frame(0, 0x544D5000, 1.0)
    for d in range(spec.delay):
        _fill_frame(1 + d, 0x544D5002 + d, 0.0)
    query_bits = _fill_frame(steps - 1, 0x544D5001, -1.0)

    if spec.rule == "match_01":
        y = cue_bits[:, 0] == query_bits[:, 1]
    else:
        y = cue_bits[:, 2] == query_bits[:, 3]
    return torch.from_numpy(sequence), torch.from_numpy(y.astype(np.int64))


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
