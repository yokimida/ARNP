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
SEQ_XOR8_RULES = (
    "xor8_01", "xor8_23", "xor8_45", "xor8_67",
    "xor8_02", "xor8_13", "xor8_46", "xor8_57",
)
DELAYED_MATCH_RULES = ("dmatch_01", "dmatch_23")
DELAYED_PARITY_RULES = ("dparity_012", "dparity_345")
PHASE3_RULES = SEQ_XOR8_RULES + DELAYED_MATCH_RULES + DELAYED_PARITY_RULES
ALL_RULES = RULES + TEMPORAL_RULES + PHASE3_RULES
SPLITS = {"train": 0, "validation": 1, "val": 1, "test": 2,
          "transfer": 3, "support": 4, "query": 5}
INPUT_DIM = 12
SEQ_XOR8_INPUT_DIM = 20
DELAYED_INPUT_DIM = 16

_SEQ_XOR8_PAIRS = {
    "xor8_01": (0, 1), "xor8_23": (2, 3), "xor8_45": (4, 5), "xor8_67": (6, 7),
    "xor8_02": (0, 2), "xor8_13": (1, 3), "xor8_46": (4, 6), "xor8_57": (5, 7),
}
# 7-bit Walsh-Hadamard codewords (H_8 columns 1..7): every distinct pair has exact inner product -1.
_SEQ_XOR8_WALSH_CUES = {
    "xor8_01": (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    "xor8_23": (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0),
    "xor8_45": (1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0),
    "xor8_67": (-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0),
    "xor8_02": (1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0),
    "xor8_13": (-1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0),
    "xor8_46": (1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0),
    "xor8_57": (-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0),
}


def is_temporal_rule(rule: str) -> bool:
    return rule in TEMPORAL_RULES


def is_phase3_rule(rule: str) -> bool:
    return rule in PHASE3_RULES


def rule_family(rule: str) -> str:
    if rule in RULES:
        return "static"
    if rule in TEMPORAL_RULES:
        return "temporal"
    if rule in SEQ_XOR8_RULES:
        return "seq_xor8"
    if rule in DELAYED_MATCH_RULES:
        return "delayed_match"
    if rule in DELAYED_PARITY_RULES:
        return "delayed_parity"
    raise ValueError(f"Unknown rule {rule!r}")


def rule_input_dim(rule: str) -> int:
    if rule in SEQ_XOR8_RULES:
        return SEQ_XOR8_INPUT_DIM
    if rule in DELAYED_MATCH_RULES or rule in DELAYED_PARITY_RULES:
        return DELAYED_INPUT_DIM
    return INPUT_DIM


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


def _uniform_examples(
    spec: TaskSpec,
    n: int,
    split: str,
    offset: int,
    stream_tag: int | None = None,
    dim: int = INPUT_DIM,
) -> np.ndarray:
    # Independent SeedSequence namespaces avoid shifted/reused raw streams across
    # splits. Philox produces four float64 samples per counter; dims divisible by 4
    # (12, 16, 20) consume an exact integer number of counters per row.
    if dim % 4 != 0:
        raise ValueError(f"dim must be divisible by 4 for Philox slice consistency, got {dim}")
    entropy = [int(spec.seed) & 0xFFFFFFFF, _context_key(spec.context), SPLITS[split]]
    if stream_tag is not None:
        entropy.append(int(stream_tag) & 0xFFFFFFFF)
    seed = np.random.SeedSequence(entropy)
    bit_generator = np.random.Philox(seed)
    bit_generator.advance(offset * (dim // 4))
    return np.random.Generator(bit_generator).random((n, dim))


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
    if spec.rule not in RULES:
        raise ValueError(f"Rule {spec.rule!r} is not a Phase 1 static rule; use batch_for_spec")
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


def seq_xor8_batch(spec: TaskSpec, n: int, split: str = "train", offset: int = 0) -> tuple[Tensor, Tensor]:
    """Return CPU sequence tensors [N, 2 + delay, 20] and binary labels [N] for Battery 3.1.

    8-task sequential continual-learning chain (K=8 pairwise XOR rules):
    - Coords 0:8: 8 independent binary bits b in {-1, +1}^8.
    - Coords 8:12: 4 context nuisance coordinates (source [-0.25, 0.25], transfer [0.5, 1.0]).
    - Coords 12:19: 7-bit Walsh-Hadamard task_cue codeword (mutual dot product -1) when
      spec.task_cue is True; otherwise context nuisances.
    - Coord 19: split/context-disjoint identity fingerprint.
    - Presented over 2 steps (plus optional blank delay frames) so both recurrent and
      readout layers participate in every episode.
    """
    if spec.rule not in SEQ_XOR8_RULES:
        raise ValueError(f"Expected rule in {SEQ_XOR8_RULES}, got {spec.rule!r}")
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    if n < 0 or offset < 0 or offset + n > (1 << 20):
        raise ValueError("Require 0 <= offset, n and offset+n <= 2**20")

    values = _uniform_examples(spec, n, split, offset, stream_tag=0x584F5238, dim=SEQ_XOR8_INPUT_DIM)
    bits = values[:, :8] >= 0.5
    frame = np.zeros((n, SEQ_XOR8_INPUT_DIM), dtype=np.float32)
    frame[:, :8] = np.where(bits, 1.0, -1.0)
    nuis = (values[:, 8:19] * 2.0 - 1.0).astype(np.float32)
    if spec.context != "source":
        frame[:, 8:19] = 0.75 - 0.25 * nuis[:, ::-1]
    else:
        frame[:, 8:19] = 0.25 * nuis
    if spec.task_cue:
        frame[:, 12:19] = np.asarray(_SEQ_XOR8_WALSH_CUES[spec.rule], dtype=np.float32)
    frame[:, 19] = _identity_coordinate(spec, n, split, offset)

    steps = 2 + spec.delay
    sequence = np.zeros((n, steps, SEQ_XOR8_INPUT_DIM), dtype=np.float32)
    sequence[:, 0] = frame
    sequence[:, -1] = frame

    idx_a, idx_b = _SEQ_XOR8_PAIRS[spec.rule]
    y = bits[:, idx_a] ^ bits[:, idx_b]
    return torch.from_numpy(sequence), torch.from_numpy(y.astype(np.int64))


def delayed_temporal_batch(spec: TaskSpec, n: int, split: str = "train", offset: int = 0) -> tuple[Tensor, Tensor]:
    """Return CPU sequence tensors [N, 2 + delay, 16] and binary labels [N] for Battery 3.2.

    High-dimensional temporal memory with active distractors (d_bits=8, D=16):
    - Frame 0 (cue): 8 binary bits u in {-1, +1}^8 on coords 0:8, role +1 on coord 14.
    - Frames 1..delay (active distractors): independent random 8-bit distractors on 0:8,
      role 0 on coord 14.
    - Final frame (query): 8 binary bits v in {-1, +1}^8 on coords 0:8, role -1 on coord 14.
    - Coords 8:11: 3 context nuisance coords (source [-0.25, 0.25], transfer [0.5, 1.0]).
    - Coords 11:14: 3 public task_cue coords (-1 for Task A, +1 for Task B).
    - Coord 15: split/context-disjoint identity fingerprint.
    - Labels:
      - dmatch_01: I[u_0 == v_1], dmatch_23: I[u_2 == v_3] (2nd-order cross-time match).
      - dparity_012: I[(u_0 xor u_1) == v_2], dparity_345: I[(u_3 xor u_4) == v_5] (3rd-order).
    """
    if spec.rule not in DELAYED_MATCH_RULES and spec.rule not in DELAYED_PARITY_RULES:
        raise ValueError(f"Expected delayed rule, got {spec.rule!r}")
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    if n < 0 or offset < 0 or offset + n > (1 << 20):
        raise ValueError("Require 0 <= offset, n and offset+n <= 2**20")

    steps = 2 + spec.delay
    sequence = np.zeros((n, steps, DELAYED_INPUT_DIM), dtype=np.float32)
    identity = _identity_coordinate(spec, n, split, offset)
    cue_value = -1.0 if spec.rule in {"dmatch_01", "dparity_012"} else 1.0

    def _fill_frame(frame_pos: int, stream_tag: int, role_marker: float) -> np.ndarray:
        vals = _uniform_examples(spec, n, split, offset, stream_tag=stream_tag, dim=DELAYED_INPUT_DIM)
        bits = vals[:, :8] >= 0.5
        frame = np.zeros((n, DELAYED_INPUT_DIM), dtype=np.float32)
        frame[:, :8] = np.where(bits, 1.0, -1.0)
        nuis = (vals[:, 8:14] * 2.0 - 1.0).astype(np.float32)
        if spec.context != "source":
            frame[:, 8:14] = 0.75 - 0.25 * nuis[:, ::-1]
        else:
            frame[:, 8:14] = 0.25 * nuis
        if spec.task_cue:
            frame[:, 11:14] = cue_value
        frame[:, 14] = role_marker
        frame[:, 15] = identity
        sequence[:, frame_pos] = frame
        return bits

    cue_bits = _fill_frame(0, 0x444C5900, 1.0)
    for d in range(spec.delay):
        _fill_frame(1 + d, 0x444C5902 + d, 0.0)
    query_bits = _fill_frame(steps - 1, 0x444C5901, -1.0)

    if spec.rule == "dmatch_01":
        y = cue_bits[:, 0] == query_bits[:, 1]
    elif spec.rule == "dmatch_23":
        y = cue_bits[:, 2] == query_bits[:, 3]
    elif spec.rule == "dparity_012":
        y = (cue_bits[:, 0] ^ cue_bits[:, 1]) == query_bits[:, 2]
    else:
        y = (cue_bits[:, 3] ^ cue_bits[:, 4]) == query_bits[:, 5]
    return torch.from_numpy(sequence), torch.from_numpy(y.astype(np.int64))


def batch_for_spec(spec: TaskSpec, n: int, split: str = "train", offset: int = 0) -> tuple[Tensor, Tensor]:
    """Dispatch any supported TaskSpec rule to its corresponding deterministic generator."""
    if spec.rule in RULES:
        return sample_batch(spec, n, split=split, offset=offset)
    if spec.rule in TEMPORAL_RULES:
        return temporal_match_batch(spec, n, split=split, offset=offset)
    if spec.rule in SEQ_XOR8_RULES:
        return seq_xor8_batch(spec, n, split=split, offset=offset)
    return delayed_temporal_batch(spec, n, split=split, offset=offset)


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
