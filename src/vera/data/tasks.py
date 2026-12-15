"""Deterministic synthetic benchmark generators for VERA V1 and V2 (Benchmarks A-F)."""

from __future__ import annotations

import hashlib
import random
import sys
from collections import deque
from functools import lru_cache
from typing import Any, Callable, Mapping, Sequence

import torch
from torch.utils.data import DataLoader

from vera.data.base import (
    DatasetManifest,
    SyntheticTaskDataset,
    TaskMode,
    TaskSpec,
    collate_task_batch,
    compute_dataset_sha256,
)

GENERATOR_VERSION = "2.0.0"

# ---------------------------------------------------------------------------
# Task Specifications & Registry
# ---------------------------------------------------------------------------

TASK_REGISTRY: dict[str, TaskSpec] = {
    "parity_cumulative": TaskSpec(
        name="parity_cumulative",
        task_mode=TaskMode.SEQ2SEQ,
        input_kind="tokens",
        vocab_size=3,
        input_dim=None,
        output_dim=2,
        pad_token_id=2,
        pos_mode="1d",
        primary_metric="token_accuracy",
        secondary_metrics=("exact_match",),
        grid_shape=None,
        description="Per-prefix cumulative parity mod 2 over binary sequences.",
    ),
    "sequence_copy_reverse": TaskSpec(
        name="sequence_copy_reverse",
        task_mode=TaskMode.SEQ2SEQ,
        input_kind="tokens",
        vocab_size=12,
        input_dim=None,
        output_dim=12,
        pad_token_id=0,
        pos_mode="1d",
        primary_metric="masked_token_accuracy",
        secondary_metrics=("exact_match",),
        grid_shape=None,
        description="Conditional copy (0) or reverse (1) of payload after SEP onto MASK slots.",
    ),
    "modular_arithmetic": TaskSpec(
        name="modular_arithmetic",
        task_mode=TaskMode.SEQ_CLS,
        input_kind="tokens",
        vocab_size=17,
        input_dim=None,
        output_dim=13,
        pad_token_id=16,
        pos_mode="1d",
        primary_metric="accuracy",
        secondary_metrics=("macro_f1",),
        grid_shape=None,
        description="Multi-step arithmetic expression evaluation modulo 13.",
    ),
    "sorting": TaskSpec(
        name="sorting",
        task_mode=TaskMode.SEQ2SEQ,
        input_kind="tokens",
        vocab_size=21,
        input_dim=None,
        output_dim=20,
        pad_token_id=20,
        pos_mode="1d",
        primary_metric="token_accuracy",
        secondary_metrics=("exact_match",),
        grid_shape=None,
        description="Ascending sort of integer tokens in {0..19}.",
    ),
    "balanced_parens": TaskSpec(
        name="balanced_parens",
        task_mode=TaskMode.SEQ_CLS,
        input_kind="tokens",
        vocab_size=5,
        input_dim=None,
        output_dim=2,
        pad_token_id=4,
        pos_mode="1d",
        primary_metric="accuracy",
        secondary_metrics=("f1",),
        grid_shape=None,
        description="Dyck-2 bracket validity classification with hard negatives.",
    ),
    "ood_length_gen": TaskSpec(
        name="ood_length_gen",
        task_mode=TaskMode.SEQ2SEQ,
        input_kind="tokens",
        vocab_size=10,
        input_dim=None,
        output_dim=10,
        pad_token_id=9,
        pos_mode="1d",
        primary_metric="ood_accuracy_mean",
        secondary_metrics=("id_accuracy", "ood_retention_ratio"),
        grid_shape=None,
        description="Joint running mod-5 prefix sum and Dyck-2 depth parity for OOD length generalization.",
    ),
    "grid_symbolic": TaskSpec(
        name="grid_symbolic",
        task_mode=TaskMode.GRID2GRID,
        input_kind="tokens",
        vocab_size=5,
        input_dim=None,
        output_dim=5,
        pad_token_id=4,
        pos_mode="2d",
        primary_metric="cell_accuracy",
        secondary_metrics=("exact_grid_match",),
        grid_shape=(4, 4),
        description="2D grid symbolic transformation across local, position, global, and BFS regimes.",
    ),
}

DIAGNOSTIC_TASK_REGISTRY: dict[str, TaskSpec] = {
    "modular_arithmetic_tabular": TaskSpec(
        name="modular_arithmetic_tabular",
        task_mode=TaskMode.TABULAR,
        input_kind="continuous",
        vocab_size=None,
        input_dim=3,
        output_dim=13,
        pad_token_id=0,
        pos_mode="none",
        primary_metric="accuracy",
        secondary_metrics=("macro_f1",),
        grid_shape=None,
        description="Diagnostic 2-arg tabular modular arithmetic (a op b) mod 13.",
    ),
}


def get_task_spec(
    name: str,
    grid_shape: tuple[int, int] | None = None,
    profile: str | None = None,
) -> TaskSpec:
    """Return the TaskSpec for a registered task, optionally customizing grid_shape."""
    if name in TASK_REGISTRY:
        spec = TASK_REGISTRY[name]
    elif name in DIAGNOSTIC_TASK_REGISTRY:
        spec = DIAGNOSTIC_TASK_REGISTRY[name]
    else:
        available = ", ".join(sorted((*TASK_REGISTRY.keys(), *DIAGNOSTIC_TASK_REGISTRY.keys())))
        raise KeyError(f"Unknown task '{name}'. Available tasks: {available}")

    if name == "grid_symbolic":
        resolved_shape = grid_shape
        if resolved_shape is None:
            resolved_shape = (5, 5) if profile in {"cpu_medium", "v2_cpu_medium"} else (4, 4)
        if resolved_shape != spec.grid_shape:
            return TaskSpec(
                name=spec.name,
                task_mode=spec.task_mode,
                input_kind=spec.input_kind,
                vocab_size=spec.vocab_size,
                input_dim=spec.input_dim,
                output_dim=spec.output_dim,
                pad_token_id=spec.pad_token_id,
                pos_mode=spec.pos_mode,
                primary_metric=spec.primary_metric,
                secondary_metrics=spec.secondary_metrics,
                grid_shape=resolved_shape,
                description=spec.description,
            )
    return spec


# ---------------------------------------------------------------------------
# Deterministic Splitting & Hash Partition Helpers
# ---------------------------------------------------------------------------

_SPLIT_BUCKET_BOUNDS: dict[str, tuple[int, int]] = {
    "train": (0, 60),
    "val": (70, 85),
    "test": (85, 100),
    "evo_val": (60, 72),
    "hparam_val": (72, 84),
    "final_test": (84, 100),
}

_VALID_SPLITS = {"train", "val", "evo_val", "hparam_val", "test", "final_test", "ood_test"}


def _split_rng(base_seed: int, task_name: str, split: str) -> random.Random:
    """Create a deterministic, isolated PRNG for a given (seed, task, split)."""
    digest = hashlib.blake2b(
        f"{base_seed}:{task_name}:{split}".encode("utf-8"),
        digest_size=8,
    ).digest()
    return random.Random(int.from_bytes(digest, "big"))


def _canonical_input_sig(tokens: Sequence[int | float]) -> bytes:
    """Compute canonical blake2b signature for deduplication and OOD isolation."""
    payload = ",".join(str(t) for t in tokens).encode("ascii")
    return hashlib.blake2b(payload, digest_size=16).digest()


def _belongs_to_split(tokens: Sequence[int | float], base_seed: int, task_name: str, split: str) -> bool:
    """Partition the input universe into disjoint ID hash buckets."""
    bounds = _SPLIT_BUCKET_BOUNDS.get(split)
    if bounds is None:
        return True
    payload = bytes(f"{base_seed}:{task_name}:", "utf-8") + bytes(
        ",".join(map(str, tokens)), "ascii"
    )
    bucket = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big") % 100
    low, high = bounds
    return low <= bucket < high


def _sample_with_split_partition(
    sample_fn: Callable[[], tuple[Sequence[int | float], dict[str, Any]]],
    num_samples: int,
    base_seed: int,
    task_name: str,
    split: str,
    forbidden_sigs: set[bytes] | None = None,
) -> list[dict[str, Any]]:
    """Draw `num_samples` guaranteed not to overlap across ID or forbidden splits."""
    samples: list[dict[str, Any]] = []
    max_attempts = max(num_samples * 256, 2000)
    attempts = 0
    while len(samples) < num_samples:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"Exceeded {max_attempts} attempts generating split '{split}' for '{task_name}'."
            )
        key_tokens, sample = sample_fn()
        if not _belongs_to_split(key_tokens, base_seed, task_name, split):
            continue
        if forbidden_sigs is not None and _canonical_input_sig(key_tokens) in forbidden_sigs:
            continue
        samples.append(sample)
    return samples


def _resolve_length_choices(
    length_override: int | Sequence[int] | None,
    ood_lengths: Sequence[int] | None,
    split: str,
) -> tuple[int, ...] | None:
    """Normalize optional `length_override` or `ood_lengths` into discrete length options."""
    if length_override is not None:
        if isinstance(length_override, int):
            return (int(length_override),)
        choices = tuple(int(v) for v in length_override)
        if not choices:
            raise ValueError("length_override sequence must be non-empty.")
        return choices
    if split == "ood_test" and ood_lengths is not None:
        choices = tuple(int(v) for v in ood_lengths)
        if not choices:
            raise ValueError("ood_lengths sequence must be non-empty.")
        return choices
    return None


def _make_seq_sample(
    inputs: list[int],
    targets: list[int],
    target_mask: list[float],
    spec: TaskSpec,
    grid_shape: tuple[int, int] | None = None,
    **meta: Any,
) -> dict[str, Any]:
    sample: dict[str, Any] = {
        "inputs": torch.tensor(inputs, dtype=torch.int64),
        "targets": torch.tensor(targets, dtype=torch.int64),
        "target_mask": torch.tensor(target_mask, dtype=torch.float32),
        "length": len(inputs),
        "grid_shape": grid_shape,
        "task_name": spec.name,
        "task_mode": spec.task_mode,
        "pad_token_id": spec.pad_token_id,
    }
    if meta:
        sample.update(meta)
    return sample


def _make_cls_sample(
    inputs: list[int],
    target: int,
    spec: TaskSpec,
    **meta: Any,
) -> dict[str, Any]:
    sample: dict[str, Any] = {
        "inputs": torch.tensor(inputs, dtype=torch.int64),
        "targets": torch.tensor(target, dtype=torch.int64),
        "target_mask": torch.tensor(1.0, dtype=torch.float32),
        "length": len(inputs),
        "grid_shape": None,
        "task_name": spec.name,
        "task_mode": spec.task_mode,
        "pad_token_id": spec.pad_token_id,
    }
    if meta:
        sample.update(meta)
    return sample


# ---------------------------------------------------------------------------
# Task 1 (Benchmark A): parity_cumulative
# ---------------------------------------------------------------------------


def _generate_parity_cumulative(
    spec: TaskSpec,
    split: str,
    num_samples: int,
    base_seed: int,
    *,
    v2_mode: bool = False,
    length_override: int | Sequence[int] | None = None,
    ood_lengths: Sequence[int] | None = None,
    forbidden_sigs: set[bytes] | None = None,
) -> list[dict[str, Any]]:
    rng = _split_rng(base_seed, spec.name, split)
    explicit_lengths = _resolve_length_choices(length_override, ood_lengths, split)
    default_ood = (20, 28, 36, 48, 64, 96, 128) if v2_mode else (20, 28, 36, 48)
    id_range = (8, 16) if v2_mode else (6, 16)

    def draw() -> tuple[list[int], dict[str, Any]]:
        if explicit_lengths is not None:
            length = rng.choice(explicit_lengths)
        elif split == "ood_test":
            length = rng.choice(default_ood)
        else:
            length = rng.randint(*id_range)
        bits = [rng.randint(0, 1) for _ in range(length)]
        targets: list[int] = []
        running = 0
        for b in bits:
            running ^= b
            targets.append(running)
        tmask = [1.0] * length
        return bits, _make_seq_sample(bits, targets, tmask, spec)

    return _sample_with_split_partition(
        draw, num_samples, base_seed, spec.name, split, forbidden_sigs=forbidden_sigs
    )


# ---------------------------------------------------------------------------
# Task 2 (Benchmark D): sequence_copy_reverse
# ---------------------------------------------------------------------------

_COPY_REV_HELD_OUT_PAIRS: dict[int, set[tuple[int, int]]] = {
    0: {(2, 9), (3, 8), (4, 7), (5, 6)},
    1: {(9, 2), (8, 3), (7, 4), (6, 5)},
}


def _contains_held_out_pair(mode: int, payload: Sequence[int]) -> bool:
    held = _COPY_REV_HELD_OUT_PAIRS[mode]
    return any((payload[i], payload[i + 1]) in held for i in range(len(payload) - 1))


def _generate_sequence_copy_reverse(
    spec: TaskSpec,
    split: str,
    num_samples: int,
    base_seed: int,
    *,
    v2_mode: bool = False,
    length_override: int | Sequence[int] | None = None,
    ood_lengths: Sequence[int] | None = None,
    forbidden_sigs: set[bytes] | None = None,
) -> list[dict[str, Any]]:
    rng = _split_rng(base_seed, spec.name, split)
    explicit_total_lengths = _resolve_length_choices(length_override, ood_lengths, split)
    ood_payload_lengths = (23, 31, 47, 63) if v2_mode else (16, 20, 24)
    id_payload_range = (4, 16) if v2_mode else (4, 12)
    sep_token = 10
    mask_token = 11
    restrict_held_out = v2_mode and split in {"train", "val", "evo_val", "hparam_val"}
    prefer_held_out = v2_mode and split in {"final_test", "ood_test"}
    counter = 0

    def draw() -> tuple[list[int], dict[str, Any]]:
        nonlocal counter
        counter += 1
        if explicit_total_lengths is not None:
            total_len = rng.choice(explicit_total_lengths)
            payload_len = max(2, (total_len - 2) // 2)
        elif split == "ood_test":
            payload_len = rng.choice(ood_payload_lengths)
        else:
            payload_len = rng.randint(*id_payload_range)

        mode = rng.randint(0, 1)  # 0=COPY, 1=REV
        if restrict_held_out:
            for _ in range(64):
                payload = [rng.randint(2, 9) for _ in range(payload_len)]
                if not _contains_held_out_pair(mode, payload):
                    break
            else:
                # Deterministic fallback avoiding held-out adjacent pairs
                payload = [2 + ((i + mode) % 4) for i in range(payload_len)]
        elif prefer_held_out and counter % 2 == 0 and payload_len >= 2:
            payload = [rng.randint(2, 9) for _ in range(payload_len)]
            pair = rng.choice(tuple(sorted(_COPY_REV_HELD_OUT_PAIRS[mode])))
            pos = rng.randint(0, payload_len - 2)
            payload[pos], payload[pos + 1] = pair[0], pair[1]
        else:
            payload = [rng.randint(2, 9) for _ in range(payload_len)]

        inputs = [mode] + payload + [sep_token] + [mask_token] * payload_len
        expected = payload if mode == 0 else list(reversed(payload))
        prefix_len = payload_len + 2
        targets = [0] * prefix_len + expected
        tmask = [0.0] * prefix_len + [1.0] * payload_len
        return inputs, _make_seq_sample(
            inputs,
            targets,
            tmask,
            spec,
            has_held_out_pair=_contains_held_out_pair(mode, payload),
        )

    return _sample_with_split_partition(
        draw, num_samples, base_seed, spec.name, split, forbidden_sigs=forbidden_sigs
    )


# ---------------------------------------------------------------------------
# Task 3 (Benchmark E): modular_arithmetic & diagnostic tabular variant
# ---------------------------------------------------------------------------


def _eval_modular_expr(nums: list[int], ops: list[int], modulus: int = 13) -> int:
    """Evaluate expression with standard * precedence over +/- modulo `modulus`."""
    terms = [nums[0] % modulus]
    add_ops: list[int] = []
    for op, val in zip(ops, nums[1:]):
        if op == 15:  # '*'
            terms[-1] = (terms[-1] * val) % modulus
        else:
            add_ops.append(op)
            terms.append(val % modulus)
    result = terms[0]
    for op, val in zip(add_ops, terms[1:]):
        if op == 13:  # '+'
            result = (result + val) % modulus
        elif op == 14:  # '-'
            result = (result - val) % modulus
        else:
            raise ValueError(f"Unexpected operator token id: {op}")
    return result


def _generate_modular_arithmetic(
    spec: TaskSpec,
    split: str,
    num_samples: int,
    base_seed: int,
    *,
    v2_mode: bool = False,
    length_override: int | Sequence[int] | None = None,
    ood_lengths: Sequence[int] | None = None,
    forbidden_sigs: set[bytes] | None = None,
) -> list[dict[str, Any]]:
    rng = _split_rng(base_seed, spec.name, split)
    explicit_lengths = _resolve_length_choices(length_override, ood_lengths, split)
    modulus = 13
    op_tokens = (13, 14, 15)  # '+', '-', '*'
    counter = 0

    def draw() -> tuple[list[int], dict[str, Any]]:
        nonlocal counter
        counter += 1
        if explicit_lengths is not None:
            tok_len = rng.choice(explicit_lengths)
            num_terms = max(2, (tok_len + 1) // 2)
            ops = [rng.choice(op_tokens) for _ in range(num_terms - 1)]
            difficulty = "simple" if num_terms <= 3 else ("difficult" if num_terms <= 6 else "ood")
        elif split == "ood_test":
            num_terms = rng.randint(7, 8) if v2_mode else rng.randint(7, 9)
            ops = [rng.choice(op_tokens) for _ in range(num_terms - 1)]
            if v2_mode and 15 not in ops:
                ops[rng.randrange(len(ops))] = 15
            difficulty = "ood"
        elif v2_mode:
            if counter % 2 == 0:
                num_terms = rng.randint(2, 3)  # simple: 1-2 ops
                ops = [rng.choice(op_tokens) for _ in range(num_terms - 1)]
                difficulty = "simple"
            else:
                num_terms = rng.randint(4, 6)  # difficult: 3-5 ops with mixed * precedence
                ops = [rng.choice(op_tokens) for _ in range(num_terms - 1)]
                if 15 not in ops:
                    ops[rng.randrange(len(ops))] = 15
                if all(op == 15 for op in ops):
                    ops[rng.randrange(len(ops))] = rng.choice((13, 14))
                difficulty = "difficult"
        else:
            num_terms = rng.randint(2, 6)
            ops = [rng.choice(op_tokens) for _ in range(num_terms - 1)]
            difficulty = "simple" if num_terms <= 3 else "difficult"

        nums = [rng.randint(0, modulus - 1) for _ in range(num_terms)]
        inputs: list[int] = [nums[0]]
        for op, val in zip(ops, nums[1:]):
            inputs.append(op)
            inputs.append(val)
        label = _eval_modular_expr(nums, ops, modulus=modulus)
        return inputs, _make_cls_sample(
            inputs,
            label,
            spec,
            difficulty=difficulty,
            num_ops=num_terms - 1,
        )

    return _sample_with_split_partition(
        draw, num_samples, base_seed, spec.name, split, forbidden_sigs=forbidden_sigs
    )


def _generate_modular_arithmetic_tabular(
    spec: TaskSpec,
    split: str,
    num_samples: int,
    base_seed: int,
    *,
    v2_mode: bool = False,
    length_override: int | Sequence[int] | None = None,
    ood_lengths: Sequence[int] | None = None,
    forbidden_sigs: set[bytes] | None = None,
) -> list[dict[str, Any]]:
    """Generate 2-arg tabular `(a op b) mod 13` continuous feature samples."""
    del v2_mode, length_override, ood_lengths
    rng = _split_rng(base_seed, spec.name, split)
    modulus = 13

    def draw() -> tuple[list[int], dict[str, Any]]:
        if split == "ood_test":
            a = rng.randint(modulus, 2 * modulus - 1)
            b = rng.randint(modulus, 2 * modulus - 1)
        else:
            a = rng.randint(0, modulus - 1)
            b = rng.randint(0, modulus - 1)
        op = rng.randint(0, 2)  # 0='+', 1='-', 2='*'
        if op == 0:
            label = (a + b) % modulus
        elif op == 1:
            label = (a - b) % modulus
        else:
            label = (a * b) % modulus

        sample: dict[str, Any] = {
            "inputs": torch.tensor([[a / 12.0, b / 12.0, op / 2.0]], dtype=torch.float32),
            "targets": torch.tensor(label, dtype=torch.int64),
            "target_mask": torch.tensor(1.0, dtype=torch.float32),
            "length": 1,
            "grid_shape": None,
            "task_name": spec.name,
            "task_mode": spec.task_mode,
            "pad_token_id": spec.pad_token_id,
        }
        return [a, b, op], sample

    return _sample_with_split_partition(
        draw, num_samples, base_seed, spec.name, split, forbidden_sigs=forbidden_sigs
    )


# ---------------------------------------------------------------------------
# Task 4 (Benchmark C): sorting
# ---------------------------------------------------------------------------


def _generate_sorting(
    spec: TaskSpec,
    split: str,
    num_samples: int,
    base_seed: int,
    *,
    v2_mode: bool = False,
    length_override: int | Sequence[int] | None = None,
    ood_lengths: Sequence[int] | None = None,
    forbidden_sigs: set[bytes] | None = None,
) -> list[dict[str, Any]]:
    rng = _split_rng(base_seed, spec.name, split)
    explicit_lengths = _resolve_length_choices(length_override, ood_lengths, split)
    default_ood = (24, 32, 48, 64) if v2_mode else (16, 24)
    id_range = (5, 16) if v2_mode else (5, 12)
    counter = 0

    def draw() -> tuple[list[int], dict[str, Any]]:
        nonlocal counter
        counter += 1
        if explicit_lengths is not None:
            length = rng.choice(explicit_lengths)
        elif split == "ood_test":
            length = rng.choice(default_ood)
        else:
            length = rng.randint(*id_range)

        if v2_mode and length <= 20:
            if counter % 2 == 0:
                inputs = rng.sample(range(20), length)
            else:
                pool_size = rng.randint(max(2, length // 3), max(2, length - 1))
                pool = rng.sample(range(20), pool_size)
                inputs = [rng.choice(pool) for _ in range(length)]
                if len(set(inputs)) == length:
                    inputs[-1] = inputs[0]
                    rng.shuffle(inputs)
        else:
            inputs = [rng.randint(0, 19) for _ in range(length)]

        targets = sorted(inputs)
        tmask = [1.0] * length
        return inputs, _make_seq_sample(
            inputs,
            targets,
            tmask,
            spec,
            has_duplicates=len(set(inputs)) < len(inputs),
        )

    return _sample_with_split_partition(
        draw, num_samples, base_seed, spec.name, split, forbidden_sigs=forbidden_sigs
    )


# ---------------------------------------------------------------------------
# Task 5 (Benchmark B): balanced_parens (Dyck-2)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _dyck_ways(open_rem: int, depth: int) -> int:
    """Number of valid Dyck-1 completions with `open_rem` opens left and current `depth`."""
    if open_rem == 0:
        return 1
    total = _dyck_ways(open_rem - 1, depth + 1)
    if depth > 0:
        total += _dyck_ways(open_rem, depth - 1)
    return total


def _sample_valid_dyck2(
    rng: random.Random,
    half_len: int,
    target_depth: int | None = None,
) -> list[int]:
    """Sample a valid Dyck-2 string of length `2 * half_len`, optionally reaching `target_depth`."""
    seq: list[int] = []
    stack: list[int] = []
    open_rem = half_len
    reached_target = target_depth is None

    while open_rem > 0 or stack:
        depth = len(stack)
        if target_depth is not None and depth >= target_depth:
            reached_target = True
        if open_rem == 0:
            seq.append(stack.pop())
            continue

        if not reached_target and open_rem > 0 and (depth == 0 or rng.random() < 0.85):
            choose_open = True
        else:
            open_ways = _dyck_ways(open_rem - 1, depth + 1)
            close_ways = _dyck_ways(open_rem, depth - 1) if depth > 0 else 0
            choose_open = rng.randrange(open_ways + close_ways) < open_ways

        if choose_open:
            if rng.random() < 0.5:
                seq.append(0)  # '('
                stack.append(1)  # ')'
            else:
                seq.append(2)  # '['
                stack.append(3)  # ']'
            open_rem -= 1
        else:
            seq.append(stack.pop())
    return seq


def is_valid_dyck2(tokens: list[int]) -> bool:
    """Verify exact Dyck-2 validity for bracket token sequence."""
    stack: list[int] = []
    for tok in tokens:
        if tok == 0:
            stack.append(1)
        elif tok == 2:
            stack.append(3)
        elif tok in (1, 3):
            if not stack or stack.pop() != tok:
                return False
        else:
            return False
    return not stack


def _dyck2_max_depth(tokens: Sequence[int]) -> int:
    depth = 0
    max_d = 0
    for tok in tokens:
        if tok in (0, 2):
            depth += 1
            if depth > max_d:
                max_d = depth
        elif tok in (1, 3):
            depth = max(0, depth - 1)
    return max_d


def _corrupt_dyck2_hard_negative(rng: random.Random, valid_seq: list[int]) -> list[int]:
    """Create a hard-negative invalid Dyck-2 string via single mutation or swap."""
    length = len(valid_seq)
    for _ in range(64):
        cand = list(valid_seq)
        if rng.random() < 0.5:
            idx = rng.randrange(length)
            tok = cand[idx]
            alternatives = [t for t in (0, 1, 2, 3) if t != tok]
            cand[idx] = rng.choice(alternatives)
        else:
            i, j = rng.sample(range(length), 2)
            cand[i], cand[j] = cand[j], cand[i]
        if not is_valid_dyck2(cand):
            return cand
    cand = list(valid_seq)
    cand[0] = 1 if cand[0] != 1 else 3
    return cand


def _generate_balanced_parens(
    spec: TaskSpec,
    split: str,
    num_samples: int,
    base_seed: int,
    *,
    v2_mode: bool = False,
    length_override: int | Sequence[int] | None = None,
    ood_lengths: Sequence[int] | None = None,
    forbidden_sigs: set[bytes] | None = None,
) -> list[dict[str, Any]]:
    rng = _split_rng(base_seed, spec.name, split)
    explicit_lengths = _resolve_length_choices(length_override, ood_lengths, split)
    id_half_range = (2, 12) if v2_mode else (2, 9)  # V2: L in [4, 24]
    ood_half_lengths = (16, 24, 32, 48, 64) if v2_mode else (12, 16, 20)  # V2: L in {32..128}
    depth_tier_counter = 0

    def draw_with_label(is_positive: bool) -> tuple[list[int], dict[str, Any]]:
        nonlocal depth_tier_counter
        depth_tier_counter += 1
        if explicit_lengths is not None:
            half_len = max(1, rng.choice(explicit_lengths) // 2)
        elif split == "ood_test":
            half_len = rng.choice(ood_half_lengths)
        else:
            half_len = rng.randint(*id_half_range)

        target_depth: int | None = None
        if v2_mode:
            tier = depth_tier_counter % 3
            if tier == 1:
                target_depth = max(1, min(half_len, max(2, half_len // 3)))
            elif tier == 2:
                target_depth = max(1, min(half_len, max(4, (2 * half_len) // 3)))

        seq = _sample_valid_dyck2(rng, half_len, target_depth=target_depth)
        if not is_positive:
            seq = _corrupt_dyck2_hard_negative(rng, seq)
            label = 0
        else:
            label = 1
        return seq, _make_cls_sample(seq, label, spec, max_depth=_dyck2_max_depth(seq))

    pos_count = num_samples // 2
    neg_count = num_samples - pos_count
    pos_samples = _sample_with_split_partition(
        lambda: draw_with_label(True),
        pos_count,
        base_seed,
        spec.name,
        split,
        forbidden_sigs=forbidden_sigs,
    )
    neg_samples = _sample_with_split_partition(
        lambda: draw_with_label(False),
        neg_count,
        base_seed,
        spec.name,
        split,
        forbidden_sigs=forbidden_sigs,
    )
    combined = pos_samples + neg_samples
    rng.shuffle(combined)
    return combined


# ---------------------------------------------------------------------------
# Task 6: ood_length_gen
# ---------------------------------------------------------------------------


def _generate_ood_length_gen(
    spec: TaskSpec,
    split: str,
    num_samples: int,
    base_seed: int,
    *,
    v2_mode: bool = False,
    length_override: int | Sequence[int] | None = None,
    ood_lengths: Sequence[int] | None = None,
    forbidden_sigs: set[bytes] | None = None,
) -> list[dict[str, Any]]:
    rng = _split_rng(base_seed, spec.name, split)
    explicit_lengths = _resolve_length_choices(length_override, ood_lengths, split)
    default_ood = (20, 28, 36, 48, 64, 96, 128) if v2_mode else (20, 28, 36, 48)

    def draw() -> tuple[list[int], dict[str, Any]]:
        if explicit_lengths is not None:
            length = rng.choice(explicit_lengths)
        elif split == "ood_test":
            length = rng.choice(default_ood)
        else:
            length = rng.randint(4, 16)
        inputs: list[int] = []
        targets: list[int] = []
        stack: list[int] = []
        running_sum = 0

        for pos in range(length):
            remaining_after = length - 1 - pos
            if len(stack) > remaining_after:
                tok = stack.pop()
            elif stack and rng.random() < 0.25:
                tok = stack.pop()
            elif len(stack) + 1 <= remaining_after and rng.random() < 0.30:
                if rng.random() < 0.5:
                    tok = 5  # '('
                    stack.append(6)  # ')'
                else:
                    tok = 7  # '['
                    stack.append(8)  # ']'
            else:
                tok = rng.randint(0, 4)
                running_sum = (running_sum + tok) % 5

            inputs.append(tok)
            depth_parity = len(stack) % 2
            targets.append(running_sum + 5 * depth_parity)

        tmask = [1.0] * length
        return inputs, _make_seq_sample(inputs, targets, tmask, spec)

    return _sample_with_split_partition(
        draw, num_samples, base_seed, spec.name, split, forbidden_sigs=forbidden_sigs
    )


# ---------------------------------------------------------------------------
# Task 7 (Benchmark F): grid_symbolic
# ---------------------------------------------------------------------------

GRID_REGIMES: tuple[str, ...] = ("local", "position", "global", "combined")


def _solve_grid_bfs(
    grid: list[list[int]],
    source: tuple[int, int],
    target: tuple[int, int],
) -> list[list[int]]:
    """Compute multi-hop BFS reachability and shortest-path target grid."""
    height = len(grid)
    width = len(grid[0])
    parent: dict[tuple[int, int], tuple[int, int] | None] = {source: None}
    queue: deque[tuple[int, int]] = deque([source])
    directions = ((-1, 0), (0, 1), (1, 0), (0, -1))

    while queue:
        r, c = queue.popleft()
        if (r, c) == target:
            continue
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < height and 0 <= nc < width:
                if (nr, nc) not in parent and grid[nr][nc] != 2:
                    parent[(nr, nc)] = (r, c)
                    queue.append((nr, nc))

    out = [[0 for _ in range(width)] for _ in range(height)]
    for r in range(height):
        for c in range(width):
            if grid[r][c] == 2:
                out[r][c] = 2
            elif (r, c) in parent:
                out[r][c] = 4

    if target in parent:
        curr: tuple[int, int] | None = parent[target]
        while curr is not None:
            pr, pc = curr
            out[pr][pc] = 1
            curr = parent[curr]

    out[target[0]][target[1]] = 3
    return out


def _solve_grid_regime(
    grid: list[list[int]],
    source: tuple[int, int],
    target: tuple[int, int],
    regime: str,
) -> list[list[int]]:
    """Apply the deterministic Benchmark F grid rule for `regime`."""
    if regime == "combined":
        return _solve_grid_bfs(grid, source, target)

    height = len(grid)
    width = len(grid[0])
    dirs = ((-1, 0), (0, 1), (1, 0), (0, -1))
    out = [[0 for _ in range(width)] for _ in range(height)]

    if regime == "local":
        for r in range(height):
            for c in range(width):
                cell = grid[r][c]
                if cell in (1, 2, 3):
                    out[r][c] = cell
                    continue
                adj_terminal = False
                obs_neighbors = 0
                for dr, dc in dirs:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < height and 0 <= nc < width:
                        nb = grid[nr][nc]
                        if nb in (1, 3):
                            adj_terminal = True
                        elif nb == 2:
                            obs_neighbors += 1
                out[r][c] = 4 if adj_terminal else (1 if obs_neighbors >= 2 else 0)
        return out

    if regime == "position":
        sr, sc = source
        for r in range(height):
            for c in range(width):
                cell = grid[r][c]
                if cell in (1, 2, 3):
                    out[r][c] = cell
                    continue
                border_dist = min(r, c, height - 1 - r, width - 1 - c)
                src_dist = abs(r - sr) + abs(c - sc)
                if border_dist == 0:
                    out[r][c] = 4
                elif (r + c) % 2 == src_dist % 2:
                    out[r][c] = 1
                else:
                    out[r][c] = 0
        return out

    if regime == "global":
        visited: set[tuple[int, int]] = {source}
        queue: deque[tuple[int, int]] = deque([source])
        while queue:
            r, c = queue.popleft()
            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                if 0 <= nr < height and 0 <= nc < width:
                    if (nr, nc) not in visited and grid[nr][nc] != 2:
                        visited.add((nr, nc))
                        queue.append((nr, nc))
        tgt_reachable = target in visited
        for r in range(height):
            for c in range(width):
                cell = grid[r][c]
                if cell in (1, 2, 3):
                    out[r][c] = cell
                elif (r, c) in visited:
                    out[r][c] = 4 if tgt_reachable else 1
                else:
                    out[r][c] = 0
        return out

    raise ValueError(f"Unsupported grid_symbolic regime: {regime!r}")


def _generate_grid_symbolic(
    spec: TaskSpec,
    split: str,
    num_samples: int,
    base_seed: int,
    *,
    v2_mode: bool = False,
    length_override: int | Sequence[int] | None = None,
    ood_lengths: Sequence[int] | None = None,
    forbidden_sigs: set[bytes] | None = None,
    explicit_grid_shape: bool = False,
) -> list[dict[str, Any]]:
    del length_override, ood_lengths
    rng = _split_rng(base_seed, spec.name, split)
    grid_shape = spec.grid_shape or (4, 4)
    if split == "ood_test" and not explicit_grid_shape:
        grid_shape = (grid_shape[0] + 2, grid_shape[1] + 2)
        spec = get_task_spec(spec.name, grid_shape=grid_shape)

    height, width = grid_shape
    total_cells = height * width
    regime_idx = 0

    def draw() -> tuple[list[int], dict[str, Any]]:
        nonlocal regime_idx
        regime = GRID_REGIMES[regime_idx % len(GRID_REGIMES)] if v2_mode else "combined"
        regime_idx += 1

        src_idx, tgt_idx = rng.sample(range(total_cells), 2)
        src = (src_idx // width, src_idx % width)
        tgt = (tgt_idx // width, tgt_idx % width)
        grid = [[0 for _ in range(width)] for _ in range(height)]
        for r in range(height):
            for c in range(width):
                if (r, c) == src:
                    grid[r][c] = 1
                elif (r, c) == tgt:
                    grid[r][c] = 3
                elif rng.random() < 0.25:
                    grid[r][c] = 2

        solved = _solve_grid_regime(grid, src, tgt, regime)
        flat_in = [cell for row in grid for cell in row]
        flat_out = [cell for row in solved for cell in row]
        tmask = [1.0] * total_cells
        return flat_in, _make_seq_sample(
            flat_in,
            flat_out,
            tmask,
            spec,
            grid_shape=grid_shape,
            regime=regime,
        )

    return _sample_with_split_partition(
        draw, num_samples, base_seed, spec.name, split, forbidden_sigs=forbidden_sigs
    )


# ---------------------------------------------------------------------------
# Public Dataset & DataLoader Builders
# ---------------------------------------------------------------------------

_TASK_GENERATORS: dict[str, Callable[..., list[dict[str, Any]]]] = {
    "parity_cumulative": _generate_parity_cumulative,
    "sequence_copy_reverse": _generate_sequence_copy_reverse,
    "modular_arithmetic": _generate_modular_arithmetic,
    "modular_arithmetic_tabular": _generate_modular_arithmetic_tabular,
    "sorting": _generate_sorting,
    "balanced_parens": _generate_balanced_parens,
    "ood_length_gen": _generate_ood_length_gen,
    "grid_symbolic": _generate_grid_symbolic,
}


def _summarize_length_or_grid_spec(
    spec: TaskSpec,
    samples: Sequence[Mapping[str, Any]],
    v2_mode: bool,
) -> dict[str, Any]:
    if spec.grid_shape is not None:
        return {
            "grid_shape": [int(spec.grid_shape[0]), int(spec.grid_shape[1])],
            "v2_mode": bool(v2_mode),
        }
    lengths = sorted({int(s["length"]) for s in samples})
    return {
        "min_length": lengths[0] if lengths else 0,
        "max_length": lengths[-1] if lengths else 0,
        "lengths": lengths,
        "v2_mode": bool(v2_mode),
    }


def build_task_dataset(
    task_name: str,
    split: str = "train",
    num_samples: int = 500,
    seed: int = 42,
    grid_shape: tuple[int, int] | None = None,
    profile: str | None = None,
    *,
    v2_mode: bool = False,
    length_override: int | Sequence[int] | None = None,
    ood_lengths: Sequence[int] | None = None,
    forbidden_sigs: set[bytes] | None = None,
) -> SyntheticTaskDataset:
    """Generate a deterministic SyntheticTaskDataset with attached DatasetManifest."""
    if split not in _VALID_SPLITS:
        raise ValueError(f"Unknown split '{split}'. Expected one of {sorted(_VALID_SPLITS)}.")
    spec = get_task_spec(task_name, grid_shape=grid_shape, profile=profile)
    generator = _TASK_GENERATORS[task_name]

    gen_kwargs: dict[str, Any] = {
        "v2_mode": v2_mode,
        "length_override": length_override,
        "ood_lengths": ood_lengths,
        "forbidden_sigs": forbidden_sigs,
    }
    if task_name == "grid_symbolic":
        gen_kwargs["explicit_grid_shape"] = grid_shape is not None

    samples = generator(spec, split, num_samples, seed, **gen_kwargs)
    resolved_spec = (
        get_task_spec(task_name, grid_shape=samples[0]["grid_shape"], profile=profile)
        if samples and task_name == "grid_symbolic"
        else spec
    )
    manifest = DatasetManifest(
        task_name=resolved_spec.name,
        generator_version=GENERATOR_VERSION,
        seed=int(seed),
        split=split,
        num_samples=len(samples),
        length_or_grid_spec=_summarize_length_or_grid_spec(resolved_spec, samples, v2_mode),
        dataset_sha256=compute_dataset_sha256(samples),
    )
    return SyntheticTaskDataset(
        spec=resolved_spec,
        samples=samples,
        split=split,
        seed=seed,
        manifest=manifest,
    )


def build_modular_arithmetic_tabular_dataset(
    split: str = "train",
    num_samples: int = 200,
    seed: int = 42,
) -> SyntheticTaskDataset:
    """Build the diagnostic 2-arg `TaskMode.TABULAR` modular arithmetic dataset."""
    return build_task_dataset(
        "modular_arithmetic_tabular",
        split=split,
        num_samples=num_samples,
        seed=seed,
        v2_mode=True,
    )


def _extract_cfg_value(config: Any, section: str, key: str, default: Any) -> Any:
    """Read a nested value from either a dataclass config or a plain mapping."""
    if config is None:
        return default
    if isinstance(config, Mapping):
        sec = config.get(section)
        if isinstance(sec, Mapping):
            return sec.get(key, default)
        return default
    sec_obj = getattr(config, section, None)
    if sec_obj is None:
        return default
    return getattr(sec_obj, key, default)


def _collect_dataset_sigs(datasets: Sequence[SyntheticTaskDataset]) -> set[bytes]:
    sigs: set[bytes] = set()
    for ds in datasets:
        for sample in ds.samples:
            inp = sample["inputs"]
            flat = inp.reshape(-1).tolist() if hasattr(inp, "reshape") else list(inp)
            sigs.add(_canonical_input_sig(flat))
    return sigs


def build_task_dataloaders(
    task_name: str,
    config: Any = None,
    seed: int | None = None,
    ood: bool = False,
    *,
    five_split: bool | None = None,
    v2_mode: bool | None = None,
    ood_lengths: Sequence[int] | None = None,
) -> dict[str, DataLoader]:
    """Build deterministic V1 (3/4-split) or V2 (5-split) task DataLoaders."""
    resolved_seed = (
        int(seed)
        if seed is not None
        else int(_extract_cfg_value(config, "project", "seed", 42))
    )
    profile = _extract_cfg_value(config, "project", "profile", "cpu_small")
    batch_size = int(_extract_cfg_value(config, "training", "batch_size", 32))
    train_samples = int(_extract_cfg_value(config, "data", "train_samples", 2000))
    ood_samples = int(_extract_cfg_value(config, "data", "ood_test_samples", 500))

    resolved_five_split = (
        bool(five_split)
        if five_split is not None
        else bool(_extract_cfg_value(config, "data", "five_split", False))
    )
    resolved_v2_mode = (
        bool(v2_mode)
        if v2_mode is not None
        else bool(_extract_cfg_value(config, "data", "v2_mode", False) or resolved_five_split)
    )

    cfg_num_workers = int(_extract_cfg_value(config, "runtime", "num_workers", 0))
    num_workers = 0 if sys.platform == "win32" else cfg_num_workers

    train_ds = build_task_dataset(
        task_name,
        split="train",
        num_samples=train_samples,
        seed=resolved_seed,
        profile=profile,
        v2_mode=resolved_v2_mode,
    )

    train_gen = torch.Generator()
    train_gen.manual_seed(resolved_seed)
    loaders: dict[str, DataLoader] = {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=collate_task_batch,
            generator=train_gen,
        )
    }

    id_datasets: list[SyntheticTaskDataset] = [train_ds]
    if resolved_five_split:
        default_val = int(_extract_cfg_value(config, "data", "val_samples", 300))
        default_test = int(_extract_cfg_value(config, "data", "test_samples", 500))
        split_counts = (
            ("evo_val", int(_extract_cfg_value(config, "data", "evo_val_samples", default_val))),
            ("hparam_val", int(_extract_cfg_value(config, "data", "hparam_val_samples", default_val))),
            ("final_test", int(_extract_cfg_value(config, "data", "final_test_samples", default_test))),
        )
    else:
        split_counts = (
            ("val", int(_extract_cfg_value(config, "data", "val_samples", 500))),
            ("test", int(_extract_cfg_value(config, "data", "test_samples", 500))),
        )

    for split_name, count in split_counts:
        ds = build_task_dataset(
            task_name,
            split=split_name,
            num_samples=count,
            seed=resolved_seed,
            profile=profile,
            v2_mode=resolved_v2_mode,
        )
        id_datasets.append(ds)
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_task_batch,
        )

    if ood:
        forbidden = _collect_dataset_sigs(id_datasets)
        ood_ds = build_task_dataset(
            task_name,
            split="ood_test",
            num_samples=ood_samples,
            seed=resolved_seed,
            profile=profile,
            v2_mode=resolved_v2_mode,
            ood_lengths=ood_lengths,
            forbidden_sigs=forbidden,
        )
        loaders["ood_test"] = DataLoader(
            ood_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_task_batch,
        )

    return loaders
