"""Deterministic synthetic benchmark generators for all 7 VERA tasks."""

from __future__ import annotations

import hashlib
import random
import sys
from collections import deque
from functools import lru_cache
from typing import Any, Callable, Mapping

import torch
from torch.utils.data import DataLoader

from vera.data.base import (
    SyntheticTaskDataset,
    TaskMode,
    TaskSpec,
    collate_task_batch,
)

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
        description="2D grid BFS reachability and shortest-path marking around obstacles.",
    ),
}


def get_task_spec(
    name: str,
    grid_shape: tuple[int, int] | None = None,
    profile: str | None = None,
) -> TaskSpec:
    """Return the TaskSpec for a registered task, optionally customizing grid_shape."""
    if name not in TASK_REGISTRY:
        available = ", ".join(sorted(TASK_REGISTRY.keys()))
        raise KeyError(f"Unknown task '{name}'. Available tasks: {available}")
    spec = TASK_REGISTRY[name]
    if name == "grid_symbolic":
        resolved_shape = grid_shape
        if resolved_shape is None:
            resolved_shape = (5, 5) if profile == "cpu_medium" else (4, 4)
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
    "train": (0, 70),
    "val": (70, 85),
    "test": (85, 100),
}


def _split_rng(base_seed: int, task_name: str, split: str) -> random.Random:
    """Create a deterministic, isolated PRNG for a given (seed, task, split)."""
    digest = hashlib.blake2b(
        f"{base_seed}:{task_name}:{split}".encode("utf-8"),
        digest_size=8,
    ).digest()
    return random.Random(int.from_bytes(digest, "big"))


def _belongs_to_split(tokens: list[int], base_seed: int, task_name: str, split: str) -> bool:
    """Partition the input universe into disjoint train/val/test hash buckets."""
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
    sample_fn: Callable[[], tuple[list[int], dict[str, Any]]],
    num_samples: int,
    base_seed: int,
    task_name: str,
    split: str,
) -> list[dict[str, Any]]:
    """Draw `num_samples` guaranteed not to overlap across train/val/test."""
    samples: list[dict[str, Any]] = []
    max_attempts = max(num_samples * 64, 500)
    attempts = 0
    while len(samples) < num_samples:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"Exceeded {max_attempts} attempts generating split '{split}' for '{task_name}'."
            )
        key_tokens, sample = sample_fn()
        if _belongs_to_split(key_tokens, base_seed, task_name, split):
            samples.append(sample)
    return samples


def _make_seq_sample(
    inputs: list[int],
    targets: list[int],
    target_mask: list[float],
    spec: TaskSpec,
    grid_shape: tuple[int, int] | None = None,
) -> dict[str, Any]:
    return {
        "inputs": torch.tensor(inputs, dtype=torch.int64),
        "targets": torch.tensor(targets, dtype=torch.int64),
        "target_mask": torch.tensor(target_mask, dtype=torch.float32),
        "length": len(inputs),
        "grid_shape": grid_shape,
        "task_name": spec.name,
        "task_mode": spec.task_mode,
        "pad_token_id": spec.pad_token_id,
    }


def _make_cls_sample(
    inputs: list[int],
    target: int,
    spec: TaskSpec,
) -> dict[str, Any]:
    return {
        "inputs": torch.tensor(inputs, dtype=torch.int64),
        "targets": torch.tensor(target, dtype=torch.int64),
        "target_mask": torch.tensor(1.0, dtype=torch.float32),
        "length": len(inputs),
        "grid_shape": None,
        "task_name": spec.name,
        "task_mode": spec.task_mode,
        "pad_token_id": spec.pad_token_id,
    }


# ---------------------------------------------------------------------------
# Task 1: parity_cumulative
# ---------------------------------------------------------------------------


def _generate_parity_cumulative(
    spec: TaskSpec,
    split: str,
    num_samples: int,
    base_seed: int,
) -> list[dict[str, Any]]:
    rng = _split_rng(base_seed, spec.name, split)
    ood_lengths = (20, 28, 36, 48)

    def draw() -> tuple[list[int], dict[str, Any]]:
        if split == "ood_test":
            length = rng.choice(ood_lengths)
        else:
            length = rng.randint(6, 16)
        bits = [rng.randint(0, 1) for _ in range(length)]
        targets: list[int] = []
        running = 0
        for b in bits:
            running ^= b
            targets.append(running)
        tmask = [1.0] * length
        return bits, _make_seq_sample(bits, targets, tmask, spec)

    return _sample_with_split_partition(draw, num_samples, base_seed, spec.name, split)


# ---------------------------------------------------------------------------
# Task 2: sequence_copy_reverse
# ---------------------------------------------------------------------------


def _generate_sequence_copy_reverse(
    spec: TaskSpec,
    split: str,
    num_samples: int,
    base_seed: int,
) -> list[dict[str, Any]]:
    rng = _split_rng(base_seed, spec.name, split)
    ood_payload_lengths = (16, 20, 24)
    sep_token = 10
    mask_token = 11

    def draw() -> tuple[list[int], dict[str, Any]]:
        if split == "ood_test":
            payload_len = rng.choice(ood_payload_lengths)
        else:
            payload_len = rng.randint(4, 12)
        mode = rng.randint(0, 1)  # 0=COPY, 1=REV
        payload = [rng.randint(2, 9) for _ in range(payload_len)]
        inputs = [mode] + payload + [sep_token] + [mask_token] * payload_len
        expected = payload if mode == 0 else list(reversed(payload))
        prefix_len = payload_len + 2
        targets = [0] * prefix_len + expected
        tmask = [0.0] * prefix_len + [1.0] * payload_len
        return inputs, _make_seq_sample(inputs, targets, tmask, spec)

    return _sample_with_split_partition(draw, num_samples, base_seed, spec.name, split)


# ---------------------------------------------------------------------------
# Task 3: modular_arithmetic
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
) -> list[dict[str, Any]]:
    rng = _split_rng(base_seed, spec.name, split)
    modulus = 13
    op_tokens = (13, 14, 15)  # '+', '-', '*'

    def draw() -> tuple[list[int], dict[str, Any]]:
        if split == "ood_test":
            num_terms = rng.randint(7, 9)
        else:
            num_terms = rng.randint(2, 6)
        nums = [rng.randint(0, modulus - 1) for _ in range(num_terms)]
        ops = [rng.choice(op_tokens) for _ in range(num_terms - 1)]
        inputs: list[int] = [nums[0]]
        for op, val in zip(ops, nums[1:]):
            inputs.append(op)
            inputs.append(val)
        label = _eval_modular_expr(nums, ops, modulus=modulus)
        return inputs, _make_cls_sample(inputs, label, spec)

    return _sample_with_split_partition(draw, num_samples, base_seed, spec.name, split)


# ---------------------------------------------------------------------------
# Task 4: sorting
# ---------------------------------------------------------------------------


def _generate_sorting(
    spec: TaskSpec,
    split: str,
    num_samples: int,
    base_seed: int,
) -> list[dict[str, Any]]:
    rng = _split_rng(base_seed, spec.name, split)
    ood_lengths = (16, 24)

    def draw() -> tuple[list[int], dict[str, Any]]:
        if split == "ood_test":
            length = rng.choice(ood_lengths)
        else:
            length = rng.randint(5, 12)
        inputs = [rng.randint(0, 19) for _ in range(length)]
        targets = sorted(inputs)
        tmask = [1.0] * length
        return inputs, _make_seq_sample(inputs, targets, tmask, spec)

    return _sample_with_split_partition(draw, num_samples, base_seed, spec.name, split)


# ---------------------------------------------------------------------------
# Task 5: balanced_parens (Dyck-2)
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


def _sample_valid_dyck2(rng: random.Random, half_len: int) -> list[int]:
    """Uniformly sample a valid Dyck-2 string of length 2 * half_len."""
    # Tokens: '('=0, ')'=1, '['=2, ']'=3
    seq: list[int] = []
    stack: list[int] = []
    open_rem = half_len
    while open_rem > 0 or stack:
        depth = len(stack)
        if open_rem == 0:
            seq.append(stack.pop())
            continue
        open_ways = _dyck_ways(open_rem - 1, depth + 1)
        close_ways = _dyck_ways(open_rem, depth - 1) if depth > 0 else 0
        if rng.randrange(open_ways + close_ways) < open_ways:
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


def _corrupt_dyck2_hard_negative(rng: random.Random, valid_seq: list[int]) -> list[int]:
    """Create a hard-negative invalid Dyck-2 string via single mutation or swap."""
    length = len(valid_seq)
    for _ in range(64):
        cand = list(valid_seq)
        if rng.random() < 0.5:
            # Flip one bracket's type or direction at a single index
            idx = rng.randrange(length)
            tok = cand[idx]
            alternatives = [t for t in (0, 1, 2, 3) if t != tok]
            cand[idx] = rng.choice(alternatives)
        else:
            # Swap two positions
            i, j = rng.sample(range(length), 2)
            cand[i], cand[j] = cand[j], cand[i]
        if not is_valid_dyck2(cand):
            return cand
    # Deterministic fallback if random swaps preserved validity
    cand = list(valid_seq)
    cand[0] = 1 if cand[0] != 1 else 3
    return cand


def _generate_balanced_parens(
    spec: TaskSpec,
    split: str,
    num_samples: int,
    base_seed: int,
) -> list[dict[str, Any]]:
    rng = _split_rng(base_seed, spec.name, split)
    id_half_range = (2, 9)  # L in [4, 18]
    ood_half_lengths = (12, 16, 20)  # L in {24, 32, 40}

    def draw_with_label(is_positive: bool) -> tuple[list[int], dict[str, Any]]:
        if split == "ood_test":
            half_len = rng.choice(ood_half_lengths)
        else:
            half_len = rng.randint(*id_half_range)
        seq = _sample_valid_dyck2(rng, half_len)
        if not is_positive:
            seq = _corrupt_dyck2_hard_negative(rng, seq)
            label = 0
        else:
            label = 1
        return seq, _make_cls_sample(seq, label, spec)

    pos_count = num_samples // 2
    neg_count = num_samples - pos_count
    pos_samples = _sample_with_split_partition(
        lambda: draw_with_label(True), pos_count, base_seed, spec.name, split
    )
    neg_samples = _sample_with_split_partition(
        lambda: draw_with_label(False), neg_count, base_seed, spec.name, split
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
) -> list[dict[str, Any]]:
    rng = _split_rng(base_seed, spec.name, split)
    ood_lengths = (20, 28, 36, 48)
    # Vocab: 0..4 digits, 5='(', 6=')', 7='[', 8=']', PAD=9
    # Target at step t: (running_sum mod 5) + 5 * (dyck_depth mod 2) in 0..9

    def draw() -> tuple[list[int], dict[str, Any]]:
        if split == "ood_test":
            length = rng.choice(ood_lengths)
        else:
            length = rng.randint(4, 16)
        inputs: list[int] = []
        targets: list[int] = []
        stack: list[int] = []
        running_sum = 0

        for pos in range(length):
            remaining_after = length - 1 - pos
            if len(stack) > remaining_after:
                # Must close to finish balanced by sequence end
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

    return _sample_with_split_partition(draw, num_samples, base_seed, spec.name, split)


# ---------------------------------------------------------------------------
# Task 7: grid_symbolic
# ---------------------------------------------------------------------------


def _solve_grid_bfs(
    grid: list[list[int]],
    source: tuple[int, int],
    target: tuple[int, int],
) -> list[list[int]]:
    """Compute multi-hop BFS reachability and shortest-path target grid.

    Input tokens: 0=empty, 1=source, 2=obstacle, 3=target
    Output classes: 0=empty (unreachable), 1=path, 2=obstacle, 3=target, 4=reachable
    """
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


def _generate_grid_symbolic(
    spec: TaskSpec,
    split: str,
    num_samples: int,
    base_seed: int,
) -> list[dict[str, Any]]:
    rng = _split_rng(base_seed, spec.name, split)
    grid_shape = spec.grid_shape or (4, 4)
    if split == "ood_test":
        grid_shape = (grid_shape[0] + 2, grid_shape[1] + 2)
        spec = get_task_spec(spec.name, grid_shape=grid_shape)

    height, width = grid_shape
    total_cells = height * width

    def draw() -> tuple[list[int], dict[str, Any]]:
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

        solved = _solve_grid_bfs(grid, src, tgt)
        flat_in = [cell for row in grid for cell in row]
        flat_out = [cell for row in solved for cell in row]
        tmask = [1.0] * total_cells
        return flat_in, _make_seq_sample(flat_in, flat_out, tmask, spec, grid_shape=grid_shape)

    return _sample_with_split_partition(draw, num_samples, base_seed, spec.name, split)


# ---------------------------------------------------------------------------
# Public Dataset & DataLoader Builders
# ---------------------------------------------------------------------------

_TASK_GENERATORS: dict[
    str, Callable[[TaskSpec, str, int, int], list[dict[str, Any]]]
] = {
    "parity_cumulative": _generate_parity_cumulative,
    "sequence_copy_reverse": _generate_sequence_copy_reverse,
    "modular_arithmetic": _generate_modular_arithmetic,
    "sorting": _generate_sorting,
    "balanced_parens": _generate_balanced_parens,
    "ood_length_gen": _generate_ood_length_gen,
    "grid_symbolic": _generate_grid_symbolic,
}


def build_task_dataset(
    task_name: str,
    split: str = "train",
    num_samples: int = 500,
    seed: int = 42,
    grid_shape: tuple[int, int] | None = None,
    profile: str | None = None,
) -> SyntheticTaskDataset:
    """Generate a deterministic SyntheticTaskDataset for a specific task and split."""
    valid_splits = {"train", "val", "test", "ood_test"}
    if split not in valid_splits:
        raise ValueError(f"Unknown split '{split}'. Expected one of {sorted(valid_splits)}.")
    spec = get_task_spec(task_name, grid_shape=grid_shape, profile=profile)
    generator = _TASK_GENERATORS[task_name]
    samples = generator(spec, split, num_samples, seed)
    # Use the spec from the generated samples in case OOD grid_symbolic expanded grid_shape
    resolved_spec = (
        get_task_spec(task_name, grid_shape=samples[0]["grid_shape"], profile=profile)
        if samples and task_name == "grid_symbolic"
        else spec
    )
    return SyntheticTaskDataset(spec=resolved_spec, samples=samples, split=split, seed=seed)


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


def build_task_dataloaders(
    task_name: str,
    config: Any = None,
    seed: int | None = None,
    ood: bool = False,
) -> dict[str, DataLoader]:
    """Build deterministic train/val/test (and optional ood_test) DataLoaders."""
    resolved_seed = (
        int(seed)
        if seed is not None
        else int(_extract_cfg_value(config, "project", "seed", 42))
    )
    profile = _extract_cfg_value(config, "project", "profile", "cpu_small")
    batch_size = int(_extract_cfg_value(config, "training", "batch_size", 32))
    train_samples = int(_extract_cfg_value(config, "data", "train_samples", 2000))
    val_samples = int(_extract_cfg_value(config, "data", "val_samples", 500))
    test_samples = int(_extract_cfg_value(config, "data", "test_samples", 500))
    ood_samples = int(_extract_cfg_value(config, "data", "ood_test_samples", 500))

    cfg_num_workers = int(_extract_cfg_value(config, "runtime", "num_workers", 0))
    num_workers = 0 if sys.platform == "win32" else cfg_num_workers

    train_ds = build_task_dataset(
        task_name, split="train", num_samples=train_samples, seed=resolved_seed, profile=profile
    )
    val_ds = build_task_dataset(
        task_name, split="val", num_samples=val_samples, seed=resolved_seed, profile=profile
    )
    test_ds = build_task_dataset(
        task_name, split="test", num_samples=test_samples, seed=resolved_seed, profile=profile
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
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_task_batch,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_task_batch,
        ),
    }

    if ood:
        ood_ds = build_task_dataset(
            task_name, split="ood_test", num_samples=ood_samples, seed=resolved_seed, profile=profile
        )
        loaders["ood_test"] = DataLoader(
            ood_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_task_batch,
        )

    return loaders
