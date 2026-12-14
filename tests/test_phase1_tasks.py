"""Phase 1 tests for VERA synthetic benchmark tasks, collation, and split isolation."""

from __future__ import annotations

import pytest
import torch
import yaml

from vera.data import (
    TASK_REGISTRY,
    TaskBatch,
    TaskMode,
    TaskSpec,
    build_task_dataloaders,
    build_task_dataset,
    collate_task_batch,
    get_task_spec,
    is_valid_dyck2,
)

ALL_TASKS = (
    "parity_cumulative",
    "sequence_copy_reverse",
    "modular_arithmetic",
    "sorting",
    "balanced_parens",
    "ood_length_gen",
    "grid_symbolic",
)


def _sample_key(sample: dict) -> tuple[int, ...]:
    return tuple(sample["inputs"].tolist())


@pytest.mark.parametrize("task_name", ALL_TASKS)
def test_tasks_shapes_and_determinism(task_name: str) -> None:
    """All 7 tasks emit valid TaskBatch shapes, masks, padding, and deterministic splits."""
    assert task_name in TASK_REGISTRY
    spec = get_task_spec(task_name)

    cfg = {
        "project": {"profile": "cpu_small", "seed": 42},
        "runtime": {"num_workers": 0},
        "training": {"batch_size": 16},
        "data": {
            "train_samples": 64,
            "val_samples": 32,
            "test_samples": 32,
            "ood_test_samples": 32,
        },
    }
    loaders_a = build_task_dataloaders(task_name, config=cfg, seed=42, ood=True)
    loaders_b = build_task_dataloaders(task_name, config=cfg, seed=42, ood=True)
    loaders_diff = build_task_dataloaders(task_name, config=cfg, seed=123, ood=False)

    assert set(loaders_a.keys()) == {"train", "val", "test", "ood_test"}
    for split_name, loader in loaders_a.items():
        assert loader.num_workers == 0

    for split_name in ("train", "val", "test", "ood_test"):
        batch_a: TaskBatch = next(iter(loaders_a[split_name]))
        batch_b: TaskBatch = next(iter(loaders_b[split_name]))

        assert isinstance(batch_a, TaskBatch)
        assert batch_a.task_name == task_name
        assert batch_a.task_mode == spec.task_mode
        assert batch_a.batch_size == 16

        assert batch_a.inputs.dtype == torch.int64
        assert batch_a.attention_mask.dtype == torch.float32
        assert batch_a.target_mask.dtype == torch.float32
        assert batch_a.lengths.dtype == torch.int64

        bsz, max_len = batch_a.inputs.shape
        assert batch_a.attention_mask.shape == (bsz, max_len)
        assert batch_a.lengths.shape == (bsz,)
        assert torch.all(batch_a.lengths > 0)
        assert torch.all(batch_a.lengths <= max_len)

        # Verify right-padding and attention_mask alignment
        for i in range(bsz):
            seq_len = int(batch_a.lengths[i].item())
            assert torch.all(batch_a.attention_mask[i, :seq_len] == 1.0)
            if seq_len < max_len:
                assert torch.all(batch_a.attention_mask[i, seq_len:] == 0.0)
                assert torch.all(batch_a.inputs[i, seq_len:] == spec.pad_token_id)

        # Verify valid token ids and target shapes/ranges
        assert torch.all(batch_a.inputs >= 0)
        assert torch.all(batch_a.inputs < spec.vocab_size)
        assert torch.any(batch_a.target_mask > 0.0)

        if spec.task_mode in (TaskMode.SEQ2SEQ, TaskMode.GRID2GRID):
            assert batch_a.targets.shape == (bsz, max_len)
            assert batch_a.target_mask.shape == (bsz, max_len)
            assert torch.all(batch_a.targets >= 0)
            assert torch.all(batch_a.targets < spec.output_dim)
        else:
            assert batch_a.targets.shape == (bsz,)
            assert batch_a.target_mask.shape == (bsz,)
            assert torch.all(batch_a.targets >= 0)
            assert torch.all(batch_a.targets < spec.output_dim)

        if spec.task_mode == TaskMode.GRID2GRID:
            assert batch_a.grid_shape is not None
            h, w = batch_a.grid_shape
            assert max_len == h * w
        else:
            assert batch_a.grid_shape is None

        # Determinism check for val/test/ood_test (non-shuffled) and train (fixed generator)
        assert torch.equal(batch_a.inputs, batch_b.inputs)
        assert torch.equal(batch_a.targets, batch_b.targets)
        assert torch.equal(batch_a.attention_mask, batch_b.attention_mask)
        assert torch.equal(batch_a.target_mask, batch_b.target_mask)

    # Different seed produces distinct validation batches
    val_a = next(iter(loaders_a["val"]))
    val_diff = next(iter(loaders_diff["val"]))
    assert not torch.equal(val_a.inputs, val_diff.inputs)


@pytest.mark.parametrize("task_name", ALL_TASKS)
def test_split_isolation_no_leakage(task_name: str) -> None:
    """Train, val, and test splits have strictly disjoint inputs even when built separately."""
    train_ds = build_task_dataset(task_name, split="train", num_samples=120, seed=42)
    val_ds = build_task_dataset(task_name, split="val", num_samples=60, seed=42)
    test_ds = build_task_dataset(task_name, split="test", num_samples=60, seed=42)

    train_keys = {_sample_key(s) for s in train_ds.samples}
    val_keys = {_sample_key(s) for s in val_ds.samples}
    test_keys = {_sample_key(s) for s in test_ds.samples}

    assert train_keys.isdisjoint(val_keys)
    assert train_keys.isdisjoint(test_keys)
    assert val_keys.isdisjoint(test_keys)


def test_ood_length_splits_parity_and_ood_length_gen() -> None:
    """OOD test splits strictly exceed ID training lengths for parity and ood_length_gen."""
    # parity_cumulative: ID in [6, 16], OOD in {20, 28, 36, 48}
    parity_id = build_task_dataset("parity_cumulative", split="train", num_samples=80, seed=7)
    parity_ood = build_task_dataset("parity_cumulative", split="ood_test", num_samples=80, seed=7)

    id_lens = {s["length"] for s in parity_id.samples}
    ood_lens = {s["length"] for s in parity_ood.samples}
    assert min(id_lens) >= 6 and max(id_lens) <= 16
    assert ood_lens.issubset({20, 28, 36, 48})
    assert min(ood_lens) > max(id_lens)

    # Verify parity targets on OOD samples
    for s in parity_ood.samples[:10]:
        bits = s["inputs"].tolist()
        tgts = s["targets"].tolist()
        running = 0
        for b, t in zip(bits, tgts):
            running ^= b
            assert t == running

    # ood_length_gen: ID in [4, 16], OOD in {20, 28, 36, 48}
    gen_id = build_task_dataset("ood_length_gen", split="train", num_samples=80, seed=7)
    gen_ood = build_task_dataset("ood_length_gen", split="ood_test", num_samples=80, seed=7)

    gen_id_lens = {s["length"] for s in gen_id.samples}
    gen_ood_lens = {s["length"] for s in gen_ood.samples}
    assert min(gen_id_lens) >= 4 and max(gen_id_lens) <= 16
    assert gen_ood_lens.issubset({20, 28, 36, 48})
    assert min(gen_ood_lens) > max(gen_id_lens)

    # Verify ood_length_gen joint mod-5 sum + Dyck depth parity target semantics
    for s in gen_ood.samples[:15]:
        inp = s["inputs"].tolist()
        tgt = s["targets"].tolist()
        stack: list[int] = []
        running_sum = 0
        for tok, expected in zip(inp, tgt):
            if 0 <= tok <= 4:
                running_sum = (running_sum + tok) % 5
            elif tok == 5:
                stack.append(6)
            elif tok == 7:
                stack.append(8)
            elif tok in (6, 8):
                assert stack and stack.pop() == tok
            assert expected == running_sum + 5 * (len(stack) % 2)
        assert not stack


def test_grid_symbolic_multihop_targets() -> None:
    """Verify grid_symbolic 2D grid sizes, BFS reachability, obstacles, and multi-hop paths."""
    small_ds = build_task_dataset("grid_symbolic", split="train", num_samples=100, seed=42, profile="cpu_small")
    med_ds = build_task_dataset("grid_symbolic", split="train", num_samples=40, seed=42, profile="cpu_medium")
    ood_ds = build_task_dataset("grid_symbolic", split="ood_test", num_samples=20, seed=42, profile="cpu_small")

    assert small_ds.spec.grid_shape == (4, 4)
    assert med_ds.spec.grid_shape == (5, 5)
    assert ood_ds.spec.grid_shape == (6, 6)

    found_multihop_path = False
    for s in small_ds.samples:
        h, w = s["grid_shape"]
        assert (h, w) == (4, 4)
        inp = s["inputs"].view(h, w)
        tgt = s["targets"].view(h, w)

        # Exactly one source (1) and one target (3) in input
        assert int((inp == 1).sum().item()) == 1
        assert int((inp == 3).sum().item()) == 1

        # Obstacles (2) and target (3) keep their exact positions in target grid
        assert torch.equal(inp == 2, tgt == 2)
        assert torch.equal(inp == 3, tgt == 3)

        # Multi-hop path cells (1) exist when source->target distance >= 2
        path_cells = int((tgt == 1).sum().item())
        if path_cells >= 2:
            found_multihop_path = True
            # Source cell is marked as path (1) when target is reachable
            src_pos = (inp == 1).nonzero(as_tuple=False)[0]
            assert int(tgt[src_pos[0], src_pos[1]].item()) == 1

            # Verify path cells form a connected chain from source to target neighbor
            src_rc = (int(src_pos[0].item()), int(src_pos[1].item()))
            tgt_pos = (inp == 3).nonzero(as_tuple=False)[0]
            tgt_rc = (int(tgt_pos[0].item()), int(tgt_pos[1].item()))

            path_coords = {
                (int(p[0].item()), int(p[1].item()))
                for p in (tgt == 1).nonzero(as_tuple=False)
            }
            assert src_rc in path_coords
            # At least one path cell is orthogonally adjacent to target
            assert any(
                abs(r - tgt_rc[0]) + abs(c - tgt_rc[1]) == 1
                for r, c in path_coords
            )

    assert found_multihop_path, "Expected multi-hop shortest paths in grid_symbolic dataset."


def test_task_semantics_copy_mod_sort_parens() -> None:
    """Verify ground-truth label logic for sequence_copy_reverse, modular_arithmetic, sorting, balanced_parens."""
    # 1. sequence_copy_reverse
    copy_ds = build_task_dataset("sequence_copy_reverse", split="train", num_samples=30, seed=11)
    for s in copy_ds.samples:
        inp = s["inputs"].tolist()
        tgt = s["targets"].tolist()
        tmask = s["target_mask"].tolist()
        mode = inp[0]
        sep_idx = inp.index(10)
        payload = inp[1:sep_idx]
        assert all(m == 0.0 for m in tmask[: sep_idx + 1])
        assert all(m == 1.0 for m in tmask[sep_idx + 1 :])
        expected = payload if mode == 0 else list(reversed(payload))
        assert tgt[sep_idx + 1 :] == expected

    # 2. modular_arithmetic
    mod_ds = build_task_dataset("modular_arithmetic", split="train", num_samples=40, seed=11)
    op_map = {13: "+", 14: "-", 15: "*"}
    for s in mod_ds.samples:
        tokens = s["inputs"].tolist()
        expr_str = " ".join(op_map[t] if i % 2 == 1 else str(t) for i, t in enumerate(tokens))
        assert int(s["targets"].item()) == (eval(expr_str) % 13)  # noqa: S307

    # 3. sorting
    sort_ds = build_task_dataset("sorting", split="train", num_samples=30, seed=11)
    for s in sort_ds.samples:
        assert s["targets"].tolist() == sorted(s["inputs"].tolist())

    # 4. balanced_parens
    parens_ds = build_task_dataset("balanced_parens", split="val", num_samples=40, seed=11)
    labels = [int(s["targets"].item()) for s in parens_ds.samples]
    assert sum(labels) == 20
    for s in parens_ds.samples:
        valid = is_valid_dyck2(s["inputs"].tolist())
        assert valid == (int(s["targets"].item()) == 1)


def test_task_spec_roundtrip_and_batch_helpers() -> None:
    """Verify TaskSpec serialization, TaskBatch.to(), and yaml config compatibility."""
    with open("configs/cpu_small.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    loaders = build_task_dataloaders("parity_cumulative", config=cfg, ood=True)
    batch = next(iter(loaders["train"]))
    moved = batch.to("cpu")
    assert moved.inputs.device.type == "cpu"
    assert moved.batch_size == cfg["training"]["batch_size"]

    spec = get_task_spec("grid_symbolic", profile="cpu_medium")
    reconstructed = TaskSpec.from_dict(spec.to_dict())
    assert reconstructed == spec

    with pytest.raises(ValueError):
        collate_task_batch([])
