"""V2 tests for 5-split isolation, DatasetManifest, Benchmarks A-F specs, and reference verifiers."""

from __future__ import annotations

import pytest
import torch

from vera.data import (
    GRID_REGIMES,
    DatasetManifest,
    TaskBatch,
    TaskMode,
    build_modular_arithmetic_tabular_dataset,
    build_task_dataloaders,
    build_task_dataset,
    compute_dataset_sha256,
    get_task_spec,
    verify_copy_reverse,
    verify_cumulative_parity,
    verify_dataset,
    verify_dyck2,
    verify_grid_transform,
    verify_modular_expr,
    verify_sample,
    verify_sorting,
)

V2_BENCHMARKS = (
    "parity_cumulative",
    "balanced_parens",
    "sorting",
    "sequence_copy_reverse",
    "modular_arithmetic",
    "grid_symbolic",
)


def _sample_key(sample: dict) -> tuple:
    return tuple(sample["inputs"].reshape(-1).tolist())


# ---------------------------------------------------------------------------
# Category 1: 5-Split Dataset Determinism, Manifests, & Isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_name", V2_BENCHMARKS)
def test_five_split_determinism_and_zero_overlap(task_name: str) -> None:
    """5-split dataloaders emit disjoint train/evo_val/hparam_val/final_test/ood_test splits."""
    cfg = {
        "project": {"profile": "cpu_small", "seed": 42},
        "runtime": {"num_workers": 0},
        "training": {"batch_size": 16},
        "data": {
            "five_split": True,
            "v2_mode": True,
            "train_samples": 60,
            "evo_val_samples": 32,
            "hparam_val_samples": 32,
            "final_test_samples": 32,
            "ood_test_samples": 32,
        },
    }
    loaders_a = build_task_dataloaders(task_name, config=cfg, seed=42, ood=True)
    loaders_b = build_task_dataloaders(task_name, config=cfg, seed=42, ood=True)

    expected_splits = {"train", "evo_val", "hparam_val", "final_test", "ood_test"}
    assert set(loaders_a.keys()) == expected_splits

    split_keys: dict[str, set[tuple]] = {}
    for split_name in expected_splits:
        ds_a = loaders_a[split_name].dataset
        ds_b = loaders_b[split_name].dataset

        assert ds_a.manifest is not None
        assert ds_b.manifest is not None
        assert ds_a.manifest.generator_version == "2.0.0"
        assert ds_a.manifest.task_name == task_name
        assert ds_a.manifest.split == split_name
        assert ds_a.manifest.num_samples == len(ds_a)
        assert ds_a.manifest.dataset_sha256 == ds_b.manifest.dataset_sha256
        assert DatasetManifest.from_dict(ds_a.manifest.to_dict()) == ds_a.manifest

        split_keys[split_name] = {_sample_key(s) for s in ds_a.samples}

    split_list = list(expected_splits)
    for i in range(len(split_list)):
        for j in range(i + 1, len(split_list)):
            s1, s2 = split_list[i], split_list[j]
            assert split_keys[s1].isdisjoint(split_keys[s2]), f"{task_name}: overlap {s1} vs {s2}"


def test_five_split_standalone_dataset_disjoint_and_sha_sensitivity() -> None:
    """Standalone build_task_dataset splits are disjoint and SHA-256 changes on corruption."""
    splits = ("train", "evo_val", "hparam_val", "final_test", "ood_test")
    datasets = {
        s: build_task_dataset("parity_cumulative", split=s, num_samples=50, seed=99, v2_mode=True)
        for s in splits
    }
    key_sets = {s: {_sample_key(x) for x in ds.samples} for s, ds in datasets.items()}
    for i, s1 in enumerate(splits):
        for s2 in splits[i + 1 :]:
            assert key_sets[s1].isdisjoint(key_sets[s2])

    # SHA-256 stability & sensitivity
    orig_samples = datasets["final_test"].samples
    orig_sha = compute_dataset_sha256(orig_samples)
    assert orig_sha == datasets["final_test"].manifest.dataset_sha256

    corrupted = [dict(s) for s in orig_samples]
    corrupted[0]["targets"] = corrupted[0]["targets"].clone()
    corrupted[0]["targets"][0] ^= 1
    assert compute_dataset_sha256(corrupted) != orig_sha


def test_ood_hash_isolation_when_lengths_overlap() -> None:
    """Even when ood_lengths overlaps ID lengths, ood_test stays strictly disjoint from ID splits."""
    cfg = {
        "project": {"profile": "cpu_small", "seed": 7},
        "training": {"batch_size": 16},
        "data": {
            "five_split": True,
            "train_samples": 80,
            "evo_val_samples": 40,
            "hparam_val_samples": 40,
            "final_test_samples": 40,
            "ood_test_samples": 40,
        },
    }
    loaders = build_task_dataloaders(
        "parity_cumulative",
        config=cfg,
        seed=7,
        ood=True,
        ood_lengths=[10, 12],
    )
    id_keys: set[tuple] = set()
    for split in ("train", "evo_val", "hparam_val", "final_test"):
        id_keys.update(_sample_key(s) for s in loaders[split].dataset.samples)
    ood_keys = {_sample_key(s) for s in loaders["ood_test"].dataset.samples}
    assert id_keys.isdisjoint(ood_keys)


# ---------------------------------------------------------------------------
# Category 2: Benchmark A-F V2 Generators & Independent Reference Verifiers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_name", V2_BENCHMARKS)
def test_reference_verifiers_match_all_v2_generated_samples(task_name: str) -> None:
    """Every generated ID and OOD sample passes its independent pure-Python verifier."""
    for split in ("train", "evo_val", "hparam_val", "final_test", "ood_test"):
        ds = build_task_dataset(task_name, split=split, num_samples=48, seed=42, v2_mode=True)
        passed, total = verify_dataset(ds)
        assert total == 48
        assert passed == total, f"{task_name} ({split}) failed {total - passed}/{total} samples"


def test_benchmark_a_parity_v2_lengths_and_verifier_corruption() -> None:
    """Benchmark A covers L=8..16 ID, OOD up to L=128, and catches target corruption."""
    id_ds = build_task_dataset("parity_cumulative", split="train", num_samples=60, seed=42, v2_mode=True)
    assert all(8 <= s["length"] <= 16 for s in id_ds.samples)

    ood_ds = build_task_dataset("parity_cumulative", split="ood_test", num_samples=80, seed=42, v2_mode=True)
    assert {s["length"] for s in ood_ds.samples}.issubset({20, 28, 36, 48, 64, 96, 128})

    l128 = build_task_dataset(
        "parity_cumulative", split="ood_test", num_samples=16, seed=42, v2_mode=True, length_override=128
    )
    assert all(s["length"] == 128 for s in l128.samples)
    assert verify_dataset(l128) == (16, 16)

    sample = l128.samples[0]
    bad_tgt = sample["targets"].clone()
    bad_tgt[-1] ^= 1
    assert not verify_cumulative_parity(sample["inputs"], bad_tgt, sample["target_mask"])


def test_benchmark_b_balanced_parens_v2_depths_l128_and_verifier() -> None:
    """Benchmark B covers L=4..24 ID, OOD up to L=128, deep nesting, and Dyck-2 verifier."""
    id_ds = build_task_dataset("balanced_parens", split="train", num_samples=60, seed=17, v2_mode=True)
    assert all(4 <= s["length"] <= 24 for s in id_ds.samples)

    l128 = build_task_dataset(
        "balanced_parens", split="ood_test", num_samples=24, seed=17, v2_mode=True, length_override=128
    )
    assert all(s["length"] == 128 for s in l128.samples)
    assert verify_dataset(l128) == (24, 24)

    max_depths = [verify_dyck2(s["inputs"])[1] for s in l128.samples if int(s["targets"].item()) == 1]
    assert max(max_depths) >= 8

    # Corruption check: flip label
    sample = dict(l128.samples[0])
    sample["targets"] = torch.tensor(1 - int(sample["targets"].item()), dtype=torch.int64)
    assert not verify_sample("balanced_parens", sample)


def test_benchmark_c_sorting_v2_unique_and_repeated_stratification() -> None:
    """Benchmark C stratifies unique vs repeated sequences and catches non-multiset outputs."""
    id_ds = build_task_dataset("sorting", split="train", num_samples=60, seed=5, v2_mode=True)
    assert all(5 <= s["length"] <= 16 for s in id_ds.samples)
    has_unique = any(not s["has_duplicates"] for s in id_ds.samples)
    has_repeated = any(s["has_duplicates"] for s in id_ds.samples)
    assert has_unique and has_repeated

    ood_ds = build_task_dataset("sorting", split="ood_test", num_samples=48, seed=5, v2_mode=True)
    assert {s["length"] for s in ood_ds.samples}.issubset({24, 32, 48, 64})
    assert verify_dataset(ood_ds) == (48, 48)

    # Sorted but wrong multiset must fail verify_sorting
    s0 = id_ds.samples[0]
    bad_sorted = s0["targets"].clone()
    bad_sorted[0] = bad_sorted[-1]
    bad_sorted, _ = torch.sort(bad_sorted)
    if not torch.equal(bad_sorted, s0["targets"]):
        assert not verify_sorting(s0["inputs"], bad_sorted)


def test_benchmark_d_copy_reverse_v2_unseen_combos_and_l128() -> None:
    """Benchmark D enforces held-out pairs in final_test/ood_test and reaches total L=128."""
    train_ds = build_task_dataset("sequence_copy_reverse", split="train", num_samples=80, seed=11, v2_mode=True)
    evo_ds = build_task_dataset("sequence_copy_reverse", split="evo_val", num_samples=40, seed=11, v2_mode=True)
    final_ds = build_task_dataset("sequence_copy_reverse", split="final_test", num_samples=40, seed=11, v2_mode=True)

    assert all(10 <= s["length"] <= 34 for s in train_ds.samples)
    assert all(not s["has_held_out_pair"] for s in train_ds.samples)
    assert all(not s["has_held_out_pair"] for s in evo_ds.samples)
    assert any(s["has_held_out_pair"] for s in final_ds.samples)

    l128 = build_task_dataset(
        "sequence_copy_reverse", split="ood_test", num_samples=16, seed=11, v2_mode=True, length_override=128
    )
    assert all(s["length"] == 128 for s in l128.samples)
    assert verify_dataset(l128) == (16, 16)

    s0 = l128.samples[0]
    bad_tgt = s0["targets"].clone()
    bad_tgt[-1] = 2 if bad_tgt[-1] != 2 else 3
    assert not verify_copy_reverse(s0["inputs"], bad_tgt, s0["target_mask"])


def test_benchmark_e_modular_arithmetic_precedence_and_tabular() -> None:
    """Benchmark E tests AST precedence, simple vs difficult tiers, OOD 6-7 ops, and TABULAR mode."""
    # Explicit precedence check: 2 + 3 * 4 mod 13 = 14 mod 13 = 1 (not (2+3)*4 = 7)
    assert verify_modular_expr([2, 13, 3, 15, 4], mod=13) == 1
    assert verify_modular_expr([2, 14, 5, 15, 3], mod=13) == (2 - 15) % 13

    id_ds = build_task_dataset("modular_arithmetic", split="train", num_samples=60, seed=42, v2_mode=True)
    difficulties = {s["difficulty"] for s in id_ds.samples}
    assert difficulties == {"simple", "difficult"}
    assert all(1 <= s["num_ops"] <= 5 for s in id_ds.samples)

    ood_ds = build_task_dataset("modular_arithmetic", split="ood_test", num_samples=40, seed=42, v2_mode=True)
    assert {s["num_ops"] for s in ood_ds.samples}.issubset({6, 7})
    assert verify_dataset(ood_ds) == (40, 40)

    # Diagnostic TaskMode.TABULAR coverage
    tab_spec = get_task_spec("modular_arithmetic_tabular")
    assert tab_spec.task_mode == TaskMode.TABULAR
    tab_ds = build_modular_arithmetic_tabular_dataset(split="train", num_samples=40, seed=42)
    assert verify_dataset(tab_ds) == (40, 40)
    tab_loaders = build_task_dataloaders(
        "modular_arithmetic_tabular",
        config={"training": {"batch_size": 8}, "data": {"train_samples": 32, "evo_val_samples": 16, "hparam_val_samples": 16, "final_test_samples": 16}},
        seed=42,
        five_split=True,
        ood=True,
    )
    tab_batch: TaskBatch = next(iter(tab_loaders["train"]))
    assert tab_batch.task_mode == TaskMode.TABULAR
    assert tab_batch.inputs.shape == (8, 1, 3)


def test_benchmark_f_grid_symbolic_all_4_regimes_and_corruption() -> None:
    """Benchmark F covers 4x4/5x5 ID, 6x6/7x7 OOD across all 4 regimes and detects corruptions."""
    small_id = build_task_dataset("grid_symbolic", split="train", num_samples=40, seed=42, profile="cpu_small", v2_mode=True)
    med_ood = build_task_dataset("grid_symbolic", split="ood_test", num_samples=40, seed=42, profile="cpu_medium", v2_mode=True)

    assert small_id.spec.grid_shape == (4, 4)
    assert med_ood.spec.grid_shape == (7, 7)

    regimes_seen = {s["regime"] for s in small_id.samples}
    assert regimes_seen == set(GRID_REGIMES)
    assert verify_dataset(small_id) == (40, 40)
    assert verify_dataset(med_ood) == (40, 40)

    # Corrupt one cell for each of the 4 regimes and assert verify_grid_transform catches it
    seen_tested: set[str] = set()
    for s in small_id.samples:
        regime = s["regime"]
        if regime in seen_tested:
            continue
        seen_tested.add(regime)
        h, w = s["grid_shape"]
        grid_in = s["inputs"].view(h, w)
        grid_out = s["targets"].view(h, w).clone()
        assert verify_grid_transform(grid_in, regime, grid_out)
        grid_out[0, 0] = (int(grid_out[0, 0].item()) + 1) % 5
        assert not verify_grid_transform(grid_in, regime, grid_out)
    assert seen_tested == set(GRID_REGIMES)
