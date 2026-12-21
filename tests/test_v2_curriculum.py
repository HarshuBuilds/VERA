"""Category 15 tests: V2.0.5 difficulty-aware curriculum learning & zero leakage."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from vera.data import (
    CurriculumStage,
    build_stage_indices,
    build_task_dataset,
    collate_task_batch,
    get_curriculum_stages,
    get_task_spec,
    tag_sample_difficulty,
)
from vera.models.baselines import SmallGRUBaseline
from vera.training import CurriculumScheduler, TrainConfig, Trainer

BENCHMARKS_A_TO_F = (
    "parity_cumulative",
    "balanced_parens",
    "sorting",
    "sequence_copy_reverse",
    "modular_arithmetic",
    "grid_symbolic",
)


@pytest.mark.parametrize("task_name", BENCHMARKS_A_TO_F)
def test_curriculum_stages_and_nontrivial_tagging(task_name: str) -> None:
    stages = get_curriculum_stages(task_name)
    assert len(stages) == 3
    assert [s.stage_idx for s in stages] == [0, 1, 2]
    for stage in stages:
        assert isinstance(stage, CurriculumStage)
        assert stage.name
        assert stage.description
        assert 0.0 < stage.mastery_threshold <= 1.0
        assert stage.max_epochs_in_stage >= 1

    dataset = build_task_dataset(
        task_name,
        split="train",
        num_samples=240,
        seed=42,
        v2_mode=True,
    )
    tags = [tag_sample_difficulty(task_name, sample) for sample in dataset.samples]
    assert set(tags).issubset({0, 1, 2})
    assert len(set(tags)) == 3, f"Expected non-trivial 3-stage tagging for {task_name}, got {set(tags)}"

    # Verify tag_sample_difficulty never reads sample['targets'].
    probe = dict(dataset.samples[0])
    probe_no_target = {k: v for k, v in probe.items() if k != "targets"}
    assert tag_sample_difficulty(task_name, probe) == tag_sample_difficulty(
        task_name, probe_no_target
    )


def test_curriculum_scheduler_mastery_min_epochs_and_max_epochs() -> None:
    stages = [
        CurriculumStage(0, "s0", "stage 0", mastery_threshold=0.80, max_epochs_in_stage=3),
        CurriculumStage(1, "s1", "stage 1", mastery_threshold=0.85, max_epochs_in_stage=2),
        CurriculumStage(2, "s2", "stage 2", mastery_threshold=0.90, max_epochs_in_stage=5),
    ]
    sched = CurriculumScheduler(
        task_name="parity_cumulative",
        stages=stages,
        replay_ratio=0.20,
        patience_epochs=2,
        min_stage_epochs=2,
        seed=7,
    )

    # Epoch 1: mastery met, but min_stage_epochs=2 guards against early advance.
    rec1 = sched.step(epoch=1, dev_metric=0.95, split_name="evo_val")
    assert rec1["stage"] == 0
    assert rec1["stage_name"] == "s0"
    assert rec1["advanced"] is False
    assert rec1["reason"] == "hold"
    assert sched.current_stage_idx == 0

    # Epoch 2: mastery met and min_stage_epochs satisfied -> advance to stage 1.
    rec2 = sched.step(epoch=2, dev_metric=0.82, split_name="evo_val")
    assert rec2["stage"] == 0
    assert rec2["advanced"] is True
    assert rec2["reason"] == "mastery"
    assert sched.current_stage_idx == 1

    # Stage 1: below mastery for 2 epochs -> forced advance on max_epochs_in_stage=2.
    rec3 = sched.step(epoch=3, dev_metric=0.50, split_name="evo_val")
    assert rec3["stage"] == 1
    assert rec3["advanced"] is False
    rec4 = sched.step(epoch=4, dev_metric=0.55, split_name="evo_val")
    assert rec4["stage"] == 1
    assert rec4["advanced"] is True
    assert rec4["reason"] == "max_epochs"
    assert sched.current_stage_idx == 2

    # Final stage never advances further.
    rec5 = sched.step(epoch=5, dev_metric=0.99, split_name="evo_val")
    assert rec5["stage"] == 2
    assert rec5["advanced"] is False
    assert rec5["reason"] == "final_stage"
    assert len(sched.history) == 5


def test_replay_ratio_determinism_and_sparse_fallback() -> None:
    dataset = build_task_dataset(
        "parity_cumulative",
        split="train",
        num_samples=180,
        seed=42,
        v2_mode=True,
    )
    idx_a = build_stage_indices(
        "parity_cumulative", dataset, current_stage=2, replay_ratio=0.20, seed=123
    )
    idx_b = build_stage_indices(
        "parity_cumulative", dataset, current_stage=2, replay_ratio=0.20, seed=123
    )
    assert idx_a == idx_b
    assert len(idx_a) > 0

    stage_tags = [tag_sample_difficulty("parity_cumulative", dataset[i]) for i in idx_a]
    assert 2 in stage_tags
    assert any(t < 2 for t in stage_tags), "Expected earlier-stage anti-forgetting replay samples."

    # Sparse single-sample dataset must still yield non-empty indices for every stage.
    tiny = build_task_dataset(
        "parity_cumulative",
        split="train",
        num_samples=1,
        seed=42,
        v2_mode=True,
    )
    for stage in (0, 1, 2):
        tiny_indices = build_stage_indices(
            "parity_cumulative", tiny, current_stage=stage, replay_ratio=0.20, seed=42
        )
        assert tiny_indices == [0]


@pytest.mark.parametrize("forbidden_split", ["final_test", "ood_test", "test"])
def test_zero_leakage_guard_rejects_test_splits(forbidden_split: str) -> None:
    ds = build_task_dataset(
        "parity_cumulative",
        split=forbidden_split,
        num_samples=16,
        seed=42,
        v2_mode=True,
    )
    with pytest.raises(ValueError, match="Zero-leakage guard"):
        build_stage_indices("parity_cumulative", ds, current_stage=0)

    sched = CurriculumScheduler("parity_cumulative", seed=42)
    with pytest.raises(ValueError, match="Zero-leakage guard"):
        sched.build_stage_dataloader(ds, batch_size=4, epoch=1)

    with pytest.raises(ValueError, match="Zero-leakage guard"):
        sched.step(epoch=1, dev_metric=0.95, split_name=forbidden_split)


def test_curriculum_scheduler_state_dict_roundtrip() -> None:
    sched = CurriculumScheduler(
        task_name="sorting",
        replay_ratio=0.25,
        patience_epochs=3,
        min_stage_epochs=2,
        seed=99,
    )
    sched.step(epoch=1, dev_metric=0.40, split_name="evo_val")
    sched.step(epoch=2, dev_metric=0.95, split_name="evo_val")
    sched.step(epoch=3, dev_metric=0.60, split_name="evo_val")

    state = sched.state_dict()
    restored = CurriculumScheduler("parity_cumulative", seed=0)
    restored.load_state_dict(state)

    assert restored.state_dict() == state
    assert restored.task_name == "sorting"
    assert restored.current_stage_idx == 1
    assert restored.epochs_in_stage == 1
    assert len(restored.history) == 3


def test_trainer_fit_smoke_with_curriculum_scheduler(tmp_path: Path) -> None:
    torch.manual_seed(42)
    task_name = "parity_cumulative"
    spec = get_task_spec(task_name)

    train_ds = build_task_dataset(task_name, split="train", num_samples=64, seed=42, v2_mode=True)
    evo_ds = build_task_dataset(task_name, split="evo_val", num_samples=32, seed=42, v2_mode=True)
    val_ds = build_task_dataset(task_name, split="hparam_val", num_samples=32, seed=42, v2_mode=True)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collate_task_batch)
    evo_loader = DataLoader(evo_ds, batch_size=16, shuffle=False, collate_fn=collate_task_batch)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, collate_fn=collate_task_batch)

    model = SmallGRUBaseline(
        input_kind=spec.input_kind,
        output_dim=spec.output_dim,
        task_mode=spec.task_mode,
        hidden_dim=24,
        num_layers=1,
        vocab_size=spec.vocab_size,
        input_dim=spec.input_dim,
        pos_mode=spec.pos_mode,
    )
    cfg = TrainConfig(
        epochs=3,
        lr=3e-3,
        device="cpu",
        seed=42,
        checkpoints_dir=str(tmp_path / "ckpts"),
        experiments_dir=str(tmp_path / "exps"),
        save_checkpoints=True,
        save_json_logs=False,
        run_name="curr_smoke",
    )
    sched = CurriculumScheduler(
        task_name=task_name,
        stages=[
            CurriculumStage(0, "short", "L<=8", mastery_threshold=0.99, max_epochs_in_stage=1),
            CurriculumStage(1, "medium", "L<=12", mastery_threshold=0.99, max_epochs_in_stage=2),
            CurriculumStage(2, "full", "L<=16", mastery_threshold=0.99, max_epochs_in_stage=5),
        ],
        replay_ratio=0.20,
        min_stage_epochs=1,
        seed=42,
    )
    trainer = Trainer(model=model, task_spec=spec, config=cfg, curriculum_scheduler=sched)
    metrics = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        evo_val_loader=evo_loader,
        epochs=3,
    )

    assert len(metrics.epochs) == 3
    assert len(metrics.curriculum_history) == 3
    assert metrics.curriculum_history[0]["stage"] == 0
    assert metrics.curriculum_history[0]["advanced"] is True
    assert metrics.curriculum_history[0]["reason"] == "max_epochs"
    assert metrics.curriculum_history[1]["stage"] == 1
    assert trainer.curriculum_state is not None
    assert trainer.curriculum_state["current_stage_idx"] == 2


def test_build_stage_indices_sample_budget_matching() -> None:
    dataset = build_task_dataset(
        "parity_cumulative",
        split="train",
        num_samples=240,
        seed=42,
        v2_mode=True,
    )
    for stage in (0, 1, 2):
        matched_a = build_stage_indices(
            "parity_cumulative",
            dataset,
            current_stage=stage,
            replay_ratio=0.20,
            seed=42 + stage,
            match_full_size=True,
        )
        matched_b = build_stage_indices(
            "parity_cumulative",
            dataset,
            current_stage=stage,
            replay_ratio=0.20,
            seed=42 + stage,
            match_full_size=True,
        )
        assert matched_a == matched_b
        assert len(matched_a) == len(dataset)
        tags = [tag_sample_difficulty("parity_cumulative", dataset[i]) for i in matched_a]
        assert stage in tags
        if stage > 0:
            earlier_count = sum(1 for t in tags if t < stage)
            assert earlier_count == int(round(len(dataset) * 0.20))

    # Legacy subset mode remains available when match_full_size=False.
    subset_s0 = build_stage_indices(
        "parity_cumulative",
        dataset,
        current_stage=0,
        replay_ratio=0.20,
        seed=42,
        match_full_size=False,
    )
    assert 0 < len(subset_s0) < len(dataset)

    # Explicit target_size overrides dataset length deterministically.
    explicit = build_stage_indices(
        "parity_cumulative",
        dataset,
        current_stage=1,
        replay_ratio=0.25,
        seed=7,
        target_size=100,
    )
    assert len(explicit) == 100
    explicit_tags = [tag_sample_difficulty("parity_cumulative", dataset[i]) for i in explicit]
    assert sum(1 for t in explicit_tags if t < 1) == 25
    assert sum(1 for t in explicit_tags if t == 1) == 75
    assert build_stage_indices("parity_cumulative", dataset, current_stage=0, target_size=0) == []
    with pytest.raises(ValueError, match="target_size"):
        build_stage_indices("parity_cumulative", dataset, current_stage=0, target_size=-1)
