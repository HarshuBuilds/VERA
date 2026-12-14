"""Phase 1 acceptance tests for losses, checkpointing, training, evaluation, and CLI."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
import torch

from vera.cli import main as cli_main
from vera.data.base import TaskBatch, TaskMode
from vera.data.tasks import build_task_dataloaders, get_task_spec
from vera.evaluation import EvalReport, Evaluator
from vera.models.baselines import MLPBaseline, StaticRecursiveModel, UnrolledResNet
from vera.training import (
    CHECKPOINT_SCHEMA_VERSION,
    TaskLossAdapter,
    TrainConfig,
    Trainer,
    compute_binary_f1,
    compute_exact_match,
    compute_token_accuracy,
    load_checkpoint,
    save_checkpoint,
)
from vera.utils.config import load_config
from vera.utils.seed import set_seed


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def test_task_loss_adapter_and_metrics() -> None:
    """TaskLossAdapter handles all 4 TaskModes with masking and computes accurate metrics."""
    adapter = TaskLossAdapter()

    # 1. SEQ2SEQ with padded target IDs out of class bounds when masked out
    seq_logits = torch.tensor(
        [
            [[3.0, 0.0], [0.0, 3.0], [3.0, 0.0]],
            [[0.0, 3.0], [3.0, 0.0], [0.0, 3.0]],
        ],
        dtype=torch.float32,
    )
    seq_targets = torch.tensor([[0, 1, 99], [1, 0, 99]], dtype=torch.long)
    seq_mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=torch.float32)
    seq_batch = TaskBatch(
        inputs=torch.zeros((2, 3), dtype=torch.long),
        attention_mask=seq_mask,
        targets=seq_targets,
        target_mask=seq_mask,
        lengths=torch.tensor([2, 2], dtype=torch.long),
        grid_shape=None,
        task_name="parity_cumulative",
        task_mode=TaskMode.SEQ2SEQ,
    )
    loss = adapter.compute_loss(seq_logits, seq_batch)
    assert torch.isfinite(loss)
    assert loss.item() < 0.1
    assert compute_token_accuracy(seq_logits, seq_targets, seq_mask) == pytest.approx(1.0)
    assert compute_exact_match(seq_logits, seq_targets, seq_mask) == pytest.approx(1.0)

    # 2. SEQ_CLS + binary F1 (balanced_parens)
    cls_logits = torch.tensor(
        [[0.1, 2.0], [2.0, 0.1], [0.1, 2.0], [2.0, 0.1]], dtype=torch.float32
    )
    cls_targets = torch.tensor([1, 0, 0, 1], dtype=torch.long)
    cls_mask = torch.ones((4,), dtype=torch.float32)
    cls_batch = TaskBatch(
        inputs=torch.zeros((4, 5), dtype=torch.long),
        attention_mask=torch.ones((4, 5), dtype=torch.float32),
        targets=cls_targets,
        target_mask=cls_mask,
        lengths=torch.full((4,), 5, dtype=torch.long),
        grid_shape=None,
        task_name="balanced_parens",
        task_mode=TaskMode.SEQ_CLS,
    )
    cls_loss = adapter.compute_loss(cls_logits, cls_batch)
    assert torch.isfinite(cls_loss)
    assert compute_binary_f1(cls_logits, cls_targets, cls_mask) == pytest.approx(0.5)
    cls_metrics = adapter.compute_metrics(
        cls_logits, cls_batch, primary_metric="accuracy", secondary_metrics=("f1",)
    )
    assert cls_metrics["accuracy"] == pytest.approx(0.5)
    assert cls_metrics["f1"] == pytest.approx(0.5)

    # 3. TABULAR
    tab_logits = torch.randn((4, 13))
    tab_targets = torch.randint(0, 13, (4,))
    tab_batch = TaskBatch(
        inputs=torch.randn((4, 1, 3)),
        attention_mask=torch.ones((4, 1), dtype=torch.float32),
        targets=tab_targets,
        target_mask=torch.ones((4,), dtype=torch.float32),
        lengths=torch.ones((4,), dtype=torch.long),
        grid_shape=None,
        task_name="modular_arithmetic_tabular",
        task_mode=TaskMode.TABULAR,
    )
    assert torch.isfinite(adapter.compute_loss(tab_logits, tab_batch))

    # 4. GRID2GRID
    grid_logits = torch.randn((2, 16, 5))
    grid_targets = torch.randint(0, 5, (2, 16))
    grid_batch = TaskBatch(
        inputs=torch.randint(0, 5, (2, 16)),
        attention_mask=torch.ones((2, 16), dtype=torch.float32),
        targets=grid_targets,
        target_mask=torch.ones((2, 16), dtype=torch.float32),
        lengths=torch.full((2,), 16, dtype=torch.long),
        grid_shape=(4, 4),
        task_name="grid_symbolic",
        task_mode=TaskMode.GRID2GRID,
    )
    assert torch.isfinite(adapter.compute_loss(grid_logits, grid_batch))


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Saving and loading checkpoints produces bit-identical logits for all Phase 1 models."""
    cfg = load_config(_repo_root() / "configs" / "cpu_small.yaml")
    set_seed(42)
    spec = get_task_spec("parity_cumulative", profile="cpu_small")
    loaders = build_task_dataloaders("parity_cumulative", config=cfg, seed=42)
    batch = next(iter(loaders["val"]))

    models = [
        StaticRecursiveModel.from_task_spec(spec, cfg),
        MLPBaseline.from_task_spec(spec, cfg),
        UnrolledResNet.from_task_spec(spec, cfg),
    ]

    for idx, model in enumerate(models):
        model.eval()
        with torch.no_grad():
            logits_before = model(batch).logits.clone()

        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        # Take one dummy step so optimizer state is populated
        out = model(batch)
        loss = TaskLossAdapter().compute_loss(out.logits, batch)
        loss.backward()
        opt.step()
        opt.zero_grad()

        model.eval()
        with torch.no_grad():
            logits_after_step = model(batch).logits.clone()

        ckpt_path = tmp_path / f"model_{idx}.pt"
        save_checkpoint(
            path=ckpt_path,
            model=model,
            config=cfg,
            task_spec=spec,
            optimizer=opt,
            epoch=1,
            best_val_loss=float(loss.item()),
            best_val_metric=0.5,
        )

        loaded = load_checkpoint(ckpt_path, restore_rng=False)
        assert loaded["schema_version"] == CHECKPOINT_SCHEMA_VERSION
        assert loaded["topology"] is None
        rebuilt = loaded["model"]
        rebuilt.eval()
        with torch.no_grad():
            logits_reloaded = rebuilt(batch).logits
        assert torch.equal(logits_after_step, logits_reloaded)
        assert not torch.equal(logits_before, logits_reloaded)


def test_resume_training(tmp_path: Path) -> None:
    """Resuming training from a saved checkpoint continues epoch count, optimizer, and history."""
    cfg = load_config(_repo_root() / "configs" / "cpu_small.yaml")
    set_seed(42)
    spec = get_task_spec("parity_cumulative", profile="cpu_small")
    loaders = build_task_dataloaders("parity_cumulative", config=cfg, seed=42)

    train_cfg = TrainConfig.from_vera_config(
        cfg,
        epochs=4,
        checkpoints_dir=str(tmp_path / "ckpts"),
        experiments_dir=str(tmp_path / "exps"),
        run_name="resume_test",
    )
    model = StaticRecursiveModel.from_task_spec(spec, cfg)
    trainer = Trainer(model=model, task_spec=spec, config=cfg, train_config=train_cfg)

    metrics_part1 = trainer.fit(loaders["train"], loaders["val"], epochs=2)
    assert metrics_part1.epochs == [1, 2]
    assert metrics_part1.last_checkpoint_path is not None
    last_ckpt = Path(metrics_part1.last_checkpoint_path)
    assert last_ckpt.is_file()

    # Build a fresh model & trainer and resume up to epoch 4
    model_resumed = StaticRecursiveModel.from_task_spec(spec, cfg)
    trainer_resumed = Trainer(
        model=model_resumed, task_spec=spec, config=cfg, train_config=train_cfg
    )
    metrics_part2 = trainer_resumed.fit(
        loaders["train"], loaders["val"], epochs=4, resume_from=last_ckpt
    )

    assert metrics_part2.epochs == [1, 2, 3, 4]
    assert len(metrics_part2.train_loss) == 4
    assert len(metrics_part2.val_loss) == 4
    assert metrics_part2.val_loss[-1] < metrics_part2.val_loss[0]
    assert metrics_part2.metrics_json_path is not None
    assert Path(metrics_part2.metrics_json_path).is_file()


def test_smoke_train_parity(tmp_path: Path) -> None:
    """cpu_small trains StaticRecursiveModel on parity_cumulative >85% token accuracy cleanly on CPU."""
    cfg = load_config(_repo_root() / "configs" / "cpu_small.yaml")
    set_seed(cfg.project.seed)
    spec = get_task_spec("parity_cumulative", profile="cpu_small")
    loaders = build_task_dataloaders("parity_cumulative", config=cfg, seed=cfg.project.seed)

    model = StaticRecursiveModel.from_task_spec(spec, cfg)
    train_cfg = TrainConfig.from_vera_config(
        cfg,
        epochs=5,
        lr=0.004,
        checkpoints_dir=str(tmp_path / "ckpts"),
        experiments_dir=str(tmp_path / "exps"),
        run_name="smoke_parity",
    )
    trainer = Trainer(model=model, task_spec=spec, config=cfg, train_config=train_cfg)

    t0 = time.perf_counter()
    metrics = trainer.fit(loaders["train"], loaders["val"], epochs=5)
    elapsed_s = time.perf_counter() - t0

    assert elapsed_s < 60.0
    assert metrics.best_checkpoint_path is not None
    assert Path(metrics.best_checkpoint_path).is_file()

    best_loaded = load_checkpoint(metrics.best_checkpoint_path, restore_rng=False)
    evaluator = Evaluator(measure_latency=True, latency_runs=3)
    report = evaluator.evaluate(
        model=best_loaded["model"],
        dataloader=loaders["test"],
        task_spec=spec,
        split="test",
    )
    assert isinstance(report, EvalReport)
    assert report.primary_metric > 0.85
    assert report.active_params <= cfg.model.budget.max_params
    assert report.latency_ms_per_sample > 0.0
    assert report.est_flops > 0
    assert report.peak_rss_mb >= 0.0


def test_cli_inspect_ckpt(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI train, eval, and inspect-ckpt subcommands run end-to-end and emit valid JSON."""
    cfg_path = _repo_root() / "configs" / "cpu_small.yaml"
    ckpts_dir = tmp_path / "ckpts"
    exps_dir = tmp_path / "exps"

    rc_train = cli_main(
        [
            "train",
            "--config",
            str(cfg_path),
            "--task",
            "parity_cumulative",
            "--model",
            "static_recursive",
            "--epochs",
            "1",
            "--seed",
            "42",
            "--run-name",
            "cli_smoke",
            "--checkpoints-dir",
            str(ckpts_dir),
            "--experiments-dir",
            str(exps_dir),
            "--json",
        ]
    )
    assert rc_train == 0
    train_out = json.loads(capsys.readouterr().out)
    ckpt_file = train_out["best_checkpoint_path"]
    assert ckpt_file and Path(ckpt_file).is_file()

    rc_inspect = cli_main(["inspect-ckpt", "--checkpoint", ckpt_file, "--json"])
    assert rc_inspect == 0
    inspect_out = json.loads(capsys.readouterr().out)
    assert inspect_out["schema_version"] == CHECKPOINT_SCHEMA_VERSION
    assert inspect_out["model_type"] == "StaticRecursiveModel"
    assert inspect_out["task_name"] == "parity_cumulative"
    assert inspect_out["epoch"] == 1
    assert inspect_out["has_topology"] is False

    rc_eval = cli_main(["eval", "--checkpoint", ckpt_file, "--split", "test", "--json"])
    assert rc_eval == 0
    eval_out = json.loads(capsys.readouterr().out)
    assert eval_out["task_name"] == "parity_cumulative"
    assert eval_out["split"] == "test"
    assert eval_out["active_params"] > 0
