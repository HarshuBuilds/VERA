"""Phase 3 end-to-end integration tests for Trainer + SelfEvolutionController + checkpoint resume."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from vera.data.tasks import build_task_dataloaders, get_task_spec
from vera.evolution import ContributionTracker, SelfEvolutionController
from vera.models.vera_model import VERAModel
from vera.training import TrainConfig, Trainer, load_checkpoint
from vera.utils.config import load_config
from vera.utils.profiling import count_active_params
from vera.utils.seed import set_seed


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def test_end_to_end_evolution_run(tmp_path: Path) -> None:
    """Run VERAModel + SelfEvolutionController + ContributionTracker >=10 epochs, save/load & resume."""
    cfg = load_config(_repo_root() / "configs" / "cpu_small.yaml")
    cfg.training.batch_size = 64
    cfg.evolution.warmup_epochs = 2
    cfg.evolution.interval_epochs = 3
    cfg.evolution.trial_steps = 15
    cfg.evolution.ablation_probe_batches = 2

    set_seed(cfg.project.seed)
    spec = get_task_spec("grid_symbolic", profile="cpu_small")
    loaders = build_task_dataloaders("grid_symbolic", config=cfg, seed=cfg.project.seed)

    model = VERAModel.from_task_spec(spec, cfg)
    tracker = ContributionTracker(utility_weights=cfg.evolution.utility_weights)
    controller = SelfEvolutionController(config=cfg)

    train_cfg = TrainConfig.from_vera_config(
        cfg,
        epochs=10,
        checkpoints_dir=str(tmp_path / "ckpts"),
        experiments_dir=str(tmp_path / "exps"),
        run_name="e2e_evo_grid",
        save_checkpoints=True,
        save_json_logs=True,
    )
    trainer = Trainer(
        model=model,
        task_spec=spec,
        config=cfg,
        train_config=train_cfg,
        evolution_controller=controller,
        contribution_tracker=tracker,
        track_every_n_batches=8,
    )

    metrics = trainer.fit(loaders["train"], loaders["val"], epochs=10)

    # 1. Verify >= 2 evolution cycles logged & JSONL written
    assert len(metrics.epochs) == 10
    assert len(metrics.evolution_history) >= 2
    assert len(metrics.node_count) == 10
    assert len(metrics.active_params) == 10
    assert metrics.evolution_log_path is not None
    evo_log = Path(metrics.evolution_log_path)
    assert evo_log.is_file()
    jsonl_lines = [json.loads(line) for line in evo_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(jsonl_lines) == len(metrics.evolution_history)

    # 2. Verify resource & structural bounds respected
    assert all(p <= cfg.model.budget.max_params for p in metrics.active_params)
    assert all(cfg.model.graph.min_nodes <= n <= cfg.model.graph.max_nodes for n in metrics.node_count)
    assert count_active_params(model) <= cfg.model.budget.max_params
    assert cfg.model.graph.min_nodes <= len(model.graph.nodes) <= cfg.model.graph.max_nodes
    assert model.graph.has_path_in_to_out()

    # 3. Verify checkpoint preserves evolution_history, topology, and optimizer_stable_state
    assert metrics.last_checkpoint_path is not None
    last_ckpt = Path(metrics.last_checkpoint_path)
    assert last_ckpt.is_file()

    loaded = load_checkpoint(last_ckpt, restore_rng=False)
    assert len(loaded["evolution_history"]) == len(metrics.evolution_history)
    assert loaded["topology"] == model.serialize_topology()
    stable_opt = loaded["payload"]["optimizer_stable_state"]
    assert len(stable_opt.get("state_by_name", {})) > 0

    model.eval()
    loaded["model"].eval()
    sample_batch = next(iter(loaders["val"]))
    with torch.no_grad():
        assert torch.equal(model(sample_batch).logits, loaded["model"](sample_batch).logits)

    # 4. Resume training cleanly for 2 more epochs
    resumed_model = VERAModel.from_task_spec(spec, cfg)
    resumed_tracker = ContributionTracker(utility_weights=cfg.evolution.utility_weights)
    resumed_ctrl = SelfEvolutionController(config=cfg)
    resumed_trainer = Trainer(
        model=resumed_model,
        task_spec=spec,
        config=cfg,
        train_config=train_cfg,
        evolution_controller=resumed_ctrl,
        contribution_tracker=resumed_tracker,
        track_every_n_batches=8,
    )
    resumed_metrics = resumed_trainer.fit(
        loaders["train"], loaders["val"], epochs=12, resume_from=last_ckpt
    )
    assert resumed_metrics.epochs == list(range(1, 13))
    assert len(resumed_metrics.evolution_history) >= len(metrics.evolution_history)
    assert all(torch.isfinite(torch.tensor(resumed_metrics.val_loss)))
