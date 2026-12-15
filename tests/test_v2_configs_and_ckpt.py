"""V2 tests for configs, 250k/100k param budgets, checkpoint v2.0/v1.0, resume determinism, and Audit A4."""

from __future__ import annotations

from pathlib import Path
import warnings

import pytest
import torch
import yaml

from vera.data.tasks import build_task_dataloaders, get_task_spec
from vera.evaluation.benchmarks import _execute_single_run
from vera.evaluation.evaluator import Evaluator
from vera.evolution.controller import EvolutionDecision, SelfEvolutionController
from vera.models.baselines import (
    MLPBaseline,
    SmallGRUBaseline,
    SmallTransformerBaseline,
    StaticRecursiveModel,
    UnrolledResNet,
)
from vera.models.vera_model import VERAModel
from vera.training import (
    CHECKPOINT_SCHEMA_VERSION,
    TaskLossAdapter,
    TrainConfig,
    Trainer,
    inspect_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from vera.utils.config import load_config
from vera.utils.profiling import count_active_params, count_total_params
from vera.utils.seed import set_seed


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Category 3: Config Validation & V2 Experiments Suite Parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("profile_file", ["v2_cpu_small.yaml", "v2_cpu_medium.yaml"])
def test_v2_cpu_configs_validate_cleanly(profile_file: str) -> None:
    """v2_cpu_small.yaml and v2_cpu_medium.yaml validate via load_config with V2 settings."""
    cfg_path = _repo_root() / "configs" / profile_file
    cfg = load_config(cfg_path)

    assert cfg.runtime.device == "cpu"
    assert cfg.data.five_split is True
    assert cfg.data.v2_mode is True
    assert cfg.paths.checkpoints_dir == "checkpoints/v2"
    assert cfg.paths.experiments_dir == "experiments/v2"
    assert cfg.paths.results_dir == "results/v2"
    assert cfg.model.budget.max_params <= 250_000


def test_v2_experiments_yaml_parses_all_benchmarks_and_seeds() -> None:
    """configs/v2_experiments.yaml parses cleanly with Benchmarks A-F, 5 seeds, and 6 models."""
    exp_path = _repo_root() / "configs" / "v2_experiments.yaml"
    raw = yaml.safe_load(exp_path.read_text(encoding="utf-8"))

    assert isinstance(raw, dict)
    assert raw["suite"]["seeds"] == [42, 123, 456, 789, 2026]
    assert raw["suite"]["max_params"] == 250_000
    assert raw["suite"]["preferred_active_params"] == 100_000
    assert raw["suite"]["five_split"] is True
    assert raw["suite"]["v2_mode"] is True

    expected_tasks = {
        "parity_cumulative",
        "balanced_parens",
        "sorting",
        "sequence_copy_reverse",
        "modular_arithmetic",
        "grid_symbolic",
    }
    assert set(raw["tasks"].keys()) == expected_tasks

    expected_models = {
        "vera_full",
        "mlp_baseline",
        "unrolled_resnet",
        "static_recursive",
        "small_gru",
        "small_transformer",
    }
    assert set(raw["models"].keys()) == expected_models
    assert "vera_full" in raw["ablations"]


# ---------------------------------------------------------------------------
# Category 16: Parameter Budget Compliance (<=250k all 6, <=100k VERA active)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("profile_file", ["v2_cpu_small.yaml", "v2_cpu_medium.yaml"])
@pytest.mark.parametrize("task_name", ["parity_cumulative", "sorting", "grid_symbolic"])
def test_all_six_model_families_within_v2_param_budget(
    profile_file: str, task_name: str
) -> None:
    """All 6 model families stay <=250k params and VERAModel active params <=100k."""
    cfg = load_config(_repo_root() / "configs" / profile_file)
    spec = get_task_spec(task_name, profile=cfg.project.profile)

    models = {
        "VERAModel": VERAModel.from_task_spec(
            spec, cfg, halting_mode=cfg.computation.halting_mode
        ),
        "StaticRecursiveModel": StaticRecursiveModel.from_task_spec(spec, cfg),
        "MLPBaseline": MLPBaseline.from_task_spec(spec, cfg),
        "UnrolledResNet": UnrolledResNet.from_task_spec(spec, cfg),
        "SmallGRUBaseline": SmallGRUBaseline.from_task_spec(spec, cfg),
        "SmallTransformerBaseline": SmallTransformerBaseline.from_task_spec(spec, cfg),
    }

    for name, model in models.items():
        active_p = count_active_params(model)
        total_p = count_total_params(model)
        assert active_p <= 250_000, f"{profile_file}/{task_name}/{name} active={active_p}"
        assert total_p <= 250_000, f"{profile_file}/{task_name}/{name} total={total_p}"

    vera_active = count_active_params(models["VERAModel"])
    assert vera_active <= 100_000, (
        f"{profile_file}/{task_name} VERAModel active={vera_active} > 100_000"
    )


# ---------------------------------------------------------------------------
# Category 17: Checkpoint Schema v2.0 Roundtrip, Resume Determinism, V1.0 Shim
# ---------------------------------------------------------------------------


def test_v2_checkpoint_roundtrip_vera_gru_transformer(tmp_path: Path) -> None:
    """Schema v2.0 save/load yields bit-identical logits for VERA, GRU, and Transformer."""
    cfg = load_config(_repo_root() / "configs" / "v2_cpu_small.yaml")
    cfg.data.train_samples = 32
    cfg.data.evo_val_samples = 16
    cfg.data.hparam_val_samples = 16
    cfg.data.final_test_samples = 16
    cfg.data.ood_test_samples = 16
    set_seed(42)
    spec = get_task_spec("parity_cumulative", profile=cfg.project.profile)
    loaders = build_task_dataloaders("parity_cumulative", config=cfg, seed=42)
    batch = next(iter(loaders["hparam_val"]))

    models = [
        VERAModel.from_task_spec(spec, cfg, halting_mode="hybrid"),
        SmallGRUBaseline.from_task_spec(spec, cfg),
        SmallTransformerBaseline.from_task_spec(spec, cfg),
    ]

    for idx, model in enumerate(models):
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        out = model(batch)
        loss = TaskLossAdapter().compute_loss(out.logits, batch)
        loss.backward()
        opt.step()
        opt.zero_grad()

        model.eval()
        with torch.no_grad():
            logits_expected = model(batch).logits.clone()

        ckpt_path = tmp_path / f"v2_ckpt_{idx}.pt"
        manifests = {"train": {"split": "train", "dataset_sha256": "abc123"}}
        curriculum_state = {"stage": 2, "max_len": 12}
        save_checkpoint(
            path=ckpt_path,
            model=model,
            config=cfg,
            task_spec=spec,
            optimizer=opt,
            epoch=3,
            best_val_loss=float(loss.item()),
            best_val_metric=0.75,
            curriculum_state=curriculum_state,
            dataset_manifests=manifests,
        )

        loaded = load_checkpoint(ckpt_path, restore_rng=False)
        assert loaded["schema_version"] == "2.0"
        assert CHECKPOINT_SCHEMA_VERSION == "2.0"
        assert loaded["legacy_v1_migrated"] is False
        assert loaded["curriculum_state"] == curriculum_state
        assert loaded["dataset_manifests"] == manifests

        rebuilt = loaded["model"]
        rebuilt.eval()
        with torch.no_grad():
            logits_actual = rebuilt(batch).logits
        assert torch.equal(logits_expected, logits_actual)

        info = inspect_checkpoint(ckpt_path)
        assert info["schema_version"] == "2.0"
        assert info["has_curriculum_state"] is True
        assert info["has_dataset_manifests"] is True
        assert info["legacy_v1_migrated"] is False


def test_mid_run_resume_determinism(tmp_path: Path) -> None:
    """Resuming from a mid-run checkpoint matches an uninterrupted run bit-for-bit."""
    cfg = load_config(_repo_root() / "configs" / "v2_cpu_small.yaml")
    cfg.evolution.enabled = False
    cfg.data.train_samples = 64
    cfg.data.evo_val_samples = 32
    cfg.data.hparam_val_samples = 32
    cfg.data.final_test_samples = 32
    cfg.data.ood_test_samples = 32
    spec = get_task_spec("parity_cumulative", profile=cfg.project.profile)

    def _make_loaders():
        set_seed(42)
        return build_task_dataloaders("parity_cumulative", config=cfg, seed=42)

    # Run A: uninterrupted 4 epochs (shared T_max=4 scheduler for exact epoch-count invariance)
    loaders_a = _make_loaders()
    set_seed(42)
    model_a = VERAModel.from_task_spec(spec, cfg, halting_mode="hybrid")
    opt_a = torch.optim.AdamW(model_a.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=4, eta_min=cfg.training.lr * 0.05)
    train_cfg_a = TrainConfig.from_vera_config(
        cfg,
        epochs=4,
        checkpoints_dir=str(tmp_path / "run_a_ckpts"),
        experiments_dir=str(tmp_path / "run_a_exps"),
        run_name="uninterrupted",
        save_checkpoints=True,
        save_json_logs=False,
    )
    trainer_a = Trainer(
        model=model_a,
        task_spec=spec,
        config=cfg,
        train_config=train_cfg_a,
        optimizer=opt_a,
        scheduler=sched_a,
    )
    metrics_a = trainer_a.fit(loaders_a["train"], loaders_a["hparam_val"], epochs=4)

    # Run B: 2 epochs -> checkpoint -> fresh model/trainer -> resume to epoch 4
    loaders_b1 = _make_loaders()
    set_seed(42)
    model_b1 = VERAModel.from_task_spec(spec, cfg, halting_mode="hybrid")
    opt_b1 = torch.optim.AdamW(model_b1.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)
    sched_b1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b1, T_max=4, eta_min=cfg.training.lr * 0.05)
    train_cfg_b = TrainConfig.from_vera_config(
        cfg,
        epochs=4,
        checkpoints_dir=str(tmp_path / "run_b_ckpts"),
        experiments_dir=str(tmp_path / "run_b_exps"),
        run_name="resumed",
        save_checkpoints=True,
        save_json_logs=False,
    )
    trainer_b1 = Trainer(
        model=model_b1,
        task_spec=spec,
        config=cfg,
        train_config=train_cfg_b,
        optimizer=opt_b1,
        scheduler=sched_b1,
    )
    metrics_b1 = trainer_b1.fit(loaders_b1["train"], loaders_b1["hparam_val"], epochs=2)
    assert metrics_b1.epochs == [1, 2]
    assert metrics_b1.last_checkpoint_path is not None

    model_b2 = VERAModel.from_task_spec(spec, cfg, halting_mode="hybrid")
    opt_b2 = torch.optim.AdamW(model_b2.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)
    sched_b2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b2, T_max=4, eta_min=cfg.training.lr * 0.05)
    trainer_b2 = Trainer(
        model=model_b2,
        task_spec=spec,
        config=cfg,
        train_config=train_cfg_b,
        optimizer=opt_b2,
        scheduler=sched_b2,
    )
    metrics_b2 = trainer_b2.fit(
        loaders_b1["train"],
        loaders_b1["hparam_val"],
        epochs=4,
        resume_from=metrics_b1.last_checkpoint_path,
    )

    assert metrics_b2.epochs == [1, 2, 3, 4]
    assert metrics_b2.val_loss == pytest.approx(metrics_a.val_loss, rel=1e-6, abs=1e-6)

    probe_batch = next(iter(loaders_a["final_test"]))
    model_a.eval()
    model_b2.eval()
    with torch.no_grad():
        logits_a = model_a(probe_batch).logits
        logits_b = model_b2(probe_batch).logits
    assert torch.equal(logits_a, logits_b)


def test_legacy_v1_checkpoint_missing_halting_head_shim(tmp_path: Path) -> None:
    """Legacy schema_version='1.0' checkpoints lacking halting_head.proj load cleanly via shim."""
    cfg = load_config(_repo_root() / "configs" / "cpu_small.yaml")
    spec = get_task_spec("parity_cumulative", profile=cfg.project.profile)
    set_seed(42)
    model = VERAModel.from_task_spec(spec, cfg, halting_mode="hybrid")

    # Strip halting_controller.halting_head.* keys to reproduce v0.2.0 / v0.3.0 state_dict
    legacy_sd = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if not k.startswith("halting_controller.halting_head.")
    }
    assert len(legacy_sd) < len(model.state_dict())

    ckpt_path = tmp_path / "legacy_v0_3_0.pt"
    payload = {
        "schema_version": "1.0",
        "vera_version": "0.3.0",
        "timestamp_utc": "2026-01-01T00:00:00Z",
        "config": cfg.to_dict(),
        "task_spec": spec.to_dict(),
        "model_type": "VERAModel",
        "model_kwargs": {
            "hidden_dim": model.hidden_dim,
            "t_steps": model.t_steps,
            "halting_mode": "hybrid",
        },
        "topology": model.serialize_topology(),
        "model_state_dict": legacy_sd,
        "optimizer_state_dict": None,
        "optimizer_stable_state": {"param_groups": [], "state_by_name": {}},
        "scheduler_state_dict": None,
        "epoch": 5,
        "best_val_loss": 0.25,
        "best_val_metric": 0.90,
        "evolution_history": [],
        "metrics_history": {},
        "rng_state": None,
    }
    torch.save(payload, ckpt_path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = load_checkpoint(ckpt_path, restore_rng=False)
        info = inspect_checkpoint(ckpt_path)

    assert loaded["schema_version"] == "1.0"
    assert loaded["legacy_v1_migrated"] is True
    assert len(loaded["migration_warnings"]) >= 2
    assert any("halting_controller.halting_head" in w for w in loaded["migration_warnings"])
    assert info["legacy_v1_migrated"] is True
    assert len(caught) >= 2

    # Ensure strict check still rejects non-halting missing keys in v1.0
    broken_sd = {
        k: v for k, v in legacy_sd.items() if not k.startswith("decoder.")
    }
    payload["model_state_dict"] = broken_sd
    broken_path = tmp_path / "broken_v1.pt"
    torch.save(payload, broken_path)
    with pytest.raises(RuntimeError, match="Incompatible legacy v1.0 checkpoint"):
        load_checkpoint(broken_path, restore_rng=False)


# ---------------------------------------------------------------------------
# Audit A4 Regression: Dynamic Post-Fit Graph Resolution
# ---------------------------------------------------------------------------


class _TopologyReplacingController(SelfEvolutionController):
    """Test controller that replaces model.core.graph via load_topology during fit."""

    def __init__(self, config) -> None:
        super().__init__(config=config)
        self._did_replace = False

    def maybe_evolve(  # type: ignore[override]
        self,
        epoch,
        val_loss,
        model,
        optimizer,
        train_loader,
        val_loader,
        loss_adapter=None,
        tracker=None,
        device="cpu",
        log_path=None,
    ):
        if self._did_replace:
            return None
        self._did_replace = True

        # Replace model.core.graph with a 3-node (6-edge) topology (simulating _restore_snapshot)
        topo = model.serialize_topology()
        keep_ids = {n["node_id"] for n in topo["nodes"][:3]}
        new_topo = {
            "hidden_dim": topo["hidden_dim"],
            "nodes": [n for n in topo["nodes"] if n["node_id"] in keep_ids],
            "edges": [
                e
                for e in topo["edges"]
                if e["src"] in keep_ids and e["dst"] in keep_ids
            ],
            "next_node_index": topo.get("next_node_index", 4),
        }
        model.load_topology(new_topo)
        return EvolutionDecision(
            cycle=1,
            epoch=int(epoch),
            trigger="test_replace",
            accepted=True,
            operator="prune_node",
            reason="audit_a4_regression",
            score_before=1.0,
            score_after=0.9,
            val_loss_before=1.0,
            val_loss_after=0.9,
            params_before=100,
            params_after=80,
            nodes_before=len(topo["nodes"]),
            nodes_after=len(new_topo["nodes"]),
            edges_before=len(topo["edges"]),
            edges_after=len(new_topo["edges"]),
            candidates_evaluated=1,
        )


def test_execute_single_run_logs_dynamic_post_fit_topology() -> None:
    """Audit A4: _execute_single_run logs post-fit final_nodes/final_edges after graph replacement."""
    cfg = load_config(_repo_root() / "configs" / "v2_cpu_small.yaml")
    cfg.training.epochs = 2
    cfg.training.batch_size = 16
    cfg.data.train_samples = 32
    cfg.data.evo_val_samples = 16
    cfg.data.hparam_val_samples = 16
    cfg.data.final_test_samples = 16
    cfg.data.ood_test_samples = 16

    spec = get_task_spec("parity_cumulative", profile=cfg.project.profile)
    set_seed(42)
    model = VERAModel.from_task_spec(spec, cfg, halting_mode="hybrid")
    assert len(model.graph.nodes) == 4
    expected_final_edges = len(
        [
            e
            for e in model.serialize_topology()["edges"]
            if e["src"] in {n["node_id"] for n in model.serialize_topology()["nodes"][:3]}
            and e["dst"] in {n["node_id"] for n in model.serialize_topology()["nodes"][:3]}
        ]
    )

    controller = _TopologyReplacingController(cfg)
    result = _execute_single_run(
        task_name="parity_cumulative",
        variant_name="vera_full",
        model=model,
        cfg=cfg,
        seed=42,
        evaluator=Evaluator(measure_latency=False),
        controller=controller,
        save_checkpoints=False,
    )

    assert result["init_nodes"] == 4
    assert result["final_nodes"] == 3
    assert result["final_edges"] == expected_final_edges
    assert result["final_nodes"] != result["init_nodes"]
    assert result["five_split"] is True
    assert result["val_split"] == "hparam_val"
    assert result["test_split"] == "final_test"
    assert len(result["config_sha256"]) == 64
    assert len(result["dataset_sha256"]) == 64
