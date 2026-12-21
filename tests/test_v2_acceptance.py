"""End-to-end V2 acceptance test suite (`tests/test_v2_acceptance.py`).

Validates the full CPU-only VERA V2 pipeline:
1. 5-split deterministic dataset construction with zero overlap and unique SHA-256 hashes.
2. CurriculumScheduler + SelfEvolutionController (rule_based_v2) + AdaptiveComputationController (hybrid) training.
3. Mid-training schema 2.0 checkpoint save and fresh-instance resume verifying:
   - exact graph topology,
   - optimizer state keys and AdamW step counters,
   - curriculum stage and state,
   - bit-identical continued trajectory (parameters and logits vs uninterrupted run).
4. `final_test` and `ood_test` evaluation (hybrid halting vs FIXED(T_max)).
5. `release_gate.json` schema validation (synthetic valid/invalid payloads, plus live artifact check when present).
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch

from vera.computation.halting import AdaptiveComputationController, HaltingMode
from vera.data.tasks import build_task_dataloaders, get_task_spec
from vera.evaluation.benchmarks import _extract_dataset_manifests
from vera.evaluation.evaluator import Evaluator
from vera.evolution.controller import SelfEvolutionController
from vera.evolution.metrics import ContributionTracker
from vera.models.vera_model import VERAModel
from vera.training.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    load_checkpoint,
)
from vera.training.curriculum import CurriculumScheduler
from vera.training.trainer import TrainConfig, Trainer
from vera.utils.config import load_config
from vera.utils.profiling import count_active_params, count_total_params, get_rss_mb
from vera.utils.seed import set_seed

WINNING_V206_INIT_NODES: list[str] = [
    "causal_gru",
    "causal_bidir",
    "causal_gated",
    "global_ctx_mix",
]

REQUIRED_GATE_IDS = [f"G{i}" for i in range(1, 15)]
VALID_GATE_STATUSES = {"PASS", "MET", "NOT MET", "BLOCKED"}


def validate_release_gate_schema(payload: dict[str, Any]) -> None:
    """Validate required structure and honesty constraints of `release_gate.json`."""
    required_top = {
        "schema_version",
        "vera_version",
        "overall_status",
        "release_tagged",
        "seeds",
        "environment",
        "gates",
    }
    missing_top = required_top - set(payload.keys())
    if missing_top:
        raise ValueError(f"release_gate.json missing top-level keys: {sorted(missing_top)}")

    if payload["overall_status"] not in VALID_GATE_STATUSES:
        raise ValueError(f"Invalid overall_status: {payload['overall_status']!r}")

    gates = payload["gates"]
    if not isinstance(gates, dict):
        raise ValueError("release_gate.json 'gates' must be a dict keyed by G1..G14")

    missing_gates = [gid for gid in REQUIRED_GATE_IDS if gid not in gates]
    if missing_gates:
        raise ValueError(f"release_gate.json missing gates: {missing_gates}")

    any_not_met = False
    for gid in REQUIRED_GATE_IDS:
        entry = gates[gid]
        if not isinstance(entry, dict):
            raise ValueError(f"Gate {gid} entry must be a dict")
        for key in ("status", "criterion", "threshold", "measured", "evidence"):
            if key not in entry:
                raise ValueError(f"Gate {gid} missing required key {key!r}")
        if entry["status"] not in {"PASS", "MET", "NOT MET"}:
            raise ValueError(f"Gate {gid} has invalid status: {entry['status']!r}")
        if entry["status"] == "NOT MET":
            any_not_met = True

    if any_not_met and payload["overall_status"] in {"PASS", "MET"}:
        raise ValueError("Honesty violation: overall_status cannot be PASS when any gate is NOT MET")
    if any_not_met and bool(payload["release_tagged"]):
        raise ValueError("Honesty violation: release_tagged cannot be True when any gate is NOT MET")


def _make_mini_v2_config(hidden_dim: int = 24, default_rank: int = 12, max_rank: int = 24):
    cfg = load_config("configs/v2_cpu_small.yaml")
    cfg.runtime.device = "cpu"
    cfg.runtime.dtype = "float32"
    cfg.runtime.num_threads = 2
    cfg.runtime.interop_threads = 1
    cfg.model.hidden_dim = hidden_dim
    cfg.model.graph.init_node_types = list(WINNING_V206_INIT_NODES)
    cfg.model.graph.init_nodes = len(WINNING_V206_INIT_NODES)
    cfg.model.graph.default_rank = default_rank
    cfg.model.graph.max_rank = max_rank
    cfg.model.graph.min_nodes = 3
    cfg.model.graph.max_nodes = 8
    cfg.computation.halting_mode = "hybrid"
    cfg.computation.t_min = 2
    cfg.computation.t_max = 4
    cfg.computation.ood_t_max = 8
    cfg.evolution.enabled = True
    cfg.evolution.warmup_epochs = 1
    cfg.evolution.interval_epochs = 1
    cfg.evolution.plateau_patience = 1
    cfg.evolution.num_candidates = 1
    cfg.evolution.trial_steps = 4
    cfg.evolution.ablation_probe_batches = 2
    cfg.training.batch_size = 16
    cfg.training.epochs = 4
    cfg.training.lr = 0.004
    cfg.training.eval_interval = 1
    cfg.data.train_samples = 64
    cfg.data.val_samples = 32
    cfg.data.evo_val_samples = 32
    cfg.data.hparam_val_samples = 32
    cfg.data.test_samples = 32
    cfg.data.final_test_samples = 32
    cfg.data.ood_test_samples = 32
    cfg.data.five_split = True
    cfg.data.v2_mode = True
    return cfg


def _build_fresh_stack(
    cfg,
    spec,
    seed: int,
    tmp_dir: Path,
    run_name: str,
    *,
    enable_evolution: bool = True,
    fixed_t_max: int | None = None,
):
    model = VERAModel.from_task_spec(spec, cfg, halting_mode="hybrid")
    assert isinstance(model.halting_controller, AdaptiveComputationController)
    assert model.halting_controller.default_mode == HaltingMode.HYBRID

    evo_ctrl = SelfEvolutionController(cfg) if enable_evolution else None
    if evo_ctrl is not None:
        assert evo_ctrl.learned_controller is None  # rule_based_v2 controller
    tracker = (
        ContributionTracker(ema_decay=0.90, utility_weights=cfg.evolution.utility_weights)
        if enable_evolution
        else None
    )
    scheduler = CurriculumScheduler(
        task_name=spec.name,
        replay_ratio=0.20,
        seed=seed,
    )
    optimizer = None
    lr_scheduler = None
    if fixed_t_max is not None:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.training.lr,
            weight_decay=cfg.training.weight_decay,
        )
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=fixed_t_max)
    train_cfg = TrainConfig.from_vera_config(
        cfg,
        epochs=cfg.training.epochs,
        seed=seed,
        checkpoints_dir=str(tmp_dir / "ckpts"),
        experiments_dir=str(tmp_dir / "exps"),
        run_name=run_name,
        save_checkpoints=True,
        save_json_logs=False,
        measure_eval_latency=False,
        eval_halting_mode="hybrid",
    )
    trainer = Trainer(
        model=model,
        task_spec=spec,
        config=cfg,
        train_config=train_cfg,
        optimizer=optimizer,
        scheduler=lr_scheduler,
        evolution_controller=evo_ctrl,
        contribution_tracker=tracker,
        curriculum_scheduler=scheduler,
    )
    return model, trainer, scheduler


def test_e2e_v2_pipeline_mid_training_resume_determinism_and_eval(tmp_path: Path) -> None:
    """Full mini CPU pipeline with bit-identical mid-training checkpoint v2.0 resume."""
    assert not torch.cuda.is_available(), "V2 acceptance suite must run on CPU-only environment"

    seed = 42
    task_name = "parity_cumulative"
    cfg = _make_mini_v2_config()
    spec = get_task_spec(task_name, profile=cfg.project.profile)

    # 1. Build 5-split deterministic datasets with hash isolation.
    loaders = build_task_dataloaders(
        task_name=task_name,
        config=cfg,
        seed=seed,
        ood=True,
        five_split=True,
        v2_mode=True,
    )
    assert set(loaders.keys()) == {"train", "evo_val", "hparam_val", "final_test", "ood_test"}
    manifests = _extract_dataset_manifests(loaders)
    split_hashes = {s: m["dataset_sha256"] for s, m in manifests.items() if "dataset_sha256" in m}
    assert len(split_hashes) == 5
    assert len(set(split_hashes.values())) == 5, f"Duplicate split hashes detected: {split_hashes}"

    # Verify parameter budget constraint.
    probe_model = VERAModel.from_task_spec(spec, cfg, halting_mode="hybrid")
    assert count_active_params(probe_model) <= 100_000
    assert count_total_params(probe_model) <= 250_000
    del probe_model

    # 2. Full mini pipeline with SelfEvolutionController (rule_based_v2) + Curriculum + Hybrid Halting:
    #    train 2 epochs, save schema 2.0 checkpoint, verify exact topology/optimizer/curriculum restore,
    #    resume for 2 more epochs, and evaluate final_test + ood_test.
    set_seed(seed)
    model_evo, trainer_evo, sched_evo = _build_fresh_stack(
        copy.deepcopy(cfg), spec, seed, tmp_path / "run_evo", "accept_evo", enable_evolution=True
    )
    trainer_evo.dataset_manifests = manifests
    trainer_evo.fit(
        train_loader=loaders["train"],
        val_loader=loaders["hparam_val"],
        evo_val_loader=loaders["evo_val"],
        epochs=2,
    )
    evo_ckpt_path = tmp_path / "evo_mid_epoch2.pt"
    trainer_evo.save(evo_ckpt_path)
    mid_topo = model_evo.graph.serialize_topology()
    mid_sched_state = sched_evo.state_dict()
    assert len(trainer_evo.evolution_history) >= 1, "Expected at least one evolution cycle in epochs 1..2"
    assert len(trainer_evo.optimizer.state) > 0, "Optimizer state must be populated at mid-training checkpoint"

    raw_evo = load_checkpoint(evo_ckpt_path, model=None, restore_rng=False, map_location="cpu")
    assert raw_evo["schema_version"] == CHECKPOINT_SCHEMA_VERSION
    assert raw_evo["epoch"] == 2
    assert raw_evo["topology"] == mid_topo
    assert raw_evo["curriculum_state"] is not None
    assert raw_evo["curriculum_state"]["current_stage_idx"] == mid_sched_state["current_stage_idx"]

    model_evo_r, trainer_evo_r, sched_evo_r = _build_fresh_stack(
        copy.deepcopy(cfg), spec, seed + 1, tmp_path / "run_evo_r", "accept_evo", enable_evolution=True
    )
    trainer_evo_r.resume(evo_ckpt_path)
    assert model_evo_r.graph.serialize_topology() == mid_topo
    assert trainer_evo_r.current_epoch == 2
    assert trainer_evo_r.curriculum_state["current_stage_idx"] == mid_sched_state["current_stage_idx"]
    assert len(trainer_evo_r.optimizer.state) == len(trainer_evo.optimizer.state)
    sched_evo_r.load_state_dict(trainer_evo_r.curriculum_state)
    assert sched_evo_r.state_dict()["current_stage_idx"] == mid_sched_state["current_stage_idx"]

    # 3. Bit-identical continued trajectory test (schema 2.0 checkpoint + optimizer + curriculum + RNG).
    set_seed(seed)
    model_a, trainer_a, sched_a = _build_fresh_stack(
        copy.deepcopy(cfg), spec, seed, tmp_path / "run_a", "accept_continuous",
        enable_evolution=False, fixed_t_max=4,
    )
    trainer_a.dataset_manifests = manifests
    metrics_a = trainer_a.fit(
        train_loader=loaders["train"],
        val_loader=loaders["hparam_val"],
        evo_val_loader=loaders["evo_val"],
        epochs=4,
    )
    assert len(metrics_a.epochs) == 4
    topo_a = model_a.graph.serialize_topology()
    sched_state_a = sched_a.state_dict()

    set_seed(seed)
    model_b1, trainer_b1, sched_b1 = _build_fresh_stack(
        copy.deepcopy(cfg), spec, seed, tmp_path / "run_b", "accept_resumed",
        enable_evolution=False, fixed_t_max=4,
    )
    trainer_b1.dataset_manifests = manifests
    trainer_b1.fit(
        train_loader=loaders["train"],
        val_loader=loaders["hparam_val"],
        evo_val_loader=loaders["evo_val"],
        epochs=2,
    )
    mid_ckpt_path = tmp_path / "mid_epoch2.pt"
    trainer_b1.save(mid_ckpt_path)

    model_b2, trainer_b2, sched_b2 = _build_fresh_stack(
        copy.deepcopy(cfg), spec, seed + 999, tmp_path / "run_b2", "accept_resumed",
        enable_evolution=False, fixed_t_max=4,
    )
    metrics_b = trainer_b2.fit(
        train_loader=loaders["train"],
        val_loader=loaders["hparam_val"],
        evo_val_loader=loaders["evo_val"],
        epochs=4,
        resume_from=mid_ckpt_path,
    )

    assert len(metrics_b.epochs) == 4
    assert model_b2.graph.serialize_topology() == topo_a
    assert sched_b2.state_dict()["current_stage_idx"] == sched_state_a["current_stage_idx"]
    assert trainer_b2.optimizer.state, "Resumed optimizer state must be non-empty"

    # Bit-identical parameters between uninterrupted and resumed training.
    sd_a = model_a.state_dict()
    sd_b = model_b2.state_dict()
    assert set(sd_a.keys()) == set(sd_b.keys())
    for key in sd_a:
        assert torch.equal(sd_a[key], sd_b[key]), f"Parameter mismatch after resume at key={key}"

    # Bit-identical logits on a deterministic eval batch.
    sample_batch = next(iter(loaders["final_test"]))
    model_a.eval()
    model_b2.eval()
    with torch.no_grad():
        out_a = model_a(sample_batch, halting_mode="hybrid")
        out_b = model_b2(sample_batch, halting_mode="hybrid")
    logits_a = out_a["logits"] if isinstance(out_a, dict) else out_a.logits
    logits_b = out_b["logits"] if isinstance(out_b, dict) else out_b.logits
    assert torch.equal(logits_a, logits_b)

    # 4. Evaluate `final_test` & `ood_test` (hybrid + FIXED(T_max)).
    evaluator = Evaluator(measure_latency=False)
    rep_id_hybrid = evaluator.evaluate(
        model=model_b2, dataloader=loaders["final_test"], task_spec=spec, halting_mode="hybrid"
    )
    rep_id_fixed = evaluator.evaluate(
        model=model_b2,
        dataloader=loaders["final_test"],
        task_spec=spec,
        halting_mode="fixed",
        t_max_override=cfg.computation.t_max,
    )
    rep_ood = evaluator.evaluate(
        model=model_b2,
        dataloader=loaders["ood_test"],
        task_spec=spec,
        halting_mode="hybrid",
        t_max_override=cfg.computation.ood_t_max,
    )

    for rep, t_hi in (
        (rep_id_hybrid, cfg.computation.t_max),
        (rep_id_fixed, cfg.computation.t_max),
        (rep_ood, cfg.computation.ood_t_max),
    ):
        assert math.isfinite(rep.loss)
        assert 0.0 <= rep.primary_metric <= 1.0
        assert 0.0 <= rep.exact_match <= 1.0
        assert cfg.computation.t_min <= rep.mean_steps <= t_hi + 1e-6

    assert abs(rep_id_fixed.mean_steps - cfg.computation.t_max) < 1e-5
    assert get_rss_mb() <= 1024.0


def test_release_gate_schema_validation_and_honesty_guards() -> None:
    """Schema validator accepts well-formed payloads and rejects dishonest PASS states."""
    valid_payload = {
        "schema_version": "2.0",
        "vera_version": "2.0.7",
        "overall_status": "NOT MET",
        "release_tagged": False,
        "seeds": [42, 123, 456, 789, 2026],
        "environment": {"device": "cpu", "cuda_available": False},
        "gates": {
            f"G{i}": {
                "status": "NOT MET" if i == 1 else "PASS",
                "criterion": f"Criterion {i}",
                "threshold": "threshold",
                "measured": 0.5,
                "evidence": "results/v2/tables/v2_5seed_summary.json",
            }
            for i in range(1, 15)
        },
    }
    validate_release_gate_schema(valid_payload)

    dishonest = copy.deepcopy(valid_payload)
    dishonest["overall_status"] = "PASS"
    with pytest.raises(ValueError, match="Honesty violation"):
        validate_release_gate_schema(dishonest)

    dishonest_tag = copy.deepcopy(valid_payload)
    dishonest_tag["release_tagged"] = True
    with pytest.raises(ValueError, match="Honesty violation"):
        validate_release_gate_schema(dishonest_tag)

    missing_gate = copy.deepcopy(valid_payload)
    del missing_gate["gates"]["G14"]
    with pytest.raises(ValueError, match="missing gates"):
        validate_release_gate_schema(missing_gate)

    # If the real release_gate.json exists in the repo, validate it too.
    live_gate_path = Path("results/v2/release_gate.json")
    if live_gate_path.exists():
        live_payload = json.loads(live_gate_path.read_text(encoding="utf-8"))
        validate_release_gate_schema(live_payload)


def test_causal_gru_widen_optimizer_state_shape_guard() -> None:
    """Regression check: widening causal_gru must not crash AdamW.step() on stale exp_avg shape."""
    from vera.evolution.controller import OptimizerStatePreserver
    from vera.evolution.plasticity import StructuralPlasticity

    set_seed(123)
    cfg = _make_mini_v2_config()
    spec = get_task_spec("parity_cumulative", profile=cfg.project.profile)
    model = VERAModel.from_task_spec(spec, cfg, halting_mode="hybrid")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, 2, (4, 8))
    out = model({"inputs": x})
    out.logits.sum().backward()
    opt.step()
    opt.zero_grad()

    assert model.graph.nodes["n0"].node_type.value == "causal_gru"
    preserver = OptimizerStatePreserver()
    snap = preserver.snapshot(model, opt)
    mut = StructuralPlasticity().widen_node_net2net(model.graph, "n0", delta_r=8, max_rank=48)
    adapted = preserver.remap_snapshot(snap, mut, model=model)
    preserver.apply_to_optimizer(model, opt, adapted)

    out2 = model({"inputs": x})
    out2.logits.sum().backward()
    opt.step()
    opt.zero_grad()
    for p in model.parameters():
        st = opt.state.get(p)
        if st and "exp_avg" in st:
            assert st["exp_avg"].shape == p.shape
