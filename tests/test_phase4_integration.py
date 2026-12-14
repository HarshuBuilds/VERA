"""Phase 4 integration tests for PonderNet losses, Trainer, Evaluator step stats, and checkpointing."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from vera.computation.halting import HaltingMode
from vera.data.tasks import build_task_dataloaders, get_task_spec
from vera.evaluation import EvalReport, Evaluator
from vera.models.vera_model import VERAModel
from vera.training import TrainConfig, Trainer, load_checkpoint, save_checkpoint
from vera.training.losses import TaskLossAdapter, compute_ponder_task_loss, ponder_kl_loss
from vera.utils.config import load_config
from vera.utils.seed import set_seed


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def test_ponder_kl_loss_and_gradient_flow() -> None:
    """ponder_kl_loss vanishes on exact prior and compute_ponder_task_loss flows grads to halting_head."""
    # Exact geometric prior yields KL ~ 0
    lam = 0.30
    steps = torch.arange(6, dtype=torch.float32)
    prior = lam * ((1.0 - lam) ** steps)
    prior = (prior / prior.sum()).unsqueeze(0).repeat(4, 1)
    kl_zero = ponder_kl_loss(prior, prior_lambda=lam)
    assert torch.isfinite(kl_zero)
    assert float(kl_zero.item()) < 1e-6

    cfg = load_config(_repo_root() / "configs" / "cpu_small.yaml")
    set_seed(42)
    adapter = TaskLossAdapter()

    for task_name in ("parity_cumulative", "balanced_parens"):
        spec = get_task_spec(task_name, profile="cpu_small")
        loaders = build_task_dataloaders(task_name, config=cfg, seed=42)
        batch = next(iter(loaders["train"]))

        model = VERAModel.from_task_spec(spec, cfg, halting_mode=HaltingMode.PONDER)
        model.train()
        model.zero_grad(set_to_none=True)

        out = model(batch)
        assert out.step_distribution is not None
        assert len(out.all_step_logits) == cfg.computation.t_max

        loss = compute_ponder_task_loss(
            adapter,
            out,
            batch,
            prior_lambda=cfg.computation.ponder_prior_lambda,
            ponder_beta=cfg.computation.ponder_beta,
        )
        assert torch.isfinite(loss)
        loss.backward()

        assert model.halting_head.proj.weight.grad is not None
        assert model.halting_head.proj.bias.grad is not None
        assert torch.isfinite(model.halting_head.proj.weight.grad).all()
        assert float(model.halting_head.proj.weight.grad.abs().max().item()) > 0.0
        assert float(model.halting_head.proj.bias.grad.abs().max().item()) > 0.0


def test_ponder_training_and_adaptive_evaluation(tmp_path: Path) -> None:
    """End-to-end HYBRID training + Evaluator step histogram and compute savings across halting modes."""
    cfg = load_config(_repo_root() / "configs" / "cpu_small.yaml")
    cfg.training.batch_size = 64
    set_seed(42)

    spec = get_task_spec("parity_cumulative", profile="cpu_small")
    loaders = build_task_dataloaders("parity_cumulative", config=cfg, seed=42)

    model = VERAModel.from_task_spec(spec, cfg, halting_mode=HaltingMode.HYBRID)
    train_cfg = TrainConfig.from_vera_config(
        cfg,
        epochs=2,
        checkpoints_dir=str(tmp_path / "ckpts"),
        experiments_dir=str(tmp_path / "exps"),
        run_name="p4_hybrid_smoke",
        eval_halting_mode="hybrid",
        save_checkpoints=True,
        save_json_logs=False,
    )
    trainer = Trainer(model=model, task_spec=spec, config=cfg, train_config=train_cfg)
    metrics = trainer.fit(loaders["train"], loaders["val"], epochs=2)

    assert len(metrics.mean_steps) == 2
    assert all(cfg.computation.t_min <= s <= cfg.computation.t_max for s in metrics.mean_steps)

    evaluator = Evaluator(measure_latency=True, latency_runs=2)

    fixed_rep = evaluator.evaluate(
        model, loaders["test"], spec, split="test", halting_mode=HaltingMode.FIXED
    )
    assert isinstance(fixed_rep, EvalReport)
    assert fixed_rep.mean_steps == pytest.approx(float(cfg.computation.t_max))
    assert fixed_rep.std_steps == pytest.approx(0.0)
    assert fixed_rep.compute_savings_vs_tmax == pytest.approx(0.0)
    assert fixed_rep.steps_histogram == {cfg.computation.t_max: fixed_rep.num_samples}

    for mode in (HaltingMode.CONVERGENCE, HaltingMode.PONDER, HaltingMode.HYBRID):
        rep = evaluator.evaluate(
            model, loaders["test"], spec, split="test", halting_mode=mode
        )
        assert cfg.computation.t_min <= rep.mean_steps <= cfg.computation.t_max
        assert rep.std_steps >= 0.0
        assert sum(rep.steps_histogram.values()) == rep.num_samples
        assert all(cfg.computation.t_min <= k <= cfg.computation.t_max for k in rep.steps_histogram)
        assert rep.compute_savings_vs_tmax == pytest.approx(
            1.0 - rep.mean_steps / cfg.computation.t_max
        )


def test_halting_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Checkpoint save/load preserves halting_head weights and adaptive outputs bit-identically."""
    cfg = load_config(_repo_root() / "configs" / "cpu_small.yaml")
    set_seed(42)
    spec = get_task_spec("parity_cumulative", profile="cpu_small")
    loaders = build_task_dataloaders("parity_cumulative", config=cfg, seed=42)
    batch = next(iter(loaders["val"]))

    model = VERAModel.from_task_spec(spec, cfg, halting_mode=HaltingMode.PONDER)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    adapter = TaskLossAdapter()

    model.train()
    out = model(batch)
    loss = compute_ponder_task_loss(adapter, out, batch)
    loss.backward()
    opt.step()
    opt.zero_grad()

    model.eval()
    with torch.no_grad():
        ponder_before = model(batch, halting_mode=HaltingMode.PONDER)
        hybrid_before = model(batch, halting_mode=HaltingMode.HYBRID)

    ckpt_path = tmp_path / "vera_halting.pt"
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
    rebuilt = loaded["model"]
    assert isinstance(rebuilt, VERAModel)
    assert torch.equal(model.halting_head.proj.weight, rebuilt.halting_head.proj.weight)
    assert torch.equal(model.halting_head.proj.bias, rebuilt.halting_head.proj.bias)

    rebuilt.eval()
    with torch.no_grad():
        ponder_after = rebuilt(batch, halting_mode=HaltingMode.PONDER)
        hybrid_after = rebuilt(batch, halting_mode=HaltingMode.HYBRID)

    assert torch.equal(ponder_before.logits, ponder_after.logits)
    assert torch.equal(ponder_before.steps_taken, ponder_after.steps_taken)
    assert ponder_before.step_distribution is not None and ponder_after.step_distribution is not None
    assert torch.equal(ponder_before.step_distribution, ponder_after.step_distribution)
    assert torch.equal(hybrid_before.logits, hybrid_after.logits)
    assert torch.equal(hybrid_before.steps_taken, hybrid_after.steps_taken)
