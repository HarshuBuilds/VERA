"""Phase 3 tests for ArchitectureScorer, OptimizerStatePreserver, and SelfEvolutionController."""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch.optim import AdamW

from vera.data.tasks import build_task_dataloaders, get_task_spec
from vera.evolution import (
    ArchitectureScorer,
    ContributionTracker,
    NodeMetrics,
    OptimizerStatePreserver,
    SelfEvolutionController,
    StructuralPlasticity,
)
from vera.models import INPUT_NODE, OUTPUT_NODE, NodeType, VERAModel
from vera.training.losses import TaskLossAdapter
from vera.utils.config import load_config


def _train_few_steps(
    model: VERAModel, optimizer: AdamW, loader: object, steps: int = 3
) -> None:
    adapter = TaskLossAdapter()
    model.train()
    it = iter(loader)  # type: ignore[arg-type]
    for _ in range(steps):
        batch = next(it)
        optimizer.zero_grad(set_to_none=True)
        out = model(batch)
        loss = adapter.compute_loss(out.logits, batch)
        loss.backward()
        optimizer.step()


def test_optimizer_state_preservation() -> None:
    """AdamW moments survive add_node, widen_node (c_j^-2), and prune_node cleanly."""
    torch.manual_seed(42)
    cfg = load_config("configs/cpu_small.yaml")
    spec = get_task_spec("parity_cumulative", profile="cpu_small")
    loaders = build_task_dataloaders("parity_cumulative", cfg, seed=42)
    model = VERAModel.from_task_spec(spec, cfg)
    optimizer = AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)

    _train_few_steps(model, optimizer, loaders["train"], steps=4)

    # 1. Test add_node_zero_init + edge rescaling preservation.
    snap0 = OptimizerStatePreserver.snapshot(model, optimizer)
    orig_edge_key = "core.graph.edge_weights.n2__to____out__"
    orig_m = snap0["state_by_name"][orig_edge_key]["exp_avg"].clone()
    orig_v = snap0["state_by_name"][orig_edge_key]["exp_avg_sq"].clone()
    orig_w1_m = snap0["state_by_name"]["core.graph.nodes.n0.w1.weight"]["exp_avg"].clone()

    mut_add = StructuralPlasticity.add_node_zero_init(
        model.graph, INPUT_NODE, OUTPUT_NODE, NodeType.LOW_RANK_FFN, rank=16
    )
    OptimizerStatePreserver.restore(model, optimizer, snap0, mut_add)

    snap_after_add = OptimizerStatePreserver.snapshot(model, optimizer)
    assert torch.allclose(
        snap_after_add["state_by_name"]["core.graph.nodes.n0.w1.weight"]["exp_avg"], orig_w1_m
    )
    kappa = mut_add.edge_rescalings["edge_weights.n2__to____out__"]
    assert torch.allclose(
        snap_after_add["state_by_name"][orig_edge_key]["exp_avg"], orig_m * kappa, atol=1e-6
    )
    assert torch.allclose(
        snap_after_add["state_by_name"][orig_edge_key]["exp_avg_sq"],
        orig_v * (kappa * kappa),
        atol=1e-6,
    )

    # 2. Test widen_node_net2net (c_j^-1 on exp_avg, c_j^-2 on exp_avg_sq).
    w2_key = "core.graph.nodes.n0.w2.weight"
    pre_widen_snap = OptimizerStatePreserver.snapshot(model, optimizer)
    pre_w2_m = pre_widen_snap["state_by_name"][w2_key]["exp_avg"].clone()
    pre_w2_v = pre_widen_snap["state_by_name"][w2_key]["exp_avg_sq"].clone()

    mut_widen = StructuralPlasticity.widen_node_net2net(
        model.graph, "n0", delta_r=8, max_rank=48, noise_std=1e-5
    )
    OptimizerStatePreserver.restore(model, optimizer, pre_widen_snap, mut_widen)
    post_widen_snap = OptimizerStatePreserver.snapshot(model, optimizer)

    _, src_indices, slot_divisors = mut_widen.widen_remap["nodes.n0.w2.weight"]
    idx_t = torch.tensor(src_indices, dtype=torch.long)
    div_t = torch.tensor(slot_divisors, dtype=pre_w2_m.dtype).unsqueeze(0)
    expected_m = pre_w2_m.index_select(1, idx_t) / div_t
    expected_v = pre_w2_v.index_select(1, idx_t) / (div_t * div_t)

    assert torch.allclose(post_widen_snap["state_by_name"][w2_key]["exp_avg"], expected_m, atol=1e-6)
    assert torch.allclose(
        post_widen_snap["state_by_name"][w2_key]["exp_avg_sq"], expected_v, atol=1e-7
    )

    # 3. Test prune_node evicts pruned params cleanly while keeping surviving nodes intact.
    new_nid = mut_add.details["new_node_id"]
    model.graph.nodes[new_nid].age = 3
    pre_prune_snap = OptimizerStatePreserver.snapshot(model, optimizer)
    mut_prune = StructuralPlasticity.prune_node(model.graph, new_nid, min_nodes=3, grace_period=2)
    OptimizerStatePreserver.restore(model, optimizer, pre_prune_snap, mut_prune)
    post_prune_snap = OptimizerStatePreserver.snapshot(model, optimizer)
    assert not any(new_nid in k for k in post_prune_snap["state_by_name"].keys())
    assert w2_key in post_prune_snap["state_by_name"]

    # Ensure optimizer step executes cleanly after all mutations.
    _train_few_steps(model, optimizer, loaders["train"], steps=1)


def test_rollback_exactness() -> None:
    """Destructive/NaN candidate triggers exact rollback of topology, weights, and AdamW state."""
    torch.manual_seed(42)
    cfg = load_config("configs/cpu_small.yaml")
    cfg.evolution.trial_steps = 2
    spec = get_task_spec("parity_cumulative", profile="cpu_small")
    loaders = build_task_dataloaders("parity_cumulative", cfg, seed=42)
    model = VERAModel.from_task_spec(spec, cfg)
    optimizer = AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    _train_few_steps(model, optimizer, loaders["train"], steps=3)

    base_topo = copy.deepcopy(model.serialize_topology())
    base_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    base_opt = OptimizerStatePreserver.snapshot(model, optimizer)

    def _destructive_candidate(graph):
        rec = StructuralPlasticity.add_node_zero_init(
            graph, INPUT_NODE, OUTPUT_NODE, NodeType.LOW_RANK_FFN, rank=16
        )
        with torch.no_grad():
            # Inject NaN into the newly added edge weight so trial fails instability check.
            ek = rec.added_param_names[-1].split(".", 1)[1]
            graph.edge_weights[ek].fill_(float("nan"))
        return rec

    controller = SelfEvolutionController(cfg)
    decision = controller.evaluate_and_step(
        epoch=4,
        trigger="manual_test",
        model=model,
        optimizer=optimizer,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        candidate_overrides=[("add_node", _destructive_candidate)],
    )

    assert decision.accepted is False
    assert decision.reason == "rollback_instability"
    restored_topo = model.serialize_topology()
    assert restored_topo["edges"] == base_topo["edges"]
    assert restored_topo["next_node_index"] == base_topo["next_node_index"]
    assert [
        (n["node_id"], n["node_type"], n["rank"], n["topo_order"], n["age"])
        for n in restored_topo["nodes"]
    ] == [
        (n["node_id"], n["node_type"], n["rank"], n["topo_order"], n["age"] + 1)
        for n in base_topo["nodes"]
    ]

    restored_sd = model.state_dict()
    assert set(restored_sd.keys()) == set(base_sd.keys())
    for k in base_sd:
        assert torch.equal(restored_sd[k], base_sd[k]), f"Mismatch in weight {k}"

    restored_opt = OptimizerStatePreserver.snapshot(model, optimizer)
    assert set(restored_opt["state_by_name"].keys()) == set(base_opt["state_by_name"].keys())
    for k in base_opt["state_by_name"]:
        for mk in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(
                restored_opt["state_by_name"][k][mk], base_opt["state_by_name"][k][mk]
            )


def test_architecture_scorer_penalties() -> None:
    """ArchitectureScore strictly increases with params, compute, instability, and NaNs."""
    cfg = load_config("configs/cpu_small.yaml")
    spec = get_task_spec("parity_cumulative", profile="cpu_small")
    model_small = VERAModel.from_task_spec(spec, cfg)

    cfg_big = load_config("configs/cpu_medium.yaml")
    model_big = VERAModel.from_task_spec(spec, cfg_big)

    scorer = ArchitectureScorer.from_config(cfg)
    s_base = scorer.score(model_small, val_loss=0.5, eval_steps=6, batch_tokens=32)
    s_big = scorer.score(model_big, val_loss=0.5, eval_steps=6, batch_tokens=32)
    assert s_big.total > s_base.total
    assert s_big.param_cost > s_base.param_cost
    assert s_big.compute_cost > s_base.compute_cost

    s_more_steps = scorer.score(model_small, val_loss=0.5, eval_steps=12, batch_tokens=32)
    assert s_more_steps.total > s_base.total

    s_unstable = scorer.score(
        model_small,
        val_loss=0.5,
        eval_steps=6,
        batch_tokens=32,
        state_residuals=[torch.tensor([4.0])],
        grad_norm=8.0,
    )
    assert s_unstable.instability_penalty > 0.0
    assert s_unstable.total > s_base.total

    s_nan = scorer.score(model_small, val_loss=float("nan"), has_nonfinite=True)
    assert math.isinf(s_nan.total)
    assert s_nan.instability_penalty >= 1e6


def test_ablation_guard_blocks_useful_prune() -> None:
    """v0.2.0 guard blocks prune_node when ablation_delta > simplify_loss_tol."""
    cfg = load_config("configs/cpu_small.yaml")
    cfg.evolution.simplify_loss_tol = 0.002
    cfg.evolution.grace_period_cycles = 2
    spec = get_task_spec("sorting", profile="cpu_small")
    model = VERAModel.from_task_spec(spec, cfg)

    # Give all nodes age >= grace_period_cycles.
    for node in model.graph.nodes.values():
        node.age = 3

    tracker = ContributionTracker(utility_weights=cfg.evolution.utility_weights)
    # Force n3 to look low-utility overall, BUT give it ablation_delta=+0.015 (> 0.002 tol).
    for nid in model.graph.nodes.keys():
        tracker.node_metrics[nid] = NodeMetrics(
            node_id=nid,
            activation_energy=0.5 if nid != "n3" else 0.01,
            grad_saliency=0.5 if nid != "n3" else 0.0,
            out_weight=1.0 if nid != "n3" else 0.05,
            ablation_delta=0.1 if nid != "n3" else 0.015,
            utility=0.8 if nid != "n3" else 0.05,
            age=3,
            samples_seen=10,
        )

    controller = SelfEvolutionController(cfg)
    proposals_blocked = controller.propose_candidates(model, tracker=tracker)
    assert all(op != "prune_node" for op, _ in proposals_blocked)

    # Now lower n3 ablation_delta below simplify_loss_tol -> prune_node is allowed.
    tracker.node_metrics["n3"].ablation_delta = 0.0005
    proposals_allowed = controller.propose_candidates(model, tracker=tracker)
    assert any(op == "prune_node" for op, _ in proposals_allowed)
