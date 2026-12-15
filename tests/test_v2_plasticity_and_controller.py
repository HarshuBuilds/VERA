"""V2 tests for Categories 6, 9, 10, 11, and 12 (Plasticity, Audit A3/A5, Controller)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
from torch.optim import AdamW

from vera.computation.halting import HaltingMode
from vera.data.tasks import build_task_dataloaders, get_task_spec
from vera.evolution import (
    ArchitectureScorer,
    ContributionTracker,
    LearnedEvolutionController,
    OptimizerStatePreserver,
    SelfEvolutionController,
    StructuralPlasticity,
    TelemetryState,
)
from vera.evolution.learned_controller import CONTROLLER_ACTIONS, TELEMETRY_FEATURES
from vera.evolution.plasticity import _estimate_widen_added_params
from vera.models import ComputationalGraph, INPUT_NODE, NodeType, OUTPUT_NODE, VERAModel
from vera.models.graph import CAUSAL_NODE_TYPES
from vera.training.losses import TaskLossAdapter
from vera.utils.config import load_config
from vera.utils.seed import set_seed


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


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


# ---------------------------------------------------------------------------
# Category 6: DAG Invariants, CausalNode Param Estimation & Dynamic model.graph
# ---------------------------------------------------------------------------


def test_dag_invariants_specialization_and_dynamic_graph_post_rollback() -> None:
    """DAG invariants hold across V2 helpers, and model.graph resolves dynamically post-rollback."""
    set_seed(42)
    cfg = load_config(_repo_root() / "configs" / "v2_cpu_small.yaml")
    cfg.evolution.trial_steps = 2
    spec = get_task_spec("parity_cumulative", profile=cfg.project.profile)
    loaders = build_task_dataloaders("parity_cumulative", config=cfg, seed=42)

    model = VERAModel.from_task_spec(spec, cfg)
    assert StructuralPlasticity.verify_dag_invariants(model.graph)

    # Function-preserving CausalNode specialization (< 1e-6)
    batch = next(iter(loaders["evo_val"]))
    model.eval()
    with torch.no_grad():
        logits_before = model(batch).logits.clone()

    rec = StructuralPlasticity.specialize_node_zero_init(
        model.graph,
        node_type=NodeType.CAUSAL_GATED,
        rank=16,
        max_nodes=cfg.model.graph.max_nodes,
        max_params=cfg.model.budget.max_params,
    )
    assert rec.accepted
    assert StructuralPlasticity.verify_dag_invariants(model.graph)
    with torch.no_grad():
        logits_after = model(batch).logits
        assert float((logits_after - logits_before).abs().max().item()) < 1e-6

    # Dynamic model.graph resolution post-rollback (Audit A4 regression guard)
    optimizer = AdamW(model.parameters(), lr=2e-3)
    _train_few_steps(model, optimizer, loaders["train"], steps=2)
    base_topo = copy.deepcopy(model.serialize_topology())
    stale_graph_ref = model.graph

    def _failing_candidate(g: ComputationalGraph):
        mut = StructuralPlasticity.add_node_zero_init(
            g, INPUT_NODE, OUTPUT_NODE, NodeType.LOW_RANK_FFN, rank=16
        )
        ek = mut.added_param_names[-1].split(".", 1)[1]
        with torch.no_grad():
            g.edge_weights[ek].fill_(float("nan"))
        return mut

    ctrl = SelfEvolutionController(cfg)
    decision = ctrl.evaluate_and_step(
        epoch=4,
        trigger="manual",
        model=model,
        optimizer=optimizer,
        train_loader=loaders["train"],
        val_loader=loaders["evo_val"],
        candidate_overrides=[("add_node", _failing_candidate)],
    )
    assert not decision.accepted
    assert decision.reason == "rollback_instability"
    # _restore_snapshot replaces model.core.graph; dynamic model.graph must reflect base topology.
    assert model.graph is not stale_graph_ref
    assert len(model.graph.nodes) == len(base_topo["nodes"])
    assert len(model.graph.edge_weights) == len(base_topo["edges"])
    assert StructuralPlasticity.verify_dag_invariants(model.graph)


@pytest.mark.parametrize("node_type", list(CAUSAL_NODE_TYPES))
def test_causal_widen_added_params_exact_estimate(node_type: NodeType) -> None:
    """_estimate_widen_added_params matches actual parameter delta across all CausalNode types."""
    set_seed(11)
    graph = ComputationalGraph.build_default(
        hidden_dim=48,
        init_node_types=[node_type.value, NodeType.LOW_RANK_FFN.value],
        default_rank=16,
    )
    node = graph.nodes["n0"]
    before_params = sum(p.numel() for p in graph.parameters() if p.requires_grad)
    est = _estimate_widen_added_params(node, delta_r=8)  # type: ignore[arg-type]

    rec = StructuralPlasticity.widen_node_net2net(
        graph, node_id="n0", delta_r=8, max_rank=48, noise_std=0.0
    )
    after_params = sum(p.numel() for p in graph.parameters() if p.requires_grad)
    actual = after_params - before_params
    assert est == actual
    assert rec.params_after - rec.params_before == actual


# ---------------------------------------------------------------------------
# Category 9: Multi-Signal Utility & Pruning Safety
# ---------------------------------------------------------------------------


def test_multi_signal_utility_distinguishes_useful_from_merely_active() -> None:
    """Useful varying/ablation-critical nodes outscore merely-active constant nodes."""
    set_seed(13)
    graph = ComputationalGraph.build_default(
        hidden_dim=16,
        init_node_types=[
            NodeType.LOW_RANK_FFN.value,
            NodeType.LOW_RANK_FFN.value,
            NodeType.LOW_RANK_FFN.value,
        ],
        default_rank=8,
    )
    tracker = ContributionTracker(ema_decay=0.8)

    # Simulate hooked forward/backward where n0 is genuinely informative and n2 is constant/dead.
    bsz, seq_len, d = 4, 8, 16
    graph.clear_recorded_hooks()
    x_var = torch.randn(bsz, seq_len, d, requires_grad=True)
    o_useful = torch.randn(bsz, seq_len, d, requires_grad=True)
    o_const = torch.ones(bsz, seq_len, d, requires_grad=True) * 2.0
    o_mid = torch.randn(bsz, seq_len, d, requires_grad=True) * 0.3

    o_useful_s2 = o_useful * 1.4
    o_mid_s2 = o_mid * 1.1
    o_useful.retain_grad()
    o_useful_s2.retain_grad()
    o_const.retain_grad()
    o_mid.retain_grad()
    o_mid_s2.retain_grad()

    graph.recorded_node_outputs[INPUT_NODE] = [x_var]
    graph.recorded_node_outputs["n0"] = [o_useful, o_useful_s2]
    graph.recorded_node_outputs["n1"] = [o_mid, o_mid_s2]
    graph.recorded_node_outputs["n2"] = [o_const, o_const]

    loss = (o_useful.pow(2).mean()) + 0.1 * (o_mid.pow(2).mean()) + 0.0 * o_const.sum()
    loss.backward()

    tracker.step_ema(graph, loss_computed=True)
    ablation_map = {None: 0.50, "n0": 0.72, "n1": 0.55, "n2": 0.50}
    scores = tracker.compute_utility_scores(graph, val_ablation_fn=lambda nid: ablation_map[nid])

    assert scores["n0"].activation_variance > 0.1
    assert scores["n0"].step_variance > 0.0
    assert scores["n2"].activation_variance < 1e-6
    assert scores["n2"].activation_energy > 0.5  # high raw energy, yet constant!
    assert scores["n0"].utility > scores["n2"].utility
    assert scores["n0"].historical_contribution > 0.0
    assert scores["n0"].cost_adjusted_utility > 0.0

    # Verify edge utilization is populated
    edge_utils = tracker.compute_edge_utilities(graph)
    assert len(edge_utils) == len(graph.edge_weights)
    assert any(em.utilization > 0.0 for em in edge_utils.values())

    # Pruning safety: age + ablation guard + min_nodes + bridge path
    graph.nodes["n2"].age = 3
    prunable = StructuralPlasticity.select_prunable_nodes(
        graph, tracker, min_nodes=2, grace_period=2, utility_threshold=0.5
    )
    assert "n2" in prunable
    # n0 has ablation_delta=0.22 > 1e-5 and higher utility; ensure bridge/min_nodes enforced
    with pytest.raises(ValueError, match="min_nodes"):
        StructuralPlasticity.prune_node(graph, "n2", min_nodes=3, grace_period=2)


# ---------------------------------------------------------------------------
# Category 10: Multi-Group OptimizerStatePreserver (Audit A5 + CausalNode)
# ---------------------------------------------------------------------------


def test_multigroup_optimizer_state_preservation_across_mutations() -> None:
    """Distinct param_groups (LRs/weight_decays) survive add_node, widen_node, prune_node."""
    set_seed(42)
    cfg = load_config(_repo_root() / "configs" / "v2_cpu_small.yaml")
    spec = get_task_spec("parity_cumulative", profile=cfg.project.profile)
    loaders = build_task_dataloaders("parity_cumulative", config=cfg, seed=42)

    model = VERAModel.from_task_spec(spec, cfg)
    non_graph_params = [
        p
        for name, p in model.named_parameters()
        if not name.startswith("core.graph.") and p.requires_grad
    ]
    graph_params = [p for p in model.graph.parameters() if p.requires_grad]

    # Put non-graph params in group 0 (lr=5e-4) and graph params in group 1 (lr=3e-3)
    # so collapsing into saved_groups[0] would immediately corrupt LRs and membership!
    optimizer = AdamW(
        [
            {"params": non_graph_params, "lr": 5e-4, "weight_decay": 0.0},
            {"params": graph_params, "lr": 3e-3, "weight_decay": 0.02},
        ]
    )
    _train_few_steps(model, optimizer, loaders["train"], steps=3)

    # 1. add_node
    snap0 = OptimizerStatePreserver.snapshot(model, optimizer)
    assert len(snap0["param_groups"]) == 2
    mut_add = StructuralPlasticity.add_node_zero_init(
        model.graph, INPUT_NODE, OUTPUT_NODE, NodeType.CAUSAL_GATED, rank=16
    )
    OptimizerStatePreserver.restore(model, optimizer, snap0, mut_add)

    assert len(optimizer.param_groups) == 2
    assert optimizer.param_groups[0]["lr"] == pytest.approx(5e-4)
    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.0)
    assert optimizer.param_groups[1]["lr"] == pytest.approx(3e-3)
    assert optimizer.param_groups[1]["weight_decay"] == pytest.approx(0.02)

    group0_ids = {id(p) for p in optimizer.param_groups[0]["params"]}
    group1_ids = {id(p) for p in optimizer.param_groups[1]["params"]}
    for p in non_graph_params:
        assert id(p) in group0_ids
    new_nid = mut_add.details["new_node_id"]
    for p in model.graph.nodes[new_nid].parameters():
        assert id(p) in group1_ids

    # Run a step so the new CausalNode gets AdamW moments
    _train_few_steps(model, optimizer, loaders["train"], steps=2)

    # 2. widen_node on the CausalNode and verify c_j^-1 / c_j^-2 on causal.w_out.weight
    snap_widen = OptimizerStatePreserver.snapshot(model, optimizer)
    w_out_key = f"core.graph.nodes.{new_nid}.causal.w_out.weight"
    old_m = snap_widen["state_by_name"][w_out_key]["exp_avg"].clone()
    old_v = snap_widen["state_by_name"][w_out_key]["exp_avg_sq"].clone()

    mut_widen = StructuralPlasticity.widen_node_net2net(
        model.graph, new_nid, delta_r=8, max_rank=48, noise_std=0.0
    )
    OptimizerStatePreserver.restore(model, optimizer, snap_widen, mut_widen)

    assert len(optimizer.param_groups) == 2
    assert optimizer.param_groups[1]["lr"] == pytest.approx(3e-3)
    widened_param = model.graph.nodes[new_nid].causal.w_out.weight
    assert id(widened_param) in {id(p) for p in optimizer.param_groups[1]["params"]}

    _, src_indices, slot_divisors = mut_widen.widen_remap[f"nodes.{new_nid}.causal.w_out.weight"]
    idx_t = torch.tensor(src_indices, dtype=torch.long)
    div_t = torch.tensor(slot_divisors, dtype=old_m.dtype).unsqueeze(0)
    assert torch.allclose(
        optimizer.state[widened_param]["exp_avg"], old_m.index_select(1, idx_t) / div_t, atol=1e-6
    )
    assert torch.allclose(
        optimizer.state[widened_param]["exp_avg_sq"],
        old_v.index_select(1, idx_t) / div_t.pow(2),
        atol=1e-7,
    )

    # 3. prune_node keeps both param groups & non-graph states intact
    model.graph.nodes[new_nid].age = 4
    snap_prune = OptimizerStatePreserver.snapshot(model, optimizer)
    mut_prune = StructuralPlasticity.prune_node(model.graph, new_nid, min_nodes=3, grace_period=2)
    OptimizerStatePreserver.restore(model, optimizer, snap_prune, mut_prune)

    assert len(optimizer.param_groups) == 2
    assert optimizer.param_groups[0]["lr"] == pytest.approx(5e-4)
    assert optimizer.param_groups[1]["lr"] == pytest.approx(3e-3)
    _train_few_steps(model, optimizer, loaders["train"], steps=1)


# ---------------------------------------------------------------------------
# Category 11: Cooldowns, min_eval_window, Token-Normalized Budget & Ponder Trials
# ---------------------------------------------------------------------------


def test_min_eval_window_and_cooldowns() -> None:
    """min_eval_window blocks premature back-to-back mutations; cooldowns isolate failed ops."""
    cfg = load_config(_repo_root() / "configs" / "v2_cpu_small.yaml")
    cfg.evolution.warmup_epochs = 2
    cfg.evolution.interval_epochs = 1
    cfg.evolution.plateau_patience = 2
    cfg.evolution.cooldown_cycles = 2

    ctrl = SelfEvolutionController(cfg, min_eval_window=3)

    assert ctrl.should_trigger(epoch=1, val_loss=1.0) == (False, "warmup")
    assert ctrl.should_trigger(epoch=2, val_loss=1.0) == (True, "periodic")

    ctrl.last_evolve_epoch = 2
    assert ctrl.should_trigger(epoch=3, val_loss=1.0) == (False, "min_eval_window")
    assert ctrl.should_trigger(epoch=4, val_loss=1.0) == (False, "min_eval_window")
    assert ctrl.should_trigger(epoch=5, val_loss=1.0) == (True, "periodic")

    # Cooldown ticks down across cycles
    ctrl._step_cooldowns(set_cooldown_ops=["add_node"])
    assert ctrl._is_on_cooldown("add_node")
    assert not ctrl._is_on_cooldown("widen_node")
    ctrl._step_cooldowns()
    assert ctrl._is_on_cooldown("add_node")
    ctrl._step_cooldowns()
    assert not ctrl._is_on_cooldown("add_node")


def test_compute_budget_token_normalization_and_ponder_trial_loss() -> None:
    """Audit A3: compute_cost is invariant to batch_tokens & _run_trial_steps propagates ponder_kl_loss."""
    set_seed(42)
    cfg = load_config(_repo_root() / "configs" / "v2_cpu_small.yaml")
    cfg.evolution.trial_steps = 2
    spec = get_task_spec("parity_cumulative", profile=cfg.project.profile)
    loaders = build_task_dataloaders("parity_cumulative", config=cfg, seed=42)

    model = VERAModel.from_task_spec(spec, cfg, halting_mode=HaltingMode.HYBRID)
    scorer = ArchitectureScorer.from_config(cfg)

    s_small_batch = scorer.score(model, val_loss=0.5, eval_steps=6.0, batch_tokens=16)
    s_large_batch = scorer.score(model, val_loss=0.5, eval_steps=6.0, batch_tokens=256)
    assert s_small_batch.compute_cost == pytest.approx(s_large_batch.compute_cost, rel=1e-6)
    assert s_small_batch.total == pytest.approx(s_large_batch.total, rel=1e-6)

    # _evaluate_validation sums all evaluated tokens across batches
    adapter = TaskLossAdapter()
    _, _, eval_tokens, _ = SelfEvolutionController._evaluate_validation(
        model, loaders["evo_val"], adapter, "cpu"
    )
    expected_tokens = sum(
        b.inputs.shape[0] * b.inputs.shape[1] for b in loaders["evo_val"]
    )
    assert eval_tokens == expected_tokens

    # _run_trial_steps must train halting_head via compute_ponder_task_loss in HYBRID mode
    ctrl = SelfEvolutionController(cfg)
    opt = AdamW(model.parameters(), lr=2e-3)
    proj_before = model.halting_head.proj.weight.detach().clone()
    has_nonfinite, _ = ctrl._run_trial_steps(model, opt, loaders["train"], adapter, "cpu")
    assert not has_nonfinite
    proj_after = model.halting_head.proj.weight.detach()
    assert not torch.equal(proj_before, proj_after)


def test_rule_based_v2_proposes_causal_node_when_absent() -> None:
    """Rule-Based V2 prioritizes CausalNode insertion when allowed and missing."""
    cfg = load_config(_repo_root() / "configs" / "v2_cpu_small.yaml")
    cfg.model.graph.init_node_types = [
        "low_rank_ffn",
        "glu_mlp",
        "token_conv_mix",
        "global_ctx_mix",
    ]
    spec = get_task_spec("parity_cumulative", profile=cfg.project.profile)
    model = VERAModel.from_task_spec(spec, cfg)
    assert not model.graph.has_causal_nodes()

    ctrl = SelfEvolutionController(cfg)
    proposals = ctrl.propose_candidates(model, tracker=ContributionTracker())
    add_fns = [fn for op, fn in proposals if op == "add_node"]
    assert len(add_fns) == 1
    mut = add_fns[0](model.graph)
    assert mut.details["node_type"] in {nt.value for nt in CAUSAL_NODE_TYPES}


# ---------------------------------------------------------------------------
# Category 12: LearnedEvolutionController (Dev-Only, Deterministic, Keep)
# ---------------------------------------------------------------------------


def test_learned_controller_determinism_dev_only_and_reward_update() -> None:
    """LearnedEvolutionController (~1k params) is deterministic, dev-only, and updates on reward."""
    c1 = LearnedEvolutionController(seed=123, deterministic=True)
    c2 = LearnedEvolutionController(seed=123, deterministic=True)
    assert 500 <= c1.param_count() <= 2000

    telemetry = TelemetryState(
        train_loss=0.65,
        evo_val_loss=0.70,
        loss_slope=-0.02,
        plateau_duration=2.0,
        node_count_ratio=0.4,
        param_ratio=0.35,
        compute_cost=0.6,
        min_utility=0.12,
        grad_norm_ratio=0.4,
        prev_accept_rate=0.5,
        prev_rollback_rate=0.5,
        generalization_gap=0.05,
    )
    assert len(telemetry.to_list()) == len(TELEMETRY_FEATURES)

    a1, nt1, info1 = c1.select_action(telemetry, valid_actions=CONTROLLER_ACTIONS, split="evo_val")
    a2, nt2, info2 = c2.select_action(telemetry, valid_actions=CONTROLLER_ACTIONS, split="evo_val")
    assert a1 == a2
    assert nt1 == nt2
    assert info1["action_prob"] == pytest.approx(info2["action_prob"])

    # Strict zero-test-leakage guards
    for bad_split in ("test", "final_test", "ood_test"):
        with pytest.raises(ValueError, match="dev-only"):
            c1.select_action(telemetry, split=bad_split)
        with pytest.raises(ValueError, match="dev-only"):
            c1.observe_outcome("keep", telemetry, 0.7, 0.7, False, split=bad_split)

    # Online reward update shifts weights & logs dev reward -(score_after - score_before)
    w_before = c1.net.action_head.weight.detach().clone()
    reward = c1.observe_outcome(
        action=a1,
        node_type=nt1,
        state=telemetry,
        score_before=0.80,
        score_after=0.70,
        accepted=True,
        split="evo_val",
    )
    assert reward == pytest.approx(0.10)
    assert c1.update_count == 1
    assert c1.action_counts[a1] == 1
    assert not torch.equal(w_before, c1.net.action_head.weight.detach())


def test_learned_controller_keep_action_handling() -> None:
    """When LearnedEvolutionController selects 'keep', structure & weights stay untouched."""
    set_seed(42)
    cfg = load_config(_repo_root() / "configs" / "v2_cpu_small.yaml")
    cfg.evolution.trial_steps = 2
    spec = get_task_spec("parity_cumulative", profile=cfg.project.profile)
    loaders = build_task_dataloaders("parity_cumulative", config=cfg, seed=42)

    model = VERAModel.from_task_spec(spec, cfg)
    optimizer = AdamW(model.parameters(), lr=2e-3)
    _train_few_steps(model, optimizer, loaders["train"], steps=2)

    lc = LearnedEvolutionController(seed=42, ucb_coeff=0.0, deterministic=True)
    # Bias action_head cleanly toward "keep" for this unit test.
    with torch.no_grad():
        lc.net.action_head.weight.zero_()
        lc.net.action_head.bias.fill_(-5.0)
        lc.net.action_head.bias[CONTROLLER_ACTIONS.index("keep")] = 5.0

    ctrl = SelfEvolutionController(cfg, learned_controller=lc)
    base_topo = copy.deepcopy(model.serialize_topology())
    base_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    decision = ctrl.evaluate_and_step(
        epoch=4,
        trigger="periodic",
        model=model,
        optimizer=optimizer,
        train_loader=loaders["train"],
        val_loader=loaders["evo_val"],
        tracker=ContributionTracker(),
        train_loss=0.68,
    )
    assert decision.operator == "keep"
    assert decision.accepted is False
    assert decision.reason == "keep_structure"
    assert decision.controller_type == "learned_controller"
    assert decision.candidates_evaluated == 0
    assert decision.nodes_before == decision.nodes_after
    assert decision.edges_before == decision.edges_after
    assert model.serialize_topology()["edges"] == base_topo["edges"]
    for k, v in base_sd.items():
        assert torch.equal(model.state_dict()[k], v)
    assert lc.update_count == 1
    assert lc.action_counts["keep"] == 1


def test_learned_controller_end_to_end_mutation_and_state_dict() -> None:
    """LearnedEvolutionController drives evaluate_and_step mutations and roundtrips state_dict."""
    set_seed(7)
    cfg = load_config(_repo_root() / "configs" / "v2_cpu_small.yaml")
    cfg.evolution.trial_steps = 2
    spec = get_task_spec("parity_cumulative", profile=cfg.project.profile)
    loaders = build_task_dataloaders("parity_cumulative", config=cfg, seed=7)

    model = VERAModel.from_task_spec(spec, cfg)
    optimizer = AdamW(model.parameters(), lr=2e-3)
    _train_few_steps(model, optimizer, loaders["train"], steps=2)

    lc = LearnedEvolutionController(seed=7, deterministic=True)
    ctrl = SelfEvolutionController(cfg, learned_controller=lc)
    decision = ctrl.evaluate_and_step(
        epoch=4,
        trigger="periodic",
        model=model,
        optimizer=optimizer,
        train_loader=loaders["train"],
        val_loader=loaders["evo_val"],
        tracker=ContributionTracker(),
        train_loss=0.69,
    )
    assert decision.controller_type == "learned_controller"
    assert decision.eval_tokens > 0
    assert lc.update_count == 1
    assert len(lc.reward_history) == 1

    saved = lc.state_dict()
    lc_restored = LearnedEvolutionController(seed=999)
    lc_restored.load_state_dict(saved)
    assert lc_restored.update_count == lc.update_count
    assert lc_restored.action_counts == lc.action_counts
    for k in lc.net.state_dict():
        assert torch.equal(lc.net.state_dict()[k], lc_restored.net.state_dict()[k])

