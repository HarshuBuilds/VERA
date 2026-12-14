"""Phase 2 acceptance tests for ContributionTracker, StructuralPlasticity, and evolved checkpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from vera.data.tasks import build_task_dataloaders, get_task_spec
from vera.evolution import ContributionTracker, StructuralPlasticity
from vera.models.graph import (
    ComputationalGraph,
    INPUT_NODE,
    NodeType,
    OUTPUT_NODE,
    parse_edge_key,
)
from vera.models.vera_model import VERAModel
from vera.training import TaskLossAdapter, load_checkpoint, save_checkpoint
from vera.utils.config import load_config
from vera.utils.seed import set_seed


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _assert_dag_invariants(graph: ComputationalGraph) -> None:
    assert graph.has_path_in_to_out()
    for key in graph.edge_weights.keys():
        src, dst = parse_edge_key(key)
        assert src in graph.topo_order
        assert dst in graph.topo_order
        assert graph.topo_order[src] < graph.topo_order[dst]
    ordered = graph.topological_nodes()
    orders = [graph.topo_order[nid] for nid in ordered]
    assert orders == sorted(orders)
    for dst, srcs in graph.adjacency.items():
        for src in srcs:
            assert f"{src}__to__{dst}" in graph.edge_weights


def test_dag_topological_invariant() -> None:
    """All structural plasticity operators preserve acyclicity and __in__ -> __out__ path."""
    set_seed(42)
    graph = ComputationalGraph.build_default(hidden_dim=32, default_rank=16)
    _assert_dag_invariants(graph)

    # Repeated insertions in tight gap to trigger renumbering
    last_src = INPUT_NODE
    for idx, ntype in enumerate(
        (
            NodeType.LOW_RANK_FFN,
            NodeType.GLU_MLP,
            NodeType.TOKEN_CONV_MIX,
            NodeType.GLOBAL_CTX_MIX,
            NodeType.LOW_RANK_FFN,
            NodeType.GLU_MLP,
        )
    ):
        rec = StructuralPlasticity.add_node_zero_init(
            graph,
            src_id=last_src,
            dst_id=OUTPUT_NODE,
            node_type=ntype,
            rank=16,
            max_nodes=12,
            max_params=250_000,
        )
        assert rec.accepted
        _assert_dag_invariants(graph)
        last_src = rec.details["new_node_id"]

    # Widen, add edge, rewire edge, prune edge, prune node
    first_nid = graph.topological_nodes()[0]
    widen_rec = StructuralPlasticity.widen_node_net2net(
        graph, node_id=first_nid, delta_r=8, max_rank=32, max_params=250_000
    )
    assert widen_rec.details["new_rank"] == 24
    _assert_dag_invariants(graph)

    ordered = graph.topological_nodes()
    add_edge_rec = StructuralPlasticity.add_edge_zero_init(graph, ordered[0], ordered[-1])
    assert add_edge_rec.accepted
    _assert_dag_invariants(graph)

    # Rewire an edge safely
    if f"{INPUT_NODE}__to__{ordered[1]}" in graph.edge_weights:
        drop_e = (INPUT_NODE, ordered[1])
        add_e = (ordered[0], ordered[2])
        if f"{add_e[0]}__to__{add_e[1]}" not in graph.edge_weights:
            rewire_rec = StructuralPlasticity.rewire_edge(graph, drop_e, add_e)
            assert rewire_rec.accepted
            _assert_dag_invariants(graph)

    # Age a redundant grown node and prune it
    target_prune = last_src
    graph.nodes[target_prune].age = 3
    prune_rec = StructuralPlasticity.prune_node(
        graph, target_prune, min_nodes=3, grace_period=2
    )
    assert prune_rec.accepted
    assert target_prune not in graph.nodes
    _assert_dag_invariants(graph)


@pytest.mark.parametrize(
    "node_type",
    [
        NodeType.LOW_RANK_FFN,
        NodeType.GLU_MLP,
        NodeType.TOKEN_CONV_MIX,
        NodeType.GLOBAL_CTX_MIX,
    ],
)
def test_zero_init_growth_exact_preservation(node_type: NodeType) -> None:
    """Adding a zero-init node preserves F_G(s) and VERAModel outputs within < 1e-6 for t=1..8."""
    set_seed(42)
    cfg = load_config(_repo_root() / "configs" / "cpu_small.yaml")
    spec = get_task_spec("parity_cumulative", profile="cpu_small")
    model = VERAModel.from_task_spec(spec, cfg)
    model.eval()

    x = torch.randn(4, 12, cfg.model.hidden_dim)
    mask = torch.ones(4, 12)
    mask[0, 9:] = 0.0
    batch = {
        "inputs": torch.randint(0, 2, (4, 12)),
        "attention_mask": mask,
        "grid_shape": None,
    }

    with torch.no_grad():
        g_before = model.graph(x, mask).clone()
        step_logits_before = [
            model(batch, t_max_override=t).logits.clone() for t in range(1, 9)
        ]

    ordered = model.graph.topological_nodes()
    rec = StructuralPlasticity.add_node_zero_init(
        model.graph,
        src_id=ordered[0],
        dst_id=OUTPUT_NODE,
        node_type=node_type,
        rank=16,
        max_nodes=cfg.model.graph.max_nodes,
        max_params=cfg.model.budget.max_params,
    )
    assert rec.accepted

    with torch.no_grad():
        g_after = model.graph(x, mask)
        max_graph_diff = float((g_after - g_before).abs().max().item())
        assert max_graph_diff < 1e-6

        for t_idx, t in enumerate(range(1, 9)):
            logits_after = model(batch, t_max_override=t).logits
            max_model_diff = float((logits_after - step_logits_before[t_idx]).abs().max().item())
            assert max_model_diff < 1e-6


@pytest.mark.parametrize(
    "node_type",
    [
        NodeType.LOW_RANK_FFN,
        NodeType.GLU_MLP,
        NodeType.TOKEN_CONV_MIX,
        NodeType.GLOBAL_CTX_MIX,
    ],
)
def test_net2wider_exact_preservation(node_type: NodeType) -> None:
    """Net2Wider node widening (noise_std=0.0) preserves F_G(s) within < 1e-5."""
    set_seed(123)
    graph = ComputationalGraph.build_default(
        hidden_dim=48,
        init_node_types=[node_type.value, NodeType.LOW_RANK_FFN.value],
        default_rank=16,
    )
    x = torch.randn(4, 10, 48)
    mask = torch.ones(4, 10)
    mask[1, 7:] = 0.0

    with torch.no_grad():
        y_before = graph(x, mask).clone()

    rec = StructuralPlasticity.widen_node_net2net(
        graph,
        node_id="n0",
        delta_r=8,
        max_rank=48,
        max_params=250_000,
        noise_std=0.0,
    )
    assert rec.accepted
    assert rec.details["new_rank"] == 24
    assert len(rec.widen_remap) >= 2

    with torch.no_grad():
        y_after = graph(x, mask)
        max_diff = float((y_after - y_before).abs().max().item())
        assert max_diff < 1e-5


def test_gradient_flows_into_grown_node() -> None:
    """One backward pass after add_node_zero_init produces non-zero grads on the new node."""
    set_seed(42)
    cfg = load_config(_repo_root() / "configs" / "cpu_small.yaml")
    spec = get_task_spec("parity_cumulative", profile="cpu_small")
    loaders = build_task_dataloaders("parity_cumulative", config=cfg, seed=42)
    batch = next(iter(loaders["train"]))

    model = VERAModel.from_task_spec(spec, cfg)
    rec = StructuralPlasticity.add_node_zero_init(
        model.graph,
        src_id=INPUT_NODE,
        dst_id=OUTPUT_NODE,
        node_type=NodeType.LOW_RANK_FFN,
        rank=16,
        max_nodes=cfg.model.graph.max_nodes,
        max_params=cfg.model.budget.max_params,
    )
    new_nid = rec.details["new_node_id"]
    new_node = model.graph.nodes[new_nid]

    model.train()
    model.zero_grad(set_to_none=True)
    out = model(batch, record_hooks=True)
    loss = TaskLossAdapter().compute_loss(out.logits, batch)
    loss.backward()

    out_lin = new_node._output_linear()  # type: ignore[operator]
    assert out_lin.weight.grad is not None
    assert float(out_lin.weight.grad.abs().max().item()) > 0.0

    tracker = ContributionTracker(ema_decay=0.9, utility_weights=cfg.evolution.utility_weights)
    tracker.step_ema(model.graph, mask=batch.attention_mask, loss_computed=True)
    assert new_nid in tracker.node_metrics
    assert tracker.node_metrics[new_nid].samples_seen == 1
    assert tracker.node_metrics[new_nid].out_weight > 0.0


def test_multi_signal_pruning_safety() -> None:
    """Pruning respects min_nodes, grace_period, bridge connectivity, and dead-node tolerance."""
    set_seed(42)
    cfg = load_config(_repo_root() / "configs" / "cpu_small.yaml")
    spec = get_task_spec("parity_cumulative", profile="cpu_small")
    loaders = build_task_dataloaders("parity_cumulative", config=cfg, seed=42)
    val_batch = next(iter(loaders["val"]))
    loss_adapter = TaskLossAdapter()

    # 1. Bridge connectivity guard on single-path 4-node chain
    chain = ComputationalGraph.from_topology(
        {
            "hidden_dim": 32,
            "nodes": [
                {"node_id": "n0", "node_type": "low_rank_ffn", "rank": 16, "topo_order": 100, "age": 5},
                {"node_id": "n1", "node_type": "low_rank_ffn", "rank": 16, "topo_order": 200, "age": 5},
                {"node_id": "n2", "node_type": "low_rank_ffn", "rank": 16, "topo_order": 300, "age": 5},
                {"node_id": "n3", "node_type": "low_rank_ffn", "rank": 16, "topo_order": 400, "age": 5},
            ],
            "edges": [
                {"src": "__in__", "dst": "n0"},
                {"src": "n0", "dst": "n1"},
                {"src": "n1", "dst": "n2"},
                {"src": "n2", "dst": "n3"},
                {"src": "n3", "dst": "__out__"},
            ],
            "next_node_index": 4,
        }
    )
    with pytest.raises(ValueError, match="disconnects"):
        StructuralPlasticity.prune_node(chain, "n1", min_nodes=2, grace_period=2)

    # 2. Grace period & min_nodes guards + multi-signal dead node pruning on VERAModel
    model = VERAModel.from_task_spec(spec, cfg)
    rec = StructuralPlasticity.add_node_zero_init(
        model.graph,
        src_id=INPUT_NODE,
        dst_id=OUTPUT_NODE,
        node_type=NodeType.LOW_RANK_FFN,
        rank=16,
        max_nodes=cfg.model.graph.max_nodes,
        max_params=cfg.model.budget.max_params,
    )
    dead_nid = rec.details["new_node_id"]

    # Grace period check (age=0 < 2)
    with pytest.raises(ValueError, match="grace_period"):
        StructuralPlasticity.prune_node(model.graph, dead_nid, min_nodes=3, grace_period=2)

    # Min nodes check (current len=5, min_nodes=5)
    model.graph.nodes[dead_nid].age = 3
    with pytest.raises(ValueError, match="min_nodes"):
        StructuralPlasticity.prune_node(model.graph, dead_nid, min_nodes=5, grace_period=2)

    # Track contribution & ablation delta on dead node
    model.train()
    out = model(val_batch, record_hooks=True)
    loss = loss_adapter.compute_loss(out.logits, val_batch)
    loss.backward()

    tracker = ContributionTracker(utility_weights=cfg.evolution.utility_weights)
    tracker.step_ema(model.graph, mask=val_batch.attention_mask, loss_computed=True)

    def _ablation_loss(ablate_id: str | None) -> float:
        model.eval()
        with torch.no_grad():
            o = model(val_batch, ablate_node_id=ablate_id)
            return float(loss_adapter.compute_loss(o.logits, val_batch).item())

    utilities = tracker.compute_utility_scores(model.graph, val_ablation_fn=_ablation_loss)
    assert abs(utilities[dead_nid].ablation_delta) <= 1e-6

    prunable = StructuralPlasticity.select_prunable_nodes(
        model.graph, tracker, min_nodes=3, grace_period=2
    )
    assert dead_nid in prunable

    val_loss_before = _ablation_loss(None)
    prune_rec = StructuralPlasticity.prune_node(model.graph, dead_nid, min_nodes=3, grace_period=2)
    assert prune_rec.accepted
    val_loss_after = _ablation_loss(None)
    assert (val_loss_after - val_loss_before) <= 1e-5


def test_evolved_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Grow + widen + rewire + prune -> save -> load preserves exact topology & bit-identical logits."""
    set_seed(42)
    cfg = load_config(_repo_root() / "configs" / "cpu_small.yaml")
    spec = get_task_spec("parity_cumulative", profile="cpu_small")
    loaders = build_task_dataloaders("parity_cumulative", config=cfg, seed=42)
    batch = next(iter(loaders["val"]))

    model = VERAModel.from_task_spec(spec, cfg)

    # 1. Grow
    add_rec = StructuralPlasticity.add_node_zero_init(
        model.graph,
        src_id=INPUT_NODE,
        dst_id=OUTPUT_NODE,
        node_type=NodeType.GLU_MLP,
        rank=16,
        max_nodes=cfg.model.graph.max_nodes,
        max_params=cfg.model.budget.max_params,
    )
    grown_id = add_rec.details["new_node_id"]

    # 2. Widen
    StructuralPlasticity.widen_node_net2net(
        model.graph, node_id="n0", delta_r=8, max_rank=cfg.model.graph.max_rank
    )

    # 3. Rewire (add shortcut n0 -> __out__ if missing or n0 -> grown_id, drop duplicate)
    StructuralPlasticity.add_edge_zero_init(model.graph, "n0", grown_id)
    if "n0__to____out__" in model.graph.edge_weights:
        StructuralPlasticity.rewire_edge(
            model.graph, drop_edge=("n0", "__out__"), add_edge=("n1", grown_id)
        )

    # 4. Prune an aged node
    model.graph.nodes["n3"].age = 4
    StructuralPlasticity.prune_node(model.graph, "n3", min_nodes=3, grace_period=2)

    # Run 1 optimizer step so all weights & edge weights are non-default
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()
    loss = TaskLossAdapter().compute_loss(model(batch).logits, batch)
    loss.backward()
    opt.step()
    opt.zero_grad()

    model.eval()
    with torch.no_grad():
        logits_before = model(batch).logits.clone()
    topo_before = model.serialize_topology()

    ckpt_path = tmp_path / "evolved_vera.pt"
    save_checkpoint(
        path=ckpt_path,
        model=model,
        config=cfg,
        task_spec=spec,
        optimizer=opt,
        epoch=3,
        best_val_loss=float(loss.item()),
        best_val_metric=0.75,
        evolution_history=[add_rec.to_dict()],
    )

    # Load standalone (model=None)
    loaded = load_checkpoint(ckpt_path, restore_rng=False)
    rebuilt = loaded["model"]
    assert isinstance(rebuilt, VERAModel)
    assert loaded["topology"] == topo_before
    assert rebuilt.serialize_topology() == topo_before

    rebuilt.eval()
    with torch.no_grad():
        logits_rebuilt = rebuilt(batch).logits
    assert torch.equal(logits_before, logits_rebuilt)

    # Also test loading into an existing un-evolved VERAModel instance
    fresh_model = VERAModel.from_task_spec(spec, cfg)
    load_checkpoint(ckpt_path, model=fresh_model, restore_rng=False)
    assert fresh_model.serialize_topology() == topo_before
    fresh_model.eval()
    with torch.no_grad():
        logits_fresh = fresh_model(batch).logits
    assert torch.equal(logits_before, logits_fresh)
