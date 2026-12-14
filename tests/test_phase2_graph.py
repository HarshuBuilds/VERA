"""Phase 2 tests for NodeModule, ComputationalGraph, and VERAModel."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from vera.data.tasks import TASK_REGISTRY, build_task_dataloaders, get_task_spec
from vera.models import (
    INPUT_NODE,
    OUTPUT_NODE,
    ComputationalGraph,
    NodeModule,
    NodeType,
    VERAModel,
    edge_key,
)
from vera.utils.config import load_config
from vera.utils.profiling import count_active_params


@pytest.mark.parametrize("node_type", list(NodeType))
def test_node_module_shapes_zero_init_and_net2wider(node_type: NodeType) -> None:
    """Every NodeType preserves (B, L, d), respects masks, zero-inits, and widens exactly."""
    torch.manual_seed(7)
    b, seq_len, d, r = 4, 10, 48, 16
    node = NodeModule("n0", node_type, hidden_dim=d, rank=r)
    x = torch.randn(b, seq_len, d)
    mask = torch.ones(b, seq_len)
    mask[:, -3:] = 0.0

    y = node(x, mask)
    assert y.shape == (b, seq_len, d)
    assert torch.isfinite(y).all()
    assert torch.allclose(y[:, -3:, :], torch.zeros(b, 3, d))
    assert node.param_count() > 0
    assert node.estimate_flops(b * seq_len) > 0

    # Net2Wider exact preservation (noise_std=0.0).
    remap = node.widen_rank(delta_r=8, max_rank=48, noise_std=0.0)
    assert node.rank == 24
    assert len(remap) >= 2
    y_wider = node(x, mask)
    max_diff = (y_wider - y).abs().max().item()
    assert max_diff < 1e-5, f"{node_type} widen diff={max_diff}"

    # Zero-init output produces exact zero.
    node.zero_init_output()
    y_zero = node(x, mask)
    assert y_zero.abs().max().item() == 0.0


def test_computational_graph_dag_invariants_and_serialization() -> None:
    """DAG rejects cycles, checks in->out paths, records hooks, and roundtrips topology."""
    torch.manual_seed(11)
    graph = ComputationalGraph.build_default(hidden_dim=48, default_rank=16)

    topo_nodes = graph.topological_nodes()
    assert topo_nodes == ["n0", "n1", "n2", "n3"]
    for key in graph.edge_weights.keys():
        src, dst = key.split("__to__")
        assert graph.topo_order[src] < graph.topo_order[dst]

    assert graph.has_path_in_to_out() is True
    assert graph.has_path_in_to_out(excluded_node="n0") is True
    assert graph.has_path_in_to_out(excluded_node=INPUT_NODE) is False

    # Adding a backward edge must raise ValueError.
    with pytest.raises(ValueError):
        graph._register_edge_internal("n3", "n0", 1.0)

    # Topology serialization & reconstruction roundtrip.
    s_t = torch.randn(3, 8, 48, requires_grad=True)
    mask = torch.ones(3, 8)
    out1 = graph(s_t, mask, record_hooks=True)
    assert INPUT_NODE in graph.last_node_outputs
    assert OUTPUT_NODE in graph.last_node_inputs
    assert set(graph.last_node_outputs.keys()) >= {INPUT_NODE, "n0", "n1", "n2", "n3"}

    loss = out1.pow(2).mean()
    loss.backward()
    for nid in ("n0", "n1", "n2", "n3"):
        assert graph.last_node_outputs[nid].grad is not None
        assert graph.last_node_inputs[nid].grad is not None

    topo_dict = graph.serialize_topology()
    rebuilt = ComputationalGraph.from_topology(topo_dict, hidden_dim=48)
    rebuilt.load_state_dict(graph.state_dict())
    with torch.no_grad():
        out2 = rebuilt(s_t.detach(), mask)
    assert torch.allclose(out1.detach(), out2, atol=1e-6)


def test_ablation_masking_zeroes_only_target_node() -> None:
    """ablate_node_id masks the target node output without mutating parameters."""
    torch.manual_seed(13)
    graph = ComputationalGraph.build_default(hidden_dim=32, default_rank=16)
    x = torch.randn(2, 6, 32)
    mask = torch.ones(2, 6)
    with torch.no_grad():
        full_out = graph(x, mask)
        abl_out = graph(x, mask, ablate_node_id="n0")
    assert not torch.allclose(full_out, abl_out)

    # Zeroing node n0 manually must match ablate_node_id="n0".
    with torch.no_grad():
        graph.nodes["n0"].zero_init_output()
        manual_out = graph(x, mask)
    assert torch.allclose(abl_out, manual_out, atol=1e-6)


@pytest.mark.parametrize("task_name", list(TASK_REGISTRY.keys()))
def test_vera_model_all_7_tasks_and_budgets(task_name: str) -> None:
    """VERAModel runs forward/backward on all 7 tasks within CPU-small and CPU-medium budgets."""
    cfg_small = load_config("configs/cpu_small.yaml")
    cfg_med = load_config("configs/cpu_medium.yaml")
    spec = get_task_spec(task_name, profile="cpu_small")
    loaders = build_task_dataloaders(task_name, cfg_small, seed=42, ood=False)
    batch = next(iter(loaders["train"]))

    model = VERAModel.from_task_spec(spec, cfg_small)
    p_small = count_active_params(model)
    assert 10_000 <= p_small <= 100_000, f"{task_name}: p_small={p_small}"
    assert model.estimate_step_flops(batch.inputs.shape[0] * batch.inputs.shape[1]) > 0

    # Default fast path: only final state decoded.
    out = model(batch)
    assert len(out.all_step_logits) == 1
    assert torch.isfinite(out.logits).all()

    # Diagnostic / Ponder path: all steps decoded + hooks recorded.
    out_all = model(batch, decode_all_steps=True, record_hooks=True)
    assert len(out_all.all_step_logits) == cfg_small.computation.t_max
    assert len(model.graph.recorded_node_outputs["n0"]) == cfg_small.computation.t_max

    if out_all.logits.ndim == 3:
        loss = F.cross_entropy(out_all.logits.reshape(-1, spec.output_dim), batch.targets.reshape(-1))
    else:
        loss = F.cross_entropy(out_all.logits, batch.targets)
    model.zero_grad()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.parameters())

    # Check cpu_medium budget.
    spec_med = get_task_spec(task_name, profile="cpu_medium")
    model_med = VERAModel.from_task_spec(spec_med, cfg_med)
    p_med = count_active_params(model_med)
    assert 10_000 <= p_med <= 250_000, f"{task_name}: p_med={p_med}"


def test_vera_model_topology_reload_roundtrip() -> None:
    """VERAModel.serialize_topology + load_topology + state_dict yields bit-identical output."""
    cfg = load_config("configs/cpu_small.yaml")
    spec = get_task_spec("parity_cumulative", profile="cpu_small")
    loaders = build_task_dataloaders("parity_cumulative", cfg, seed=42)
    batch = next(iter(loaders["train"]))

    m1 = VERAModel.from_task_spec(spec, cfg)
    m1.eval()
    with torch.no_grad():
        out1 = m1(batch).logits

    topo = m1.serialize_topology()
    m2 = VERAModel.from_task_spec(spec, cfg, topology=topo)
    m2.load_topology(topo)
    m2.load_state_dict(m1.state_dict())
    m2.eval()
    with torch.no_grad():
        out2 = m2(batch).logits

    assert torch.equal(out1, out2)
    assert edge_key("__in__", "n0") in m2.graph.edge_weights
