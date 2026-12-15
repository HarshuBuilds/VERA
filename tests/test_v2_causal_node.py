"""V2 tests for CausalNode, RecursiveCore T=64 stability, causality, Net2Wider, and roundtrip."""

from __future__ import annotations

import ast
import inspect
import time
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from vera.data.tasks import build_task_dataloaders, get_task_spec
from vera.evolution import OptimizerStatePreserver, StructuralPlasticity
from vera.models import (
    CausalNode,
    ComputationalGraph,
    INPUT_NODE,
    NodeModule,
    NodeType,
    OUTPUT_NODE,
    RecursiveCore,
    VERAModel,
)
from vera.models import causal as causal_module
from vera.models.causal import CAUSAL_MECHANISMS, associative_gated_scan
from vera.training import TaskLossAdapter
from vera.utils.config import load_config
from vera.utils.seed import set_seed


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


CAUSAL_NODE_TYPES = [
    NodeType.CAUSAL_GATED,
    NodeType.CAUSAL_GRU,
    NodeType.CAUSAL_CONV_SCAN,
    NodeType.CAUSAL_BIDIR,
]


# ---------------------------------------------------------------------------
# Category 4: RecursiveCore Stability (T=64)
# ---------------------------------------------------------------------------


def test_recursive_core_stability_t64_with_causal_nodes() -> None:
    """Unrolling RecursiveCore with CausalNodes for T=64 keeps states bounded, finite, and mask-zero."""
    set_seed(42)
    bsz, seq_len, d, rank = 4, 20, 48, 16
    graph = ComputationalGraph.build_default(
        hidden_dim=d,
        init_node_types=[
            NodeType.CAUSAL_GATED.value,
            NodeType.CAUSAL_CONV_SCAN.value,
            NodeType.CAUSAL_BIDIR.value,
            NodeType.CAUSAL_GRU.value,
        ],
        default_rank=rank,
    )
    core = RecursiveCore(hidden_dim=d, graph_module=graph, damping=0.5, max_step_embed=64)
    h_0 = torch.randn(bsz, seq_len, d)
    u = torch.randn(bsz, seq_len, d)
    mask = torch.ones(bsz, seq_len)
    mask[0, 12:] = 0.0
    mask[2, 16:] = 0.0
    h_0 = h_0 * mask.unsqueeze(-1)
    u = u * mask.unsqueeze(-1)

    carry: dict[str, torch.Tensor] = {}
    h_final, states, residuals = core(h_0, u, mask, num_steps=64, carry_states=carry)

    assert len(states) == 64
    assert len(residuals) == 64
    assert len(carry) == 4
    assert torch.isfinite(h_final).all()
    assert torch.allclose(h_final[0, 12:], torch.zeros(8, d))
    assert torch.allclose(h_final[2, 16:], torch.zeros(4, d))

    for h_t, res in zip(states, residuals):
        assert torch.isfinite(h_t).all()
        assert h_t.norm(dim=-1).max().item() < 100.0
        assert torch.isfinite(res).all()
        assert (res >= 0.0).all()
        assert torch.allclose(h_t[0, 12:], torch.zeros(8, d))
        assert torch.allclose(h_t[2, 16:], torch.zeros(4, d))


# ---------------------------------------------------------------------------
# Category 5: CausalNode Interface, Causality, Parity, Variable L & Latency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mechanism", list(CAUSAL_MECHANISMS))
@pytest.mark.parametrize("direction", ["forward", "backward", "bidirectional"])
def test_causal_node_interface_context_and_carry(mechanism: str, direction: str) -> None:
    """CausalNode supports all 4 mechanisms, 3 directions, dict/tensor context, and carry shapes."""
    set_seed(7)
    bsz, seq_len, d, rank = 3, 14, 48, 16
    node = CausalNode(hidden_dim=d, rank=rank, mechanism=mechanism)
    x = torch.randn(bsz, seq_len, d)
    mask = torch.ones(bsz, seq_len)
    mask[0, 9:] = 0.0
    lengths = mask.long().sum(dim=1)
    global_ctx = torch.randn(bsz, 1, d)

    # 1. Context as (B, L) mask tensor
    y_t, h_t = node(x, previous_state=None, context=mask, direction=direction)
    assert y_t.shape == (bsz, seq_len, d)
    assert h_t.shape == (bsz, node.state_dim)
    assert torch.isfinite(y_t).all() and torch.isfinite(h_t).all()
    assert torch.allclose(y_t[0, 9:], torch.zeros(5, d))

    # 2. Context as dict with attention_mask + global_ctx, carrying h_t as previous_state
    y_d, h_d = node(
        x,
        previous_state=h_t,
        context={"attention_mask": mask, "lengths": lengths, "global_ctx": global_ctx},
        direction=direction,
    )
    assert y_d.shape == (bsz, seq_len, d)
    assert h_d.shape == (bsz, node.state_dim)
    assert torch.isfinite(y_d).all() and torch.isfinite(h_d).all()
    assert torch.allclose(y_d[0, 9:], torch.zeros(5, d))

    # 3. Context with lengths only, and previous_state as (B, d) and (B, L, d)
    y_len, _ = node(x, previous_state=torch.randn(bsz, d), context={"lengths": lengths}, direction=direction)
    assert y_len.shape == (bsz, seq_len, d)
    assert torch.allclose(y_len[0, 9:], torch.zeros(5, d))

    y_3d, _ = node(x, previous_state=x, context=mask, direction=direction)
    assert y_3d.shape == (bsz, seq_len, d)


@pytest.mark.parametrize("mechanism", list(CAUSAL_MECHANISMS))
def test_causal_node_strict_forward_and_backward_causality(mechanism: str) -> None:
    """Perturbing future tokens (> t) gives 0.0 delta on <= t in forward mode (and symmetric backward)."""
    set_seed(19)
    bsz, seq_len, d, rank = 2, 16, 32, 16
    node = CausalNode(hidden_dim=d, rank=rank, mechanism=mechanism)
    node.eval()

    x = torch.randn(bsz, seq_len, d)
    mask = torch.ones(bsz, seq_len)
    mask[1, 13:] = 0.0

    t_split = 7
    x_future_pert = x.clone()
    x_future_pert[:, t_split + 1 :, :] += 3.5

    with torch.no_grad():
        y_base_fwd, _ = node(x, context=mask, direction="forward")
        y_pert_fwd, _ = node(x_future_pert, context=mask, direction="forward")
    fwd_leak = (y_base_fwd[:, : t_split + 1, :] - y_pert_fwd[:, : t_split + 1, :]).abs().max().item()
    assert fwd_leak == 0.0, f"{mechanism} forward causality leaked {fwd_leak}"

    x_past_pert = x.clone()
    x_past_pert[:, :t_split, :] += 3.5
    with torch.no_grad():
        y_base_bwd, _ = node(x, context=mask, direction="backward")
        y_pert_bwd, _ = node(x_past_pert, context=mask, direction="backward")
    bwd_leak = (y_base_bwd[:, t_split:, :] - y_pert_bwd[:, t_split:, :]).abs().max().item()
    assert bwd_leak == 0.0, f"{mechanism} backward causality leaked {bwd_leak}"


@pytest.mark.parametrize("seq_len", [1, 5, 16, 64, 128])
def test_causal_gated_vectorized_scan_parity_vs_naive_loop(seq_len: int) -> None:
    """Vectorized associative_gated_scan matches naive sequential reference within < 1e-5."""
    set_seed(101 + seq_len)
    bsz, rank = 4, 24
    f = torch.sigmoid(torch.randn(bsz, seq_len, rank))
    x_tilde = torch.randn(bsz, seq_len, rank)
    s_0 = torch.randn(bsz, rank)
    mask = torch.ones(bsz, seq_len)
    if seq_len >= 4:
        mask[1, -2:] = 0.0
    if seq_len >= 2:
        mask[2, :] = 0.0  # all-masked edge case

    s_vec, h_vec = associative_gated_scan(f, x_tilde, previous_state=s_0, mask=mask)

    # Naive sequential reference loop (test-only ground truth)
    s_prev = s_0.clone()
    seq_ref: list[torch.Tensor] = []
    for l_idx in range(seq_len):
        m_l = mask[:, l_idx : l_idx + 1]
        s_curr = m_l * (f[:, l_idx, :] * s_prev + (1.0 - f[:, l_idx, :]) * x_tilde[:, l_idx, :]) + (1.0 - m_l) * s_prev
        seq_ref.append(s_curr * m_l)
        s_prev = s_curr
    s_ref = torch.stack(seq_ref, dim=1)

    seq_diff = (s_vec - s_ref).abs().max().item()
    carry_diff = (h_vec - s_prev).abs().max().item()
    assert seq_diff < 1e-5, f"L={seq_len} sequence parity diff={seq_diff}"
    assert carry_diff < 1e-5, f"L={seq_len} final carry parity diff={carry_diff}"

    # Also verify full CausalNode(mechanism='causal_gated') matches naive end-to-end
    node = CausalNode(hidden_dim=32, rank=rank, mechanism="causal_gated")
    inp = torch.randn(bsz, seq_len, 32)
    with torch.no_grad():
        y_node, h_node = node(inp, previous_state=s_0, context=mask, direction="forward")
        f_node = torch.sigmoid(node.w_gate(inp * mask.unsqueeze(-1)))
        x_node = node.w_val(inp * mask.unsqueeze(-1))
        s_p = s_0.clone()
        outs: list[torch.Tensor] = []
        for l_idx in range(seq_len):
            m_l = mask[:, l_idx : l_idx + 1]
            s_p = m_l * (f_node[:, l_idx, :] * s_p + (1.0 - f_node[:, l_idx, :]) * x_node[:, l_idx, :]) + (1.0 - m_l) * s_p
            outs.append(node.w_out(s_p) * m_l)
        y_ref = torch.stack(outs, dim=1)
    assert (y_node - y_ref).abs().max().item() < 1e-5
    assert (h_node - s_p).abs().max().item() < 1e-5


@pytest.mark.parametrize("mechanism", list(CAUSAL_MECHANISMS))
def test_causal_node_variable_lengths_and_cpu_latency_l128(mechanism: str) -> None:
    """Single CausalNode handles L in {1, 5, 16, 64, 128} and runs fast at L=128 on CPU."""
    set_seed(55)
    d, rank = 48, 24
    node = CausalNode(hidden_dim=d, rank=rank, mechanism=mechanism)
    node.eval()

    for seq_len in (1, 5, 16, 64, 128):
        x = torch.randn(2, seq_len, d)
        mask = torch.ones(2, seq_len)
        with torch.no_grad():
            y, h = node(x, context=mask)
        assert y.shape == (2, seq_len, d)
        assert h.shape == (2, node.state_dim)
        assert torch.isfinite(y).all()

    x_128 = torch.randn(4, 128, d)
    m_128 = torch.ones(4, 128)
    with torch.no_grad():
        for _ in range(3):
            node(x_128, context=m_128)
        t0 = time.perf_counter()
        runs = 15
        for _ in range(runs):
            node(x_128, context=m_128)
        avg_ms = ((time.perf_counter() - t0) / runs) * 1000.0
    assert avg_ms < 50.0, f"{mechanism} L=128 CPU latency too slow: {avg_ms:.2f} ms"


def test_causal_py_contains_zero_token_range_loops() -> None:
    """Verify causal.py has zero Python for-loops over sequence length in forward/scan code."""
    src = inspect.getsource(causal_module)
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.For):
            iter_src = ast.unparse(node.iter)
            assert "seq_len" not in iter_src and "L" not in iter_src, (
                f"Found disallowed token-length loop in causal.py: for ... in {iter_src}"
            )


# ---------------------------------------------------------------------------
# Category 7: Zero-Init Growth & Step-1 Gradient Flow for CausalNode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("node_type", CAUSAL_NODE_TYPES)
def test_causal_zero_init_growth_and_step1_gradient(node_type: NodeType) -> None:
    """Adding a zero-init CausalNode preserves VERAModel outputs < 1e-6 and receives step-1 grads."""
    set_seed(42)
    cfg = load_config(_repo_root() / "configs" / "v2_cpu_small.yaml")
    spec = get_task_spec("parity_cumulative", profile=cfg.project.profile)
    loaders = build_task_dataloaders("parity_cumulative", config=cfg, seed=42)
    batch = next(iter(loaders["train"]))

    model = VERAModel.from_task_spec(spec, cfg)
    model.eval()
    with torch.no_grad():
        logits_before = [model(batch, t_max_override=t).logits.clone() for t in range(1, 5)]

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
    new_nid = rec.details["new_node_id"]
    new_node = model.graph.nodes[new_nid]
    assert isinstance(new_node, NodeModule)
    assert new_node.is_causal

    with torch.no_grad():
        for idx, t in enumerate(range(1, 5)):
            logits_after = model(batch, t_max_override=t).logits
            diff = float((logits_after - logits_before[idx]).abs().max().item())
            assert diff < 1e-6, f"{node_type} t={t} zero-init diff={diff}"

    model.train()
    model.zero_grad(set_to_none=True)
    out = model(batch, record_hooks=True)
    loss = TaskLossAdapter().compute_loss(out.logits, batch)
    loss.backward()

    out_lin = new_node._output_linear()
    assert out_lin is new_node.causal.w_out
    assert out_lin.weight.grad is not None
    assert torch.isfinite(out_lin.weight.grad).all()
    assert float(out_lin.weight.grad.abs().max().item()) > 0.0


# ---------------------------------------------------------------------------
# Category 8: Net2Wider Preservation, Optimizer Remap & Topology Roundtrip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("node_type", CAUSAL_NODE_TYPES)
def test_causal_net2wider_exact_preservation(node_type: NodeType) -> None:
    """Net2Wider expansion preserves ComputationalGraph output within < 1e-5 for all CausalNodes."""
    set_seed(123)
    graph = ComputationalGraph.build_default(
        hidden_dim=48,
        init_node_types=[node_type.value, NodeType.LOW_RANK_FFN.value],
        default_rank=16,
    )
    x = torch.randn(4, 12, 48)
    mask = torch.ones(4, 12)
    mask[1, 8:] = 0.0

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
    assert "nodes.n0.causal.w_out.weight" in rec.widen_remap

    with torch.no_grad():
        y_after = graph(x, mask)
        diff = float((y_after - y_before).abs().max().item())
        assert diff < 1e-5, f"{node_type} widen diff={diff}"


@pytest.mark.parametrize(
    "node_type",
    [NodeType.CAUSAL_GATED, NodeType.CAUSAL_CONV_SCAN, NodeType.CAUSAL_BIDIR],
)
def test_causal_optimizer_state_preserver_scaling(node_type: NodeType) -> None:
    """OptimizerStatePreserver scales causal.w_out exp_avg by 1/c and exp_avg_sq by 1/c^2."""
    set_seed(77)
    graph = ComputationalGraph.build_default(
        hidden_dim=32,
        init_node_types=[node_type.value, NodeType.LOW_RANK_FFN.value],
        default_rank=8,
    )
    opt = torch.optim.AdamW(graph.parameters(), lr=1e-3)
    x = torch.randn(3, 10, 32)
    mask = torch.ones(3, 10)

    loss = graph(x, mask).pow(2).mean()
    loss.backward()
    opt.step()
    opt.zero_grad()

    snap = OptimizerStatePreserver.snapshot(graph, opt)
    out_key = "nodes.n0.causal.w_out.weight"
    assert out_key in snap["state_by_name"]
    old_m = snap["state_by_name"][out_key]["exp_avg"].clone()
    old_v = snap["state_by_name"][out_key]["exp_avg_sq"].clone()

    mut = StructuralPlasticity.widen_node_net2net(
        graph, node_id="n0", delta_r=4, max_rank=24, noise_std=0.0
    )
    OptimizerStatePreserver.restore(graph, opt, snap, mut)

    _, src_indices, slot_divisors = mut.widen_remap[out_key]
    idx_t = torch.tensor(src_indices, dtype=torch.long)
    div_t = torch.tensor(slot_divisors, dtype=old_m.dtype).unsqueeze(0)

    restored_state = opt.state[graph.nodes["n0"].causal.w_out.weight]
    assert torch.allclose(restored_state["exp_avg"], old_m.index_select(1, idx_t) / div_t)
    assert torch.allclose(
        restored_state["exp_avg_sq"], old_v.index_select(1, idx_t) / div_t.pow(2)
    )

    # Confirm post-restore AdamW step succeeds cleanly
    loss2 = graph(x, mask).pow(2).mean()
    loss2.backward()
    opt.step()


def test_causal_graph_topology_serialization_roundtrip() -> None:
    """ComputationalGraph and VERAModel with all 4 CausalNode types roundtrip bit-identically."""
    set_seed(99)
    cfg = load_config(_repo_root() / "configs" / "v2_cpu_small.yaml")
    spec = get_task_spec("parity_cumulative", profile=cfg.project.profile)
    loaders = build_task_dataloaders("parity_cumulative", config=cfg, seed=42)
    batch = next(iter(loaders["train"]))

    causal_types = [nt.value for nt in CAUSAL_NODE_TYPES]
    graph = ComputationalGraph.build_default(
        hidden_dim=cfg.model.hidden_dim,
        init_node_types=causal_types,
        default_rank=cfg.model.graph.default_rank,
    )
    m1 = VERAModel(
        input_kind=spec.input_kind,
        output_dim=spec.output_dim,
        task_mode=spec.task_mode,
        hidden_dim=cfg.model.hidden_dim,
        vocab_size=spec.vocab_size,
        graph=graph,
        t_steps=cfg.computation.t_max,
    )
    m1.eval()
    with torch.no_grad():
        out1 = m1(batch).logits

    topo = m1.serialize_topology()
    assert [n["node_type"] for n in topo["nodes"]] == causal_types

    m2 = VERAModel.from_task_spec(spec, cfg, topology=topo)
    m2.load_topology(topo)
    m2.load_state_dict(m1.state_dict())
    m2.eval()
    with torch.no_grad():
        out2 = m2(batch).logits

    assert torch.equal(out1, out2)
