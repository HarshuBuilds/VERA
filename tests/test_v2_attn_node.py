"""Unit tests for NodeType.ATTN_MIX (masked low-rank self-attention routing node)."""

from __future__ import annotations

import pytest
import torch

from vera.evolution.plasticity import StructuralPlasticity, _estimate_widen_added_params
from vera.models.graph import (
    ComputationalGraph,
    GraphTopology,
    INPUT_NODE,
    NodeModule,
    NodeType,
    OUTPUT_NODE,
    OUTPUT_TOPO_ORDER,
)
from vera.utils.config import VERAConfig


@pytest.mark.parametrize("seq_len", [1, 8, 32, 64, 128])
def test_attn_mix_shape_preservation(seq_len: int) -> None:
    torch.manual_seed(0)
    node = NodeModule("n0", NodeType.ATTN_MIX, hidden_dim=48, rank=24)
    x = torch.randn(3, seq_len, 48)
    mask = torch.ones(3, seq_len, dtype=torch.bool)
    out = node(x, mask=mask)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_attn_mix_padding_mask_isolation() -> None:
    torch.manual_seed(42)
    node = NodeModule("n0", NodeType.ATTN_MIX, hidden_dim=32, rank=16)
    node.eval()
    x1 = torch.randn(2, 12, 32)
    x2 = x1.clone()
    mask = torch.ones(2, 12, dtype=torch.bool)
    mask[0, 5:] = False
    mask[1, 8:] = False
    # Mutate padding positions drastically.
    x2[0, 5:] = 999.0
    x2[1, 8:] = -999.0

    with torch.no_grad():
        y1 = node(x1, mask=mask)
        y2 = node(x2, mask=mask)

    # Zero output on pad positions.
    assert torch.allclose(y1[~mask], torch.zeros_like(y1[~mask]), atol=1e-7)
    assert torch.allclose(y2[~mask], torch.zeros_like(y2[~mask]), atol=1e-7)
    # Valid tokens must not be contaminated by padding.
    assert torch.allclose(y1[mask], y2[mask], atol=1e-5)


def test_attn_mix_zero_init_and_grad_flow() -> None:
    torch.manual_seed(7)
    node = NodeModule("n0", NodeType.ATTN_MIX, hidden_dim=48, rank=24)
    node.zero_init_output()
    x = torch.randn(2, 10, 48)
    mask = torch.ones(2, 10, dtype=torch.bool)
    out = node(x, mask=mask)
    assert float(out.abs().max().item()) < 1e-6

    loss = (out - torch.randn_like(out)).pow(2).mean()
    loss.backward()
    assert node.w_out.weight.grad is not None
    assert float(node.w_out.weight.grad.abs().max().item()) > 0.0
    assert node.w_out.bias is not None and node.w_out.bias.grad is not None
    assert float(node.w_out.bias.grad.abs().max().item()) > 0.0


def test_attn_mix_topology_roundtrip() -> None:
    node = NodeModule("n0", NodeType.ATTN_MIX, hidden_dim=32, rank=16)
    graph = ComputationalGraph(
        hidden_dim=32,
        nodes={"n0": node},
        edges=[(INPUT_NODE, "n0"), ("n0", OUTPUT_NODE)],
        topo_order={INPUT_NODE: 0, "n0": 100, OUTPUT_NODE: OUTPUT_TOPO_ORDER},
        next_node_index=1,
    )
    snap = graph.serialize_topology()
    restored = GraphTopology.from_dict(snap)
    assert len(restored.nodes) == 1
    assert restored.nodes[0].node_type == NodeType.ATTN_MIX
    assert restored.nodes[0].rank == 16


def test_attn_mix_widen_rank_preservation_and_param_estimate() -> None:
    torch.manual_seed(123)
    node = NodeModule("n0", NodeType.ATTN_MIX, hidden_dim=32, rank=16)
    x = torch.randn(2, 10, 32)
    mask = torch.ones(2, 10, dtype=torch.bool)
    mask[0, 7:] = False

    with torch.no_grad():
        y_before = node(x, mask=mask)

    params_before = node.param_count()
    delta_r = 8
    est_added = _estimate_widen_added_params(node, delta_r)
    remap = node.widen_rank(delta_r=delta_r, max_rank=48, noise_std=0.0)
    params_after = node.param_count()

    assert node.rank == 24
    assert params_after - params_before == est_added
    assert "w_out.weight" in remap
    assert "q_proj.weight" in remap
    assert "k_proj.weight" in remap
    assert "v_proj.weight" in remap

    with torch.no_grad():
        y_after = node(x, mask=mask)
    assert float((y_after - y_before).abs().max().item()) < 1e-5


def test_attn_mix_param_count_and_config_validation() -> None:
    node = NodeModule("n0", NodeType.ATTN_MIX, hidden_dim=48, rank=24)
    assert node.param_count() <= 6000

    cfg = VERAConfig()
    cfg.model.graph.allowed_node_types.append("attn_mix")
    cfg.validate()
