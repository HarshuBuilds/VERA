"""Modular Computational Graph G = (V, E) and lightweight NodeModule primitives (Component 2)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from vera.models.causal import CausalNode
from vera.models.core import RMSNorm

INPUT_NODE = "__in__"
OUTPUT_NODE = "__out__"
OUTPUT_TOPO_ORDER = 1_000_000


class NodeType(str, Enum):
    """Supported lightweight NodeModule primitives preserving (B, L, d) -> (B, L, d)."""

    LOW_RANK_FFN = "low_rank_ffn"
    GLU_MLP = "glu_mlp"
    TOKEN_CONV_MIX = "token_conv_mix"
    GLOBAL_CTX_MIX = "global_ctx_mix"
    CAUSAL_GATED = "causal_gated"
    CAUSAL_GRU = "causal_gru"
    CAUSAL_CONV_SCAN = "causal_conv_scan"
    CAUSAL_BIDIR = "causal_bidir"
    ATTN_MIX = "attn_mix"


CAUSAL_NODE_TYPES = frozenset(
    {
        NodeType.CAUSAL_GATED,
        NodeType.CAUSAL_GRU,
        NodeType.CAUSAL_CONV_SCAN,
        NodeType.CAUSAL_BIDIR,
    }
)


def _normalize_node_type(node_type: NodeType | str) -> NodeType:
    if isinstance(node_type, NodeType):
        return node_type
    return NodeType(str(node_type).lower())


def edge_key(src: str, dst: str) -> str:
    """Canonical ParameterDict key for directed edge (src -> dst)."""
    return f"{src}__to__{dst}"


def parse_edge_key(key: str) -> tuple[str, str]:
    """Inverse of `edge_key`."""
    parts = key.split("__to__", 1)
    if len(parts) != 2:
        raise ValueError(f"Malformed edge key: {key!r}")
    return parts[0], parts[1]


@dataclass
class NodeSpec:
    """Serializable metadata for a single NodeModule in ComputationalGraph."""

    node_id: str
    node_type: NodeType
    rank: int
    topo_order: int
    age: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type.value,
            "rank": int(self.rank),
            "topo_order": int(self.topo_order),
            "age": int(self.age),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NodeSpec:
        return cls(
            node_id=str(data["node_id"]),
            node_type=_normalize_node_type(data["node_type"]),
            rank=int(data["rank"]),
            topo_order=int(data["topo_order"]),
            age=int(data.get("age", 0)),
        )


@dataclass
class EdgeSpec:
    """Serializable metadata for a directed edge in ComputationalGraph."""

    src: str
    dst: str
    weight_param_key: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EdgeSpec:
        src = str(data["src"])
        dst = str(data["dst"])
        key = str(data.get("weight_param_key") or edge_key(src, dst))
        return cls(src=src, dst=dst, weight_param_key=key)


@dataclass
class GraphTopology:
    """Complete JSON-safe topology snapshot for checkpointing and rollback."""

    hidden_dim: int
    nodes: list[NodeSpec]
    edges: list[EdgeSpec]
    next_node_index: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "hidden_dim": int(self.hidden_dim),
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "next_node_index": int(self.next_node_index),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GraphTopology:
        return cls(
            hidden_dim=int(data["hidden_dim"]),
            nodes=[NodeSpec.from_dict(n) for n in data["nodes"]],
            edges=[EdgeSpec.from_dict(e) for e in data["edges"]],
            next_node_index=int(data["next_node_index"]),
        )


class NodeModule(nn.Module):
    """Lightweight computational unit operating on (B, L, hidden_dim) -> (B, L, hidden_dim)."""

    def __init__(
        self,
        node_id: str,
        node_type: NodeType | str,
        hidden_dim: int,
        rank: int,
        age: int = 0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")
        self.node_id = str(node_id)
        self.node_type = _normalize_node_type(node_type)
        self.hidden_dim = int(hidden_dim)
        self.rank = int(rank)
        self.age = int(age)

        self.norm = RMSNorm(hidden_dim)

        if self.node_type == NodeType.LOW_RANK_FFN:
            self.w1 = nn.Linear(hidden_dim, rank)
            self.w2 = nn.Linear(rank, hidden_dim)
        elif self.node_type == NodeType.GLU_MLP:
            self.w_gate = nn.Linear(hidden_dim, rank)
            self.w_val = nn.Linear(hidden_dim, rank)
            self.w_out = nn.Linear(rank, hidden_dim)
        elif self.node_type == NodeType.TOKEN_CONV_MIX:
            self.dw_conv = nn.Conv1d(
                hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim
            )
            self.pw_in = nn.Linear(hidden_dim, rank)
            self.pw_out = nn.Linear(rank, hidden_dim)
        elif self.node_type == NodeType.GLOBAL_CTX_MIX:
            self.ctx_scale = nn.Linear(hidden_dim, hidden_dim)
            self.ctx_down = nn.Linear(hidden_dim, rank)
            self.ctx_up = nn.Linear(rank, hidden_dim)
        elif self.node_type == NodeType.ATTN_MIX:
            self.q_proj = nn.Linear(hidden_dim, rank)
            self.k_proj = nn.Linear(hidden_dim, rank)
            self.v_proj = nn.Linear(hidden_dim, rank)
            self.w_out = nn.Linear(rank, hidden_dim)
        elif self.node_type in CAUSAL_NODE_TYPES:
            self.causal = CausalNode(
                hidden_dim=hidden_dim,
                rank=rank,
                mechanism=self.node_type.value,
            )
        else:
            raise ValueError(f"Unsupported NodeType: {self.node_type}")

    @property
    def is_causal(self) -> bool:
        """Whether this node wraps a directional/causal recurrence primitive."""
        return self.node_type in CAUSAL_NODE_TYPES

    def _output_linear(self) -> nn.Linear:
        if self.node_type == NodeType.LOW_RANK_FFN:
            return self.w2
        if self.node_type in {NodeType.GLU_MLP, NodeType.ATTN_MIX}:
            return self.w_out
        if self.node_type == NodeType.TOKEN_CONV_MIX:
            return self.pw_out
        if self.node_type in CAUSAL_NODE_TYPES:
            return self.causal.w_out
        return self.ctx_up

    def _output_param_prefix(self) -> str:
        if self.node_type == NodeType.LOW_RANK_FFN:
            return "w2"
        if self.node_type in {NodeType.GLU_MLP, NodeType.ATTN_MIX}:
            return "w_out"
        if self.node_type == NodeType.TOKEN_CONV_MIX:
            return "pw_out"
        if self.node_type in CAUSAL_NODE_TYPES:
            return "causal.w_out"
        return "ctx_up"

    def _input_linears(self) -> list[tuple[str, nn.Linear]]:
        if self.node_type == NodeType.LOW_RANK_FFN:
            return [("w1", self.w1)]
        if self.node_type == NodeType.GLU_MLP:
            return [("w_gate", self.w_gate), ("w_val", self.w_val)]
        if self.node_type == NodeType.ATTN_MIX:
            return [("q_proj", self.q_proj), ("k_proj", self.k_proj), ("v_proj", self.v_proj)]
        if self.node_type == NodeType.TOKEN_CONV_MIX:
            return [("pw_in", self.pw_in)]
        if self.node_type in {NodeType.CAUSAL_GATED, NodeType.CAUSAL_CONV_SCAN}:
            return [("causal.w_val", self.causal.w_val), ("causal.w_gate", self.causal.w_gate)]
        if self.node_type == NodeType.CAUSAL_GRU:
            return [("causal.w_in", self.causal.w_in)]
        if self.node_type == NodeType.CAUSAL_BIDIR:
            return [
                ("causal.w_val_fwd", self.causal.w_val_fwd),
                ("causal.w_gate_fwd", self.causal.w_gate_fwd),
                ("causal.w_val_bwd", self.causal.w_val_bwd),
                ("causal.w_gate_bwd", self.causal.w_gate_bwd),
            ]
        return [("ctx_down", self.ctx_down)]

    def forward_with_state(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        previous_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Transform (B, L, d) -> ((B, L, d), optional carry state) while respecting padding mask."""
        mask_exp = mask.float().unsqueeze(-1) if mask is not None else None
        h = self.norm(x)
        if mask_exp is not None:
            h = h * mask_exp

        h_final: torch.Tensor | None = None
        if self.node_type == NodeType.LOW_RANK_FFN:
            out = self.w2(F.silu(self.w1(h)))
        elif self.node_type == NodeType.GLU_MLP:
            out = self.w_out(F.silu(self.w_gate(h)) * self.w_val(h))
        elif self.node_type == NodeType.TOKEN_CONV_MIX:
            c = self.dw_conv(h.transpose(1, 2)).transpose(1, 2)
            if mask_exp is not None:
                c = c * mask_exp
            out = self.pw_out(F.silu(self.pw_in(c)))
        elif self.node_type == NodeType.ATTN_MIX:
            q = self.q_proj(h)
            k = self.k_proj(h)
            v = self.v_proj(h)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.rank))
            if mask is not None:
                scores = scores.masked_fill(~mask.bool().unsqueeze(1), -1e9)
            attn = torch.softmax(scores, dim=-1)
            out = self.w_out(torch.matmul(attn, v))
        elif self.node_type in CAUSAL_NODE_TYPES:
            out, h_final = self.causal(h, previous_state=previous_state, context=mask)
        else:  # NodeType.GLOBAL_CTX_MIX
            if mask_exp is not None:
                denom = mask_exp.sum(dim=1, keepdim=True).clamp(min=1.0)
                h_mean = (h * mask_exp).sum(dim=1, keepdim=True) / denom
            else:
                h_mean = h.mean(dim=1, keepdim=True)
            mod = h * torch.sigmoid(self.ctx_scale(h_mean))
            out = self.ctx_up(F.silu(self.ctx_down(mod)))

        if mask_exp is not None:
            out = out * mask_exp
        return out, h_final

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        previous_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Transform (B, L, d) -> (B, L, d) while respecting padding mask."""
        out, _ = self.forward_with_state(x, mask=mask, previous_state=previous_state)
        return out

    def zero_init_output(self) -> None:
        """Zero out final linear projection for exact function-preserving insertion."""
        if self.is_causal:
            self.causal.zero_init_output()
            return
        out_lin = self._output_linear()
        with torch.no_grad():
            out_lin.weight.zero_()
            if out_lin.bias is not None:
                out_lin.bias.zero_()

    def widen_rank(
        self, delta_r: int, max_rank: int, noise_std: float = 0.0
    ) -> dict[str, tuple[torch.Tensor, list[int], list[int]]]:
        """Net2Wider bottleneck expansion from `rank` to `min(rank + delta_r, max_rank)`.

        Returns `{local_param_name: (old_tensor, src_indices, slot_divisors)}` for
        exact optimizer-state adaptation (`exp_avg / c`, `exp_avg_sq / c^2`).
        """
        if self.is_causal:
            causal_remap = self.causal.widen_rank(
                delta_r=delta_r, max_rank=max_rank, noise_std=noise_std
            )
            self.rank = self.causal.rank
            return {f"causal.{k}": v for k, v in causal_remap.items()}
        new_rank = min(self.rank + max(0, int(delta_r)), int(max_rank))
        if new_rank <= self.rank:
            return {}

        old_rank = self.rank
        add_count = new_rank - old_rank
        in_linears = self._input_linears()
        out_lin = self._output_linear()
        out_prefix = self._output_param_prefix()

        # Compute saliency weights over existing bottleneck units.
        with torch.no_grad():
            in_norm = sum(lin.weight.detach().norm(dim=1) for _, lin in in_linears)
            out_norm = out_lin.weight.detach().norm(dim=0)
            saliency = in_norm * out_norm
            if float(saliency.sum().item()) <= 1e-12:
                probs = torch.full((old_rank,), 1.0 / old_rank, dtype=torch.float32)
            else:
                probs = saliency / saliency.sum()
            chosen = torch.multinomial(probs, num_samples=add_count, replacement=True).tolist()

        src_indices = list(range(old_rank)) + [int(i) for i in chosen]
        counts = [0] * old_rank
        for idx in src_indices:
            counts[idx] += 1
        slot_divisors = [counts[idx] for idx in src_indices]
        div_tensor = torch.tensor(slot_divisors, dtype=out_lin.weight.dtype, device=out_lin.weight.device)

        remap: dict[str, tuple[torch.Tensor, list[int], list[int]]] = {}
        device = out_lin.weight.device
        dtype = out_lin.weight.dtype
        idx_tensor = torch.tensor(src_indices, dtype=torch.long, device=device)

        with torch.no_grad():
            qk_scale = (
                ((float(new_rank) / float(old_rank)) ** 0.25) / div_tensor.sqrt()
                if self.node_type == NodeType.ATTN_MIX
                else None
            )
            # Expand incoming linear layers along dim=0 (output features = rank).
            for name, lin in in_linears:
                old_w = lin.weight.detach().clone()
                old_b = lin.bias.detach().clone() if lin.bias is not None else None
                new_w = old_w.index_select(0, idx_tensor)
                if qk_scale is not None and name in {"q_proj", "k_proj"}:
                    new_w = new_w * qk_scale.unsqueeze(1)
                if noise_std > 0.0:
                    noise = torch.randn_like(new_w[old_rank:]) * noise_std
                    new_w[old_rank:] = new_w[old_rank:] + noise
                lin.weight = nn.Parameter(new_w)
                lin.out_features = new_rank
                remap[f"{name}.weight"] = (old_w, src_indices, [1] * new_rank)

                if old_b is not None:
                    new_b = old_b.index_select(0, idx_tensor)
                    if qk_scale is not None and name in {"q_proj", "k_proj"}:
                        new_b = new_b * qk_scale
                    lin.bias = nn.Parameter(new_b)
                    remap[f"{name}.bias"] = (old_b, src_indices, [1] * new_rank)

            # Expand outgoing linear layer along dim=1 (input features = rank) with 1/c scaling.
            old_out_w = out_lin.weight.detach().clone()
            new_out_w = old_out_w.index_select(1, idx_tensor) / div_tensor.unsqueeze(0)
            out_lin.weight = nn.Parameter(new_out_w.to(dtype=dtype))
            out_lin.in_features = new_rank
            remap[f"{out_prefix}.weight"] = (old_out_w, src_indices, slot_divisors)

        self.rank = new_rank
        return remap

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def estimate_flops(self, batch_tokens: int) -> int:
        """Analytical MAC/FLOP estimate for `batch_tokens = B * L`."""
        d = self.hidden_dim
        r = self.rank
        # RMSNorm cost ~ 3 * d per token.
        norm_flops = 3 * d
        if self.is_causal:
            return int(batch_tokens * norm_flops + self.causal.estimate_flops(batch_tokens))
        if self.node_type == NodeType.LOW_RANK_FFN:
            per_tok = norm_flops + 2 * (d * r + r * d)
        elif self.node_type == NodeType.GLU_MLP:
            per_tok = norm_flops + 2 * (2 * d * r + r * d) + r
        elif self.node_type == NodeType.TOKEN_CONV_MIX:
            per_tok = norm_flops + 2 * (3 * d + d * r + r * d)
        elif self.node_type == NodeType.ATTN_MIX:
            per_tok = norm_flops + 2 * (3 * d * r + r * d)
        else:  # GLOBAL_CTX_MIX
            per_tok = norm_flops + 2 * (d * d + d * r + r * d) + d
        return int(batch_tokens * per_tok)


class ComputationalGraph(nn.Module):
    """Directed acyclic computational graph G = (V, E) inside RecursiveCore."""

    def __init__(
        self,
        hidden_dim: int,
        nodes: dict[str, NodeModule],
        edges: list[tuple[str, str]] | dict[tuple[str, str], float],
        topo_order: dict[str, int],
        next_node_index: int,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.nodes = nn.ModuleDict(nodes)
        self.edge_weights = nn.ParameterDict()
        self.topo_order: dict[str, int] = dict(topo_order)
        self.topo_order.setdefault(INPUT_NODE, 0)
        self.topo_order.setdefault(OUTPUT_NODE, OUTPUT_TOPO_ORDER)
        self.next_node_index = int(next_node_index)

        # Populate edges and incoming adjacency map.
        self.adjacency: dict[str, list[str]] = {}
        edge_items = edges.items() if isinstance(edges, dict) else [(e, 1.0) for e in edges]
        for (src, dst), weight_val in edge_items:
            self._register_edge_internal(src, dst, float(weight_val))

        self.rebuild_adjacency()

        # Hook buffers populated only when `record_hooks=True`.
        self.recorded_node_outputs: dict[str, list[torch.Tensor]] = {}
        self.recorded_node_inputs: dict[str, list[torch.Tensor]] = {}
        self.last_node_outputs: dict[str, torch.Tensor] = {}
        self.last_node_inputs: dict[str, torch.Tensor] = {}

    def _register_edge_internal(self, src: str, dst: str, weight_val: float) -> None:
        if src not in self.topo_order or dst not in self.topo_order:
            raise ValueError(f"Unknown node in edge ({src!r}, {dst!r})")
        if self.topo_order[src] >= self.topo_order[dst]:
            raise ValueError(
                f"Edge ({src} -> {dst}) violates DAG topological order "
                f"({self.topo_order[src]} >= {self.topo_order[dst]})"
            )
        key = edge_key(src, dst)
        self.edge_weights[key] = nn.Parameter(torch.tensor(weight_val, dtype=torch.float32))

    def rebuild_adjacency(self) -> None:
        """Rebuild incoming adjacency list `dst -> [src, ...]` deterministically."""
        adj: dict[str, list[str]] = {nid: [] for nid in self.nodes.keys()}
        adj[OUTPUT_NODE] = []
        for key in sorted(self.edge_weights.keys()):
            src, dst = parse_edge_key(key)
            if dst in adj:
                adj[dst].append(src)
        for dst in adj:
            adj[dst].sort(key=lambda nid: (self.topo_order.get(nid, 0), nid))
        self.adjacency = adj

    def topological_nodes(self) -> list[str]:
        """Return active node IDs sorted strictly by topological order."""
        return sorted(self.nodes.keys(), key=lambda nid: (self.topo_order[nid], nid))

    def outgoing_edges(self, src: str) -> list[tuple[str, str]]:
        """Return outgoing edges `(src, dst)` for `src`."""
        res: list[tuple[str, str]] = []
        for key in self.edge_weights.keys():
            s, d = parse_edge_key(key)
            if s == src:
                res.append((s, d))
        return res

    def incoming_edges(self, dst: str) -> list[tuple[str, str]]:
        """Return incoming edges `(src, dst)` for `dst`."""
        return [(src, dst) for src in self.adjacency.get(dst, [])]

    def has_path_in_to_out(
        self,
        excluded_node: str | None = None,
        excluded_edge: tuple[str, str] | None = None,
    ) -> bool:
        """Check whether at least one directed path exists from __in__ to __out__."""
        if excluded_node in {INPUT_NODE, OUTPUT_NODE}:
            return False

        out_adj: dict[str, list[str]] = {INPUT_NODE: []}
        for nid in self.nodes.keys():
            out_adj[nid] = []
        for key in self.edge_weights.keys():
            src, dst = parse_edge_key(key)
            if excluded_node is not None and (src == excluded_node or dst == excluded_node):
                continue
            if excluded_edge is not None and (src, dst) == excluded_edge:
                continue
            if src in out_adj:
                out_adj[src].append(dst)

        visited = {INPUT_NODE}
        queue: deque[str] = deque([INPUT_NODE])
        while queue:
            cur = queue.popleft()
            if cur == OUTPUT_NODE:
                return True
            for nxt in out_adj.get(cur, []):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        return False

    def clear_recorded_hooks(self) -> None:
        self.recorded_node_outputs.clear()
        self.recorded_node_inputs.clear()
        self.last_node_outputs.clear()
        self.last_node_inputs.clear()

    def has_causal_nodes(self) -> bool:
        """Return True if any active node in the graph is a CausalNode."""
        return any(getattr(node, "is_causal", False) for node in self.nodes.values())

    def forward(
        self,
        s_t: torch.Tensor,
        mask: torch.Tensor | None = None,
        record_hooks: bool = False,
        ablate_node_id: str | None = None,
        carry_states: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Execute DAG in topological order: (B, L, d) -> (B, L, d)."""
        outputs: dict[str, torch.Tensor] = {INPUT_NODE: s_t}
        if record_hooks:
            if s_t.requires_grad and torch.is_grad_enabled():
                s_t.retain_grad()
            self.last_node_outputs[INPUT_NODE] = s_t
            self.recorded_node_outputs.setdefault(INPUT_NODE, []).append(s_t)

        for nid in self.topological_nodes():
            srcs = self.adjacency.get(nid, [])
            if not srcs:
                outputs[nid] = torch.zeros_like(s_t)
                continue

            scale = 1.0 / math.sqrt(len(srcs))
            agg = torch.zeros_like(s_t)
            for src in srcs:
                src_out = outputs.get(src)
                if src_out is None:
                    continue
                w = self.edge_weights[edge_key(src, nid)]
                agg = agg + w * src_out
            agg = agg * scale

            if record_hooks:
                if agg.requires_grad and torch.is_grad_enabled():
                    agg.retain_grad()
                self.last_node_inputs[nid] = agg
                self.recorded_node_inputs.setdefault(nid, []).append(agg)

            if ablate_node_id is not None and nid == ablate_node_id:
                node_out = torch.zeros_like(s_t)
            elif carry_states is not None:
                node = self.nodes[nid]
                node_out, h_final = node.forward_with_state(  # type: ignore[operator]
                    agg, mask, previous_state=carry_states.get(nid)
                )
                if h_final is not None:
                    carry_states[nid] = h_final
            else:
                node_out = self.nodes[nid](agg, mask)

            if record_hooks:
                if node_out.requires_grad and torch.is_grad_enabled():
                    node_out.retain_grad()
                self.last_node_outputs[nid] = node_out
                self.recorded_node_outputs.setdefault(nid, []).append(node_out)

            outputs[nid] = node_out

        out_srcs = self.adjacency.get(OUTPUT_NODE, [])
        if not out_srcs:
            return torch.zeros_like(s_t)

        out_scale = 1.0 / math.sqrt(len(out_srcs))
        delta_h = torch.zeros_like(s_t)
        for src in out_srcs:
            src_out = outputs.get(src)
            if src_out is None:
                continue
            w = self.edge_weights[edge_key(src, OUTPUT_NODE)]
            delta_h = delta_h + w * src_out
        delta_h = delta_h * out_scale
        if record_hooks:
            if delta_h.requires_grad and torch.is_grad_enabled():
                delta_h.retain_grad()
            self.last_node_inputs[OUTPUT_NODE] = delta_h
            self.recorded_node_inputs.setdefault(OUTPUT_NODE, []).append(delta_h)
        return delta_h

    def estimate_flops(self, batch_tokens: int) -> int:
        """Analytical step FLOPs across active nodes and edge aggregations."""
        flops = sum(node.estimate_flops(batch_tokens) for node in self.nodes.values())
        flops += len(self.edge_weights) * batch_tokens * self.hidden_dim
        return int(flops)

    def serialize_topology(self) -> dict[str, Any]:
        """Serialize DAG nodes, edges, ranks, ages, and topological ranks."""
        node_specs = [
            NodeSpec(
                node_id=nid,
                node_type=node.node_type,
                rank=node.rank,
                topo_order=self.topo_order[nid],
                age=node.age,
            )
            for nid, node in sorted(
                self.nodes.items(), key=lambda kv: (self.topo_order[kv[0]], kv[0])
            )
        ]
        edge_specs = []
        for key in sorted(self.edge_weights.keys()):
            src, dst = parse_edge_key(key)
            edge_specs.append(EdgeSpec(src=src, dst=dst, weight_param_key=key))

        return GraphTopology(
            hidden_dim=self.hidden_dim,
            nodes=node_specs,
            edges=edge_specs,
            next_node_index=self.next_node_index,
        ).to_dict()

    @classmethod
    def from_topology(
        cls, topology: GraphTopology | dict[str, Any], hidden_dim: int | None = None
    ) -> ComputationalGraph:
        """Reconstruct a ComputationalGraph from a serialized topology dictionary."""
        topo = topology if isinstance(topology, GraphTopology) else GraphTopology.from_dict(topology)
        dim = int(hidden_dim) if hidden_dim is not None else topo.hidden_dim
        nodes: dict[str, NodeModule] = {}
        topo_order: dict[str, int] = {INPUT_NODE: 0, OUTPUT_NODE: OUTPUT_TOPO_ORDER}
        for spec in topo.nodes:
            nodes[spec.node_id] = NodeModule(
                node_id=spec.node_id,
                node_type=spec.node_type,
                hidden_dim=dim,
                rank=spec.rank,
                age=spec.age,
            )
            topo_order[spec.node_id] = spec.topo_order

        edges = [(e.src, e.dst) for e in topo.edges]
        return cls(
            hidden_dim=dim,
            nodes=nodes,
            edges=edges,
            topo_order=topo_order,
            next_node_index=topo.next_node_index,
        )

    @classmethod
    def build_default(
        cls,
        hidden_dim: int,
        init_node_types: list[str] | tuple[str, ...] | None = None,
        default_rank: int = 24,
    ) -> ComputationalGraph:
        """Build a multi-hop initial DAG pairing local, global, and multiplicative nodes."""
        if not init_node_types:
            init_node_types = [
                NodeType.LOW_RANK_FFN.value,
                NodeType.TOKEN_CONV_MIX.value,
                NodeType.GLOBAL_CTX_MIX.value,
                NodeType.GLU_MLP.value,
            ]

        num_nodes = len(init_node_types)
        nodes: dict[str, NodeModule] = {}
        topo_order: dict[str, int] = {INPUT_NODE: 0, OUTPUT_NODE: OUTPUT_TOPO_ORDER}
        node_ids: list[str] = []

        for idx, ntype in enumerate(init_node_types):
            nid = f"n{idx}"
            node_ids.append(nid)
            nodes[nid] = NodeModule(
                node_id=nid,
                node_type=ntype,
                hidden_dim=hidden_dim,
                rank=default_rank,
                age=0,
            )
            topo_order[nid] = (idx + 1) * 100

        # Partition into two sequential stages so distinct primitives compose within 1 step.
        split = max(1, num_nodes // 2)
        stage1 = node_ids[:split]
        stage2 = node_ids[split:] if split < num_nodes else []

        edges: dict[tuple[str, str], float] = {}
        for nid in stage1:
            edges[(INPUT_NODE, nid)] = 1.0
            if not stage2:
                edges[(nid, OUTPUT_NODE)] = 1.0
            else:
                edges[(nid, OUTPUT_NODE)] = 0.5

        for s2 in stage2:
            edges[(INPUT_NODE, s2)] = 0.5
            for s1 in stage1:
                edges[(s1, s2)] = 1.0
            edges[(s2, OUTPUT_NODE)] = 1.0

        return cls(
            hidden_dim=hidden_dim,
            nodes=nodes,
            edges=edges,
            topo_order=topo_order,
            next_node_index=num_nodes,
        )
