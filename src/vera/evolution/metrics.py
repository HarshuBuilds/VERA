"""Node and edge contribution tracking and multi-signal utility scoring for VERA."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping

import torch
from torch import Tensor

from vera.models.graph import ComputationalGraph, INPUT_NODE, OUTPUT_NODE, edge_key, parse_edge_key
from vera.utils.config import UtilityWeightsConfig


@dataclass
class NodeMetrics:
    """Rolling contribution and structural metrics for a single NodeModule."""

    node_id: str
    activation_energy: float = 0.0
    activation_variance: float = 0.0
    grad_saliency: float = 0.0
    out_weight: float = 0.0
    ablation_delta: float = 0.0
    utility: float = 0.0
    age: int = 0
    samples_seen: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a JSON-safe dictionary."""
        return asdict(self)


@dataclass
class EdgeMetrics:
    """Rolling magnitude and gradient saliency metrics for a directed edge."""

    src: str
    dst: str
    edge_key: str
    weight_abs: float = 0.0
    grad_saliency: float = 0.0
    samples_seen: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize edge metrics to a JSON-safe dictionary."""
        return asdict(self)


def _resolve_utility_weights(
    weights: UtilityWeightsConfig | Mapping[str, float] | None,
) -> tuple[float, float, float, float]:
    if weights is None:
        return 0.15, 0.35, 0.35, 0.15
    if isinstance(weights, Mapping):
        return (
            float(weights.get("activity", 0.15)),
            float(weights.get("grad_saliency", 0.35)),
            float(weights.get("ablation_delta", 0.35)),
            float(weights.get("out_weight", 0.15)),
        )
    return (
        float(weights.activity),
        float(weights.grad_saliency),
        float(weights.ablation_delta),
        float(weights.out_weight),
    )


def _minmax_normalize(values: dict[str, float], eps: float = 1e-8) -> dict[str, float]:
    if not values:
        return {}
    vmin = min(values.values())
    vmax = max(values.values())
    denom = (vmax - vmin) + eps
    return {k: (v - vmin) / denom for k, v in values.items()}


class ContributionTracker:
    """Tracks EMA node/edge activity, Taylor saliency, and ablation utility U(v)."""

    def __init__(
        self,
        ema_decay: float = 0.95,
        utility_weights: UtilityWeightsConfig | Mapping[str, float] | None = None,
        eps: float = 1e-8,
    ) -> None:
        if not (0.0 <= ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in [0, 1), got {ema_decay}")
        self.ema_decay = float(ema_decay)
        self.eps = float(eps)
        self.beta_act, self.beta_grad, self.beta_ablate, self.beta_out = _resolve_utility_weights(
            utility_weights
        )
        self.node_metrics: dict[str, NodeMetrics] = {}
        self.edge_metrics: dict[str, EdgeMetrics] = {}

    def _ema(self, prev: float, obs: float, seen: int) -> float:
        if seen <= 0:
            return float(obs)
        return self.ema_decay * prev + (1.0 - self.ema_decay) * float(obs)

    @staticmethod
    def _get_recorded_outputs(graph: ComputationalGraph, nid: str) -> list[Tensor]:
        recs = graph.recorded_node_outputs.get(nid)
        if recs:
            return recs
        last = graph.last_node_outputs.get(nid)
        return [last] if last is not None else []

    @staticmethod
    def _get_recorded_inputs(graph: ComputationalGraph, nid: str) -> list[Tensor]:
        recs = graph.recorded_node_inputs.get(nid)
        if recs:
            return recs
        last = graph.last_node_inputs.get(nid)
        return [last] if last is not None else []

    def _sync_out_weights_and_ages(self, graph: ComputationalGraph) -> None:
        out_sums: dict[str, float] = {nid: 0.0 for nid in graph.nodes.keys()}
        for key, param in graph.edge_weights.items():
            src, _ = parse_edge_key(key)
            if src in out_sums:
                out_sums[src] += float(param.detach().abs().item())

        for nid, node in graph.nodes.items():
            nm = self.node_metrics.setdefault(nid, NodeMetrics(node_id=nid))
            nm.out_weight = out_sums.get(nid, 0.0)
            nm.age = int(node.age)

    def prune_stale_entries(self, graph: ComputationalGraph) -> None:
        """Remove tracked metrics for nodes or edges no longer present in `graph`."""
        active_nodes = set(graph.nodes.keys())
        for nid in list(self.node_metrics.keys()):
            if nid not in active_nodes:
                del self.node_metrics[nid]

        active_edges = set(graph.edge_weights.keys())
        for key in list(self.edge_metrics.keys()):
            if key not in active_edges:
                del self.edge_metrics[key]

    def step_ema(
        self,
        graph: ComputationalGraph,
        mask: Tensor | None = None,
        loss_computed: bool = True,
    ) -> None:
        """Update rolling EMA metrics from the latest hooked forward/backward pass."""
        self.prune_stale_entries(graph)
        self._sync_out_weights_and_ages(graph)

        with torch.no_grad():
            for nid, node in graph.nodes.items():
                outputs = self._get_recorded_outputs(graph, nid)
                if not outputs:
                    continue

                nm = self.node_metrics.setdefault(nid, NodeMetrics(node_id=nid))
                d_sqrt = float(max(1, node.hidden_dim)) ** 0.5
                energies: list[float] = []
                variances: list[float] = []
                grad_saliencies: list[float] = []

                for out_t in outputs:
                    o_det = out_t.detach()
                    if mask is not None:
                        m_exp = mask.to(device=o_det.device, dtype=o_det.dtype).unsqueeze(-1)
                        masked = o_det * m_exp
                        valid_pos = m_exp.sum().clamp(min=1.0)
                        l2_pos = masked.norm(dim=-1) / d_sqrt
                        energies.append(float((l2_pos.sum() / valid_pos).item()))

                        # Compute variance across valid sequence positions per sample/channel.
                        seq_valid = m_exp.sum(dim=1, keepdim=True).clamp(min=1.0)
                        mean_pos = masked.sum(dim=1, keepdim=True) / seq_valid
                        diff_sq = ((masked - mean_pos) * m_exp).pow(2)
                        var_val = diff_sq.sum() / (valid_pos * max(1, o_det.shape[-1]))
                        variances.append(float(var_val.item()))
                    else:
                        energies.append(float((o_det.norm(dim=-1) / d_sqrt).mean().item()))
                        if o_det.shape[1] > 1:
                            variances.append(float(o_det.var(dim=1, unbiased=False).mean().item()))
                        else:
                            variances.append(0.0)

                    if loss_computed and out_t.grad is not None:
                        g_det = out_t.grad.detach()
                        taylor = (g_det * o_det).sum(dim=-1).abs()
                        if mask is not None:
                            m_2d = mask.to(device=o_det.device, dtype=o_det.dtype)
                            taylor_mean = float(((taylor * m_2d).sum() / m_2d.sum().clamp(min=1.0)).item())
                        else:
                            taylor_mean = float(taylor.mean().item())
                        grad_saliencies.append(taylor_mean)

                obs_energy = sum(energies) / len(energies)
                obs_var = sum(variances) / len(variances)
                nm.activation_energy = self._ema(nm.activation_energy, obs_energy, nm.samples_seen)
                nm.activation_variance = self._ema(nm.activation_variance, obs_var, nm.samples_seen)
                if grad_saliencies:
                    obs_grad = sum(grad_saliencies) / len(grad_saliencies)
                    nm.grad_saliency = self._ema(nm.grad_saliency, obs_grad, nm.samples_seen)
                nm.samples_seen += 1

            for key, param in graph.edge_weights.items():
                src, dst = parse_edge_key(key)
                em = self.edge_metrics.setdefault(
                    key, EdgeMetrics(src=src, dst=dst, edge_key=key)
                )
                w_abs = float(param.detach().abs().item())
                em.weight_abs = self._ema(em.weight_abs, w_abs, em.samples_seen)
                if loss_computed and param.grad is not None:
                    e_grad = float((param.grad.detach() * param.detach()).abs().item())
                    em.grad_saliency = self._ema(em.grad_saliency, e_grad, em.samples_seen)
                em.samples_seen += 1

    def compute_ablation_deltas(
        self,
        graph: ComputationalGraph,
        val_ablation_fn: Callable[[str | None], float],
    ) -> dict[str, float]:
        """Measure validation loss delta when masking out each node individually."""
        self.prune_stale_entries(graph)
        base_loss = float(val_ablation_fn(None))
        deltas: dict[str, float] = {}
        for nid in graph.nodes.keys():
            ablated_loss = float(val_ablation_fn(nid))
            delta = ablated_loss - base_loss
            deltas[nid] = delta
            nm = self.node_metrics.setdefault(nid, NodeMetrics(node_id=nid))
            nm.ablation_delta = delta
        return deltas

    def compute_utility_scores(
        self,
        graph: ComputationalGraph,
        val_ablation_fn: Callable[[str | None], float] | None = None,
    ) -> dict[str, NodeMetrics]:
        """Compute composite utility score U(v) across all active nodes in `graph`."""
        self.prune_stale_entries(graph)
        self._sync_out_weights_and_ages(graph)

        if val_ablation_fn is not None:
            self.compute_ablation_deltas(graph, val_ablation_fn)

        node_ids = list(graph.nodes.keys())
        if not node_ids:
            return {}

        act_raw = {nid: self.node_metrics[nid].activation_energy for nid in node_ids}
        grad_raw = {nid: self.node_metrics[nid].grad_saliency for nid in node_ids}
        ablate_raw = {nid: max(0.0, self.node_metrics[nid].ablation_delta) for nid in node_ids}
        out_raw = {nid: self.node_metrics[nid].out_weight for nid in node_ids}

        act_norm = _minmax_normalize(act_raw, self.eps)
        grad_norm = _minmax_normalize(grad_raw, self.eps)
        ablate_norm = _minmax_normalize(ablate_raw, self.eps)
        out_norm = _minmax_normalize(out_raw, self.eps)

        for nid in node_ids:
            u_val = (
                self.beta_act * act_norm[nid]
                + self.beta_grad * grad_norm[nid]
                + self.beta_ablate * ablate_norm[nid]
                + self.beta_out * out_norm[nid]
            )
            self.node_metrics[nid].utility = float(u_val)

        return {nid: self.node_metrics[nid] for nid in node_ids}

    def compute_edge_alignments(
        self, graph: ComputationalGraph
    ) -> dict[tuple[str, str], float]:
        """Compute gradient-activation alignment |<dL/da_v, o_u>| for candidate missing edges."""
        alignments: dict[tuple[str, str], float] = {}
        sources = [INPUT_NODE, *graph.topological_nodes()]
        targets = [*graph.topological_nodes(), OUTPUT_NODE]

        with torch.no_grad():
            for u in sources:
                u_outs = self._get_recorded_outputs(graph, u)
                if not u_outs:
                    continue
                for v in targets:
                    if graph.topo_order[u] >= graph.topo_order[v]:
                        continue
                    if edge_key(u, v) in graph.edge_weights:
                        continue
                    v_ins = self._get_recorded_inputs(graph, v)
                    if not v_ins:
                        continue
                    total_align = 0.0
                    count = 0
                    for o_u, a_v in zip(u_outs, v_ins):
                        if a_v.grad is None:
                            continue
                        dot = (a_v.grad.detach() * o_u.detach()).sum(dim=-1).abs().mean()
                        total_align += float(dot.item())
                        count += 1
                    if count > 0:
                        alignments[(u, v)] = total_align / count
        return alignments

    def compute_input_grad_norms(self, graph: ComputationalGraph) -> dict[str, float]:
        """Compute ||dL/da_w||_2 per node/output sink for growth target selection."""
        norms: dict[str, float] = {}
        targets = [*graph.topological_nodes(), OUTPUT_NODE]
        with torch.no_grad():
            for w in targets:
                w_ins = self._get_recorded_inputs(graph, w)
                vals = [
                    float(a_w.grad.detach().norm().item())
                    for a_w in w_ins
                    if a_w.grad is not None
                ]
                if vals:
                    norms[w] = sum(vals) / len(vals)
        return norms


__all__ = ["ContributionTracker", "EdgeMetrics", "NodeMetrics"]
