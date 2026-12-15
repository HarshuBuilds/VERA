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
    historical_contribution: float = 0.0
    edge_flow: float = 0.0
    step_variance: float = 0.0
    cost_adjusted_utility: float = 0.0
    param_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a JSON-safe dictionary."""
        return asdict(self)


@dataclass
class EdgeMetrics:
    """Rolling magnitude, gradient saliency, and flow utilization for a directed edge."""

    src: str
    dst: str
    edge_key: str
    weight_abs: float = 0.0
    grad_saliency: float = 0.0
    samples_seen: int = 0
    utilization: float = 0.0
    alignment: float = 0.0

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
    """Tracks EMA node/edge activity, variance, Taylor saliency, flow, and utility U(v)."""

    def __init__(
        self,
        ema_decay: float = 0.95,
        utility_weights: UtilityWeightsConfig | Mapping[str, float] | None = None,
        eps: float = 1e-8,
        variance_weight: float = 0.15,
        step_variance_weight: float = 0.10,
        flow_weight: float = 0.10,
        history_weight: float = 0.15,
        cost_penalty_alpha: float = 0.10,
    ) -> None:
        if not (0.0 <= ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in [0, 1), got {ema_decay}")
        self.ema_decay = float(ema_decay)
        self.eps = float(eps)
        self.beta_act, self.beta_grad, self.beta_ablate, self.beta_out = _resolve_utility_weights(
            utility_weights
        )
        self.variance_weight = float(variance_weight)
        self.step_variance_weight = float(step_variance_weight)
        self.flow_weight = float(flow_weight)
        self.history_weight = float(history_weight)
        self.cost_penalty_alpha = float(cost_penalty_alpha)
        self.node_metrics: dict[str, NodeMetrics] = {}
        self.edge_metrics: dict[str, EdgeMetrics] = {}
        self._utility_updates: int = 0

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
        out_flows: dict[str, float] = {nid: 0.0 for nid in graph.nodes.keys()}
        for key, param in graph.edge_weights.items():
            src, _ = parse_edge_key(key)
            if src in out_sums:
                w_abs = float(param.detach().abs().item())
                out_sums[src] += w_abs
                em = self.edge_metrics.get(key)
                out_flows[src] += em.utilization if (em is not None and em.samples_seen > 0) else w_abs

        for nid, node in graph.nodes.items():
            nm = self.node_metrics.setdefault(nid, NodeMetrics(node_id=nid))
            nm.out_weight = out_sums.get(nid, 0.0)
            nm.edge_flow = out_flows.get(nid, 0.0)
            nm.age = int(node.age)
            nm.param_count = int(node.param_count()) if hasattr(node, "param_count") else 0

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

    @staticmethod
    def _compute_masked_energy_and_var(o_det: Tensor, mask: Tensor | None, d_sqrt: float) -> tuple[float, float]:
        if mask is not None:
            m_exp = mask.to(device=o_det.device, dtype=o_det.dtype).unsqueeze(-1)
            masked = o_det * m_exp
            valid_pos = m_exp.sum().clamp(min=1.0)
            l2_pos = masked.norm(dim=-1) / d_sqrt
            energy = float((l2_pos.sum() / valid_pos).item())

            if o_det.shape[1] > 1:
                seq_valid = m_exp.sum(dim=1, keepdim=True).clamp(min=1.0)
                mean_pos = masked.sum(dim=1, keepdim=True) / seq_valid
                diff_sq = ((masked - mean_pos) * m_exp).pow(2)
                var_val = float((diff_sq.sum() / (valid_pos * max(1, o_det.shape[-1]))).item())
            elif o_det.shape[0] > 1:
                var_val = float(masked.var(dim=0, unbiased=False).mean().item())
            else:
                var_val = 0.0
            return energy, var_val

        energy = float((o_det.norm(dim=-1) / d_sqrt).mean().item())
        if o_det.shape[1] > 1:
            var_val = float(o_det.var(dim=1, unbiased=False).mean().item())
        elif o_det.shape[0] > 1:
            var_val = float(o_det.var(dim=0, unbiased=False).mean().item())
        else:
            var_val = 0.0
        return energy, var_val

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
            node_step_energies: dict[str, float] = {}
            in_outs = self._get_recorded_outputs(graph, INPUT_NODE)
            if in_outs:
                d_sqrt_in = float(max(1, graph.hidden_dim)) ** 0.5
                in_energies = [
                    self._compute_masked_energy_and_var(o.detach(), mask, d_sqrt_in)[0]
                    for o in in_outs
                ]
                node_step_energies[INPUT_NODE] = sum(in_energies) / len(in_energies)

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
                    e_val, v_val = self._compute_masked_energy_and_var(o_det, mask, d_sqrt)
                    energies.append(e_val)
                    variances.append(v_val)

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
                node_step_energies[nid] = obs_energy

                if len(outputs) > 1:
                    stacked = torch.stack([o.detach() for o in outputs], dim=0)
                    step_var_t = stacked.var(dim=0, unbiased=False)
                    if mask is not None:
                        m_exp = mask.to(device=stacked.device, dtype=stacked.dtype).unsqueeze(-1)
                        obs_step_var = float(
                            ((step_var_t * m_exp).sum() / (m_exp.sum().clamp(min=1.0) * max(1, stacked.shape[-1]))).item()
                        )
                    else:
                        obs_step_var = float(step_var_t.mean().item())
                else:
                    obs_step_var = 0.0

                nm.activation_energy = self._ema(nm.activation_energy, obs_energy, nm.samples_seen)
                nm.activation_variance = self._ema(nm.activation_variance, obs_var, nm.samples_seen)
                nm.step_variance = self._ema(nm.step_variance, obs_step_var, nm.samples_seen)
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
                src_energy = node_step_energies.get(
                    src,
                    self.node_metrics[src].activation_energy if src in self.node_metrics else 1.0,
                )
                obs_flow = w_abs * max(0.0, src_energy)
                em.utilization = self._ema(em.utilization, obs_flow, em.samples_seen)
                if loss_computed and param.grad is not None:
                    e_grad = float((param.grad.detach() * param.detach()).abs().item())
                    em.grad_saliency = self._ema(em.grad_saliency, e_grad, em.samples_seen)
                    em.alignment = self._ema(em.alignment, e_grad, em.samples_seen)
                em.samples_seen += 1

        self._sync_out_weights_and_ages(graph)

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
        """Compute multi-signal structural utility U(v) across all active nodes in `graph`."""
        self.prune_stale_entries(graph)
        self._sync_out_weights_and_ages(graph)

        if val_ablation_fn is not None:
            self.compute_ablation_deltas(graph, val_ablation_fn)

        node_ids = list(graph.nodes.keys())
        if not node_ids:
            return {}

        act_raw = {nid: self.node_metrics[nid].activation_energy for nid in node_ids}
        var_raw = {nid: self.node_metrics[nid].activation_variance for nid in node_ids}
        step_var_raw = {nid: self.node_metrics[nid].step_variance for nid in node_ids}
        grad_raw = {nid: self.node_metrics[nid].grad_saliency for nid in node_ids}
        ablate_raw = {nid: max(0.0, self.node_metrics[nid].ablation_delta) for nid in node_ids}
        out_raw = {nid: self.node_metrics[nid].out_weight for nid in node_ids}
        flow_raw = {
            nid: (
                self.node_metrics[nid].edge_flow
                if self.node_metrics[nid].edge_flow > 0.0
                else self.node_metrics[nid].out_weight
            )
            for nid in node_ids
        }

        act_norm = _minmax_normalize(act_raw, self.eps)
        var_norm = _minmax_normalize(var_raw, self.eps)
        step_var_norm = _minmax_normalize(step_var_raw, self.eps)
        grad_norm = _minmax_normalize(grad_raw, self.eps)
        ablate_norm = _minmax_normalize(ablate_raw, self.eps)
        out_norm = _minmax_normalize(out_raw, self.eps)
        flow_norm = _minmax_normalize(flow_raw, self.eps)

        any_var_signal = max(var_raw.values()) > 1e-8
        any_step_var = max(step_var_raw.values()) > 1e-8
        any_grad = max(grad_raw.values()) > 1e-8
        any_ablate = max(ablate_raw.values()) > 1e-8

        mean_params = sum(max(1, self.node_metrics[nid].param_count) for nid in node_ids) / len(node_ids)

        for nid in node_ids:
            nm = self.node_metrics[nid]
            # Modulate raw activation energy by content variance when variance telemetry exists,
            # so constant / non-informative high-magnitude outputs do not masquerade as useful.
            effective_act = (
                act_norm[nid] * (0.25 + 0.75 * var_norm[nid])
                if any_var_signal
                else act_norm[nid]
            )

            base_score = (
                self.beta_act * effective_act
                + self.beta_grad * grad_norm[nid]
                + self.beta_ablate * ablate_norm[nid]
                + self.beta_out * out_norm[nid]
            )
            extra_weight = (
                (self.variance_weight if any_var_signal else 0.0)
                + (self.step_variance_weight if any_step_var else 0.0)
                + self.flow_weight
            )
            extra_score = (
                (self.variance_weight * var_norm[nid] if any_var_signal else 0.0)
                + (self.step_variance_weight * step_var_norm[nid] if any_step_var else 0.0)
                + self.flow_weight * flow_norm[nid]
            )
            base_weight = self.beta_act + self.beta_grad + self.beta_ablate + self.beta_out
            instant_u = (base_score + extra_score) / max(self.eps, base_weight + extra_weight)

            # Attenuate merely-active nodes that carry negligible variance, gradient, and ablation delta
            # relative to peers in the graph.
            if (any_var_signal or any_grad or any_ablate) and nm.samples_seen > 0:
                informative = (
                    (var_raw[nid] > 1e-7)
                    or (step_var_raw[nid] > 1e-7)
                    or (grad_raw[nid] > 1e-7)
                    or (ablate_raw[nid] > 1e-7)
                )
                if not informative:
                    instant_u *= 0.25

            prev_hist = nm.historical_contribution
            nm.historical_contribution = self._ema(prev_hist, instant_u, self._utility_updates)
            if self._utility_updates > 0 and self.history_weight > 0.0:
                u_val = (1.0 - self.history_weight) * instant_u + self.history_weight * nm.historical_contribution
            else:
                u_val = instant_u

            nm.utility = float(u_val)
            rel_cost = max(0.0, (max(1, nm.param_count) / max(1.0, mean_params)) - 1.0)
            nm.cost_adjusted_utility = float(u_val / (1.0 + self.cost_penalty_alpha * rel_cost))

        self._utility_updates += 1
        return {nid: self.node_metrics[nid] for nid in node_ids}

    def compute_edge_utilities(self, graph: ComputationalGraph) -> dict[str, EdgeMetrics]:
        """Synchronize and return tracked EdgeMetrics for active edges in `graph`."""
        self.prune_stale_entries(graph)
        for key, param in graph.edge_weights.items():
            src, dst = parse_edge_key(key)
            em = self.edge_metrics.setdefault(
                key, EdgeMetrics(src=src, dst=dst, edge_key=key)
            )
            if em.samples_seen == 0:
                em.weight_abs = float(param.detach().abs().item())
                em.utilization = em.weight_abs
        return {key: self.edge_metrics[key] for key in graph.edge_weights.keys()}

    def summary(self, graph: ComputationalGraph) -> dict[str, float]:
        """Return compact node/edge utility summary for telemetry and controllers."""
        scores = self.compute_utility_scores(graph)
        if not scores:
            return {
                "min_utility": 0.0,
                "mean_utility": 0.0,
                "max_utility": 0.0,
                "min_cost_adjusted_utility": 0.0,
                "mean_grad_saliency": 0.0,
                "mean_step_variance": 0.0,
            }
        vals = [nm.utility for nm in scores.values()]
        cost_vals = [nm.cost_adjusted_utility for nm in scores.values()]
        grads = [nm.grad_saliency for nm in scores.values()]
        svars = [nm.step_variance for nm in scores.values()]
        n = float(len(scores))
        return {
            "min_utility": min(vals),
            "mean_utility": sum(vals) / n,
            "max_utility": max(vals),
            "min_cost_adjusted_utility": min(cost_vals),
            "mean_grad_saliency": sum(grads) / n,
            "mean_step_variance": sum(svars) / n,
        }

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
