"""Self-Evolution Controller, ArchitectureScorer, and OptimizerStatePreserver (Component 3)."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import torch
import torch.nn as nn
from torch import Tensor

from vera.data.base import TaskSpec
from vera.evolution.metrics import ContributionTracker
from vera.evolution.plasticity import MutationRecord, StructuralPlasticity
from vera.models.graph import (
    ComputationalGraph,
    INPUT_NODE,
    NodeModule,
    NodeType,
    OUTPUT_NODE,
    edge_key,
    parse_edge_key,
)
from vera.training.losses import TaskLossAdapter
from vera.utils.config import EvolutionConfig, VERAConfig
from vera.utils.profiling import count_active_params, estimate_step_flops


@dataclass
class ScoreBreakdown:
    """Decomposed terms of ArchitectureScore(G, theta)."""

    total: float
    val_loss: float
    param_cost: float
    compute_cost: float
    instability_penalty: float
    active_params: int
    est_flops: int
    eval_steps: float

    def __float__(self) -> float:
        return float(self.total)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvolutionDecision:
    """Complete structured record for one self-evolution cycle."""

    cycle: int
    epoch: int
    trigger: str
    accepted: bool
    operator: str | None
    reason: str
    score_before: float
    score_after: float
    val_loss_before: float
    val_loss_after: float
    params_before: int
    params_after: int
    nodes_before: int
    nodes_after: int
    edges_before: int
    edges_after: int
    candidates_evaluated: int = 0
    mutation_details: dict[str, Any] = field(default_factory=dict)
    score_breakdown_after: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ArchitectureScorer:
    """Evaluates ArchitectureScore = ValLoss + lambda*Param + mu*Compute + nu*Instability."""

    def __init__(
        self,
        target_active_params: int = 60_000,
        compute_budget: float | None = None,
        lambda_param: float = 0.02,
        mu_compute: float = 0.02,
        nu_instability: float = 0.10,
        div_ratio_threshold: float = 2.5,
        grad_norm_threshold: float = 5.0,
        default_t_steps: int = 6,
    ) -> None:
        self.target_active_params = max(1, int(target_active_params))
        self.default_t_steps = max(1, int(default_t_steps))
        self.compute_budget = (
            float(compute_budget)
            if compute_budget is not None
            else float(self.target_active_params * 64 * self.default_t_steps)
        )
        self.lambda_param = float(lambda_param)
        self.mu_compute = float(mu_compute)
        self.nu_instability = float(nu_instability)
        self.div_ratio_threshold = float(div_ratio_threshold)
        self.grad_norm_threshold = float(grad_norm_threshold)

    @classmethod
    def from_config(cls, config: VERAConfig) -> ArchitectureScorer:
        t_max = max(1, int(config.computation.t_max))
        target_p = max(1, int(config.model.budget.target_active_params))
        sw = config.evolution.score_weights
        inst = config.evolution.instability
        return cls(
            target_active_params=target_p,
            compute_budget=float(target_p * 64 * t_max),
            lambda_param=float(sw.lambda_param),
            mu_compute=float(sw.mu_compute),
            nu_instability=float(sw.nu_instability),
            div_ratio_threshold=float(inst.div_ratio_threshold),
            grad_norm_threshold=float(inst.grad_norm_threshold),
            default_t_steps=t_max,
        )

    def compute_instability_penalty(
        self,
        state_residuals: Iterable[Tensor | float] | None = None,
        grad_norm: float = 0.0,
        has_nonfinite: bool = False,
    ) -> float:
        """Compute bounded instability penalty from residual ratios, grad norm, and NaN/Inf."""
        if has_nonfinite or not math.isfinite(float(grad_norm)):
            return 1e6

        max_res = 0.0
        if state_residuals is not None:
            for item in state_residuals:
                if isinstance(item, Tensor):
                    if not torch.isfinite(item).all():
                        return 1e6
                    val = float(item.detach().max().item()) if item.numel() > 0 else 0.0
                else:
                    val = float(item)
                    if not math.isfinite(val):
                        return 1e6
                max_res = max(max_res, val)

        div_excess = max(0.0, max_res - self.div_ratio_threshold)
        grad_excess = max(0.0, float(grad_norm) - self.grad_norm_threshold)
        return float(div_excess + grad_excess)

    def score(
        self,
        model: nn.Module,
        val_loss: float,
        eval_steps: float | None = None,
        batch_tokens: int = 16,
        state_residuals: Iterable[Tensor | float] | None = None,
        grad_norm: float = 0.0,
        has_nonfinite: bool = False,
    ) -> ScoreBreakdown:
        """Compute full ArchitectureScore breakdown for `model`."""
        active_params = count_active_params(model)
        if hasattr(model, "estimate_step_flops") and callable(model.estimate_step_flops):
            step_flops = int(model.estimate_step_flops(max(1, int(batch_tokens))))
        else:
            step_flops = estimate_step_flops(model, batch_tokens=max(1, int(batch_tokens)), steps=1.0)

        steps_val = float(eval_steps if eval_steps is not None else getattr(model, "t_steps", self.default_t_steps))
        param_cost = float(active_params) / float(self.target_active_params)
        compute_cost = (float(step_flops) * steps_val) / max(1.0, self.compute_budget)

        nonfinite = has_nonfinite or not math.isfinite(float(val_loss))
        instability = self.compute_instability_penalty(
            state_residuals=state_residuals,
            grad_norm=grad_norm,
            has_nonfinite=nonfinite,
        )

        if nonfinite:
            total = float("inf")
        else:
            total = (
                float(val_loss)
                + self.lambda_param * param_cost
                + self.mu_compute * compute_cost
                + self.nu_instability * instability
            )

        return ScoreBreakdown(
            total=total,
            val_loss=float(val_loss),
            param_cost=param_cost,
            compute_cost=compute_cost,
            instability_penalty=instability,
            active_params=active_params,
            est_flops=step_flops,
            eval_steps=steps_val,
        )


def _detect_graph_prefix(named_params: dict[str, nn.Parameter]) -> str:
    for name in named_params.keys():
        if name.startswith("core.graph."):
            return "core.graph."
        if name.startswith("graph."):
            return "graph."
    return ""


def _is_outgoing_rank_param(rel_key: str) -> bool:
    return any(tok in rel_key for tok in (".w2.", ".w_out.", ".pw_out.", ".ctx_up."))


class OptimizerStatePreserver:
    """Preserves AdamW moments (exp_avg, exp_avg_sq, step) across structural mutations."""

    @staticmethod
    def snapshot(model: nn.Module, optimizer: torch.optim.Optimizer) -> dict[str, Any]:
        """Capture optimizer state keyed by stable parameter names."""
        stable_hook = getattr(model, "named_stable_parameters", None)
        named_params = stable_hook() if callable(stable_hook) else dict(model.named_parameters())
        id_to_name = {id(param): name for name, param in named_params.items()}

        sd = optimizer.state_dict()
        sd_state = sd.get("state", {})
        state_by_name: dict[str, dict[str, Any]] = {}

        for live_group, sd_group in zip(optimizer.param_groups, sd.get("param_groups", [])):
            for param_obj, sd_idx in zip(live_group["params"], sd_group["params"]):
                if sd_idx not in sd_state:
                    continue
                name = id_to_name.get(id(param_obj))
                if name is None:
                    continue
                cloned: dict[str, Any] = {}
                for k, v in sd_state[sd_idx].items():
                    cloned[k] = v.detach().cpu().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
                state_by_name[name] = cloned

        hyper_groups = [
            {k: copy.deepcopy(v) for k, v in g.items() if k != "params"}
            for g in optimizer.param_groups
        ]
        return {"param_groups": hyper_groups, "state_by_name": state_by_name}

    @staticmethod
    def _resolve_full_key(
        rel_key: str, state_by_name: dict[str, Any], prefix: str
    ) -> str | None:
        if prefix + rel_key in state_by_name:
            return prefix + rel_key
        if rel_key in state_by_name:
            return rel_key
        for candidate in state_by_name.keys():
            if candidate.endswith("." + rel_key) or candidate == rel_key:
                return candidate
        return None

    @classmethod
    def remap_snapshot(
        cls,
        snapshot: dict[str, Any],
        mutation: MutationRecord,
        model: nn.Module | None = None,
        prefix: str | None = None,
    ) -> dict[str, Any]:
        """Return an adapted copy of `snapshot` reflecting `mutation`."""
        adapted = {
            "param_groups": copy.deepcopy(snapshot.get("param_groups", [])),
            "state_by_name": {
                name: {
                    k: (v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
                    for k, v in entry.items()
                }
                for name, entry in snapshot.get("state_by_name", {}).items()
            },
        }
        state_by_name = adapted["state_by_name"]

        if prefix is None:
            if model is not None:
                stable_hook = getattr(model, "named_stable_parameters", None)
                named = stable_hook() if callable(stable_hook) else dict(model.named_parameters())
                prefix = _detect_graph_prefix(named)
            else:
                prefix = ""

        # 1. Evict removed parameters.
        for rname in mutation.removed_param_names:
            full_key = cls._resolve_full_key(rname, state_by_name, prefix)
            if full_key is not None and full_key in state_by_name:
                del state_by_name[full_key]

        # 2. Scale moments for rescaled incoming edges: m *= kappa, v *= kappa^2.
        for rel_key, kappa in mutation.edge_rescalings.items():
            full_key = cls._resolve_full_key(rel_key, state_by_name, prefix)
            if full_key is None:
                continue
            entry = state_by_name[full_key]
            k_val = float(kappa)
            if "exp_avg" in entry and isinstance(entry["exp_avg"], Tensor):
                entry["exp_avg"] = entry["exp_avg"] * k_val
            if "exp_avg_sq" in entry and isinstance(entry["exp_avg_sq"], Tensor):
                entry["exp_avg_sq"] = entry["exp_avg_sq"] * (k_val * k_val)

        # 3. Remap Net2Wider tensors: replicate exp_avg, scale outgoing exp_avg_sq by c_j^-2.
        for rel_key, (_old_tensor, src_indices, slot_divisors) in mutation.widen_remap.items():
            full_key = cls._resolve_full_key(rel_key, state_by_name, prefix)
            if full_key is None:
                continue
            entry = state_by_name[full_key]
            idx_t = torch.tensor(src_indices, dtype=torch.long)
            is_outgoing = _is_outgoing_rank_param(rel_key)

            for moment_key in ("exp_avg", "exp_avg_sq"):
                tensor_val = entry.get(moment_key)
                if not isinstance(tensor_val, Tensor):
                    continue
                if tensor_val.ndim == 1:
                    replicated = tensor_val.index_select(0, idx_t)
                    if is_outgoing:
                        div_t = torch.tensor(slot_divisors, dtype=tensor_val.dtype)
                        scale = div_t if moment_key == "exp_avg" else div_t.pow(2)
                        replicated = replicated / scale
                    entry[moment_key] = replicated
                elif tensor_val.ndim == 2:
                    dim = 1 if is_outgoing else 0
                    replicated = tensor_val.index_select(dim, idx_t)
                    if is_outgoing:
                        div_t = torch.tensor(slot_divisors, dtype=tensor_val.dtype).unsqueeze(0)
                        scale = div_t if moment_key == "exp_avg" else div_t.pow(2)
                        replicated = replicated / scale
                    entry[moment_key] = replicated

        return adapted

    @staticmethod
    def apply_to_optimizer(
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        snapshot: dict[str, Any],
    ) -> torch.optim.Optimizer:
        """Synchronize `optimizer` param_groups & state in-place from `snapshot`."""
        stable_hook = getattr(model, "named_stable_parameters", None)
        named_params = stable_hook() if callable(stable_hook) else dict(model.named_parameters())

        hyper_template = {}
        saved_groups = snapshot.get("param_groups", [])
        if saved_groups:
            hyper_template = {k: copy.deepcopy(v) for k, v in saved_groups[0].items() if k != "params"}
        elif optimizer.param_groups:
            hyper_template = {
                k: copy.deepcopy(v) for k, v in optimizer.param_groups[0].items() if k != "params"
            }

        params_list = [p for p in model.parameters() if p.requires_grad]
        optimizer.state.clear()
        optimizer.param_groups.clear()
        optimizer.add_param_group({"params": params_list, **hyper_template})

        state_by_name = snapshot.get("state_by_name", {})
        for name, param in named_params.items():
            if not param.requires_grad or name not in state_by_name:
                continue
            saved_entry = state_by_name[name]
            restored_entry: dict[str, Any] = {}
            for k, v in saved_entry.items():
                if isinstance(v, Tensor):
                    target_device = torch.device("cpu") if k == "step" else param.device
                    restored_entry[k] = v.to(device=target_device).clone()
                else:
                    restored_entry[k] = copy.deepcopy(v)
            optimizer.state[param] = restored_entry

        return optimizer

    @classmethod
    def restore(
        cls,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        snapshot: dict[str, Any],
        mutation_record: MutationRecord | None = None,
    ) -> torch.optim.Optimizer:
        """Optionally remap `snapshot` by `mutation_record` and restore `optimizer` in-place."""
        target_snap = (
            cls.remap_snapshot(snapshot, mutation_record, model=model)
            if mutation_record is not None
            else snapshot
        )
        return cls.apply_to_optimizer(model, optimizer, target_snap)


CandidateFn = Callable[[ComputationalGraph], MutationRecord]


class SelfEvolutionController:
    """Orchestrates triggered mutations, candidate trials, ArchitectureScore selection, and rollback."""

    def __init__(
        self,
        config: VERAConfig,
        scorer: ArchitectureScorer | None = None,
        preserver: OptimizerStatePreserver | None = None,
        log_path: str | Path | None = None,
    ) -> None:
        self.config = config
        self.evo_cfg: EvolutionConfig = config.evolution
        self.scorer = scorer or ArchitectureScorer.from_config(config)
        self.preserver = preserver or OptimizerStatePreserver()
        self.log_path = Path(log_path) if log_path is not None else None

        self.evolution_cycles_completed = 0
        self.last_evolve_epoch = -1
        self.val_loss_history: list[float] = []
        self.cooldowns: dict[str, int] = {}
        self.decisions: list[EvolutionDecision] = []

    def should_trigger(self, epoch: int, val_loss: float) -> tuple[bool, str]:
        """Determine whether evolution should run at `epoch`."""
        self.val_loss_history.append(float(val_loss))
        if not self.evo_cfg.enabled:
            return False, "disabled"
        if epoch < int(self.evo_cfg.warmup_epochs):
            return False, "warmup"

        if self.last_evolve_epoch < 0 or (epoch - self.last_evolve_epoch) >= int(
            self.evo_cfg.interval_epochs
        ):
            return True, "periodic"

        patience = max(1, int(self.evo_cfg.plateau_patience))
        if (
            len(self.val_loss_history) >= patience + 1
            and (epoch - self.last_evolve_epoch) >= 1
        ):
            prev = self.val_loss_history[-(patience + 1)]
            cur = self.val_loss_history[-1]
            rel_improv = (prev - cur) / (abs(prev) + 1e-8)
            if rel_improv < float(self.evo_cfg.plateau_min_delta):
                return True, "plateau"

        return False, "waiting"

    def _is_on_cooldown(self, operator: str) -> bool:
        return self.cooldowns.get(operator, 0) > 0

    def _step_cooldowns(self, reset_op: str | None = None, set_cooldown_ops: Iterable[str] = ()) -> None:
        for op in list(self.cooldowns.keys()):
            if self.cooldowns[op] > 0:
                self.cooldowns[op] -= 1
        if reset_op is not None:
            self.cooldowns[reset_op] = 0
        for op in set_cooldown_ops:
            self.cooldowns[op] = int(self.evo_cfg.cooldown_cycles)

    def _append_log(
        self, decision: EvolutionDecision, log_path: str | Path | None = None
    ) -> None:
        target = Path(log_path) if log_path is not None else self.log_path
        if target is None:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(decision.to_dict()) + "\n")

    @staticmethod
    def _evaluate_validation(
        model: nn.Module,
        val_loader: Any,
        loss_adapter: TaskLossAdapter,
        device: str | torch.device,
    ) -> tuple[float, list[Tensor], int, float]:
        was_training = model.training
        model.eval()
        total_loss = 0.0
        total_steps = 0.0
        total_samples = 0
        sample_residuals: list[Tensor] = []
        last_tokens = 16
        has_nonfinite = False

        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device) if hasattr(batch, "to") else batch
                out = model(batch)
                logits = out["logits"] if isinstance(out, dict) else out.logits
                residuals = out["state_residuals"] if isinstance(out, dict) else out.state_residuals
                steps_taken = out["steps_taken"] if isinstance(out, dict) else out.steps_taken
                if not torch.isfinite(logits).all():
                    has_nonfinite = True
                    break
                loss = loss_adapter.compute_loss(logits, batch)
                if not torch.isfinite(loss):
                    has_nonfinite = True
                    break
                bs = batch.batch_size
                total_loss += float(loss.item()) * bs
                total_steps += float(steps_taken.float().sum().item())
                total_samples += bs
                last_tokens = int(batch.inputs.shape[0] * batch.inputs.shape[1])
                if not sample_residuals and residuals:
                    sample_residuals = [r.detach() for r in residuals]

        if was_training:
            model.train()

        if has_nonfinite or total_samples == 0:
            return float("inf"), sample_residuals, last_tokens, float(getattr(model, "t_steps", 1))
        return (
            total_loss / total_samples,
            sample_residuals,
            last_tokens,
            total_steps / total_samples,
        )

    def _run_probe_pass(
        self,
        model: nn.Module,
        val_loader: Any,
        loss_adapter: TaskLossAdapter,
        tracker: ContributionTracker,
        device: str | torch.device,
    ) -> None:
        """Collect fresh hooked gradients and ablation deltas on validation probe batches."""
        was_training = model.training
        model.train()
        max_batches = max(1, int(self.evo_cfg.ablation_probe_batches))
        graph: ComputationalGraph = model.graph  # type: ignore[assignment]

        model.zero_grad(set_to_none=True)
        for idx, batch in enumerate(val_loader):
            if idx >= max_batches:
                break
            batch = batch.to(device) if hasattr(batch, "to") else batch
            out = model(batch, record_hooks=True)
            logits = out["logits"] if isinstance(out, dict) else out.logits
            loss = loss_adapter.compute_loss(logits, batch)
            if torch.isfinite(loss):
                loss.backward()
                tracker.step_ema(graph, mask=batch.attention_mask, loss_computed=True)
            model.zero_grad(set_to_none=True)

        # Compute causal ablation deltas on probe batches.
        probe_batches = []
        for idx, batch in enumerate(val_loader):
            if idx >= max_batches:
                break
            probe_batches.append(batch.to(device) if hasattr(batch, "to") else batch)

        if probe_batches:
            model.eval()
            def _ablate_val(ablate_nid: str | None) -> float:
                total = 0.0
                count = 0
                with torch.no_grad():
                    for b in probe_batches:
                        o = model(b, ablate_node_id=ablate_nid)
                        lg = o["logits"] if isinstance(o, dict) else o.logits
                        ls = loss_adapter.compute_loss(lg, b)
                        total += float(ls.item()) * b.batch_size
                        count += b.batch_size
                return total / max(1, count)

            tracker.compute_utility_scores(graph, val_ablation_fn=_ablate_val)

        if not was_training:
            model.eval()

    def propose_candidates(
        self,
        model: nn.Module,
        tracker: ContributionTracker | None = None,
    ) -> list[tuple[str, CandidateFn]]:
        """Propose up to `num_candidates` balanced across growth/widen, rewire, and prune."""
        graph: ComputationalGraph = model.graph  # type: ignore[assignment]
        g_cfg = self.config.model.graph
        b_cfg = self.config.model.budget
        cur_params = count_active_params(model)
        max_cand = max(1, int(self.evo_cfg.num_candidates))

        expansion_cands: list[tuple[str, CandidateFn]] = []
        rewire_cands: list[tuple[str, CandidateFn]] = []
        prune_cands: list[tuple[str, CandidateFn]] = []

        # 1a. Growth candidate (add_node).
        if not self._is_on_cooldown("add_node") and len(graph.nodes) < int(g_cfg.max_nodes):
            existing_types = {n.node_type.value for n in graph.nodes.values()}
            allowed = list(g_cfg.allowed_node_types)
            missing_types = [t for t in allowed if t not in existing_types]
            chosen_type = (
                missing_types[0]
                if missing_types
                else allowed[self.evolution_cycles_completed % len(allowed)]
            )
            dst_id = OUTPUT_NODE
            if tracker is not None:
                grad_norms = tracker.compute_input_grad_norms(graph)
                if grad_norms:
                    dst_id = max(grad_norms.items(), key=lambda kv: kv[1])[0]
            valid_srcs = [INPUT_NODE] + [
                nid for nid in graph.topological_nodes() if graph.topo_order[nid] < graph.topo_order[dst_id]
            ]
            src_id = valid_srcs[-1] if len(valid_srcs) > 1 and dst_id == OUTPUT_NODE else INPUT_NODE
            new_rank = min(int(g_cfg.default_rank), int(g_cfg.max_rank))

            dummy = NodeModule("tmp", chosen_type, graph.hidden_dim, new_rank)
            if cur_params + dummy.param_count() + 2 <= int(b_cfg.max_params):
                def _apply_add_node(
                    g: ComputationalGraph,
                    _s: str = src_id,
                    _d: str = dst_id,
                    _t: str = chosen_type,
                    _r: int = new_rank,
                    _mn: int = int(g_cfg.max_nodes),
                    _mp: int = int(b_cfg.max_params),
                    _cp: int = cur_params,
                ) -> MutationRecord:
                    return StructuralPlasticity.add_node_zero_init(
                        g,
                        src_id=_s,
                        dst_id=_d,
                        node_type=_t,
                        rank=_r,
                        max_nodes=_mn,
                        max_params=_mp,
                        current_total_params=_cp,
                    )

                expansion_cands.append(("add_node", _apply_add_node))

        # 1b. Width expansion candidate (widen_node).
        if not self._is_on_cooldown("widen_node"):
            widenable = [
                nid
                for nid in graph.topological_nodes()
                if graph.nodes[nid].rank < int(g_cfg.max_rank)
            ]
            if widenable:
                if tracker is not None and tracker.node_metrics:
                    widen_nid = max(
                        widenable,
                        key=lambda nid: tracker.node_metrics[nid].utility
                        if nid in tracker.node_metrics
                        else 0.0,
                    )
                else:
                    widen_nid = widenable[0]
                delta_r = int(self.evo_cfg.rank_step)
                max_rank = int(g_cfg.max_rank)
                target_node: NodeModule = graph.nodes[widen_nid]  # type: ignore[assignment]
                actual_delta = min(target_node.rank + delta_r, max_rank) - target_node.rank
                mult = 3 * graph.hidden_dim + 2 if target_node.node_type == NodeType.GLU_MLP else 2 * graph.hidden_dim + 1
                if actual_delta > 0 and cur_params + actual_delta * mult <= int(b_cfg.max_params):
                    def _apply_widen(
                        g: ComputationalGraph,
                        _nid: str = widen_nid,
                        _dr: int = delta_r,
                        _mr: int = max_rank,
                        _mp: int = int(b_cfg.max_params),
                        _cp: int = cur_params,
                    ) -> MutationRecord:
                        return StructuralPlasticity.widen_node_net2net(
                            g,
                            node_id=_nid,
                            delta_r=_dr,
                            max_rank=_mr,
                            max_params=_mp,
                            current_total_params=_cp,
                            noise_std=1e-5,  # v0.2.0 finding: break symmetry on live trials
                        )

                    expansion_cands.append(("widen_node", _apply_widen))

        if len(expansion_cands) == 2 and (self.evolution_cycles_completed % 2 == 1):
            expansion_cands.reverse()

        # 2. Rewire or Add-Edge candidate.
        missing_edges = [
            (u, v)
            for u in [INPUT_NODE, *graph.topological_nodes()]
            for v in [*graph.topological_nodes(), OUTPUT_NODE]
            if graph.topo_order[u] < graph.topo_order[v]
            and edge_key(u, v) not in graph.edge_weights
        ]
        best_add_edge: tuple[str, str] | None = None
        if missing_edges:
            if tracker is not None:
                aligns = tracker.compute_edge_alignments(graph)
                if aligns:
                    best_add_edge = max(aligns.items(), key=lambda kv: kv[1])[0]
            if best_add_edge is None:
                best_add_edge = missing_edges[0]

        rewired_added = False
        if (
            best_add_edge is not None
            and not self._is_on_cooldown("rewire_edge")
            and len(graph.edge_weights) > len(graph.nodes)
        ):
            weak_edges = sorted(
                graph.edge_weights.items(),
                key=lambda kv: float(kv[1].detach().abs().item()),
            )
            for ek, _ in weak_edges:
                drop_src, drop_dst = parse_edge_key(ek)
                if (drop_src, drop_dst) == best_add_edge:
                    continue
                add_src, add_dst = best_add_edge
                post_in = len(graph.adjacency.get(drop_dst, [])) - 1 + (1 if add_dst == drop_dst else 0)
                post_out = len(graph.outgoing_edges(drop_src)) - 1 + (1 if add_src == drop_src else 0)
                if post_in >= 1 and post_out >= 1 and graph.has_path_in_to_out(excluded_edge=(drop_src, drop_dst)):
                    drop_pair = (drop_src, drop_dst)
                    add_pair = best_add_edge

                    def _apply_rewire(
                        g: ComputationalGraph,
                        _drop: tuple[str, str] = drop_pair,
                        _add: tuple[str, str] = add_pair,
                        _cp: int = cur_params,
                    ) -> MutationRecord:
                        return StructuralPlasticity.rewire_edge(
                            g, drop_edge=_drop, add_edge=_add, current_total_params=_cp
                        )

                    rewire_cands.append(("rewire_edge", _apply_rewire))
                    rewired_added = True
                    break

        if (
            not rewired_added
            and best_add_edge is not None
            and not self._is_on_cooldown("add_edge")
            and cur_params + 1 <= int(b_cfg.max_params)
        ):
            add_pair = best_add_edge

            def _apply_add_edge(
                g: ComputationalGraph,
                _add: tuple[str, str] = add_pair,
                _cp: int = cur_params,
            ) -> MutationRecord:
                return StructuralPlasticity.add_edge_zero_init(
                    g, src_id=_add[0], dst_id=_add[1], current_total_params=_cp
                )

            rewire_cands.append(("add_edge", _apply_add_edge))

        # 3. Prune candidate (enforcing grace_period_cycles AND ablation_delta <= simplify_loss_tol).
        if not self._is_on_cooldown("prune_node"):
            if tracker is not None and len(graph.nodes) > int(g_cfg.min_nodes):
                prunable = StructuralPlasticity.select_prunable_nodes(
                    graph,
                    tracker,
                    min_nodes=int(g_cfg.min_nodes),
                    grace_period=int(self.evo_cfg.grace_period_cycles),
                    utility_threshold=float(self.evo_cfg.prune_utility_threshold),
                    dormant_energy_threshold=float(self.evo_cfg.dormant_energy_threshold),
                    ablation_tol=float(self.evo_cfg.simplify_loss_tol),
                )
                # Strict v0.2.0 ablation guard: NEVER prune a node whose ablation_delta > simplify_loss_tol.
                safe_prunable = [
                    nid
                    for nid in prunable
                    if (
                        nid not in tracker.node_metrics
                        or tracker.node_metrics[nid].ablation_delta <= float(self.evo_cfg.simplify_loss_tol)
                    )
                ]
                if safe_prunable:
                    target_prune = safe_prunable[0]

                    def _apply_prune_node(
                        g: ComputationalGraph,
                        _nid: str = target_prune,
                        _mn: int = int(g_cfg.min_nodes),
                        _gp: int = int(self.evo_cfg.grace_period_cycles),
                        _cp: int = cur_params,
                    ) -> MutationRecord:
                        return StructuralPlasticity.prune_node(
                            g,
                            node_id=_nid,
                            min_nodes=_mn,
                            grace_period=_gp,
                            current_total_params=_cp,
                        )

                    prune_cands.append(("prune_node", _apply_prune_node))

        if not prune_cands and not self._is_on_cooldown("prune_edge"):
            thresh = float(self.evo_cfg.edge_prune_weight_threshold)
            for ek, w_param in sorted(
                graph.edge_weights.items(), key=lambda kv: float(kv[1].detach().abs().item())
            ):
                if float(w_param.detach().abs().item()) >= thresh:
                    break
                s_id, d_id = parse_edge_key(ek)
                if (
                    len(graph.adjacency.get(d_id, [])) > 1
                    and len(graph.outgoing_edges(s_id)) > 1
                    and graph.has_path_in_to_out(excluded_edge=(s_id, d_id))
                ):
                    def _apply_prune_edge(
                        g: ComputationalGraph,
                        _s: str = s_id,
                        _d: str = d_id,
                        _cp: int = cur_params,
                    ) -> MutationRecord:
                        return StructuralPlasticity.prune_edge(
                            g, src_id=_s, dst_id=_d, require_non_orphan=True, current_total_params=_cp
                        )

                    prune_cands.append(("prune_edge", _apply_prune_edge))
                    break

        # Round-robin across the 3 families so growth, rewire, and prune each get fair representation.
        proposals: list[tuple[str, CandidateFn]] = []
        buckets = [expansion_cands, rewire_cands, prune_cands]
        while len(proposals) < max_cand and any(buckets):
            for bucket in buckets:
                if bucket and len(proposals) < max_cand:
                    proposals.append(bucket.pop(0))

        return proposals[:max_cand]

    @staticmethod
    def _restore_snapshot(
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        topology: dict[str, Any],
        state_dict: dict[str, Tensor],
        opt_snapshot: dict[str, Any],
        device: str | torch.device = "cpu",
    ) -> None:
        model.load_topology(topology)  # type: ignore[attr-defined]
        restored_sd = {k: v.to(device=device).clone() for k, v in state_dict.items()}
        model.load_state_dict(restored_sd)
        OptimizerStatePreserver.apply_to_optimizer(model, optimizer, opt_snapshot)

    def _run_trial_steps(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader: Any,
        loss_adapter: TaskLossAdapter,
        device: str | torch.device,
        steps_override: int | None = None,
    ) -> tuple[bool, float]:
        """Fine-tune candidate briefly (`trial_steps`) with NaN/Inf and grad-norm checks."""
        steps_target = max(1, int(steps_override if steps_override is not None else self.evo_cfg.trial_steps))
        grad_clip = float(self.config.training.grad_clip_norm)
        model.train()

        loader_iter = iter(train_loader)
        max_grad = 0.0
        for _ in range(steps_target):
            try:
                batch = next(loader_iter)
            except StopIteration:
                loader_iter = iter(train_loader)
                try:
                    batch = next(loader_iter)
                except StopIteration:
                    break

            batch = batch.to(device) if hasattr(batch, "to") else batch
            optimizer.zero_grad(set_to_none=True)
            out = model(batch)
            logits = out["logits"] if isinstance(out, dict) else out.logits
            if not torch.isfinite(logits).all():
                return True, float("inf")
            loss = loss_adapter.compute_loss(logits, batch)
            if not torch.isfinite(loss):
                return True, float("inf")
            loss.backward()
            if grad_clip > 0.0:
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip).item())
            else:
                gn = 0.0
            if not math.isfinite(gn):
                return True, float("inf")
            max_grad = max(max_grad, gn)
            optimizer.step()

        return False, max_grad

    def evaluate_and_step(
        self,
        epoch: int,
        trigger: str,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader: Any,
        val_loader: Any,
        loss_adapter: TaskLossAdapter | None = None,
        tracker: ContributionTracker | None = None,
        device: str | torch.device = "cpu",
        candidate_overrides: list[tuple[str, CandidateFn]] | None = None,
        log_path: str | Path | None = None,
    ) -> EvolutionDecision:
        """Run one full propose -> trial -> ArchitectureScore -> commit/rollback cycle."""
        adapter = loss_adapter or TaskLossAdapter()
        graph: ComputationalGraph = model.graph  # type: ignore[assignment]

        # 1. Snapshot clean baseline BEFORE probing/trials.
        base_topology = copy.deepcopy(model.serialize_topology())  # type: ignore[attr-defined]
        base_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        base_opt_snap = self.preserver.snapshot(model, optimizer)

        base_val_loss, base_residuals, base_tokens, base_mean_steps = self._evaluate_validation(
            model, val_loader, adapter, device
        )
        base_score = self.scorer.score(
            model,
            val_loss=base_val_loss,
            eval_steps=base_mean_steps,
            batch_tokens=base_tokens,
            state_residuals=base_residuals,
        )
        base_params = count_active_params(model)
        base_nodes = len(graph.nodes)
        base_edges = len(graph.edge_weights)

        if tracker is not None and candidate_overrides is None:
            self._run_probe_pass(model, val_loader, adapter, tracker, device)

        candidates = (
            candidate_overrides
            if candidate_overrides is not None
            else self.propose_candidates(model, tracker=tracker)
        )

        best_candidate: dict[str, Any] | None = None
        attempted_ops: list[str] = []

        for op_name, apply_fn in candidates:
            attempted_ops.append(op_name)
            self._restore_snapshot(model, optimizer, base_topology, base_weights, base_opt_snap, device)

            try:
                mutation = apply_fn(model.graph)
            except Exception:
                continue

            adapted_opt = self.preserver.remap_snapshot(base_opt_snap, mutation, model=model)
            self.preserver.apply_to_optimizer(model, optimizer, adapted_opt)

            # v0.3.0 finding: give zero-init add_node candidates 2x trial_steps to leave w_out=0.
            trial_budget = (
                2 * max(1, int(self.evo_cfg.trial_steps))
                if op_name == "add_node"
                else None
            )
            has_nonfinite, max_grad = self._run_trial_steps(
                model, optimizer, train_loader, adapter, device, steps_override=trial_budget
            )
            if has_nonfinite:
                cand_val_loss = float("inf")
                cand_residuals: list[Tensor] = []
                cand_tokens = base_tokens
                cand_mean_steps = base_mean_steps
            else:
                cand_val_loss, cand_residuals, cand_tokens, cand_mean_steps = self._evaluate_validation(
                    model, val_loader, adapter, device
                )

            cand_score = self.scorer.score(
                model,
                val_loss=cand_val_loss,
                eval_steps=cand_mean_steps,
                batch_tokens=cand_tokens,
                state_residuals=cand_residuals,
                grad_norm=max_grad,
                has_nonfinite=has_nonfinite,
            )

            if best_candidate is None or cand_score.total < best_candidate["score"].total:
                best_candidate = {
                    "op_name": op_name,
                    "mutation": mutation,
                    "score": cand_score,
                    "val_loss": cand_val_loss,
                    "topology": copy.deepcopy(model.serialize_topology()),
                    "weights": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "opt_snap": self.preserver.snapshot(model, optimizer),
                }

        # Decide commit vs rollback.
        accepted = False
        reason = "no_candidates"
        if best_candidate is not None:
            cand_score_obj: ScoreBreakdown = best_candidate["score"]
            mut: MutationRecord = best_candidate["mutation"]
            cand_loss = float(best_candidate["val_loss"])
            improved_score = (
                math.isfinite(cand_score_obj.total)
                and cand_score_obj.total <= base_score.total - float(self.evo_cfg.accept_delta)
            )
            simplified_ok = (
                math.isfinite(cand_score_obj.total)
                and mut.params_after < mut.params_before
                and cand_loss <= base_val_loss + float(self.evo_cfg.simplify_loss_tol)
                and cand_score_obj.total <= base_score.total + float(self.evo_cfg.simplify_loss_tol)
            )

            if improved_score or simplified_ok:
                accepted = True
                reason = "score_improved" if improved_score else "parameter_simplification"
                self._restore_snapshot(
                    model,
                    optimizer,
                    best_candidate["topology"],
                    best_candidate["weights"],
                    best_candidate["opt_snap"],
                    device,
                )
                self._step_cooldowns(reset_op=best_candidate["op_name"])
            else:
                reason = "rollback_no_improvement" if math.isfinite(cand_score_obj.total) else "rollback_instability"
                self._restore_snapshot(
                    model, optimizer, base_topology, base_weights, base_opt_snap, device
                )
                self._step_cooldowns(set_cooldown_ops=attempted_ops)
        else:
            self._restore_snapshot(
                model, optimizer, base_topology, base_weights, base_opt_snap, device
            )
            self._step_cooldowns()

        # Increment evolution cycle counter and surviving node ages.
        self.evolution_cycles_completed += 1
        self.last_evolve_epoch = int(epoch)
        for node in model.graph.nodes.values():
            node.age += 1
        if tracker is not None:
            tracker.prune_stale_entries(model.graph)

        final_params = count_active_params(model)
        final_nodes = len(model.graph.nodes)
        final_edges = len(model.graph.edge_weights)
        if accepted and best_candidate is not None:
            score_after = float(best_candidate["score"].total)
            val_loss_after = float(best_candidate["val_loss"])
            mut_details = best_candidate["mutation"].to_dict()
            bd_after = best_candidate["score"].to_dict()
            op_final = str(best_candidate["op_name"])
        else:
            score_after = float(base_score.total)
            val_loss_after = float(base_val_loss)
            mut_details = (
                best_candidate["mutation"].to_dict() if best_candidate is not None else {}
            )
            bd_after = base_score.to_dict()
            op_final = str(best_candidate["op_name"]) if best_candidate is not None else None

        decision = EvolutionDecision(
            cycle=self.evolution_cycles_completed,
            epoch=int(epoch),
            trigger=trigger,
            accepted=accepted,
            operator=op_final,
            reason=reason,
            score_before=float(base_score.total),
            score_after=score_after,
            val_loss_before=float(base_val_loss),
            val_loss_after=val_loss_after,
            params_before=base_params,
            params_after=final_params,
            nodes_before=base_nodes,
            nodes_after=final_nodes,
            edges_before=base_edges,
            edges_after=final_edges,
            candidates_evaluated=len(attempted_ops),
            mutation_details=mut_details,
            score_breakdown_after=bd_after,
        )
        self.decisions.append(decision)
        self._append_log(decision, log_path=log_path)
        return decision

    def maybe_evolve(
        self,
        epoch: int,
        val_loss: float,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader: Any,
        val_loader: Any,
        loss_adapter: TaskLossAdapter | None = None,
        tracker: ContributionTracker | None = None,
        device: str | torch.device = "cpu",
        log_path: str | Path | None = None,
    ) -> EvolutionDecision | None:
        """Check evolution trigger at end of `epoch` and run evolution cycle if triggered."""
        if not hasattr(model, "graph") or not hasattr(model, "serialize_topology"):
            return None
        triggered, trigger_reason = self.should_trigger(epoch, val_loss)
        if not triggered:
            return None
        return self.evaluate_and_step(
            epoch=epoch,
            trigger=trigger_reason,
            model=model,
            optimizer=optimizer,
            train_loader=train_loader,
            val_loader=val_loader,
            loss_adapter=loss_adapter,
            tracker=tracker,
            device=device,
            log_path=log_path,
        )
