"""Function-preserving growth, Net2Wider expansion, pruning, and rewiring for VERA."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from vera.evolution.metrics import ContributionTracker
from vera.models.graph import (
    ComputationalGraph,
    INPUT_NODE,
    NodeModule,
    NodeType,
    OUTPUT_NODE,
    OUTPUT_TOPO_ORDER,
    edge_key,
    parse_edge_key,
)


@dataclass
class MutationRecord:
    """Audit and optimizer-adaptation record for a single structural mutation."""

    operator: str
    accepted: bool = True
    details: dict[str, Any] = field(default_factory=dict)
    params_before: int = 0
    params_after: int = 0
    edge_rescalings: dict[str, float] = field(default_factory=dict)
    widen_remap: dict[str, tuple[Tensor, list[int], list[int]]] = field(default_factory=dict)
    added_param_names: list[str] = field(default_factory=list)
    removed_param_names: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize mutation metadata to a JSON-safe dictionary (omits raw tensors)."""
        return {
            "operator": self.operator,
            "accepted": self.accepted,
            "details": dict(self.details),
            "params_before": int(self.params_before),
            "params_after": int(self.params_after),
            "edge_rescalings": dict(self.edge_rescalings),
            "added_param_names": list(self.added_param_names),
            "removed_param_names": list(self.removed_param_names),
        }


def _graph_device_dtype(graph: ComputationalGraph) -> tuple[torch.device, torch.dtype]:
    first = next(graph.parameters(), None)
    if first is None:
        return torch.device("cpu"), torch.float32
    return first.device, first.dtype


def _graph_param_count(graph: ComputationalGraph) -> int:
    return sum(p.numel() for p in graph.parameters() if p.requires_grad)


def _estimate_widen_added_params(node: NodeModule, delta_r: int) -> int:
    """Compute exact parameter delta from widening `node.rank` by `delta_r`."""
    if delta_r <= 0:
        return 0
    d = node.hidden_dim
    if node.node_type == NodeType.GLU_MLP:
        # w_gate (d*delta + delta), w_val (d*delta + delta), w_out (delta*d)
        return (3 * d + 2) * delta_r
    if node.node_type == NodeType.ATTN_MIX:
        # q_proj, k_proj, v_proj (each d*delta + delta), w_out (delta*d)
        return (4 * d + 3) * delta_r
    if node.node_type in {NodeType.CAUSAL_GATED, NodeType.CAUSAL_CONV_SCAN}:
        # causal.w_val (d*delta + delta), causal.w_gate (d*delta + delta), causal.w_out (delta*d)
        return (3 * d + 2) * delta_r
    if node.node_type == NodeType.CAUSAL_BIDIR:
        causal = node.causal
        old_fwd = int(causal._r_fwd)
        old_bwd = int(causal._r_bwd)
        new_rank = node.rank + int(delta_r)
        new_fwd = max(old_fwd, new_rank // 2)
        new_bwd = max(old_bwd, new_rank - new_fwd)
        actual_delta = (new_fwd - old_fwd) + (new_bwd - old_bwd)
        return (3 * d + 2) * actual_delta
    if node.node_type == NodeType.CAUSAL_GRU:
        causal = node.causal
        if causal._gru_bidirectional:
            old_h = int(causal._gru_hidden)
            new_h = max(old_h, (node.rank + int(delta_r)) // 2)
            d_h = new_h - old_h
            if d_h <= 0:
                return 0
            d_s = 2 * d_h
            return (2 * d + 1) * d_s + 18 * (new_h * new_h - old_h * old_h) + 12 * d_h
        r_old = node.rank
        r_new = r_old + int(delta_r)
        return (2 * d + 7) * delta_r + 6 * (r_new * r_new - r_old * r_old)
    # LOW_RANK_FFN, TOKEN_CONV_MIX, GLOBAL_CTX_MIX: in (d*delta + delta) + out (delta*d)
    return (2 * d + 1) * delta_r


def _renumber_topo_orders(graph: ComputationalGraph, step: int = 100) -> None:
    """Re-space node topological ranks cleanly while strictly preserving order."""
    ordered = graph.topological_nodes()
    graph.topo_order[INPUT_NODE] = 0
    for idx, nid in enumerate(ordered, start=1):
        graph.topo_order[nid] = idx * step
    graph.topo_order[OUTPUT_NODE] = max(OUTPUT_TOPO_ORDER, (len(ordered) + 2) * step)


def _allocate_midpoint_order(graph: ComputationalGraph, src_id: str, dst_id: str) -> int:
    low = graph.topo_order[src_id]
    high = graph.topo_order[dst_id]
    if low >= high:
        raise ValueError(
            f"Cannot place node between {src_id} ({low}) and {dst_id} ({high}): invalid order."
        )
    if high - low < 2:
        _renumber_topo_orders(graph, step=100)
        low = graph.topo_order[src_id]
        high = graph.topo_order[dst_id]
    return (low + high) // 2


def _cleanup_orphan_edges(graph: ComputationalGraph) -> list[str]:
    """Remove any edges referencing missing nodes (defensive hygiene)."""
    valid_nodes = set(graph.nodes.keys()) | {INPUT_NODE, OUTPUT_NODE}
    removed: list[str] = []
    for key in list(graph.edge_weights.keys()):
        src, dst = parse_edge_key(key)
        if src not in valid_nodes or dst not in valid_nodes:
            del graph.edge_weights[key]
            removed.append(f"edge_weights.{key}")
    return removed


class StructuralPlasticity:
    """Implements exact function-preserving growth, Net2Wider, pruning, and rewiring."""

    @staticmethod
    def add_node_zero_init(
        graph: ComputationalGraph,
        src_id: str,
        dst_id: str,
        node_type: NodeType | str = NodeType.LOW_RANK_FFN,
        rank: int = 24,
        max_nodes: int | None = 16,
        max_params: int | None = 250_000,
        current_total_params: int | None = None,
    ) -> MutationRecord:
        """Insert a zero-output-init NodeModule on (src_id -> new -> dst_id) preserving F_G exactly."""
        if src_id not in graph.topo_order or dst_id not in graph.topo_order:
            raise ValueError(f"Unknown endpoint(s): src={src_id!r}, dst={dst_id!r}")
        if src_id == OUTPUT_NODE or dst_id == INPUT_NODE:
            raise ValueError(f"Invalid endpoints for new node: src={src_id!r}, dst={dst_id!r}")
        if graph.topo_order[src_id] >= graph.topo_order[dst_id]:
            raise ValueError(
                f"Topological order violated: {src_id} ({graph.topo_order[src_id]}) >= "
                f"{dst_id} ({graph.topo_order[dst_id]})"
            )
        if max_nodes is not None and len(graph.nodes) >= max_nodes:
            raise ValueError(f"Cannot add node: |V|={len(graph.nodes)} >= max_nodes={max_nodes}")

        device, dtype = _graph_device_dtype(graph)
        new_id = f"n{graph.next_node_index}"
        while new_id in graph.nodes or new_id in graph.topo_order:
            graph.next_node_index += 1
            new_id = f"n{graph.next_node_index}"

        new_node = NodeModule(
            node_id=new_id,
            node_type=node_type,
            hidden_dim=graph.hidden_dim,
            rank=int(rank),
            age=0,
        ).to(device=device, dtype=dtype)
        new_node.zero_init_output()

        added_params = new_node.param_count() + 2  # +2 scalar edge weights
        base_params = (
            int(current_total_params)
            if current_total_params is not None
            else _graph_param_count(graph)
        )
        if max_params is not None and base_params + added_params > max_params:
            raise ValueError(
                f"Adding node {new_id} ({added_params} params) exceeds max_params={max_params} "
                f"(current={base_params})."
            )

        new_order = _allocate_midpoint_order(graph, src_id, dst_id)
        params_before = base_params

        # Rescale existing incoming edges of dst_id so 1/sqrt(k) aggregation stays invariant.
        existing_in = list(graph.adjacency.get(dst_id, []))
        k_old = len(existing_in)
        k_new = k_old + 1
        edge_rescalings: dict[str, float] = {}
        if k_old > 0:
            kappa = math.sqrt(k_new / k_old)
            with torch.no_grad():
                for u in existing_in:
                    ek = edge_key(u, dst_id)
                    graph.edge_weights[ek].mul_(kappa)
                    edge_rescalings[f"edge_weights.{ek}"] = kappa

        graph.nodes[new_id] = new_node
        graph.topo_order[new_id] = new_order
        graph.next_node_index += 1

        ek_in = edge_key(src_id, new_id)
        ek_out = edge_key(new_id, dst_id)
        graph.edge_weights[ek_in] = nn.Parameter(torch.tensor(1.0, device=device, dtype=dtype))
        graph.edge_weights[ek_out] = nn.Parameter(torch.tensor(1.0, device=device, dtype=dtype))
        graph.rebuild_adjacency()

        added_names = [f"nodes.{new_id}.{name}" for name, _ in new_node.named_parameters()]
        added_names.extend([f"edge_weights.{ek_in}", f"edge_weights.{ek_out}"])

        return MutationRecord(
            operator="add_node",
            accepted=True,
            details={
                "new_node_id": new_id,
                "node_type": new_node.node_type.value,
                "rank": new_node.rank,
                "topo_order": new_order,
                "src": src_id,
                "dst": dst_id,
            },
            params_before=params_before,
            params_after=params_before + added_params,
            edge_rescalings=edge_rescalings,
            added_param_names=added_names,
        )

    @staticmethod
    def widen_node_net2net(
        graph: ComputationalGraph,
        node_id: str,
        delta_r: int,
        max_rank: int,
        max_params: int | None = 250_000,
        current_total_params: int | None = None,
        noise_std: float = 0.0,
    ) -> MutationRecord:
        """Expand bottleneck rank of `node_id` via Net2Wider, preserving output function."""
        if node_id not in graph.nodes:
            raise ValueError(f"Node {node_id!r} not found in graph.")
        node: NodeModule = graph.nodes[node_id]  # type: ignore[assignment]
        old_rank = node.rank
        target_rank = min(old_rank + max(0, int(delta_r)), int(max_rank))
        if target_rank <= old_rank:
            raise ValueError(
                f"Cannot widen node {node_id}: rank={old_rank} already >= max_rank={max_rank} "
                f"(or delta_r={delta_r} <= 0)."
            )

        actual_delta = target_rank - old_rank
        est_added = _estimate_widen_added_params(node, actual_delta)
        base_params = (
            int(current_total_params)
            if current_total_params is not None
            else _graph_param_count(graph)
        )
        if max_params is not None and base_params + est_added > max_params:
            raise ValueError(
                f"Widening node {node_id} (+{est_added} params) exceeds max_params={max_params} "
                f"(current={base_params})."
            )

        graph_before = _graph_param_count(graph)
        local_remap = node.widen_rank(delta_r=delta_r, max_rank=max_rank, noise_std=noise_std)
        graph_after = _graph_param_count(graph)
        actual_added = graph_after - graph_before

        prefixed_remap = {
            f"nodes.{node_id}.{local_name}": val for local_name, val in local_remap.items()
        }

        return MutationRecord(
            operator="widen_node",
            accepted=True,
            details={
                "node_id": node_id,
                "node_type": node.node_type.value,
                "old_rank": old_rank,
                "new_rank": node.rank,
                "noise_std": float(noise_std),
            },
            params_before=base_params,
            params_after=base_params + actual_added,
            widen_remap=prefixed_remap,
        )

    @staticmethod
    def is_node_prunable(
        graph: ComputationalGraph,
        node_id: str,
        min_nodes: int = 3,
        grace_period: int = 2,
    ) -> tuple[bool, str]:
        """Check all hard safety invariants before pruning `node_id`."""
        if node_id not in graph.nodes:
            return False, f"Node {node_id!r} does not exist."
        if len(graph.nodes) <= min_nodes:
            return False, f"|V|={len(graph.nodes)} <= min_nodes={min_nodes}."
        node: NodeModule = graph.nodes[node_id]  # type: ignore[assignment]
        if node.age < grace_period:
            return False, f"Node {node_id} age={node.age} < grace_period={grace_period}."
        if not graph.has_path_in_to_out(excluded_node=node_id):
            return False, f"Pruning {node_id} disconnects __in__ -> __out__."
        return True, "ok"

    @staticmethod
    def select_prunable_nodes(
        graph: ComputationalGraph,
        tracker: ContributionTracker,
        min_nodes: int = 3,
        grace_period: int = 2,
        utility_threshold: float = 0.15,
        dormant_energy_threshold: float = 0.02,
        grad_threshold: float = 1e-5,
        ablation_tol: float = 1e-5,
    ) -> list[str]:
        """Return safety-verified nodes triggering multi-signal redundancy criteria."""
        utilities = tracker.compute_utility_scores(graph)
        candidates: list[tuple[float, str]] = []
        for nid in graph.topological_nodes():
            ok, _ = StructuralPlasticity.is_node_prunable(
                graph, nid, min_nodes=min_nodes, grace_period=grace_period
            )
            if not ok:
                continue
            nm = utilities.get(nid)
            if nm is None:
                continue
            redundant = (
                nm.utility < utility_threshold
                or (
                    nm.activation_energy < dormant_energy_threshold
                    and nm.grad_saliency < grad_threshold
                )
                or (nm.samples_seen > 0 and nm.ablation_delta <= ablation_tol)
            )
            if redundant:
                candidates.append((nm.utility, nid))
        candidates.sort(key=lambda item: (item[0], item[1]))
        return [nid for _, nid in candidates]

    @staticmethod
    def prune_node(
        graph: ComputationalGraph,
        node_id: str,
        min_nodes: int = 3,
        grace_period: int = 2,
        current_total_params: int | None = None,
    ) -> MutationRecord:
        """Safely remove `node_id`, clean up incident/orphan edges, and rescale fan-ins."""
        ok, reason = StructuralPlasticity.is_node_prunable(
            graph, node_id, min_nodes=min_nodes, grace_period=grace_period
        )
        if not ok:
            raise ValueError(f"Unsafe prune_node({node_id!r}): {reason}")

        node: NodeModule = graph.nodes[node_id]  # type: ignore[assignment]
        base_params = (
            int(current_total_params)
            if current_total_params is not None
            else _graph_param_count(graph)
        )
        removed_names = [f"nodes.{node_id}.{name}" for name, _ in node.named_parameters()]
        removed_count = node.param_count()

        # Rescale remaining incoming edges on downstream destinations before deleting edges.
        edge_rescalings: dict[str, float] = {}
        downstream_dsts: set[str] = set()
        incident_keys: list[str] = []
        for key in list(graph.edge_weights.keys()):
            src, dst = parse_edge_key(key)
            if src == node_id or dst == node_id:
                incident_keys.append(key)
                if src == node_id and dst != node_id:
                    downstream_dsts.add(dst)

        with torch.no_grad():
            for dst in sorted(downstream_dsts):
                remaining_srcs = [
                    u for u in graph.adjacency.get(dst, []) if u != node_id
                ]
                k_old = len(graph.adjacency.get(dst, []))
                k_new = len(remaining_srcs)
                if k_old > 0 and k_new > 0:
                    kappa = math.sqrt(k_new / k_old)
                    for u in remaining_srcs:
                        ek = edge_key(u, dst)
                        graph.edge_weights[ek].mul_(kappa)
                        edge_rescalings[f"edge_weights.{ek}"] = kappa

        for key in incident_keys:
            del graph.edge_weights[key]
            removed_names.append(f"edge_weights.{key}")
            removed_count += 1

        del graph.nodes[node_id]
        if node_id in graph.topo_order:
            del graph.topo_order[node_id]

        orphan_removed = _cleanup_orphan_edges(graph)
        removed_names.extend(orphan_removed)
        removed_count += len(orphan_removed)

        graph.rebuild_adjacency()
        if not graph.has_path_in_to_out():
            raise RuntimeError(f"Internal invariant error: graph disconnected after pruning {node_id}")

        return MutationRecord(
            operator="prune_node",
            accepted=True,
            details={
                "pruned_node_id": node_id,
                "node_type": node.node_type.value,
                "rank": node.rank,
                "age": node.age,
                "removed_edges": incident_keys,
            },
            params_before=base_params,
            params_after=max(0, base_params - removed_count),
            edge_rescalings=edge_rescalings,
            removed_param_names=removed_names,
        )

    @staticmethod
    def add_edge_zero_init(
        graph: ComputationalGraph,
        src_id: str,
        dst_id: str,
        current_total_params: int | None = None,
    ) -> MutationRecord:
        """Add zero-weight edge (src_id -> dst_id) preserving topo order and exact outputs."""
        if src_id not in graph.topo_order or dst_id not in graph.topo_order:
            raise ValueError(f"Unknown edge endpoint(s): {src_id!r} -> {dst_id!r}")
        if src_id == OUTPUT_NODE or dst_id == INPUT_NODE:
            raise ValueError(f"Invalid edge direction: {src_id!r} -> {dst_id!r}")
        if graph.topo_order[src_id] >= graph.topo_order[dst_id]:
            raise ValueError(
                f"Edge ({src_id} -> {dst_id}) violates DAG order: "
                f"{graph.topo_order[src_id]} >= {graph.topo_order[dst_id]}"
            )
        ek = edge_key(src_id, dst_id)
        if ek in graph.edge_weights:
            raise ValueError(f"Edge {ek!r} already exists in graph.")

        device, dtype = _graph_device_dtype(graph)
        base_params = (
            int(current_total_params)
            if current_total_params is not None
            else _graph_param_count(graph)
        )

        existing_in = list(graph.adjacency.get(dst_id, []))
        k_old = len(existing_in)
        k_new = k_old + 1
        edge_rescalings: dict[str, float] = {}
        if k_old > 0:
            kappa = math.sqrt(k_new / k_old)
            with torch.no_grad():
                for u in existing_in:
                    old_ek = edge_key(u, dst_id)
                    graph.edge_weights[old_ek].mul_(kappa)
                    edge_rescalings[f"edge_weights.{old_ek}"] = kappa

        graph.edge_weights[ek] = nn.Parameter(torch.tensor(0.0, device=device, dtype=dtype))
        graph.rebuild_adjacency()

        return MutationRecord(
            operator="add_edge",
            accepted=True,
            details={"src": src_id, "dst": dst_id, "edge_key": ek},
            params_before=base_params,
            params_after=base_params + 1,
            edge_rescalings=edge_rescalings,
            added_param_names=[f"edge_weights.{ek}"],
        )

    @staticmethod
    def prune_edge(
        graph: ComputationalGraph,
        src_id: str,
        dst_id: str,
        require_non_orphan: bool = True,
        current_total_params: int | None = None,
    ) -> MutationRecord:
        """Remove edge (src_id -> dst_id) while preserving __in__ -> __out__ connectivity."""
        ek = edge_key(src_id, dst_id)
        if ek not in graph.edge_weights:
            raise ValueError(f"Edge {ek!r} not found in graph.")
        if not graph.has_path_in_to_out(excluded_edge=(src_id, dst_id)):
            raise ValueError(f"Pruning edge ({src_id} -> {dst_id}) disconnects __in__ -> __out__.")

        if require_non_orphan:
            in_deg = len(graph.adjacency.get(dst_id, []))
            out_deg = len(graph.outgoing_edges(src_id))
            if in_deg <= 1 or out_deg <= 1:
                raise ValueError(
                    f"Pruning edge ({src_id} -> {dst_id}) would leave degree<=1 "
                    f"(out_deg={out_deg}, in_deg={in_deg})."
                )

        base_params = (
            int(current_total_params)
            if current_total_params is not None
            else _graph_param_count(graph)
        )

        remaining_in = [u for u in graph.adjacency.get(dst_id, []) if u != src_id]
        k_old = len(graph.adjacency.get(dst_id, []))
        k_new = len(remaining_in)
        edge_rescalings: dict[str, float] = {}
        if k_old > 0 and k_new > 0:
            kappa = math.sqrt(k_new / k_old)
            with torch.no_grad():
                for u in remaining_in:
                    other_ek = edge_key(u, dst_id)
                    graph.edge_weights[other_ek].mul_(kappa)
                    edge_rescalings[f"edge_weights.{other_ek}"] = kappa

        del graph.edge_weights[ek]
        graph.rebuild_adjacency()

        return MutationRecord(
            operator="prune_edge",
            accepted=True,
            details={"src": src_id, "dst": dst_id, "edge_key": ek},
            params_before=base_params,
            params_after=max(0, base_params - 1),
            edge_rescalings=edge_rescalings,
            removed_param_names=[f"edge_weights.{ek}"],
        )

    @staticmethod
    def rewire_edge(
        graph: ComputationalGraph,
        drop_edge: tuple[str, str],
        add_edge: tuple[str, str],
        current_total_params: int | None = None,
    ) -> MutationRecord:
        """Atomically add `add_edge` (zero-init) and prune `drop_edge`, preserving DAG & path."""
        drop_src, drop_dst = drop_edge
        add_src, add_dst = add_edge
        if drop_edge == add_edge:
            raise ValueError("drop_edge and add_edge must differ.")
        drop_ek = edge_key(drop_src, drop_dst)
        add_ek = edge_key(add_src, add_dst)
        if drop_ek not in graph.edge_weights:
            raise ValueError(f"drop_edge {drop_ek!r} not found.")
        if add_ek in graph.edge_weights:
            raise ValueError(f"add_edge {add_ek!r} already exists.")
        if add_src not in graph.topo_order or add_dst not in graph.topo_order:
            raise ValueError(f"Unknown endpoint(s) in add_edge {add_edge!r}.")
        if add_src == OUTPUT_NODE or add_dst == INPUT_NODE:
            raise ValueError(f"Invalid add_edge direction: {add_edge!r}.")
        if graph.topo_order[add_src] >= graph.topo_order[add_dst]:
            raise ValueError(
                f"add_edge {add_edge} violates DAG order: "
                f"{graph.topo_order[add_src]} >= {graph.topo_order[add_dst]}"
            )

        base_params = (
            int(current_total_params)
            if current_total_params is not None
            else _graph_param_count(graph)
        )

        # Validate non-orphan degree invariants after adding `add_edge` and dropping `drop_edge`.
        post_in_drop = len(graph.adjacency.get(drop_dst, [])) - 1 + (1 if add_dst == drop_dst else 0)
        post_out_drop = len(graph.outgoing_edges(drop_src)) - 1 + (1 if add_src == drop_src else 0)
        if post_in_drop < 1 or post_out_drop < 1:
            raise ValueError(
                f"Rewiring ({drop_edge} -> {add_edge}) would orphan an endpoint "
                f"(post_out={post_out_drop}, post_in={post_in_drop})."
            )

        add_rec = StructuralPlasticity.add_edge_zero_init(
            graph, add_src, add_dst, current_total_params=base_params
        )
        try:
            prune_rec = StructuralPlasticity.prune_edge(
                graph,
                drop_src,
                drop_dst,
                require_non_orphan=True,
                current_total_params=add_rec.params_after,
            )
        except Exception:
            # Roll back the added edge if pruning failed path connectivity check.
            if add_ek in graph.edge_weights:
                StructuralPlasticity.prune_edge(graph, add_src, add_dst, require_non_orphan=False)
            raise

        combined_rescalings = dict(add_rec.edge_rescalings)
        for k, kappa in prune_rec.edge_rescalings.items():
            combined_rescalings[k] = combined_rescalings.get(k, 1.0) * kappa

        return MutationRecord(
            operator="rewire_edge",
            accepted=True,
            details={"drop_edge": list(drop_edge), "add_edge": list(add_edge)},
            params_before=base_params,
            params_after=prune_rec.params_after,
            edge_rescalings=combined_rescalings,
            added_param_names=add_rec.added_param_names,
            removed_param_names=prune_rec.removed_param_names,
        )

    @staticmethod
    def estimate_widen_added_params(node: NodeModule, delta_r: int) -> int:
        """Public helper estimating exact added parameter count for widening `node`."""
        return _estimate_widen_added_params(node, delta_r)

    @staticmethod
    def verify_dag_invariants(graph: ComputationalGraph) -> bool:
        """Verify strict acyclicity, __in__ -> __out__ connectivity, and adjacency consistency."""
        if not graph.has_path_in_to_out():
            return False
        ordered = graph.topological_nodes()
        orders = [graph.topo_order[nid] for nid in ordered]
        if orders != sorted(orders):
            return False
        for key in graph.edge_weights.keys():
            src, dst = parse_edge_key(key)
            if src not in graph.topo_order or dst not in graph.topo_order:
                return False
            if graph.topo_order[src] >= graph.topo_order[dst]:
                return False
        for dst, srcs in graph.adjacency.items():
            for src in srcs:
                if edge_key(src, dst) not in graph.edge_weights:
                    return False
        return True

    @staticmethod
    def select_widen_target(
        graph: ComputationalGraph,
        tracker: ContributionTracker | None = None,
        max_rank: int = 48,
        rank_step: int = 8,
        max_params: int | None = None,
        current_total_params: int | None = None,
    ) -> str | None:
        """Select highest-leverage widenable node balancing utility, saliency, and budget."""
        base_params = (
            int(current_total_params)
            if current_total_params is not None
            else _graph_param_count(graph)
        )
        scored: list[tuple[float, str]] = []
        for nid in graph.topological_nodes():
            node: NodeModule = graph.nodes[nid]  # type: ignore[assignment]
            if node.rank >= max_rank:
                continue
            actual_delta = min(node.rank + max(1, int(rank_step)), int(max_rank)) - node.rank
            if actual_delta <= 0:
                continue
            added = _estimate_widen_added_params(node, actual_delta)
            if added <= 0:
                continue
            if max_params is not None and base_params + added > int(max_params):
                continue

            if tracker is not None and nid in tracker.node_metrics:
                nm = tracker.node_metrics[nid]
                saturation_headroom = 1.0 / (1.0 + float(node.rank) / max(1.0, float(max_rank)))
                leverage = (
                    (0.5 + nm.cost_adjusted_utility + nm.utility)
                    * (1.0 + nm.grad_saliency + nm.step_variance)
                    * saturation_headroom
                )
            else:
                leverage = 1.0 / (1.0 + float(node.rank) / max(1.0, float(max_rank)))
            scored.append((leverage, nid))

        if not scored:
            return None
        scored.sort(key=lambda item: (-item[0], item[1]))
        return scored[0][1]

    @staticmethod
    def select_rewire_candidates(
        graph: ComputationalGraph,
        tracker: ContributionTracker | None = None,
        max_pairs: int = 4,
    ) -> list[tuple[tuple[str, str], tuple[str, str]]]:
        """Rank safe (drop_edge, add_edge) rewiring pairs using alignment & utilization."""
        sources = [INPUT_NODE, *graph.topological_nodes()]
        targets = [*graph.topological_nodes(), OUTPUT_NODE]
        missing_edges = [
            (u, v)
            for u in sources
            for v in targets
            if graph.topo_order[u] < graph.topo_order[v]
            and edge_key(u, v) not in graph.edge_weights
        ]
        if not missing_edges:
            return []

        aligns = tracker.compute_edge_alignments(graph) if tracker is not None else {}
        scored_adds: list[tuple[float, tuple[str, str]]] = []
        for u, v in missing_edges:
            align_score = aligns.get((u, v), 0.0)
            # Small topological span tie-breaker encourages long-range shortcuts when unaligned.
            span = float(graph.topo_order[v] - graph.topo_order[u]) / 1_000_000.0
            scored_adds.append((align_score + 1e-4 * span, (u, v)))
        scored_adds.sort(key=lambda item: (-item[0], item[1]))

        edge_utils = tracker.compute_edge_utilities(graph) if tracker is not None else {}

        def _drop_priority(kv: tuple[str, nn.Parameter]) -> tuple[float, float, str]:
            ek, w_param = kv
            w_abs = float(w_param.detach().abs().item())
            em = edge_utils.get(ek)
            util = em.utilization if (em is not None and em.samples_seen > 0) else w_abs
            return (util, w_abs, ek)

        weak_edges = sorted(graph.edge_weights.items(), key=_drop_priority)
        pairs: list[tuple[tuple[str, str], tuple[str, str]]] = []

        for _, add_pair in scored_adds:
            add_src, add_dst = add_pair
            for ek, _ in weak_edges:
                drop_src, drop_dst = parse_edge_key(ek)
                if (drop_src, drop_dst) == add_pair:
                    continue
                post_in = (
                    len(graph.adjacency.get(drop_dst, []))
                    - 1
                    + (1 if add_dst == drop_dst else 0)
                )
                post_out = (
                    len(graph.outgoing_edges(drop_src))
                    - 1
                    + (1 if add_src == drop_src else 0)
                )
                if (
                    post_in >= 1
                    and post_out >= 1
                    and graph.has_path_in_to_out(excluded_edge=(drop_src, drop_dst))
                ):
                    pairs.append(((drop_src, drop_dst), add_pair))
                    break
            if len(pairs) >= max_pairs:
                break
        return pairs

    @staticmethod
    def select_specialization_placement(
        graph: ComputationalGraph,
        tracker: ContributionTracker | None = None,
    ) -> tuple[str, str]:
        """Choose highest-leverage valid (src_id, dst_id) endpoints for module insertion."""
        dst_id = OUTPUT_NODE
        if tracker is not None:
            grad_norms = tracker.compute_input_grad_norms(graph)
            if grad_norms:
                dst_id = max(grad_norms.items(), key=lambda kv: (kv[1], kv[0]))[0]

        valid_srcs = [INPUT_NODE] + [
            nid
            for nid in graph.topological_nodes()
            if graph.topo_order[nid] < graph.topo_order[dst_id]
        ]
        if len(valid_srcs) > 1 and tracker is not None and tracker.node_metrics:
            # Pick highest-utility valid upstream node (or INPUT_NODE if none have positive utility).
            best_upstream = max(
                valid_srcs[1:],
                key=lambda nid: (
                    tracker.node_metrics[nid].utility if nid in tracker.node_metrics else 0.0,
                    graph.topo_order[nid],
                ),
            )
            src_id = (
                best_upstream
                if best_upstream in tracker.node_metrics
                and tracker.node_metrics[best_upstream].utility > 0.0
                else (valid_srcs[-1] if dst_id == OUTPUT_NODE else INPUT_NODE)
            )
        else:
            src_id = valid_srcs[-1] if len(valid_srcs) > 1 and dst_id == OUTPUT_NODE else INPUT_NODE
        return src_id, dst_id

    @staticmethod
    def specialize_node_zero_init(
        graph: ComputationalGraph,
        node_type: NodeType | str,
        tracker: ContributionTracker | None = None,
        rank: int = 24,
        max_nodes: int | None = 16,
        max_params: int | None = 250_000,
        current_total_params: int | None = None,
    ) -> MutationRecord:
        """Insert a specialized NodeModule (e.g. CausalNode) at optimal DAG placement."""
        src_id, dst_id = StructuralPlasticity.select_specialization_placement(
            graph, tracker=tracker
        )
        return StructuralPlasticity.add_node_zero_init(
            graph=graph,
            src_id=src_id,
            dst_id=dst_id,
            node_type=node_type,
            rank=rank,
            max_nodes=max_nodes,
            max_params=max_params,
            current_total_params=current_total_params,
        )


__all__ = ["MutationRecord", "StructuralPlasticity"]
