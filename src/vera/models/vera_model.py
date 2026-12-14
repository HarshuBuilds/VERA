"""VERA model integrating InputAdapter, Encoder, RecursiveCore(ComputationalGraph), and Decoder."""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn as nn

from vera.models.baselines import ModelOutput, _extract_batch, _get_field, _infer_pos_mode
from vera.models.core import (
    Decoder,
    Encoder,
    InputAdapter,
    RecursiveCore,
    _normalize_task_mode,
)
from vera.models.graph import ComputationalGraph, GraphTopology


class VERAModel(nn.Module):
    """Variable-structure Evolving Recursive Architecture (Phase 2: dynamic DAG core)."""

    def __init__(
        self,
        input_kind: Literal["tokens", "continuous"],
        output_dim: int,
        task_mode: Any,
        hidden_dim: int = 48,
        vocab_size: int | None = None,
        input_dim: int | None = None,
        pos_mode: Literal["1d", "2d", "none"] = "1d",
        damping: float = 0.5,
        max_step_embed: int = 64,
        t_steps: int = 6,
        graph: ComputationalGraph | None = None,
        init_node_types: list[str] | tuple[str, ...] | None = None,
        default_rank: int = 24,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.t_steps = int(t_steps)
        self.task_mode = _normalize_task_mode(task_mode)

        self.input_adapter = InputAdapter(
            input_kind=input_kind,
            hidden_dim=self.hidden_dim,
            vocab_size=vocab_size,
            input_dim=input_dim,
            pos_mode=pos_mode,
        )
        self.encoder = Encoder(self.hidden_dim)

        graph_module = graph or ComputationalGraph.build_default(
            hidden_dim=self.hidden_dim,
            init_node_types=init_node_types,
            default_rank=default_rank,
        )
        self.core = RecursiveCore(
            hidden_dim=self.hidden_dim,
            graph_module=graph_module,
            damping=damping,
            max_step_embed=max_step_embed,
        )
        self.decoder = Decoder(
            hidden_dim=self.hidden_dim,
            output_dim=output_dim,
            task_mode=task_mode,
        )

    @property
    def graph(self) -> ComputationalGraph:
        """Direct handle to the active ComputationalGraph inside RecursiveCore."""
        return self.core.graph  # type: ignore[return-value]

    @graph.setter
    def graph(self, new_graph: ComputationalGraph) -> None:
        self.core.graph = new_graph

    @classmethod
    def from_task_spec(
        cls,
        task_spec: Any,
        config: Any,
        topology: GraphTopology | dict[str, Any] | None = None,
        t_steps: int | None = None,
    ) -> VERAModel:
        """Construct VERAModel from TaskSpec and VERAConfig (or dicts), optionally restoring topology."""
        model_cfg = _get_field(config, "model", config)
        graph_cfg = _get_field(model_cfg, "graph", {})
        comp_cfg = _get_field(config, "computation", {})

        hidden_dim = int(_get_field(model_cfg, "hidden_dim", 48))
        resolved_steps = t_steps if t_steps is not None else int(_get_field(comp_cfg, "t_max", 6))

        graph_module: ComputationalGraph | None = None
        if topology is not None:
            graph_module = ComputationalGraph.from_topology(topology, hidden_dim=hidden_dim)

        spec_pos = _get_field(task_spec, "pos_mode", None)
        pos_mode = spec_pos if spec_pos in {"1d", "2d", "none"} else _infer_pos_mode(task_spec, config)

        return cls(
            input_kind=_get_field(task_spec, "input_kind", "tokens"),
            output_dim=int(_get_field(task_spec, "output_dim")),
            task_mode=_get_field(task_spec, "task_mode"),
            hidden_dim=hidden_dim,
            vocab_size=_get_field(task_spec, "vocab_size"),
            input_dim=_get_field(task_spec, "input_dim"),
            pos_mode=pos_mode,
            damping=float(_get_field(model_cfg, "damping", 0.5)),
            max_step_embed=int(_get_field(model_cfg, "max_step_embed", 64)),
            t_steps=resolved_steps,
            graph=graph_module,
            init_node_types=_get_field(graph_cfg, "init_node_types", None),
            default_rank=int(_get_field(graph_cfg, "default_rank", 24)),
        )

    def serialize_topology(self) -> dict[str, Any]:
        """Serialize the active ComputationalGraph topology for checkpointing."""
        return self.graph.serialize_topology()

    def load_topology(self, topology: GraphTopology | dict[str, Any]) -> None:
        """Rebuild `self.core.graph` from serialized topology prior to `load_state_dict`."""
        self.core.graph = ComputationalGraph.from_topology(topology, hidden_dim=self.hidden_dim)

    def named_stable_parameters(self) -> dict[str, nn.Parameter]:
        """Return parameter mapping keyed by stable node_id and edge keys."""
        return dict(self.named_parameters())

    def estimate_step_flops(self, batch_tokens: int) -> int:
        """Estimate analytical FLOPs for one recursive step of the active topology."""
        d = self.hidden_dim
        core_overhead = batch_tokens * (2 * (2 * d * d) + 6 * d)
        return int(core_overhead + self.graph.estimate_flops(batch_tokens))

    def forward(
        self,
        batch: Any,
        t_max_override: int | None = None,
        decode_all_steps: bool = False,
        record_hooks: bool = False,
        ablate_node_id: str | None = None,
        **_: Any,
    ) -> ModelOutput:
        """Run recursive DAG refinement and return ModelOutput."""
        inputs, attention_mask, grid_shape = _extract_batch(batch)
        num_steps = int(t_max_override) if t_max_override is not None else self.t_steps

        if record_hooks:
            self.graph.clear_recorded_hooks()

        e_in = self.input_adapter(inputs, attention_mask=attention_mask, grid_shape=grid_shape)
        u, h_t = self.encoder(e_in, attention_mask=attention_mask)
        mask_exp = attention_mask.float().unsqueeze(-1) if attention_mask is not None else None

        states: list[torch.Tensor] = []
        residuals: list[torch.Tensor] = []

        for t in range(num_steps):
            h_next = self.core.step(
                h_t,
                u,
                attention_mask,
                t,
                record_hooks=record_hooks,
                ablate_node_id=ablate_node_id,
            )
            if mask_exp is not None:
                diff = ((h_next - h_t) * mask_exp).flatten(start_dim=1).norm(dim=-1)
                base = (h_t * mask_exp).flatten(start_dim=1).norm(dim=-1) + 1e-6
            else:
                diff = (h_next - h_t).flatten(start_dim=1).norm(dim=-1)
                base = h_t.flatten(start_dim=1).norm(dim=-1) + 1e-6
            residuals.append(diff / base)
            states.append(h_next)
            h_t = h_next

        if decode_all_steps:
            all_step_logits = [self.decoder(h_s, attention_mask=attention_mask) for h_s in states]
            final_logits = all_step_logits[-1]
        else:
            final_logits = self.decoder(states[-1], attention_mask=attention_mask)
            all_step_logits = [final_logits]

        steps_taken = torch.full(
            (inputs.shape[0],), num_steps, dtype=torch.long, device=inputs.device
        )
        return ModelOutput(
            logits=final_logits,
            all_step_logits=all_step_logits,
            steps_taken=steps_taken,
            state_residuals=residuals,
        )
