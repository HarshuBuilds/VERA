"""VERA model integrating InputAdapter, Encoder, RecursiveCore(ComputationalGraph), Decoder, and AdaptiveComputationController."""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn as nn

from vera.computation.halting import (
    AdaptiveComputationController,
    AdaptiveOutput,
    HaltingMode,
    PonderHaltingHead,
    normalize_halting_mode,
)
from vera.models.baselines import _extract_batch, _get_field, _infer_pos_mode
from vera.models.core import (
    Decoder,
    Encoder,
    InputAdapter,
    RecursiveCore,
    _normalize_task_mode,
)
from vera.models.graph import ComputationalGraph, GraphTopology


class VERAModel(nn.Module):
    """Variable-structure Evolving Recursive Architecture (dynamic DAG + adaptive computation)."""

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
        halting_mode: HaltingMode | str = HaltingMode.FIXED,
        t_min: int = 2,
        eps_state: float = 0.02,
        eps_out: float = 0.01,
        patience: int = 2,
        ponder_cdf_threshold: float = 0.90,
        confidence_threshold: float = 0.85,
        decouple_step_embed: bool = True,
        confidence_margin_threshold: float = 0.70,
        entropy_threshold: float = 0.35,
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
            decouple_step_embed=decouple_step_embed,
        )
        self.decoder = Decoder(
            hidden_dim=self.hidden_dim,
            output_dim=output_dim,
            task_mode=task_mode,
        )
        self.halting_controller = AdaptiveComputationController(
            hidden_dim=self.hidden_dim,
            t_min=t_min,
            t_max=self.t_steps,
            eps_state=eps_state,
            eps_out=eps_out,
            patience=patience,
            ponder_cdf_threshold=ponder_cdf_threshold,
            confidence_threshold=confidence_threshold,
            confidence_margin_threshold=confidence_margin_threshold,
            entropy_threshold=entropy_threshold,
            default_mode=halting_mode,
        )

    @property
    def graph(self) -> ComputationalGraph:
        """Direct handle to the active ComputationalGraph inside RecursiveCore."""
        return self.core.graph  # type: ignore[return-value]

    @graph.setter
    def graph(self, new_graph: ComputationalGraph) -> None:
        self.core.graph = new_graph

    @property
    def halting_head(self) -> PonderHaltingHead:
        """Direct handle to the learned PonderNet halting head."""
        return self.halting_controller.halting_head

    @property
    def halting_mode(self) -> HaltingMode:
        """Default halting policy used when `forward(..., halting_mode=None)`."""
        return self.halting_controller.default_mode

    @halting_mode.setter
    def halting_mode(self, mode: HaltingMode | str) -> None:
        self.halting_controller.default_mode = normalize_halting_mode(mode)

    @classmethod
    def from_task_spec(
        cls,
        task_spec: Any,
        config: Any,
        topology: GraphTopology | dict[str, Any] | None = None,
        t_steps: int | None = None,
        halting_mode: HaltingMode | str | None = None,
    ) -> VERAModel:
        """Construct VERAModel from TaskSpec and VERAConfig (or dicts), optionally restoring topology."""
        model_cfg = _get_field(config, "model", config)
        graph_cfg = _get_field(model_cfg, "graph", {})
        comp_cfg = _get_field(config, "computation", {})

        hidden_dim = int(_get_field(model_cfg, "hidden_dim", 48))
        resolved_steps = t_steps if t_steps is not None else int(_get_field(comp_cfg, "t_max", 6))
        resolved_mode = halting_mode if halting_mode is not None else HaltingMode.FIXED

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
            halting_mode=resolved_mode,
            t_min=int(_get_field(comp_cfg, "t_min", 2)),
            eps_state=float(_get_field(comp_cfg, "eps_state", 0.02)),
            eps_out=float(_get_field(comp_cfg, "eps_out", 0.01)),
            patience=int(_get_field(comp_cfg, "patience", 2)),
            ponder_cdf_threshold=float(_get_field(comp_cfg, "ponder_cdf_threshold", 0.90)),
            confidence_threshold=float(_get_field(comp_cfg, "confidence_threshold", 0.85)),
            decouple_step_embed=bool(
                _get_field(
                    comp_cfg,
                    "decouple_step_embed",
                    _get_field(model_cfg, "decouple_step_embed", True),
                )
            ),
            confidence_margin_threshold=float(
                _get_field(comp_cfg, "confidence_margin_threshold", 0.70)
            ),
            entropy_threshold=float(_get_field(comp_cfg, "entropy_threshold", 0.35)),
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
        step_cond_flops = 6 * d * d if getattr(self.core, "decouple_step_embed", False) else 0
        core_overhead = batch_tokens * (2 * (2 * d * d) + 6 * d + step_cond_flops)
        return int(core_overhead + self.graph.estimate_flops(batch_tokens))

    def forward(
        self,
        batch: Any,
        t_max_override: int | None = None,
        decode_all_steps: bool = False,
        record_hooks: bool = False,
        ablate_node_id: str | None = None,
        halting_mode: HaltingMode | str | None = None,
        difficulty_scale: float | None = None,
        length_scale_base: int | None = None,
        max_budget: int | None = None,
        **_: Any,
    ) -> AdaptiveOutput:
        """Run recursive DAG refinement under adaptive or fixed computation control."""
        inputs, attention_mask, grid_shape = _extract_batch(batch)

        if record_hooks:
            self.graph.clear_recorded_hooks()

        e_in = self.input_adapter(inputs, attention_mask=attention_mask, grid_shape=grid_shape)
        u, h_0 = self.encoder(e_in, attention_mask=attention_mask)

        return self.halting_controller(
            core=self.core,
            decoder=self.decoder,
            h_0=h_0,
            u=u,
            attention_mask=attention_mask,
            t_max_override=t_max_override,
            halting_mode=halting_mode,
            decode_all_steps=decode_all_steps,
            record_hooks=record_hooks,
            ablate_node_id=ablate_node_id,
            difficulty_scale=difficulty_scale,
            length_scale_base=length_scale_base,
            max_budget=max_budget,
        )
