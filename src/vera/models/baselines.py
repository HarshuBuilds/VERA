"""Phase 1 baseline models and structured ModelOutput container."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from vera.models.core import (
    Decoder,
    Encoder,
    InputAdapter,
    RMSNorm,
    RecursiveCore,
    StaticResidualBlock,
    _normalize_task_mode,
)


@dataclass
class ModelOutput:
    """Unified forward output container compatible with attribute and key access."""

    logits: torch.Tensor
    all_step_logits: list[torch.Tensor]
    steps_taken: torch.Tensor
    state_residuals: list[torch.Tensor]
    halting_probs: torch.Tensor | None = None
    step_distribution: torch.Tensor | None = None
    effective_recurrent_steps: torch.Tensor | None = None

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)


def _extract_batch(batch: Any) -> tuple[torch.Tensor, torch.Tensor | None, tuple[int, int] | None]:
    """Extract (inputs, attention_mask, grid_shape) from a TaskBatch or dict."""
    if isinstance(batch, dict):
        return (
            batch["inputs"],
            batch.get("attention_mask"),
            batch.get("grid_shape"),
        )
    return (
        batch.inputs,
        getattr(batch, "attention_mask", None),
        getattr(batch, "grid_shape", None),
    )


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _infer_pos_mode(task_spec: Any, config: Any = None) -> Literal["1d", "2d", "none"]:
    task_mode = _normalize_task_mode(_get_field(task_spec, "task_mode", "seq2seq"))
    if task_mode == "grid2grid":
        return "2d"
    if task_mode == "tabular":
        return "none"
    pos_cfg = _get_field(_get_field(config, "model", {}), "pos_encoding", "sinusoidal")
    return "none" if str(pos_cfg).lower() == "none" else "1d"


class StaticRecursiveModel(nn.Module):
    """Phase 1 minimal shared-weight recursive baseline (no dynamic graph or halting)."""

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
        expansion: int = 2,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.t_steps = t_steps
        self.task_mode = _normalize_task_mode(task_mode)

        self.input_adapter = InputAdapter(
            input_kind=input_kind,
            hidden_dim=hidden_dim,
            vocab_size=vocab_size,
            input_dim=input_dim,
            pos_mode=pos_mode,
        )
        self.encoder = Encoder(hidden_dim)
        self.core_block = StaticResidualBlock(hidden_dim, expansion=expansion)
        self.core = RecursiveCore(
            hidden_dim=hidden_dim,
            graph_module=self.core_block,
            damping=damping,
            max_step_embed=max_step_embed,
        )
        self.decoder = Decoder(hidden_dim=hidden_dim, output_dim=output_dim, task_mode=task_mode)

    @classmethod
    def from_task_spec(
        cls, task_spec: Any, config: Any, t_steps: int | None = None
    ) -> StaticRecursiveModel:
        """Construct StaticRecursiveModel from a TaskSpec and VERAConfig (or dicts)."""
        model_cfg = _get_field(config, "model", config)
        comp_cfg = _get_field(config, "computation", {})
        resolved_steps = t_steps if t_steps is not None else int(_get_field(comp_cfg, "t_max", 6))
        return cls(
            input_kind=_get_field(task_spec, "input_kind", "tokens"),
            output_dim=int(_get_field(task_spec, "output_dim")),
            task_mode=_get_field(task_spec, "task_mode"),
            hidden_dim=int(_get_field(model_cfg, "hidden_dim", 48)),
            vocab_size=_get_field(task_spec, "vocab_size"),
            input_dim=_get_field(task_spec, "input_dim"),
            pos_mode=_infer_pos_mode(task_spec, config),
            damping=float(_get_field(model_cfg, "damping", 0.5)),
            max_step_embed=int(_get_field(model_cfg, "max_step_embed", 64)),
            t_steps=resolved_steps,
        )

    def forward(
        self, batch: Any, t_max_override: int | None = None, **_: Any
    ) -> ModelOutput:
        """Run `t_steps` (or `t_max_override`) shared-weight recursive steps."""
        inputs, attention_mask, grid_shape = _extract_batch(batch)
        num_steps = int(t_max_override) if t_max_override is not None else self.t_steps

        e_in = self.input_adapter(inputs, attention_mask=attention_mask, grid_shape=grid_shape)
        u, h_0 = self.encoder(e_in, attention_mask=attention_mask)
        _, states, residuals = self.core(h_0, u, attention_mask=attention_mask, num_steps=num_steps)

        all_step_logits = [self.decoder(h_s, attention_mask=attention_mask) for h_s in states]
        final_logits = all_step_logits[-1]
        steps_taken = torch.full(
            (inputs.shape[0],), num_steps, dtype=torch.long, device=inputs.device
        )
        return ModelOutput(
            logits=final_logits,
            all_step_logits=all_step_logits,
            steps_taken=steps_taken,
            state_residuals=residuals,
        )


class MLPBaseline(nn.Module):
    """Non-recursive fixed-depth MLP baseline operating on unified TaskBatch inputs."""

    def __init__(
        self,
        input_kind: Literal["tokens", "continuous"],
        output_dim: int,
        task_mode: Any,
        hidden_dim: int = 64,
        depth: int = 4,
        vocab_size: int | None = None,
        input_dim: int | None = None,
        pos_mode: Literal["1d", "2d", "none"] = "1d",
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.task_mode = _normalize_task_mode(task_mode)

        self.input_adapter = InputAdapter(
            input_kind=input_kind,
            hidden_dim=hidden_dim,
            vocab_size=vocab_size,
            input_dim=input_dim,
            pos_mode=pos_mode,
        )
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    RMSNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim * 2),
                    nn.SiLU(),
                    nn.Linear(hidden_dim * 2, hidden_dim),
                )
                for _ in range(depth)
            ]
        )
        # Lightweight masked summary token projection for sequence tasks.
        self.ctx_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.decoder = Decoder(hidden_dim=hidden_dim, output_dim=output_dim, task_mode=task_mode)

    @classmethod
    def from_task_spec(
        cls, task_spec: Any, config: Any, depth: int = 4, hidden_dim: int | None = None
    ) -> MLPBaseline:
        model_cfg = _get_field(config, "model", config)
        budget_cfg = _get_field(model_cfg, "budget", {})
        resolved_hidden = (
            hidden_dim
            if hidden_dim is not None
            else _get_field(budget_cfg, "baseline_hidden_dim", None)
        )
        if resolved_hidden is None:
            resolved_hidden = _get_field(model_cfg, "hidden_dim", 48)
        return cls(
            input_kind=_get_field(task_spec, "input_kind", "tokens"),
            output_dim=int(_get_field(task_spec, "output_dim")),
            task_mode=_get_field(task_spec, "task_mode"),
            hidden_dim=int(resolved_hidden),
            depth=depth,
            vocab_size=_get_field(task_spec, "vocab_size"),
            input_dim=_get_field(task_spec, "input_dim"),
            pos_mode=_infer_pos_mode(task_spec, config),
        )

    def forward(self, batch: Any, **_: Any) -> ModelOutput:
        inputs, attention_mask, grid_shape = _extract_batch(batch)
        x = self.input_adapter(inputs, attention_mask=attention_mask, grid_shape=grid_shape)

        # Inject masked global summary once so tokenwise MLP layers have sequence context.
        if x.shape[1] > 1:
            if attention_mask is not None:
                m = attention_mask.float().unsqueeze(-1)
                mean_ctx = (x * m).sum(dim=1, keepdim=True) / m.sum(dim=1, keepdim=True).clamp(min=1.0)
            else:
                mean_ctx = x.mean(dim=1, keepdim=True)
            x = self.ctx_proj(torch.cat([x, mean_ctx.expand_as(x)], dim=-1))

        for layer in self.layers:
            x = x + layer(x)
            if attention_mask is not None:
                x = x * attention_mask.float().unsqueeze(-1)

        logits = self.decoder(x, attention_mask=attention_mask)
        steps_taken = torch.ones((inputs.shape[0],), dtype=torch.long, device=inputs.device)
        return ModelOutput(
            logits=logits,
            all_step_logits=[logits],
            steps_taken=steps_taken,
            state_residuals=[],
        )


class UnrolledResNet(nn.Module):
    """Non-shared-weight unrolled ResNet baseline matching T distinct transition blocks."""

    def __init__(
        self,
        input_kind: Literal["tokens", "continuous"],
        output_dim: int,
        task_mode: Any,
        hidden_dim: int = 48,
        num_blocks: int = 6,
        vocab_size: int | None = None,
        input_dim: int | None = None,
        pos_mode: Literal["1d", "2d", "none"] = "1d",
        damping: float = 0.5,
        expansion: int = 2,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.damping = damping
        self.expansion = int(expansion)
        self.task_mode = _normalize_task_mode(task_mode)

        self.input_adapter = InputAdapter(
            input_kind=input_kind,
            hidden_dim=hidden_dim,
            vocab_size=vocab_size,
            input_dim=input_dim,
            pos_mode=pos_mode,
        )
        self.encoder = Encoder(hidden_dim)
        self.blocks = nn.ModuleList(
            [StaticResidualBlock(hidden_dim, expansion=expansion) for _ in range(num_blocks)]
        )
        self.block_norms = nn.ModuleList([RMSNorm(hidden_dim) for _ in range(num_blocks)])
        self.decoder = Decoder(hidden_dim=hidden_dim, output_dim=output_dim, task_mode=task_mode)

    @classmethod
    def from_task_spec(
        cls,
        task_spec: Any,
        config: Any,
        num_blocks: int | None = None,
        hidden_dim: int | None = None,
        expansion: int | None = None,
    ) -> UnrolledResNet:
        model_cfg = _get_field(config, "model", config)
        comp_cfg = _get_field(config, "computation", {})
        budget_cfg = _get_field(model_cfg, "budget", {})
        data_cfg = _get_field(config, "data", {})

        resolved_blocks = (
            num_blocks if num_blocks is not None else int(_get_field(comp_cfg, "t_max", 6))
        )
        cfg_expansion = _get_field(model_cfg, "resnet_expansion", None)
        resolved_expansion = (
            int(expansion)
            if expansion is not None
            else (int(cfg_expansion) if cfg_expansion is not None else 2)
        )
        explicit_hidden = hidden_dim is not None
        cfg_baseline_dim = _get_field(budget_cfg, "baseline_hidden_dim", None)
        resolved_hidden = (
            int(hidden_dim)
            if explicit_hidden
            else int(
                cfg_baseline_dim
                if cfg_baseline_dim is not None
                else _get_field(model_cfg, "hidden_dim", 48)
            )
        )

        common_kwargs: dict[str, Any] = {
            "input_kind": _get_field(task_spec, "input_kind", "tokens"),
            "output_dim": int(_get_field(task_spec, "output_dim")),
            "task_mode": _get_field(task_spec, "task_mode"),
            "num_blocks": resolved_blocks,
            "vocab_size": _get_field(task_spec, "vocab_size"),
            "input_dim": _get_field(task_spec, "input_dim"),
            "pos_mode": _infer_pos_mode(task_spec, config),
            "damping": float(_get_field(model_cfg, "damping", 0.5)),
        }
        model = cls(
            **common_kwargs,
            hidden_dim=resolved_hidden,
            expansion=resolved_expansion,
        )

        # Auto-cap expansion/hidden_dim when V2 budget controls are active.
        max_params = _get_field(budget_cfg, "max_params", None)
        v2_active = cfg_expansion is not None or bool(_get_field(data_cfg, "v2_mode", False))
        if max_params is not None and v2_active and not explicit_hidden and expansion is None:
            cap = int(max_params)
            while sum(p.numel() for p in model.parameters() if p.requires_grad) > cap:
                if resolved_expansion > 1:
                    resolved_expansion = 1
                elif resolved_hidden > 8:
                    resolved_hidden = max(8, resolved_hidden - 8)
                else:
                    break
                model = cls(
                    **common_kwargs,
                    hidden_dim=resolved_hidden,
                    expansion=resolved_expansion,
                )
        return model

    def forward(self, batch: Any, **_: Any) -> ModelOutput:
        inputs, attention_mask, grid_shape = _extract_batch(batch)
        e_in = self.input_adapter(inputs, attention_mask=attention_mask, grid_shape=grid_shape)
        u, h_t = self.encoder(e_in, attention_mask=attention_mask)
        mask_exp = attention_mask.float().unsqueeze(-1) if attention_mask is not None else None

        all_step_logits: list[torch.Tensor] = []
        residuals: list[torch.Tensor] = []

        for block, norm in zip(self.blocks, self.block_norms):
            delta = block(norm(h_t + u), attention_mask)
            h_next = norm(h_t + self.damping * delta)
            if mask_exp is not None:
                h_next = h_next * mask_exp
                diff = ((h_next - h_t) * mask_exp).flatten(start_dim=1).norm(dim=-1)
                base = (h_t * mask_exp).flatten(start_dim=1).norm(dim=-1) + 1e-6
            else:
                diff = (h_next - h_t).flatten(start_dim=1).norm(dim=-1)
                base = h_t.flatten(start_dim=1).norm(dim=-1) + 1e-6
            residuals.append(diff / base)
            all_step_logits.append(self.decoder(h_next, attention_mask=attention_mask))
            h_t = h_next

        steps_taken = torch.full(
            (inputs.shape[0],), self.num_blocks, dtype=torch.long, device=inputs.device
        )
        return ModelOutput(
            logits=all_step_logits[-1],
            all_step_logits=all_step_logits,
            steps_taken=steps_taken,
            state_residuals=residuals,
        )


class SmallGRUBaseline(nn.Module):
    """Parameter-matched 2-layer bidirectional GRU baseline across all 4 TaskModes."""

    def __init__(
        self,
        input_kind: Literal["tokens", "continuous"],
        output_dim: int,
        task_mode: Any,
        hidden_dim: int = 48,
        num_layers: int = 2,
        bidirectional: bool = True,
        vocab_size: int | None = None,
        input_dim: int | None = None,
        pos_mode: Literal["1d", "2d", "none"] = "1d",
        gru_hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.bidirectional = bool(bidirectional)
        self.effective_recurrent_steps_per_token = self.num_layers * (
            2 if self.bidirectional else 1
        )
        self.task_mode = _normalize_task_mode(task_mode)

        if gru_hidden_dim is not None:
            self.gru_hidden_dim = int(gru_hidden_dim)
        elif self.bidirectional:
            self.gru_hidden_dim = max(8, self.hidden_dim // 2)
        else:
            self.gru_hidden_dim = self.hidden_dim

        self.input_adapter = InputAdapter(
            input_kind=input_kind,
            hidden_dim=self.hidden_dim,
            vocab_size=vocab_size,
            input_dim=input_dim,
            pos_mode=pos_mode,
        )
        self.gru = nn.GRU(
            input_size=self.hidden_dim,
            hidden_size=self.gru_hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=self.bidirectional,
        )
        gru_out_dim = self.gru_hidden_dim * (2 if self.bidirectional else 1)
        self.out_proj = (
            nn.Identity()
            if gru_out_dim == self.hidden_dim
            else nn.Linear(gru_out_dim, self.hidden_dim)
        )
        self.decoder = Decoder(
            hidden_dim=self.hidden_dim, output_dim=output_dim, task_mode=task_mode
        )

    def effective_recurrent_steps_for_length(self, seq_len: int) -> int:
        """Return total sequential recurrent updates across layers and directions for length `L`."""
        return max(1, int(seq_len)) * self.effective_recurrent_steps_per_token

    @classmethod
    def from_task_spec(
        cls,
        task_spec: Any,
        config: Any,
        num_layers: int = 2,
        bidirectional: bool = True,
        hidden_dim: int | None = None,
        gru_hidden_dim: int | None = None,
    ) -> SmallGRUBaseline:
        model_cfg = _get_field(config, "model", config)
        budget_cfg = _get_field(model_cfg, "budget", {})
        resolved_hidden = (
            hidden_dim
            if hidden_dim is not None
            else _get_field(budget_cfg, "baseline_hidden_dim", None)
        )
        if resolved_hidden is None:
            resolved_hidden = _get_field(model_cfg, "hidden_dim", 48)
        return cls(
            input_kind=_get_field(task_spec, "input_kind", "tokens"),
            output_dim=int(_get_field(task_spec, "output_dim")),
            task_mode=_get_field(task_spec, "task_mode"),
            hidden_dim=int(resolved_hidden),
            num_layers=num_layers,
            bidirectional=bidirectional,
            vocab_size=_get_field(task_spec, "vocab_size"),
            input_dim=_get_field(task_spec, "input_dim"),
            pos_mode=_infer_pos_mode(task_spec, config),
            gru_hidden_dim=gru_hidden_dim,
        )

    def forward(self, batch: Any, **_: Any) -> ModelOutput:
        inputs, attention_mask, grid_shape = _extract_batch(batch)
        x = self.input_adapter(inputs, attention_mask=attention_mask, grid_shape=grid_shape)
        seq_len = x.shape[1]

        if attention_mask is not None and seq_len > 1:
            lengths = attention_mask.long().sum(dim=-1).clamp(min=1, max=seq_len).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths, batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.gru(packed)
            out_seq, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True, total_length=seq_len
            )
            out_seq = self.out_proj(out_seq) * attention_mask.float().unsqueeze(-1)
            eff_steps = (
                lengths.to(inputs.device) * self.effective_recurrent_steps_per_token
            )
        else:
            out_seq, _ = self.gru(x)
            out_seq = self.out_proj(out_seq)
            eff_steps = torch.full(
                (inputs.shape[0],),
                self.effective_recurrent_steps_for_length(seq_len),
                dtype=torch.long,
                device=inputs.device,
            )

        logits = self.decoder(out_seq, attention_mask=attention_mask)
        steps_taken = torch.full(
            (inputs.shape[0],), self.num_layers, dtype=torch.long, device=inputs.device
        )
        return ModelOutput(
            logits=logits,
            all_step_logits=[logits],
            steps_taken=steps_taken,
            state_residuals=[],
            effective_recurrent_steps=eff_steps,
        )


class _TransformerBlock(nn.Module):
    """Lightweight Pre-Norm self-attention + SiLU FFN block."""

    def __init__(self, hidden_dim: int, num_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, batch_first=True
        )
        self.ffn_norm = RMSNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.SiLU(),
            nn.Linear(ffn_dim, hidden_dim),
        )

    def forward(
        self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        normed = self.attn_norm(x)
        attn_out, _ = self.attn(
            normed, normed, normed, key_padding_mask=key_padding_mask, need_weights=False
        )
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x


class SmallTransformerBaseline(nn.Module):
    """Parameter-matched 2-layer Transformer encoder baseline across all 4 TaskModes."""

    def __init__(
        self,
        input_kind: Literal["tokens", "continuous"],
        output_dim: int,
        task_mode: Any,
        hidden_dim: int = 48,
        num_layers: int = 2,
        num_heads: int = 4,
        ffn_dim: int | None = None,
        vocab_size: int | None = None,
        input_dim: int | None = None,
        pos_mode: Literal["1d", "2d", "none"] = "1d",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.dropout = float(dropout)
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        resolved_ffn = int(ffn_dim) if ffn_dim is not None else self.hidden_dim
        self.ffn_dim = resolved_ffn
        self.task_mode = _normalize_task_mode(task_mode)

        self.input_adapter = InputAdapter(
            input_kind=input_kind,
            hidden_dim=self.hidden_dim,
            vocab_size=vocab_size,
            input_dim=input_dim,
            pos_mode=pos_mode,
        )
        self.blocks = nn.ModuleList(
            [
                _TransformerBlock(self.hidden_dim, self.num_heads, resolved_ffn)
                for _ in range(self.num_layers)
            ]
        )
        self.decoder = Decoder(
            hidden_dim=self.hidden_dim, output_dim=output_dim, task_mode=task_mode
        )

    @classmethod
    def from_task_spec(
        cls,
        task_spec: Any,
        config: Any,
        num_layers: int = 2,
        num_heads: int = 4,
        hidden_dim: int | None = None,
        ffn_dim: int | None = None,
        dropout: float = 0.0,
    ) -> SmallTransformerBaseline:
        model_cfg = _get_field(config, "model", config)
        budget_cfg = _get_field(model_cfg, "budget", {})
        resolved_hidden = hidden_dim
        if resolved_hidden is None:
            cand_base = _get_field(budget_cfg, "baseline_hidden_dim", None)
            if cand_base is not None and int(cand_base) % int(num_heads) == 0:
                resolved_hidden = int(cand_base)
            else:
                resolved_hidden = int(_get_field(model_cfg, "hidden_dim", 48))
        return cls(
            input_kind=_get_field(task_spec, "input_kind", "tokens"),
            output_dim=int(_get_field(task_spec, "output_dim")),
            task_mode=_get_field(task_spec, "task_mode"),
            hidden_dim=int(resolved_hidden),
            num_layers=num_layers,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            vocab_size=_get_field(task_spec, "vocab_size"),
            input_dim=_get_field(task_spec, "input_dim"),
            pos_mode=_infer_pos_mode(task_spec, config),
            dropout=dropout,
        )

    def forward(self, batch: Any, **_: Any) -> ModelOutput:
        inputs, attention_mask, grid_shape = _extract_batch(batch)
        x = self.input_adapter(inputs, attention_mask=attention_mask, grid_shape=grid_shape)

        key_padding_mask: torch.Tensor | None = None
        if attention_mask is not None and x.shape[1] > 1:
            valid = attention_mask > 0.5
            # Guard against all-False rows so MHA softmax never produces NaN.
            has_valid = valid.any(dim=-1, keepdim=True)
            safe_valid = torch.where(has_valid, valid, torch.ones_like(valid))
            key_padding_mask = ~safe_valid

        for block in self.blocks:
            x = block(x, key_padding_mask=key_padding_mask)
            if attention_mask is not None:
                x = x * attention_mask.float().unsqueeze(-1)

        logits = self.decoder(x, attention_mask=attention_mask)
        steps_taken = torch.full(
            (inputs.shape[0],), self.num_layers, dtype=torch.long, device=inputs.device
        )
        return ModelOutput(
            logits=logits,
            all_step_logits=[logits],
            steps_taken=steps_taken,
            state_residuals=[],
            effective_recurrent_steps=steps_taken,
        )
