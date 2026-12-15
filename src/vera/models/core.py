"""Core shared-weight recursive components for VERA (Component 1).

Implements RMSNorm, 1D/2D sinusoidal positional encodings, unified InputAdapter,
Encoder (producing persistent input injection u and initial state h_0), Decoder
(supporting token/grid-cell and masked attention-pooled outputs),
StaticResidualBlock (Phase 1 baseline transition block), and RecursiveCore.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


def _normalize_task_mode(task_mode: Any) -> str:
    """Normalize TaskMode enum or string to canonical lowercase string."""
    if hasattr(task_mode, "value"):
        return str(task_mode.value).lower()
    return str(task_mode).lower()


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization for CPU-efficient state stabilization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize along the last dimension without mean subtraction."""
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SinusoidalPositionalEncoding(nn.Module):
    """Non-parametric 1D or 2D sinusoidal positional encoding for OOD length generalization."""

    def __init__(
        self,
        dim: int,
        max_len: int = 512,
        mode: Literal["1d", "2d", "none"] = "1d",
    ) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"Positional encoding requires even dim, got {dim}")
        self.dim = dim
        self.max_len = max_len
        self.mode = mode

        if mode == "1d":
            pe = self._build_1d(max_len, dim)
            self.register_buffer("pe_1d", pe, persistent=False)
        elif mode == "2d":
            if dim % 4 != 0:
                raise ValueError(f"2D positional encoding requires dim divisible by 4, got {dim}")
            self.register_buffer("pe_1d", self._build_1d(max_len, dim // 2), persistent=False)
        elif mode != "none":
            raise ValueError(f"Unsupported positional encoding mode: {mode}")

    @staticmethod
    def _build_1d(length: int, dim: int, device: torch.device | None = None) -> torch.Tensor:
        position = torch.arange(length, dtype=torch.float32, device=device).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2, dtype=torch.float32, device=device)
            * (-math.log(10000.0) / dim)
        )
        pe = torch.zeros(length, dim, dtype=torch.float32, device=device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe

    def forward(
        self,
        seq_len: int,
        device: torch.device,
        grid_shape: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Return positional tensor of shape (1, L, dim)."""
        if self.mode == "none":
            return torch.zeros(1, seq_len, self.dim, dtype=torch.float32, device=device)

        if self.mode == "2d":
            if grid_shape is None:
                side = int(math.isqrt(seq_len))
                if side * side != seq_len:
                    raise ValueError(
                        f"2D positional encoding requires grid_shape or square seq_len, got {seq_len}"
                    )
                height, width = side, side
            else:
                height, width = grid_shape
                if height * width != seq_len:
                    raise ValueError(
                        f"grid_shape {grid_shape} does not match seq_len={seq_len}"
                    )

            half_dim = self.dim // 2
            max_side = max(height, width)
            if max_side > self.pe_1d.shape[0]:
                pe_table = self._build_1d(max_side, half_dim, device=device)
            else:
                pe_table = self.pe_1d.to(device=device)

            row_pe = pe_table[:height].unsqueeze(1).expand(height, width, half_dim)
            col_pe = pe_table[:width].unsqueeze(0).expand(height, width, half_dim)
            pe_2d = torch.cat([row_pe, col_pe], dim=-1).reshape(1, seq_len, self.dim)
            return pe_2d

        if seq_len > self.pe_1d.shape[0]:
            pe_table = self._build_1d(seq_len, self.dim, device=device)
        else:
            pe_table = self.pe_1d[:seq_len].to(device=device)
        return pe_table.unsqueeze(0)


class InputAdapter(nn.Module):
    """Maps discrete token IDs (B, L) or continuous features (B, L, D_raw) to (B, L, d)."""

    def __init__(
        self,
        input_kind: Literal["tokens", "continuous"],
        hidden_dim: int,
        vocab_size: int | None = None,
        input_dim: int | None = None,
        pos_mode: Literal["1d", "2d", "none"] = "1d",
        max_len: int = 512,
    ) -> None:
        super().__init__()
        self.input_kind = input_kind
        self.hidden_dim = hidden_dim
        self.pos_mode = pos_mode

        if input_kind == "tokens":
            if vocab_size is None or vocab_size <= 0:
                raise ValueError("vocab_size must be positive when input_kind='tokens'")
            self.embed = nn.Embedding(vocab_size, hidden_dim)
            self.proj = None
        elif input_kind == "continuous":
            if input_dim is None or input_dim <= 0:
                raise ValueError("input_dim must be positive when input_kind='continuous'")
            self.embed = None
            self.proj = nn.Linear(input_dim, hidden_dim)
        else:
            raise ValueError(f"Unsupported input_kind: {input_kind}")

        self.pos_enc = SinusoidalPositionalEncoding(hidden_dim, max_len=max_len, mode=pos_mode)

    def forward(
        self,
        inputs: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        grid_shape: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Encode raw inputs and positional information into (B, L, hidden_dim)."""
        if self.input_kind == "tokens":
            if inputs.ndim != 2:
                raise ValueError(f"Expected token inputs of shape (B, L), got {tuple(inputs.shape)}")
            x = self.embed(inputs.long()) * math.sqrt(self.hidden_dim)
        else:
            if inputs.ndim == 2:
                inputs = inputs.unsqueeze(1)
            if inputs.ndim != 3:
                raise ValueError(
                    f"Expected continuous inputs of shape (B, L, D) or (B, D), got {tuple(inputs.shape)}"
                )
            x = self.proj(inputs.float())

        seq_len = x.shape[1]
        pos = self.pos_enc(seq_len, device=x.device, grid_shape=grid_shape)
        out = x + pos

        if attention_mask is not None:
            out = out * attention_mask.float().unsqueeze(-1)
        return out


class Encoder(nn.Module):
    """Computes persistent input injection u and initial recursive state h_0."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.inj_proj = nn.Linear(hidden_dim, hidden_dim)
        self.inj_norm = RMSNorm(hidden_dim)
        self.init_proj = nn.Linear(hidden_dim, hidden_dim)
        self.init_norm = RMSNorm(hidden_dim)

    def forward(
        self, e_in: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (u, h_0), each of shape (B, L, hidden_dim)."""
        u = self.inj_norm(self.inj_proj(e_in))
        h_0 = self.init_norm(F.silu(self.init_proj(e_in)))
        if attention_mask is not None:
            mask_exp = attention_mask.float().unsqueeze(-1)
            u = u * mask_exp
            h_0 = h_0 * mask_exp
        return u, h_0


class Decoder(nn.Module):
    """Decodes latent state h_t (B, L, d) into per-token or pooled predictions."""

    def __init__(self, hidden_dim: int, output_dim: int, task_mode: Any) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.task_mode = _normalize_task_mode(task_mode)
        if self.task_mode not in {"seq2seq", "seq_cls", "tabular", "grid2grid"}:
            raise ValueError(f"Unsupported task_mode: {task_mode}")

        self.norm = RMSNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, output_dim)

        if self.task_mode in {"seq_cls", "tabular"}:
            self.pool_query = nn.Linear(hidden_dim, 1)
        else:
            self.pool_query = None

    def forward(
        self, h_t: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Map (B, L, d) -> (B, L, C) for token/grid tasks or (B, C) for pooled tasks."""
        if self.task_mode in {"seq2seq", "grid2grid"}:
            return self.head(self.norm(h_t))

        # Masked attention pooling over sequence length L.
        if h_t.shape[1] == 1:
            pooled = h_t.squeeze(1)
        else:
            scores = self.pool_query(h_t).squeeze(-1)  # (B, L)
            if attention_mask is not None:
                valid = attention_mask.bool()
                # Guard against an all-masked row so softmax never produces NaN.
                has_valid = valid.any(dim=-1, keepdim=True)
                safe_valid = torch.where(has_valid, valid, torch.ones_like(valid))
                scores = scores.masked_fill(~safe_valid, -1e9)
            weights = F.softmax(scores, dim=-1).unsqueeze(-1)  # (B, L, 1)
            pooled = (h_t * weights).sum(dim=1)  # (B, d)
        return self.head(self.norm(pooled))


class StaticResidualBlock(nn.Module):
    """Phase 1 fixed transition block combining local conv, global context, and FFN."""

    def __init__(self, hidden_dim: int, expansion: int = 2) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        inner_dim = hidden_dim * expansion

        # Multi-scale local sequence mixing (depthwise + pointwise, strictly O(L)).
        self.conv_norm = RMSNorm(hidden_dim)
        self.dw_conv1 = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim
        )
        self.dw_conv2 = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size=3, padding=2, dilation=2, groups=hidden_dim
        )
        self.conv_pw = nn.Linear(hidden_dim, hidden_dim)

        # Global sequence context modulation (O(L) long-range communication).
        self.ctx_norm = RMSNorm(hidden_dim)
        self.ctx_scale = nn.Linear(hidden_dim, hidden_dim)
        self.ctx_proj = nn.Linear(hidden_dim, hidden_dim)

        # Pointwise nonlinear feature transform.
        self.ffn_norm = RMSNorm(hidden_dim)
        self.ffn_in = nn.Linear(hidden_dim, inner_dim)
        self.ffn_out = nn.Linear(inner_dim, hidden_dim)

    def forward(self, s_t: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Transform (B, L, d) -> (B, L, d) with mask-aware sequence mixing."""
        mask_exp = mask.float().unsqueeze(-1) if mask is not None else None

        # 1. Local multi-scale depthwise conv residual.
        c_in = self.conv_norm(s_t)
        if mask_exp is not None:
            c_in = c_in * mask_exp
        c_seq = c_in.transpose(1, 2)  # (B, d, L)
        c_mix = self.dw_conv1(c_seq) + self.dw_conv2(c_seq)
        c_out = self.conv_pw(F.silu(c_mix.transpose(1, 2)))
        if mask_exp is not None:
            c_out = c_out * mask_exp
        x = s_t + c_out

        # 2. Masked global context FiLM residual.
        g_in = self.ctx_norm(x)
        if mask_exp is not None:
            denom = mask_exp.sum(dim=1, keepdim=True).clamp(min=1.0)
            g_mean = (g_in * mask_exp).sum(dim=1, keepdim=True) / denom
        else:
            g_mean = g_in.mean(dim=1, keepdim=True)
        g_mod = g_in * torch.sigmoid(self.ctx_scale(g_mean))
        g_out = self.ctx_proj(g_mod)
        if mask_exp is not None:
            g_out = g_out * mask_exp
        x = x + g_out

        # 3. Pointwise FFN delta.
        f_out = self.ffn_out(F.silu(self.ffn_in(self.ffn_norm(x))))
        if mask_exp is not None:
            f_out = f_out * mask_exp
        return x - s_t + f_out


class RecursiveCore(nn.Module):
    """Shared-weight recursive transition core: h_{t+1} = Core_theta(u, h_t, G)."""

    def __init__(
        self,
        hidden_dim: int,
        graph_module: nn.Module,
        damping: float = 0.5,
        max_step_embed: int = 64,
        decouple_step_embed: bool = True,
    ) -> None:
        super().__init__()
        if not (0.0 < damping <= 1.0):
            raise ValueError(f"damping must be in (0, 1], got {damping}")
        self.hidden_dim = hidden_dim
        self.graph = graph_module
        self.damping = damping
        self.max_step_embed = max_step_embed
        self.decouple_step_embed = bool(decouple_step_embed)

        self.step_norm = RMSNorm(hidden_dim)
        self.gate_proj = nn.Linear(2 * hidden_dim, hidden_dim)
        self.out_norm = RMSNorm(hidden_dim)

        if self.decouple_step_embed:
            self.step_gate_proj: nn.Linear | None = nn.Linear(2 * hidden_dim, hidden_dim)
            self.step_proj: nn.Linear | None = nn.Linear(hidden_dim, hidden_dim, bias=False)
            with torch.no_grad():
                self.step_gate_proj.bias.fill_(-2.0)
                nn.init.normal_(self.step_proj.weight, std=0.1 / math.sqrt(max(1, hidden_dim)))
        else:
            self.step_gate_proj = None
            self.step_proj = None

        step_pe = SinusoidalPositionalEncoding._build_1d(max_step_embed, hidden_dim)
        self.register_buffer("step_pe", step_pe, persistent=False)

    def _get_step_embedding(self, t: int, device: torch.device) -> torch.Tensor:
        if t < self.step_pe.shape[0]:
            emb = self.step_pe[t].to(device=device)
        else:
            # Compute sinusoidal embedding on the fly for OOD recursion depths.
            div_term = torch.exp(
                torch.arange(0, self.hidden_dim, 2, dtype=torch.float32, device=device)
                * (-math.log(10000.0) / self.hidden_dim)
            )
            emb = torch.zeros(self.hidden_dim, dtype=torch.float32, device=device)
            emb[0::2] = torch.sin(t * div_term)
            emb[1::2] = torch.cos(t * div_term[: emb[1::2].shape[0]])
        return emb.view(1, 1, self.hidden_dim)

    def step_with_intrinsic(
        self,
        h_t: torch.Tensor,
        u: torch.Tensor,
        attention_mask: torch.Tensor | None,
        t: int,
        carry_states: dict[str, torch.Tensor] | None = None,
        **graph_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute one shared-weight recursive step returning ``(h_next, intrinsic_delta)``."""
        e_step = self._get_step_embedding(t, h_t.device).to(dtype=h_t.dtype)
        if (
            self.decouple_step_embed
            and self.step_gate_proj is not None
            and self.step_proj is not None
        ):
            s_t_base = self.step_norm(h_t + u)
            step_gate = torch.sigmoid(
                self.step_gate_proj(torch.cat([h_t, e_step.expand_as(h_t)], dim=-1))
            )
            s_t = s_t_base + step_gate * self.step_proj(e_step)
        else:
            s_t = self.step_norm(h_t + u + e_step)

        if carry_states is not None and getattr(self.graph, "has_causal_nodes", lambda: False)():
            delta_h = self.graph(
                s_t, attention_mask, carry_states=carry_states, **graph_kwargs
            )
        else:
            delta_h = self.graph(s_t, attention_mask, **graph_kwargs)

        gate = torch.sigmoid(self.gate_proj(torch.cat([h_t, u], dim=-1)))
        h_tilde = h_t + self.damping * (gate * delta_h)
        h_next = self.out_norm(h_tilde)

        if attention_mask is not None:
            h_next = h_next * attention_mask.float().unsqueeze(-1)
        intrinsic_delta = h_next - h_t
        return h_next, intrinsic_delta

    def step(
        self,
        h_t: torch.Tensor,
        u: torch.Tensor,
        attention_mask: torch.Tensor | None,
        t: int,
        carry_states: dict[str, torch.Tensor] | None = None,
        **graph_kwargs: Any,
    ) -> torch.Tensor:
        """Execute one shared-weight recursive refinement step."""
        h_next, _ = self.step_with_intrinsic(
            h_t,
            u,
            attention_mask,
            t,
            carry_states=carry_states,
            **graph_kwargs,
        )
        return h_next

    def forward(
        self,
        h_0: torch.Tensor,
        u: torch.Tensor,
        attention_mask: torch.Tensor | None,
        num_steps: int,
        carry_states: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Unroll `num_steps` steps, returning final state, all states, and step residuals."""
        h_t = h_0
        states: list[torch.Tensor] = []
        residuals: list[torch.Tensor] = []
        mask_exp = attention_mask.float().unsqueeze(-1) if attention_mask is not None else None
        if carry_states is None and getattr(self.graph, "has_causal_nodes", lambda: False)():
            carry_states = {}

        for t in range(num_steps):
            h_next, intrinsic_delta = self.step_with_intrinsic(
                h_t, u, attention_mask, t, carry_states=carry_states
            )
            if mask_exp is not None:
                diff = (intrinsic_delta * mask_exp).flatten(start_dim=1).norm(dim=-1)
                base = (h_t * mask_exp).flatten(start_dim=1).norm(dim=-1) + 1e-6
            else:
                diff = intrinsic_delta.flatten(start_dim=1).norm(dim=-1)
                base = h_t.flatten(start_dim=1).norm(dim=-1) + 1e-6
            residuals.append(diff / base)
            states.append(h_next)
            h_t = h_next

        return h_t, states, residuals
