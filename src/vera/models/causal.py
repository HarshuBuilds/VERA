"""Directional and causal sequence recurrence primitives (CausalNode) for VERA V2."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

CAUSAL_MECHANISMS = (
    "causal_gated",
    "causal_gru",
    "causal_conv_scan",
    "causal_bidir",
)
VALID_DIRECTIONS = ("forward", "backward", "bidirectional")


def associative_gated_scan(
    forget_gates: Tensor,
    x_tilde: Tensor,
    previous_state: Tensor | None = None,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Vectorized O(log L) Hillis-Steele associative prefix scan for diagonal gated recurrence.

    Computes for l = 0..L-1:
        s_l = f_l * s_{l-1} + (1 - f_l) * x_tilde_l
    with s_{-1} = previous_state (or zeros if None).

    Uses zero Python loops over sequence length L (only O(log2 L) power-of-two tensor steps).
    When `mask` is provided, masked positions act as identity carry transitions (f=1, u=0)
    so `h_final` preserves the exact last valid state, while output states at masked
    positions are zeroed.
    """
    bsz, seq_len, rank = x_tilde.shape
    u = (1.0 - forget_gates) * x_tilde

    if mask is not None:
        mask_bool = mask.bool().unsqueeze(-1)
        a = torch.where(mask_bool, forget_gates, torch.ones_like(forget_gates))
        b = torch.where(mask_bool, u, torch.zeros_like(u))
    else:
        a = forget_gates
        b = u

    offset = 1
    while offset < seq_len:
        a_cur = a[:, offset:, :]
        b_cur = b[:, offset:, :]
        a_prev = a[:, :-offset, :]
        b_prev = b[:, :-offset, :]

        a_new = a_cur * a_prev
        b_new = a_cur * b_prev + b_cur

        a = torch.cat([a[:, :offset, :], a_new], dim=1)
        b = torch.cat([b[:, :offset, :], b_new], dim=1)
        offset <<= 1

    if previous_state is not None:
        s = a * previous_state.unsqueeze(1) + b
    else:
        s = b

    h_final = s[:, -1, :]
    if mask is not None:
        s = s * mask.to(dtype=s.dtype).unsqueeze(-1)
    return s, h_final


def _reverse_valid_tokens(x: Tensor, mask: Tensor | None) -> tuple[Tensor, Tensor | None]:
    """Reverse valid prefix tokens per sample without moving trailing padding."""
    if mask is None:
        return torch.flip(x, dims=[1]), None
    seq_len = x.shape[1]
    lengths = mask.long().sum(dim=1).clamp(min=0, max=seq_len)
    pos = torch.arange(seq_len, device=x.device).unsqueeze(0)
    len_col = lengths.unsqueeze(1)
    rev_idx = torch.where(pos < len_col, len_col - 1 - pos, pos)
    x_rev = x.gather(1, rev_idx.unsqueeze(-1).expand_as(x))
    return x_rev, rev_idx


def _extract_last_valid(seq: Tensor, mask: Tensor | None, fallback: Tensor) -> Tensor:
    """Gather the state at the last valid token per sample (falling back when length is 0)."""
    bsz, seq_len, dim = seq.shape
    if mask is None:
        return seq[:, -1, :]
    lengths = mask.long().sum(dim=1).clamp(min=0, max=seq_len)
    last_idx = (lengths - 1).clamp(min=0).view(bsz, 1, 1).expand(bsz, 1, dim)
    gathered = seq.gather(1, last_idx).squeeze(1)
    has_valid = (lengths > 0).unsqueeze(-1)
    return torch.where(has_valid, gathered, fallback)


def _select_rank_indices(
    in_linears: list[nn.Linear],
    out_linear: nn.Linear,
    old_rank: int,
    add_count: int,
    out_slice: slice | None = None,
) -> tuple[list[int], list[int]]:
    """Compute saliency-weighted Net2Wider source indices and slot divisors."""
    with torch.no_grad():
        in_norm = sum(lin.weight.detach().norm(dim=1) for lin in in_linears)
        out_w = out_linear.weight.detach()
        if out_slice is not None:
            out_w = out_w[:, out_slice]
        out_norm = out_w.norm(dim=0)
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
    return src_indices, slot_divisors


class CausalNode(nn.Module):
    """Lightweight directional/causal sequence recurrence unit for VERA V2.

    Supports four loop-free CPU mechanisms:
      - `causal_gated`: O(log L) associative diagonal gated scan.
      - `causal_gru`: Low-rank bottleneck + fused C++ `nn.GRU(batch_first=True)`.
      - `causal_conv_scan`: Strict left-padded dilated depthwise Conv1d stack + gated scan.
      - `causal_bidir`: Dual forward + backward `causal_gated` scans at rank r//2 concatenated.
    """

    def __init__(
        self,
        hidden_dim: int,
        rank: int = 24,
        mechanism: str = "causal_gated",
        direction: str | None = None,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")
        mech = str(mechanism).lower()
        if mech not in CAUSAL_MECHANISMS:
            raise ValueError(
                f"Unsupported mechanism {mechanism!r}; expected one of {CAUSAL_MECHANISMS}"
            )
        default_dir = "bidirectional" if mech == "causal_bidir" else "forward"
        resolved_dir = default_dir if direction is None else str(direction).lower()
        if resolved_dir not in VALID_DIRECTIONS:
            raise ValueError(
                f"Unsupported direction {direction!r}; expected one of {VALID_DIRECTIONS}"
            )

        self.hidden_dim = int(hidden_dim)
        self.rank = int(rank)
        self.mechanism = mech
        self.direction = resolved_dir

        if self.mechanism == "causal_gated":
            self.w_val = nn.Linear(self.hidden_dim, self.rank)
            self.w_gate = nn.Linear(self.hidden_dim, self.rank)
            self.w_out = nn.Linear(self.rank, self.hidden_dim)
            self.state_dim = self.rank

        elif self.mechanism == "causal_gru":
            self._gru_bidirectional = self.direction == "bidirectional"
            if self._gru_bidirectional:
                self._gru_hidden = max(1, self.rank // 2)
                self.state_dim = 2 * self._gru_hidden
            else:
                self._gru_hidden = self.rank
                self.state_dim = self.rank
            self.w_in = nn.Linear(self.hidden_dim, self.state_dim)
            self.gru = nn.GRU(
                input_size=self.state_dim,
                hidden_size=self._gru_hidden,
                num_layers=1,
                batch_first=True,
                bidirectional=self._gru_bidirectional,
            )
            self.w_out = nn.Linear(self.state_dim, self.hidden_dim)

        elif self.mechanism == "causal_conv_scan":
            self.dw_conv1 = nn.Conv1d(
                self.hidden_dim,
                self.hidden_dim,
                kernel_size=3,
                dilation=1,
                padding=0,
                groups=self.hidden_dim,
            )
            self.dw_conv2 = nn.Conv1d(
                self.hidden_dim,
                self.hidden_dim,
                kernel_size=3,
                dilation=2,
                padding=0,
                groups=self.hidden_dim,
            )
            self.w_val = nn.Linear(self.hidden_dim, self.rank)
            self.w_gate = nn.Linear(self.hidden_dim, self.rank)
            self.w_out = nn.Linear(self.rank, self.hidden_dim)
            self.state_dim = self.rank

        else:  # causal_bidir
            self._r_fwd = max(1, self.rank // 2)
            self._r_bwd = max(1, self.rank - self._r_fwd)
            self.state_dim = self._r_fwd + self._r_bwd
            self.w_val_fwd = nn.Linear(self.hidden_dim, self._r_fwd)
            self.w_gate_fwd = nn.Linear(self.hidden_dim, self._r_fwd)
            self.w_val_bwd = nn.Linear(self.hidden_dim, self._r_bwd)
            self.w_gate_bwd = nn.Linear(self.hidden_dim, self._r_bwd)
            self.w_out = nn.Linear(self.state_dim, self.hidden_dim)

    def _parse_context(
        self,
        context: dict[str, Any] | Tensor | None,
        bsz: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[Tensor | None, Tensor | None]:
        if context is None:
            return None, None
        if isinstance(context, Tensor):
            return context.to(device=device, dtype=dtype), None
        if isinstance(context, Mapping):
            mask = context.get("attention_mask", context.get("mask"))
            lengths = context.get("lengths")
            if mask is not None:
                mask_t = mask.to(device=device, dtype=dtype)
            elif lengths is not None:
                len_t = lengths.to(device=device).long().unsqueeze(1)
                pos = torch.arange(seq_len, device=device).unsqueeze(0)
                mask_t = (pos < len_t).to(dtype=dtype)
            else:
                mask_t = None

            global_ctx = context.get("global_ctx")
            if global_ctx is not None:
                g = global_ctx.to(device=device, dtype=dtype)
                if g.ndim == 2:
                    g = g.unsqueeze(1)
            else:
                g = None
            return mask_t, g
        raise TypeError(f"context must be dict, Tensor, or None, got {type(context).__name__}")

    def _project_previous_state(
        self,
        previous_state: Tensor | None,
        mask: Tensor | None,
    ) -> Tensor | None:
        if previous_state is None:
            return None
        if previous_state.ndim == 3:
            fallback = torch.zeros(
                previous_state.shape[0],
                previous_state.shape[2],
                device=previous_state.device,
                dtype=previous_state.dtype,
            )
            prev_2d = _extract_last_valid(
                previous_state,
                mask if mask is not None and mask.shape[1] == previous_state.shape[1] else None,
                fallback,
            )
        elif previous_state.ndim == 2:
            prev_2d = previous_state
        else:
            raise ValueError(
                f"previous_state must be 2D or 3D, got shape {tuple(previous_state.shape)}"
            )

        if prev_2d.shape[1] == self.state_dim:
            return prev_2d
        if prev_2d.shape[1] == self.hidden_dim:
            if self.mechanism in {"causal_gated", "causal_conv_scan"}:
                return self.w_val(prev_2d)
            if self.mechanism == "causal_gru":
                return self.w_in(prev_2d)
            return torch.cat([self.w_val_fwd(prev_2d), self.w_val_bwd(prev_2d)], dim=-1)
        raise ValueError(
            f"Incompatible previous_state width {prev_2d.shape[1]}; "
            f"expected {self.state_dim} or hidden_dim={self.hidden_dim}"
        )

    def _run_gated_directional(
        self,
        f: Tensor,
        x_tilde: Tensor,
        s_0: Tensor | None,
        mask: Tensor | None,
        direction: str,
    ) -> tuple[Tensor, Tensor]:
        if direction == "forward":
            return associative_gated_scan(f, x_tilde, previous_state=s_0, mask=mask)

        if direction == "backward":
            f_rev = torch.flip(f, dims=[1])
            x_rev = torch.flip(x_tilde, dims=[1])
            m_rev = torch.flip(mask, dims=[1]) if mask is not None else None
            s_rev, h_final = associative_gated_scan(f_rev, x_rev, previous_state=s_0, mask=m_rev)
            return torch.flip(s_rev, dims=[1]), h_final

        # bidirectional on shared-projection node
        s_fwd, h_fwd = associative_gated_scan(f, x_tilde, previous_state=s_0, mask=mask)
        f_rev = torch.flip(f, dims=[1])
        x_rev = torch.flip(x_tilde, dims=[1])
        m_rev = torch.flip(mask, dims=[1]) if mask is not None else None
        s_rev, h_bwd = associative_gated_scan(f_rev, x_rev, previous_state=s_0, mask=m_rev)
        s_bwd = torch.flip(s_rev, dims=[1])
        return 0.5 * (s_fwd + s_bwd), 0.5 * (h_fwd + h_bwd)

    def _run_gru_unidir(
        self,
        x_in: Tensor,
        s_0: Tensor | None,
        mask: Tensor | None,
        backward: bool,
    ) -> tuple[Tensor, Tensor]:
        bsz, _, rank = x_in.shape
        hx = (
            s_0.unsqueeze(0).contiguous()
            if s_0 is not None
            else torch.zeros(1, bsz, rank, device=x_in.device, dtype=x_in.dtype)
        )
        fallback = hx.squeeze(0)

        if backward:
            x_run, rev_idx = _reverse_valid_tokens(x_in, mask)
            out_run, _ = self.gru(x_run, hx)
            h_final = _extract_last_valid(out_run, mask, fallback)
            if rev_idx is not None:
                out_seq = out_run.gather(1, rev_idx.unsqueeze(-1).expand_as(out_run))
            else:
                out_seq = torch.flip(out_run, dims=[1])
        else:
            out_seq, _ = self.gru(x_in, hx)
            h_final = _extract_last_valid(out_seq, mask, fallback)

        if mask is not None:
            out_seq = out_seq * mask.unsqueeze(-1)
        return out_seq, h_final

    def _run_causal_conv_stack(self, h: Tensor, mask: Tensor | None, backward: bool) -> Tensor:
        x_seq = torch.flip(h, dims=[1]) if backward else h
        m_seq = torch.flip(mask, dims=[1]) if (backward and mask is not None) else mask

        c = x_seq.transpose(1, 2)  # (B, d, L)
        c1 = F.silu(self.dw_conv1(F.pad(c, (2, 0))))
        if m_seq is not None:
            c1 = c1 * m_seq.unsqueeze(1)
        c2 = self.dw_conv2(F.pad(c1, (4, 0)))
        if m_seq is not None:
            c2 = c2 * m_seq.unsqueeze(1)
        mixed = x_seq + c2.transpose(1, 2)
        if backward:
            mixed = torch.flip(mixed, dims=[1])
        if mask is not None:
            mixed = mixed * mask.unsqueeze(-1)
        return mixed

    def forward(
        self,
        input_state: Tensor,
        previous_state: Tensor | None = None,
        context: dict[str, Any] | Tensor | None = None,
        direction: str | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Run causal/directional sequence recurrence: (B, L, d) -> (y_seq (B, L, d), h_final)."""
        bsz, seq_len, _ = input_state.shape
        resolved_dir = self.direction if direction is None else str(direction).lower()
        if resolved_dir not in VALID_DIRECTIONS:
            raise ValueError(
                f"Unsupported direction {direction!r}; expected one of {VALID_DIRECTIONS}"
            )

        mask, global_ctx = self._parse_context(
            context, bsz, seq_len, input_state.device, input_state.dtype
        )
        mask_exp = mask.unsqueeze(-1) if mask is not None else None

        h = input_state
        if global_ctx is not None:
            h = h + global_ctx
        if mask_exp is not None:
            h = h * mask_exp

        s_0 = self._project_previous_state(previous_state, mask)

        if self.mechanism == "causal_gated":
            x_tilde = self.w_val(h)
            f_gate = torch.sigmoid(self.w_gate(h))
            s, h_final = self._run_gated_directional(f_gate, x_tilde, s_0, mask, resolved_dir)
            y_seq = self.w_out(s)

        elif self.mechanism == "causal_gru":
            x_in = F.silu(self.w_in(h))
            if mask_exp is not None:
                x_in = x_in * mask_exp

            if self._gru_bidirectional:
                s0_fwd = s_0[:, : self._gru_hidden] if s_0 is not None else None
                s0_bwd = s_0[:, self._gru_hidden :] if s_0 is not None else None
                hx = (
                    torch.stack([s0_fwd, s0_bwd], dim=0).contiguous()
                    if s0_fwd is not None and s0_bwd is not None
                    else torch.zeros(
                        2, bsz, self._gru_hidden, device=h.device, dtype=h.dtype
                    )
                )
                if mask is not None and seq_len > 1:
                    lengths = mask.long().sum(dim=1).clamp(min=1, max=seq_len).cpu()
                    packed = nn.utils.rnn.pack_padded_sequence(
                        x_in, lengths, batch_first=True, enforce_sorted=False
                    )
                    packed_out, hn = self.gru(packed, hx)
                    s_bi, _ = nn.utils.rnn.pad_packed_sequence(
                        packed_out, batch_first=True, total_length=seq_len
                    )
                    zero_rows = (mask.long().sum(dim=1) == 0).unsqueeze(-1)
                    h_cat = torch.cat([hn[0], hn[1]], dim=-1)
                    fallback = (
                        s_0
                        if s_0 is not None
                        else torch.zeros(bsz, self.state_dim, device=h.device, dtype=h.dtype)
                    )
                    h_final = torch.where(zero_rows, fallback, h_cat)
                else:
                    s_bi, hn = self.gru(x_in, hx)
                    h_final = torch.cat([hn[0], hn[1]], dim=-1)

                if resolved_dir == "forward":
                    s = torch.cat([s_bi[:, :, : self._gru_hidden], torch.zeros_like(s_bi[:, :, self._gru_hidden :])], dim=-1)
                elif resolved_dir == "backward":
                    s = torch.cat([torch.zeros_like(s_bi[:, :, : self._gru_hidden]), s_bi[:, :, self._gru_hidden :]], dim=-1)
                else:
                    s = s_bi
                if mask_exp is not None:
                    s = s * mask_exp
                y_seq = self.w_out(s)
            else:
                if resolved_dir == "forward":
                    s, h_final = self._run_gru_unidir(x_in, s_0, mask, backward=False)
                elif resolved_dir == "backward":
                    s, h_final = self._run_gru_unidir(x_in, s_0, mask, backward=True)
                else:
                    s_fwd, h_fwd = self._run_gru_unidir(x_in, s_0, mask, backward=False)
                    s_bwd, h_bwd = self._run_gru_unidir(x_in, s_0, mask, backward=True)
                    s = 0.5 * (s_fwd + s_bwd)
                    h_final = 0.5 * (h_fwd + h_bwd)
                y_seq = self.w_out(s)

        elif self.mechanism == "causal_conv_scan":
            if resolved_dir == "forward":
                mixed = self._run_causal_conv_stack(h, mask, backward=False)
                x_tilde = self.w_val(mixed)
                f_gate = torch.sigmoid(self.w_gate(mixed))
                s, h_final = self._run_gated_directional(f_gate, x_tilde, s_0, mask, "forward")
            elif resolved_dir == "backward":
                mixed = self._run_causal_conv_stack(h, mask, backward=True)
                x_tilde = self.w_val(mixed)
                f_gate = torch.sigmoid(self.w_gate(mixed))
                s, h_final = self._run_gated_directional(f_gate, x_tilde, s_0, mask, "backward")
            else:
                mix_f = self._run_causal_conv_stack(h, mask, backward=False)
                s_fwd, h_fwd = self._run_gated_directional(
                    torch.sigmoid(self.w_gate(mix_f)),
                    self.w_val(mix_f),
                    s_0,
                    mask,
                    "forward",
                )
                mix_b = self._run_causal_conv_stack(h, mask, backward=True)
                s_bwd, h_bwd = self._run_gated_directional(
                    torch.sigmoid(self.w_gate(mix_b)),
                    self.w_val(mix_b),
                    s_0,
                    mask,
                    "backward",
                )
                s = 0.5 * (s_fwd + s_bwd)
                h_final = 0.5 * (h_fwd + h_bwd)
            y_seq = self.w_out(F.silu(s))

        else:  # causal_bidir
            s0_fwd = s_0[:, : self._r_fwd] if s_0 is not None else None
            s0_bwd = s_0[:, self._r_fwd :] if s_0 is not None else None

            if resolved_dir in {"forward", "bidirectional"}:
                s_fwd, h_fwd = self._run_gated_directional(
                    torch.sigmoid(self.w_gate_fwd(h)),
                    self.w_val_fwd(h),
                    s0_fwd,
                    mask,
                    "forward",
                )
            else:
                s_fwd = torch.zeros(bsz, seq_len, self._r_fwd, device=h.device, dtype=h.dtype)
                h_fwd = (
                    s0_fwd
                    if s0_fwd is not None
                    else torch.zeros(bsz, self._r_fwd, device=h.device, dtype=h.dtype)
                )

            if resolved_dir in {"backward", "bidirectional"}:
                s_bwd, h_bwd = self._run_gated_directional(
                    torch.sigmoid(self.w_gate_bwd(h)),
                    self.w_val_bwd(h),
                    s0_bwd,
                    mask,
                    "backward",
                )
            else:
                s_bwd = torch.zeros(bsz, seq_len, self._r_bwd, device=h.device, dtype=h.dtype)
                h_bwd = (
                    s0_bwd
                    if s0_bwd is not None
                    else torch.zeros(bsz, self._r_bwd, device=h.device, dtype=h.dtype)
                )

            s = torch.cat([s_fwd, s_bwd], dim=-1)
            h_final = torch.cat([h_fwd, h_bwd], dim=-1)
            y_seq = self.w_out(s)

        if mask_exp is not None:
            y_seq = y_seq * mask_exp
        return y_seq, h_final

    def zero_init_output(self) -> None:
        """Zero out `w_out` for exact function-preserving insertion."""
        with torch.no_grad():
            self.w_out.weight.zero_()
            if self.w_out.bias is not None:
                self.w_out.bias.zero_()

    @staticmethod
    def _widen_linear_out(
        lin: nn.Linear,
        name: str,
        idx_tensor: Tensor,
        old_dim: int,
        new_dim: int,
        src_indices: list[int],
        noise_std: float,
        remap: dict[str, tuple[Tensor, list[int], list[int]]],
    ) -> None:
        old_w = lin.weight.detach().clone()
        new_w = old_w.index_select(0, idx_tensor)
        if noise_std > 0.0:
            new_w[old_dim:] = new_w[old_dim:] + torch.randn_like(new_w[old_dim:]) * noise_std
        lin.weight = nn.Parameter(new_w)
        lin.out_features = new_dim
        remap[f"{name}.weight"] = (old_w, src_indices, [1] * new_dim)

        if lin.bias is not None:
            old_b = lin.bias.detach().clone()
            new_b = old_b.index_select(0, idx_tensor)
            lin.bias = nn.Parameter(new_b)
            remap[f"{name}.bias"] = (old_b, src_indices, [1] * new_dim)

    def _widen_gru_module(
        self,
        old_h: int,
        new_h: int,
        h_idx: Tensor,
        h_div: Tensor,
        in_idx: Tensor,
        in_div: Tensor,
        noise_std: float,
    ) -> None:
        """Exact Net2Wider expansion of `nn.GRU` weights and biases."""
        device = self.w_out.weight.device
        dtype = self.w_out.weight.dtype
        gate_idx = torch.cat([h_idx, h_idx + old_h, h_idx + 2 * old_h], dim=0)
        suffixes = ["_l0", "_l0_reverse"] if self._gru_bidirectional else ["_l0"]

        for sfx in suffixes:
            w_ih_name = f"weight_ih{sfx}"
            w_hh_name = f"weight_hh{sfx}"
            b_ih_name = f"bias_ih{sfx}"
            b_hh_name = f"bias_hh{sfx}"

            old_w_ih = getattr(self.gru, w_ih_name).detach()
            new_w_ih = old_w_ih.index_select(0, gate_idx).index_select(1, in_idx) / in_div.unsqueeze(0)
            if noise_std > 0.0:
                for g in range(3):
                    sl = slice(g * new_h + old_h, (g + 1) * new_h)
                    new_w_ih[sl] = new_w_ih[sl] + torch.randn_like(new_w_ih[sl]) * noise_std
            setattr(self.gru, w_ih_name, nn.Parameter(new_w_ih.to(device=device, dtype=dtype)))

            old_w_hh = getattr(self.gru, w_hh_name).detach()
            new_w_hh = old_w_hh.index_select(0, gate_idx).index_select(1, h_idx) / h_div.unsqueeze(0)
            setattr(self.gru, w_hh_name, nn.Parameter(new_w_hh.to(device=device, dtype=dtype)))

            for b_name in (b_ih_name, b_hh_name):
                b_param = getattr(self.gru, b_name, None)
                if b_param is not None:
                    new_b = b_param.detach().index_select(0, gate_idx)
                    setattr(self.gru, b_name, nn.Parameter(new_b.to(device=device, dtype=dtype)))

        self.gru.input_size = int(in_idx.numel())
        self.gru.hidden_size = int(new_h)
        self.gru.flatten_parameters()

    def widen_rank(
        self,
        delta_r: int,
        max_rank: int,
        noise_std: float = 0.0,
    ) -> dict[str, tuple[Tensor, list[int], list[int]]]:
        """Net2Wider bottleneck expansion preserving exact output within float32 tolerance."""
        new_rank = min(self.rank + max(0, int(delta_r)), int(max_rank))
        if new_rank <= self.rank:
            return {}

        old_rank = self.rank
        add_count = new_rank - old_rank
        device = self.w_out.weight.device
        dtype = self.w_out.weight.dtype
        remap: dict[str, tuple[Tensor, list[int], list[int]]] = {}

        with torch.no_grad():
            if self.mechanism in {"causal_gated", "causal_conv_scan"}:
                src_indices, slot_divisors = _select_rank_indices(
                    [self.w_val, self.w_gate], self.w_out, old_rank, add_count
                )
                idx_t = torch.tensor(src_indices, dtype=torch.long, device=device)
                div_t = torch.tensor(slot_divisors, dtype=dtype, device=device)

                self._widen_linear_out(
                    self.w_val, "w_val", idx_t, old_rank, new_rank, src_indices, noise_std, remap
                )
                self._widen_linear_out(
                    self.w_gate, "w_gate", idx_t, old_rank, new_rank, src_indices, noise_std, remap
                )

                old_out_w = self.w_out.weight.detach().clone()
                new_out_w = old_out_w.index_select(1, idx_t) / div_t.unsqueeze(0)
                self.w_out.weight = nn.Parameter(new_out_w.to(dtype=dtype))
                self.w_out.in_features = new_rank
                remap["w_out.weight"] = (old_out_w, src_indices, slot_divisors)

            elif self.mechanism == "causal_gru":
                if self._gru_bidirectional:
                    old_h = self._gru_hidden
                    new_h = max(old_h, new_rank // 2)
                    if new_h <= old_h:
                        return {}
                    h_src, h_div_list = _select_rank_indices(
                        [self.w_in], self.w_out, old_h, new_h - old_h, out_slice=slice(0, old_h)
                    )
                    # Mirror forward & backward slot selection cleanly for concatenated state
                    src_indices = h_src + [old_h + i for i in h_src]
                    slot_divisors = h_div_list + h_div_list
                    new_state_dim = 2 * new_h
                    old_state_dim = self.state_dim
                    h_idx_t = torch.tensor(h_src, dtype=torch.long, device=device)
                    h_div_t = torch.tensor(h_div_list, dtype=dtype, device=device)
                    idx_t = torch.tensor(src_indices, dtype=torch.long, device=device)
                    div_t = torch.tensor(slot_divisors, dtype=dtype, device=device)

                    self._widen_linear_out(
                        self.w_in,
                        "w_in",
                        idx_t,
                        old_state_dim,
                        new_state_dim,
                        src_indices,
                        noise_std,
                        remap,
                    )
                    self._widen_gru_module(
                        old_h, new_h, h_idx_t, h_div_t, idx_t, div_t, noise_std
                    )
                    self._gru_hidden = new_h
                    self.state_dim = new_state_dim
                else:
                    src_indices, slot_divisors = _select_rank_indices(
                        [self.w_in], self.w_out, old_rank, add_count
                    )
                    idx_t = torch.tensor(src_indices, dtype=torch.long, device=device)
                    div_t = torch.tensor(slot_divisors, dtype=dtype, device=device)

                    self._widen_linear_out(
                        self.w_in,
                        "w_in",
                        idx_t,
                        old_rank,
                        new_rank,
                        src_indices,
                        noise_std,
                        remap,
                    )
                    self._widen_gru_module(
                        old_rank, new_rank, idx_t, div_t, idx_t, div_t, noise_std
                    )
                    self._gru_hidden = new_rank
                    self.state_dim = new_rank

                old_out_w = self.w_out.weight.detach().clone()
                new_out_w = old_out_w.index_select(1, idx_t) / div_t.unsqueeze(0)
                self.w_out.weight = nn.Parameter(new_out_w.to(dtype=dtype))
                self.w_out.in_features = self.state_dim
                remap["w_out.weight"] = (old_out_w, src_indices, slot_divisors)

            else:  # causal_bidir
                old_fwd = self._r_fwd
                old_bwd = self._r_bwd
                new_fwd = max(old_fwd, new_rank // 2)
                new_bwd = max(old_bwd, new_rank - new_fwd)
                if new_fwd + new_bwd <= old_fwd + old_bwd:
                    return {}

                if new_fwd > old_fwd:
                    fwd_src, fwd_div = _select_rank_indices(
                        [self.w_val_fwd, self.w_gate_fwd],
                        self.w_out,
                        old_fwd,
                        new_fwd - old_fwd,
                        out_slice=slice(0, old_fwd),
                    )
                else:
                    fwd_src = list(range(old_fwd))
                    fwd_div = [1] * old_fwd

                if new_bwd > old_bwd:
                    bwd_src, bwd_div = _select_rank_indices(
                        [self.w_val_bwd, self.w_gate_bwd],
                        self.w_out,
                        old_bwd,
                        new_bwd - old_bwd,
                        out_slice=slice(old_fwd, old_fwd + old_bwd),
                    )
                else:
                    bwd_src = list(range(old_bwd))
                    bwd_div = [1] * old_bwd

                fwd_idx_t = torch.tensor(fwd_src, dtype=torch.long, device=device)
                bwd_idx_t = torch.tensor(bwd_src, dtype=torch.long, device=device)

                if new_fwd > old_fwd:
                    self._widen_linear_out(
                        self.w_val_fwd,
                        "w_val_fwd",
                        fwd_idx_t,
                        old_fwd,
                        new_fwd,
                        fwd_src,
                        noise_std,
                        remap,
                    )
                    self._widen_linear_out(
                        self.w_gate_fwd,
                        "w_gate_fwd",
                        fwd_idx_t,
                        old_fwd,
                        new_fwd,
                        fwd_src,
                        noise_std,
                        remap,
                    )
                if new_bwd > old_bwd:
                    self._widen_linear_out(
                        self.w_val_bwd,
                        "w_val_bwd",
                        bwd_idx_t,
                        old_bwd,
                        new_bwd,
                        bwd_src,
                        noise_std,
                        remap,
                    )
                    self._widen_linear_out(
                        self.w_gate_bwd,
                        "w_gate_bwd",
                        bwd_idx_t,
                        old_bwd,
                        new_bwd,
                        bwd_src,
                        noise_std,
                        remap,
                    )

                src_indices = fwd_src + [old_fwd + i for i in bwd_src]
                slot_divisors = fwd_div + bwd_div
                idx_t = torch.tensor(src_indices, dtype=torch.long, device=device)
                div_t = torch.tensor(slot_divisors, dtype=dtype, device=device)

                old_out_w = self.w_out.weight.detach().clone()
                new_out_w = old_out_w.index_select(1, idx_t) / div_t.unsqueeze(0)
                self.w_out.weight = nn.Parameter(new_out_w.to(dtype=dtype))
                self.state_dim = new_fwd + new_bwd
                self.w_out.in_features = self.state_dim
                self._r_fwd = new_fwd
                self._r_bwd = new_bwd
                remap["w_out.weight"] = (old_out_w, src_indices, slot_divisors)

        self.rank = new_rank
        return remap

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def estimate_flops(self, batch_tokens: int) -> int:
        """Analytical MAC/FLOP estimate per forward call across `batch_tokens = B * L`."""
        d = self.hidden_dim
        r = self.rank
        if self.mechanism == "causal_gated":
            # 2 linear projections (d -> r) + scan (~4*r ops) + w_out (r -> d)
            per_tok = 2 * (2 * d * r + r * d) + 5 * r
        elif self.mechanism == "causal_gru":
            # w_in (d -> r_s) + GRU (3 gates * (r_s*h + h*h)) + w_out (r_s -> d)
            rs = self.state_dim
            h = self._gru_hidden
            dirs = 2 if self._gru_bidirectional else 1
            per_tok = 2 * (d * rs + rs * d) + dirs * (2 * 3 * (rs * h + h * h) + 6 * h)
        elif self.mechanism == "causal_conv_scan":
            # 2 depthwise conv1d (k=3 each) + w_val/w_gate (d -> r) + scan + w_out (r -> d)
            per_tok = 2 * (6 * d + 2 * d * r + r * d) + 6 * r
        else:  # causal_bidir
            per_tok = 2 * (2 * d * self.state_dim + self.state_dim * d) + 5 * self.state_dim
        return int(max(1, int(batch_tokens)) * per_tok)


__all__ = ["CAUSAL_MECHANISMS", "CausalNode", "VALID_DIRECTIONS", "associative_gated_scan"]
