"""Lightweight dev-only LearnedEvolutionController (~1k params) for VERA V2."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

CONTROLLER_ACTIONS: tuple[str, ...] = (
    "add_node",
    "widen_node",
    "rewire_edge",
    "add_edge",
    "prune_node",
    "prune_edge",
    "keep",
)

CANONICAL_NODE_TYPES: tuple[str, ...] = (
    "low_rank_ffn",
    "glu_mlp",
    "token_conv_mix",
    "global_ctx_mix",
    "causal_gated",
    "causal_gru",
    "causal_conv_scan",
    "causal_bidir",
)

TELEMETRY_FEATURES: tuple[str, ...] = (
    "train_loss",
    "evo_val_loss",
    "loss_slope",
    "plateau_duration",
    "node_count_ratio",
    "param_ratio",
    "compute_cost",
    "min_utility",
    "grad_norm_ratio",
    "prev_accept_rate",
    "prev_rollback_rate",
    "generalization_gap",
)

FORBIDDEN_TEST_SPLITS: frozenset[str] = frozenset({"test", "final_test", "ood_test"})


def _assert_dev_split(split: str | None) -> None:
    if split is None:
        return
    norm = str(split).strip().lower()
    if norm in FORBIDDEN_TEST_SPLITS:
        raise ValueError(
            f"LearnedEvolutionController is strictly dev-only and cannot access split={split!r}."
        )


def _sanitize_feature(val: float, clamp_abs: float = 10.0) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        return 0.0
    return max(-clamp_abs, min(clamp_abs, fval))


@dataclass
class TelemetryState:
    """12-dimensional dev/training telemetry state for LearnedEvolutionController."""

    train_loss: float = 0.0
    evo_val_loss: float = 0.0
    loss_slope: float = 0.0
    plateau_duration: float = 0.0
    node_count_ratio: float = 0.4
    param_ratio: float = 0.25
    compute_cost: float = 0.5
    min_utility: float = 0.5
    grad_norm_ratio: float = 0.2
    prev_accept_rate: float = 0.0
    prev_rollback_rate: float = 0.0
    generalization_gap: float = 0.0

    def to_list(self) -> list[float]:
        """Return sanitized 12-element feature vector in canonical TELEMETRY_FEATURES order."""
        return [
            _sanitize_feature(self.train_loss),
            _sanitize_feature(self.evo_val_loss),
            _sanitize_feature(self.loss_slope),
            _sanitize_feature(self.plateau_duration),
            _sanitize_feature(self.node_count_ratio),
            _sanitize_feature(self.param_ratio),
            _sanitize_feature(self.compute_cost),
            _sanitize_feature(self.min_utility),
            _sanitize_feature(self.grad_norm_ratio),
            _sanitize_feature(self.prev_accept_rate),
            _sanitize_feature(self.prev_rollback_rate),
            _sanitize_feature(self.generalization_gap),
        ]

    def to_tensor(self, device: str | torch.device = "cpu") -> Tensor:
        """Convert telemetry features to a (12,) float32 tensor with soft squashing."""
        raw = torch.tensor(self.to_list(), dtype=torch.float32, device=device)
        return torch.tanh(raw / 2.0)

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_input(
        cls, state: TelemetryState | Mapping[str, float] | Sequence[float] | Tensor
    ) -> TelemetryState:
        if isinstance(state, TelemetryState):
            return state
        if isinstance(state, Mapping):
            return cls(**{k: float(state[k]) for k in TELEMETRY_FEATURES if k in state})
        if isinstance(state, Tensor):
            vals = state.detach().flatten().tolist()
        else:
            vals = [float(x) for x in state]
        if len(vals) != len(TELEMETRY_FEATURES):
            raise ValueError(
                f"Expected {len(TELEMETRY_FEATURES)} telemetry features, got {len(vals)}."
            )
        return cls(**dict(zip(TELEMETRY_FEATURES, vals)))


class _PolicyValueNet(nn.Module):
    """~1k-parameter 2-layer MLP policy + value + node-type head."""

    def __init__(
        self,
        state_dim: int = 12,
        hidden_dim: int = 24,
        mid_dim: int = 16,
        num_actions: int = len(CONTROLLER_ACTIONS),
        num_node_types: int = len(CANONICAL_NODE_TYPES),
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, mid_dim)
        self.action_head = nn.Linear(mid_dim, num_actions)
        self.node_type_head = nn.Linear(mid_dim, num_node_types)
        self.value_head = nn.Linear(mid_dim, 1)
        self._init_weights(generator)

    def _init_weights(self, generator: torch.Generator | None) -> None:
        with torch.no_grad():
            for mod in (self.fc1, self.fc2, self.action_head, self.node_type_head, self.value_head):
                nn.init.xavier_uniform_(mod.weight, generator=generator)
                if mod.bias is not None:
                    mod.bias.zero_()

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        h = F.silu(self.fc1(x))
        h = F.silu(self.fc2(h))
        action_logits = self.action_head(h)
        node_logits = self.node_type_head(h)
        value = self.value_head(h).squeeze(-1)
        return action_logits, node_logits, value


class LearnedEvolutionController:
    """Dev-only contextual bandit / 2-layer policy net (~1k params) for structural decisions."""

    def __init__(
        self,
        seed: int = 42,
        lr: float = 0.02,
        ucb_coeff: float = 0.25,
        entropy_coef: float = 0.02,
        temperature: float = 1.0,
        rollback_penalty: float = 0.25,
        deterministic: bool = True,
        device: str | torch.device = "cpu",
    ) -> None:
        self.seed = int(seed)
        self.lr = float(lr)
        self.ucb_coeff = float(ucb_coeff)
        self.entropy_coef = float(entropy_coef)
        self.temperature = max(1e-3, float(temperature))
        self.rollback_penalty = abs(float(rollback_penalty))
        self.deterministic = bool(deterministic)
        self.device = torch.device(device)

        self._rng = torch.Generator(device="cpu").manual_seed(self.seed)
        self.net = _PolicyValueNet(generator=self._rng).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)

        self.action_counts: dict[str, int] = {a: 0 for a in CONTROLLER_ACTIONS}
        self.action_reward_sums: dict[str, float] = {a: 0.0 for a in CONTROLLER_ACTIONS}
        self.total_decisions: int = 0
        self.update_count: int = 0
        self.reward_history: list[float] = []
        self.decision_log: list[dict[str, Any]] = []

    def param_count(self) -> int:
        """Return trainable parameter count of the controller policy network (~1k)."""
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)

    @staticmethod
    def _coerce_state_tensor(
        state: TelemetryState | Mapping[str, float] | Sequence[float] | Tensor,
        device: torch.device,
    ) -> Tensor:
        if isinstance(state, Tensor):
            flat = state.detach().to(device=device, dtype=torch.float32).flatten()
            if flat.numel() != len(TELEMETRY_FEATURES):
                raise ValueError(
                    f"Expected {len(TELEMETRY_FEATURES)} telemetry features, got {flat.numel()}."
                )
            flat = torch.where(torch.isfinite(flat), flat, torch.zeros_like(flat))
            return torch.tanh(flat.clamp(-10.0, 10.0) / 2.0)
        return TelemetryState.from_input(state).to_tensor(device=device)

    def _mask_action_logits(
        self, logits: Tensor, valid_actions: Sequence[str] | set[str] | None
    ) -> Tensor:
        if valid_actions is None:
            return logits
        valid_set = set(valid_actions)
        if not valid_set:
            valid_set = {"keep"}
        mask = torch.tensor(
            [a in valid_set for a in CONTROLLER_ACTIONS],
            dtype=torch.bool,
            device=logits.device,
        )
        if not mask.any():
            mask[CONTROLLER_ACTIONS.index("keep")] = True
        return logits.masked_fill(~mask.unsqueeze(0), -1e9)

    def _mask_node_type_logits(
        self, logits: Tensor, allowed_node_types: Sequence[str] | None
    ) -> Tensor:
        if not allowed_node_types:
            return logits
        allowed_set = {str(nt).lower() for nt in allowed_node_types}
        mask = torch.tensor(
            [nt in allowed_set for nt in CANONICAL_NODE_TYPES],
            dtype=torch.bool,
            device=logits.device,
        )
        if not mask.any():
            return logits
        return logits.masked_fill(~mask.unsqueeze(0), -1e9)

    def _ucb_bonus_tensor(self, device: torch.device) -> Tensor:
        log_n = math.log(float(self.total_decisions + 2))
        bonuses = [
            self.ucb_coeff * math.sqrt(log_n / float(self.action_counts[a] + 1))
            for a in CONTROLLER_ACTIONS
        ]
        return torch.tensor(bonuses, dtype=torch.float32, device=device).unsqueeze(0)

    def rank_actions(
        self,
        state: TelemetryState | Mapping[str, float] | Sequence[float] | Tensor,
        valid_actions: Sequence[str] | set[str] | None = None,
        allowed_node_types: Sequence[str] | None = None,
        split: str | None = "evo_val",
    ) -> list[tuple[str, str | None, float]]:
        """Score and rank all valid actions (with chosen node_type for `add_node`)."""
        _assert_dev_split(split)
        x = self._coerce_state_tensor(state, self.device)
        self.net.eval()
        with torch.no_grad():
            a_logits, n_logits, _ = self.net(x)
            ucb_scores = (a_logits / self.temperature) + self._ucb_bonus_tensor(self.device)
            masked_a = self._mask_action_logits(ucb_scores, valid_actions).squeeze(0)
            masked_n = self._mask_node_type_logits(n_logits, allowed_node_types).squeeze(0)
            best_nt_idx = int(torch.argmax(masked_n).item())
            best_nt = CANONICAL_NODE_TYPES[best_nt_idx]
            if allowed_node_types and best_nt not in {str(t).lower() for t in allowed_node_types}:
                best_nt = str(allowed_node_types[0]).lower()

        valid_set = set(valid_actions) if valid_actions is not None else set(CONTROLLER_ACTIONS)
        if not valid_set:
            valid_set = {"keep"}

        ranked: list[tuple[str, str | None, float]] = []
        for idx, act in enumerate(CONTROLLER_ACTIONS):
            if act not in valid_set:
                continue
            nt = best_nt if act == "add_node" else None
            ranked.append((act, nt, float(masked_a[idx].item())))
        ranked.sort(key=lambda item: (-item[2], CONTROLLER_ACTIONS.index(item[0])))
        return ranked

    def select_action(
        self,
        state: TelemetryState | Mapping[str, float] | Sequence[float] | Tensor,
        valid_actions: Sequence[str] | set[str] | None = None,
        allowed_node_types: Sequence[str] | None = None,
        split: str | None = "evo_val",
        deterministic: bool | None = None,
    ) -> tuple[str, str | None, dict[str, Any]]:
        """Select a structural operator and optional node type from dev telemetry."""
        _assert_dev_split(split)
        use_det = self.deterministic if deterministic is None else bool(deterministic)
        x = self._coerce_state_tensor(state, self.device)

        self.net.eval()
        with torch.no_grad():
            a_logits, n_logits, value = self.net(x)
            ucb_logits = (a_logits / self.temperature) + self._ucb_bonus_tensor(self.device)
            masked_a = self._mask_action_logits(ucb_logits, valid_actions)
            masked_n = self._mask_node_type_logits(n_logits, allowed_node_types)

            a_probs = F.softmax(masked_a, dim=-1).squeeze(0)
            n_probs = F.softmax(masked_n, dim=-1).squeeze(0)

            if use_det:
                act_idx = int(torch.argmax(masked_a, dim=-1).item())
                nt_idx = int(torch.argmax(masked_n, dim=-1).item())
            else:
                act_idx = int(torch.multinomial(a_probs.cpu(), 1, generator=self._rng).item())
                nt_idx = int(torch.multinomial(n_probs.cpu(), 1, generator=self._rng).item())

        action = CONTROLLER_ACTIONS[act_idx]
        node_type: str | None = CANONICAL_NODE_TYPES[nt_idx] if action == "add_node" else None
        if action == "add_node" and allowed_node_types:
            allowed_lower = [str(t).lower() for t in allowed_node_types]
            if node_type not in allowed_lower:
                node_type = allowed_lower[0]

        info = {
            "action": action,
            "node_type": node_type,
            "action_prob": float(a_probs[act_idx].item()),
            "value_estimate": float(value.item()),
            "ucb_bonus": float(self._ucb_bonus_tensor(self.device)[0, act_idx].item()),
        }
        return action, node_type, info

    def observe_outcome(
        self,
        action: str,
        state: TelemetryState | Mapping[str, float] | Sequence[float] | Tensor,
        score_before: float,
        score_after: float,
        accepted: bool,
        node_type: str | None = None,
        valid_actions: Sequence[str] | set[str] | None = None,
        allowed_node_types: Sequence[str] | None = None,
        split: str | None = "evo_val",
    ) -> float:
        """Update policy & UCB stats online from dev reward -(score_after - score_before)."""
        _assert_dev_split(split)
        if action not in self.action_counts:
            raise ValueError(f"Unknown controller action: {action!r}")

        sb = float(score_before)
        sa = float(score_after)
        if math.isfinite(sb) and math.isfinite(sa):
            raw_reward = -(sa - sb)
        else:
            raw_reward = -self.rollback_penalty
        if not accepted and action != "keep" and raw_reward >= 0.0:
            raw_reward = -self.rollback_penalty
        reward = max(-5.0, min(5.0, float(raw_reward)))

        self.action_counts[action] += 1
        self.action_reward_sums[action] += reward
        self.total_decisions += 1

        x = self._coerce_state_tensor(state, self.device)
        self.net.train()
        self.optimizer.zero_grad(set_to_none=True)
        a_logits, n_logits, value_pred = self.net(x)
        masked_a = self._mask_action_logits(a_logits / self.temperature, valid_actions)
        log_probs_a = F.log_softmax(masked_a, dim=-1)
        probs_a = log_probs_a.exp()

        act_idx = CONTROLLER_ACTIONS.index(action)
        reward_t = torch.tensor([reward], dtype=torch.float32, device=self.device)
        advantage = (reward_t - value_pred.detach()).squeeze(0)

        policy_loss = -(log_probs_a[0, act_idx] * advantage)
        if action == "add_node" and node_type is not None:
            nt_norm = str(node_type).lower()
            if nt_norm in CANONICAL_NODE_TYPES:
                nt_idx = CANONICAL_NODE_TYPES.index(nt_norm)
                masked_n = self._mask_node_type_logits(n_logits, allowed_node_types)
                log_probs_n = F.log_softmax(masked_n, dim=-1)
                policy_loss = policy_loss - (log_probs_n[0, nt_idx] * advantage)

        # Compute entropy only over valid (unmasked) actions.
        valid_mask = masked_a > -1e8
        entropy = -(probs_a[valid_mask] * log_probs_a[valid_mask]).sum()
        value_loss = 0.5 * (value_pred - reward_t).pow(2).mean()
        total_loss = policy_loss + 0.5 * value_loss - self.entropy_coef * entropy

        if torch.isfinite(total_loss):
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)
            self.optimizer.step()

        self.update_count += 1
        self.reward_history.append(reward)
        self.decision_log.append(
            {
                "step": self.update_count,
                "action": action,
                "node_type": node_type,
                "accepted": bool(accepted),
                "reward": reward,
                "score_before": sb if math.isfinite(sb) else None,
                "score_after": sa if math.isfinite(sa) else None,
            }
        )
        return reward

    def state_dict(self) -> dict[str, Any]:
        """Serialize policy weights, optimizer, UCB counts, and RNG state."""
        return {
            "seed": self.seed,
            "net": {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()},
            "optimizer": self.optimizer.state_dict(),
            "action_counts": dict(self.action_counts),
            "action_reward_sums": dict(self.action_reward_sums),
            "total_decisions": int(self.total_decisions),
            "update_count": int(self.update_count),
            "reward_history": list(self.reward_history),
            "rng_state": self._rng.get_state(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore policy weights, optimizer, UCB counts, and RNG state."""
        self.net.load_state_dict(state["net"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.action_counts = {str(k): int(v) for k, v in state["action_counts"].items()}
        self.action_reward_sums = {
            str(k): float(v) for k, v in state["action_reward_sums"].items()
        }
        self.total_decisions = int(state["total_decisions"])
        self.update_count = int(state["update_count"])
        self.reward_history = [float(r) for r in state.get("reward_history", [])]
        if "rng_state" in state:
            self._rng.set_state(state["rng_state"])


__all__ = [
    "CANONICAL_NODE_TYPES",
    "CONTROLLER_ACTIONS",
    "FORBIDDEN_TEST_SPLITS",
    "LearnedEvolutionController",
    "TELEMETRY_FEATURES",
    "TelemetryState",
]
