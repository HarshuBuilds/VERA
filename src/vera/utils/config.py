"""Typed configuration dataclasses, YAML loading, and validation for VERA."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import torch
import yaml


def _check_unknown_keys(
    raw: dict[str, Any], allowed: set[str], section: str
) -> None:
    unknown = set(raw.keys()) - allowed
    if unknown:
        keys = ", ".join(sorted(unknown))
        raise ValueError(f"Unknown config key(s) in '{section}': {keys}")


def _build_dataclass(cls: type[Any], raw: dict[str, Any] | None, section: str) -> Any:
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise ValueError(f"Config section '{section}' must be a mapping.")
    allowed = {f.name for f in fields(cls)}
    _check_unknown_keys(raw, allowed, section)
    return cls(**raw)


@dataclass
class ProjectConfig:
    """Top-level project metadata and seed."""

    name: str = "vera"
    profile: str = "cpu_small"
    seed: int = 42


@dataclass
class RuntimeConfig:
    """CPU-only runtime and threading configuration."""

    device: str = "cpu"
    dtype: str = "float32"
    num_threads: int = 4
    interop_threads: int = 1
    num_workers: int = 0

    @property
    def torch_dtype(self) -> torch.dtype:
        mapping = {"float32": torch.float32, "float64": torch.float64}
        if self.dtype not in mapping:
            raise ValueError(f"Unsupported runtime dtype: {self.dtype}")
        return mapping[self.dtype]


@dataclass
class GraphConfig:
    """Modular computational graph topology constraints."""

    init_nodes: int = 4
    min_nodes: int = 3
    max_nodes: int = 10
    default_rank: int = 24
    max_rank: int = 48
    init_node_types: list[str] = field(
        default_factory=lambda: [
            "low_rank_ffn",
            "token_conv_mix",
            "global_ctx_mix",
            "glu_mlp",
        ]
    )
    allowed_node_types: list[str] = field(
        default_factory=lambda: [
            "low_rank_ffn",
            "glu_mlp",
            "token_conv_mix",
            "global_ctx_mix",
        ]
    )


@dataclass
class BudgetConfig:
    """Parameter budget constraints for CPU-first execution."""

    min_active_params: int = 10000
    target_active_params: int = 60000
    max_params: int = 100000
    baseline_hidden_dim: int | None = None


@dataclass
class ModelConfig:
    """Recursive core, graph, and parameter budget configuration."""

    hidden_dim: int = 48
    damping: float = 0.5
    max_step_embed: int = 64
    pos_encoding: str = "sinusoidal"
    resnet_expansion: int | None = None
    graph: GraphConfig = field(default_factory=GraphConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)


@dataclass
class ComputationConfig:
    """Adaptive recursive computation and halting configuration."""

    halting_mode: str = "hybrid"
    t_min: int = 2
    t_max: int = 6
    ood_t_max: int = 16
    eps_state: float = 0.02
    eps_out: float = 0.01
    patience: int = 2
    ponder_prior_lambda: float = 0.30
    ponder_beta: float = 0.01
    ponder_cdf_threshold: float = 0.90
    confidence_threshold: float = 0.85
    decouple_step_embed: bool = True
    confidence_margin_threshold: float = 0.70
    entropy_threshold: float = 0.35
    multistep_supervision: bool = False
    multistep_weight: float = 0.25


@dataclass
class ScoreWeightsConfig:
    """Weights in ArchitectureScore = val_loss + lambda*P + mu*C + nu*I."""

    lambda_param: float = 0.02
    mu_compute: float = 0.02
    nu_instability: float = 0.10


@dataclass
class UtilityWeightsConfig:
    """Weights for multi-signal node utility scoring."""

    activity: float = 0.15
    grad_saliency: float = 0.35
    ablation_delta: float = 0.35
    out_weight: float = 0.15


@dataclass
class InstabilityConfig:
    """Instability thresholds used for rollback and penalty calculation."""

    div_ratio_threshold: float = 2.5
    grad_norm_threshold: float = 5.0


@dataclass
class EvolutionConfig:
    """Self-evolution controller and structural plasticity parameters."""

    enabled: bool = True
    warmup_epochs: int = 4
    interval_epochs: int = 3
    plateau_patience: int = 3
    plateau_min_delta: float = 0.005
    num_candidates: int = 3
    trial_steps: int = 25
    accept_delta: float = 0.002
    simplify_loss_tol: float = 0.002
    grace_period_cycles: int = 2
    cooldown_cycles: int = 2
    rank_step: int = 8
    prune_utility_threshold: float = 0.15
    dormant_energy_threshold: float = 0.02
    edge_prune_weight_threshold: float = 0.05
    ablation_probe_batches: int = 4
    score_weights: ScoreWeightsConfig = field(default_factory=ScoreWeightsConfig)
    utility_weights: UtilityWeightsConfig = field(default_factory=UtilityWeightsConfig)
    instability: InstabilityConfig = field(default_factory=InstabilityConfig)


@dataclass
class TrainingConfig:
    """Optimizer, scheduler, and training loop parameters."""

    batch_size: int = 32
    epochs: int = 20
    optimizer: str = "adamw"
    lr: float = 0.002
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    lr_scheduler: str = "cosine"
    eval_interval: int = 1


@dataclass
class DataConfig:
    """Synthetic dataset split sizes and V2 5-split options."""

    train_samples: int = 2000
    val_samples: int = 500
    test_samples: int = 500
    ood_test_samples: int = 500
    five_split: bool = False
    v2_mode: bool = False
    evo_val_samples: int = 300
    hparam_val_samples: int = 300
    final_test_samples: int = 500


@dataclass
class PathsConfig:
    """Output directory paths for checkpoints, logs, and results."""

    checkpoints_dir: str = "checkpoints"
    experiments_dir: str = "experiments"
    results_dir: str = "results"


@dataclass
class VERAConfig:
    """Complete typed VERA configuration matching cpu_small / cpu_medium YAML."""

    project: ProjectConfig = field(default_factory=ProjectConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    computation: ComputationConfig = field(default_factory=ComputationConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain nested dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VERAConfig:
        """Construct and validate a VERAConfig from a nested mapping."""
        if not isinstance(raw, dict):
            raise ValueError("Root configuration must be a YAML mapping.")
        allowed_top = {
            "project",
            "runtime",
            "model",
            "computation",
            "evolution",
            "training",
            "data",
            "paths",
        }
        _check_unknown_keys(raw, allowed_top, "root")

        model_raw = dict(raw.get("model") or {})
        _check_unknown_keys(
            model_raw,
            {
                "hidden_dim",
                "damping",
                "max_step_embed",
                "pos_encoding",
                "resnet_expansion",
                "graph",
                "budget",
            },
            "model",
        )
        graph_cfg = _build_dataclass(GraphConfig, model_raw.pop("graph", None), "model.graph")
        budget_cfg = _build_dataclass(BudgetConfig, model_raw.pop("budget", None), "model.budget")
        model_cfg = ModelConfig(**model_raw, graph=graph_cfg, budget=budget_cfg)

        evo_raw = dict(raw.get("evolution") or {})
        allowed_evo = {f.name for f in fields(EvolutionConfig)}
        _check_unknown_keys(evo_raw, allowed_evo, "evolution")
        score_w = _build_dataclass(
            ScoreWeightsConfig, evo_raw.pop("score_weights", None), "evolution.score_weights"
        )
        util_w = _build_dataclass(
            UtilityWeightsConfig,
            evo_raw.pop("utility_weights", None),
            "evolution.utility_weights",
        )
        instab = _build_dataclass(
            InstabilityConfig, evo_raw.pop("instability", None), "evolution.instability"
        )
        evo_cfg = EvolutionConfig(
            **evo_raw,
            score_weights=score_w,
            utility_weights=util_w,
            instability=instab,
        )

        cfg = cls(
            project=_build_dataclass(ProjectConfig, raw.get("project"), "project"),
            runtime=_build_dataclass(RuntimeConfig, raw.get("runtime"), "runtime"),
            model=model_cfg,
            computation=_build_dataclass(
                ComputationConfig, raw.get("computation"), "computation"
            ),
            evolution=evo_cfg,
            training=_build_dataclass(TrainingConfig, raw.get("training"), "training"),
            data=_build_dataclass(DataConfig, raw.get("data"), "data"),
            paths=_build_dataclass(PathsConfig, raw.get("paths"), "paths"),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        """Enforce structural, algorithmic, and CPU safety invariants."""
        if self.runtime.device != "cpu":
            raise ValueError(f"VERA is CPU-only; got device={self.runtime.device!r}")
        if self.runtime.dtype not in {"float32", "float64"}:
            raise ValueError(f"Unsupported dtype={self.runtime.dtype!r}")
        if self.runtime.num_threads < 1 or self.runtime.interop_threads < 1:
            raise ValueError("Thread counts must be >= 1.")
        if self.runtime.num_workers < 0:
            raise ValueError("runtime.num_workers must be >= 0.")

        if not (4 <= self.model.hidden_dim <= 128):
            raise ValueError(
                f"model.hidden_dim must be in [4, 128], got {self.model.hidden_dim}"
            )
        if not (0.0 < self.model.damping <= 1.0):
            raise ValueError(f"model.damping must be in (0, 1], got {self.model.damping}")
        if self.model.max_step_embed < 1:
            raise ValueError("model.max_step_embed must be >= 1.")
        if self.model.resnet_expansion is not None and not (
            1 <= int(self.model.resnet_expansion) <= 4
        ):
            raise ValueError(
                f"model.resnet_expansion must be in [1, 4], got {self.model.resnet_expansion}"
            )

        g = self.model.graph
        if not (1 <= g.min_nodes <= g.init_nodes <= g.max_nodes <= 16):
            raise ValueError(
                "Graph node counts must satisfy 1 <= min_nodes <= init_nodes <= max_nodes <= 16."
            )
        if not (1 <= g.default_rank <= g.max_rank):
            raise ValueError("Graph rank must satisfy 1 <= default_rank <= max_rank.")
        valid_types = {
            "low_rank_ffn",
            "glu_mlp",
            "token_conv_mix",
            "global_ctx_mix",
            "causal_gated",
            "causal_gru",
            "causal_conv_scan",
            "causal_bidir",
            "attn_mix",
        }
        for node_type in (*g.init_node_types, *g.allowed_node_types):
            if node_type not in valid_types:
                raise ValueError(f"Unsupported node type: {node_type!r}")
        if any(t not in g.allowed_node_types for t in g.init_node_types):
            raise ValueError("All init_node_types must appear in allowed_node_types.")

        b = self.model.budget
        if not (0 < b.min_active_params <= b.target_active_params <= b.max_params <= 250000):
            raise ValueError(
                "Parameter budget must satisfy "
                "0 < min_active_params <= target_active_params <= max_params <= 250000."
            )
        if b.baseline_hidden_dim is not None and not (4 <= int(b.baseline_hidden_dim) <= 128):
            raise ValueError(
                f"model.budget.baseline_hidden_dim must be in [4, 128], got {b.baseline_hidden_dim}"
            )

        c = self.computation
        if c.halting_mode not in {"fixed", "convergence", "ponder", "hybrid", "confidence"}:
            raise ValueError(f"Invalid halting_mode: {c.halting_mode!r}")
        if not (1 <= c.t_min <= c.t_max <= c.ood_t_max):
            raise ValueError("Recursion bounds must satisfy 1 <= t_min <= t_max <= ood_t_max.")
        if c.t_max > self.model.max_step_embed or c.ood_t_max > self.model.max_step_embed:
            raise ValueError("t_max and ood_t_max must not exceed model.max_step_embed.")
        if not (0.0 < c.ponder_cdf_threshold <= 1.0) or not (0.0 < c.confidence_threshold <= 1.0):
            raise ValueError("Halting thresholds must be in (0, 1].")
        if not (0.0 <= c.confidence_margin_threshold <= 1.0):
            raise ValueError("computation.confidence_margin_threshold must be in [0, 1].")
        if not (0.0 <= c.entropy_threshold <= 1.0):
            raise ValueError("computation.entropy_threshold must be in [0, 1].")
        if c.multistep_weight < 0.0:
            raise ValueError("computation.multistep_weight must be >= 0.")

        uw = self.evolution.utility_weights
        util_sum = uw.activity + uw.grad_saliency + uw.ablation_delta + uw.out_weight
        if util_sum <= 0.0:
            raise ValueError("evolution.utility_weights must sum to a positive value.")

        t = self.training
        if t.batch_size < 1 or t.epochs < 1 or t.lr <= 0.0 or t.grad_clip_norm < 0.0:
            raise ValueError("Invalid training hyperparameters.")

        d = self.data
        if (
            min(
                d.train_samples,
                d.val_samples,
                d.test_samples,
                d.ood_test_samples,
                d.evo_val_samples,
                d.hparam_val_samples,
                d.final_test_samples,
            )
            < 1
        ):
            raise ValueError("All data split sample counts must be >= 1.")


@dataclass
class SuiteMetaConfig:
    """Benchmark suite metadata and output paths."""

    name: str = "vera_v1_benchmark_suite"
    base_profile: str = "configs/cpu_medium.yaml"
    fast_profile: str = "configs/cpu_small.yaml"
    seeds: list[int] = field(default_factory=lambda: [42, 123, 456])
    output_dir: str = "results"
    figures_dir: str = "results/figures"
    tables_dir: str = "results/tables"
    v2_mode: bool = False
    five_split: bool = False
    max_params: int | None = None
    preferred_active_params: int | None = None


@dataclass
class TaskEntryConfig:
    """Task specification entry inside experiments.yaml."""

    task_mode: str
    input_kind: str
    vocab_size: int
    output_dim: int
    primary_metric: str
    secondary_metrics: list[str] = field(default_factory=list)
    benchmark_id: str | None = None
    seq_len_range: list[int] | None = None
    ood_lengths: list[int] | None = None
    payload_len_range: list[int] | None = None
    ood_payload_lengths: list[int] | None = None
    modulus: int | None = None
    num_terms_range: list[int] | None = None
    ood_num_terms_range: list[int] | None = None
    include_tabular_two_arg: bool | None = None
    hard_negative_ratio: float | None = None
    grid_size_small: list[int] | None = None
    grid_size_medium: list[int] | None = None
    ood_grid_sizes: list[list[int]] | None = None
    regimes: list[str] | None = None
    pass_targets: dict[str, Any] | None = None


@dataclass
class ModelEntryConfig:
    """Model comparison entry inside experiments.yaml."""

    family: str
    evolution_enabled: bool | None = None
    halting_mode: str | None = None
    depth: int | None = None
    param_match_tolerance: float | None = None
    num_blocks: int | None = None
    resnet_expansion: int | None = None
    baseline_hidden_dim: int | None = None
    t_fixed: int | None = None
    num_layers: int | None = None
    bidirectional: bool | None = None
    num_heads: int | None = None


@dataclass
class AblationEntryConfig:
    """Ablation study entry inside experiments.yaml."""

    description: str = ""
    evolution_enabled: bool = True
    halting_mode: str = "hybrid"
    selection_policy: str | None = None
    disable_pruning: bool | None = None
    t_fixed: int | None = None
    controller_type: str | None = None
    curriculum_enabled: bool | None = None


@dataclass
class VisualizationConfig:
    """Matplotlib figure rendering options."""

    dpi: int = 300
    backend: str = "Agg"
    plots: list[str] = field(default_factory=list)


@dataclass
class ExperimentsSuiteConfig:
    """Typed representation of configs/experiments.yaml."""

    suite: SuiteMetaConfig = field(default_factory=SuiteMetaConfig)
    tasks: dict[str, TaskEntryConfig] = field(default_factory=dict)
    models: dict[str, ModelEntryConfig] = field(default_factory=dict)
    ablations: dict[str, AblationEntryConfig] = field(default_factory=dict)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)

    def to_dict(self) -> dict[str, Any]:
        """Serialize suite config to a plain nested dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ExperimentsSuiteConfig:
        """Construct an ExperimentsSuiteConfig from parsed YAML."""
        if not isinstance(raw, dict):
            raise ValueError("Experiments suite root must be a YAML mapping.")
        _check_unknown_keys(
            raw, {"suite", "tasks", "models", "ablations", "visualization"}, "experiments"
        )
        suite = _build_dataclass(SuiteMetaConfig, raw.get("suite"), "suite")
        tasks = {
            name: _build_dataclass(TaskEntryConfig, entry, f"tasks.{name}")
            for name, entry in (raw.get("tasks") or {}).items()
        }
        models = {
            name: _build_dataclass(ModelEntryConfig, entry, f"models.{name}")
            for name, entry in (raw.get("models") or {}).items()
        }
        ablations = {
            name: _build_dataclass(AblationEntryConfig, entry, f"ablations.{name}")
            for name, entry in (raw.get("ablations") or {}).items()
        }
        vis = _build_dataclass(
            VisualizationConfig, raw.get("visualization"), "visualization"
        )
        return cls(
            suite=suite,
            tasks=tasks,
            models=models,
            ablations=ablations,
            visualization=vis,
        )


def _read_yaml(path: str | Path) -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file {cfg_path} must contain a top-level mapping.")
    return data


def load_config(path: str | Path) -> VERAConfig:
    """Load and validate a profile YAML file (e.g. cpu_small.yaml) into VERAConfig."""
    return VERAConfig.from_dict(_read_yaml(path))


def load_experiments_config(path: str | Path) -> ExperimentsSuiteConfig:
    """Load and validate configs/experiments.yaml into ExperimentsSuiteConfig."""
    return ExperimentsSuiteConfig.from_dict(_read_yaml(path))
