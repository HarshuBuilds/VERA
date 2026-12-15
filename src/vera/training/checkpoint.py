"""Versioned checkpoint serialization and loading for VERA."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
import warnings

import torch
import torch.nn as nn

import vera
from vera.data.base import TaskSpec
from vera.models.baselines import (
    MLPBaseline,
    SmallGRUBaseline,
    SmallTransformerBaseline,
    StaticRecursiveModel,
    UnrolledResNet,
)
from vera.utils.config import VERAConfig
from vera.utils.profiling import count_active_params, count_total_params
from vera.utils.seed import get_rng_state, set_rng_state

CHECKPOINT_SCHEMA_VERSION = "2.0"
SUPPORTED_SCHEMA_VERSIONS = {"1.0", "2.0"}
_LEGACY_V1_OPTIONAL_MISSING_PREFIXES = ("halting_controller.halting_head.",)


def _extract_model_kwargs(model: nn.Module) -> dict[str, Any]:
    """Capture constructor metadata needed to rebuild models from a checkpoint."""
    kwargs: dict[str, Any] = {}
    for attr in (
        "hidden_dim",
        "t_steps",
        "depth",
        "num_blocks",
        "damping",
        "task_mode",
        "expansion",
        "gru_hidden_dim",
        "bidirectional",
        "num_layers",
        "dropout",
    ):
        if hasattr(model, attr):
            val = getattr(model, attr)
            kwargs[attr] = val.value if hasattr(val, "value") else val
    if hasattr(model, "halting_mode"):
        hm = getattr(model, "halting_mode")
        kwargs["halting_mode"] = hm.value if hasattr(hm, "value") else hm
    if hasattr(model, "num_heads"):
        kwargs["nhead"] = int(getattr(model, "num_heads"))
    if hasattr(model, "ffn_dim"):
        kwargs["ff_dim"] = int(getattr(model, "ffn_dim"))
    input_adapter = getattr(model, "input_adapter", None)
    if input_adapter is not None:
        for attr in ("input_kind", "vocab_size", "input_dim", "pos_mode"):
            if hasattr(input_adapter, attr):
                kwargs[attr] = getattr(input_adapter, attr)
    decoder = getattr(model, "decoder", None)
    if decoder is not None and hasattr(decoder, "output_dim"):
        kwargs["output_dim"] = int(decoder.output_dim)
    core = getattr(model, "core", None)
    if core is not None and hasattr(core, "max_step_embed"):
        kwargs["max_step_embed"] = int(core.max_step_embed)
    core_block = getattr(model, "core_block", None)
    if core_block is not None and hasattr(core_block, "net"):
        first_linear = core_block.net[1] if len(core_block.net) > 1 else None
        if isinstance(first_linear, nn.Linear) and "hidden_dim" in kwargs:
            kwargs["expansion"] = max(1, first_linear.out_features // int(kwargs["hidden_dim"]))
    blocks = getattr(model, "blocks", None)
    if isinstance(blocks, nn.ModuleList) and len(blocks) > 0:
        first_block = blocks[0]
        if (
            "expansion" not in kwargs
            and hasattr(first_block, "ffn_in")
            and isinstance(first_block.ffn_in, nn.Linear)
            and "hidden_dim" in kwargs
        ):
            kwargs["expansion"] = max(
                1, first_block.ffn_in.out_features // int(kwargs["hidden_dim"])
            )
        if (
            "ff_dim" not in kwargs
            and hasattr(first_block, "ffn")
            and isinstance(first_block.ffn, nn.Sequential)
            and len(first_block.ffn) > 0
            and isinstance(first_block.ffn[0], nn.Linear)
        ):
            kwargs["ff_dim"] = int(first_block.ffn[0].out_features)
    return kwargs


def _extract_topology(model: nn.Module, topology: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Extract serialized graph topology if provided or exposed by the model (Phase 2 hook)."""
    if topology is not None:
        return topology
    graph_attr = getattr(model, "graph", None)
    graph_attr_hook = getattr(graph_attr, "serialize_topology", None) if graph_attr is not None else None
    if callable(graph_attr_hook):
        return graph_attr_hook()
    hook = getattr(model, "serialize_topology", None)
    if callable(hook):
        return hook()
    core = getattr(model, "core", None)
    graph = getattr(core, "graph", None) if core is not None else None
    graph_hook = getattr(graph, "serialize_topology", None) if graph is not None else None
    if callable(graph_hook):
        return graph_hook()
    return None


def _build_stable_optimizer_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
) -> dict[str, Any]:
    """Snapshot optimizer state keyed by stable parameter names rather than tensor IDs."""
    if optimizer is None:
        return {"param_groups": [], "state_by_name": {}}

    stable_hook = getattr(model, "named_stable_parameters", None)
    if callable(stable_hook):
        from vera.evolution.controller import OptimizerStatePreserver

        return OptimizerStatePreserver.snapshot(model, optimizer)

    named_params = dict(model.named_parameters())
    id_to_name = {id(param): name for name, param in named_params.items()}

    sd = optimizer.state_dict()
    sd_state = sd.get("state", {})
    state_by_name: dict[str, Any] = {}

    for live_group, sd_group in zip(optimizer.param_groups, sd.get("param_groups", [])):
        for param_obj, sd_idx in zip(live_group["params"], sd_group["params"]):
            if sd_idx in sd_state:
                name = id_to_name.get(id(param_obj))
                if name is not None:
                    cloned_entry: dict[str, Any] = {}
                    for k, v in sd_state[sd_idx].items():
                        cloned_entry[k] = v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v
                    state_by_name[name] = cloned_entry

    return {
        "param_groups": sd.get("param_groups", []),
        "state_by_name": state_by_name,
    }


def _restore_optimizer_from_stable_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    stable_state: dict[str, Any],
) -> None:
    """Reconstruct optimizer state dict from stable parameter names when raw dict is absent."""
    state_by_name = stable_state.get("state_by_name", {})
    if not state_by_name:
        return

    stable_hook = getattr(model, "named_stable_parameters", None)
    named_params = stable_hook() if callable(stable_hook) else dict(model.named_parameters())
    id_to_name = {id(param): name for name, param in named_params.items()}

    current_sd = optimizer.state_dict()
    rebuilt_state: dict[int, Any] = {}
    for live_group, sd_group in zip(optimizer.param_groups, current_sd.get("param_groups", [])):
        for param_obj, sd_idx in zip(live_group["params"], sd_group["params"]):
            name = id_to_name.get(id(param_obj))
            if name is not None and name in state_by_name:
                rebuilt_state[sd_idx] = state_by_name[name]

    saved_groups = stable_state.get("param_groups")
    if saved_groups and len(saved_groups) == len(current_sd.get("param_groups", [])):
        merged_groups = []
        for saved_g, cur_g in zip(saved_groups, current_sd["param_groups"]):
            merged = dict(saved_g)
            merged["params"] = cur_g["params"]
            merged_groups.append(merged)
        current_sd["param_groups"] = merged_groups

    current_sd["state"] = rebuilt_state
    optimizer.load_state_dict(current_sd)


def _instantiate_model_from_payload(
    payload: dict[str, Any],
    task_spec: TaskSpec,
    config: VERAConfig,
) -> nn.Module:
    """Instantiate a Phase 1 model from checkpoint metadata."""
    model_type = str(payload.get("model_type", "StaticRecursiveModel"))
    mk = payload.get("model_kwargs") or {}

    if model_type == "StaticRecursiveModel":
        return StaticRecursiveModel.from_task_spec(
            task_spec,
            config,
            t_steps=mk.get("t_steps"),
        )
    if model_type == "MLPBaseline":
        return MLPBaseline.from_task_spec(
            task_spec,
            config,
            depth=int(mk.get("depth", 4)),
            hidden_dim=mk.get("hidden_dim"),
        )
    if model_type == "UnrolledResNet":
        return UnrolledResNet.from_task_spec(
            task_spec,
            config,
            num_blocks=mk.get("num_blocks"),
            hidden_dim=mk.get("hidden_dim"),
            expansion=mk.get("expansion"),
        )
    if model_type == "SmallGRUBaseline":
        return SmallGRUBaseline.from_task_spec(
            task_spec,
            config,
            num_layers=int(mk.get("num_layers", 2)),
            bidirectional=bool(mk.get("bidirectional", True)),
            hidden_dim=mk.get("hidden_dim"),
            gru_hidden_dim=mk.get("gru_hidden_dim"),
        )
    if model_type == "SmallTransformerBaseline":
        return SmallTransformerBaseline.from_task_spec(
            task_spec,
            config,
            num_layers=int(mk.get("num_layers", 2)),
            num_heads=int(mk.get("nhead", mk.get("num_heads", 4))),
            hidden_dim=mk.get("hidden_dim"),
            ffn_dim=mk.get("ff_dim", mk.get("ffn_dim")),
            dropout=float(mk.get("dropout", 0.0)),
        )
    if model_type == "VERAModel":
        from vera.models.vera_model import VERAModel

        return VERAModel.from_task_spec(
            task_spec,
            config,
            topology=payload.get("topology"),
            t_steps=mk.get("t_steps"),
            halting_mode=mk.get("halting_mode"),
        )
    raise ValueError(
        f"Cannot automatically instantiate model_type={model_type!r}; "
        "pass `model` or `model_builder` to load_checkpoint()."
    )


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    config: VERAConfig | dict[str, Any],
    task_spec: TaskSpec | dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    epoch: int = 0,
    best_val_loss: float = float("inf"),
    best_val_metric: float = 0.0,
    metrics_history: dict[str, list[Any]] | None = None,
    evolution_history: list[dict[str, Any]] | None = None,
    topology: dict[str, Any] | None = None,
    include_rng: bool = True,
    curriculum_state: dict[str, Any] | None = None,
    dataset_manifests: dict[str, Any] | None = None,
) -> Path:
    """Save a self-contained VERA checkpoint following schema v2.0."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    cfg_dict = config.to_dict() if hasattr(config, "to_dict") else dict(config)
    spec_dict = task_spec.to_dict() if hasattr(task_spec, "to_dict") else dict(task_spec)

    payload: dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "vera_version": vera.__version__,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": cfg_dict,
        "task_spec": spec_dict,
        "model_type": model.__class__.__name__,
        "model_kwargs": _extract_model_kwargs(model),
        "topology": _extract_topology(model, topology),
        "model_state_dict": {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        },
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "optimizer_stable_state": _build_stable_optimizer_state(model, optimizer),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
        "best_val_metric": float(best_val_metric),
        "evolution_history": list(evolution_history or []),
        "metrics_history": dict(metrics_history or {}),
        "curriculum_state": curriculum_state,
        "dataset_manifests": dataset_manifests,
        "rng_state": get_rng_state() if include_rng else None,
    }

    torch.save(payload, ckpt_path)
    return ckpt_path


def load_checkpoint(
    path: str | Path,
    model: nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    restore_rng: bool = True,
    map_location: str | torch.device = "cpu",
    model_builder: Callable[[dict[str, Any], TaskSpec, VERAConfig], nn.Module] | None = None,
) -> dict[str, Any]:
    """Load a VERA checkpoint, reconstruct topology/model if needed, and restore states."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    schema_ver = payload.get("schema_version")
    if schema_ver not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported checkpoint schema_version={schema_ver!r}; "
            f"expected one of {sorted(SUPPORTED_SCHEMA_VERSIONS)}."
        )

    config = VERAConfig.from_dict(payload["config"])
    task_spec = TaskSpec.from_dict(payload["task_spec"])
    topology = payload.get("topology")

    model_provided = model is not None
    if model is None:
        if model_builder is not None:
            model = model_builder(payload, task_spec, config)
        else:
            model = _instantiate_model_from_payload(payload, task_spec, config)

    # Phase 2 hook: rebuild dynamic ComputationalGraph before loading weights.
    if topology is not None and (model_provided or model_builder is not None):
        load_topo = getattr(model, "load_topology", None)
        if callable(load_topo):
            load_topo(topology)

    legacy_v1_migrated = schema_ver == "1.0"
    migration_warnings: list[str] = []
    if legacy_v1_migrated:
        base_msg = (
            f"Loaded legacy v1.0 checkpoint (vera_version={payload.get('vera_version', 'unknown')!r}) "
            f"via schema {CHECKPOINT_SCHEMA_VERSION!r} compatibility shim."
        )
        migration_warnings.append(base_msg)
        warnings.warn(base_msg, UserWarning, stacklevel=2)
        incompat = model.load_state_dict(payload["model_state_dict"], strict=False)
        disallowed_missing = [
            k
            for k in incompat.missing_keys
            if not any(k.startswith(prefix) for prefix in _LEGACY_V1_OPTIONAL_MISSING_PREFIXES)
        ]
        if disallowed_missing or incompat.unexpected_keys:
            raise RuntimeError(
                "Incompatible legacy v1.0 checkpoint state_dict: "
                f"missing={disallowed_missing}, unexpected={incompat.unexpected_keys}"
            )
        if incompat.missing_keys:
            key_msg = (
                "Legacy v1.0 checkpoint omitted optional V2 keys (initialized to defaults): "
                f"{list(incompat.missing_keys)}"
            )
            migration_warnings.append(key_msg)
            warnings.warn(key_msg, UserWarning, stacklevel=2)
    else:
        model.load_state_dict(payload["model_state_dict"], strict=True)

    if optimizer is not None:
        stable_hook = getattr(model, "named_stable_parameters", None)
        stable_state = payload.get("optimizer_stable_state")
        if callable(stable_hook) and stable_state:
            from vera.evolution.controller import OptimizerStatePreserver

            OptimizerStatePreserver.apply_to_optimizer(model, optimizer, stable_state)
        elif payload.get("optimizer_state_dict") is not None:
            try:
                optimizer.load_state_dict(payload["optimizer_state_dict"])
            except ValueError:
                _restore_optimizer_from_stable_state(
                    model, optimizer, stable_state or {}
                )
        elif stable_state:
            _restore_optimizer_from_stable_state(model, optimizer, stable_state)

    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])

    if restore_rng and payload.get("rng_state") is not None:
        set_rng_state(payload["rng_state"])

    return {
        "schema_version": schema_ver,
        "vera_version": payload.get("vera_version", "unknown"),
        "timestamp_utc": payload.get("timestamp_utc", ""),
        "model": model,
        "config": config,
        "task_spec": task_spec,
        "topology": topology,
        "epoch": int(payload.get("epoch", 0)),
        "best_val_loss": float(payload.get("best_val_loss", float("inf"))),
        "best_val_metric": float(payload.get("best_val_metric", 0.0)),
        "evolution_history": list(payload.get("evolution_history", [])),
        "metrics_history": dict(payload.get("metrics_history", {})),
        "curriculum_state": payload.get("curriculum_state"),
        "dataset_manifests": payload.get("dataset_manifests"),
        "legacy_v1_migrated": legacy_v1_migrated,
        "migration_warnings": migration_warnings,
        "payload": payload,
    }


def inspect_checkpoint(path: str | Path) -> dict[str, Any]:
    """Inspect a checkpoint file without running training or needing external definitions."""
    loaded = load_checkpoint(path, restore_rng=False)
    model = loaded["model"]
    topology = loaded["topology"]
    num_nodes = len(topology.get("nodes", [])) if isinstance(topology, dict) else None
    num_edges = len(topology.get("edges", [])) if isinstance(topology, dict) else None
    return {
        "path": str(Path(path)),
        "schema_version": loaded["schema_version"],
        "vera_version": loaded["vera_version"],
        "timestamp_utc": loaded["timestamp_utc"],
        "profile": loaded["config"].project.profile,
        "task_name": loaded["task_spec"].name,
        "task_mode": loaded["task_spec"].task_mode.value,
        "model_type": loaded["payload"].get("model_type", model.__class__.__name__),
        "active_params": count_active_params(model),
        "total_params": count_total_params(model),
        "epoch": loaded["epoch"],
        "best_val_loss": loaded["best_val_loss"],
        "best_val_metric": loaded["best_val_metric"],
        "has_topology": topology is not None,
        "topology_nodes": num_nodes,
        "topology_edges": num_edges,
        "evolution_events": len(loaded["evolution_history"]),
        "metrics_keys": sorted(loaded["metrics_history"].keys()),
        "has_curriculum_state": loaded.get("curriculum_state") is not None,
        "has_dataset_manifests": loaded.get("dataset_manifests") is not None,
        "legacy_v1_migrated": bool(loaded.get("legacy_v1_migrated", False)),
        "migration_warnings": list(loaded.get("migration_warnings", [])),
    }


__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "SUPPORTED_SCHEMA_VERSIONS",
    "inspect_checkpoint",
    "load_checkpoint",
    "save_checkpoint",
]
