"""Headless Matplotlib visualization suite for VERA (300 DPI, Agg backend)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_DPI = 300

_PALETTE = [
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#ff7f0e",
    "#9467bd",
    "#8c564b",
    "#17becf",
    "#e377c2",
]

_NODE_TYPE_COLORS = {
    "low_rank_ffn": "#4e79a7",
    "glu_mlp": "#e15759",
    "token_conv_mix": "#59a14f",
    "global_ctx_mix": "#f28e2b",
}


def _ensure_parent(out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _save_fig(fig: plt.Figure, out_path: str | Path, dpi: int = DEFAULT_DPI) -> Path:
    path = _ensure_parent(out_path)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_training_curves(
    history_dict_or_runs: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    out_path: str | Path,
    title: str = "VERA Training & Validation Curves",
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Plot training/validation loss and primary validation metric across epochs."""
    runs: dict[str, Mapping[str, Any]] = {}
    if isinstance(history_dict_or_runs, Mapping):
        if "train_loss" in history_dict_or_runs or "val_loss" in history_dict_or_runs:
            runs["run"] = history_dict_or_runs
        else:
            for k, v in history_dict_or_runs.items():
                if isinstance(v, Mapping):
                    runs[str(k)] = v
    else:
        for idx, item in enumerate(history_dict_or_runs):
            label = str(item.get("label") or item.get("name") or f"run_{idx}")
            runs[label] = item

    fig, (ax_loss, ax_metric) = plt.subplots(1, 2, figsize=(11, 4.2))
    for idx, (label, hist) in enumerate(runs.items()):
        color = _PALETTE[idx % len(_PALETTE)]
        train_loss = list(hist.get("train_loss", []))
        val_loss = list(hist.get("val_loss", []))
        val_metric = list(hist.get("val_metric", hist.get("val_acc", [])))
        epochs = list(hist.get("epochs", []))
        if not epochs:
            n_ep = max(len(train_loss), len(val_loss), len(val_metric))
            epochs = list(range(1, n_ep + 1))

        if train_loss:
            ax_loss.plot(
                epochs[: len(train_loss)],
                train_loss,
                linestyle="--",
                alpha=0.65,
                color=color,
                label=f"{label} (train)",
            )
        if val_loss:
            ax_loss.plot(
                epochs[: len(val_loss)],
                val_loss,
                linewidth=2.0,
                color=color,
                label=f"{label} (val)",
            )
        if val_metric:
            ax_metric.plot(
                epochs[: len(val_metric)],
                val_metric,
                linewidth=2.0,
                marker="o",
                markersize=3.5,
                color=color,
                label=label,
            )

    ax_loss.set_title("Loss Trajectory")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    if runs:
        ax_loss.legend(fontsize=8)

    ax_metric.set_title("Validation Primary Metric")
    ax_metric.set_xlabel("Epoch")
    ax_metric.set_ylabel("Metric / Accuracy")
    ax_metric.grid(True, alpha=0.3)
    if runs:
        ax_metric.legend(fontsize=8)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_path, dpi=dpi)


def plot_architecture_evolution(
    evolution_history_or_runs: Sequence[Mapping[str, Any]] | Mapping[str, Sequence[Mapping[str, Any]]],
    out_path: str | Path,
    title: str = "VERA Self-Evolution Trajectory",
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Plot ArchitectureScore, accepted/rejected mutations, params, and node/edge counts."""
    if isinstance(evolution_history_or_runs, Mapping):
        runs = {str(k): list(v) for k, v in evolution_history_or_runs.items()}
    else:
        runs = {"vera_evolve": list(evolution_history_or_runs)}

    fig, (ax_score, ax_struct) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=False)
    ax_nodes = ax_struct.twinx()

    for idx, (label, events) in enumerate(runs.items()):
        color = _PALETTE[idx % len(_PALETTE)]
        if not events:
            continue
        xs = [int(ev.get("cycle", i + 1)) for i, ev in enumerate(events)]
        scores = [float(ev.get("score_after", ev.get("score_before", 0.0))) for ev in events]
        params = [float(ev.get("params_after", 0)) / 1000.0 for ev in events]
        nodes = [int(ev.get("nodes_after", 0)) for ev in events]
        accepted = [bool(ev.get("accepted", False)) for ev in events]

        ax_score.plot(xs, scores, color=color, linewidth=1.8, label=f"{label} score")
        acc_x = [x for x, a in zip(xs, accepted) if a]
        acc_y = [y for y, a in zip(scores, accepted) if a]
        rej_x = [x for x, a in zip(xs, accepted) if not a]
        rej_y = [y for y, a in zip(scores, accepted) if not a]
        if acc_x:
            ax_score.scatter(
                acc_x, acc_y, color="#2ca02c", marker="o", s=45, zorder=4,
                label="Accepted" if idx == 0 else None,
            )
        if rej_x:
            ax_score.scatter(
                rej_x, rej_y, color="#d62728", marker="x", s=45, zorder=4,
                label="Rolled Back" if idx == 0 else None,
            )

        ax_struct.plot(xs, params, color=color, linewidth=1.8, label=f"{label} params (k)")
        ax_nodes.plot(
            xs, nodes, color=color, linestyle=":", marker="s", markersize=4, alpha=0.8,
            label=f"{label} nodes",
        )

    ax_score.set_title("ArchitectureScore Over Evolution Cycles")
    ax_score.set_xlabel("Evolution Cycle")
    ax_score.set_ylabel("ArchitectureScore")
    ax_score.grid(True, alpha=0.3)
    ax_score.legend(fontsize=8, loc="best")

    ax_struct.set_title("Active Parameters (k) & Graph Node Count")
    ax_struct.set_xlabel("Evolution Cycle")
    ax_struct.set_ylabel("Active Params (k)")
    ax_nodes.set_ylabel("Node Count |V|")
    ax_struct.grid(True, alpha=0.3)
    ax_struct.legend(fontsize=8, loc="upper left")
    ax_nodes.legend(fontsize=8, loc="upper right")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_path, dpi=dpi)


def plot_graph_topology(
    topology_dict: Mapping[str, Any],
    out_path: str | Path,
    node_utilities: Mapping[str, float] | None = None,
    title: str = "VERA Evolved ComputationalGraph DAG",
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Visualize a serialized ComputationalGraph DAG colored by NodeType and utility."""
    nodes = list(topology_dict.get("nodes", []))
    edges = list(topology_dict.get("edges", []))

    ordered_nodes = sorted(nodes, key=lambda n: (int(n.get("topo_order", 0)), str(n.get("node_id"))))
    # Bucket internal nodes by topological order layers for clean DAG layout.
    positions: dict[str, tuple[float, float]] = {"__in__": (0.0, 0.5)}

    if ordered_nodes:
        # Group into 2-4 visual columns based on topological order quantiles.
        n_count = len(ordered_nodes)
        num_cols = min(4, max(1, (n_count + 1) // 2))
        cols: list[list[Mapping[str, Any]]] = [[] for _ in range(num_cols)]
        for idx, node in enumerate(ordered_nodes):
            col_idx = min(num_cols - 1, (idx * num_cols) // n_count)
            cols[col_idx].append(node)

        for c_idx, col_nodes in enumerate(cols):
            x_pos = (c_idx + 1) / (num_cols + 1)
            k = len(col_nodes)
            for r_idx, node in enumerate(col_nodes):
                y_pos = (r_idx + 1) / (k + 1)
                positions[str(node["node_id"])] = (x_pos, y_pos)

    positions["__out__"] = (1.0, 0.5)

    fig, ax = plt.subplots(figsize=(10, 5.2))
    # Draw directed edges first.
    for edge in edges:
        src = str(edge.get("src"))
        dst = str(edge.get("dst"))
        if src not in positions or dst not in positions:
            continue
        x1, y1 = positions[src]
        x2, y2 = positions[dst]
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>",
                color="#555555",
                alpha=0.55,
                lw=1.3,
                shrinkA=18,
                shrinkB=18,
                connectionstyle="arc3,rad=0.06",
            ),
            zorder=1,
        )

    # Draw virtual source/sink nodes.
    for v_id, label in [("__in__", "INPUT\n(s_t)"), ("__out__", "OUTPUT\n(delta_h)")]:
        vx, vy = positions[v_id]
        ax.scatter([vx], [vy], s=750, color="#333333", zorder=3)
        ax.text(
            vx, vy, label, ha="center", va="center", color="white",
            fontsize=7.5, fontweight="bold", zorder=4,
        )

    # Draw NodeModules.
    for node in ordered_nodes:
        nid = str(node["node_id"])
        ntype = str(node.get("node_type", "low_rank_ffn"))
        rank = int(node.get("rank", 0))
        age = int(node.get("age", 0))
        nx, ny = positions[nid]
        color = _NODE_TYPE_COLORS.get(ntype, "#7f7f7f")

        ax.scatter([nx], [ny], s=1100, color=color, edgecolors="#222222", linewidths=1.2, zorder=3)
        util_str = (
            f"\nU={node_utilities[nid]:.2f}"
            if node_utilities is not None and nid in node_utilities
            else ""
        )
        ax.text(
            nx,
            ny,
            f"{nid}\nr={rank}, a={age}{util_str}",
            ha="center",
            va="center",
            color="white",
            fontsize=7.0,
            fontweight="bold",
            zorder=4,
        )

    legend_handles = [
        patches.Patch(color=col, label=nt) for nt, col in _NODE_TYPE_COLORS.items()
    ]
    ax.legend(handles=legend_handles, loc="upper center", ncol=4, fontsize=8, frameon=True)
    ax.set_xlim(-0.10, 1.10)
    ax.set_ylim(-0.05, 1.12)
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_path, dpi=dpi)


def plot_halting_distribution(
    step_histograms_by_group: Mapping[str, Mapping[int | str, float | int]],
    out_path: str | Path,
    title: str = "Adaptive Halting Step Distribution T(x)",
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Plot normalized halting-step histograms across modes or easy/ID vs hard/OOD groups."""
    all_steps = sorted(
        {
            int(step_k)
            for hist in step_histograms_by_group.values()
            for step_k in hist.keys()
        }
    )
    if not all_steps:
        all_steps = [1]

    groups = list(step_histograms_by_group.keys())
    n_groups = max(1, len(groups))
    x = np.arange(len(all_steps), dtype=np.float64)
    width = 0.8 / n_groups

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    for g_idx, group_name in enumerate(groups):
        raw_hist = step_histograms_by_group[group_name]
        counts = np.array([float(raw_hist.get(s, raw_hist.get(str(s), 0.0))) for s in all_steps])
        total = float(counts.sum())
        probs = counts / total if total > 0.0 else counts
        mean_t = float((probs * np.array(all_steps)).sum()) if total > 0.0 else 0.0

        offset = (g_idx - (n_groups - 1) / 2.0) * width
        color = _PALETTE[g_idx % len(_PALETTE)]
        ax.bar(
            x + offset,
            probs,
            width=width * 0.92,
            color=color,
            alpha=0.85,
            label=f"{group_name} (E[T]={mean_t:.2f})",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in all_steps])
    ax.set_xlabel("Recursion Steps Taken T(x)")
    ax.set_ylabel("Fraction of Samples")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    if groups:
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    return _save_fig(fig, out_path, dpi=dpi)


def _compute_pareto_indices(xs: list[float], ys: list[float]) -> list[int]:
    """Identify non-dominated points maximizing y while minimizing x."""
    order = sorted(range(len(xs)), key=lambda i: (xs[i], -ys[i]))
    frontier: list[int] = []
    best_y = -float("inf")
    for idx in order:
        if ys[idx] > best_y:
            frontier.append(idx)
            best_y = ys[idx]
    return frontier


def plot_pareto_frontier(
    records: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    out_path: str | Path,
    title: str = "VERA Efficiency Pareto Frontier",
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Plot Accuracy vs Active Parameters (k) and Accuracy vs Latency/FLOPs."""
    items: list[dict[str, Any]] = []
    if isinstance(records, Mapping):
        for k, v in records.items():
            rec = dict(v)
            rec.setdefault("label", k)
            items.append(rec)
    else:
        items = [dict(r) for r in records]

    fig, (ax_param, ax_lat) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    params_k: list[float] = []
    latencies: list[float] = []
    accs: list[float] = []
    labels: list[str] = []
    use_flops = all("latency_ms" not in r and "latency_ms_per_sample" not in r for r in items)

    for idx, rec in enumerate(items):
        lbl = str(rec.get("label") or rec.get("model") or f"model_{idx}")
        acc = float(rec.get("accuracy", rec.get("test_acc", rec.get("primary_metric", 0.0))))
        p_k = float(rec.get("active_params", rec.get("params", 0))) / 1000.0
        if use_flops:
            cost_x = float(rec.get("est_flops", 0)) / 1e6
        else:
            cost_x = float(rec.get("latency_ms", rec.get("latency_ms_per_sample", 0.0)))

        params_k.append(p_k)
        latencies.append(cost_x)
        accs.append(acc)
        labels.append(lbl)

        color = _PALETTE[idx % len(_PALETTE)]
        ax_param.scatter([p_k], [acc], color=color, s=75, zorder=4)
        ax_param.annotate(lbl, (p_k, acc), textcoords="offset points", xytext=(5, 4), fontsize=7.5)

        ax_lat.scatter([cost_x], [acc], color=color, s=75, zorder=4)
        ax_lat.annotate(lbl, (cost_x, acc), textcoords="offset points", xytext=(5, 4), fontsize=7.5)

    if items:
        p_front = _compute_pareto_indices(params_k, accs)
        ax_param.plot(
            [params_k[i] for i in p_front],
            [accs[i] for i in p_front],
            linestyle="--",
            color="#222222",
            linewidth=1.4,
            label="Pareto Frontier",
        )
        l_front = _compute_pareto_indices(latencies, accs)
        ax_lat.plot(
            [latencies[i] for i in l_front],
            [accs[i] for i in l_front],
            linestyle="--",
            color="#222222",
            linewidth=1.4,
            label="Pareto Frontier",
        )
        ax_param.legend(fontsize=8)
        ax_lat.legend(fontsize=8)

    ax_param.set_title("Accuracy vs Parameter Count")
    ax_param.set_xlabel("Active Parameters (k)")
    ax_param.set_ylabel("Accuracy / Primary Metric")
    ax_param.grid(True, alpha=0.3)

    ax_lat.set_title("Accuracy vs CPU Compute Cost")
    ax_lat.set_xlabel("Est. FLOPs (M)" if use_flops else "CPU Latency (ms/sample)")
    ax_lat.set_ylabel("Accuracy / Primary Metric")
    ax_lat.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_path, dpi=dpi)


def plot_ood_generalization(
    ood_sweep_results: Mapping[str, Mapping[int | str, float]] | Sequence[Mapping[str, Any]],
    out_path: str | Path,
    id_max_len: int | None = 16,
    title: str = "Variable-Length OOD Generalization",
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Plot accuracy across sequence lengths L, highlighting ID vs OOD generalization."""
    series: dict[str, dict[int, float]] = {}
    if isinstance(ood_sweep_results, Mapping):
        for model_name, len_map in ood_sweep_results.items():
            series[str(model_name)] = {int(k): float(v) for k, v in len_map.items()}
    else:
        for row in ood_sweep_results:
            m = str(row.get("model", row.get("label", "model")))
            series.setdefault(m, {})[int(row["length"])] = float(row["accuracy"])

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    all_lengths: list[int] = []
    for idx, (m_name, len_map) in enumerate(series.items()):
        xs = sorted(len_map.keys())
        ys = [len_map[l] for l in xs]
        all_lengths.extend(xs)
        ax.plot(
            xs,
            ys,
            marker="o",
            linewidth=2.0,
            color=_PALETTE[idx % len(_PALETTE)],
            label=m_name,
        )

    if id_max_len is not None and all_lengths:
        max_x = max(all_lengths)
        if max_x > id_max_len:
            ax.axvspan(id_max_len, max_x + 1, color="#ffebee", alpha=0.45, label="OOD Length Regime")
            ax.axvline(id_max_len, color="#d62728", linestyle="--", linewidth=1.1)

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Sequence Length L")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, alpha=0.3)
    if series:
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    return _save_fig(fig, out_path, dpi=dpi)


def generate_all_plots(
    summary_json_paths: str | Path | Sequence[str | Path],
    out_dir: str | Path,
    dpi: int = DEFAULT_DPI,
) -> list[Path]:
    """Generate all applicable VERA figures from one or more summary JSON files."""
    if isinstance(summary_json_paths, (str, Path)):
        paths = [Path(summary_json_paths)]
    else:
        paths = [Path(p) for p in summary_json_paths]

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    pareto_records: list[dict[str, Any]] = []
    halting_groups: dict[str, dict[int, float]] = {}
    ood_curves: dict[str, dict[int, float]] = {}

    for json_path in paths:
        if not json_path.is_file():
            continue
        data = json.loads(json_path.read_text(encoding="utf-8"))

        # 1. BenchmarkRunner / v0.1.0 style summary.
        if "results" in data and isinstance(data["results"], Mapping):
            # Support v0.1.0 baseline_summary.json & BenchmarkRunner JSON.
            for task_name, models_map in data["results"].items():
                if not isinstance(models_map, Mapping):
                    continue
                for model_name, rec in models_map.items():
                    if not isinstance(rec, Mapping):
                        continue
                    acc_val = rec.get("test_acc", rec.get("primary_metric_mean", rec.get("primary_metric")))
                    if acc_val is not None and "active_params" in rec:
                        pareto_records.append(
                            {
                                "label": f"{model_name} ({task_name[:6]})",
                                "accuracy": float(acc_val),
                                "active_params": float(rec["active_params"]),
                                "latency_ms": float(rec.get("latency_ms_per_sample", rec.get("latency_ms", 0.0))),
                                "est_flops": float(rec.get("est_flops", 0.0)),
                            }
                        )

        # 2. v0.3.0 evolution_summary.json or explicit evolution_history.
        if "evolution_history" in data and isinstance(data["evolution_history"], list):
            generated.append(
                plot_architecture_evolution(
                    data["evolution_history"],
                    out_root / f"{json_path.stem}_evolution.png",
                    dpi=dpi,
                )
            )
        if "tasks" in data and isinstance(data["tasks"], Mapping):
            for t_name, t_obj in data["tasks"].items():
                if not isinstance(t_obj, Mapping):
                    continue
                # Extract evolution history if present (v0.3.0 / v0.4.0).
                evo_block = t_obj.get("vera_evolve") or t_obj.get("vera_adaptive_evolve")
                if isinstance(evo_block, Mapping) and evo_block.get("evolution_history"):
                    generated.append(
                        plot_architecture_evolution(
                            evo_block["evolution_history"],
                            out_root / f"evolution_{t_name}.png",
                            title=f"Self-Evolution Trajectory ({t_name})",
                            dpi=dpi,
                        )
                    )
                if isinstance(evo_block, Mapping) and evo_block.get("final_topology"):
                    generated.append(
                        plot_graph_topology(
                            evo_block["final_topology"],
                            out_root / f"topology_{t_name}.png",
                            title=f"Evolved DAG ({t_name})",
                            dpi=dpi,
                        )
                    )
                # Extract adaptive halting histograms if present (v0.4.0).
                if isinstance(evo_block, Mapping) and isinstance(evo_block.get("eval_modes"), Mapping):
                    for mode_name, m_stats in evo_block["eval_modes"].items():
                        if isinstance(m_stats, Mapping) and m_stats.get("steps_histogram"):
                            key = f"{t_name}:{mode_name}"
                            halting_groups[key] = {
                                int(k): float(v) for k, v in m_stats["steps_histogram"].items()
                            }

        # 3. OOD sweep JSON.
        if "ood_sweep" in data and isinstance(data["ood_sweep"], Mapping):
            for m_name, l_map in data["ood_sweep"].items():
                if isinstance(l_map, Mapping):
                    ood_curves[str(m_name)] = {int(k): float(v) for k, v in l_map.items()}

        # 4. Explicit training histories.
        if "training_histories" in data and isinstance(data["training_histories"], Mapping):
            generated.append(
                plot_training_curves(
                    data["training_histories"],
                    out_root / f"{json_path.stem}_training_curves.png",
                    dpi=dpi,
                )
            )

    if pareto_records:
        generated.append(plot_pareto_frontier(pareto_records, out_root / "pareto_frontier.png", dpi=dpi))
    if halting_groups:
        generated.append(
            plot_halting_distribution(halting_groups, out_root / "halting_distribution.png", dpi=dpi)
        )
    if ood_curves:
        generated.append(
            plot_ood_generalization(ood_curves, out_root / "ood_generalization.png", dpi=dpi)
        )

    return generated
