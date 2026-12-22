"""Generate publication-quality VERA v2.0.8 summary figures from committed artifacts.

Sources (no fabricated/hardcoded measurements):
  - results/v2/tables/v2_5seed_summary.json
  - results/v2/v2.0.8/full_recovery_experiments.json
  - docs/v2/versions/v2.0.*_findings.md

Outputs:
  - results/v2/figures/v2_0_8_gate_recovery.png
  - results/v2/figures/v2_0_8_attn_mix_ablation.png
  - results/v2/figures/v2_0_8_version_progression.png
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Okabe-Ito colorblind-safe palette
OKABE_ITO = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "black": "#000000",
    "gray": "#6E7781",
}

REPO_ROOT = Path(__file__).resolve().parents[2]
V207_SUMMARY_PATH = REPO_ROOT / "results" / "v2" / "tables" / "v2_5seed_summary.json"
V208_FULL_PATH = REPO_ROOT / "results" / "v2" / "v2.0.8" / "full_recovery_experiments.json"
VERSIONS_DIR = REPO_ROOT / "docs" / "v2" / "versions"
OUT_DIR = REPO_ROOT / "results" / "v2" / "figures"

GATES = [
    ("G1", "parity_cumulative", "G1\nparity"),
    ("G2", "balanced_parens", "G2\nbal. parens"),
    ("G3", "sorting", "G3\nsorting"),
    ("G4", "sequence_copy_reverse", "G4\ncopy/rev"),
    ("G5", "modular_arithmetic", "G5\nmod. arith"),
    ("G6", "grid_symbolic", "G6\ngrid sym"),
]

TARGET_LABELS = {
    "parity_cumulative": 0.95,
    "balanced_parens": 0.90,
    "sorting": 0.85,
    "sequence_copy_reverse": 0.95,
    "modular_arithmetic": 0.80,
    "grid_symbolic": 0.25,
}


def _apply_clean_style(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.5, color="#B0B8C1")
    ax.set_axisbelow(True)
    ax.tick_params(colors="#222222", labelsize=8.5)


def plot_gate_recovery(v207: dict, v208: dict, out_path: Path) -> None:
    """Grouped bar chart: v2.0.7 (5-seed mean) vs v2.0.8 (1-seed best on hparam_val) ID & OOD EM."""
    v207_full = v207["by_model_task"]["vera_v2_full"]
    v208_best = v208["best_by_task_on_hparam_val"]

    labels = [g[2] for g in GATES]
    v207_id = [v207_full[g[1]]["id_exact_match"]["mean"] for g in GATES]
    v207_ood = [v207_full[g[1]]["ood_exact_match"]["mean"] for g in GATES]
    v208_id = [v208_best[g[1]]["final_test_em"] for g in GATES]
    v208_ood = [v208_best[g[1]]["ood_test_em"] for g in GATES]
    targets = [TARGET_LABELS[g[1]] for g in GATES]

    x = np.arange(len(GATES))
    w = 0.20

    fig, ax = plt.subplots(figsize=(10.5, 4.8), layout="constrained")
    _apply_clean_style(ax)

    b1 = ax.bar(x - 1.5 * w, v207_id, w, label="v2.0.7 ID EM (5-seed mean)", color=OKABE_ITO["sky"], edgecolor="#222222", linewidth=0.5)
    b2 = ax.bar(x - 0.5 * w, v207_ood, w, label="v2.0.7 OOD EM (5-seed mean)", color=OKABE_ITO["blue"], edgecolor="#222222", linewidth=0.5)
    b3 = ax.bar(x + 0.5 * w, v208_id, w, label="v2.0.8 ID EM (seed=42, best hparam_val)", color=OKABE_ITO["orange"], edgecolor="#222222", linewidth=0.5)
    b4 = ax.bar(x + 1.5 * w, v208_ood, w, label="v2.0.8 OOD EM (seed=42, best hparam_val)", color=OKABE_ITO["vermilion"], edgecolor="#222222", linewidth=0.5)

    for idx, t in enumerate(targets):
        ax.plot(
            [idx - 2.1 * w, idx + 2.1 * w],
            [t, t],
            linestyle="--",
            linewidth=1.5,
            color=OKABE_ITO["black"],
            label="Mandatory OOD EM target" if idx == 0 else None,
            zorder=5,
        )
        ax.text(idx, t + 0.025, f"tgt {t:.2f}", ha="center", va="bottom", fontsize=7, color="#111111", fontweight="bold")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            if h >= 0.04:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.2f}", ha="center", va="bottom", fontsize=5.8, color="#222222", rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Exact Match (fraction, 0–1)", fontsize=10)
    ax.set_title("VERA Gate Recovery: v2.0.7 (5-seed) vs v2.0.8 (seed=42) Exact Match", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D7DE", fontsize=7.8, ncol=2)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_attn_mix_ablation(v208: dict, out_path: Path) -> None:
    """G3 (sorting) and G4 (sequence_copy_reverse): causal_bidir vs attn_mix."""
    runs_by_id = {r["experiment_id"]: r for r in v208["runs"]}
    specs = [
        ("G3: sorting", "g3_causal_bidir", "g3_attn_mix"),
        ("G4: sequence_copy_reverse", "g4_causal_bidir", "g4_attn_mix"),
    ]
    splits = [
        ("hparam_val_em", "hparam_val"),
        ("final_test_em", "final_test (ID)"),
        ("ood_test_em", "ood_test (OOD)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True, layout="constrained")
    x = np.arange(len(splits))
    w = 0.34

    for ax, (title, id_bidir, id_attn) in zip(axes, specs):
        _apply_clean_style(ax)
        r_bidir = runs_by_id[id_bidir]
        r_attn = runs_by_id[id_attn]
        y_bidir = [r_bidir[k] for k, _ in splits]
        y_attn = [r_attn[k] for k, _ in splits]

        b1 = ax.bar(x - w / 2, y_bidir, w, label="causal_bidir", color=OKABE_ITO["blue"], edgecolor="#222222", linewidth=0.6)
        b2 = ax.bar(x + w / 2, y_attn, w, label="attn_mix", color=OKABE_ITO["green"], edgecolor="#222222", linewidth=0.6)

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.018, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8, color="#111111")

        ax.set_xticks(x)
        ax.set_xticklabels([s[1] for s in splits], fontsize=9)
        ax.set_ylim(0.0, 1.14)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D7DE", fontsize=8.5)

    axes[0].set_ylabel("Exact Match (fraction, 0–1)", fontsize=10)
    fig.suptitle("VERA v2.0.8 Operator Ablation: causal_bidir vs attn_mix (seed=42)", fontsize=11.5, fontweight="bold")

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _parse_pytest_counts(versions_dir: Path) -> dict[str, int]:
    """Parse observed pytest passed counts from docs/v2/versions/v2.0.*_findings.md."""
    counts: dict[str, int] = {}
    pat = re.compile(r"(\d+)\s+passed,\s+0\s+failed")
    for path in sorted(versions_dir.glob("v2.0.*_findings.md")):
        m_ver = re.match(r"(v2\.0\.\d+)_findings\.md$", path.name)
        if not m_ver:
            continue
        ver = m_ver.group(1)
        text = path.read_text(encoding="utf-8", errors="ignore")
        m_pass = pat.search(text)
        if m_pass:
            counts[ver] = int(m_pass.group(1))
    return counts


def plot_version_progression(v207: dict, v208: dict, out_path: Path) -> None:
    """Multi-panel progression across v2.0.1 -> v2.0.8 from real committed artifacts."""
    pytest_counts = _parse_pytest_counts(VERSIONS_DIR)
    versions_all = [f"v2.0.{i}" for i in range(1, 9)]
    x_idx = np.arange(len(versions_all))

    # Observed pytest counts (leave missing versions as NaN so we never fabricate points)
    y_tests = [float(pytest_counts[v]) if v in pytest_counts else np.nan for v in versions_all]

    # Observed peak EM and active parameter counts from committed JSON artifacts
    v207_full = v207["by_model_task"]["vera_v2_full"]
    v207_peak_id_em = max(v207_full[t]["id_exact_match"]["mean"] for t in v207_full)
    v207_peak_ood_em = max(v207_full[t]["ood_exact_match"]["mean"] for t in v207_full)
    v207_max_params = max(v207_full[t]["active_params_final"]["mean"] for t in v207_full)

    v208_runs = v208["runs"]
    v208_peak_id_em = max(r["final_test_em"] for r in v208_runs)
    v208_peak_ood_em = max(r["ood_test_em"] for r in v208_runs)
    v208_max_params = max(r["active_params"] for r in v208_runs)

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1), layout="constrained")

    # Panel A: Pytest suite growth (only observed points connected)
    ax0 = axes[0]
    _apply_clean_style(ax0)
    valid = ~np.isnan(y_tests)
    ax0.plot(x_idx[valid], np.array(y_tests)[valid], marker="o", linewidth=2.0, markersize=6, color=OKABE_ITO["blue"], label="Observed passing tests")
    for xi, yi in zip(x_idx[valid], np.array(y_tests)[valid]):
        ax0.text(xi, yi + 5, f"{int(yi)}", ha="center", va="bottom", fontsize=7.5, color="#111111")
    ax0.set_xticks(x_idx)
    ax0.set_xticklabels(versions_all, rotation=35, ha="right", fontsize=8)
    ax0.set_ylabel("Passing Pytest Tests (count)", fontsize=9.5)
    ax0.set_ylim(100, 270)
    ax0.set_title("(A) Test Suite Growth\n(gaps = not reported in version doc)", fontsize=9.5, fontweight="bold")
    ax0.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D0D7DE", fontsize=7.8)

    # Panel B: Peak EM achieved (v2.0.7 vs v2.0.8 from JSON)
    ax1 = axes[1]
    _apply_clean_style(ax1)
    bx = np.arange(2)
    bw = 0.34
    id_vals = [v207_peak_id_em, v208_peak_id_em]
    ood_vals = [v207_peak_ood_em, v208_peak_ood_em]
    b1 = ax1.bar(bx - bw / 2, id_vals, bw, label="Peak ID EM", color=OKABE_ITO["sky"], edgecolor="#222222", linewidth=0.6)
    b2 = ax1.bar(bx + bw / 2, ood_vals, bw, label="Peak OOD EM", color=OKABE_ITO["vermilion"], edgecolor="#222222", linewidth=0.6)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8, color="#111111")
    ax1.set_xticks(bx)
    ax1.set_xticklabels(["v2.0.7\n(5-seed mean)", "v2.0.8\n(seed=42)"], fontsize=8.8)
    ax1.set_ylim(0.0, 1.15)
    ax1.set_ylabel("Peak Exact Match (fraction, 0–1)", fontsize=9.5)
    ax1.set_title("(B) Peak EM Achieved Across Gates", fontsize=9.5, fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D0D7DE", fontsize=7.8)

    # Panel C: Active parameter budget vs 100k / 250k ceilings
    ax2 = axes[2]
    _apply_clean_style(ax2)
    px = np.arange(2)
    pvals = [v207_max_params / 1000.0, v208_max_params / 1000.0]
    pb = ax2.bar(px, pvals, width=0.5, color=OKABE_ITO["green"], edgecolor="#222222", linewidth=0.6, label="Max active params (k)")
    for bar in pb:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 5, f"{h:.1f}k", ha="center", va="bottom", fontsize=8, color="#111111")
    ax2.axhline(100.0, linestyle="--", linewidth=1.4, color=OKABE_ITO["orange"], label="100k target ceiling")
    ax2.axhline(250.0, linestyle=":", linewidth=1.6, color=OKABE_ITO["vermilion"], label="250k hard ceiling")
    ax2.set_xticks(px)
    ax2.set_xticklabels(["v2.0.7\n(5-seed max)", "v2.0.8\n(run max)"], fontsize=8.8)
    ax2.set_ylim(0.0, 280.0)
    ax2.set_ylabel("Active Parameters (thousands)", fontsize=9.5)
    ax2.set_title("(C) Active Parameter Budget vs Ceilings", fontsize=9.5, fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D0D7DE", fontsize=7.6)

    fig.suptitle("VERA v2.0.1 → v2.0.8 Observed Progression & Budget Compliance", fontsize=11.5, fontweight="bold")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    v207 = json.loads(V207_SUMMARY_PATH.read_text(encoding="utf-8"))
    v208 = json.loads(V208_FULL_PATH.read_text(encoding="utf-8"))

    plot_gate_recovery(v207, v208, OUT_DIR / "v2_0_8_gate_recovery.png")
    plot_attn_mix_ablation(v208, OUT_DIR / "v2_0_8_attn_mix_ablation.png")
    plot_version_progression(v207, v208, OUT_DIR / "v2_0_8_version_progression.png")


if __name__ == "__main__":
    main()
