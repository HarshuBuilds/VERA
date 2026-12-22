# VERA — Variable-structure Evolving Recursive Architecture (`v2.0.10`, `v2.0.0` Unreleased)

An experimental, CPU-first PyTorch research framework investigating whether compact neural networks (`10k–100k` active parameters, hard cap `250k`) can improve algorithmic reasoning, structural compactness, and variable-length generalization by combining **shared-weight recursive refinement**, **directional/causal and attention-routing modular graph primitives (`CausalNode`, `ATTN_MIX`)**, **validation-gated self-evolution with rollback**, **adaptive recursive computation**, and **difficulty-aware curriculum learning**.

> **Honest Release Status:** **`9 / 14` gates `PASS` (`G1`, `G7–G14`)**, **`5 / 14` gates `NOT MET` (`G2–G6`)**. Accordingly, **`v2.0.0` is intentionally NOT tagged or released**.  
> **Key Reports:** [V2 Final Report](docs/v2/v2_final_report.md) • [G1 5-Seed PASS (`v2.0.9`)](docs/v2/v2_0_9_g1_confirmation.md) • [V2.0.8 Final Report](docs/v2/v2_0_8_final_report.md) • [G2 Recovery (`v2.0.10`)](docs/v2/v2_0_10_g2_recovery.md) • [G6 Recovery (`v2.0.10`)](docs/v2/v2_0_10_g6_recovery.md) • [V1.0.0 Final Report](docs/final_report.md)

---

## 1. V2 Release Gate Requirements & Current Status (`G1–G14`)

Evaluated strictly on CPU (`CUDA=False`, `float32`), `<= 250k` total params (`<= 100k` active preferred), `<= 1 GB` peak RSS, across **5 independent seeds `[42, 123, 456, 789, 2026]`** with isolated 5-split datasets (`train`, `evo_val`, `hparam_val`, `final_test`, `ood_test`):

| Gate | Requirement | Mandatory Target | Best Verified 5-Seed Result | Status |
|---|---|---|---|---|
| **G1** | Cumulative Parity (`parity_cumulative`) | `L=64 >= 0.95`; `L=128 >= 0.90` EM | **`L=64: 0.9980 ± 0.0027`**; **`L=128: 0.9960 ± 0.0089`** (`v2.0.9`, `28,911` params) | **`PASS`** |
| **G2** | Balanced Parentheses (`balanced_parens`) | `L=64 >= 0.90`; `L=128 >= 0.80` EM | `L=64: 0.6290 ± 0.0998`; `L=128: 0.5690 ± 0.0826` (`v2.0.10`, ID `0.8360`) | **`NOT MET`** |
| **G3** | Sorting (`sorting`) | `L=32 >= 0.85`; `L=64 >= 0.75` EM | `L=32/64: 0.0000` (1-seed ID EM jumped to **`0.9550`** w/ `ATTN_MIX` in `v2.0.8`) | **`NOT MET`** |
| **G4** | Copy & Reverse (`sequence_copy_reverse`) | `L=64 >= 0.95`; `L=128 >= 0.90` EM | `L=64/128: 0.0000` (1-seed ID EM jumped to **`0.9900`** w/ `ATTN_MIX` in `v2.0.8`) | **`NOT MET`** |
| **G5** | Modular Arithmetic (`modular_arithmetic`) | `3-op >= 0.90`; `5-op >= 0.80` EM | `3-op: 0.0870 ± 0.0143`; `5-op: 0.0940 ± 0.0276` (`v2.0.7`) | **`NOT MET`** |
| **G6** | Grid Symbolic (`grid_symbolic`) | `4x4 >= 0.25`; `6x6 >= 0.25` exact-grid | `4x4: 0.1740 ± 0.0311` (cell `0.7500`); `6x6: 0.1270 ± 0.0309` (cell `0.6890`, `v2.0.10`) | **`NOT MET`** |
| **G7** | Adaptive Compute Savings | `>= 15%` on `>= 3` tasks, `<= 1.0 pt` drop | **4/6 tasks** qualify (`15.60%–66.47%` savings, `v2.0.7`) | **`PASS`** |
| **G8** | 5-Seed Statistical Rigor | Seeds `[42, 123, 456, 789, 2026]`, mean/std/CI | `120/120` runs in `results/v2/tables/v2_5seed_runs.csv` | **`PASS`** |
| **G9** | CPU, Param & Memory Budgets | `CUDA=False`, `<=250k` total, `<=100k` active, `<=1 GB` RSS | Max active `46,627`, peak RSS `311.22 MB` | **`PASS`** |
| **G10** | 5-Split Integrity & Zero Leakage | Disjoint SHA-256 hashes | `all_splits_hash_disjoint = true` | **`PASS`** |
| **G11** | Checkpoint & Resume Audit | Schema `2.0` + bit-identical CPU resume | Verified in `tests/test_v2_acceptance.py` | **`PASS`** |
| **G12** | Full Test Suite | `0` failed, `0` skipped | **`249 passed, 0 failed, 0 skipped`** (`v2.0.8`) | **`PASS`** |
| **G13** | Complete Documentation | All 10 `docs/v2/*.md` + version reports | Complete through `v2.0.10` | **`PASS`** |
| **G14** | Git Hygiene | Strictly 1 file per commit | Verified via `check_commits.ps1` | **`PASS`** |

---

## 2. Best Model & 5-Seed Benchmark Summary (`v2.0.7`)

Across the **120-run 5-seed CPU suite** ([v2_5seed_runs.csv](results/v2/tables/v2_5seed_runs.csv), [v2_5seed_summary.json](results/v2/tables/v2_5seed_summary.json)), **`vera_v2_full`** (`causal_bidir` + `causal_gated` + `rule_based_v2` evolution + `hybrid` halting, **`39.2k` mean active params**) ranked **#1 of 4** across all aggregate metrics:

| Model | Mean Active Params | ID Primary Metric | ID Exact Match | OOD Primary Metric | OOD Exact Match |
|---|---:|---:|---:|---:|---:|
| **`vera_v2_full`** | `39,169` | **`0.5979`** | **`0.3510`** | **`0.4558`** | **`0.2593`** |
| `vera_v2_no_evolution` | `35,600` | `0.5640` | `0.3142` | `0.4395` | `0.2255` |
| `small_gru` | `22,300` | `0.5619` | `0.3127` | `0.4319` | `0.2430` |
| `static_recursive` | `34,500` | `0.4630` | `0.1475` | `0.3511` | `0.1258` |

### Key Architectural Breakthroughs (`v2.0.8`–`v2.0.10`)
- **Drift-free `G1` (`[causal_gru, low_rank_ffn, causal_gated]`, no `global_ctx_mix`):** **`1.0000 ± 0.0000`** ID/test EM, **`0.9980 ± 0.0027`** `L=64` EM, **`0.9960 ± 0.0089`** `L=128` EM across 5 seeds (`v2.0.9`).
- **Compact `NodeType.ATTN_MIX` (`<= 6k` params at `d=48, r=24`):** Lifted single-seed ID exact match on `sorting` from `0.0000` to **`0.9550`** and on `sequence_copy_reverse` from `0.0000` to **`0.9900`** (`v2.0.8`), though length-extrapolation OOD remains `0.0000`.

---

## 3. Visualizations (`results/v2/figures/`, 300 DPI)

| Figure | Description |
|---|---|
| ![Gate Recovery](results/v2/figures/v2_0_8_gate_recovery.png) | `v2.0.7` (5-seed) vs `v2.0.8` (1-seed) ID and OOD exact match across G1–G6 with mandatory target lines. |
| ![ATTN_MIX Ablation](results/v2/figures/v2_0_8_attn_mix_ablation.png) | G3 (`sorting`) and G4 (`sequence_copy_reverse`): `causal_bidir` vs `attn_mix` exact match. |
| ![Version Progression](results/v2/figures/v2_0_8_version_progression.png) | Version-by-version progression across `v2.0.1 -> v2.0.8` (pytest count, peak EM, active params). |
| ![OOD Generalization L=128](results/v2/figures/ood_generalization_L128.png) | Variable-length OOD generalization curves up to `L=128`. |
| ![Pareto Frontier](results/v2/figures/pareto_frontier.png) | Accuracy vs active parameters and CPU latency. |
| ![Halting Distribution](results/v2/figures/halting_distribution.png) | Adaptive halting step distribution across tasks. |
| ![Architecture Evolution](results/v2/figures/architecture_evolution.png) | Evolution decisions, active parameters, and node counts. |
| ![Graph Topology](results/v2/figures/graph_topology.png) | Evolved `ComputationalGraph` DAG topology. |
| ![Training Curves](results/v2/figures/training_curves.png) | Training and validation loss/accuracy curves. |

---

## 4. Quickstart & Tests

```powershell
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
$env:PYTHONPATH="src"; python -m pytest -v
```

---

## 5. Complete Documentation Index

- **V2 Core Docs:** [Roadmap](docs/v2/roadmap_v2_a_to_z.md) • [V1 Baseline Audit](docs/v2/v1_baseline_audit.md) • [Architecture](docs/v2/v2_architecture.md) • [Math Model](docs/v2/v2_mathematical_model.md) • [Benchmark Suite](docs/v2/v2_benchmark_suite.md) • [Causal Findings](docs/v2/v2_causal_primitive_findings.md) • [Plasticity & Evolution](docs/v2/v2_plasticity_and_evolution_findings.md) • [Adaptive Compute & Curriculum](docs/v2/v2_adaptive_compute_and_curriculum_findings.md) • [Ablations & Optimization](docs/v2/v2_ablations_and_optimization.md) • [V2 Final Report](docs/v2/v2_final_report.md)
- **V2 Version Reports:** [v2.0.1](docs/v2/versions/v2.0.1_findings.md) • [v2.0.2](docs/v2/versions/v2.0.2_findings.md) • [v2.0.3](docs/v2/versions/v2.0.3_findings.md) • [v2.0.4](docs/v2/versions/v2.0.4_findings.md) • [v2.0.5](docs/v2/versions/v2.0.5_findings.md) • [v2.0.6](docs/v2/versions/v2.0.6_findings.md) • [v2.0.7](docs/v2/versions/v2.0.7_findings.md) • [v2.0.0 Gate Audit](docs/v2/versions/v2.0.0_release_gate.md)
- **V2.0.8–V2.0.10 Recovery:** [Failure Analysis](docs/v2/v2_0_8_failure_analysis.md) • [Research Log](docs/v2/v2_0_8_research_log.md) • [Training Report](docs/v2/v2_0_8_training_report.md) • [Benchmark Results](docs/v2/v2_0_8_benchmark_results.md) • [Architecture Changes](docs/v2/v2_0_8_architecture_changes.md) • [V2.0.8 Final Report](docs/v2/v2_0_8_final_report.md) • [G1 5-Seed Confirmation](docs/v2/v2_0_9_g1_confirmation.md) • [G2 Recovery](docs/v2/v2_0_10_g2_recovery.md) • [G6 Recovery](docs/v2/v2_0_10_g6_recovery.md)
- **V1 Archive (`main` / `v1.0.0`):** [V1 Final Report](docs/final_report.md) • [Literature Review](docs/research_review.md)
