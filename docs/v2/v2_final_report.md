# VERA V2 Final Report — 5-Seed Validation, Ablations & Honest Release Gate Verdict

**Version:** `2.0.7` (`src/vera/__init__.py`)  
**Evaluation Basis:** 120 CPU-only runs (`4 models × 6 Benchmarks A–F × 5 seeds [42, 123, 456, 789, 2026]`)  
**Runtime:** `5,954.3s` (`99.2 min`) on CPU (`torch 2.12.0+cpu`, `float32`, `CUDA=False`), peak RSS **`311.22 MB`** (`<= 1,024 MB`)  
**Full Test Suite:** **`238 passed, 0 failed, 0 skipped, 1 warning`** (`311.69s`)  
**Final `V2.0.0` Release Gate Verdict:** **`NOT MET`** (`8/14` gates `PASS` [G7–G14], `6/14` gates `NOT MET` [G1–G6]; **`v2.0.0` NOT tagged**)

---

## 1. Research Hypothesis

VERA V2 tests whether a **CPU-first, shared-weight recursive neural architecture** (`<= 100k` active params) equipped with:
1. **directional causal scan primitives** (`causal_gru`, `causal_bidir`, `causal_gated`),
2. **function-preserving structural plasticity** (`ADD_NODE`, `ADD_EDGE`, `WIDEN_NODE`, `PRUNE_NODE`) governed by an evaluated **self-evolution controller** (`rule_based_v2`), and
3. **decoupled adaptive computation halting** (`hybrid`: fixed-point convergence + learned `PonderHaltingHead` + confidence margins)

can outperform static recursive networks and parameter-matched standard baselines (`small_gru`) on algorithmic length-generalization Benchmarks A–F under strict 5-split isolation and CPU-only budgets.

---

## 2. Architecture & Mathematical Summary

- **Winning V2.0.6 Configuration (`vera_v2_full`):**
  - Profile: `v2_cpu_small` (`hidden_dim=48`, `default_rank=24`, `max_rank=48`, `damping=0.5`).
  - Initial DAG nodes: `["causal_gru", "causal_bidir", "causal_gated", "global_ctx_mix"]`.
  - Evolution: `rule_based_v2`, `warmup_epochs=4`, `interval_epochs=3`, `plateau_patience=2`, `num_candidates=2`, `trial_steps=12`, `ablation_probe_batches=2`.
  - Halting: `hybrid`, `t_min=2`, `t_max=6`, `ood_t_max=32`, `decouple_step_embed=true`.
- **Core Equations (see [v2_mathematical_model.md](v2_mathematical_model.md)):**
  - Recursive state update: $h_{t+1} = (1 - \alpha) h_t + \alpha G_\theta(h_t, x, e_{\text{step}}(t))$ with bounded norm and zero-masked padding.
  - Evolution objective: $\text{ArchitectureScore} = \text{ValLoss} + \lambda \cdot \text{ParamCost} + \mu \cdot \text{ComputeCost} + \nu \cdot \text{Instability}$.
  - Node utility: $U(v) = w_a \cdot \text{activity} + w_g \cdot \text{grad\_saliency} + w_\Delta \cdot \text{ablation\_delta} + w_o \cdot \text{out\_weight}$.
  - Student-$t$ 95% confidence interval ($n=5$, $df=4$): $\bar{x} \pm 2.7764 \cdot s / \sqrt{5}$.

---

## 3. Dataset Construction & Zero-Leakage Protocol

- All 6 Benchmarks A–F (`parity_cumulative`, `balanced_parens`, `sorting`, `sequence_copy_reverse`, `modular_arithmetic`, `grid_symbolic`) use deterministic **5-split generation** (`train=800`, `evo_val=200`, `hparam_val=200`, `final_test=200`, `ood_test=200`).
- Every split emits a unique SHA-256 `dataset_sha256` hash (`all_splits_hash_disjoint = true` across all 30 `(task, seed)` pairs, **Gate G10 PASS**).
- `final_test` and `ood_test` are never read by evolution, HPO, or curriculum selection.

---

## 4. 5-Seed Aggregate Baseline Comparison (`n = 5`, Benchmarks A–F)

| Model | Mean Active Params | Mean ID Primary | Mean ID EM | Mean OOD Primary | Mean OOD EM |
|---|---:|---:|---:|---:|---:|
| **`vera_v2_full`** | `39,169.0` | **`0.5979`** | **`0.3510`** | **`0.4558`** | **`0.2593`** |
| `vera_v2_no_evolution` | `35,586.3` | `0.5640` | `0.3142` | `0.4395` | `0.2255` |
| `small_gru` | `22,321.3` | `0.5619` | `0.3127` | `0.4319` | `0.2430` |
| `static_recursive` | `34,465.3` | `0.4630` | `0.1475` | `0.3511` | `0.1258` |

`vera_v2_full` ranks **#1 of 4** across all four aggregate metrics while staying well below the `100k` active parameter budget (`35.1k–44.5k`, max `46,627`).

---

## 5. Per-Task 5-Seed Results (`mean ± 95% CI`, `results/v2/tables/v2_5seed_summary.csv`)

### `vera_v2_full`

| Task | Active Params | ID Primary ± 95% CI | ID EM ± 95% CI | OOD Primary ± 95% CI | OOD EM ± 95% CI | ID $T$ | OOD $T$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `parity_cumulative` | `35,116.6` | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | `0.8733 ± 0.1554` | `0.7070 ± 0.3454` | `5.34` | `6.46` |
| `balanced_parens` | `42,144.4` | `0.7720 ± 0.0799` | `0.7720 ± 0.0799` | `0.6200 ± 0.0667` | `0.6200 ± 0.0667` | `5.04` | `5.37` |
| `sorting` | `44,465.8` | `0.6499 ± 0.0281` | `0.0680 ± 0.0312` | `0.2791 ± 0.0399` | `0.0000 ± 0.0000` | `5.98` | `10.07` |
| `sequence_copy_reverse` | `41,096.4` | `0.2948 ± 0.0090` | `0.0000 ± 0.0000` | `0.1802 ± 0.0062` | `0.0000 ± 0.0000` | `5.06` | `4.84` |
| `modular_arithmetic` | `36,127.0` | `0.0850 ± 0.0288` | `0.0850 ± 0.0288` | `0.0740 ± 0.0234` | `0.0740 ± 0.0234` | `2.01` | `2.02` |
| `grid_symbolic` | `36,064.0` | `0.7854 ± 0.0099` | `0.1810 ± 0.0238` | `0.7080 ± 0.0191` | `0.1550 ± 0.0307` | `3.93` | `3.84` |

### `vera_v2_no_evolution` (Ablation) vs `small_gru` & `static_recursive`

| Task | `no_evo` ID PM / OOD PM | `small_gru` ID PM / OOD PM | `static_recursive` ID PM / OOD PM |
|---|---:|---:|---:|
| `parity_cumulative` | `0.9727 / 0.7969` | `0.9542 / 0.8497` | `0.6362 / 0.5205` |
| `balanced_parens` | `0.6970 / 0.5920` | `0.7510 / 0.5870` | `0.5750 / 0.5340` |
| `sorting` | `0.5543 / 0.2671` | `0.5013 / 0.1781` | `0.3986 / 0.1160` |
| `sequence_copy_reverse` | `0.2946 / 0.1824` | `0.2894 / 0.1769` | `0.3007 / 0.1528` |
| `modular_arithmetic` | `0.0800 / 0.0900` | `0.0900 / 0.0910` | `0.0820 / 0.0750` |
| `grid_symbolic` | `0.7854 / 0.7086` | `0.7853 / 0.7086` | `0.7854 / 0.7081` |

Full per-seed raw records (120 rows) are stored in [v2_5seed_runs.csv](../../results/v2/tables/v2_5seed_runs.csv), and complete `mean`/`std`/`ci95`/`per_seed` objects are stored in [v2_5seed_summary.json](../../results/v2/tables/v2_5seed_summary.json).

---

## 6. Self-Evolution Ablation & Adaptive Halting (Gate G7)

- **Evolution Gain (`vera_v2_full` vs `vera_v2_no_evolution`):**
  - Aggregate: **`+3.39 pt`** ID PM, **`+3.68 pt`** ID EM, **`+1.63 pt`** OOD PM, **`+3.38 pt`** OOD EM.
  - Largest gains: `parity_cumulative` (`+19.20 pt` OOD EM, `+11.10 pt` ID EM), `sorting` (`+9.56 pt` ID PM, `+3.00 pt` ID EM), and `balanced_parens` (`+7.50 pt` ID EM, `+2.80 pt` OOD EM).
- **Adaptive Halting vs `FIXED(T_max=6)` (`G7 PASS`, 4/6 tasks qualify):**

| Task | Hybrid Avg $T$ | Savings vs `FIXED(6)` | EM Drop (Fixed - Hybrid) | Qualifies (`>=15%`, `<=1.0 pt`) |
|---|---:|---:|---:|---|
| `parity_cumulative` | `5.338` | `11.03%` | `0.00 pt` | No |
| `balanced_parens` | `5.036` | **`16.07%`** | `0.10 pt` | **YES** |
| `sorting` | `5.984` | `0.27%` | `0.00 pt` | No |
| `sequence_copy_reverse` | `5.064` | **`15.60%`** | `0.00 pt` | **YES** |
| `modular_arithmetic` | `2.012` | **`66.47%`** | `0.20 pt` | **YES** |
| `grid_symbolic` | `3.927` | **`34.55%`** | `-0.20 pt` | **YES** |

---

## 7. OOD Generalization Probes & Honest Benchmark Target Verdict (G1–G6)

| Gate | Task | Probe 1 (Mean ± 95% CI, per-seed) | Probe 2 (Mean ± 95% CI, per-seed) | Status |
|---|---|---|---|---|
| **G1** | `parity_cumulative` | `L=64`: `0.6180 ± 0.5204` `[0.73, 1.00, 0.265, 1.00, 0.095]` (target `0.95`) | `L=128`: `0.4370 ± 0.6168` `[0.195, 0.95, 0.035, 1.00, 0.005]` (target `0.90`) | **`NOT MET`** |
| **G2** | `balanced_parens` | `L=64`: `0.6330 ± 0.0906` `[0.64, 0.62, 0.74, 0.535, 0.63]` (target `0.90`) | `L=128`: `0.6010 ± 0.1147` `[0.595, 0.54, 0.74, 0.50, 0.63]` (target `0.80`) | **`NOT MET`** |
| **G3** | `sorting` | `L=32`: `0.0000 ± 0.0000` (target `0.85`) | `L=64`: `0.0000 ± 0.0000` (target `0.75`) | **`NOT MET`** |
| **G4** | `sequence_copy_reverse` | `L=64`: `0.0000 ± 0.0000` (target `0.95`) | `L=128`: `0.0000 ± 0.0000` (target `0.90`) | **`NOT MET`** |
| **G5** | `modular_arithmetic` | `3-op`: `0.0870 ± 0.0143` `[0.08, 0.075, 0.105, 0.09, 0.085]` (target `0.90`) | `5-op`: `0.0940 ± 0.0276` `[0.115, 0.105, 0.07, 0.11, 0.07]` (target `0.80`) | **`NOT MET`** |
| **G6** | `grid_symbolic` | `4x4`: `0.2120 ± 0.0455` `[0.235, 0.165, 0.26, 0.195, 0.205]` (cell `0.7924`, target `0.25`) | `6x6`: `0.1640 ± 0.0368` `[0.175, 0.195, 0.165, 0.17, 0.115]` (cell `0.7121`, target `0.25`) | **`NOT MET`** |

---

## 8. Parameter Efficiency, CPU Performance & Failed/Negative Findings

- **Parameter & Memory Efficiency (`G9 PASS`):** `CUDA=False`, max total params across all 4 models = **`46,627`** (`<= 250k`), max `vera_v2_full` active params = **`46,627`** (`<= 100k`), peak RSS = **`311.22 MB`** (`<= 1,024 MB`).
- **Failed / Discovered Issues:**
  1. **`causal_gru` `WIDEN_NODE` optimizer-state crash (`seed=123`):** Caught by the first 5-seed run when `OptimizerStatePreserver.remap_snapshot` lacked handlers for `causal.gru.{weight_ih_l0,weight_hh_l0,bias_ih_l0,bias_hh_l0}`. Fixed cleanly in `src/vera/evolution/controller.py` (`c2baa12`) by dropping stale shape-mismatched optimizer tensors in `apply_to_optimizer` and guarded by regression test in `tests/test_v2_acceptance.py` (`edcc9cb`).
  2. **Algorithmic plateaus at `v2_cpu_small` budget:** `sorting`, `sequence_copy_reverse`, and `modular_arithmetic` show near-zero OOD exact match for **all** 4 model families (including `small_gru`), showing the bottleneck is inductive bias and sample/epoch budget rather than a VERA-only regression.
  3. **Premature halting on `modular_arithmetic`:** `vera_v2_full` halts at `T=2.012` (`66.47%` savings) while stuck near chance (`0.085` EM).

---

## 9. Limitations & Next Steps

1. **Checkpoint v2.0 controller state:** Schema `2.0` restores exact model weights, graph topology, optimizer state, RNG state, and curriculum stage, but does **not** serialize `SelfEvolutionController`'s internal `val_loss_history`/`cooldowns` or `ContributionTracker` EMA buffers.
2. **High seed variance on `parity_cumulative` OOD:** Two seeds (`123`, `789`) achieve `1.000` at `L=64` and `0.950/1.000` at `L=128`, while `2026` drops to `0.095/0.005`. Stabilizing this (e.g., pruning global-pooling drift and longer training schedules) is the highest-leverage path to passing G1.
3. **Pointer / compare-swap / 2D-BFS primitives:** Required to break the G3–G6 plateaus.
4. **Honest verdict:** Because G1–G6 are **`NOT MET`**, `V2.0.0` is **NOT** declared `PASS` or `RELEASED`, and git tag `v2.0.0` is **NOT** created.
