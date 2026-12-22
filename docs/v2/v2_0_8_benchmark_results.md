# VERA `V2.0.8` Benchmark Results (G1–G6 Recovery)

**Baseline:** `v2.0.7` 5-seed release gate (`results/v2/release_gate.json`)  
**V2.0.8 Run:** Seed `42`, CPU-only, `float32`, `--max-minutes 10.0` (`results/v2/v2.0.8/research_experiments.json`)  
**Release Rule:** `v2.0.0` remains **UNRELEASED** unless ALL 14 gates G1–G14 `PASS` on 5 seeds.

---

## 1. G1–G6 Comparison Table vs `v2.0.7`

| Gate | Task | Target (OOD EM) | `v2.0.7` 5-Seed Mean | V2.0.8 `hparam_val` EM | V2.0.8 `ood_test` EM | Delta vs `v2.0.7` | Status |
|---|---|---:|---:|---:|---:|---:|---|
| **G1** | `parity_cumulative` | `>= 0.95` | `0.6180` | `1.0000` | `0.4450` | `-0.1730` | **`NOT MET`** |
| **G2** | `balanced_parens` | `>= 0.90` | `0.6330` | `0.8450` | `0.7150` | `+0.0820` | **`NOT MET`** |
| **G3** | `sorting` | `>= 0.85` | `0.0000` | `0.0300` | `0.0000` | `+0.0000` | **`NOT MET`** |
| **G4** | `sequence_copy_reverse` | `>= 0.95` | `0.0000` | `0.0000` | `0.0000` | `+0.0000` | **`NOT MET`** |
| **G5** | `modular_arithmetic` | `>= 0.80` | `0.0940` | `0.1150` | `0.0600` | `-0.0340` | **`NOT MET`** |
| **G6** | `grid_symbolic` | `>= 0.25` | `0.1640` | — | — | — | **`NOT RUN`** |

---

## 2. Summary Verdict

- **Completed gates:** `5 / 6` (`G1–G5`) at `N=800, epochs=10`, seed `42`.
- **Passed gates in V2.0.8:** `0 / 6`.
- **Notable movement:** `G2` (`balanced_parens`) improved **`+0.0820`** over `v2.0.7` (`0.6330 -> 0.7150` OOD EM; `hparam_val` `0.8450`).
- **Deferred:** `G6` (`grid_symbolic`) and all scale/ablation sweeps **B–F** hit the `--max-minutes 10.0` CPU budget cap and are recorded honestly as **`NOT RUN`**.
