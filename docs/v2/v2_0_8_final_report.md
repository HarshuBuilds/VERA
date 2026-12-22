# VERA `V2.0.8` Final Report

**Overall V2.0.8 Status:** **`NOT MET`** (`v2.0.0` remains **UNRELEASED**)  
**Evidence:** [`results/v2/v2.0.8/research_experiments.json`](../../results/v2/v2.0.8/research_experiments.json), [`results/v2/v2.0.8/research_experiments.csv`](../../results/v2/v2.0.8/research_experiments.csv)  
**Historical Baseline:** [`results/v2/release_gate.json`](../../results/v2/release_gate.json) (unmodified)

---

## 1. G1–G14 Release Gate Status

| Gates | Status | Source |
|---|---|---|
| **G1 (`parity_cumulative`)** | **`NOT MET`** (`ood_test_em=0.4450`, `-0.1730` vs `v2.0.7`) | V2.0.8 Exp A (`N=800, 10ep`, seed 42) |
| **G2 (`balanced_parens`)** | **`NOT MET`** (`ood_test_em=0.7150`, `+0.0820` vs `v2.0.7`) | V2.0.8 Exp A (`N=800, 10ep`, seed 42) |
| **G3 (`sorting`)** | **`NOT MET`** (`ood_test_em=0.0000`, `+0.0000` vs `v2.0.7`) | V2.0.8 Exp A (`N=800, 10ep`, seed 42) |
| **G4 (`sequence_copy_reverse`)** | **`NOT MET`** (`ood_test_em=0.0000`, `+0.0000` vs `v2.0.7`) | V2.0.8 Exp A (`N=800, 10ep`, seed 42) |
| **G5 (`modular_arithmetic`)** | **`NOT MET`** (`ood_test_em=0.0600`, `-0.0340` vs `v2.0.7`) | V2.0.8 Exp A (`N=800, 10ep`, seed 42) |
| **G6 (`grid_symbolic`)** | **`NOT RUN`** (CPU budget; `v2.0.7` baseline `0.1640`) | Deferred at `10.0m` cap |
| **G7–G14** | **`PASS`** (`8/14` engineering/rigor/budget gates) | Unchanged from `v2.0.7` |

---

## 2. Scientific Conclusions for G3, G4, and G5

- **G3 (`sorting`) & G4 (`sequence_copy_reverse`):** Remain at **`0.0000` OOD EM** (`hparam_val_em=0.0300` / `0.0000`) with `35.8k–36.6k` active params. Without explicit compare-and-swap or cross-sequence pointer/attention primitives, scaling recurrent width or sample count alone is unlikely to reach `>=0.85` / `>=0.95`.
- **G5 (`modular_arithmetic`):** Reproduces premature halting at **`avg_steps = 2.03 / 2.03`** (right at `t_min=2`) with **`ood_test_em = 0.0600`** (chance plateau `1/13 ≈ 0.0769`). The next high-value experiment is Experiment **D** (`t_min=4, t_max=10, eps_state=0.05`) to test whether disabling premature halting breaks symmetry.

---

## 3. Recommended Next Steps

1. Run the deferred **Experiments B–F** in isolated per-experiment CPU jobs (starting with **B** on G1, **D** on G5, and **A/C** on G6) so each completes within a predictable budget.
2. Prototype lightweight **1D pointer/attention** (`G4`, `G3`) and **2D neighborhood message passing** (`G6`) nodes before attempting another 5-seed release gate.
3. Keep `v2.0.0` untagged until all 14 gates G1–G14 strictly `PASS` on 5 seeds.
