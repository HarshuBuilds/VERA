# VERA `V2.0.8` Training Report

**Environment:** CPU-only (`CUDA=False`), `float32`, 4 threads, peak RSS cap `<= 1 GB`  
**Measured Total Wall Time:** `695.6s` (`11.59 min`)  
**Runner:** [`experiments/v2/run_v2_0_8_recovery.py`](../../experiments/v2/run_v2_0_8_recovery.py)  
**Data Files:** [`research_experiments.json`](../../results/v2/v2.0.8/research_experiments.json), [`research_experiments.csv`](../../results/v2/v2.0.8/research_experiments.csv)

---

## 1. Completed Run Timing, Params & Memory

| Exp | Label | Gate | Task | `N` | Epochs | Active Params | Train Time (s) | Peak RSS (MB) | `avg_steps` (ID / OOD) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| A | `scale_800_10ep` | G1 | `parity_cumulative` | 800 | 10 | `34,867` | `130.4` | `211.5` | `6.00 / 7.08` |
| A | `scale_800_10ep` | G2 | `balanced_parens` | 800 | 10 | `35,012` | `148.0` | `135.9` | `5.49 / 6.27` |
| A | `scale_800_10ep` | G3 | `sorting` | 800 | 10 | `36,613` | `108.8` | `109.0` | `6.00 / 7.70` |
| A | `scale_800_10ep` | G4 | `sequence_copy_reverse` | 800 | 10 | `35,789` | `178.3` | `99.6` | `5.04 / 5.00` |
| A | `scale_800_10ep` | G5 | `modular_arithmetic` | 800 | 10 | `36,127` | `102.4` | `98.6` | `2.03 / 2.03` |

All completed runs stayed well under the `<= 100k` active parameter budget (`34.9k–36.6k`) and well under the `<= 1 GB` peak RSS budget (`98.6–211.5 MB`).

---

## 2. Sample Scaling & Schedule Coverage

| Scale / Schedule | Tasks Covered | Status | Measured Per-Run CPU Time |
|---|---|---|---|
| `N=800, 10 ep` | G1–G5 completed; G6 skipped | Partial (`5/6`) | `102.4–178.3 s` (~`10.2–17.8 s/epoch`) |
| `N=2000, 10 ep` | G1, G2, G5, G6 | **`NOT RUN`** (CPU budget) | Est. `~250–450 s/run` (linear in `N`) |
| `N=5000, 20 ep` | Deferred after initial full matrix hit CPU budget | **`NOT RUN`** (CPU budget) | — |
| `N=10000, 20 ep` | G3 (`sorting`), G4 (`sequence_copy_reverse`) | **`NOT RUN`** (CPU budget) | — |
| Curriculum (`replay_ratio=0.20`) | G1, G2, G6 | **`NOT RUN`** (CPU budget) | — |

---

## 3. Selection Protocol

All checkpoint selection used `hparam_val` exclusively (`val_loader=loaders["hparam_val"]`). `final_test` and `ood_test` were used solely for final read-only reporting.
