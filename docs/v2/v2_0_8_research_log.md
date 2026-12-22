# VERA `V2.0.8` Research Log

**Branch:** `v2` (from `23804a8` / `v2.0.7` baseline `21441d3`)  
**Seed:** `42` (CPU-only, `CUDA=False`, `float32`, `<= 100k` active params)  
**Artifact Sources:** [`research_experiments.json`](../../results/v2/v2.0.8/research_experiments.json), [`research_experiments.csv`](../../results/v2/v2.0.8/research_experiments.csv)  
**Total Wall Time:** `695.6s` (`11.59 min`, cap `--max-minutes 10.0`)  
**Completed / Deferred:** `5 / 30` rows completed; `25` rows recorded explicitly as `NOT RUN (CPU budget)`.

---

## Chronological Hypothesis -> Experiment -> Result -> Decision

### Entry 1 — Experiment A (`scale_800_10ep`), `parity_cumulative` (G1)
- **Hypothesis:** Re-running the winning `v2.0.6` topology (`causal_gru, causal_bidir, causal_gated, global_ctx_mix`) with evolution disabled (`vera_v2_no_evolution`) at `N=800, epochs=10` isolates single-seed OOD variance vs `v2.0.7` 5-seed mean (`0.6180`).
- **Measured Result:** `active_params = 34,867`, `train_time_s = 130.4`, `peak_rss_mb = 211.5`, `hparam_val_em = 1.0000`, `ood_test_em = 0.4450` (`delta_v207 = -0.1730`), `avg_steps = 6.00 / 7.08`.
- **Decision:** **`NOT MET`** (vs `>= 0.95`). Confirms perfect ID (`1.0000`) with severe OOD length-generalization instability; `global_ctx_mix` drift and single-seed variance remain the primary blockers.

### Entry 2 — Experiment A (`scale_800_10ep`), `balanced_parens` (G2)
- **Hypothesis:** Under `N=800, epochs=10`, baseline Dyck-2 performance improves when evaluated cleanly with `hparam_val` checkpoint selection.
- **Measured Result:** `active_params = 35,012`, `train_time_s = 148.0`, `peak_rss_mb = 135.9`, `hparam_val_em = 0.8450`, `ood_test_em = 0.7150` (`delta_v207 = +0.0820`), `avg_steps = 5.49 / 6.27`.
- **Decision:** **`NOT MET`** (vs `>= 0.90`), but strong positive gain (`+8.20 pt` vs `v2.0.7` 5-seed mean `0.6330`). Confirms G2 is primarily sample/duration limited rather than fundamentally unlearnable.

### Entry 3 — Experiment A (`scale_800_10ep`), `sorting` (G3)
- **Hypothesis:** Baseline V2 recurrence without pointer/compare-and-swap primitives will remain near zero OOD EM at `N=800, epochs=10`.
- **Measured Result:** `active_params = 36,613`, `train_time_s = 108.8`, `peak_rss_mb = 109.0`, `hparam_val_em = 0.0300`, `ood_test_em = 0.0000` (`delta_v207 = +0.0000`), `avg_steps = 6.00 / 7.70`.
- **Decision:** **`NOT MET`** (vs `>= 0.85`). Hypothesis confirmed: hits `t_max=6.00` in ID yet achieves `0.0000` OOD EM. Requires a structural compare-and-swap or attention/pointer primitive.

### Entry 4 — Experiment A (`scale_800_10ep`), `sequence_copy_reverse` (G4)
- **Hypothesis:** Without cross-sequence content addressing / pointer routing, a fixed-rank recurrent state (`rank=24`) cannot copy or reverse across `SEP`.
- **Measured Result:** `active_params = 35,789`, `train_time_s = 178.3`, `peak_rss_mb = 99.6`, `hparam_val_em = 0.0000`, `ood_test_em = 0.0000` (`delta_v207 = +0.0000`), `avg_steps = 5.04 / 5.00`.
- **Decision:** **`NOT MET`** (vs `>= 0.95`). Complete ID and OOD failure (`0.0000` / `0.0000`). Confirms the pigeonhole bottleneck diagnosis.

### Entry 5 — Experiment A (`scale_800_10ep`), `modular_arithmetic` (G5)
- **Hypothesis:** At `eps_state=0.14, t_min=2`, `modular_arithmetic` collapses to chance level and halts prematurely near `T=2.0`.
- **Measured Result:** `active_params = 36,127`, `train_time_s = 102.4`, `peak_rss_mb = 98.6`, `hparam_val_em = 0.1150`, `ood_test_em = 0.0600` (`delta_v207 = -0.0340`), `avg_steps = 2.03 / 2.03`.
- **Decision:** **`NOT MET`** (vs `>= 0.80`). Directly reproduces premature halting (`2.03 / 2.03` steps, exact floor `t_min=2`) and chance-level plateau (`0.0600` vs `1/13 ≈ 0.0769`).

### Entries 6–30 — Deferred Runs (`NOT RUN`)
- **Reason:** `--max-minutes 10.0` CPU budget reached after run 5 at `11.59m` (`695.6s`).
- **Affected Runs:** `grid_symbolic` (`A/scale_800_10ep`), all `scale_2000_10ep` (G1, G2, G5, G6), `scale_10000_20ep` (G3, G4), and Experiments **B** (specialized recurrence), **C** (task topologies), **D** (halting budget `t_max=10, t_min=4, eps_state=0.05`), **E** (step supervision), and **F** (curriculum `replay_ratio=0.20`).
- **Status:** Recorded explicitly as **`NOT RUN (CPU budget)`** with zero fabrication or extrapolation.
