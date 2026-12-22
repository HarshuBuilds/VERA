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


## Full Recovery Sweep Training Report (14/14 Completed, CPU)

All 14 runs executed with `train_samples=2000`, `epochs=20`, `batch_size=32`, `device=cpu`, `dtype=float32`, `seed=42`, and no artificial time cutoff (`total_wall_s=4270.8s`). Every model remained well below both budgets (`<= 100k` active params, `<= 1 GB` RSS):

- Active params range: **27,663 – 34,935**
- Peak RSS range: **95.3 – 220.9 MB**
- Mean wall time per run: **305.1s** (range `188.4s` to `603.7s`)

| `experiment_id` | Task | Topology | `lr` | `t_min`/`t_max` | `hparam_val_em` | `final_test_em` | `ood_test_em` | `steps_id/ood` | `active_params` | `peak_rss_mb` | `wall_s` | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `g1_causal_gru_only` | `parity_cumulative` | `causal_gru,causal_gru,causal_gru` | 0.004 | 2/6 | 1.0000 | 1.0000 | 1.0000 | 4.00/4.00 | 34935 | 214.8 | 334.7 | **PASS** |
| `g1_causal_bidir_only` | `parity_cumulative` | `causal_bidir,causal_bidir,causal_bidir` | 0.004 | 2/6 | 0.9950 | 0.9950 | 0.3750 | 5.09/15.80 | 27663 | 148.4 | 244.7 | NOT MET |
| `g1_causal_gated_only` | `parity_cumulative` | `causal_gated,causal_gated,causal_gated` | 0.004 | 2/6 | 0.9850 | 0.9850 | 0.3700 | 5.50/17.64 | 27663 | 113.6 | 188.4 | NOT MET |
| `g1_gru_ffn_gated` | `parity_cumulative` | `causal_gru,low_rank_ffn,causal_gated` | 0.004 | 2/6 | 1.0000 | 1.0000 | 1.0000 | 4.00/4.00 | 28911 | 107.8 | 193.9 | **PASS** |
| `g2_shuffled` | `balanced_parens` | `causal_gru,low_rank_ffn,causal_gated` | 0.003 | 2/6 | 0.9550 | 0.9400 | 0.6150 | 3.98/3.99 | 29056 | 219.9 | 249.3 | NOT MET |
| `g2_curriculum` | `balanced_parens` | `causal_gru,low_rank_ffn,causal_gated` | 0.003 | 2/6 | 0.9550 | 0.9400 | 0.6150 | 3.98/3.99 | 29056 | 220.9 | 247.7 | NOT MET |
| `g3_attn_mix` | `sorting` | `attn_mix,causal_bidir,glu_mlp` | 0.003 | 2/8 | 0.9600 | 0.9550 | 0.0000 | 8.00/12.01 | 30585 | 208.5 | 283.9 | NOT MET |
| `g3_causal_bidir` | `sorting` | `causal_bidir,causal_bidir,glu_mlp` | 0.003 | 2/8 | 0.6950 | 0.6050 | 0.0000 | 7.61/13.07 | 29409 | 97.3 | 336.5 | NOT MET |
| `g4_attn_mix` | `sequence_copy_reverse` | `attn_mix,causal_bidir,glu_mlp` | 0.003 | 2/8 | 1.0000 | 0.9900 | 0.0000 | 8.00/13.10 | 29761 | 96.8 | 362.7 | NOT MET |
| `g4_causal_bidir` | `sequence_copy_reverse` | `causal_bidir,causal_bidir,glu_mlp` | 0.003 | 2/8 | 0.0100 | 0.0050 | 0.0000 | 5.35/5.12 | 28585 | 103.7 | 603.7 | NOT MET |
| `g5_direct_ce` | `modular_arithmetic` | `causal_bidir,attn_mix,glu_mlp` | 0.003 | 4/8 | 0.1100 | 0.1250 | 0.1000 | 5.67/5.51 | 30099 | 95.3 | 297.8 | NOT MET |
| `g5_multistep` | `modular_arithmetic` | `causal_bidir,attn_mix,glu_mlp` | 0.003 | 4/8 | 0.1100 | 0.1250 | 0.1000 | 5.67/5.51 | 30099 | 98.3 | 255.2 | NOT MET |
| `g6_shuffled_t8` | `grid_symbolic` | `token_conv_mix,global_ctx_mix,causal_bidir` | 0.003 | 2/8 | 0.2100 | 0.1900 | 0.1500 | 4.39/4.24 | 28098 | 106.4 | 264.4 | NOT MET |
| `g6_curriculum_t8` | `grid_symbolic` | `token_conv_mix,global_ctx_mix,causal_bidir` | 0.003 | 2/8 | 0.2100 | 0.1900 | 0.1500 | 4.39/4.24 | 28098 | 105.9 | 369.0 | NOT MET |
