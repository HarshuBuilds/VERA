# V2.0.10 G2 (`balanced_parens`) Recovery Report

## Verdict: **NOT MET**

- **Target `ood_l64_em` >= 0.90**: achieved **0.6290 ± 0.0998** (95% CI: `[0.5050, 0.7530]`) — **NOT MET**
- **Target `ood_l128_em` >= 0.80**: achieved **0.5690 ± 0.0826** (95% CI: `[0.4664, 0.6716]`) — **NOT MET**
- **Active params**: `29,056` (budget `<= 100,000`)
- **Environment**: CPU, `float32`, `cuda_available=false`, `torch 2.12.0+cpu`
- **Total wall time**: `2896.513 s`
- **Peak RSS (max across seeds)**: `234.33 MB` (mean `128.74 ± 59.15 MB`, budget `<= 1 GB`)
- **Runner**: [`experiments/v2/run_v2_0_10_g2.py`](../../experiments/v2/run_v2_0_10_g2.py) (`be6231d`)
- **Raw data**: [`results/v2/v2.0.10/g2_recovery.json`](../../results/v2/v2.0.10/g2_recovery.json), [`results/v2/v2.0.10/g2_recovery.csv`](../../results/v2/v2.0.10/g2_recovery.csv)

## Phase 1: `hparam_val` Screen (`seed=42`, zero test peeking)

All 3 hypotheses disable `global_ctx_mix` and use `N=2000`, `ep=25`, `batch_size=64`, `t_min=2`, `t_max=6`, `eps_state=0.14`, `halting_mode=hybrid`, `multistep_supervision=true`, `multistep_weight=0.25`, `evolution_enabled=false`.

| Hypothesis | Topology | LR | Active Params | `hparam_val` EM | `hparam_val` Tok Acc | Mean Steps | Wall (s) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`h1_gru_ffn_gated`** (winner) | `causal_gru,low_rank_ffn,causal_gated` | 0.004 | 29,056 | **0.9450** | **0.9450** | 3.565 | 345.729 | 218.77 |
| `h2_gru_gru_ffn` | `causal_gru,causal_gru,low_rank_ffn` | 0.003 | 31,480 | 0.9300 | 0.9300 | 4.975 | 400.795 | 105.49 |
| `h3_gru_attn_ffn` | `causal_gru,attn_mix,low_rank_ffn` | 0.003 | 30,232 | 0.9400 | 0.9400 | 4.855 | 330.334 | 95.89 |

## Phase 2: 5-Seed Validation (`h1_gru_ffn_gated`)

### Aggregate (`n=5`, Student-t 95% CI, `df=4`)

| Metric | Mean | Std | 95% CI Low | 95% CI High | Target | Status |
|---|---:|---:|---:|---:|---:|---|
| `hparam_val_em` | 0.8550 | 0.1517 | 0.6667 | 1.0433 | — | — |
| `final_test_em` | 0.8360 | 0.1557 | 0.6427 | 1.0293 | — | — |
| `ood_default_em` | 0.6390 | 0.1246 | 0.4843 | 0.7937 | — | — |
| `ood_l64_em` | **0.6290** | 0.0998 | 0.5050 | 0.7530 | `>= 0.90` | **NOT MET** |
| `ood_l128_em` | **0.5690** | 0.0826 | 0.4664 | 0.6716 | `>= 0.80` | **NOT MET** |
| `wall_s` | 358.826 | 26.629 | 325.762 | 391.889 | — | — |
| `peak_rss_mb` | 128.740 | 59.151 | 55.294 | 202.186 | `<= 1024` | PASS |

### Per-Seed Breakdown

| Seed | `hparam_val` EM | `final_test` EM | `ood_default` EM | `ood_l64` EM | `ood_l128` EM | Wall (s) | Peak RSS (MB) | L=64 Status | L=128 Status |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 42 | 0.9450 | 0.9500 | 0.6300 | 0.6200 | 0.5300 | 339.485 | 102.93 | NOT MET | NOT MET |
| 123 | 0.6000 | 0.6100 | 0.4800 | 0.5000 | 0.5000 | 373.381 | 234.33 | NOT MET | NOT MET |
| 456 | 0.9800 | 0.9400 | 0.5600 | 0.5750 | 0.5000 | 323.339 | 105.05 | NOT MET | NOT MET |
| 789 | 0.9100 | 0.9450 | 0.7600 | 0.6950 | 0.6400 | 369.469 | 95.91 | NOT MET | NOT MET |
| 2026 | 0.8400 | 0.7350 | 0.7650 | 0.7550 | 0.6750 | 388.454 | 105.48 | NOT MET | NOT MET |

## Takeaways

- Removing `global_ctx_mix` preserves strong in-distribution accuracy on `balanced_parens` (`final_test_em` 0.8360 ± 0.1557; up to 0.9500 on seed 42), confirming the topology is not capacity-limited.
- However, unlike G1 (`parity_cumulative`), the drift-free `[causal_gru, low_rank_ffn, causal_gated]` recipe **does not** close the OOD length-generalization gap on `balanced_parens` (`ood_l64_em` 0.6290 vs 0.6330 prior; `ood_l128_em` 0.5690 vs 0.6010 prior).
- High seed variance (seed 123 collapsed to 0.60 ID / 0.50 OOD; seed 2026 achieved 0.755 L=64 / 0.675 L=128) indicates optimization instability and lack of an explicit stack/depth-counting inductive bias for long nested parentheses.
