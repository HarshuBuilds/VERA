# V2.0.10 G6 (`grid_symbolic`) Recovery Report

**Overall Verdict: `NOT MET`**

## Targets & Budgets
- **4x4 `final_test` exact-grid match (5-seed mean):** `>= 0.25`
- **6x6 `ood_test` exact-grid match (5-seed mean):** `>= 0.25`
- **Active parameters:** `<= 100,000`
- **Peak RSS:** `<= 1,024 MB`
- **Runtime:** CPU only (`CUDA=False`), `float32`

## Phase 1: Inner-Loop Hypothesis Matrix (`hparam_val`, `seed=42`, zero test peeking)

| Hypothesis | `init_node_types` | N | Epochs | LR | `t_max` | Active Params | `hparam_val` Exact Grid | `hparam_val` Cell Acc | Wall (s) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `h1_attn_conv_bidir` | `[attn_mix, token_conv_mix, causal_bidir]` | 2000 | 25 | 0.003 | 8 | 64,642 | 0.2100 | 0.7648 | 653.8 | 215.5 |
| **`h2_attn_attn_conv` (winner)** | `[attn_mix, attn_mix, token_conv_mix]` | 2000 | 25 | 0.003 | 8 | 66,586 | **0.2150** | 0.7672 | 549.4 | 106.0 |
| `h3_attn_gctx_gru` | `[attn_mix, global_ctx_mix, causal_gru]` | 3000 | 25 | 0.003 | 8 | 72,458 | 0.2050 | 0.7684 | 1123.2 | 104.4 |

Selection used `hparam_val` only (strictly zero `final_test`/`ood_test` peeking).

## Phase 2: 5-Seed Validation (`h2_attn_attn_conv`, seeds `[42, 123, 456, 789, 2026]`)

| Seed | `hparam_val` EM | `4x4` `final_test` EM | `4x4` Cell Acc | `6x6` `ood_test` EM | `6x6` Cell Acc | Wall (s) | Peak RSS (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.2150 | 0.1950 | 0.7666 | 0.1650 | 0.6844 | 588.2 | 108.3 |
| 123 | 0.0950 | 0.1300 | 0.7474 | 0.0900 | 0.6966 | 438.0 | 222.9 |
| 456 | 0.1250 | 0.1600 | 0.7534 | 0.1500 | 0.6898 | 420.3 | 105.5 |
| 789 | 0.1650 | 0.1750 | 0.7456 | 0.1250 | 0.6859 | 392.9 | 104.2 |
| 2026 | 0.1800 | 0.2100 | 0.7372 | 0.1050 | 0.6885 | 443.8 | 103.4 |

## Aggregate Metrics (n=5, 95% Student-t CI, df=4)

- **`hparam_val` exact-grid match:** `0.1560 ± 0.0470` (95% CI `[0.0977, 0.2143]`)
- **`4x4` `final_test` exact-grid match:** `0.1740 ± 0.0311` (95% CI `[0.1354, 0.2126]`) — target `>= 0.25` -> **NOT MET**
- **`4x4` `final_test` cell accuracy:** `0.7500 ± 0.0109` (95% CI `[0.7365, 0.7636]`)
- **`6x6` `ood_test` exact-grid match:** `0.1270 ± 0.0309` (95% CI `[0.0886, 0.1654]`) — target `>= 0.25` -> **NOT MET**
- **`6x6` `ood_test` cell accuracy:** `0.6890 ± 0.0047` (95% CI `[0.6832, 0.6949]`)
- **Active parameters:** `66,586` (budget `<= 100,000` -> **OK**)
- **Peak RSS:** `222.93 MB` (budget `<= 1,024 MB` -> **OK**)
- **Mean wall time/seed:** `456.63 s ± 76.15 s` (`total_wall_s = 2283.17 s`)
- **Device/dtype:** `cpu` / `float32` (`CUDA=False`)

## Conclusion
All three `<= 100k`-param candidate topologies plateaued near `0.205-0.215` exact-grid match on `hparam_val` (`seed=42`). Across 5 seeds, the winner `h2_attn_attn_conv` achieved `0.1740` (4x4) and `0.1270` (6x6) exact-grid match, below both `>= 0.25` release thresholds. **Verdict: `NOT MET`.**

## Artifacts
- Runner: [`experiments/v2/run_v2_0_10_g6.py`](../../experiments/v2/run_v2_0_10_g6.py) (`ad05f84`)
- Summary JSON: [`results/v2/v2.0.10/g6_recovery.json`](../../results/v2/v2.0.10/g6_recovery.json) (`d65d320`)
- Summary CSV: [`results/v2/v2.0.10/g6_recovery.csv`](../../results/v2/v2.0.10/g6_recovery.csv)
