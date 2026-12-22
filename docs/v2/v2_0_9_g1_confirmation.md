# V2.0.9 G1 (`parity_cumulative`) 5-Seed Confirmation

**Verdict:** `PASS` (`L=64` EM mean `0.9980 >= 0.95` and `L=128` EM mean `0.9960 >= 0.90`)

## Configuration

| Field | Value |
|---|---|
| Gate / Task | `G1` (`parity_cumulative`) |
| Topology (`init_node_types`) | `causal_gru, low_rank_ffn, causal_gated` (no `global_ctx_mix`) |
| Active / Total Params | `28,911` / `28,911` |
| Train Samples / Epochs | `2000` / `20` |
| Optimizer LR / Batch Size | `0.004` / `64` |
| Eval Samples per Split | `200` |
| Halting Mode | `hybrid` (`t_min=2`, `t_max=6`, `eps_state=0.14`) |
| Multistep Supervision | `True` (`weight=0.25`) |
| Self-Evolution | `False` |
| Seeds | `[42, 123, 456, 789, 2026]` |
| Device / Dtype | `cpu` / `float32` (`cuda_available=False`, PyTorch `2.12.0+cpu`) |
| Runner Script | `experiments/v2/run_v2_0_9_g1_5seed.py` (at commit `e188600`) |
| Artifacts | `results/v2/v2.0.9/g1_5seed_summary.json`, `results/v2/v2.0.9/g1_5seed_summary.csv` |
| Total Wall Time | `653.315 s` |

## Per-Seed Results

| Seed | `hparam_val` EM | `final_test` EM | `ood_default` EM | `L=64` EM | `L=64` Tok Acc | `L=128` EM | `L=128` Tok Acc | Wall (s) | Peak RSS (MB) | Status (`L=64` / `L=128`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 42 | 1.0000 | 1.0000 | 1.0000 | 0.9950 | 0.999531 | 1.0000 | 1.000000 | 136.583 | 296.70 | PASS / PASS |
| 123 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000000 | 1.0000 | 1.000000 | 123.872 | 293.90 | PASS / PASS |
| 456 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000000 | 1.0000 | 1.000000 | 125.349 | 293.28 | PASS / PASS |
| 789 | 1.0000 | 1.0000 | 0.9950 | 0.9950 | 0.998828 | 0.9800 | 0.997539 | 126.016 | 318.43 | PASS / PASS |
| 2026 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000000 | 1.0000 | 1.000000 | 128.442 | 285.17 | PASS / PASS |

## 5-Seed Aggregate Statistics (95% Student-$t$ CI, $df=4$, $t_{0.975}=2.776$)

| Metric | Mean | Sample Std (`s`) | 95% CI | Target | Verdict |
|---|---:|---:|---:|---:|---|
| `hparam_val` Exact Match | 1.000000 | 0.000000 | `[1.000000, 1.000000]` | — | — |
| `hparam_val` Token Acc | 1.000000 | 0.000000 | `[1.000000, 1.000000]` | — | — |
| `final_test` Exact Match | 1.000000 | 0.000000 | `[1.000000, 1.000000]` | — | — |
| `final_test` Token Acc | 1.000000 | 0.000000 | `[1.000000, 1.000000]` | — | — |
| `ood_default` Exact Match | 0.999000 | 0.002236 | `[0.996224, 1.001776]` | — | — |
| `ood_default` Token Acc | 0.999604 | 0.000885 | `[0.998506, 1.000703]` | — | — |
| **`ood_test` `L=64` Exact Match** | **0.998000** | **0.002739** | **`[0.994600, 1.001400]`** | **>= 0.95** | **PASS** |
| `ood_test` `L=64` Token Acc | 0.999672 | 0.000514 | `[0.999034, 1.000309]` | — | — |
| **`ood_test` `L=128` Exact Match** | **0.996000** | **0.008944** | **`[0.984894, 1.007106]`** | **>= 0.90** | **PASS** |
| `ood_test` `L=128` Token Acc | 0.999508 | 0.001101 | `[0.998141, 1.000874]` | — | — |
| Wall Time per Seed (s) | 128.0524 | 5.046136 | `[121.7868, 134.3180]` | — | — |
| Peak RSS (MB) | 297.4960 | 12.464972 | `[282.0187, 312.9733]` | — | — |

## Notes

- Checkpoint selection used `hparam_val` only; `final_test` and `ood_test` were never used for selection.
- Even the lower bound of the 95% CI exceeds the target on both `L=64` (`0.9946 >= 0.95`) and `L=128` (`0.9849 >= 0.90`).
- Every individual seed passes both `L=64` and `L=128` thresholds independently.
