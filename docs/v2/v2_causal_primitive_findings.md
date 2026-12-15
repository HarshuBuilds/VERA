# VERA V2.0.2 CausalNode Primitive & Benchmark A–E Findings

**Version:** `2.0.2` (`src/vera/__init__.py`)  
**Experiment Runner:** [experiments/v2/run_v2_0_2_causal_bench.py](../../experiments/v2/run_v2_0_2_causal_bench.py)  
**Machine-Readable Artifacts:** [results/v2/v2.0.2/causal_comparison.json](../../results/v2/v2.0.2/causal_comparison.json), [results/v2/v2.0.2/causal_comparison.csv](../../results/v2/v2.0.2/causal_comparison.csv)  
**Model Selection Split:** Strictly `hparam_val` (never `final_test`)

---

## 1. The Four `CausalNode` Mechanisms

Implemented in [src/vera/models/causal.py](../../src/vera/models/causal.py) and integrated into `NodeModule` / `ComputationalGraph` ([src/vera/models/graph.py](../../src/vera/models/graph.py)) and `RecursiveCore` ([src/vera/models/core.py](../../src/vera/models/core.py)), `CausalNode(input_state, previous_state, context, direction)` provides vectorized, loop-free (zero Python `for l in range(L)` loops) directional and causal sequence recurrence preserving $(B, L, d) \to (B, L, d)$:

1. **`causal_gated`** (`direction` default: `forward`):
   - Projects input tokens via $W_{\text{val}}, W_{\text{gate}} \in \mathbb{R}^{d \times r}$ to compute $\tilde{x}_l = W_{\text{val}} x_l$ and forget gates $f_l = \sigma(W_{\text{gate}} x_l)$, then runs an $O(\log_2 L)$ Hillis-Steele associative prefix scan (`associative_gated_scan`):
     $$s_l = f_l \odot s_{l-1} + (1 - f_l) \odot \tilde{x}_l, \quad y_l = W_{\text{out}} s_l$$
   - Supports optional `previous_state` carry across recursive steps $t$, padding-aware identity carry on `attention_mask`, `zero_init_output()`, and exact Net2Wider rank widening (`widen_rank()`).

2. **`causal_gru`** (`direction` default: `forward`):
   - Low-rank bottleneck projection $W_{\text{in}} \in \mathbb{R}^{d \times r}$, fused C++ `nn.GRU(input_size=r, hidden_size=r, batch_first=True)` over valid sequence prefixes, and projection $W_{\text{out}} \in \mathbb{R}^{r \times d}$.
   - Highest per-token recurrent capacity (non-diagonal dense hidden-to-hidden transition $U_h \in \mathbb{R}^{r \times r}$ across all 3 GRU gates), at higher parameter, FLOP, and CPU latency cost.

3. **`causal_conv_scan`** (`direction` default: `forward`):
   - Two strictly left-padded depthwise `Conv1d` layers (`kernel_size=3`, dilations `1` and `2`, causal left-padding `(k-1)*dilation` with zero future leakage) followed by a `causal_gated` associative scan and $W_{\text{out}}$.
   - Captures local $n$-gram structure (receptive field $7$) before long-range diagonal state accumulation.

4. **`causal_bidir`** (`direction` default: `bidirectional`):
   - Splits rank $r$ into $r_{\text{fwd}} = \lfloor r/2 \rfloor$ and $r_{\text{bwd}} = r - r_{\text{fwd}}$ (with $r=24 \implies r_{\text{fwd}}=r_{\text{bwd}}=12$).
   - Runs independent forward and backward `associative_gated_scan` passes (reversing only valid non-padding prefixes via `_reverse_valid_tokens`) and concatenates $[s^{\text{fwd}}_l; s^{\text{bwd}}_l]$ before $W_{\text{out}} \in \mathbb{R}^{(r_{\text{fwd}} + r_{\text{bwd}}) \times d}$.
   - Exact same parameter count and analytical FLOPs as `causal_gated` while propagating information bidirectionally across the entire sequence in $O(\log_2 L)$ parallel tensor steps.

---

## 2. Isolated Primitive Overhead (`CausalNode` vs `token_conv_mix`)

Measured on CPU (`B=4, L=128`, `d=48, r=24` for `v2_cpu_small`, and analytical projections for `d=80, r=24` in `v2_cpu_medium`):

| Mechanism / NodeType | Params (`d=48, r=24`) | Analytical FLOPs / Token (`d=48`) | Isolated Latency (`B=4, L=128`, ms/sample) | Params (`d=80, r=24`) | Analytical FLOPs / Token (`d=80`) |
|---|---:|---:|---:|---:|---:|
| `token_conv_mix` *(V1)* | 2,616 | 5,040 | 0.8912 | — | — |
| `causal_gated` | 3,552 | 7,032 | 0.8230 | 5,888 | 11,640 |
| `causal_gru` | 5,976 | 11,664 | 5.5787 | 7,544 | 14,736 |
| `causal_conv_scan` | 3,936 | 7,632 | 1.7632 | 6,528 | 12,624 |
| `causal_bidir` | 3,552 | 7,032 | 1.1467 | 5,888 | 11,640 |

Key overhead takeaways:
- `causal_gated` and `causal_bidir` add only **+936 params** (`+35.8%` on that single node, ~`+984` total model params including norms/edges, ~`+4.2%` of a ~24k VERA model) over `token_conv_mix`, and `causal_gated` is slightly **faster** at `L=128` (`0.823 ms` vs `0.891 ms` per sample), while `causal_bidir` is `1.147 ms` (`4.86x` faster than `causal_gru` at `5.579 ms`).
- `causal_gru` costs `+3,360` params vs `token_conv_mix` (`+68.3%` node params vs `causal_gated`) and `4.86x` higher isolated CPU latency at `L=128` (`5.5787 ms` vs `1.1467 ms`).

---

## 3. Controlled Benchmark A–E Comparison (`v2_cpu_small`, Evolution Disabled)

Protocol: `configs/v2_cpu_small.yaml`, `seed=42`, 5-split (`1000/200/200/200/200`), `epochs=12`, `batch_size=64`, `lr=0.003`, `evolution.enabled=False`, `halting_mode=hybrid`, targeted OOD/tier evals at `128` samples. Total suite wall time: `1499.2s` (`25m 04s`), peak RSS: `393.36 MB`.

### 3.1 Aggregate Summary Across Benchmarks A–E (`hparam_val` Selection Ranking)

| Variant | Mean `hparam_val` Metric | Mean `hparam_val` EM | Mean `hparam_val` Loss | Mean `final_test` Metric / EM | Mean `ood_test` Metric / EM | Mean Active Params | Step FLOPs / Token | Mean Latency (ms/sample) | Mean Train Wall (s) | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`vera_causal_bidir`** *(Rank #1)* | **0.5175** | 0.2440 | **1.2466** | **0.5095** / 0.2330 | 0.3367 / 0.1340 | 25,118.6 | 38,496 | 1.006 | 44.0 | 377.6 |
| `vera_causal_gated` *(Rank #2)* | 0.4873 | 0.2250 | 1.3136 | 0.4794 / 0.2120 | **0.3389** / **0.1570** | 25,118.6 | 38,496 | 0.993 | 40.0 | 393.4 |
| `vera_causal_gru` *(Rank #3)* | 0.4767 | **0.2990** | 1.3606 | 0.4716 / **0.2790** | 0.3240 / 0.1440 | 27,542.6 | 43,128 | 1.065 | 52.0 | 387.8 |
| `vera_causal_conv_scan` *(Rank #4)* | 0.4580 | 0.1980 | 1.3738 | 0.4463 / 0.1800 | 0.2993 / 0.1240 | 25,502.6 | 39,096 | **0.923** | 43.6 | 383.4 |
| `vera_v1_graph` *(V1 baseline)* | 0.4165 | 0.1840 | 1.4880 | 0.3994 / 0.1730 | 0.3184 / 0.1580 | 24,134.6 | 36,360 | 0.978 | 40.4 | 387.9 |
| `static_recursive` *(baseline)* | 0.4545 | 0.1920 | 1.4216 | 0.4538 / 0.1790 | 0.2726 / 0.1220 | 27,600.6 | 55,201 | 0.713 | 28.7 | 384.8 |
| `small_gru` *(baseline)* | 0.5510 | 0.3880 | 1.2317 | 0.5564 / 0.3920 | 0.4078 / 0.3350 | 22,416.6 | 44,833 | 0.167 | 14.2 | 351.8 |

### 3.2 Per-Benchmark Breakdown (`hparam_val`, `final_test`, `ood_test`, Targeted Lengths)

| Benchmark | Variant | `hparam_val` Acc / EM | `final_test` Acc / EM | `ood_test` Acc / EM | Targeted Evals (EM) | Active Params | Step FLOPs / Sample | Latency (ms) |
|---|---|---|---|---|---|---|---|---|
| **A (`parity_cumulative`)** | `vera_causal_gated` | 0.7935 / 0.2300 | 0.8203 / 0.2400 | 0.5618 / 0.0000 | L64: 0.0000, L128: 0.0000 | 24,304 | 461,952 | 0.670 |
| **A (`parity_cumulative`)** | **`vera_causal_gru`** | **0.9497** / **0.7000** | **0.9477** / **0.6450** | **0.5956** / 0.0000 | L64: 0.0000, L128: 0.0000 | 26,728 | 517,536 | 1.289 |
| **A (`parity_cumulative`)** | `vera_causal_conv_scan` | 0.8140 / 0.2400 | 0.8321 / 0.2500 | 0.5533 / 0.0000 | L64: 0.0000, L128: 0.0000 | 24,688 | 469,152 | 0.891 |
| **A (`parity_cumulative`)** | `vera_causal_bidir` | 0.8442 / 0.3250 | 0.8625 / 0.3500 | 0.5583 / 0.0000 | L64: 0.0000, L128: 0.0000 | 24,304 | 461,952 | 0.997 |
| **A (`parity_cumulative`)** | `vera_v1_graph` | 0.6866 / 0.0750 | 0.6626 / 0.0800 | 0.5360 / 0.0000 | L64: 0.0000, L128: 0.0000 | 23,320 | 436,320 | 1.070 |
| **A (`parity_cumulative`)** | `static_recursive` | 0.7331 / 0.1450 | 0.7499 / 0.1000 | 0.5736 / 0.0400 | L64: 0.0000, L128: 0.0000 | 26,786 | 642,864 | 0.468 |
| **A (`parity_cumulative`)** | `small_gru` | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | L64: 1.0000, L128: 1.0000 | 21,602 | 518,448 | 0.150 |
| **B (`balanced_parens`)** | **`vera_causal_gated`** | **0.7800** / **0.7800** | 0.7000 / 0.7000 | 0.6950 / 0.6950 | L64: 0.6250, L128: 0.6875 | 24,449 | 538,944 | 1.015 |
| **B (`balanced_parens`)** | `vera_causal_gru` | 0.6750 / 0.6750 | 0.6500 / 0.6500 | 0.6500 / 0.6500 | L64: 0.5000, L128: 0.5625 | 26,873 | 603,792 | 1.008 |
| **B (`balanced_parens`)** | `vera_causal_conv_scan` | 0.6650 / 0.6650 | 0.5500 / 0.5500 | 0.5400 / 0.5400 | L64: 0.4688, L128: 0.4688 | 24,833 | 547,344 | 0.857 |
| **B (`balanced_parens`)** | `vera_causal_bidir` | 0.7550 / 0.7550 | 0.6750 / 0.6750 | 0.5700 / 0.5700 | L64: 0.5703, L128: 0.6406 | 24,449 | 538,944 | 0.975 |
| **B (`balanced_parens`)** | `vera_v1_graph` | 0.7450 / 0.7450 | 0.7050 / 0.7050 | **0.7050** / **0.7050** | L64: 0.6328, L128: 0.7031 | 23,465 | 509,040 | 0.722 |
| **B (`balanced_parens`)** | `static_recursive` | 0.7200 / 0.7200 | 0.6750 / 0.6750 | 0.5050 / 0.5050 | L64: 0.5000, L128: 0.4844 | 26,931 | 754,068 | 0.459 |
| **B (`balanced_parens`)** | `small_gru` | 0.7850 / 0.7850 | 0.8200 / 0.8200 | 0.5600 / 0.5600 | L64: 0.5391, L128: 0.5156 | 21,747 | 608,916 | 0.150 |
| **C (`sorting`)** | `vera_causal_gated` | 0.4411 / 0.0000 | 0.4549 / 0.0000 | 0.1705 / 0.0000 | L32: 0.0000, L64: 0.0000 | 26,050 | 423,456 | 0.729 |
| **C (`sorting`)** | `vera_causal_gru` | 0.3553 / 0.0000 | 0.3759 / 0.0000 | 0.1309 / 0.0000 | L32: 0.0000, L64: 0.0000 | 28,474 | 474,408 | 0.890 |
| **C (`sorting`)** | `vera_causal_conv_scan` | 0.4281 / 0.0000 | 0.4617 / 0.0100 | 0.1535 / 0.0000 | L32: 0.0000, L64: 0.0000 | 26,434 | 430,056 | 0.818 |
| **C (`sorting`)** | **`vera_causal_bidir`** | **0.5849** / **0.0350** | **0.6051** / **0.0350** | **0.2818** / 0.0000 | L32: 0.0000, L64: 0.0000 | 26,050 | 423,456 | 0.814 |
| **C (`sorting`)** | `vera_v1_graph` | 0.3316 / 0.0000 | 0.3564 / 0.0000 | 0.1078 / 0.0000 | L32: 0.0000, L64: 0.0000 | 25,066 | 399,960 | 0.662 |
| **C (`sorting`)** | `static_recursive` | 0.3998 / 0.0050 | 0.4213 / 0.0200 | 0.0610 / 0.0000 | L32: 0.0000, L64: 0.0000 | 28,532 | 627,704 | 0.424 |
| **C (`sorting`)** | `small_gru` | 0.5390 / 0.0250 | 0.5719 / 0.0500 | 0.1854 / 0.0000 | L32: 0.0000, L64: 0.0000 | 23,348 | 513,656 | 0.166 |
| **D (`sequence_copy_reverse`)** | **`vera_causal_gated`** | **0.3070** / 0.0000 | **0.3015** / 0.0000 | **0.1770** / 0.0000 | L64: 0.0000, L128: 0.0000 | 25,226 | 769,920 | 1.787 |
| **D (`sequence_copy_reverse`)** | `vera_causal_gru` | 0.2834 / 0.0000 | 0.2842 / 0.0000 | 0.1733 / 0.0000 | L64: 0.0000, L128: 0.0000 | 27,650 | 862,560 | 1.213 |
| **D (`sequence_copy_reverse`)** | `vera_causal_conv_scan` | 0.2977 / 0.0000 | 0.2974 / 0.0000 | 0.1694 / 0.0000 | L64: 0.0000, L128: 0.0000 | 25,610 | 781,920 | 1.028 |
| **D (`sequence_copy_reverse`)** | `vera_causal_bidir` | 0.2982 / 0.0000 | 0.3000 / 0.0000 | 0.1735 / 0.0000 | L64: 0.0000, L128: 0.0000 | 25,226 | 769,920 | 1.393 |
| **D (`sequence_copy_reverse`)** | `vera_v1_graph` | 0.2193 / 0.0000 | 0.1929 / 0.0000 | 0.1581 / 0.0000 | L64: 0.0000, L128: 0.0000 | 24,242 | 727,200 | 1.322 |
| **D (`sequence_copy_reverse`)** | `static_recursive` | 0.3295 / 0.0000 | 0.3281 / 0.0050 | 0.1585 / 0.0000 | L64: 0.0000, L128: 0.0000 | 27,708 | 1,108,320 | 1.642 |
| **D (`sequence_copy_reverse`)** | `small_gru` | 0.3010 / 0.0000 | 0.3000 / 0.0000 | 0.1784 / 0.0000 | L64: 0.0000, L128: 0.0000 | 22,524 | 900,960 | 0.273 |
| **E (`modular_arithmetic`)** | `vera_causal_gated` | 0.1150 / 0.1150 | **0.1200** / **0.1200** | 0.0900 / 0.0900 | 3-op: 0.1016, 5-op: 0.0547 | 25,564 | 230,976 | 0.761 |
| **E (`modular_arithmetic`)** | **`vera_causal_gru`** | **0.1200** / **0.1200** | 0.1000 / 0.1000 | 0.0700 / 0.0700 | 3-op: 0.0547, 5-op: 0.0625 | 27,988 | 258,768 | 0.927 |
| **E (`modular_arithmetic`)** | `vera_causal_conv_scan` | 0.0850 / 0.0850 | 0.0900 / 0.0900 | 0.0800 / 0.0800 | 3-op: 0.1016, 5-op: 0.0469 | 25,948 | 234,576 | 1.021 |
| **E (`modular_arithmetic`)** | `vera_causal_bidir` | 0.1050 / 0.1050 | 0.1050 / 0.1050 | **0.1000** / **0.1000** | 3-op: 0.0781, 5-op: 0.0391 | 25,564 | 230,976 | 0.852 |
| **E (`modular_arithmetic`)** | `vera_v1_graph` | 0.1000 / 0.1000 | 0.0800 / 0.0800 | 0.0850 / 0.0850 | 3-op: 0.0625, 5-op: 0.0312 | 24,580 | 218,160 | 1.112 |
| **E (`modular_arithmetic`)** | `static_recursive` | 0.0900 / 0.0900 | 0.0950 / 0.0950 | 0.0650 / 0.0650 | 3-op: 0.1172, 5-op: 0.0703 | 28,046 | 336,552 | 0.572 |
| **E (`modular_arithmetic`)** | `small_gru` | 0.1300 / 0.1300 | 0.0900 / 0.0900 | 0.1150 / 0.1150 | 3-op: 0.1016, 5-op: 0.0234 | 22,862 | 274,344 | 0.094 |

---

## 4. Key Insights & Why `causal_bidir` + `allowed_node_types` Were Selected

1. **Every `CausalNode` Mechanism Beats `vera_v1_graph` Under Controlled Evaluation:**
   - `vera_v1_graph` (replacing `CausalNode` with `token_conv_mix`) averaged `0.4165` on `hparam_val` across Benchmarks A–E (`1.4880` loss).
   - All four `CausalNode` variants beat `vera_v1_graph`: `vera_causal_conv_scan` (`0.4580`, `+0.0415`), `vera_causal_gru` (`0.4767`, `+0.0602`), `vera_causal_gated` (`0.4873`, `+0.0708`), and `vera_causal_bidir` (`0.5175`, **`+0.1010` / `+24.2%` relative**).

2. **Why `causal_bidir` Won Overall Default Selection (`init_node_types`):**
   - **Highest `hparam_val` primary metric (`0.5175`) and lowest `hparam_val` loss (`1.2466`)** across Benchmarks A–E.
   - **Massive sorting breakthrough (Benchmark C):** `vera_causal_bidir` hit `0.5849` `hparam_val` accuracy (`0.6051` `final_test`), outperforming not only `vera_v1_graph` (`0.3316`), `static_recursive` (`0.3998`), and all unidirectional causal variants (`0.3553`–`0.4411`), but also **`small_gru` (`0.5390` `hparam_val`, `0.5719` `final_test`)** and achieving the highest OOD sorting token accuracy (`0.2818` vs `0.1854` for `small_gru`). Bidirectional prefix-suffix scans match sorting's global rank-order comparisons naturally.
   - **Equal parameter/FLOP footprint to `causal_gated`:** `25,118.6` mean active params and `38,496` step FLOPs/token (`1.006 ms/sample` mean latency).

3. **Complementary Strengths of `causal_gated` and `causal_gru` (`allowed_node_types`):**
   - **`causal_gated`** (`hparam_val` rank #2 at `0.4873`) led causal variants on `balanced_parens` (`0.7800` `hparam_val`, `0.6875` `L=128` OOD) and `sequence_copy_reverse` (`0.3070` `hparam_val`, beating `small_gru`'s `0.3010`), with the lowest causal training wall time (`40.0s`).
   - **`causal_gru`** (`hparam_val` rank #3 at `0.4767`, highest `hparam_val` EM `0.2990`) dramatically boosted `parity_cumulative` (`0.9497` `hparam_val` token acc / `0.7000` EM vs `0.6866` / `0.0750` for `vera_v1_graph`) because XOR parity requires non-diagonal hidden-state mixing across steps—though its `5.58 ms` `L=128` node latency and `0.3553` sorting score make it better suited as an evolution-selectable node than the universal default.
   - Accordingly, `configs/v2_cpu_small.yaml` and `configs/v2_cpu_medium.yaml` initialize graphs with `[low_rank_ffn, causal_bidir, global_ctx_mix, glu_mlp]` and list `[low_rank_ffn, causal_bidir, global_ctx_mix, glu_mlp, causal_gated, causal_gru, token_conv_mix, causal_conv_scan]` in `allowed_node_types` so `SelfEvolutionController` prioritizes recruiting `causal_gated` first (then `causal_gru`) when tasks benefit from additional directional recurrence.

4. **Remaining Gaps Entering `V2.0.3`–`V2.0.5`:**
   - **OOD Length Generalization on `parity_cumulative` & `sequence_copy_reverse`:** Under the 12-epoch, 1000-sample, non-curriculum ablation, `vera_causal_*` achieved `0.0000` exact match on `L=64/128` parity (whereas `small_gru` reached `1.0000`), and `0.0000` on `L=64/128` copy/reverse. Diagnosed causes: (a) `causal_gated`/`causal_bidir` use elementwise diagonal gates (cannot implement exact 2-state XOR flip without multi-step `NodeModule` mixing across `T`), (b) `T_max=6` / `ood_t_max=32` under fixed short budgets without length curriculum (`V2.0.5`), and (c) `modular_arithmetic` remains near chance (`0.105–0.120`) without operator-count curriculum (`V2.0.5`).
   - **Compute Savings Still `0%–3.3%`:** `mean_steps` stayed at `5.80–6.00` across all `VERAModel` runs (`0.0%–3.33%` savings vs `T_max=6`), confirming V1 Audit A2 (`e_step(t)` coupling prevents convergence halting—targeted in `V2.0.4`).
