# VERA `V2.0.8` Failure Analysis & Experiment Matrix

**Baseline Audited:** Branch `v2` at tag `v2.0.7` (commit `21441d3`)  
**Release Gate Evidence:** [`results/v2/release_gate.json`](../../results/v2/release_gate.json) (`8/14` gates `PASS` [G7–G14], `6/14` gates `NOT MET` [G1–G6])  
**Primary Sources:** [`v2.0.0_release_gate.md`](versions/v2.0.0_release_gate.md), [`v2_final_report.md`](v2_final_report.md), [`v2_cpu_small.yaml`](../../configs/v2_cpu_small.yaml), [`v2_cpu_medium.yaml`](../../configs/v2_cpu_medium.yaml), `src/vera/models/{causal,graph,core,vera_model}.py`, `src/vera/data/{tasks,verifiers,curriculum}.py`, `src/vera/training/{trainer,losses}.py`.

---

## 1. Executive Summary & Critical Budget Mismatch

VERA V2 (`vera_v2_full`) passes all engineering, rigor, memory, test-suite, documentation, and git-hygiene gates (**G7–G14**) and ranks **#1 of 4** models across all aggregate 5-seed metrics (`ID PM 0.5979`, `ID EM 0.3510`, `OOD PM 0.4558`, `OOD EM 0.2593`). However, all 6 strict OOD exact-match gates (**G1–G6**) are **`NOT MET`**.

A critical **configuration-vs-execution mismatch** was identified immediately:

| Parameter | `v2_cpu_small.yaml` | `v2_cpu_medium.yaml` | Actual 5-Seed Gate Run (`v2_final_report.md`) |
|---|---:|---:|---:|
| `train_samples` | `2000` | `5000` | **`800`** |
| `evo_val` / `hparam_val` | `300` / `300` | `500` / `500` | `200` / `200` |
| `final_test` / `ood_test` | `500` / `500` | `1000` / `1000` | `200` / `200` |
| `epochs` | `20` | `30` | **`10`** |
| `hidden_dim` | `48` | `80` | `48` |
| `default_rank` / `max_rank` | `24` / `48` | `24` / `80` | `24` / `48` |
| `t_max` (ID) / `ood_t_max` | `6` / `32` | `8` / `32` | `6` / `32` |
| `init_node_types` | `low_rank_ffn, causal_bidir, global_ctx_mix, glu_mlp` | `low_rank_ffn, causal_bidir, global_ctx_mix, glu_mlp` | `causal_gru, causal_bidir, causal_gated, global_ctx_mix` |

The gate run used only **40%** of `v2_cpu_small`'s configured training samples (`800` vs `2000`) and **50%** of its epochs (`10` vs `20`), and only **16%** of `v2_cpu_medium`'s samples (`800` vs `5000`) and **33%** of its epochs (`10` vs `30`).

---

## 2. Gate-by-Gate Root-Cause Diagnosis (G1–G6)

### **G1: `parity_cumulative` (Benchmark A)**
- **Measured vs Threshold:** `L=64` **`0.6180 ± 0.5204`** (gap `-0.3320` vs `>=0.95`); `L=128` **`0.4370 ± 0.6168`** (gap `-0.4630` vs `>=0.90`).
- **Per-Seed Pattern:** Extreme bimodality — `L=64`: `[0.73, 1.00, 0.265, 1.00, 0.095]`; `L=128`: `[0.195, 0.95, 0.035, 1.00, 0.005]`.
- **Root-Cause Axes:**
  - *Underfitting vs Overfitting:* ID EM is `1.0000 ± 0.0000` for every seed. This is **OOD length-generalization instability (shortcut learning / variance)**, not ID underfitting.
  - *Training duration / sample count:* `800` samples and `10` epochs (`250` optimizer steps) allow seeds to settle into either exact carry-state XOR or fragile length-dependent shortcuts.
  - *Dataset / target encoding:* Clean; `verify_cumulative_parity` in `src/vera/data/verifiers.py` validates exact running XOR (`vocab_size=3`, `output_dim=2`, `pad_token_id=2`, `pos_mode="1d"`).
  - *Loss suitability:* Token-level masked CE in `TaskLossAdapter._sequence_loss` (`src/vera/training/losses.py`) is well-suited for prefix parity.
  - *Gradient propagation & recursive computation:* `associative_gated_scan` (`src/vera/models/causal.py`) is $O(\log L)$ and exact for diagonal gated carry; however, persistent `global_ctx_mix` pooling computes a length-normalized mean `(h * mask_exp).sum(1) / denom` (`src/vera/models/graph.py:261-265`), which drifts across $L=16 \to 64 \to 128$.
  - *Causal topology & structural evolution:* Evolution helps massively (`+19.20 pt` OOD EM over `no_evo`), but `init_node_types` keeps `global_ctx_mix` alive when it can introduce length drift.
  - *Parameter budget:* Active params `35,116.6` (`<=100k`). Adequate capacity; the issue is inductive bias and seed stability, not width.

### **G2: `balanced_parens` (Benchmark B)**
- **Measured vs Threshold:** `L=64` **`0.6330 ± 0.0906`** (gap `-0.2670` vs `>=0.90`); `L=128` **`0.6010 ± 0.1147`** (gap `-0.1990` vs `>=0.80`).
- **Per-Seed Pattern:** Tightly clustered and consistent (`L=64`: `[0.64, 0.62, 0.74, 0.535, 0.63]`).
- **Root-Cause Axes:**
  - *Underfitting vs Overfitting:* Clear **ID underfitting** (`ID EM 0.7720 ± 0.0799`), which caps OOD performance.
  - *Training duration / sample count:* `800` samples with hard negatives across 3 curriculum stages (`max_epochs_in_stage` 4/5/100 in `src/vera/data/curriculum.py`) never reaches the `deep` stage meaningfully within `10` total epochs.
  - *Dataset / target encoding:* Clean; `verify_dyck2` in `src/vera/data/verifiers.py` verifies exact stack automaton validity (`vocab_size=5`, `output_dim=2`, `TaskMode.SEQ_CLS`).
  - *Loss suitability:* Pooled binary CE (`TaskLossAdapter._pooled_loss`) is appropriate, but **masked attention pooling** in `Decoder.forward` (`src/vera/models/core.py:238-246`) averages over all positions rather than tracking exact stack-top / violation positions.
  - *Gradient propagation & recursive computation:* No explicit stack/LIFO primitive; `causal_gated` and `causal_gru` must approximate a nested Dyck-2 counter/stack inside `hidden_dim=48` / `rank=24`.
  - *Causal topology & structural evolution:* Evolution gives `+7.50 pt` ID EM / `+2.80 pt` OOD EM over `no_evo`, confirming extra causal capacity helps.
  - *Parameter budget:* Active params `42,144.4`. Both `hidden_dim=48` and `800` samples are tight for exact Dyck-2 stack simulation.

### **G3: `sorting` (Benchmark C)**
- **Measured vs Threshold:** `L=32` **`0.0000 ± 0.0000`** (gap `-0.8500` vs `>=0.85`); `L=64` **`0.0000 ± 0.0000`** (gap `-0.7500` vs `>=0.75`).
- **Per-Seed Pattern:** All 5 seeds achieve `0.0000` OOD EM (`ID EM 0.0680 ± 0.0312`, `ID PM 0.6499`, `OOD PM 0.2791`, `OOD T=10.07`).
- **Root-Cause Axes:**
  - *Underfitting vs Overfitting:* Severe **structural underfitting** across **all 4 model families** (`small_gru` ID PM `0.5013` / OOD PM `0.1781`; `static_recursive` `0.3986` / `0.1160`).
  - *Training duration / sample count:* `800` samples across `20` integer tokens (`vocab_size=21`) is far too sparse to learn general permutation sorting.
  - *Dataset / target encoding:* Clean; `verify_sorting` (`src/vera/data/verifiers.py:126-149`) checks non-decreasing order and `Counter(inp) == Counter(tgt)`.
  - *Loss suitability:* Token-level CE (`_sequence_loss`) penalizes single-slot mismatches independently; it provides no pairwise ordering or permutation-consistency signal.
  - *Gradient propagation & recursive computation:* Without a compare-and-swap or differentiable attention/pointer routing primitive, local/gated scans (`causal_gru`, `causal_gated`, `causal_bidir`) cannot perform $O(L \log L)$ or iterative bubbling swaps cleanly across long spans.
  - *Causal topology & structural evolution:* Evolution provides the largest relative gain here (`+9.56 pt` ID PM over `no_evo`), hitting `active_params = 44,465.8` (highest of all tasks), yet still lacks sorting inductive bias.
  - *Parameter budget:* `v2_cpu_small` (`hidden_dim=48`, `t_max=6`) cannot complete enough comparison passes for `L=32/64`.

### **G4: `sequence_copy_reverse` (Benchmark D)**
- **Measured vs Threshold:** `L=64` **`0.0000 ± 0.0000`** (gap `-0.9500` vs `>=0.95`); `L=128` **`0.0000 ± 0.0000`** (gap `-0.9000` vs `>=0.90`).
- **Per-Seed Pattern:** All 5 seeds achieve `0.0000` EM both ID and OOD (`ID PM 0.2948`, `OOD PM 0.1802`).
- **Root-Cause Axes:**
  - *Underfitting vs Overfitting:* Complete **ID & OOD failure** across all 4 models (`small_gru` `0.2894 / 0.1769`; `static_recursive` `0.3007 / 0.1528`), near random chance over 8 payload tokens (`2..9`).
  - *Training duration / sample count:* `800` samples is insufficient to simultaneously learn mode-conditioned routing (`mode=0` copy vs `mode=1` reverse) and cross-`SEP` alignment.
  - *Dataset / target encoding:* Clean; `verify_copy_reverse` (`src/vera/data/verifiers.py:151-202`) checks `MODE`, `SEP=10`, `MASK=11`, and exact `target_mask` strictly on output slots.
  - *Loss suitability:* Masked token CE (`_sequence_loss`) is appropriate because `target_mask` isolates only the output `MASK` positions.
  - *Gradient propagation & recursive computation:* Fundamental **no-content-addressing bottleneck**. The model uses `causal_gru`/`causal_gated`/`causal_bidir` with **no attention or pointer mechanism**. Copying or reversing a payload of length `L=64/128` through a fixed-width `rank=24` recurrent state exceeds its information capacity (pigeonhole bottleneck: `L * 3 bits` > `rank * float_precision` under gradient noise).
  - *Causal topology & structural evolution:* Evolution has zero effect (`0.2948` vs `0.2946` ID PM). Adding more non-pointer nodes cannot bypass the recurrent state bottleneck.
  - *Parameter budget:* Increasing `hidden_dim` alone (`48 -> 80`) helps only marginally unless a cross-sequence attention/pointer primitive is added.

### **G5: `modular_arithmetic` (Benchmark E)**
- **Measured vs Threshold:** `3-op` **`0.0870 ± 0.0143`** (gap `-0.8130` vs `>=0.90`); `5-op` **`0.0940 ± 0.0276`** (gap `-0.7060` vs `>=0.80`).
- **Per-Seed Pattern:** Stuck at chance level (`1/13 ≈ 0.0769`) across all 4 models (`vera_v2_full` ID EM `0.0850`, `small_gru` `0.0900`).
- **Root-Cause Axes:**
  - *Underfitting vs Overfitting:* Complete **optimization collapse / chance plateau** plus **premature adaptive halting**.
  - *Training duration / sample count:* `800` samples for 3-op/5-op expressions mod 13 with `*` precedence over `+`/`-` (`17` vocab tokens, `13` classes) is severely data-starved.
  - *Dataset / target encoding:* Clean; `_ModularExprParser` (`src/vera/data/verifiers.py:205-248`) implements exact recursive-descent precedence parsing.
  - *Loss suitability:* Pooled 13-way CE (`_pooled_loss`) gives flat gradients when representations collapse; no intermediate-expression or operator-precedence supervision is present.
  - *Gradient propagation & recursive computation:* **Critical halting failure:** `vera_v2_full` halts at **`T = 2.012`** (exact `t_min=2`, `66.47%` savings) in ID and **`T = 2.02`** in OOD! Because the output logits collapse near uniform/static values with low state delta, `eps_state=0.14` triggers premature convergence halting before multi-step evaluation can happen.
  - *Causal topology & structural evolution:* No AST/precedence primitive; flat masked attention pooling (`Decoder.forward`) discards operator-operand ordering structure.
  - *Parameter budget:* `v2_cpu_small` (`hidden_dim=48`, `800` samples, `10` epochs) never breaks symmetry out of chance plateau.

### **G6: `grid_symbolic` (Benchmark F)**
- **Measured vs Threshold:** `4x4` **`0.2120 ± 0.0455`** (cell `0.7924`, gap `-0.0380` vs `>=0.25`); `6x6` **`0.1640 ± 0.0368`** (cell `0.7121`, gap `-0.0860` vs `>=0.25`).
- **Per-Seed Pattern:** Tightest gap to passing! Seed `456` already hits **`0.2600`** on `4x4` (above `0.25`).
- **Root-Cause Axes:**
  - *Underfitting vs Overfitting:* Mild underfitting — all 4 models achieve nearly identical cell accuracy (`~0.7854` ID, `~0.7080` OOD), indicating they learn the local/position regimes but miss global/BFS cells.
  - *Training duration / sample count:* `800` samples and `10` epochs with `4` mixed regimes (`local`, `position`, `global`, `BFS`). With `2000–5000` samples and `20–30` epochs, `4x4` is very likely to cross `>=0.25` immediately.
  - *Dataset / target encoding:* Clean; `pos_mode="2d"` with 2D sinusoidal encoding (`src/vera/models/core.py:89-115`) is correctly enabled.
  - *Loss suitability:* Cell-level CE optimizes cell accuracy (`0.7924`) rather than exact-grid match (`0.2120`), where a single wrong BFS cell drops EM to `0`.
  - *Gradient propagation & recursive computation:* Flattening a 2D grid into a 1D sequence for `causal_gru`/`causal_bidir` distorts 2D Manhattan neighborhoods; no 2D Conv or 2D neighborhood message-passing node exists in `NodeType` (`src/vera/models/graph.py:23-34`).
  - *Causal topology & structural evolution:* Evolution is essentially flat (`0.7854` vs `0.7854` ID PM), halting early at `T=3.93`.
  - *Parameter budget:* Active params `36,064.0`. Very close to threshold even at `v2_cpu_small`!

---

## 3. V2.0.8 Experiment Matrix (Experiments A–H)

Each experiment isolates **one concrete, falsifiable hypothesis** with exact dataset sizes and CPU feasibility estimates (single-seed screen ~1–8 min on 4-core CPU; 5-seed confirmation only for winners).

| Exp | Target Gates | Isolated Variable | Dataset Size (`train`) | Epochs / Profile | Expected Effect & Falsifiable Criterion | CPU Feasibility |
|---|---|---|---|---|---|---|
| **A** | G1–G6 | **Config-budget alignment** (fix `800`/`10` mismatch vs `v2_cpu_small.yaml`) | `2000` | `20` / `v2_cpu_small` | Quantifies pure sample+epoch gain; expect G6 `4x4 >= 0.25` and G1/G2 `+5–15 pt`. | **High** (~6 min / 1-seed all 6 tasks) |
| **B** | G1–G6 | **Sample scaling sweep** (isolate `N` at fixed `epochs=20`, `v2_cpu_small`) | `800` vs `2000` vs `5000` vs `10000` | `20` / `v2_cpu_small` | Separates data-starvation (G2, G5, G6) from architectural limits (G3, G4). Expect G3/G4 to remain `<0.05` even at `10000`. | **Medium** (~12 min / task at `N=10k`) |
| **C** | G1 | **Prune/disable `global_ctx_mix` on `parity_cumulative`** (remove mean-drift source) | `2000` | `20` / `v2_cpu_small` | Reduces seed variance (`std`) on `L=64/128`; target `L=64 >= 0.95`, `L=128 >= 0.90` across 5 seeds. | **High** (~2 min / 5-seed) |
| **D** | G5 | **Halting floor & `eps_state` fix** (`eps_state: 0.14 -> 0.02`, `FIXED(T=6)` vs `hybrid`) | `5000` | `30` / `v2_cpu_small` | Prevents premature `T=2.01` collapse on `modular_arithmetic`; falsifies whether halting caused the chance plateau. | **High** (~4 min / 1-seed) |
| **E** | G1–G6 | **Parameter budget (`v2_cpu_small` vs `v2_cpu_medium`)** (`hidden_dim: 48 -> 80`, `t_max: 6 -> 8`) | `5000` | `30` / `v2_cpu_medium` | Tests whether width+depth breaks G2/G5/G6 plateaus while staying `<=250k` total params. | **Medium** (~15 min / 1-seed all 6 tasks) |
| **F** | G4, G3 | **Lightweight 1D Causal Attention / Pointer Node** (new `NodeType`) | `5000` | `20` / `v2_cpu_small` | Breaks the recurrent pigeonhole bottleneck; target G4 `L=64 >= 0.80` (vs `0.0000`) and G3 `L=32 > 0.20`. | **Medium** (~8 min / 1-seed) |
| **G** | G2 | **Stack-aware / final-state readout + curriculum stage duration** | `5000` | `30` / `v2_cpu_small` | Replaces mean attention pooling with explicit last-valid/max-pool readout; target G2 `L=64 >= 0.85`. | **High** (~5 min / 1-seed) |
| **H** | G6 | **2D Depthwise Conv / 4-Neighbor Message-Passing Node** | `2000` / `5000` | `20` / `v2_cpu_small` | Directly encodes 2D Manhattan BFS propagation; target G6 `4x4 >= 0.45`, `6x6 >= 0.35` exact-grid match. | **High** (~4 min / 1-seed) |

---

## 4. Recommended Execution Order for `V2.0.8`

1. **Immediate (Zero Architecture Change):** Run **Experiments A, C, and D** first to recover all low-hanging gains from the `800`/`10` mismatch, `global_ctx_mix` drift (G1), and premature `T=2.01` halting (G5).
2. **Scaling Check:** Run **Experiment B** (`800 -> 2000 -> 5000 -> 10000`) and **Experiment E** (`v2_cpu_medium`) to cleanly separate budget limits from missing inductive biases.
3. **Targeted Primitives (High Impact):** Implement and ablate **Experiment F** (pointer/attention for G3/G4), **Experiment G** (G2), and **Experiment H** (2D BFS node for G6).
4. **Honest Re-Gate:** Re-run the full 5-seed release gate only after single-seed screens show clear, repeatable wins on G1–G6.
