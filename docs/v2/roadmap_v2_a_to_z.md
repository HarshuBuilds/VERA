# VERA V2 A-to-Z Research & Engineering Roadmap (`V2.0.1` $\to$ `V2.0.0`)

**Project:** Variable-structure Evolving Recursive Architecture (VERA) — Version 2  
**Branch:** `v2` (branched from `v1.0.0` tag `6bdde9341617da948e5556addb7d753f4f3bca9c` / commit `8f6f97580cc15bdf453e2847923740927ccf2f35`)  
**Target Environment:** Consumer CPU-only (`Windows-11-10.0.26200-SP0 AMD64`, `Intel Core i7-10510U` 4C/8T, `7.79 GiB` RAM, Python `3.13.14`, PyTorch `2.12.0+cpu`, `CUDA=False`, `float32`)  
**Hard Resource Ceilings:** Active/total parameters $\le 250{,}000$ (preferred active $\le 100{,}000$), peak process RSS $\le 1.0\text{ GB}$, `num_threads=4`, `interop_threads=1`, `num_workers=0`.  
**Frozen V1 Baseline Reference:** [results/v2/v1_freeze_manifest.json](../../results/v2/v1_freeze_manifest.json) and [docs/v2/v1_baseline_audit.md](./v1_baseline_audit.md).

---

## 1. Executive Objectives & V1 Audit Carry-Forward

VERA V1 (`v0.0.1` $\to$ `v1.0.0`) proved CPU-first deterministic execution (`99/99` tests passing, peak RSS `88.3–417.5 MB`), exact function-preserving growth (`|delta_val_loss| <= 5e-8`), AdamW optimizer-state preservation across mutations, rollback-protected evolution beating random growth (`+11.45 pts` on `parity_cumulative`), and `7.93%–11.00%` adaptive compute savings on `grid_symbolic`.

However, the V1 audit ([docs/v2/v1_baseline_audit.md](./v1_baseline_audit.md)) surfaced **12 concrete engineering and scientific gaps** that VERA V2 resolves systematically across `V2.0.1` $\to$ `V2.0.0`:

| Audit ID | V1 Verified Discrepancy / Limitation | V2 Resolution Target |
|---|---|---|
| **A1** | `SmallGRUBaseline` beat `VERAModel` on all 4 V1 benchmark tasks (`0.9105` vs `0.7565` parity; `0.4969` vs `0.2944` sorting; `0.8233` vs `0.7333` parens) because `NodeModule` lacks a directional/causal recurrence primitive. | **`V2.0.2`**: Introduce `CausalNode(input_state, previous_state, context, direction)` and vectorized CPU scan primitives inside `ComputationalGraph`. |
| **A2** | `e_step(t)` is added directly into `s_t = step_norm(h_t + u + e_step(t))`, preventing fixed-point convergence ($r_t < 0.02$) and pinning sequential tasks to `T_max = 6.00` (`0%` savings). `PonderHaltingHead` uses `(step_idx+1)/t_max` instead of $r_t$ from `docs/mathematical_model.md`. | **`V2.0.4`**: Decouple `e_step(t)` from convergence measurement, condition halting on state residual $r_t$ + output stability + confidence, and fix `CONVERGENCE` training/eval paths. |
| **A3** | `SelfEvolutionController._run_trial_steps` uses `loss_adapter.compute_loss` without `compute_ponder_task_loss`; `ArchitectureScorer.compute_budget` hardcodes `64` tokens against trailing batch `last_tokens`. | **`V2.0.3` / `V2.0.4`**: Normalize `compute_budget` by actual evaluated token count and propagate `ponder_kl_loss` in trial fine-tuning. |
| **A4** | `benchmarks.py` caches `graph_obj = getattr(model, "graph", None)` before `trainer.fit()`, logging stale `final_nodes=4 / final_edges=12` after `_restore_snapshot()` replaces `model.core.graph`. | **`V2.0.1` / `V2.0.3`**: Always read `model.graph` dynamically post-fit; add regression test for `final_nodes`/`final_edges`. |
| **A5** | `OptimizerStatePreserver.apply_to_optimizer` collapses multiple `param_groups` into `saved_groups[0]`. | **`V2.0.3`**: Preserve per-group hyperparameters and stable parameter membership across multi-group optimizers. |
| **A6** | Only 4 splits exist (`train/val/test/ood_test`); `SelfEvolutionController` probes/scores on the same `val` split used for `best.pt` selection; `ood_test` skips hash partitioning. | **`V2.0.1`**: Enforce strict **5-split isolation** (`train`, `evo_val`, `hparam_val`, `final_test`, `ood_test`) with `generator_version` + `dataset_sha256` + hash partitioning. |
| **A7** | `v1.0.0` dropped `modular_arithmetic` (`~8%` chance in `v0.1–v0.3`), `sequence_copy_reverse`, and `ood_length_gen`; `TaskMode.TABULAR` was unexercised. | **`V2.0.1` / `V2.0.5`**: Canonical V2 Benchmark Suite (**Benchmarks A–F**) + curriculum schedules up to $L=128$ (+ tabular 2-arg smoke check). |
| **A8** | Zero runs executed `configs/cpu_medium.yaml`; `UnrolledResNet` at `d=96` hits `~549k–553k` params (`>250k` cap), and `MLPBaseline` (`~43k`) / `UnrolledResNet` (`~107k`) on `cpu_small` violated `param_match_tolerance=0.10`. | **`V2.0.1`**: Introduce `configs/v2_cpu_small.yaml` and `configs/v2_cpu_medium.yaml` with calibrated baseline widths/depths strictly `<= 250k` (preferred `<= 100k` active). |
| **A9** | `v0.2.0`/`v0.3.0` checkpoints fail `inspect-ckpt` in `v1.0.0` under `CHECKPOINT_SCHEMA_VERSION="1.0"`; `checkpoint.py` omits `SmallGRUBaseline` and `SmallTransformerBaseline`. | **`V2.0.1`**: Bump `CHECKPOINT_SCHEMA_VERSION = "2.0"`, add V1 backward-compatibility loader/migration helper, and register all baseline classes. |
| **A10** | `run_v1_final_suite.py` silently overrode config `epochs`, `lr`, `batch_size`, `sample_overrides`, `trial_steps`, and `ood_t_max`. | **`V2.0.1` / `V2.0.6`**: Single source of truth in `configs/v2_*.yaml` and `experiments/v2/` run manifests recording effective config hashes. |
| **A11** | `SmallGRUBaseline` reports `steps_taken = num_layers = 2`, undercounting `2 * L` sequential recurrent steps in `estimate_step_flops`. | **`V2.0.2` / `V2.0.6`**: Report both layer count and exact sequence-step MAC/FLOPs plus wall-clock CPU `ms/sample`. |
| **A12** | Worktree runs can resolve main repo `src/vera` via editable `.pth` unless `PYTHONPATH=src` is enforced. | **`V2.0.1`**: Enforce `PYTHONPATH=src` in CLI/test runners and verify `vera.__file__` in manifest tests. |

---

## 2. Canonical V2 Benchmark Suite (Benchmarks A–F)

All 6 benchmarks live in `src/vera/data/` with independent, pure-Python **reference verifiers** (`src/vera/data/verifiers.py`) decoupled from dataset generation so every ground-truth label and exact-match evaluation is independently auditable.

### 2.1 Deterministic 5-Split Dataset Integrity Contract (`V2.0.1`)

Every benchmark and seed produces **5 strictly disjoint splits**:
1. `train`: model weight gradient updates (`bucket in [0, 60)`).
2. `evo_val`: exclusively for `ContributionTracker` probes, candidate trials, and `ArchitectureScore` selection inside `SelfEvolutionController` (`bucket in [60, 72)`).
3. `hparam_val`: exclusively for early stopping, `best.pt` selection, hyperparameter tuning, and Part 6 controlled diagnostics (`bucket in [72, 84)`).
4. `final_test`: held-out in-distribution test set, untouched until final per-version evaluation (`bucket in [84, 100)`).
5. `ood_test`: out-of-distribution length/depth/complexity/grid-regime split, hash-deduplicated against all ID splits (`blake2b` canonical input signature + `ood` sub-bucket isolation where length intervals overlap) and untouched during training/evolution/HPO.

Each generated split records a deterministic `DatasetManifest` (`results/v2/datasets/<task>_seed<seed>_manifest.json`) containing:
- `task_name`, `generator_version` (e.g., `"2.0.0"`), `seed`, `split`, `num_samples`, `length_or_grid_spec`, and `dataset_sha256` (SHA-256 over canonical serialized `(inputs, targets, target_mask)` tuples).

### 2.2 Benchmark Specifications & Mandatory Pass Targets

| ID | Task Key & Mode | Input / Sequence / Difficulty Spec | ID & OOD Evaluation Splits | Reference Verifier | Mandatory V2 Pass Targets (`final_test` / `ood_test`) |
|---|---|---|---|---|---|
| **A** | **Cumulative Parity**<br>`parity_cumulative`<br>(`seq2seq`) | Binary tokens `{0, 1}` (+ `PAD=2`), target $y_\ell = \big(\sum_{j \le \ell} x_j\big) \bmod 2$. | **Train/ID:** $L \in [8, 16]$.<br>**OOD:** $L \in \{20, 28, 36, 48, 64, 96, 128\}$. | `verify_cumulative_parity(x, y)`: exact running XOR check per valid token. | **$\ge 95\%$ exact sequence match at $L=64$**, **$\ge 90\%$ exact sequence match at $L=128$** (plus per-token accuracy reported). |
| **B** | **Balanced Parentheses**<br>`balanced_parens`<br>(`seq_cls`) | Dyck-2 strings `()[]` (`PAD=4`); 50% valid, 50% hard negatives (single flip/swap/unmatched/premature close), stratified across nesting depths ($d \in [1, 16+]$) and lengths. | **Train/ID:** $L \in [4, 24]$.<br>**OOD:** $L \in \{32, 48, 64, 96, 128\}$. | Independent stack-automaton `verify_dyck2(tokens) -> (bool, max_depth)`. | **$\ge 90\%$ exact match (accuracy) at $L=64$**, **$\ge 80\%$ exact match at $L=128$ OOD** (plus macro-F1). |
| **C** | **Sorting**<br>`sorting`<br>(`seq2seq`) | Integer tokens $\{0..19\}$ (`PAD=20`), explicitly stratified into **unique-element** and **repeated-value** (multiplicity $\ge 2$) sequences. | **Train/ID:** $L \in [5, 16]$.<br>**OOD:** $L \in \{24, 32, 48, 64\}$. | `verify_sorting(x, y)`: checks non-decreasing order AND exact multiset equality (`Counter(x) == Counter(y)`). | **$\ge 85\%$ exact-sequence match at $L=32$**, **$\ge 75\%$ exact-sequence match at $L=64$** (plus position accuracy, split by unique vs repeated). |
| **D** | **Copy & Reverse**<br>`sequence_copy_reverse`<br>(`seq2seq`) | `[MODE, payload..., SEP, MASK...]` with `MODE in {COPY=0, REV=1}`, payload `{2..9}`, variable lengths, plus **unseen `(mode, length, token-pair)`** combinations held out to `final_test`/`ood_test`. | **Train/ID:** payload $L_p \in [4, 16]$ (total $L \le 34$).<br>**OOD:** total $L \in \{48, 64, 96, 128\}$ ($L_p$ up to $63$). | `verify_copy_reverse(x, y)`: parses `MODE`, `SEP`, validates exact masked output slice. | **$\ge 95\%$ exact match at $L=64$**, **$\ge 90\%$ exact match at $L=128$** (plus masked token accuracy). |
| **E** | **Modular Arithmetic**<br>`modular_arithmetic`<br>(`seq_cls`) | Expressions $[a_0, \text{op}_1, a_1, \dots, \text{op}_k, a_k] \bmod 13$ with $\text{op} \in \{+, -, *\}$, operator precedence (`*` before `+/-`). **Simple** (1–2 ops, `+`/`-` or uniform) vs **Difficult** (3–5+ ops, mixed `*` precedence & wrap-around). *(Optional 2-arg `TABULAR` diagnostic retained.)* | **Train/ID:** 1-op to 4-op expressions.<br>**ID/Test Tiers:** 3-op & 5-op.<br>**OOD:** 6-op to 7-op expressions. | Independent recursive-descent / precedence AST evaluator `verify_modular_expr(tokens, mod=13)`. | **$\ge 90\%$ exact match on 3-op**, **$\ge 80\%$ exact match on 5-op** (plus macro-F1 and simple vs difficult breakdown). |
| **F** | **Grid Symbolic Transformation**<br>`grid_symbolic`<br>(`grid2grid`) | 2D symbolic grids ($4\times 4$ small, $5\times 5$ medium, $6\times 6$ & $7\times 7$ OOD) tagged across 4 transformation regimes: **(1) Local** (Moore/von Neumann neighbor state), **(2) Position-dependent** (row/col/border distance rules), **(3) Global-context** (global reachability/component count), **(4) Combined** (multi-hop BFS shortest path around obstacles). | **Train/ID:** $4\times 4$ / $5\times 5$ across all 4 regimes.<br>**OOD:** $6\times 6$ / $7\times 7$ grids. | Independent deterministic rule simulator & BFS solver `verify_grid_transform(grid_in, regime, grid_out)`. | **$\ge 25\%$ exact-grid match** overall (and per-regime + per-cell accuracy reported). |

---

## 3. Versioned A-to-Z Execution Plan (`V2.0.1` $\to$ `V2.0.0`)

Every milestone follows a strict engineering loop: **Design/Implement (1-file commits) $\to$ Run Tests (`pytest`) $\to$ Train & Evaluate on CPU $\to$ Document Findings $\to$ Tag Release** (`v2.0.1` .. `v2.0.0`).

### `V2.0.1` — V1 Freeze, Audit, V2 Infrastructure & Benchmark Suite
- **Architecture & Infrastructure Deliverables:**
  - Freeze V1 (`results/v2/v1_freeze_manifest.json`, `docs/v2/v1_baseline_audit.md`) and commit `docs/v2/roadmap_v2_a_to_z.md`.
  - Create V2 directory hierarchy: `experiments/v2/`, `results/v2/`, `checkpoints/v2/`, `docs/v2/`.
  - Add V2 configs (`configs/v2_cpu_small.yaml`, `configs/v2_cpu_medium.yaml`, `configs/v2_experiments.yaml`) with:
    - Strict parameter calibration so **every model** (`VERAModel`, `StaticRecursiveModel`, `MLPBaseline`, `UnrolledResNet`, `SmallGRUBaseline`, `SmallTransformerBaseline`) stays $\le 250{,}000$ total params on both `v2_cpu_small` (`hidden_dim=48`, target $\le 60\text{k}$–$100\text{k}$) and `v2_cpu_medium` (`hidden_dim=80` or `96` with bottleneck rank `24–32`, fixing V1's `UnrolledResNet` `550k` overrun via `expansion=1` or matched bottleneck residual blocks).
  - Upgrade `src/vera/data/`:
    - Implement `src/vera/data/verifiers.py` (independent reference verifiers for Benchmarks A–F).
    - Upgrade `tasks.py` & `base.py` to emit **5 disjoint splits** (`train`, `evo_val`, `hparam_val`, `final_test`, `ood_test`) with `generator_version = "2.0.0"`, `dataset_sha256`, Benchmarks A–F generators (up to $L=128$ OOD, repeated-value sorting, unseen copy/reverse combinations, simple/difficult modular arithmetic, 4-regime grid symbolic), and `TaskMode.TABULAR` coverage.
  - Upgrade `src/vera/training/checkpoint.py` (`CHECKPOINT_SCHEMA_VERSION = "2.0"`):
    - Support `SmallGRUBaseline` and `SmallTransformerBaseline` reconstruction.
    - Add explicit backward-compatible migration shim for V1 (`schema_version="1.0"`) checkpoints (handling optional `halting_head` keys safely while preserving strict V2 validation).
  - Fix V1 `benchmarks.py` stale `graph_obj` reference bug (`getattr(model, "graph", None)` resolved dynamically after training) and enforce `PYTHONPATH=src` in runner scripts.
- **Training & Evaluation:**
  - Run deterministic 5-split verification & smoke baseline sweep (`v2_cpu_small`) on Benchmarks A–F to record V2.0.1 starting numbers.
- **Docs & Verification:**
  - Docs: `docs/v2/v1_baseline_audit.md`, `docs/v2/roadmap_v2_a_to_z.md`, `docs/v2/v2_benchmark_suite.md`, `docs/v2/versions/v2.0.1_findings.md`.
  - Tests: Categories **1, 2, 3, 16, 17, 18** (`tests/test_v2_splits_and_verifiers.py`, `tests/test_v2_configs_and_ckpt.py`).
  - Tag: `v2.0.1` after all tests pass.

---

### `V2.0.2` — Directional & Causal Computational Primitive (`CausalNode`)
- **Goal:** Eliminate V1's sequential reasoning deficit vs `SmallGRUBaseline` (`-15.4 pts` on parity, `-20.2 pts` on sorting, `-9.0 pts` on parens) by giving `ComputationalGraph` native directional/causal sequence recurrence without O($L$) Python-loop bottlenecks on CPU.
- **Architecture & Primitives (`src/vera/models/causal.py` & `src/vera/models/graph.py`):**
  - Define the canonical **`CausalNode`** interface:
    $$\text{CausalNode}(\text{input\_state},\, \text{previous\_state},\, \text{context},\, \text{direction}) \to (y_{\text{seq}},\, h_{\text{final}})$$
    where:
    - `input_state`: $(B, L, d)$ normalized node input tensor $a_v^{(t)}$,
    - `previous_state`: $(B, d)$ or $(B, L, d)$ optional carry state from prior recursion step $t-1$ (default `None` $\to$ zero state, preserving `NodeModule` `(B, L, d) -> (B, L, d)` DAG contract),
    - `context`: dict/struct carrying `attention_mask` $(B, L)$, `lengths`, and optional `global_ctx` $(B, 1, d)$,
    - `direction`: `"forward"` ($1 \to L$), `"backward"` ($L \to 1$), or `"bidirectional"` (forward + backward fused at rank $r/2$ each).
  - Implement and compare **4 lightweight recurrence mechanisms** inside `NodeModule`:
    1. **`CAUSAL_GATED_SCAN`** (`causal_gated`): Linear-time diagonal/gated associative prefix scan $s_\ell = f_\ell \odot s_{\ell-1} + (1 - f_\ell) \odot \tilde{x}_\ell$ computed via **block-chunked parallel prefix scan / log-space `cumsum`** (zero Python loops over $L$!) for O($\log L$)-depth vectorization on CPU.
    2. **`CAUSAL_GRU_NODE`** (`causal_gru`): Low-rank bottleneck (`d -> r -> d`) `nn.GRU` / `torch.jit.script` fused C++ kernel over rank $r \in [16, 48]$ (leverages PyTorch's native C++ `mkldnn`/AVX2 `nn.GRU` kernel while keeping `zero_init_output` and `widen_rank` Net2Wider compatibility on `out_proj`).
    3. **`CAUSAL_CONV_SCAN`** (`causal_conv_scan`): Dilated causal depthwise `Conv1d` (strict left-padding `k-1` so future tokens never leak) + gated linear recurrence residual.
    4. **`CAUSAL_BIDIR_SCAN`** (`causal_bidir`): Dual `forward` + `backward` rank-$r/2$ scans merged via bottleneck projection (for non-causal global tasks like `sorting`, `balanced_parens`, `sequence_copy_reverse` reversal).
  - **Variable-Length & Loop-Free Requirements:**
    - Zero fixed positional table assumptions inside `CausalNode` (strictly mask-aware, works dynamically for any $L \in [1, 128+]$).
    - Enforce **zero per-token Python `for l in range(L)` loops** in `forward`; verify CPU latency at $L=128$ via benchmark test.
    - Support exact `zero_init_output()` (on output linear projection `w_out`) and `widen_rank()` Net2Wider adaptation for `StructuralPlasticity`.
- **Training & Controlled Comparison (`V2.0.2`):**
  - Benchmark all 4 `CausalNode` mechanisms + `VERA-V2 (CausalNode)` against `SmallGRUBaseline` and `StaticRecursiveModel` (V1) on Benchmarks A, B, C, D, E (`v2_cpu_small` & `v2_cpu_medium`, matching active parameter counts within $\pm 10\%$).
  - Select winning default `CausalNode` primitive(s) for `v2_cpu_small.yaml` and `v2_cpu_medium.yaml`.
- **Docs & Verification:**
  - Docs: `docs/v2/v2_causal_primitive_findings.md`, `docs/v2/versions/v2.0.2_findings.md`, update `docs/v2/v2_architecture.md` & `docs/v2/v2_mathematical_model.md`.
  - Tests: Categories **4, 5, 7, 8** (`tests/test_v2_causal_node.py` verifying strict forward causality, mask isolation at padding boundaries, zero-init preservation $<10^{-6}$, Net2Wider $<10^{-5}$, loop-free vectorization parity vs naive reference scan, and $L=128$ latency).
  - Tag: `v2.0.2`.

---

### `V2.0.3` — Advanced Structural Plasticity & `SelfEvolutionController`
- **Goal:** Upgrade structural evolution from V1's single-group greedy trial selector into a cooldown-governed, multi-signal, leakage-free plasticity system, and benchmark an **experimental learned controller** against the enhanced rule-based controller.
- **Architecture & Algorithmic Upgrades (`src/vera/evolution/`):**
  - **Multi-Signal Structural Utility Score $U(v)$ (`metrics.py`):**
    - Upgrade `ContributionTracker` to track: (1) normalized activation energy $\hat{A}_v$, (2) activation variance $\hat{S}_v$, (3) Taylor gradient saliency $\hat{I}_v^{\text{grad}}$, (4) `evo_val` causal ablation delta $\widehat{\Delta\mathcal{L}}_{\text{ablate}}(v)$, (5) outgoing edge weight $\hat{W}_{\text{out}}(v)$, and (6) step-variance / directional utilization for `CausalNode`s.
  - **Cooldowns & Minimum Evaluation Windows (`controller.py`):**
    - Per-operator cooldowns (`cooldown_cycles`), per-node minimum age / grace period (`grace_period_cycles`), and `min_eval_window` (minimum training steps between structural decisions so noisy batch gradients cannot trigger thrashing).
  - **Function-Preservation & Rollback Pipeline (`controller.py`):**
    1. Save before-change snapshot (`topology`, `state_dict`, multi-group `OptimizerStatePreserver`, `rng_state`, `base_score`).
    2. Propose candidates using `evo_val` probe signals (never touching `hparam_val`, `final_test`, or `ood_test`).
    3. Run `trial_steps` (with full task + ponder loss when active).
    4. Evaluate `ArchitectureScore` on `evo_val` using **actual `eval_tokens`** (fixing V1's hardcoded `64` token bug in `compute_budget`).
    5. Accept iff $\text{score}_{\text{after}} \le \text{score}_{\text{before}} - \delta_{\text{accept}}$ (or param-reducing $\epsilon_{\text{simplify}}$); otherwise **automatic rollback** restoring exact topology, weights, multi-group optimizer state, and dynamic `model.graph` handle.
  - **Multi-Group `OptimizerStatePreserver`:** Preserve separate `param_groups` (e.g., core/graph LR vs halting/controller LR) and exact AdamW `(exp_avg, exp_avg_sq, step)` with $c_j^{-2}$ Net2Wider scaling.
  - **Enhanced Rule-Based vs Experimental Learned Controller (`learned_controller.py`):**
    - *Rule-Based V2:* Utility-guided operator/node-type selector (e.g., inserts `CausalNode` when sequence gradient variance is high, `GLOBAL_CTX_MIX` when long-range error dominates, `WIDEN_NODE` on saturated bottleneck rank, `PRUNE_NODE` when $U(v) < \theta_{\text{prune}}$).
    - *Experimental Learned Controller:* Lightweight **Contextual Bandit / 2-layer Policy Net** ($\sim 1\text{k}$ params, separate dev-only meta-training episodes on `train`/`evo_val` telemetry state: `[loss_slope, plateau_len, node_count, param_ratio, mean_U_min, step_residual]`) choosing `(operator, node_type)` with UCB/entropy exploration and rollback feedback reward $-\Delta\text{ArchitectureScore}$.
    - Strictly trained/evaluated on dev data only (zero `final_test`/`ood_test` leakage).
- **Training & Evaluation:**
  - Compare `no_evolution` vs `rule_based_v2` vs `learned_controller_exp` across Benchmarks A, B, E, F (`v2_cpu_small`) on `evo_val` / `hparam_val`; adopt whichever performs better with lower variance (keeping the other as documented ablation).
- **Docs & Verification:**
  - Docs: `docs/v2/v2_plasticity_and_evolution_findings.md`, `docs/v2/versions/v2.0.3_findings.md`.
  - Tests: Categories **6, 9, 10, 11, 12** (`tests/test_v2_plasticity_and_controller.py`).
  - Tag: `v2.0.3`.

---

### `V2.0.4` — Better Recursive Computation & Adaptive Halting
- **Goal:** Solve V1's inability to early-exit on sequential tasks (`6.00` steps on parity/sorting/parens) and achieve **$\ge 15\%$ mean compute savings on $\ge 3$ tasks with $\le 1$ percentage-point accuracy drop** vs `FIXED(T_max)`.
- **Architecture & Algorithmic Upgrades (`src/vera/models/core.py`, `src/vera/computation/halting.py`, `src/vera/training/losses.py`):**
  - **Decouple Step Embeddings from Convergence Measurement:**
    - In V1, `s_t = step_norm(h_t + u + e_step(t))` perturbed `h_{t+1}` every step, preventing `r_t = ||h_{t+1} - h_t|| / ||h_t||` from converging.
    - In V2, compute `h_t` as the **intrinsic latent state** and inject `e_step(t)` via a **decoupled gated step-conditioning residual** (or annealed/converging step-delta gate $\gamma_{\text{step}}(t) = \sigma(w_s^\top [h_t ; e_{\text{step}}(t)])$) while measuring state convergence on the decoded state projection / residual norm $r_t = \|\Delta h_t^{\text{intrinsic}}\|_2 / (\|h_t\|_2 + \varepsilon)$ so true fixed-point convergence occurs once refinement stops changing the solution!
  - **State Refinement & Multi-Step Prediction:**
    - Support **deep multi-step refinement supervision**: auxiliary weighted task loss across intermediate steps $t \in [T_{\min}, T_{\max}]$ (encouraging early valid predictions on easy samples while refining harder samples across steps).
  - **Learned / Confidence Stopping Upgrades:**
    - Fix `PonderHaltingHead` to take `[h_bar_t ; r_t ; entropy_t ; step_frac]` (aligning code with math spec + output confidence/entropy).
    - Fix `AdaptiveComputationController` so `CONVERGENCE` training uses a clean differentiable/monitored training path rather than falling into the inference slicing branch, and fix `SelfEvolutionController._run_trial_steps` to include `ponder_kl_loss` during `PONDER`/`HYBRID` evolution.
  - **Systematic Halting Mechanism Comparison:**
    1. `FIXED(T_max)` (compute ceiling baseline),
    2. `CONVERGENCE` (decoupled $r_t < \epsilon_{\text{state}}$ and $d_{\text{out}, t} < \epsilon_{\text{out}}$ with patience),
    3. `PONDER` (PonderNet with annealed $\beta_{\text{ponder}}$ & $r_t$-conditioned $\lambda_t$),
    4. `HYBRID` (Ponder + Convergence OR-gate),
    5. **`CONFIDENCE_REFINEMENT` (New V2 Mechanism)**: Margin/entropy confidence gate ($\max_c p_t(c) - p_{t,\text{second}} \ge \tau_{\text{margin}}$ and $r_t < \epsilon_{\text{state}}$) paired with dynamic active-sample batch slicing.
- **Training & Evaluation:**
  - Evaluate all 5 halting mechanisms across Benchmarks A–F (`v2_cpu_small`), measuring mean/std steps $T(x)$, active FLOPs savings vs `FIXED(T_max)`, CPU latency (`ms/sample`), and exact-match delta ($\Delta \text{acc} \ge -1.0\text{ pct-pt}$).
  - Select optimal V2 halting policy verifying **$\ge 15\%$ mean compute savings on $\ge 3$ tasks with $\le 1\text{ pt}$ accuracy drop**.
- **Docs & Verification:**
  - Docs: `docs/v2/v2_adaptive_compute_and_curriculum_findings.md` (Part 1: Adaptive Compute), `docs/v2/versions/v2.0.4_findings.md`.
  - Tests: Categories **13, 14** (`tests/test_v2_halting_v2.py`).
  - Tag: `v2.0.4`.

---

### `V2.0.5` — Difficulty-Aware Curriculum Learning & OOD Length Generalization ($L \le 128$)
- **Goal:** Enable smooth generalization from short/simple training examples to deep, multi-op, and $L=128$ OOD inputs without test leakage.
- **Architecture & Training Upgrades (`src/vera/training/curriculum.py`, `src/vera/data/curriculum.py`):**
  - Implement a **`CurriculumScheduler`** driven strictly by `train` difficulty tags and `evo_val` / `hparam_val` mastery thresholds (advance stage when rolling `evo_val` accuracy exceeds threshold $\tau_{\text{stage}}$ or after max stage patience, with smooth anti-forgetting replay mixing $20\%$ earlier stages):
    - **Benchmark A (Parity):** Stage 1: $L \in [4, 8]$ $\to$ Stage 2: $L \in [8, 12]$ $\to$ Stage 3: $L \in [8, 16]$ (mixed replay); OOD sweep at $L \in \{20, 28, 36, 48, 64, 96, 128\}$ with dynamic $T_{\text{OOD}}$ scaling.
    - **Benchmark B (Balanced Parens):** Stage 1: Dyck-1/2 shallow ($d \le 2, L \le 10$) $\to$ Stage 2: medium ($d \le 4, L \le 18$) $\to$ Stage 3: deep + hard negatives ($d \le 8+, L \le 24$); OOD up to $L=128$.
    - **Benchmark C (Sorting):** Stage 1: short unique ($L \in [4, 8]$) $\to$ Stage 2: longer + repeated values ($L \in [8, 12]$) $\to$ Stage 3: dense duplicates ($L \in [5, 16]$); OOD $L \in \{24, 32, 48, 64\}$.
    - **Benchmark D (Copy/Reverse):** Stage 1: copy-only short ($L_p \in [4, 8]$) $\to$ Stage 2: copy+reverse ($L_p \in [4, 12]$) $\to$ Stage 3: full variable length ($L_p \in [4, 16]$); OOD up to total $L=128$.
    - **Benchmark E (Modular Arithmetic):** Stage 1: 1-op (`+`/`-`, then `*`) $\to$ Stage 2: 2-op & 3-op (`+`/`-`/`*` precedence) $\to$ Stage 3: 3-op to 4/5-op difficult expressions.
    - **Benchmark F (Grid Symbolic):** Stage 1: local & position-dependent $4\times 4$ $\to$ Stage 2: global-context & low-obstacle BFS $\to$ Stage 3: combined multi-hop obstacle grids ($4\times 4$ / $5\times 5$).
  - **Zero Test Leakage Guarantee:** `final_test` and `ood_test` are never instantiated or queried by `CurriculumScheduler`; curriculum metadata is serialized in checkpoint v2.0 for exact resume.
  - **Mandatory Ablation:** **Curriculum vs Ordinary Shuffled Training** (exact same total sample presentations / epochs / optimizer budget) across Benchmarks A–F on `hparam_val` and OOD lengths up to $L=128$.
- **Docs & Verification:**
  - Docs: Complete `docs/v2/v2_adaptive_compute_and_curriculum_findings.md` (Part 2: Curriculum & OOD $L=128$) and `docs/v2/versions/v2.0.5_findings.md`.
  - Tests: Category **15** (`tests/test_v2_curriculum.py`).
  - Tag: `v2.0.5`.

---

### `V2.0.6` — Full Benchmark Optimization, Controlled Iteration & Research Documentation
- **Goal:** Meet every Benchmark A–F pass target on `hparam_val` via disciplined controlled iteration (never on `final_test`/`ood_test`), run the complete V2 ablation matrix, and author all 10 `docs/v2/*.md` documents.
- **Part 6 Controlled Diagnostic & Iteration Loop:**
  - If any Benchmark A–F target is missed on `hparam_val` (or if compute savings `<15%` on `<3` tasks):
    1. **Diagnose:** Inspect failure mode (`learning_rate`, `warmup/evolution schedule`, `CausalNode` bottleneck rank, `t_max` / `ood_t_max` scaling, curriculum pacing, loss weighting, or modular arithmetic step-by-step tokenization/scratchpad vs direct pooling).
    2. **Hypothesize & Isolate:** Change **one controlled variable per run** on `hparam_val` (`seed=42`) with logged `run_id`, parent commit, hypothesis, delta metrics, and keep/revert decision.
    3. **Verify:** Confirm fix preserves all passing benchmarks and stays within CPU/param/RSS budgets.
    4. **Document:** Record every diagnostic iteration (both gains and failed hypotheses) in `docs/v2/v2_ablations_and_optimization.md`.
- **Full V2 Ablation & Baseline Matrix (`BenchmarkRunner` & `AblationRunner`):**
  1. **VERA V2 vs Fixed VERA V2:** Full evolving+adaptive VERA V2 vs `no_evolution` (frozen init graph) vs `static_evolved` (topology fixed, adaptive halting).
  2. **Recursive vs Parameter-Matched Non-Recursive:** VERA V2 vs `MLPBaseline` vs `UnrolledResNet` vs `SmallTransformerBaseline` (all within $\pm 10\%$ active params and $\le 250\text{k}$ cap).
  3. **VERA V2 vs Recurrent/V1 Baselines:** VERA V2 vs `SmallGRUBaseline` vs `StaticRecursiveModel` (V1) vs `VERA V1`.
  4. **Halting & Curriculum Ablations:** `FIXED`, `CONVERGENCE`, `PONDER`, `HYBRID`, V2 `CONFIDENCE_REFINEMENT`; curriculum vs shuffled.
  - Generate all 6+ publication-quality `300 DPI` `Agg` figures in `results/v2/figures/` (`training_curves.png`, `architecture_evolution.png`, `graph_topology.png`, `halting_distribution.png`, `pareto_frontier.png`, `ood_generalization_L128.png`).
- **Docs & Verification:**
  - Complete all **10 `docs/v2/*.md` documents** (drafting `v2_final_report.md` structure ready for V2.0.7 5-seed data) + `docs/v2/versions/v2.0.6_findings.md`.
  - Tests: Full `pytest` suite (all 18 categories) + visualization/logging checks.
  - Tag: `v2.0.6`.

---

### `V2.0.7` — Final 5-Seed Validation & Checkpoint/Resume Audit
- **Goal:** Run the frozen `V2.0.6` architecture and hyperparameters untouched across **all 5 seeds** (`[42, 123, 456, 789, 2026]`) on `final_test` and `ood_test` (up to $L=128$).
- **Validation Protocol:**
  - **Seeds:** `[42, 123, 456, 789, 2026]` ($n = 5$).
  - **Statistical Reporting:** Per-seed raw values + **mean, sample std ($s$), and 95% confidence interval** ($\bar{x} \pm t_{0.975,\, df=4} \cdot \frac{s}{\sqrt{5}}$, where $t_{0.975, 4} = 2.776$) across all Benchmarks A–F, OOD length sweeps ($L=8..128$), compute savings, active/total params, FLOPs, CPU latency (`ms/sample`), wall-clock training time, and peak RSS.
  - **Resource Audits:**
    - CPU-only execution verified (`CUDA=False`, `float32`).
    - Total/max params $\le 250{,}000$ across every seed and model; active VERA V2 params preferred $\le 100{,}000$.
    - Peak process RSS $\le 1.0\text{ GB}$ across all runs.
  - **Checkpoint / Resume Audit:**
    - Save mid-training checkpoint (after evolution events + curriculum stage transitions), resume training in a fresh process, and assert exact topology, multi-group optimizer state, curriculum stage, RNG state, and bit-identical continued trajectory vs uninterrupted run.
    - Verify `inspect-ckpt` and `eval` CLI commands on all `checkpoints/v2/` final artifacts.
- **Docs & Verification:**
  - Populate `docs/v2/v2_final_report.md` and `docs/v2/versions/v2.0.7_findings.md` strictly from observed JSON/CSV outputs (`results/v2/tables/`).
  - Run full `pytest` suite (including end-to-end acceptance tests).
  - Tag: `v2.0.7`.

---

### `V2.0.0` — Final Release Gate (Strict Part 5 Verification)
- **Goal:** Formal pass/fail audit against every mandatory V2 release criterion before tagging `v2.0.0`.
- **Mandatory Release-Gating Rule:**
  > **ZERO FABRICATION / ZERO RELAXATION RULE:** Never fabricate, extrapolate, or round-up metrics, never skip or relax failing assertions, and **NEVER mark `V2.0.0` as `PASS` or `RELEASED`** if ANY criterion below is `NOT MET`. If any criterion fails, record status as **`BLOCKED / NOT MET`**, emit `results/v2/release_gate.json` with exact failing metrics and root causes, and stop or re-enter `V2.0.6` controlled iteration.

| Gate # | Mandatory Criterion | Exact Threshold / Requirement | Verification Source |
|---|---|---|---|
| **G1** | Benchmark A (`parity_cumulative`) | $\ge 95\%$ exact match at $L=64$; $\ge 90\%$ exact match at $L=128$ (5-seed mean) | `results/v2/tables/v2_5seed_summary.json` |
| **G2** | Benchmark B (`balanced_parens`) | $\ge 90\%$ exact match at $L=64$; $\ge 80\%$ exact match at $L=128$ OOD (5-seed mean) + reference verifier pass | `results/v2/tables/v2_5seed_summary.json` |
| **G3** | Benchmark C (`sorting`) | $\ge 85\%$ exact-sequence match at $L=32$; $\ge 75\%$ exact-sequence match at $L=64$ (unique & repeated) | `results/v2/tables/v2_5seed_summary.json` |
| **G4** | Benchmark D (`sequence_copy_reverse`) | $\ge 95\%$ exact match at $L=64$; $\ge 90\%$ exact match at $L=128$ (incl. unseen combinations) | `results/v2/tables/v2_5seed_summary.json` |
| **G5** | Benchmark E (`modular_arithmetic`) | $\ge 90\%$ exact match on 3-op; $\ge 80\%$ exact match on 5-op | `results/v2/tables/v2_5seed_summary.json` |
| **G6** | Benchmark F (`grid_symbolic`) | $\ge 25\%$ exact-grid match + per-cell accuracy across all 4 regimes | `results/v2/tables/v2_5seed_summary.json` |
| **G7** | Adaptive Compute Savings | $\ge 15\%$ mean compute savings vs `FIXED(T_max)` on $\ge 3$ tasks with $\le 1.0\text{ pct-pt}$ accuracy drop | `results/v2/tables/v2_halting_summary.json` |
| **G8** | 5-Seed Statistical Rigor | All 5 seeds (`42, 123, 456, 789, 2026`) completed with mean, std, per-seed, and 95% CIs | `results/v2/tables/v2_5seed_runs.csv` |
| **G9** | CPU, Param & Memory Budgets | CPU-only (`CUDA=False`), $\le 250\text{k}$ params (preferred $\le 100\text{k}$ active), $\le 1.0\text{ GB}$ peak RSS | `results/v2/tables/v2_5seed_summary.json` |
| **G10** | 5-Split Integrity & Zero Leakage | Disjoint `train/evo_val/hparam_val/final_test/ood_test` hashes; `final_test`/`ood_test` untouched in evo/HPO/curriculum | `results/v2/datasets/*_manifest.json` |
| **G11** | Checkpoint & Resume Audit | Schema `2.0` roundtrip + mid-training resume determinism pass on CPU | `tests/test_v2_acceptance.py` |
| **G12** | Full Test Suite | All 18 test categories + end-to-end acceptance tests pass (`0` failed, `0` skipped) | `python -m pytest -v` |
| **G13** | Complete Documentation | All 10 `docs/v2/*.md` files + `docs/v2/versions/v2.0.{1..7,0}_findings.md` verified against real artifacts | `docs/v2/` |
| **G14** | Git Hygiene | Every commit on `v2` reports `1 file changed` via `git show --stat` | `check_commits.ps1` |

- Tag `v2.0.0` ONLY when **G1–G14** all report `MET / PASS`. Record final gate report in `docs/v2/versions/v2.0.0_release_gate.md` and `results/v2/release_gate.json`.

---

## 4. Complete 18 Test Categories & End-to-End Acceptance Suite

All V2 tests live under `tests/` (`tests/test_v2_*.py`) alongside the preserved 99 V1 tests (110+ total tests expected, 0 skipped):

| # | Test Category | Target Test File | Core Assertions Verified |
|---|---|---|---|
| **1** | **5-Split Dataset Determinism & Isolation** | `tests/test_v2_splits_and_verifiers.py` | `train`/`evo_val`/`hparam_val`/`final_test`/`ood_test` are deterministic per seed, have 0 sample overlap, emit `generator_version` + `dataset_sha256`, and hash-isolate OOD splits. |
| **2** | **Benchmark A–F Reference Verifiers** | `tests/test_v2_splits_and_verifiers.py` | Independent verifiers match 100% of generated labels and catch corrupted targets across parity, Dyck-2, unique/repeated sorting, copy/reverse, modular precedence, and all 4 grid regimes. |
| **3** | **V2 Config Schema & Calibration** | `tests/test_v2_configs_and_ckpt.py` | `configs/v2_cpu_small.yaml` and `configs/v2_cpu_medium.yaml` validate cleanly, reject unknown keys, and enforce `max_params <= 250_000`. |
| **4** | **Recursive Core Stability ($T=64$)** | `tests/test_v2_causal_node.py` | Unrolling decoupled `RecursiveCore` for $T=64$ keeps $\|h_t\|_2$ bounded, finite, and zero on padded positions. |
| **5** | **`CausalNode` Interface, Causality & Speed** | `tests/test_v2_causal_node.py` | `CausalNode(input_state, previous_state, context, direction)` prevents future-to-past leakage in `"forward"` mode, matches naive reference scan within `1e-5`, handles $L \in \{1..128\}$ without fixed PE assumptions, and passes loop-free latency budget. |
| **6** | **DAG Invariants & Dynamic Graph Handle** | `tests/test_v2_plasticity_and_controller.py` | Topological ranks $\pi(u) < \pi(v)$, path `__in__ -> __out__`, topology JSON roundtrip, and dynamic `model.graph` accuracy post-rollback (fixing V1 Audit A4). |
| **7** | **Function-Preserving Growth (`ADD_NODE`/`ADD_EDGE`)** | `tests/test_v2_causal_node.py` | Zero-init insertion across all `NodeType`s (including `CausalNode`) preserves forward output within `< 1e-6`, rescales fan-in by $\sqrt{k_{\text{new}}/k_{\text{old}}}$, and receives non-zero step-1 gradients. |
| **8** | **Net2Wider Expansion (`WIDEN_NODE`)** | `tests/test_v2_causal_node.py` | Bottleneck rank widening preserves exact output within `< 1e-5` across FFN, GLU, Conv, GlobalCtx, and `CausalNode` projections. |
| **9** | **Multi-Signal Pruning & Bridge Safety** | `tests/test_v2_plasticity_and_controller.py` | Enforces `min_nodes`, `grace_period_cycles`, bridge path preservation, `evo_val` ablation guard, and incoming edge rescaling. |
| **10** | **Multi-Group Optimizer State Preservation** | `tests/test_v2_plasticity_and_controller.py` | Preserves AdamW `(exp_avg, exp_avg_sq, step)` across `ADD_NODE`/`WIDEN_NODE`/`PRUNE_NODE`, verifies $c_j^{-2}$ scaling, and preserves distinct `param_groups` (Audit A5). |
| **11** | **Evolution Rollback, Cooldowns & Token Budget** | `tests/test_v2_plasticity_and_controller.py` | NaN/regressing candidate triggers verbatim rollback, enforces operator cooldowns and `min_eval_window`, normalizes `compute_budget` by actual `eval_tokens`, and reads only `evo_val`. |
| **12** | **Experimental Learned Controller** | `tests/test_v2_plasticity_and_controller.py` | Bandit/policy-net controller produces valid mutations, updates cleanly on dev rollback reward, operates deterministically under seed, and never accesses test splits. |
| **13** | **Decoupled Convergence & Halting Policies** | `tests/test_v2_halting_v2.py` | Decoupled $e_{\text{step}}(t)$ permits fixed-point convergence $r_t < \epsilon_{\text{state}}$; `PonderHaltingHead` sums to $1.0$; `_run_trial_steps` includes `ponder_kl_loss`; all 5 halting modes obey $[T_{\min}, T_{\max}]$. |
| **14** | **Active Slicing & Compute Differentiation** | `tests/test_v2_halting_v2.py` | Dynamic active-sample batch slicing matches unsliced converged logits within `1e-6`, and harder/longer samples take higher mean $T(x)$ than trivial samples. |
| **15** | **Difficulty-Aware Curriculum & Zero Leakage** | `tests/test_v2_curriculum.py` | Stage progression, replay ratio, and curriculum checkpointing work deterministically; strict guard raises error if `final_test`/`ood_test` is ever queried by curriculum. |
| **16** | **Baseline Parameter Parity & RSS Budget** | `tests/test_v2_configs_and_ckpt.py` | All 6 model families stay $\le 250\text{k}$ params on both `v2_cpu_small` and `v2_cpu_medium`, within calibrated match tolerances, and under `1.0 GB` RSS. |
| **17** | **Checkpoint v2.0, Resume & V1 Migration** | `tests/test_v2_configs_and_ckpt.py` | Bit-identical logits on save/load for `VERAModel`, `SmallGRUBaseline`, `SmallTransformerBaseline`; exact mid-run resume determinism; V1 (`1.0`) checkpoint migration inspection passes. |
| **18** | **Logging, Reporting & Plot Integrity** | `tests/test_v2_reporting_and_plots.py` | Run JSON/CSV schemas validate required fields (incl. `dataset_sha256`, accurate `final_nodes`/`final_edges`, 95% CIs); all 300-DPI `Agg` plots render cleanly. |
| **E2E** | **End-to-End Acceptance Suite** | `tests/test_v2_acceptance.py` | Full mini pipeline on CPU: 5-split build $\to$ curriculum + evolution + adaptive halting train $\to$ checkpoint resume $\to$ `final_test` & `ood_test` eval $\to$ `BenchmarkRunner`/`AblationRunner` $\to$ `release_gate.json` check. |

---

## 5. Required `docs/v2/*.md` Documentation & Per-Version Reports

### 5.1 Core 10 `docs/v2/*.md` Documents

| # | Path | Owning Version(s) | Purpose & Grounded Content |
|---|---|---|---|
| 1 | `docs/v2/v1_baseline_audit.md` | `V2.0.1` | Frozen V1 baseline metrics, environment/config hashes, 11-component audit, 12 discrepancies. |
| 2 | `docs/v2/roadmap_v2_a_to_z.md` | `V2.0.1` | Master A-to-Z execution plan (`V2.0.1` $\to$ `V2.0.0`), Benchmarks A–F, 18 test categories, schemas, git protocol. |
| 3 | `docs/v2/v2_architecture.md` | `V2.0.1`–`V2.0.4` | V2 module contracts: `CausalNode`, decoupled `RecursiveCore`, 5-split pipeline, checkpoint schema `2.0`, calibrated CPU profiles. |
| 4 | `docs/v2/v2_mathematical_model.md` | `V2.0.2`–`V2.0.5` | Formal equations for directional causal scans, multi-signal utility $U(v)$, `ArchitectureScore`, decoupled halting, and curriculum gating. |
| 5 | `docs/v2/v2_benchmark_suite.md` | `V2.0.1` | Exact Benchmark A–F generators, reference verifiers, 5-split hash protocol, ID/OOD specs, and mandatory targets. |
| 6 | `docs/v2/v2_causal_primitive_findings.md` | `V2.0.2` | Empirical comparison of 4 `CausalNode` mechanisms vs `SmallGRUBaseline` and fixed baselines (accuracy, exact match, CPU latency). |
| 7 | `docs/v2/v2_plasticity_and_evolution_findings.md` | `V2.0.3` | Empirical results on cooldowns, multi-signal utility, rollback safety, multi-group AdamW preservation, and rule-based vs learned controller. |
| 8 | `docs/v2/v2_adaptive_compute_and_curriculum_findings.md` | `V2.0.4`–`V2.0.5` | Halting mode benchmarks ($\ge 15\%$ compute savings verification) + curriculum vs shuffled ablation & OOD generalization up to $L=128$. |
| 9 | `docs/v2/v2_ablations_and_optimization.md` | `V2.0.6` | Part 6 controlled diagnostic iteration log + full V2 vs fixed V2, recursive vs non-recursive, and V2 vs baseline ablation tables. |
| 10 | `docs/v2/v2_final_report.md` | `V2.0.7`–`V2.0.0` | Final 5-seed validation (`mean ± std`, per-seed, 95% CIs), CPU/param/RSS/resume audits, hypotheses verdicts, and Release Gate status. |

### 5.2 Per-Version Findings Reports
Each developmental build logs a concise milestone verification report under `docs/v2/versions/`:
- `docs/v2/versions/v2.0.1_findings.md` through `docs/v2/versions/v2.0.7_findings.md` (recording exact git SHA, `pytest` counts, CPU training runs, observed metrics, and delta vs prior version), plus `docs/v2/versions/v2.0.0_release_gate.md`.

---

## 6. Experiment JSON/CSV Logging Schema (`experiments/v2/` & `results/v2/`)

All runs emit structured, machine-verified JSON/CSV artifacts (no ad-hoc log scraping):

1. **Per-Run Summary (`experiments/v2/<run_id>/run_summary.json`):**
   - `run_id`, `vera_version`, `git_sha`, `config_path`, `config_sha256`, `task_name`, `model_name`, `seed`, `halting_mode`, `curriculum_enabled`, `evolution_enabled`.
   - `dataset`: `{"generator_version": "2.0.0", "splits": {"train": sha, "evo_val": sha, "hparam_val": sha, "final_test": sha, "ood_test": sha}}`.
   - `model_stats`: `{"init_params": int, "active_params": int, "total_params": int, "init_nodes": int, "final_nodes": int, "final_edges": int}`.
   - `metrics`: per-split (`evo_val`, `hparam_val`, `final_test`, `ood_test` + per-length/per-regime breakdowns) with `loss`, `primary_metric_name`, `primary_metric`, `exact_match`, `mean_steps`, `std_steps`, `compute_savings_vs_tmax`, `est_flops`, `latency_ms_per_sample`, `peak_rss_mb`, `train_wall_s`.
   - `curriculum_history`: list of `{epoch, stage, evo_val_metric, advanced}`.
2. **Evolution Audit Trail (`experiments/v2/<run_id>/evolution_history.jsonl`):**
   - One JSON object per evolution cycle: `{cycle, epoch, trigger, controller_type, accepted, operator, reason, score_before, score_after, evo_val_loss_before, evo_val_loss_after, params_before, params_after, nodes_before, nodes_after, edges_before, edges_after, eval_tokens, candidates_evaluated, mutation_details}`.
3. **Aggregated Tables (`results/v2/tables/`):**
   - **`benchmark_runs.csv` / `.json`** (1 row per `(task, model, seed, split_tier)`):
     `task, model, seed, split, tier_or_length, generator_version, dataset_sha256, primary_metric_name, primary_metric, exact_match, loss, active_params, total_params, final_nodes, final_edges, mean_steps, std_steps, compute_savings_pct, est_flops, latency_ms_per_sample, peak_rss_mb, train_wall_s, checkpoint_path`
   - **`benchmark_summary.csv` / `.json`** (aggregated across seeds, e.g., 5 seeds in `V2.0.7`):
     `task, model, split, tier_or_length, n_seeds, primary_metric_mean, primary_metric_std, primary_metric_ci95_low, primary_metric_ci95_high, exact_match_mean, exact_match_std, exact_match_ci95_low, exact_match_ci95_high, active_params_mean, final_nodes_mean, mean_steps_mean, compute_savings_pct_mean, est_flops_mean, latency_ms_mean, peak_rss_mb_max, per_seed_exact_match`
   - **`ablation_summary.csv` / `.json`**, **`ood_sweep_summary.csv` / `.json`**, and **`release_gate.json`** (machine-readable G1–G14 status map).

---

## 7. Git One-File-Per-Commit & Version Tag Protocol

1. **Strict 1-File-Per-Commit Rule:**
   - Every single file creation, edit, deletion, or rename MUST be staged and committed individually:
     ```powershell
     git add -- "<exact/file/path>"
     git diff --cached --name-only   # MUST output exactly 1 path
     git commit -m "<type>(<scope>): <concise summary>"
     git show --stat HEAD            # MUST report "1 file changed"
     ```
   - **NEVER** use `git add -A` or `git add .`.
   - Separate source code commits, test file commits, config commits, and documentation commits.
   - In multi-agent `/swarm` workflows, workers edit isolated workspaces (`workspace:"share"`) and landing onto `v2` uses `git cherry-pick <sha1> <sha2> ...` in order — **never** `--squash`.
2. **Pre-Tag Verification & Version Tagging:**
   - Before tagging any version `v2.0.k` (`k in 1..7`) or `v2.0.0`:
     1. Verify commit history via `check_commits.ps1` (every commit since `8f6f975` touches `1 file changed`).
     2. Run `python -m pytest -v` and confirm `0 failed, 0 skipped`.
     3. Verify version string in `src/vera/__init__.py` (`__version__ = "2.0.k"`), findings doc exists, and all JSON/CSV artifacts for that milestone are committed/recorded.
     4. Create annotated tag: `git tag -a v2.0.k -m "VERA V2.0.k: <milestone summary>"`.
   - `v2.0.0` is tagged **only** after `results/v2/release_gate.json` confirms all 14 gates (**G1–G14**) pass.
