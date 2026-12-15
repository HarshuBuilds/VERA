# VERA V2.0.3 Structural Plasticity & Self-Evolution Findings

**Version:** `2.0.3` (`src/vera/__init__.py`)  
**Experiment Runner:** [experiments/v2/run_v2_0_3_evolution_bench.py](../../experiments/v2/run_v2_0_3_evolution_bench.py)  
**Machine-Readable Artifacts:** [results/v2/v2.0.3/evolution_comparison.json](../../results/v2/v2.0.3/evolution_comparison.json), [results/v2/v2.0.3/evolution_comparison.csv](../../results/v2/v2.0.3/evolution_comparison.csv)  
**Split Isolation:** Strictly `evo_val` for evolution probing/scoring/RL updates and `hparam_val` for `best.pt` selection & variant recommendation (zero `final_test`/`ood_test` leakage)

---

## 1. V2.0.3 Plasticity & Controller Architecture

### 1.1 Multi-Signal Node & Edge Utility (`ContributionTracker`)
Implemented in [src/vera/evolution/metrics.py](../../src/vera/evolution/metrics.py), `ContributionTracker` replaces V1's single-signal energy heuristic so merely-active constant nodes cannot masquerade as useful:
- **Node Signals (`NodeMetrics`):**
  - `activation_energy`: masked $L_2 / \sqrt{d}$ magnitude modulated by spatial/sequence `activation_variance`:
    $$\text{effective\_act}(v) = \tilde{e}_v \cdot (0.25 + 0.75 \cdot \tilde{\sigma}^2_{\text{act}}(v))$$
  - `grad_saliency`: masked first-order Taylor saliency $|\langle \nabla_{o_v} \mathcal{L}, o_v \rangle|$.
  - `ablation_delta`: validation loss change $\mathcal{L}_{\text{evo\_val}}(\text{ablate } v) - \mathcal{L}_{\text{evo\_val}}(\text{base})$ over `ablation_probe_batches=4`.
  - `out_weight` & `edge_flow`: outgoing edge weight sum and utilization-weighted flow across active edges.
  - `step_variance`: cross-step activation variance across recursive steps $t \in [1, T]$.
  - `historical_contribution` & `cost_adjusted_utility`: EMA-smoothed historical contribution (`history_weight=0.15`) and parameter-normalized utility `u_val / (1 + cost_penalty_alpha * rel_cost)` (`cost_penalty_alpha=0.10`), plus a `0.25x` attenuation on nodes lacking variance, gradient, and ablation signals.
- **Pruning Safety Guards (`StructuralPlasticity` + `SelfEvolutionController`):**
  - `prune_node` enforces `min_nodes`, `node.age >= grace_period_cycles` (`2` in `configs/v2_cpu_small.yaml`), `ablation_delta <= simplify_loss_tol` (`0.002`), and `has_path_in_to_out` bridge preservation.
  - `prune_edge` enforces `require_non_orphan=True`, in/out degree $> 1$, and `has_path_in_to_out` excluding the candidate edge.

### 1.2 Cooldowns, `min_eval_window`, Token-Normalized Budget & Ponder Trials
Implemented in [src/vera/evolution/controller.py](../../src/vera/evolution/controller.py):
- **Minimum Evaluation Window (`min_eval_window`):** `SelfEvolutionController.should_trigger` blocks back-to-back mutations until `(epoch - last_evolve_epoch) >= min_eval_window` (and optionally `min_eval_steps`), preventing thrashing even when `plateau_patience` is short.
- **Per-Operator Cooldowns (`cooldowns`):** When all candidates in a cycle fail to improve `ArchitectureScore` and trigger rollback, every attempted operator enters cooldown for `cooldown_cycles=2` evolution cycles; accepting a candidate resets its own operator cooldown to `0` while ticking others down by `1`.
- **Audit A3 Token-Normalized `compute_budget`:** `ArchitectureScorer` normalizes `compute_cost = (step_flops * eval_steps) / (2 * target_active_params * t_max * batch_tokens)` using actual evaluated tokens (`_evaluate_validation`), eliminating batch-size dependence.
- **Ponder Loss in Candidate Trials:** `_run_trial_steps` uses `compute_ponder_task_loss` whenever `step_distribution` and `all_step_logits` are present (`halting_mode=hybrid`), updating `PonderHaltingHead` consistently during candidate trials.

### 1.3 Multi-Group `OptimizerStatePreserver` (Audit A5 + `CausalNode`)
Implemented in [src/vera/evolution/controller.py](../../src/vera/evolution/controller.py) (`OptimizerStatePreserver`) and [src/vera/evolution/plasticity.py](../../src/vera/evolution/plasticity.py) (`_estimate_widen_added_params`):
- Captures per-parameter `param_group` membership (`group_by_name`) and hyperparameters (`param_groups`) alongside CPU-cloned AdamW `exp_avg`, `exp_avg_sq`, and `step` tensors keyed by `model.named_stable_parameters()`.
- On `add_node`, assigns new graph parameters to the inferred graph param group while keeping non-graph groups intact.
- On `widen_node`, replicates `exp_avg` / `exp_avg_sq` along `src_indices` and scales outgoing rank parameters (`.w2.`, `.w_out.`, `.pw_out.`, `.ctx_up.`, including `CausalNode` `.causal.w_out.weight`) by $c_j^{-1}$ and $c_j^{-2}$.
- On `prune_node` / `prune_edge`, evicts removed parameters cleanly without collapsing distinct optimizer `param_groups`.

---

## 2. Dedicated Rollback Safety Verification

Executed via `_run_rollback_safety_check` in [experiments/v2/run_v2_0_3_evolution_bench.py](../../experiments/v2/run_v2_0_3_evolution_bench.py) on `parity_cumulative` (`evo_val` split, `trial_steps=5`, 2-group `AdamW` with non-graph `lr=1e-3` and graph `lr=3e-3`):

| Rollback Scenario | Injected Mutation | `score_before` | Candidate Score Before Rollback | `instability_penalty` | Rollback Trigger | `score_after_rollback` | Nodes / Edges / Params | Max Weight Diff | Optimizer Groups (`lr`) | Cooldown Set (`add_node`) |
|---|---|---:|---:|---:|---|---:|---|---:|---|---:|
| **1. Instability (`instability_nan`)** | `add_node` (`causal_gated`) with `NaN` outgoing edge weight | `0.6977` (`loss=0.6832`) | `inf` (`val_loss=inf`) | `1,000,000.0` | `rollback_instability` | `0.6977` (`loss=0.6832`) | `4->4` / `12->12` / `24,304->24,304` | `0.0` | `2->2` (`[1e-3, 3e-3]` preserved) | `2` |
| **2. Score Regression (`score_regression`)** | `add_node` (`low_rank_ffn`) with `N(0, 2.5)` weights & `5.0` edge | `0.6977` (`loss=0.6832`) | `0.7032` (`val_loss=0.6876`) | `0.0` | `rollback_no_improvement` | `0.6977` (`loss=0.6832`) | `4->4` / `12->12` / `24,304->24,304` | `0.0` | `2->2` (`[1e-3, 3e-3]` preserved) | `2` |

Both rollback paths restored exact topology (`node_id`, `node_type`, `rank`, `topo_order`, `edges`), exact weights (`max_param_diff_after_rollback = 0.0`), multi-group `AdamW` hyperparameters, and triggered `cooldown_cycles=2` on `"add_node"`.

---

## 3. Controlled Benchmark Comparison: `no_evolution` vs `rule_based_v2` vs `learned_controller_exp`

Protocol: `configs/v2_cpu_small.yaml` (`causal_bidir` in `init_node_types`, all 8 node types in `allowed_node_types`), 5-split (`1000/200/200/200/200`), `seed=42`, `epochs=12`, `batch_size=64`, `lr=0.003`, `warmup_epochs=3`, `interval_epochs=2`, `trial_steps=15`, `min_eval_window=2`, `best.pt` selected strictly on `hparam_val`. Total suite wall time: `1183.10s`, peak RSS: `394.45 MB`.

### 3.1 Aggregate Comparison (`hparam_val` Selection Ranking)

| Rank | Variant | Mean `hparam_val` Metric | Mean `hparam_val` EM | Mean `hparam_val` Loss | Mean `final_test` Metric / EM | Mean `ood_test` Metric / EM | Mean Active Params | Mean Nodes / Edges | Decisions (`Acc/Rej/Keep`) | Mean Wall (s) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **1** | **`rule_based_v2`** | **0.6401** | 0.3638 | **0.9420** | **0.6279** / 0.3513 | 0.5115 / **0.2375** | **24,173.3** | `4.00` / `11.25` | `13 / 7 / 0` | 155.6 | 394.45 |
| 2 | `no_evolution` | 0.6316 | 0.3563 | 0.9718 | 0.6031 / 0.3263 | 0.4756 / 0.2013 | 24,716.0 | `4.00` / `12.00` | `0 / 0 / 0` | **48.9** | **365.90** |
| 3 | `learned_controller_exp` | 0.6240 | **0.3675** | 0.9548 | 0.6248 / **0.3650** | **0.5137** / 0.2325 | 27,755.8 | `4.75` / `13.75` | `8 / 8 / 4` | 89.8 | 389.98 |

### 3.2 Per-Benchmark Breakdown (Benchmarks A, B, E, F)

| Benchmark | Variant | `best_ep` | `init->final` Nodes / Edges | Active Params | Decisions (`Acc/Rej/Keep`) | `hparam_val` Metric / EM (Loss) | `final_test` Metric / EM | `ood_test` Metric / EM | Wall (s) |
|---|---|---:|---|---|---|---:|---:|---:|---:|
| **A (`parity_cumulative`)** | `no_evolution` | 12 | `4->4` / `12` | 24,304 | `0/0/0` | 0.8442 / 0.3250 (0.2754) | 0.8625 / 0.3500 | 0.5583 / 0.0000 | 52.0 |
| **A (`parity_cumulative`)** | `rule_based_v2` | 10 | `4->3` / `9` | **20,693** | `4/1/0` | 0.8483 / 0.3250 (0.2550) | 0.8667 / 0.3550 | 0.5571 / 0.0000 | 122.5 |
| **A (`parity_cumulative`)** | **`learned_controller_exp`** | 12 | `4->5` / `15` | 29,259 | `4/0/1` | **0.8747** / **0.4300** (**0.2242**) | **0.8747** / **0.4300** | **0.5730** / 0.0000 | 94.3 |
| **B (`balanced_parens`)** | `no_evolution` | 12 | `4->4` / `12` | 24,449 | `0/0/0` | 0.7550 / 0.7550 (0.5058) | 0.6750 / 0.6750 | 0.5700 / 0.5700 | 60.4 |
| **B (`balanced_parens`)** | **`rule_based_v2`** | 12 | `4->5` / `12` | 25,889 | `5/0/0` | **0.7850** / **0.7850** (**0.4109**) | **0.7700** / **0.7700** | **0.7150** / **0.7150** | 267.9 |
| **B (`balanced_parens`)** | `learned_controller_exp` | 9 | `4->4` / `12` | 24,449 | `1/2/2` | 0.7400 / 0.7400 (0.4786) | 0.7550 / 0.7550 | 0.7100 / 0.7100 | 85.6 |
| **E (`modular_arithmetic`)** | `no_evolution` | 2 | `4->4` / `12` | 25,564 | `0/0/0` | **0.1350** / **0.1350** (2.5702) | **0.0900** / **0.0900** | **0.0750** / **0.0750** | 38.7 |
| **E (`modular_arithmetic`)** | `rule_based_v2` | 2 | `4->4` / `12` | 25,564 | `1/4/0` | **0.1350** / **0.1350** (2.5702) | **0.0900** / **0.0900** | **0.0750** / **0.0750** | 99.9 |
| **E (`modular_arithmetic`)** | `learned_controller_exp` | 2 | `4->4` / `12` | 25,564 | `1/3/1` | 0.0900 / 0.0900 (2.5839) | 0.0850 / 0.0850 | 0.0700 / 0.0700 | 65.8 |
| **F (`grid_symbolic`)** | `no_evolution` | 12 | `4->4` / `12` | 24,547 | `0/0/0` | **0.7922** / 0.2100 (0.5360) | **0.7850** / **0.1900** | 0.6990 / **0.1600** | 44.6 |
| **F (`grid_symbolic`)** | `rule_based_v2` | 7 | `4->4` / `12` | 24,547 | `3/2/0` | 0.7919 / 0.2100 (**0.5318**) | **0.7850** / **0.1900** | 0.6990 / **0.1600** | 132.2 |
| **F (`grid_symbolic`)** | `learned_controller_exp` | 12 | `4->6` / `16` | 31,751 | `2/3/0` | 0.7913 / 0.2100 (0.5324) | 0.7844 / **0.1900** | **0.7017** / 0.1500 | 113.6 |

---

## 4. Objective Analysis & Recommendation on `hparam_val`

1. **Both Evolution Controllers Outperform `no_evolution` on Generalization (`final_test` & `ood_test`):**
   - `rule_based_v2` improves mean `final_test` metric by **`+0.0248`** (`0.6279` vs `0.6031`) and `ood_test` metric by **`+0.0359`** (`0.5115` vs `0.4756`), while reducing mean active parameters (`24,173.3` vs `24,716.0`).
   - On `balanced_parens`, `rule_based_v2` recruits `causal_gated` + `causal_gru` + `token_conv_mix`, then prunes `causal_gru` and `global_ctx_mix` (preserving a 5-node specialized graph), delivering **`+0.0950` `final_test` EM** (`0.7700` vs `0.6750`) and **`+0.1450` `ood_test` EM** (`0.7150` vs `0.5700`).
   - On `parity_cumulative`, `rule_based_v2` widens `causal_bidir` (`n1`: `24 -> 32`) and safely prunes the dormant `global_ctx_mix` (`n2`), cutting active params by **`-14.9%`** (`20,693` vs `24,304`) while slightly improving `hparam_val` (`0.8483` vs `0.8442`) and `final_test` (`0.8667` vs `0.8625`).

2. **`learned_controller_exp` Shows High Upside on Sequential Tasks & Fast Execution, but Cold-Start Variance:**
   - The `984`-parameter `LearnedEvolutionController` trains strictly on `evo_val` rewards (`-(score_after - score_before)`), achieves the **highest single-task gain on `parity_cumulative`** (`0.8747` `hparam_val` / `0.4300` EM vs `0.8483` / `0.3250` for `rule_based_v2`) by widening `causal_bidir` twice (`24 -> 32 -> 40`) and adding `token_conv_mix`, and is **`1.73x` faster** per run than `rule_based_v2` (`89.8s` vs `155.6s`) because it evaluates 1 selected operator (or `keep`) instead of up to 3 candidates per cycle.
   - However, starting cold (`update_count=0` at epoch 3) with only `5` evolution cycles per run caused early exploration misses on `balanced_parens` (`hparam_val = 0.7400` vs `0.7850`) and `modular_arithmetic` (`hparam_val = 0.0900` vs `0.1350`, `final_test = 0.0850` vs `0.0900`).

3. **Default Recommendation (`hparam_val`):**
   - **Recommend `rule_based_v2` (`SelfEvolutionController` without `LearnedEvolutionController`) as the V2.0.3 default** — it ranks **#1 on `hparam_val`** (`0.6401` mean primary metric, `0.9420` lowest mean loss), beats `no_evolution` on both `hparam_val` and `final_test`/`ood_test`, and maintains the smallest mean active parameter footprint (`24,173.3`).
   - Keep `LearnedEvolutionController` as an **experimental dev-only option** (`learned_controller_exp`), suitable for pre-warmed / multi-run continual policy transfer across longer training horizons rather than cold-start 5-cycle runs.
