# VERA V1 Baseline Audit & Freeze Report (`V2.0.1`)

**Milestone:** `V2.0.1` — V1 Freeze & Comprehensive Baseline Audit  
**Frozen V1 Baseline:** Tag `v1.0.0` (tag object `6bdde9341617da948e5556addb7d753f4f3bca9c`) pointing to commit `8f6f97580cc15bdf453e2847923740927ccf2f35` (`8f6f975`)  
**Machine-Readable Manifest:** [results/v2/v1_freeze_manifest.json](../../results/v2/v1_freeze_manifest.json)  
**Audit Date:** 2026-12-15

---

## 1. Exact Environment, Git State, Config Hashes, & Seeds

### 1.1 Hardware & Software Environment
- **OS:** `Windows-11-10.0.26200-SP0 AMD64`
- **CPU:** `Intel(R) Core(TM) i7-10510U CPU @ 1.80GHz` (`4` physical cores, `8` logical processors)
- **RAM:** `8,367,099,904` bytes (`7.79 GiB`)
- **Python:** `3.13.14`
- **Package Versions:**
  - `vera`: `1.0.0` (`python -m vera.cli --version` -> `vera 1.0.0`)
  - `torch`: `2.12.0+cpu` (`CUDA: False`, `dtype=float32`)
  - `numpy`: `2.4.6`
  - `scikit-learn`: `1.9.0`
  - `matplotlib`: `3.11.2`
  - `pyyaml`: `6.0.3`
  - `pytest`: `9.1.1`
- **Git Tags Present at Freeze:** `v0.0.1`, `v0.1.0`, `v0.2.0`, `v0.3.0`, `v0.4.0`, `v1.0.0`

### 1.2 Configuration & Results SHA256 Checksums
| File | SHA256 |
|---|---|
| `configs/cpu_small.yaml` | `365e62606e0ede53cfb482887011b7d0f7df1c5466dfc476af6ba4b1f49921de` |
| `configs/cpu_medium.yaml` | `28f4416a52ff4fbeef29cacd9818354983df74d9c73e51bfd4c38e78e4682906` |
| `configs/experiments.yaml` | `17ed9cfb3945f7725dc352ee3113305f92cddf19d058c7bd1ee4a0112ceefc3d` |
| `pyproject.toml` | `5d8fd0c1f1fb6418552fade430173ac64c8fadf147f5d643f0f0c108f66fab0e` |
| `requirements.txt` | `d5b916a2a36ebd8609516e1acd7e98536a74678c494bbbcf048409ed87e7b097` |
| `results/tables/benchmark_summary.json` | `062506f590bdd74e87d8b666740108626ce74fa85f6b7e749ae1d48b6e24b8ea` |
| `results/tables/ablation_summary.json` | `28163cef7e2fb88a1fee2389869abd7973a23231395d392e2bd6589000cc12d5` |
| `results/tables/ood_sweep_summary.json` | `647ebf538885969847ad36a8e27e5f958f64df48faf0c0216bd06db54a936f39` |
| `results/v0.1.0/baseline_summary.json` | `be4eee6c35cc5aeaa7edc879e6be2014c80a9d47a141e0e1e0691f618da4da01` |
| `results/v0.2.0/plasticity_summary.json` | `881ae348d58f1e860a38d4c2b5b81baffac4f8463bf69868616512df22df9b37` |
| `results/v0.3.0/evolution_summary.json` | `ef9c41626e186121b18b41eab2507afbd1b3499ef7ab470e7ffc8a6cf4dc0160` |
| `results/v0.4.0/adaptive_summary.json` | `12309535887cf9d2e2a2dd89341c9faaefd3582a2329c3af8ee4ba6f5c704f21` |

### 1.3 Random Seeds Used in V1
- **Default YAML config seed:** `42` (`configs/cpu_small.yaml`, `configs/cpu_medium.yaml`)
- **Phase scripts (`v0.1.0`–`v0.4.0`) & `OODLengthSweep`:** `[42]`
- **`v1.0.0` `BenchmarkRunner` & `AblationRunner` (`configs/experiments.yaml`):** `[42, 123, 456]`

---

## 2. Test Suite & Reproducibility Verification

### 2.1 Existing Pytest Suite
- **Command:** `python -m pytest -v`
- **Result:** **99 passed, 0 failed, 0 skipped** in **317.72s (0:05:17)**.
- **Test files verified:**
  - `tests/test_phase1_core.py` (core stability $T=32$, param budgets, gradient flow, all 4 `TaskMode`s, OOD sinusoidal extrapolation)
  - `tests/test_phase1_tasks.py` (7-task shapes/determinism, hash-bucket split isolation, OOD lengths, grid BFS, task semantics)
  - `tests/test_phase1_training.py` (loss adapter/metrics, checkpoint roundtrip, resume training, parity smoke train, CLI inspect-ckpt)
  - `tests/test_phase2_graph.py` (`NodeModule` shapes/zero-init/Net2Wider, DAG invariants/serialization, ablation masking, all 7 tasks/budgets, topology reload)
  - `tests/test_phase2_plasticity.py` (DAG invariants under growth/widen/rewire/prune, exact zero-init `< 1e-6`, Net2Wider `< 1e-5`, gradient flow into grown node, multi-signal pruning safety, evolved checkpoint roundtrip)
  - `tests/test_phase3_evolution.py` (AdamW state preservation + $c_j^{-2}$ scaling, rollback exactness on NaN candidate, `ArchitectureScorer` penalties, ablation guard blocking useful prune)
  - `tests/test_phase3_integration.py` (10+2 epoch end-to-end evolution + checkpoint + resume on `grid_symbolic`)
  - `tests/test_phase4_halting.py` (`PonderHaltingHead` simplex sum, hard $T_{\min} \le T \le T_{\max}$ bounds, `CONVERGENCE` early-exit & active slicing, easy/hard step differentiation)
  - `tests/test_phase4_integration.py` (`ponder_kl_loss` & gradient flow, `HYBRID` training + `Evaluator` histograms, halting checkpoint roundtrip)
  - `tests/test_phase5_baselines_plots.py` (`SmallGRUBaseline` & `SmallTransformerBaseline` budgets & 4 `TaskMode`s, all 6 300-DPI plots)
  - `tests/test_phase5_benchmarks.py` (`BenchmarkRunner`, `AblationRunner`, `OODLengthSweep` smoke tests)

### 2.2 Saved Checkpoint Inspection & Evaluation Verification
Note: `checkpoints/**/*.pt` are excluded via `.gitignore` (`checkpoints/**/*.pt`, `checkpoints/**/*.pth`), so git worktrees only contain `checkpoints/.gitkeep`; saved `.pt` checkpoints reside in the main repository checkout (`H:\HARSH_PROJECTS\PROMO things\VERA\checkpoints\v0.*`).

| Checkpoint | `inspect-ckpt` Status | `eval` Verification Result | Matches Phase Report? |
|---|---|---|---|
| `v0.4.0/grid_symbolic_vera_adaptive_evolve_best.pt` | **PASS** (`schema=1.0`, `vera=0.4.0`, `nodes=3`, `edges=8`, `params=19,959`) | `--split test --halting-mode hybrid`: `cell_accuracy=0.8090`, `exact_match=0.1220`, `mean_steps=5.34`, `compute_savings=11.00%`, `loss=0.4688` | Exact match with `v0.4.0` report |
| `v0.4.0/parity_cumulative_vera_adaptive_evolve_best.pt` | **PASS** (`schema=1.0`, `vera=0.4.0`, `nodes=3`, `edges=7`, `params=20,491`) | `--split ood_test --halting-mode hybrid --t-max 16`: `token_accuracy=0.7199`, `exact_match=0.0900`, `mean_steps=16.00`, `compute_savings=0.00%`, `loss=1.1867` | Exact match with `v0.4.0` report |
| `v0.1.0/parity_cumulative_StaticRecursiveModel_best.pt` | **PASS** (`schema=1.0`, `vera=0.1.0`, `params=26,786`) | `--split test`: `token_accuracy=0.9384`, `exact_match=0.6680`; `--split ood_test --t-max 16`: `token_accuracy=0.7676`, `exact_match=0.1740` | Exact match with `v0.1.0` report |
| `v0.3.0/sorting_vera_evolve_best.pt` | **FAIL** (`RuntimeError`: missing `halting_controller.halting_head.proj.weight`, `proj.bias`) | Not loadable without `strict=False` | Schema break in `v0.4.0` |
| `v0.2.0/balanced_parens_VERAModel_best.pt` | **FAIL** (`RuntimeError`: missing `halting_controller.halting_head.proj.weight`, `proj.bias`) | Not loadable without `strict=False` | Schema break in `v0.4.0` |

### 2.3 Fresh Deterministic Verification Run (`configs/cpu_small.yaml`)
Running `VERAModel` (`halting_mode="hybrid"`, `SelfEvolutionController` + `ContributionTracker`, `parity_cumulative`, `seed=42`, `epochs=2`, `batch_size=64`, `train=256/val=64/test=64`, `warmup_epochs=1`, `interval_epochs=1`, `trial_steps=4`) twice in isolated temporary directories yielded bit-identical outputs:
- **Run 1:** `(test_accuracy=0.5528571428571428, test_loss=0.6876605749130249, mean_steps=5.0, active_params=25746, evolution_events=2)`
- **Run 2:** `(test_accuracy=0.5528571428571428, test_loss=0.6876605749130249, mean_steps=5.0, active_params=25746, evolution_events=2)`

---

## 3. V1 Baseline & Ablation Summary

### 3.1 `v1.0.0` Multi-Seed Benchmark (`results/tables/benchmark_summary.json`, 4 Tasks × 6 Models × 3 Seeds = 72 Runs)
| Task | `vera_full` Acc (`Exact`) | `static_recursive` Acc | `mlp` Acc | `unrolled_resnet` Acc | `small_gru` Acc (`Exact`) | `small_transformer` Acc | `vera_full` Steps / Params |
|---|---:|---:|---:|---:|---:|---:|---:|
| `parity_cumulative` | `0.7565 ± 0.0688` (`0.1611`) | `0.6383 ± 0.0151` | `0.5435 ± 0.0046` | `0.5608 ± 0.0325` | **`0.9105 ± 0.1251`** (`0.6667`) | `0.5435 ± 0.0046` | `6.00` / `24,646` |
| `sorting` | `0.2944 ± 0.0164` (`0.0000`) | `0.3865 ± 0.0175` | `0.4107 ± 0.0073` | `0.4581 ± 0.0368` | **`0.4969 ± 0.0180`** (`0.0033`) | `0.2530 ± 0.0216` | `6.00` / `26,392` |
| `balanced_parens` | `0.7333 ± 0.0289` (`0.7333`) | `0.7278 ± 0.0564` | `0.4656 ± 0.0523` | `0.7500 ± 0.0666` | **`0.8233 ± 0.0491`** (`0.8233`) | `0.5567 ± 0.0633` | `6.00` / `21,872` |
| `grid_symbolic` | `0.8093 ± 0.0055` (`0.1089`) | `0.8144 ± 0.0079` | `0.8079 ± 0.0111` | `0.8141 ± 0.0064` | **`0.8166 ± 0.0080`** (`0.1167`) | `0.8074 ± 0.0125` | **`5.52`** (`7.93%` sav) / `24,371` |

### 3.2 `v1.0.0` Multi-Seed Ablations (`results/tables/ablation_summary.json`, 3 Tasks × 6 Variants × 3 Seeds = 54 Runs)
- **`parity_cumulative`:** `vera_full` (`0.7115`, `6.00` steps) > `no_evolution` (`0.6979`, `-1.36 pts`) > `random_growth` (`0.5970`, `-11.45 pts`); `no_pruning` (`0.7357`), `fixed_depth_T4` (`0.6647`), `fixed_depth_T8` (**`0.8344`**, `0.4093` exact).
- **`balanced_parens`:** `vera_full` (`0.6827`, **`18,685` params** via `prune_node` `-4,780` params) > `no_pruning` (`0.6720`, `23,465` params) > `no_evolution` (`0.6667`) > `random_growth` (`0.6560`); `fixed_depth_T4` (`0.6213`), `fixed_depth_T8` (`0.7147`).
- **`grid_symbolic`:** `vera_full` (`0.8107`, `5.84` steps, `2.62%` savings), `no_evolution` (`0.8095`, `5.74` steps, `4.38%` savings), `no_pruning` (`0.8074`, `5.39` steps, `10.13%` savings), `fixed_depth_T4` (`0.8146`), `fixed_depth_T8` (`0.8152`).

### 3.3 `v1.0.0` OOD Length Sweep (`results/tables/ood_sweep_summary.json`, `L = 8..48`, `seed=42`)
- **`parity_cumulative`:** `small_gru` achieved `1.0000` at every `L in [8..48]`; `static_recursive` dropped `1.0000 (L=8) -> 0.7625 (L=48)`; `vera_full` dropped `0.9463 (L=8) -> 0.6837 (L=48)` (still `+19.08 pts` above `small_transformer`'s `0.4929`).
- **`ood_length_gen`:** `small_gru` (`0.5837 -> 0.2094`) > `vera_full` (`0.5038 -> 0.1533`) > `static_recursive` (`0.4338 -> 0.1440`) > `small_transformer` (`0.2900 -> 0.1402`).

### 3.4 Earlier Phase Coverage (`v0.1.0`–`v0.4.0`)
- **`modular_arithmetic`:** Only tested in `v0.1.0` (`0.0840` `StaticRecursiveModel`, `0.0660` `MLPBaseline`, `0.0860` `UnrolledResNet`), `v0.2.0` (`0.0640` `VERAModel`), and `v0.3.0` (`0.0640–0.0940`). Never solved above ~7.7% random chance.
- **`sequence_copy_reverse`:** Only tested in `v0.1.0` (`0.3555` `StaticRecursiveModel`, `0.0020` exact) and `v0.2.0` (`0.2643` `VERAModel`, `0.0000` exact). Dropped from `v0.3.0`, `v0.4.0`, and `v1.0.0`.

---

## 4. Discrepancies Found Between Docs, Configs, Experiments, Results, & Code

1. **Stale Graph Reference Bug in `BenchmarkRunner` / `AblationRunner` (`final_nodes` & `final_edges`):**
   - `src/vera/evaluation/benchmarks.py` lines 281–283 bind `graph_obj = getattr(model, "graph", None)` *before* `trainer.fit()`, and lines 333–334 read `len(graph_obj.nodes)` / `len(graph_obj.edge_weights)` *after* training.
   - Because `SelfEvolutionController._restore_snapshot()` (`src/vera/evolution/controller.py:836`) calls `model.load_topology(...)`, replacing `model.core.graph` with a brand-new `ComputationalGraph` instance, `graph_obj` stays pinned to the discarded initial 4-node/12-edge graph!
   - **Empirical impact in V1 results:** In `ablation_summary.json`, `balanced_parens` `vera_full` (all 3 seeds) executed `prune_node` (`nodes_before=4 -> nodes_after=3`, `active_params: 23,465 -> 18,685`), yet `final_nodes_mean` is reported as `4.0`! Likewise in `benchmark_summary.json`, `parity_cumulative` seed 42, `sorting` seed 456, and `grid_symbolic` seed 456 grew `4 -> 5` nodes while `final_nodes` logged `4` (and `balanced_parens` seed 123 pruned `4 -> 3` while `final_nodes` logged `4`).
2. **Hyperparameter, Sample, and Profile Overrides vs Configs:**
   - `configs/experiments.yaml` declares `base_profile: configs/cpu_medium.yaml`, yet **zero** runs in `v0.1.0`–`v1.0.0` ever executed `cpu_medium.yaml` (`hidden_dim=96`, `epochs=30`, `5000/1000/1000/1000`).
   - `experiments/run_v1_final_suite.py` aggressively overrides `configs/cpu_small.yaml` (`epochs=20`, `batch_size=32`, `lr=0.002`, `2000/500/500/500`, `warmup_epochs=4`, `trial_steps=25`, `ablation_probe_batches=4`, `ood_t_max=16`):
     - `BenchmarkRunner`: `epochs=8`, `batch_size=64`, `lr=0.003`, `samples=1000/300/300/300`, `warmup_epochs=3`, `trial_steps=10`, `ablation_probe_batches=2`.
     - `AblationRunner`: `epochs=8`, `batch_size=64`, `lr=0.003`, `samples=800/250/250/250`, `warmup_epochs=2`, `trial_steps=8`, `ablation_probe_batches=2`.
     - `OODLengthSweep`: `epochs=10`, `lr=0.002`, `warmup_epochs=3`, `trial_steps=12`, `max_ood_t=24` (`L=48` uses `T=18 > cpu_small.yaml ood_t_max=16`).
3. **Checkpoint Backwards-Compatibility & Missing Baseline Loaders (`src/vera/training/checkpoint.py`):**
   - `v0.2.0` and `v0.3.0` `VERAModel` checkpoints use `CHECKPOINT_SCHEMA_VERSION = "1.0"`, yet fail `load_checkpoint` / `inspect-ckpt` in `v1.0.0` because `model.load_state_dict(..., strict=True)` rejects missing `halting_controller.halting_head.proj.weight` and `proj.bias` added in `v0.4.0`.
   - `_instantiate_model_from_payload` (`checkpoint.py:139-180`) handles `StaticRecursiveModel`, `MLPBaseline`, `UnrolledResNet`, and `VERAModel`, but omits `SmallGRUBaseline` and `SmallTransformerBaseline`.
4. **Task Suite & `TaskMode.TABULAR` Coverage Gaps:**
   - `v1.0.0` `BenchmarkRunner` covered only 4/7 tasks (dropping `modular_arithmetic`, `sequence_copy_reverse`, and `ood_length_gen` from the main benchmark).
   - `configs/experiments.yaml:41` sets `modular_arithmetic.include_tabular_two_arg: true`, but `src/vera/data/tasks.py` never generates tabular 2-arg samples (`TaskMode.TABULAR` is unexercised by all 7 registered tasks).
5. **PonderNet Conditioning & Halting Near `T_max`:**
   - `docs/mathematical_model.md` §5.1 specifies $\lambda_t = \sigma(w_{\text{halt}}^\top [\bar{h}_t ; r_t] + b_{\text{halt}})$, whereas actual `PonderHaltingHead.forward` (`src/vera/computation/halting.py:129-150`) concatenates `[h_bar, (step_idx + 1) / t_max]` and ignores $r_t$.
   - In `benchmark_summary.json` and `ablation_summary.json`, `vera_full` halted at `6.00` steps (`100%` at `T_max`) on all 3 sequential tasks (`parity_cumulative`, `sorting`, `balanced_parens`), achieving early exit only on `grid_symbolic` (`5.52` / `7.93%` in benchmark, `5.84` / `2.62%` in ablation). Injecting `e_step(t)` into `s_t = step_norm(h_t + u + e_step(t))` prevents fixed-point convergence $r_t < 0.02$.
   - Moreover, `SelfEvolutionController._run_trial_steps` (`controller.py:873`) trains with `loss_adapter.compute_loss(logits, batch)` rather than `compute_ponder_task_loss`, omitting `ponder_kl_loss` during structural trials.
6. **Unmatched Baseline Parameter Budgets (`MLPBaseline`, `UnrolledResNet`) & `cpu_medium` Overrun:**
   - `configs/experiments.yaml` specifies `param_match_tolerance: 0.10`, yet on `cpu_small.yaml`, `MLPBaseline` (`42,578–44,324`) is ~80% larger than `vera_full` (`23,320–25,066`), and `UnrolledResNet` (`107,042–108,788`) is ~4.4× larger (violating `cpu_small.yaml` `max_params=100,000`).
   - On `configs/cpu_medium.yaml`, `UnrolledResNet` reaches **`549,314–552,788`** parameters (>2.2× the `250,000` hard cap!), and `VERAModel` initializes at `98,553–102,027` params (leaving almost zero headroom below `target_active_params=100,000`).
7. **Validation/Evolution Selection Leakage (4 Splits Instead of 5):**
   - `build_task_dataloaders` provides only `train / val / test / ood_test`. `Trainer.fit` passes the same `val_loader` to both `Evaluator.evaluate` (checkpoint selection) and `SelfEvolutionController.maybe_evolve` (probe gradients, ablation deltas, and `ArchitectureScore` selection).
   - `tasks.py:_belongs_to_split` returns `True` unconditionally for `ood_test`, relying on length/grid-size disjointness rather than hash partitioning.
8. **Metric & Step-Count Comparison Nuances:**
   - `Evaluator` / `TaskLossAdapter` alias `accuracy = token_accuracy = masked_token_accuracy = cell_accuracy`, and `ood_length_gen`'s `primary_metric="ood_accuracy_mean"` is absent from `metrics` dict (falling back to `acc`).
   - `SmallGRUBaseline` and `SmallTransformerBaseline` report `steps_taken = num_layers = 2`, so `estimate_step_flops` (`2 * params * avg_tokens * steps`) multiplies GRU params by `2` layers even though `nn.GRU` performs `2 * L` sequential recurrent steps, understating GRU sequential compute vs VERA's `T=6`.
9. **Init Node Count Difference Across Phase Reports vs `v1.0.0`:**
   - `v0.2.0` Study B, `v0.3.0`, and `v0.4.0` explicitly started from a 3-node minimal DAG (`MINIMAL_INIT_TYPES`, `~19.7k` params), whereas `v1.0.0` `BenchmarkRunner`/`AblationRunner` started from `cpu_small.yaml`'s 4-node DAG (`~23.3k` params), restricting `prune_node` headroom against `min_nodes=3`.

---

## 5. Detailed 11-Component Code Audit

| # | Component | Exact Location | Verified Implementation Details & Code-Level Findings |
|---|---|---|---|
| 1 | **`RecursiveCore`** | `src/vera/models/core.py:313-398` | Implements `step(h_t, u, attention_mask, t, **graph_kwargs)` and `forward(...)`. Computes `s_t = step_norm(h_t + u + e_step(t))` (sinusoidal step PE with on-the-fly fallback for `t >= max_step_embed`), `delta_h = self.graph(s_t, attention_mask, **graph_kwargs)`, `gate = sigmoid(gate_proj(cat([h_t, u])))`, `h_next = out_norm(h_t + damping * (gate * delta_h)) * mask`. **Finding:** `e_step(t)` directly perturbs `s_t` every step, hindering state convergence ($r_t \to 0$) on sequential tasks; lacks directional/causal recurrence across sequence positions $L$. |
| 2 | **`ComputationalGraph`** | `src/vera/models/graph.py:321-622` | Manages `nn.ModuleDict` (`nodes`), `nn.ParameterDict` (`edge_weights` keyed `src__to__dst`), `topo_order`, `adjacency`, `has_path_in_to_out`, `serialize_topology`, `from_topology`, and `build_default`. Scales incoming edge sums by `1/sqrt(len(srcs))`. Supports `record_hooks` (`retain_grad()`) and `ablate_node_id`. **Finding:** Sequential Python iteration over `topological_nodes()` and `edge_weights` creates noticeable CPU dispatch overhead (`0.71–1.12 ms/sample` vs `0.15–0.31 ms` for `nn.GRU`). Also, `build_default` partitions nodes into 2 stages with `0.5` / `1.0` edge weights and $1/\sqrt{k}$ fan-in scaling, diluting early signal vs `StaticResidualBlock`. |
| 3 | **`NodeModule`** | `src/vera/models/graph.py:126-318` | Supports all 4 `NodeType` primitives (`low_rank_ffn`, `glu_mlp`, `token_conv_mix`, `global_ctx_mix`), each preserving `(B, L, d) -> (B, L, d)` with pre-RMSNorm and padding masks. Implements `zero_init_output()`, `widen_rank(...)` (Net2Wider with saliency sampling and $1/c_j$ outgoing scaling), `param_count()`, and `estimate_flops()`. **Finding:** `token_conv_mix` uses symmetric `k=3, padding=1` `DWConv1d` (non-causal, bidirectional window of 3) and `global_ctx_mix` uses global mean FiLM; neither implements a directional/causal sequential scan (`CausalNode`), explaining why `SmallGRUBaseline` dominated `parity_cumulative`, `sorting`, and `sequence_copy_reverse`. |
| 4 | **`StructuralPlasticity`** | `src/vera/evolution/plasticity.py:111-591` | Implements `add_node_zero_init`, `widen_node_net2net`, `is_node_prunable`, `select_prunable_nodes`, `prune_node`, `add_edge_zero_init`, `prune_edge`, `rewire_edge`, plus `MutationRecord` tracking `edge_rescalings`, `widen_remap`, `added_param_names`, `removed_param_names`. Correctly rescales existing incoming edges by $\sqrt{k_{\text{new}}/k_{\text{old}}}$ to preserve `1/sqrt(k)` aggregation exactly. **Finding:** Zero-init `add_node` passes `< 1e-6` preservation tests cleanly, but new nodes initially get zero gradient on internal input weights on step 1 until `w_out` moves off zero; `widen_node_net2net` uses `torch.multinomial` (depends on global RNG state). |
| 5 | **`SelfEvolutionController`** | `src/vera/evolution/controller.py:398-1112` | Implements `should_trigger` (warmup + periodic + relative plateau), `propose_candidates` (round-robin across expansion, rewire, prune with `ablation_delta <= simplify_loss_tol` guard), `_run_probe_pass`, `_run_trial_steps` (`2 * trial_steps` for `add_node`), `evaluate_and_step`, and `maybe_evolve` with JSONL logging and per-operator cooldowns. **Finding:** (a) `_restore_snapshot` replaces `model.core.graph` via `load_topology`, causing stale reference bugs if callers cache `model.graph`; (b) `_run_trial_steps` omits `ponder_kl_loss` in `HYBRID`/`PONDER` mode; (c) `add_node` only wires from `INPUT_NODE` (or `valid_srcs[-1]` into `OUTPUT_NODE`) and cycles `allowed_node_types` deterministically rather than adapting to task needs; (d) evaluates on the same `val_loader` used for model checkpointing. |
| 6 | **`ArchitectureScorer`** | `src/vera/evolution/controller.py:81-200` | Computes `ScoreBreakdown`: `val_loss + lambda_param * (active_params / target_active_params) + mu_compute * ((step_flops * eval_steps) / compute_budget) + nu_instability * instability_penalty`, returning `1e6` penalty / `inf` total on non-finite values. **Finding:** `compute_budget` defaults to `target_active_params * 64 * t_max` (hardcoded `64` token factor rather than actual `batch_tokens` * baseline FLOPs), so `compute_cost` scales linearly with `batch_tokens` of the last validation batch (`last_tokens` in `_evaluate_validation:502`, which could even be a smaller trailing batch!). |
| 7 | **`OptimizerStatePreserver`** | `src/vera/evolution/controller.py:215-393` | Captures AdamW `(exp_avg, exp_avg_sq, step)` keyed via `named_stable_parameters()`. `remap_snapshot` evicts pruned keys, rescales edge moments (`m *= kappa`, `v *= kappa^2`), and remaps `widen_remap` (`exp_avg / c_j`, `exp_avg_sq / c_j^2` on outgoing `.w2.`, `.w_out.`, `.pw_out.`, `.ctx_up.`). `apply_to_optimizer` rebuilds single param group cleanly. **Finding:** Assumes a single `param_group` (`saved_groups[0]`) in `apply_to_optimizer:350-360`—multi-param-group optimizers (e.g., separate LR for controller/halting head in V2) would be collapsed into one group. |
| 8 | **`AdaptiveComputationController`** | `src/vera/computation/halting.py:175-446` | Unifies `HaltingMode` (`FIXED`, `CONVERGENCE`, `PONDER`, `HYBRID`) and emits `AdaptiveOutput`. Enforces `t_min <= steps_taken <= t_max` and implements dynamic active-sample slicing (`active_idx`, `keep`) during eval/convergence passes. **Finding:** When `self.training` is `True` and `mode == HaltingMode.CONVERGENCE`, execution enters the active-slicing inference branch (section 3) rather than a dedicated training branch. |
| 9 | **PonderNet halting** | `src/vera/computation/halting.py:119-173`, `266-319`, `397-400`; `src/vera/training/losses.py:360-414` | `PonderHaltingHead` predicts $\lambda_t \in [10^{-5}, 1-10^{-5}]$, builds Markov stopping distribution $p_t$ summing to 1, and `compute_ponder_task_loss` computes $\mathbb{E}_{t \sim p}[\mathcal{L}_{\text{task}}(\hat{y}_t, y)] + \beta_{\text{ponder}} D_{\text{KL}}(p \| p_G(\lambda_{\text{prior}}))$. **Finding:** Uses `[h_bar_t ; (step_idx+1)/t_max]` instead of $r_t$ from the math spec; `init_bias=-1.0` ($\lambda \approx 0.269$) with `ponder_beta=0.01` and `ponder_cdf_threshold=0.90` rarely hits 0.90 CDF before `t_max=6` unless explicitly incentivized. |
| 10 | **Convergence-based halting** | `src/vera/computation/halting.py:50-117`, `376-396` | `ConvergenceMonitor` tracks relative state residual $r_t$ and output KL/L2 divergence $d_{\text{out}, t}$, requiring `patience` consecutive stable steps for `t + 1 >= t_min`. **Finding:** Because `d_out_active` is `None` at `t=0`, `update_patience` forces `stable=False` at `t=0` (requiring at least `t >= 1` for first stable count, consistent with `t_min >= 2`), and because `e_step(t)` keeps changing `s_t`, `r_t` stays $> 0.02$ on parity/sorting/parens. |
| 11 | **Hybrid halting** | `src/vera/computation/halting.py:266-319`, `322-446` (`401-406`) | Trains via PonderNet expected-loss + KL objective (`PONDER` training branch) and evaluates via OR-combination of convergence patience, Ponder CDF $\ge 0.90$, or confidence $\lambda_t \ge 0.85$ with active-sample slicing and hard `T_max` cap. **Finding:** Achieved `7.93%–11.00%` compute savings on `grid_symbolic`, `0.87%` on `balanced_parens` (`v0.4.0`), and `0.00%` on `parity_cumulative`/`sorting` in `v1.0.0`. |

---

## 6. Strengths, Limitations, & Implementation Risks for V2

### 6.1 Key V1 Strengths to Preserve
1. **Clean CPU-First Engineering & Determinism:** 99/99 tests pass; single-process Windows `DataLoader(num_workers=0)` + `float32` keeps peak RSS `88.3–417.5 MB` (well below `1.0 GB`).
2. **Exact Function-Preserving Plasticity:** Zero-init residual node insertion (`< 1e-6`), Net2Wider rank expansion (`< 1e-5`), fan-in $\sqrt{k_{\text{new}}/k_{\text{old}}}$ edge rescaling, and AdamW moment scaling ($m/c_j, v/c_j^2$) are rock-solid and rigorously unit-tested.
3. **Rollback & Causal Utility Tracking:** `SelfEvolutionController` + `ContributionTracker` consistently beat unvalidated random growth (`+11.45 pts` on `parity_cumulative`) and prevented catastrophic rewiring spikes (`+0.6713` on `sorting`).
4. **Unified `TaskBatch` & `EvalReport` Abstractions:** Clean support for `seq2seq`, `seq_cls`, `grid2grid`, and `tabular` under one pipeline.

### 6.2 Key V1 Limitations & V2 Implementation Risks
1. **Risk 1 — Lack of Directional/Causal Primitive (`V2.0.2`):** Symmetric `k=3` conv + global mean FiLM cannot compete with `SmallGRUBaseline` on exact sequential prefix/order/arithmetic tasks (`parity_cumulative`, `sorting`, `sequence_copy_reverse`, `modular_arithmetic`). V2 must design a vectorized/compiled `CausalNode` without slow Python loops over sequence length $L$, or CPU runtime will exceed budgets at $L=64..128$.
2. **Risk 2 — Stale Graph Handle & Optimizer Multi-Group Collapse (`V2.0.3`):** Replacing `model.core.graph` inside `_restore_snapshot()` breaks any external reference (`benchmarks.py` `graph_obj` bug) and `OptimizerStatePreserver.apply_to_optimizer` flattens multiple `param_groups` into one. V2 must always resolve `model.graph` dynamically and preserve per-group optimizer hyperparams.
3. **Risk 3 — `val` Split Contamination (`V2.0.1`):** Using one `val` split for both evolution decisions and hyperparameter/checkpoint selection risks overfitting `evo` to `val`. V2 must enforce strict 5-split isolation (`train / evo_val / hparam_val / final_test / ood_test`) with hash-bucket verification even for OOD generators where applicable.
4. **Risk 4 — Halting Coupling to `e_step(t)` & `compute_budget` Batch-Size Bug (`V2.0.4`):** Decoupling `e_step(t)` from state convergence measurement, feeding $r_t$ / confidence signals properly, and normalizing `ArchitectureScorer.compute_budget` by actual `batch_tokens` (not hardcoded `64`) are required to reach $\ge 15\%$ compute savings without accuracy loss.
5. **Risk 5 — Checkpoint Schema & Editable Install Drift (`V2.0.1` / `V2.0.7`):** Bump `CHECKPOINT_SCHEMA_VERSION` cleanly when adding new V2 module weights, add `SmallGRUBaseline`/`SmallTransformerBaseline` support to `_instantiate_model_from_payload`, and ensure worktrees run with `PYTHONPATH=src` (not the main repo's editable `.pth`).
6. **Risk 6 — `cpu_medium.yaml` Budget Overruns (`V2.0.1` / `V2.0.6`):** As observed, `UnrolledResNet` at `d=96` hits `~550k` params (violating the `250k` hard cap) and `VERAModel` at `init_nodes=6, rank=32, d=96` starts at `~99k–102k` params. V2 configs (`v2_cpu_small.yaml`, `v2_cpu_medium.yaml`) must calibrate baseline widths/depths (`param_match_tolerance`) and initial graph size so both VERA and all baselines stay strictly within `< 250k` (and preferred `< 100k` active) params.
