# VERA A-to-Z Versioned Build Roadmap (`v0.0.1` $\to$ `v1.0.0`)

**Project:** Variable-structure Evolving Recursive Architecture (VERA)  
**Environment:** Windows 11, Intel Core i7-10510U (4C/8T), 8 GB RAM, Python 3.13.14, PyTorch 2.12.0+cpu, NumPy 2.4.6, scikit-learn 1.9.0, Matplotlib, pytest 9.1.1, PyYAML 6.0.3.

---

## 1. The 7 Synthetic Benchmark Tasks

All 7 tasks live in `src/vera/data/tasks.py`, conform to `TaskBatch` (`src/vera/data/base.py`), and generate deterministic splits via `seed`.

| # | Task Key (`name`) | Mode | Input & Sequence Spec | Target & Metric | Dataset Sizes (`small` / `medium`) |
|---|---|---|---|---|---|
| 1 | `parity_cumulative` | `seq2seq` | Binary tokens `{0, 1}` (+ PAD=`2`), train $L \in [6, 16]$, OOD $L \in [20, 48]$ | Per-prefix parity $\big(\sum_{j \le \ell} x_j\big) \bmod 2 \in \{0, 1\}$; **token accuracy** & **exact sequence match** | `2k/500/500` / `5k/1k/1k` |
| 2 | `sequence_copy_reverse` | `seq2seq` | Mode token (`COPY=0`, `REV=1`) + payload tokens `{2..9}` + `SEP=10` + query slots `MASK=11` ($L_{\text{payload}} \in [4, 12]$) | Predict exact copied or reversed payload on masked slots (`target_mask=1` only on output slots); **masked token accuracy** & **exact match** | `2k/500/500` / `5k/1k/1k` |
| 3 | `modular_arithmetic` | `seq_cls` | Multi-step modular expression `[a_0, op_1, a_1, ..., op_k, a_k]` with $a_i \in \{0..p-1\}$ ($p=13$), $op \in \{+, -, \times\}$, $k \in [2, 5]$ (plus `tabular` 2-arg variant) | Exact expression result $\bmod\ p \in \{0..12\}$; **top-1 accuracy** | `2k/500/500` / `6k/1k/1k` |
| 4 | `sorting` | `seq2seq` | Unsorted integer sequence $x_\ell \in \{0..19\}$, $L \in [5, 12]$ | Sorted sequence $\text{sort}(x)$ at each position; **position accuracy** & **exact sequence match** | `2k/500/500` / `5k/1k/1k` |
| 5 | `balanced_parens` | `seq_cls` | Dyck-2 strings `()[]` (4 bracket tokens + PAD), $L \in [4, 18]$ (50% valid, 50% hard-negative single-swap/mismatch) | Binary validity `{0, 1}` (optional auxiliary max-depth); **accuracy** & **F1** | `2k/500/500` / `5k/1k/1k` |
| 6 | `ood_length_gen` | `seq2seq` | Variable-length algorithmic composition (running modular prefix sum $\bmod\ 5$ + Dyck depth parity), train $L \in [4, 16]$, val $L \in [4, 16]$, OOD test $L \in \{20, 28, 36, 48\}$ | Per-step state prediction; **ID accuracy** vs **OOD accuracy degradation curve** | `2k/500/1k` / `6k/1k/1.5k` |
| 7 | `grid_symbolic` | `grid2grid` | Flattened $4\times 4$ (`small`) or $5\times 5$ (`medium`) symbolic grid with 2D sinusoidal PE: source cell (`1`), obstacles (`2`), empty (`0`), target (`3`) $\to$ multi-hop flood-fill / shortest-path reachability & directional marker (`{0..4}`) | Per-cell symbolic state prediction (requires multi-step spatial propagation across recursion $t$); **cell accuracy** & **exact grid match** | `2k/500/500` / `5k/1k/1k` |

---

## 2. Versioned Milestones & Execution Plan

### `v0.0.1` — Phase 0: Foundations, Literature, Spec & Environment
- **Deliverables:**
  - `pyproject.toml`, `requirements.txt`, `src/vera/__init__.py` (`__version__ = "0.0.1"`), directory `.gitkeep` files.
  - `docs/research_review.md` (TRM 2510.04871, HRM 2506.21734, Self-Motivated Growing NN 2026, Autoplastic NN 2026, NEAT/Net2Net/SNIP/RigL/Continual Backprop/ACT/PonderNet).
  - `docs/mathematical_model.md`, `docs/architecture.md`, `docs/roadmap_a_to_z.md`.
  - `configs/cpu_small.yaml`, `configs/cpu_medium.yaml`, `configs/experiments.yaml`.
- **Acceptance Criteria:**
  - `python -c "import vera, torch, numpy, sklearn, matplotlib, yaml, pytest"` succeeds cleanly.
  - All 3 YAML files parse with `yaml.safe_load` and match `VERAConfig` schema.
  - Every commit in git strictly obeys 1-file-per-commit.

---

### `v0.1.0` — Phase 1: Minimal Recursive Baseline & Benchmark Suite
- **Goal:** Prove end-to-end training, shared-weight recursive stability, unified 7-task data pipeline, and checkpointing on CPU before introducing dynamic topology.
- **Modules to Implement:**
  - `src/vera/utils/`: `config.py`, `seed.py`, `profiling.py`
  - `src/vera/data/`: `base.py`, `tasks.py` (all 7 synthetic tasks)
  - `src/vera/models/core.py`: `RMSNorm`, `SinusoidalPositionalEncoding` (1D & 2D), `InputAdapter`, `Encoder`, `Decoder`, `RecursiveCore` (with a fixed `StaticResidualBlock` matching the graph forward signature)
  - `src/vera/models/baselines.py`: `StaticRecursiveModel`, `MLPBaseline`, `UnrolledResNet`
  - `src/vera/training/`: `losses.py`, `checkpoint.py` (`v1.0` schema without dynamic graph yet), `trainer.py`
  - `src/vera/evaluation/evaluator.py`
  - `src/vera/cli.py` (`train`, `eval`, `inspect-ckpt`)
- **Training & Evaluation Protocol (`v0.1.0`):**
  - Optimizer: `AdamW(lr=2e-3, weight_decay=1e-2)`, cosine LR schedule, gradient clipping `1.0`.
  - Fixed recursion $T = 4$ (`cpu_small`) or $T = 6$ (`cpu_medium`).
  - Train 15–30 epochs per task; log train/val loss, primary metric, active params, step FLOPs, CPU wall time, and peak RSS.
- **Acceptance Tests (`tests/test_phase1_*.py`):**
  - `test_tasks_shapes_and_determinism`: all 7 tasks emit valid `TaskBatch` shapes, non-empty masks, reproducible datasets for fixed seed.
  - `test_recursive_core_stability`: running `RecursiveCore` for $T=32$ steps keeps $\|h_t\|_2$ finite and bounded (no NaN/Inf or exponential blowup).
  - `test_param_budget_cpu_small`: `StaticRecursiveModel` active params $\in [10\text{k}, 100\text{k}]$.
  - `test_checkpoint_roundtrip`: save $\to$ load produces bit-identical logits on fixed input.
  - `test_smoke_train_parity`: `cpu_small` trains `parity_cumulative` for 10 epochs in $< 15\text{s}$ and beats random chance ($> 85\%$ token accuracy).

---

### `v0.2.0` — Phase 2: Modular Computational Graph & Structural Plasticity
- **Goal:** Replace fixed core block with `ComputationalGraph` $G=(V, E)$ of `NodeModule`s and implement exact function-preserving growth, multi-signal pruning, and DAG rewiring.
- **Modules to Implement:**
  - `src/vera/models/graph.py`: `NodeType`, `NodeModule` (`LOW_RANK_FFN`, `GLU_MLP`, `TOKEN_CONV_MIX`, `GLOBAL_CTX_MIX`), `ComputationalGraph`
  - `src/vera/models/vera_model.py`: `VERAModel` using `ComputationalGraph`
  - `src/vera/evolution/metrics.py`: `ContributionTracker` (activity energy $A_v$, variance $S_v$, gradient Taylor saliency $I_v^{\text{grad}}$, edge saliency, validation ablation $\Delta\mathcal{L}_{\text{ablate}}$)
  - `src/vera/evolution/plasticity.py`: `StructuralPlasticity` (`add_node_zero_init`, `widen_node_net2net`, `prune_node`, `add_edge_zero_init`, `prune_edge`, `rewire_edge`)
  - Update `checkpoint.py` to serialize & reconstruct arbitrary `topology`.
- **Acceptance Tests (`tests/test_phase2_*.py`):**
  - `test_dag_topological_invariant`: all structural operators preserve $\pi(u) < \pi(v)$ and at least one path `__in__ -> __out__`.
  - `test_zero_init_growth_exact_preservation`: before vs after `add_node_zero_init` has $\max |\mathcal{F}_{G'}(s) - \mathcal{F}_G(s)| < 10^{-6}$ across random inputs and recursion steps $t=1..8$.
  - `test_net2wider_exact_preservation`: before vs after `widen_node_net2net` ($\eta = 0$) has $\max |\mathcal{F}_{G'}(s) - \mathcal{F}_G(s)| < 10^{-5}$.
  - `test_gradient_flows_into_grown_node`: one backward pass after `add_node_zero_init` produces non-zero gradients on the new node's output weights.
  - `test_multi_signal_pruning_safety`: respects `min_nodes`, `grace_period`, and bridge connectivity; pruned dead node degrades val loss by $\le 10^{-5}$.
  - `test_evolved_checkpoint_roundtrip`: grow + widen + rewire + prune $\to$ save checkpoint $\to$ load checkpoint $\to$ exact topology and identical forward outputs.

---

### `v0.3.0` — Phase 3: Self-Evolution Controller & Optimizer Preservation
- **Goal:** Automate structural search inside the training loop with `ArchitectureScore`, short candidate trials, rollback on regression, and stable-ID AdamW state preservation.
- **Modules to Implement:**
  - `src/vera/evolution/controller.py`: `ArchitectureScorer`, `OptimizerStatePreserver`, `SelfEvolutionController`
  - Integrate into `Trainer` (`src/vera/training/trainer.py`) and `cli.py` (`evolve` subcommand)
- **Training & Evolution Protocol (`v0.3.0`):**
  - Warm-up phase (epochs `0..4`): stabilize initial minimal graph (`4` nodes in `cpu_small`, `6` in `cpu_medium`).
  - Evolution checkpoints every $K_{\text{evo}} = 3$ epochs (or plateau trigger): propose $M_{\text{cand}} = 3$ mutations, run $E_{\text{trial}} = 30$ trial batches, score via:
    $$\text{ArchitectureScore} = \mathcal{L}_{\text{val}} + \lambda \frac{P_{\text{active}}}{P_{\text{budget}}} + \mu \frac{\text{FLOPs}_{\text{step}}\cdot \mathbb{E}[T]}{C_{\text{budget}}} + \nu\,\text{InstabilityPenalty}$$
  - Commit winner if improved beyond $\delta_{\text{accept}}$; otherwise rollback weights, topology, and optimizer state verbatim and log decision to `experiments/<run>/evolution_history.jsonl`.
- **Acceptance Tests (`tests/test_phase3_*.py`):**
  - `test_optimizer_state_preservation`: AdamW moments `(exp_avg, exp_avg_sq, step)` survive `add_node`, `widen_node`, and `prune_node` for all retained parameters, with $c_j^{-2}$ scaling verified for `widen_node`.
  - `test_rollback_exactness`: injecting a deliberately destructive/NaN candidate triggers rollback restoring identical `topology`, `state_dict`, and optimizer state.
  - `test_architecture_scorer_penalties`: confirms higher params/FLOPs/instability strictly increase `ArchitectureScore` when `val_loss` is held constant.
  - `test_end_to_end_evolution_run`: 15-epoch run on `modular_arithmetic` or `grid_symbolic` completes on CPU, logs $\ge 2$ evolution evaluations, respects `max_params` and `max_nodes`, and produces valid `evolution_history`.

---

### `v0.4.0` — Phase 4: Adaptive Recursive Computation Controller
- **Goal:** Enable variable, input-dependent recursion depth $T(x) \in [T_{\min}, T_{\max}]$ via state convergence, output stability, and PonderNet learned halting.
- **Modules to Implement:**
  - `src/vera/computation/halting.py`: `HaltingMode` (`FIXED`, `CONVERGENCE`, `PONDER`, `HYBRID`), `ConvergenceMonitor`, `PonderHaltingHead`, `AdaptiveComputationController`
  - Update `src/vera/training/losses.py` with `ponder_kl_loss`
  - Update `VERAModel.forward` and `Evaluator` to track mean/std/histogram of steps $T(x)$ and compute savings vs `FIXED(T_max)`.
- **Training & Evaluation Protocol (`v0.4.0`):**
  - Train with `HaltingMode.PONDER` (loss weighted by $p_t$ + $\beta_{\text{ponder}} D_{\text{KL}}(p \| p_G(\lambda_{\text{prior}}))$).
  - Evaluate inference under `FIXED`, `CONVERGENCE`, `PONDER`, and `HYBRID` (hard cap $T_{\max}$).
  - Verify adaptive compute allocation: easy/short inputs halt near $T_{\min}$ while hard/long inputs use deeper recursion up to $T_{\max}$.
- **Acceptance Tests (`tests/test_phase4_*.py`):**
  - `test_ponder_distribution_simplex`: $\sum_{t=1}^{T_{\max}} p_t^{(b)} = 1$ within $10^{-6}$ for all samples and $T_{\max} \in \{2, 6, 8, 16\}$.
  - `test_hard_limit_t_max`: `steps_taken` never exceeds `T_max` and never falls below `T_min`.
  - `test_convergence_early_exit`: constant/converged state halts at `T_min + patience - 1` under `CONVERGENCE` mode and slices active batch indices cleanly.
  - `test_adaptive_compute_differentiation`: on `ood_length_gen` or `balanced_parens` mixed difficulty, harder/longer examples exhibit higher mean $T(x)$ than trivial examples without accuracy collapse.

---

### `v1.0.0` — Phases 5 & 6: Baselines, Multi-Seed Ablations, Visualizations & Final Report
- **Goal:** Rigorous scientific evaluation comparing VERA against parameter-matched baselines and ablated variants across all 7 tasks and multiple seeds on CPU.
- **Modules to Implement:**
  - Complete `src/vera/models/baselines.py`: `SmallGRUBaseline`, `SmallTransformerBaseline` (matched to VERA's active param budget $\pm 10\%$).
  - `src/vera/evaluation/benchmarks.py`: `BenchmarkRunner`, `AblationRunner`, `OODLengthSweep`.
  - `src/vera/visualization/plots.py`:
    1. `plot_training_curves`: train/val loss & accuracy across epochs.
    2. `plot_architecture_evolution`: node count, active params, `ArchitectureScore`, and accepted/rejected edits over epochs.
    3. `plot_graph_topology`: directed DAG visualization showing `NodeType`, rank, edge weights, and node utility $U(v)$.
    4. `plot_halting_distribution`: histogram of $T(x)$ split by easy/ID vs hard/OOD inputs.
    5. `plot_pareto_frontier`: Accuracy vs Active Params & Accuracy vs CPU Inference FLOPs/ms across baselines and ablations.
    6. `plot_ood_generalization`: accuracy vs sequence length $L \in [8, 48]$ across VERA, Static Recursive, Transformer, and GRU.
  - `src/vera/cli.py`: `benchmark`, `ablate`, `visualize` subcommands.
  - `docs/final_report.md`: Verified empirical findings, tables (mean $\pm$ std across 3 seeds), hypothesis verdicts, failure modes, and CPU timing summary.
- **Acceptance Criteria (`v1.0.0`):**
  - Full `pytest` suite passes (unit + integration + acceptance, 0 failures, 0 skipped assertions).
  - Benchmark matrix executed across all 7 tasks $\times$ 3 seeds (`[42, 123, 456]`), plus ablation matrix (`no_evolution`, `random_growth`, `no_pruning`, `fixed_depth_T4`, `fixed_depth_T8`, `vera_full`).
  - All figures generated in `results/figures/` and summary tables in `results/tables/`.
  - `docs/final_report.md` reports ONLY directly observed metrics, parameter counts, FLOPs, and timings from actual runs.
