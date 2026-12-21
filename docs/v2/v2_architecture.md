# VERA V2 Architecture Reference

This document specifies the implemented module contracts, data flow, and calibrated CPU-first configurations for **VERA V2** (through `v2.0.5`, branch `v2`). Every class, signature, field, and threshold below reflects the actual source files under `src/vera/` and `configs/`.

---

## 1. High-Level System Architecture

```mermaid
flowchart LR
    subgraph Data["Data & Verification Layer"]
        D1["5-Split Task Pipeline\n(train / evo_val / hparam_val / final_test / ood_test)"]
        D2["DatasetManifest\n(SHA-256)"]
        D3["Pure-Python Verifiers\n(Benchmarks A-F)"]
        D4["CurriculumScheduler\n(replay + zero-leakage)"]
    end

    subgraph Model["VERAModel (src/vera/models)"]
        M1["InputAdapter\n(1D/2D Sinusoidal PE)"]
        M2["Encoder\n(u, h_0)"]
        M3["RecursiveCore\n(decoupled step_gate)"]
        M4["ComputationalGraph DAG\n(NodeModule + CausalNode)"]
        M5["Decoder\n(seq2seq/grid2grid/seq_cls/tabular)"]
    end

    subgraph Compute["Adaptive Computation"]
        C1["AdaptiveComputationController\n(fixed/convergence/ponder/hybrid/confidence)"]
        C2["PonderHaltingHead\n(h_bar, step_frac, r_t, H_t)"]
        C3["ConvergenceMonitor\n(r_t, KL delta, margin, entropy)"]
    end

    subgraph Evo["Self-Evolution & Plasticity"]
        E1["ContributionTracker\n(multi-signal U(v))"]
        E2["SelfEvolutionController\n(Rule-Based V2 / Learned)"]
        E3["StructuralPlasticity\n(zero-init, Net2Wider, prune, rewire)"]
        E4["OptimizerStatePreserver\n(multi-group AdamW)"]
    end

    D1 --> D4 --> M1 --> M2 --> M3
    D1 --> D2
    D1 --> D3
    M3 <--> M4
    M3 --> M5
    M3 <--> C1
    C1 <--> C2
    C1 <--> C3
    M4 --> E1 --> E2 --> E3 --> M4
    E2 <--> E4
```

---

## 2. Directional Recurrence & Dynamic Graph (`src/vera/models/`)

### 2.1 `CausalNode` (`src/vera/models/causal.py`)

Lightweight, loop-free CPU recurrence primitive with forward signature:

```python
CausalNode.forward(
    input_state: Tensor,                        # (B, L, d)
    previous_state: Tensor | None = None,       # 2D carry or 3D sequence
    context: dict[str, Any] | Tensor | None = None,  # mask/attention_mask/lengths/global_ctx
    direction: str | None = None,               # "forward" | "backward" | "bidirectional"
) -> tuple[Tensor, Tensor]                      # (y_seq (B, L, d), h_final (B, state_dim))
```

| Mechanism (`CAUSAL_MECHANISMS`) | Implementation | `state_dim` | Default Direction | Carry / Mask Semantics |
|---|---|---|---|---|
| `causal_gated` | `w_val(h)`, `sigmoid(w_gate(h))`, vectorized $O(\log_2 L)$ `associative_gated_scan`, `w_out(s)` | `rank` | `"forward"` | Masked tokens act as identity carry ($f=1, u=0$); outputs zeroed at pads |
| `causal_gru` | Low-rank `silu(w_in(h))` + fused C++ `nn.GRU(batch_first=True)` + `w_out(s)` | `rank` (or `2*(rank//2)` bidir) | `"forward"` | Uses `pack_padded_sequence` for bidir and `_reverse_valid_tokens` for backward |
| `causal_conv_scan` | Left-padded dilated depthwise `Conv1d` stack (`k=3, d=1`, `k=3, d=2`) + `associative_gated_scan` + `w_out(silu(s))` | `rank` | `"forward"` | Strictly causal left padding `(2, 0)` and `(4, 0)` with mask zeroing after each conv |
| `causal_bidir` | Dual forward (`r_fwd = rank//2`) and backward (`r_bwd = rank - r_fwd`) `associative_gated_scan` concatenated into `w_out(s)` | `r_fwd + r_bwd` | `"bidirectional"` | Independent `w_val_*`/`w_gate_*` projections and separate carry slices |

Plasticity methods on `CausalNode`:
- `zero_init_output()`: zeros `w_out.weight` and `w_out.bias` for exact function-preserving insertion.
- `widen_rank(delta_r, max_rank, noise_std=0.0)`: saliency-weighted Net2Wider expansion along the bottleneck (including exact 3-gate `nn.GRU` expansion in `_widen_gru_module` and split `r_fwd`/`r_bwd` expansion for `causal_bidir`). Returns `{local_param_name: (old_tensor, src_indices, slot_divisors)}` for AdamW moment adaptation.
- `param_count()` / `estimate_flops(batch_tokens)`: analytical parameter and per-token FLOP accounting.

### 2.2 `NodeModule` & `ComputationalGraph` (`src/vera/models/graph.py`)

`NodeType` supports **8** primitives preserving `(B, L, d) -> (B, L, d)` with pre-`RMSNorm`:
- Non-causal: `low_rank_ffn`, `glu_mlp`, `token_conv_mix`, `global_ctx_mix`
- Causal (`CAUSAL_NODE_TYPES`): `causal_gated`, `causal_gru`, `causal_conv_scan`, `causal_bidir`

`ComputationalGraph` enforces a strict DAG between virtual sentinel nodes `INPUT_NODE = "__in__"` (`topo_order = 0`) and `OUTPUT_NODE = "__out__"` (`OUTPUT_TOPO_ORDER = 1_000_000`):
- Directed edge weights stored in `nn.ParameterDict` keyed by `f"{src}__to__{dst}"` (`edge_key` / `parse_edge_key`).
- Incoming fan-in aggregation scales each node's weighted input sum by $1/\sqrt{|\text{srcs}|}$.
- Supports `carry_states: dict[str, Tensor]` forwarding for causal nodes, `record_hooks=True` (retaining input/output gradients for `ContributionTracker`), and `ablate_node_id` masking.
- `serialize_topology()` / `from_topology()` persist `GraphTopology(hidden_dim, nodes: list[NodeSpec], edges: list[EdgeSpec], next_node_index)`.
- `build_default()` constructs a 2-stage multi-hop DAG so distinct primitives compose within a single recursive step.

### 2.3 Decoupled `RecursiveCore` & `VERAModel` (`src/vera/models/core.py`, `src/vera/models/vera_model.py`)

- `InputAdapter`: maps token IDs (scaled by $\sqrt{d}$) or continuous vectors to `(B, L, d)` plus non-parametric `SinusoidalPositionalEncoding` (`mode in {"1d", "2d", "none"}`).
- `Encoder`: emits persistent input injection `u = inj_norm(inj_proj(e_in))` and initial state `h_0 = init_norm(silu(init_proj(e_in)))`.
- `Decoder`: handles all 4 `TaskMode`s (`seq2seq`/`grid2grid` per-position logits; `seq_cls`/`tabular` masked attention pooling with all-masked-row NaN guard).
- **`RecursiveCore` (`decouple_step_embed=True` by default in V2):**
  - When decoupled, adds `step_gate_proj` (`Linear(2*d, d)`, zero-initialized bias) and `step_proj` (`Linear(d, d, bias=False)`, std $0.1/\sqrt{d}$).
  - Step embedding $e_{\text{step}}(t)$ is injected *after* `step_norm(h_t + u)` via a learned sigmoid gate rather than corrupting the base normalized state `h_t + u`.
  - Exposes `step_with_intrinsic(...) -> (h_next, intrinsic_delta)` returning `intrinsic_delta = h_next - h_t` alongside automatic `carry_states` initialization whenever `graph.has_causal_nodes()` is true.
- **`VERAModel`:**
  - Composes `input_adapter`, `encoder`, `core` (wrapping `ComputationalGraph`), `decoder`, and `halting_controller`.
  - Exposes dynamic property `model.graph` (always resolving `self.core.graph` to avoid V1 Audit A4 stale-reference bugs after topology restoration).
  - `from_task_spec(task_spec, config, topology=None, t_steps=None, halting_mode=None)` wires `decouple_step_embed`, `confidence_margin_threshold`, and `entropy_threshold` from config.

---

## 3. 5-Split Data Pipeline, Manifests & Pure-Python Verifiers (`src/vera/data/`)

### 3.1 `TaskMode`, `TaskSpec`, `TaskBatch`, `DatasetManifest` (`src/vera/data/base.py`)

- `TaskMode`: `SEQ2SEQ`, `SEQ_CLS`, `TABULAR`, `GRID2GRID`.
- `TaskBatch`: unified collated container (`inputs`, `attention_mask`, `targets`, `target_mask`, `lengths`, `grid_shape`, `task_name`, `task_mode`) produced by `collate_task_batch` (right-padding variable lengths).
- `compute_dataset_sha256(samples)`: deterministic SHA-256 over canonical JSON-serialized `(inputs, targets, target_mask)` triples separated by newlines.
- `DatasetManifest(task_name, generator_version, seed, split, num_samples, length_or_grid_spec, dataset_sha256)`: frozen provenance record with `to_dict()` / `from_dict()`.
- **5-Split Isolation (V2 configs):** `train`, `evo_val` (structural probes, ablation deltas, `ArchitectureScore`, learned controller updates, curriculum stepping), `hparam_val` (checkpoint selection & variant ranking), `final_test` (strictly held-out ID evaluation), and `ood_test` (strictly held-out OOD lengths/grid sizes/op counts).

### 3.2 Pure-Python Independent Verifiers (`src/vera/data/verifiers.py`)

Decoupled from generators to independently audit generated datasets and exact-match predictions:
- Benchmark A (`parity_cumulative`): `verify_cumulative_parity` (running XOR over masked binary tokens)
- Benchmark B (`balanced_parens`): `verify_dyck2` (stack-automaton recognizer returning `(is_valid, max_depth)`)
- Benchmark C (`sorting`): `verify_sorting` (non-decreasing check + `Counter` multiset equality)
- Benchmark D (`sequence_copy_reverse`): `verify_copy_reverse` (parses `MODE` 0/1, `SEP=10`, `MASK=11`, exact slice & `target_mask`)
- Benchmark E (`modular_arithmetic`): `verify_modular_expr` (recursive-descent `_ModularExprParser` with `*` precedence over `+`/`-` mod 13) + `_verify_modular_tabular`
- Benchmark F (`grid_symbolic`): `simulate_grid_transform` / `verify_grid_transform` (deterministic 4-neighbor BFS & rule engine for `local`, `position`, `global`, `combined` regimes)
- OOD compound task: `_verify_ood_length_gen` (joint mod-5 running sum + Dyck-2 depth parity)
- Dispatch helpers: `verify_sample(task_name, sample_dict)` and `verify_dataset(dataset) -> (num_passed, total_count)`.

### 3.3 Difficulty Tagging & Zero-Leakage Guards (`src/vera/data/curriculum.py`)

- `FORBIDDEN_CURRICULUM_SPLITS = frozenset({"final_test", "ood_test", "test"})` enforced by `assert_allowed_curriculum_split`.
- Three ordered `CurriculumStage(stage_idx, name, description, mastery_threshold, max_epochs_in_stage)` defined per benchmark A–F.
- `tag_sample_difficulty(task_name, sample) -> {0, 1, 2}` reads **only** `sample["inputs"]` and metadata (`length`, `max_depth`, `has_duplicates`, `num_ops`, `regime`), never `targets`.
- `build_stage_indices(task_name, dataset, current_stage, replay_ratio=0.20, seed=42)` mixes active-stage indices with anti-forgetting replay from earlier stages.

---

## 4. Evolution, Multi-Signal Utility & Plasticity (`src/vera/evolution/`)

### 4.1 Multi-Signal `ContributionTracker` (`src/vera/evolution/metrics.py`)

Tracks rolling EMA `NodeMetrics` and `EdgeMetrics` from hooked forward/backward passes and optional validation ablation probes:
- Per-node signals: `activation_energy`, `activation_variance`, `step_variance` (across recursive steps), `grad_saliency` (first-order Taylor $|(g \odot o)|$), `out_weight`, `edge_flow` (sum of outgoing `utilization`), `ablation_delta` ($\Delta \mathcal{L}_{\text{val}}$ when node masked out), `historical_contribution` (EMA of utility), `param_count`.
- Outputs `utility` ($U(v)$) and `cost_adjusted_utility` ($U_{\text{cost}}(v)$).
- Helper methods for growth/rewiring: `compute_edge_alignments` ($|\langle \partial \mathcal{L}/\partial a_v, o_u \rangle|$ over missing valid DAG edges) and `compute_input_grad_norms` ($\|\partial \mathcal{L}/\partial a_w\|_2$).

### 4.2 `StructuralPlasticity` (`src/vera/evolution/plasticity.py`)

Exact function-preserving operators returning `MutationRecord`:
- `add_node_zero_init`: inserts zero-output-init `NodeModule` at midpoint `topo_order`, rescales existing incoming edges of `dst_id` by $\sqrt{k_{\text{new}}/k_{\text{old}}}$.
- `widen_node_net2net`: widens bottleneck rank by `delta_r` up to `max_rank` using exact `CausalNode`-aware `_estimate_widen_added_params` and returns `widen_remap`.
- `prune_node` / `select_prunable_nodes` / `is_node_prunable`: enforces `|V| > min_nodes`, `age >= grace_period`, `has_path_in_to_out(excluded_node=node_id)`, and downstream fan-in rescaling.
- `add_edge_zero_init`, `prune_edge`, `rewire_edge`: atomic edge updates preserving DAG order, non-orphan degree invariants, and `__in__ -> __out__` connectivity.
- Selection helpers: `select_widen_target`, `select_rewire_candidates`, `select_specialization_placement`, `specialize_node_zero_init`.

### 4.3 Rule-Based V2 vs `LearnedEvolutionController` (`controller.py`, `learned_controller.py`)

| Controller | `controller_type` | Params | Decision Logic |
|---|---|---|---|
| **Rule-Based V2 (`SelfEvolutionController`)** | `"rule_based_v2"` | 0 (heuristic) | Prioritizes introducing `CausalNode` if allowed & absent (`causal_bidir` -> `causal_gated` -> `causal_gru` -> `causal_conv_scan`), targets missing `global_ctx_mix` or high-variance nodes, ranks types by mean `cost_adjusted_utility`. Utility-guided bucket ordering places `prune` earlier when `min_utility < prune_utility_threshold`. |
| **`LearnedEvolutionController`** | `"learned_controller_exp"` | ~1k (`_PolicyValueNet`: `12 -> 24 -> 16` MLP + action/node_type/value heads) | Strictly dev-only (`FORBIDDEN_TEST_SPLITS = {"test", "final_test", "ood_test"}`). Consumes 12-dim `TelemetryState` squashed with `tanh(raw/2)`, selects among 7 `CONTROLLER_ACTIONS` and 8 `CANONICAL_NODE_TYPES` with UCB exploration bonus, updates online via actor-critic + entropy bonus from reward $-(S_{\text{after}} - S_{\text{before}})$ (with `-rollback_penalty` on rejected non-`keep`). |

Both controllers share `SelfEvolutionController`'s safety harness:
- `min_eval_window` and optional `min_eval_steps` prevent thrashing between cycles.
- Per-operator `cooldown_cycles`, `grace_period_cycles`, and `ablation_delta <= simplify_loss_tol` guard prevent premature pruning.
- `ArchitectureScorer` normalizes `compute_budget` by **actual evaluated `batch_tokens`** (`self._budget_is_per_token = compute_budget is None`), fixing V1 Audit A3.
- `_run_trial_steps` uses `compute_ponder_task_loss` whenever `step_distribution` is active (fixing V1 Audit A5).
- `_restore_snapshot` atomically restores topology, weights, and optimizer state on NaN/Inf or score regression.

### 4.4 Multi-Group `OptimizerStatePreserver` (`src/vera/evolution/controller.py`)

Preserves AdamW (`exp_avg`, `exp_avg_sq`, `step`) **and** `param_groups` hyperparameters across mutations:
- `snapshot(model, optimizer)`: stores `param_groups` hyperparams, `state_by_name`, and `group_by_name` keyed by `named_stable_parameters()`.
- `remap_snapshot(snapshot, mutation, model, prefix)`:
  1. Evicts `removed_param_names` from both state and group membership.
  2. Assigns `added_param_names` to the inferred graph parameter group (`_infer_graph_param_group`).
  3. Scales rescaled edge moments ($m \leftarrow \kappa m$, $v \leftarrow \kappa^2 v$).
  4. Remaps Net2Wider tensors, scaling outgoing rank weights (`.w2.`, `.w_out.`, `.pw_out.`, `.ctx_up.`) by $c_j^{-1}$ (`exp_avg`) and $c_j^{-2}$ (`exp_avg_sq`).
- `apply_to_optimizer(model, optimizer, snapshot)`: rebuilds every parameter group in place with its original learning rate / weight decay / betas and restores moments on tensor devices (keeping `step` on CPU).

---

## 5. Adaptive Computation & Halting (`src/vera/computation/halting.py`)

`HaltingMode` supports **5** modes (alias `"confidence_refinement"` maps to `CONFIDENCE`):
- `FIXED`: unrolls `t_max` steps; decodes only final step unless `decode_all_steps=True`.
- `CONVERGENCE`: training unrolls full `t_max` for multi-step supervision; eval exits early via active-sample slicing when $r_t < \varepsilon_{\text{state}}$ and $d_{\text{out}, t} < \varepsilon_{\text{out}}$ for `patience` consecutive steps.
- `PONDER`: signal-conditioned `PonderHaltingHead` predicts $\lambda_t \in [10^{-5}, 1 - 10^{-5}]$ from `proj([h_bar_t, (t+1)/T_max]) + signal_proj([r_t, H_t])` (detached signals). Builds Markov stopping distribution $p_t$.
- `HYBRID`: trains via PonderNet objective (`compute_ponder_task_loss`), evaluates via OR of convergence patience, Ponder CDF $\ge$ `ponder_cdf_threshold`, or confidence $\lambda_t \ge$ `confidence_threshold`.
- **`CONFIDENCE` (`HaltingMode.CONFIDENCE`, V2.0.4):** exits when `(margin >= confidence_margin_threshold OR norm_entropy <= entropy_threshold) AND r_t < eps_state` for `patience` consecutive steps (falls back to $d_{\text{out}, t} < \varepsilon_{\text{out}}$ for regression / 1-class logits).

`AdaptiveOutput` carries `logits`, `all_step_logits`, `steps_taken`, `state_residuals`, `halting_probs`, `step_distribution`, `output_deltas`, `confidence_margins`, and `output_entropies`.

`compute_task_budget(base_t_max, seq_len, reference_len, difficulty, min_steps, max_steps)` scales recursion budgets with sequence length and difficulty at inference time.

---

## 6. `CurriculumScheduler` (`src/vera/training/curriculum.py`)

- Wraps ordered `CurriculumStage`s with `replay_ratio=0.20`, `patience_epochs=2`, `min_stage_epochs=1`, and `seed`.
- `build_stage_dataloader(train_dataset, batch_size, epoch)` enforces `assert_allowed_curriculum_split` and builds a deterministic `Subset` `DataLoader` (`num_workers=0`, seeded `torch.Generator`).
- `step(epoch, dev_metric, split_name="evo_val")` advances to the next stage when `dev_metric >= stage.mastery_threshold` (after `min_stage_epochs`) or `epochs_in_stage >= stage.max_epochs_in_stage`.
- Full checkpoint persistence via `state_dict()` / `load_state_dict()`.

---

## 7. Checkpointing (`src/vera/training/checkpoint.py`)

- **`CHECKPOINT_SCHEMA_VERSION = "2.0"`** (`SUPPORTED_SCHEMA_VERSIONS = {"1.0", "2.0"}`).
- Payload stores: `schema_version`, `vera_version`, `timestamp_utc`, `config`, `task_spec`, `model_type`, `model_kwargs`, `topology`, `model_state_dict`, `optimizer_state_dict`, `optimizer_stable_state` (via `OptimizerStatePreserver.snapshot`), `scheduler_state_dict`, `epoch`, `best_val_loss`, `best_val_metric`, `evolution_history`, `metrics_history`, `curriculum_state`, `dataset_manifests`, and `rng_state`.
- Automatic instantiation (`_instantiate_model_from_payload`) supports all 6 model families: `VERAModel`, `StaticRecursiveModel`, `MLPBaseline`, `UnrolledResNet`, `SmallGRUBaseline`, `SmallTransformerBaseline`.
- **V1 Compatibility Shim:** loading `schema_version == "1.0"` emits a `UserWarning`, runs `load_state_dict(..., strict=False)`, allows missing keys **only** under `_LEGACY_V1_OPTIONAL_MISSING_PREFIXES = ("halting_controller.halting_head.",)`, and fails closed on any unexpected or disallowed missing keys.

---

## 8. Calibrated CPU-First Configurations (`configs/`)

Validated by `VERAConfig.validate()` (`src/vera/utils/config.py`): CPU-only, `float32`/`float64`, `hidden_dim in [4, 128]`, `max_nodes <= 16`, `max_params <= 250,000`.

| Setting | `configs/v2_cpu_small.yaml` | `configs/v2_cpu_medium.yaml` |
|---|---:|---:|
| `model.hidden_dim` / `baseline_hidden_dim` | `48` / *(auto)* | `80` / `72` |
| `model.resnet_expansion` | `1` | `1` |
| `graph.init_nodes` / `min_nodes` / `max_nodes` | `4` / `3` / `10` | `4` / `3` / `14` |
| `graph.default_rank` / `max_rank` | `24` / `48` | `24` / `80` |
| `graph.init_node_types` | `low_rank_ffn, causal_bidir, global_ctx_mix, glu_mlp` | `low_rank_ffn, causal_bidir, global_ctx_mix, glu_mlp` |
| `graph.allowed_node_types` | All 8 `NodeType`s | All 8 `NodeType`s |
| `budget.target_active_params` / `max_params` | `60,000` / `100,000` | `100,000` / `250,000` |
| `computation.halting_mode` | `hybrid` | `hybrid` |
| `computation.t_min` / `t_max` / `ood_t_max` | `2` / `6` / `32` | `2` / `8` / `32` |
| `computation.eps_state` / `eps_out` / `patience` | `0.14` / `0.01` / `1` | `0.14` / `0.01` / `1` |
| `computation.ponder_prior_lambda` / `ponder_beta` / `ponder_cdf_threshold` | `0.30` / `0.005` / `0.65` | `0.25` / `0.005` / `0.65` |
| `computation.confidence_threshold` / `margin` / `entropy` | `0.85` / `0.50` / `0.45` | `0.85` / `0.50` / `0.45` |
| `computation.decouple_step_embed` | `true` | `true` |
| `computation.multistep_supervision` / `weight` | `true` / `0.25` | `true` / `0.25` |
| `evolution.warmup_epochs` / `interval_epochs` / `trial_steps` | `4` / `3` / `25` | `5` / `3` / `40` |
| `evolution.rank_step` / `ablation_probe_batches` | `8` / `4` | `16` / `6` |
| `training.batch_size` / `epochs` / `lr` | `32` / `20` / `0.002` | `32` / `30` / `0.0015` |
| `data` (`five_split=true`, `v2_mode=true`) | `2000/300/300/500/500` | `5000/500/500/1000/1000` |
