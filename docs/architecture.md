# VERA System Architecture & Module Specification

**Project:** Variable-structure Evolving Recursive Architecture (VERA)  
**Package Root:** `src/vera/`  
**Target Hardware:** Consumer CPU (Intel Core i7-10510U 4C/8T, 8 GB RAM, Windows 11, PyTorch `2.12.0+cpu`)

---

## 1. Repository & Package Layout

```text
VERA/
├── configs/
│   ├── cpu_small.yaml              # Fast dev & unit-scale CPU config (d=48, <=100k params)
│   ├── cpu_medium.yaml             # Main research CPU config (d=96, <=250k params)
│   └── experiments.yaml            # 7-task suite, baselines, ablations, multi-seed matrix
├── docs/
│   ├── research_review.md          # Literature synthesis (TRM, HRM, SM-GNN, Autoplastic, ACT/PonderNet)
│   ├── mathematical_model.md       # Formal equations for Components 1-4
│   ├── architecture.md             # This specification
│   └── roadmap_a_to_z.md           # Versioned execution plan v0.0.1 -> v1.0.0
├── src/vera/
│   ├── __init__.py                 # Package version & top-level exports
│   ├── cli.py                      # Unified CLI (train, eval, evolve, benchmark, ablate, visualize, inspect-ckpt)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── core.py                 # RMSNorm, InputAdapter, PositionalEncoding, Encoder, Decoder, RecursiveCore
│   │   ├── graph.py                # NodeType, NodeModule, EdgeSpec, GraphTopology, ComputationalGraph
│   │   ├── vera_model.py           # VERAModel integrating Components 1-4
│   │   └── baselines.py            # MLPBaseline, UnrolledResNet, StaticRecursiveModel, SmallGRUBaseline, SmallTransformerBaseline
│   ├── evolution/
│   │   ├── __init__.py
│   │   ├── metrics.py              # NodeMetrics, EdgeMetrics, ContributionTracker
│   │   ├── plasticity.py           # StructuralPlasticity (zero-init growth, Net2Wider, multi-signal pruning, rewiring)
│   │   └── controller.py           # ArchitectureScorer, OptimizerStatePreserver, SelfEvolutionController
│   ├── computation/
│   │   ├── __init__.py
│   │   └── halting.py              # HaltingMode, ConvergenceMonitor, PonderHaltingHead, AdaptiveComputationController
│   ├── training/
│   │   ├── __init__.py
│   │   ├── losses.py               # TaskLossAdapter, ponder_kl_loss, instability_penalty
│   │   ├── checkpoint.py           # CHECKPOINT_SCHEMA_VERSION, save_checkpoint, load_checkpoint
│   │   └── trainer.py              # Trainer, TrainConfig, TrainMetrics
│   ├── data/
│   │   ├── __init__.py
│   │   ├── base.py                 # TaskMode, TaskSpec, TaskBatch, SyntheticTaskDataset, collate_task_batch
│   │   └── tasks.py                # 7 synthetic tasks + TASK_REGISTRY + build_task_dataloaders
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── evaluator.py            # Evaluator, EvalReport
│   │   └── benchmarks.py           # BenchmarkRunner, AblationRunner, OODLengthSweep
│   ├── visualization/
│   │   ├── __init__.py
│   │   └── plots.py                # Matplotlib plots (curves, topology, evolution, halting, Pareto, OOD)
│   └── utils/
│       ├── __init__.py
│       ├── config.py               # VERAConfig dataclasses & YAML loader/validator
│       ├── seed.py                 # Deterministic CPU seeding (random, numpy, torch)
│       └── profiling.py            # count_active_params, estimate_step_flops, measure_cpu_latency, get_rss_mb
├── tests/                          # Versioned pytest suite (unit, integration, acceptance)
├── checkpoints/                    # Saved .pt checkpoints (gitignored binaries)
├── experiments/                    # Run logs, evolution_history.jsonl, configs snapshots
└── results/                        # Aggregated CSV/JSON tables & PNG figures
```

---

## 2. Unified Batching & Exact Tensor Shapes

All 7 synthetic tasks (sequence, tabular, and flattened 2D grid) emit a uniform `TaskBatch` structure from `src/vera/data/base.py`:

### 2.1 `TaskBatch` Interface & Shape Contract

```python
class TaskMode(str, Enum):
    SEQ2SEQ = "seq2seq"      # Per-token prediction: targets [B, L] or [B, L, C]
    SEQ_CLS = "seq_cls"      # Pooled sequence classification: targets [B]
    TABULAR = "tabular"      # Vector input (L=1): inputs [B, 1, D_in], targets [B] or [B, C]
    GRID2GRID = "grid2grid"  # Flattened HxW grid (L=H*W): targets [B, L]
```

| Field | Dtype | Shape | Description |
|---|---|---|---|
| `inputs` | `int64` (tokens) or `float32` (continuous) | `(B, L)` or `(B, L, D_raw)` | Unified input tensor ($L=1$ for tabular, $L=H \cdot W$ for grids) |
| `attention_mask` | `bool` or `float32` | `(B, L)` | `1.0` for valid positions, `0.0` for right-padding |
| `targets` | `int64` (classification) or `float32` (regression) | `(B,)` or `(B, L)` or `(B, C)` | Task ground truth |
| `target_mask` | `float32` | `(B,)` or `(B, L)` | Loss mask (`1.0` on scored positions, `0.0` on ignored/padding) |
| `lengths` | `int64` | `(B,)` | Unpadded sequence length per sample |
| `grid_shape` | `tuple[int, int] \| None` | — | `(H, W)` when `task_mode == GRID2GRID`, else `None` |
| `task_name` | `str` | — | Registry identifier (e.g. `"parity_cumulative"`) |
| `task_mode` | `TaskMode` | — | Selects decoder pooling and loss masking |

### 2.2 Internal Forward Pass Tensor Shapes

Let $B \in [16, 64]$, $L \ge 1$, $d \in [32, 128]$, $C$ = output classes or regression dims:

1. **`InputAdapter`**:
   - Discrete input `(B, L)` $\xrightarrow{\text{Embedding}(|\mathcal{V}|, d)}$ `(B, L, d)`
   - Continuous input `(B, L, D_raw)` $\xrightarrow{\text{Linear}(D_{\text{raw}}, d)}$ `(B, L, d)`
   - Positional addition: `+ SinusoidalPos1D(L, d)` or `+ SinusoidalPos2D(H, W, d)` $\to e_{\text{in}} \in (B, L, d)$
2. **`Encoder` & Input Injection**:
   - $u = \text{RMSNorm}(W_u e_{\text{in}} + b_u) \in (B, L, d)$
   - $h_0 = \text{RMSNorm}(\text{SiLU}(W_0 e_{\text{in}} + b_0)) \in (B, L, d)$
3. **`RecursiveCore` (Step $t \in \{0, \dots, T_{\max}-1\}$)**:
   - $e_{\text{step}}(t) \in (1, 1, d)$ broadcast-added to $h_t + u$: $s_t = \text{RMSNorm}(h_t + u + e_{\text{step}}(t)) \in (B, L, d)$
   - `ComputationalGraph.forward(s_t, attention_mask)` $\to \Delta h_t \in (B, L, d)$
     - Every `NodeModule.forward(a_v, attention_mask)` strictly preserves `(B, L, d) -> (B, L, d)`.
   - Gated residual: `cat([h_t, u], dim=-1)` $\in (B, L, 2d) \xrightarrow{\text{Linear}(2d, d) + \sigma} g_t \in (B, L, d)$
   - Next state: $h_{t+1} = \text{RMSNorm}(h_t + \alpha_{\text{damp}} (g_t \odot \Delta h_t)) \odot m_{\text{exp}} \in (B, L, d)$
4. **`Decoder`**:
   - `SEQ2SEQ` / `GRID2GRID`: `logits_t` $\in (B, L, C)$
   - `SEQ_CLS` / `TABULAR`: masked attention pool `(B, L, d) -> (B, d)` $\to$ `logits_t` $\in (B, C)$
5. **`AdaptiveComputationController`**:
   - Step halting probs $\lambda_t \in (B, 1)$
   - Halting distribution $p_{1:T} \in (B, T)$
   - Output `AdaptiveOutput(logits, all_step_logits, halting_probs, step_distribution, steps_taken, state_residuals, output_deltas)`

---

## 3. Module-by-Module Interface Specifications

### 3.1 `src/vera/models/core.py`

- **`RMSNorm(dim: int, eps: float = 1e-6)`**: `(..., dim) -> (..., dim)`.
- **`SinusoidalPositionalEncoding(dim: int, max_len: int = 512, mode: Literal["1d", "2d"] = "1d")`**: Non-parametric sinusoidal encodings enabling variable-length OOD extrapolation beyond `seq_len_train`.
- **`InputAdapter(input_kind: Literal["tokens", "continuous"], vocab_size: int | None, input_dim: int | None, hidden_dim: int, pos_mode: Literal["1d", "2d", "none"] = "1d")`**
- **`Encoder(hidden_dim: int)`**: Produces `(u, h_0)` from `e_in`.
- **`Decoder(hidden_dim: int, output_dim: int, task_mode: TaskMode)`**: Supports token-level and masked attention-pooled decoding.
- **`RecursiveCore(hidden_dim: int, graph: nn.Module, damping: float = 0.5, max_step_embed: int = 64)`**:
  - In `v0.1.0`, `graph` may be a simple `StaticResidualBlock(hidden_dim)` matching `(s_t, mask) -> delta_h` before swapping in `ComputationalGraph` in `v0.2.0`.
  - Exposes `step(h_t: Tensor, u: Tensor, mask: Tensor, t: int) -> Tensor`.

### 3.2 `src/vera/models/graph.py`

- **`NodeType(str, Enum)`**: `LOW_RANK_FFN`, `GLU_MLP`, `TOKEN_CONV_MIX`, `GLOBAL_CTX_MIX`.
- **`NodeSpec` (dataclass)**: `node_id: str`, `node_type: NodeType`, `rank: int`, `topo_order: int`, `age: int = 0`.
- **`EdgeSpec` (dataclass)**: `src: str`, `dst: str`, `weight_param_key: str`.
- **`NodeModule(nn.Module)`**:
  - Attributes: `node_id: str`, `node_type: NodeType`, `hidden_dim: int`, `rank: int`, `age: int`.
  - Methods:
    - `forward(x: Tensor, mask: Tensor) -> Tensor` (`(B, L, d) -> (B, L, d)`)
    - `zero_init_output() -> None` (zeros final output projection for function-preserving `ADD_NODE`)
    - `widen_rank(delta_r: int, max_rank: int) -> dict[str, tuple[Tensor, list[int]]]` (Net2Wider expansion returning replication mapping for optimizer-state adaptation)
    - `param_count() -> int`, `estimate_flops(batch_tokens: int) -> int`
- **`ComputationalGraph(nn.Module)`**:
  - Virtual node IDs: `INPUT_NODE = "__in__"`, `OUTPUT_NODE = "__out__"`.
  - Storage: `nn.ModuleDict` keyed by `node_id` (`nodes`), `nn.ParameterDict` keyed by `"src__to__dst"` (`edge_weights`), `topo_order: dict[str, int]`, `adjacency: dict[str, list[str]]` (incoming edges per dst).
  - Methods:
    - `forward(s_t: Tensor, mask: Tensor, record_hooks: bool = False, ablate_node_id: str | None = None) -> Tensor`
    - `topological_nodes() -> list[str]` (strictly ordered by `topo_order`)
    - `has_path_in_to_out(excluded_node: str | None = None, excluded_edge: tuple[str, str] | None = None) -> bool`
    - `serialize_topology() -> dict[str, Any]`
    - `@classmethod def from_topology(cls, topology: dict[str, Any], hidden_dim: int) -> ComputationalGraph`

### 3.3 `src/vera/models/vera_model.py` & `baselines.py`

- **`VERAModel(nn.Module)`**:
  - Composes `InputAdapter`, `Encoder`, `RecursiveCore(ComputationalGraph)`, `Decoder`, and `AdaptiveComputationController`.
  - `forward(batch: TaskBatch, t_max_override: int | None = None, halting_mode: HaltingMode | None = None) -> AdaptiveOutput`
  - `named_stable_parameters() -> dict[str, nn.Parameter]`: maps stable IDs like `"graph.node.<node_id>.<param_name>"` and `"graph.edge.<src>__to__<dst>"` to parameters for optimizer preservation.
- **`baselines.py`**:
  - `MLPBaseline` (tabular/flattened fixed-depth MLP, matched param budget)
  - `UnrolledResNet` (distinct-weight $T$-layer residual network, testing parameter sharing advantage)
  - `StaticRecursiveModel` (VERA `v0.1.0` core with fixed graph, no evolution, fixed $T$ — isolates evolution & adaptive halting contributions)
  - `SmallGRUBaseline` (parameter-matched bidirectional/unidirectional GRU)
  - `SmallTransformerBaseline` (parameter-matched 2-layer shared/unshared encoder-only Transformer with sinusoidal PE)

### 3.4 `src/vera/evolution/`

- **`metrics.py` — `ContributionTracker`**:
  - Hooks/records per-node activation energy $A_v$, activation variance $S_v$, first-order gradient saliency $I_v^{\text{grad}}$, edge saliency $I_{uv}^{\text{grad}}$, and on-demand validation ablation $\Delta \mathcal{L}_{\text{ablate}}(v)$.
  - `step_ema(loss_computed: bool)`, `compute_utility_scores(graph: ComputationalGraph, val_ablation_fn) -> dict[str, NodeMetrics]`.
- **`plasticity.py` — `StructuralPlasticity`**:
  - `add_node_zero_init(graph, src_id, dst_id, node_type, rank) -> MutationRecord`
  - `widen_node_net2net(graph, node_id, delta_r, max_rank) -> MutationRecord`
  - `prune_node(graph, node_id) -> MutationRecord` (enforces `|V| > min_nodes`, `age >= grace_period`, `has_path_in_to_out`)
  - `add_edge_zero_init(graph, src_id, dst_id) -> MutationRecord`
  - `prune_edge(graph, src_id, dst_id) -> MutationRecord`
  - `rewire_edge(graph, drop_edge, add_edge) -> MutationRecord`
- **`controller.py` — `SelfEvolutionController`**:
  - `ArchitectureScorer`: computes `val_loss + lambda_param * param_cost + mu_compute * compute_cost + nu_instability * instability_penalty`.
  - `OptimizerStatePreserver`: snapshots AdamW `(exp_avg, exp_avg_sq, step)` keyed by stable parameter IDs and remaps across `ADD_NODE`, `WIDEN_NODE`, `PRUNE_NODE`, and edge rescaling.
  - `maybe_evolve(epoch, model, optimizer, train_loader, val_loader, tracker) -> EvolutionDecision`:
    1. Check periodic/plateau trigger & cooldowns.
    2. Snapshot `(topology, state_dict, stable_opt_state, base_score)`.
    3. Propose $M_{\text{cand}}$ mutations (default 3).
    4. Run $E_{\text{trial}}$ short trial steps per candidate on CPU, compute `ArchitectureScore`.
    5. Commit best candidate if improved beyond `accept_delta` (or parameter-reducing tolerance), else rollback to snapshot and update cooldowns.
    6. Append JSON record to `evolution_history`.

### 3.5 `src/vera/computation/halting.py`

- **`HaltingMode(str, Enum)`**: `FIXED`, `CONVERGENCE`, `PONDER`, `HYBRID`.
- **`ConvergenceMonitor`**: tracks $r_t = \|h_t - h_{t-1}\|_2 / (\|h_{t-1}\|_2 + \varepsilon)$, output divergence $d_{\text{out}, t}$, and per-sample consecutive patience counts.
- **`PonderHaltingHead(nn.Module)`**: `Linear(hidden_dim + 1, 1) -> Sigmoid` predicting $\lambda_t \in (0, 1)$.
- **`AdaptiveComputationController(nn.Module)`**:
  - Training (`PONDER` / `HYBRID`): runs $t = 1 \dots T_{\max}$ computing $\hat{y}_t, \lambda_t, p_t$ for PonderNet loss.
  - Inference (`CONVERGENCE` / `PONDER` / `HYBRID`): supports true dynamic early exit on active sample subsets (`active_indices`), strictly bounded by `T_max`.

### 3.6 `src/vera/training/`, `data/`, `evaluation/`, `visualization/`, `cli.py`

- **`training/trainer.py`**: CPU thread configuration (`torch.set_num_threads`), gradient clipping (`max_norm=1.0`), NaN/Inf guard, integrated evolution loop, structured logging.
- **`training/checkpoint.py`**: Versioned serialization (`CHECKPOINT_SCHEMA_VERSION = "1.0"`).
- **`data/tasks.py`**: All 7 synthetic tasks under unified `SyntheticTaskDataset` with deterministic seed-controlled generation and `train`/`val`/`test`/`ood_test` splits.
- **`evaluation/benchmarks.py`**: Multi-seed runner, matched-budget baseline comparison, ablation runner, and variable-length OOD sweep.
- **`visualization/plots.py`**: Generates publication-ready Matplotlib figures (`300 DPI`, non-interactive `Agg` backend for headless CPU runs).
- **`cli.py`**: `python -m vera.cli <subcommand> --config configs/cpu_medium.yaml ...`

---

## 4. Checkpoint Schema Specification (`CHECKPOINT_SCHEMA_VERSION = "1.0"`)

Saved via `torch.save(payload, path)` as a self-contained dictionary that reconstructs arbitrary evolved graph topologies without external code edits:

```python
checkpoint_payload = {
    "schema_version": "1.0",
    "vera_version": vera.__version__,          # e.g. "0.3.0"
    "timestamp_utc": "2026-12-14T21:30:00Z",
    "config": veraconfig.to_dict(),            # Full YAML config snapshot
    "task_spec": {
        "name": "parity_cumulative",
        "task_mode": "seq2seq",
        "input_kind": "tokens",
        "vocab_size": 4,
        "input_dim": None,
        "output_dim": 2,
    },
    "topology": {                              # Reconstructs ComputationalGraph exactly
        "hidden_dim": 96,
        "nodes": [
            {"node_id": "n0", "node_type": "low_rank_ffn", "rank": 32, "topo_order": 10, "age": 4},
            {"node_id": "n1", "node_type": "global_ctx_mix", "rank": 32, "topo_order": 20, "age": 4},
        ],
        "edges": [
            {"src": "__in__", "dst": "n0", "weight_param_key": "__in____to__n0"},
            {"src": "n0", "dst": "n1", "weight_param_key": "n0__to__n1"},
            {"src": "n1", "dst": "__out__", "weight_param_key": "n1__to____out__"},
        ],
        "next_node_index": 2,
    },
    "model_state_dict": model.state_dict(),
    "optimizer_stable_state": {                # Keyed by stable param IDs, NOT positional indices
        "param_groups": optimizer.state_dict()["param_groups"],
        "state_by_name": {
            "graph.nodes.n0.net.0.weight": {"step": 400, "exp_avg": ..., "exp_avg_sq": ...},
            # ...
        },
    },
    "evolution_history": [                     # Complete structural audit trail
        {
            "event_id": 1,
            "epoch": 5,
            "operator": "add_node",
            "accepted": True,
            "score_before": 0.412,
            "score_after": 0.368,
            "params_before": 42100,
            "params_after": 48350,
            "details": {"new_node_id": "n4", "src": "__in__", "dst": "__out__", "node_type": "global_ctx_mix"},
        }
    ],
    "metrics_history": {
        "train_loss": [...],
        "val_loss": [...],
        "val_metric": [...],
        "mean_steps": [...],
    },
    "rng_state": {
        "python": ...,
        "numpy": ...,
        "torch": ...,
    },
}
```

`load_checkpoint(path)` reconstructs `ComputationalGraph.from_topology(payload["topology"], ...)` **before** calling `model.load_state_dict(payload["model_state_dict"])`, guaranteeing exact shape/key matching even after growth, widening, or pruning.

---

## 5. CPU Memory & Compute Budgets

Designed for Intel Core i7-10510U (4 physical cores / 8 threads, 8 GB RAM, Windows 11, CPU-only `float32`):

| Resource Dimension | `cpu_small` Budget | `cpu_medium` Budget | Hard Safety Cap |
|---|---|---|---|
| Hidden dimension $d$ | `48` (range `32–64`) | `96` (range `64–128`) | `128` |
| Active parameters $P_{\text{active}}$ | `15k – 60k` | `40k – 150k` | `250,000` |
| Graph nodes $\|V\|$ | `4 – 10` | `6 – 16` | `16` |
| Recursion depth $T$ | `2 – 6` | `2 – 8` | `8` (train), `24` (OOD eval) |
| Batch size $B$ | `32` (`16–64`) | `32` (`16–64`) | `64` |
| Dataset size (per task) | `2,000` train / `500` val / `500` test | `5,000` train / `1,000` val / `1,000` test | `10,000` |
| Peak process RAM (RSS) | `< 200 MB` | `< 450 MB` | `< 1.0 GB` |
| PyTorch intra-op threads | `4` | `4` | `4` (matches 4 physical cores) |
| Target single-task run time | `< 20 seconds` | `< 90 seconds` | `< 5 minutes` |

**CPU Optimization Rules:**
1. Set `torch.set_num_threads(4)` and `torch.set_num_interop_threads(1)` at startup to avoid hyper-threading contention on small $(B \le 64, d \le 128)$ GEMMs.
2. Keep `DataLoader(num_workers=0)` on Windows for in-memory synthetic tensors (avoids Windows `spawn` IPC overhead exceeding batch compute time).
3. Use `DWConv1D` + `GLOBAL_CTX_MIX` ($O(L)$) instead of $O(L^2)$ attention inside evolving graph nodes, keeping OOD $L=48$ evaluation fast on CPU.
4. Keep `float32` throughout (no `float64` bloat; no `bfloat16` emulation overhead on Skylake/Comet Lake CPU).
