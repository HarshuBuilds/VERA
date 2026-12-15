# VERA V2 Canonical Benchmark Suite (Benchmarks A–F)

**Version:** `2.0.1` (`GENERATOR_VERSION = "2.0.0"`)  
**Source Modules:** [src/vera/data/tasks.py](../../src/vera/data/tasks.py), [src/vera/data/verifiers.py](../../src/vera/data/verifiers.py), [src/vera/data/base.py](../../src/vera/data/base.py)  
**Suite Configuration:** [configs/v2_experiments.yaml](../../configs/v2_experiments.yaml)  

---

## 1. Deterministic 5-Split Dataset Integrity Protocol

Every V2 benchmark (`five_split=True`, `v2_mode=True`) partitions synthetic samples into **5 strictly disjoint splits** with zero overlap between training, structural evolution, hyperparameter/early-stopping selection, held-out testing, and OOD evaluation:

| Split | Bucket / Isolation Rule | Exclusive Purpose |
|---|---|---|
| `train` | `blake2b(f"{seed}:{task_name}:" + csv_tokens) % 100 in [0, 60)` | Gradient descent weight updates only |
| `evo_val` | Hash bucket `[60, 72)` | `ContributionTracker` probes, mutation candidate trial scoring, and `ArchitectureScore` selection in `SelfEvolutionController` |
| `hparam_val` | Hash bucket `[72, 84)` | Early stopping, `best.pt` selection, hyperparameter tuning, and controlled diagnostics |
| `final_test` | Hash bucket `[84, 100)` | Final held-out in-distribution evaluation (untouched during training, evolution, and HPO) |
| `ood_test` | `ood_test` generator regime + `_canonical_input_sig` deduplication (`forbidden_sigs`) against all ID splits | Out-of-distribution length, depth, op-count, and grid-size evaluation |

### `DatasetManifest` & Canonical SHA-256 Hashing

Each generated split (`SyntheticTaskDataset`) attaches a `DatasetManifest` (`src/vera/data/base.py`) storing:
- `task_name`, `generator_version` (`"2.0.0"`), `seed`, `split`, `num_samples`, `length_or_grid_spec`, and `dataset_sha256`.
- `compute_dataset_sha256(samples)` hashes the canonical JSON-serialized `(inputs, targets, target_mask)` triples across all samples in order, ensuring bit-level dataset reproducibility and corruption sensitivity.

### Verified Dataset SHA-256 Examples (`v2_cpu_small`, `seed=42`, `800/200/200/200/200`)

Observed from [results/v2/v2.0.1/baseline_summary.json](../../results/v2/v2.0.1/baseline_summary.json) (`config_sha256`: `767ffeb97d95529c8e4c422a37cde3965da25711ab7ead7841b4cffac4780c93`):

| Benchmark | `train` (800) SHA-256 | `evo_val` (200) SHA-256 | `hparam_val` (200) SHA-256 | `final_test` (200) SHA-256 | `ood_test` (200) SHA-256 |
|---|---|---|---|---|---|
| **A** (`parity_cumulative`) | `20728d32d49fb222...` | `0bc002f894feffc6...` | `e99a2413ba4d027e...` | `0783d95b0eb2a3b9...` | `8fcf3c2a4a4bee0c...` |
| **B** (`balanced_parens`) | `3fb0568678f9a2c5...` | `7795027736f78198...` | `559cd0fe6c47164f...` | `cc88029dbca741b8...` | `0fad6dfd03b4fe10...` |
| **C** (`sorting`) | `684acaeec61080e3...` | `8fa5322c5c318695...` | `c296d2fa4d1a452a...` | `a0a27d48aff5d23a...` | `bc4d79584030e1e9...` |
| **D** (`sequence_copy_reverse`) | `67b4f3ddcb1557e3...` | `5138e284b9c84c77...` | `2b5feb59009b52f2...` | `882b846d970fcba8...` | `f09bb3a174801ae4...` |
| **E** (`modular_arithmetic`) | `bcefe1cf9bd3a04d...` | `051657d7044c3388...` | `78b2ec7a32b9a2d6...` | `7c83d8b58f4abffc...` | `b68b0914035daa5e...` |
| **F** (`grid_symbolic`) | `243e0de79e696698...` | `7eb5f46b33d88992...` | `1d68043c2d4282d7...` | `ed5c1aea1668f94a...` | `88afab2002a2c330...` |

*(Full 64-char digests for every split are persisted in `results/v2/v2.0.1/baseline_summary.json` under `runs[*].dataset_splits_sha256`.)*

---

## 2. Benchmark A–F Specifications & Mandatory V2 Pass Targets

### Benchmark A: Cumulative Parity (`parity_cumulative`)
- **Mode & Vocab:** `TaskMode.SEQ2SEQ`, `vocab_size=3` (`0`, `1`, `PAD=2`), `output_dim=2`, `pos_mode="1d"`.
- **Task:** Predict running XOR prefix parity $y_\ell = \left(\sum_{j=0}^{\ell} x_j\right) \bmod 2$ at every token position.
- **ID / OOD Lengths:** ID $L \in [8, 16]$; OOD $L \in \{20, 28, 36, 48, 64, 96, 128\}$.
- **Metrics:** `token_accuracy` (primary), `exact_match` (secondary).
- **Mandatory V2 Targets:** $\ge 95\%$ exact sequence match at $L=64$; $\ge 90\%$ exact sequence match at $L=128$.

### Benchmark B: Balanced Parentheses (`balanced_parens`)
- **Mode & Vocab:** `TaskMode.SEQ_CLS`, `vocab_size=5` (`(`=0, `)`=1, `[`=2, `]`=3, `PAD=4`), `output_dim=2`, `pos_mode="1d"`.
- **Task:** Binary Dyck-2 validity classification across stratified nesting depths with 50% valid strings and 50% hard negatives (single-token flips or bracket swaps).
- **ID / OOD Lengths:** ID $L \in [4, 24]$; OOD $L \in \{32, 48, 64, 96, 128\}$.
- **Metrics:** `accuracy` / exact match (primary), `f1` (secondary).
- **Mandatory V2 Targets:** $\ge 90\%$ exact match at $L=64$; $\ge 80\%$ exact match at $L=128$.

### Benchmark C: Sorting (`sorting`)
- **Mode & Vocab:** `TaskMode.SEQ2SEQ`, `vocab_size=21` (`0..19`, `PAD=20`), `output_dim=20`, `pos_mode="1d"`.
- **Task:** Output ascending-sorted sequence of integer tokens, stratified in V2 between unique-element sequences and repeated-value sequences (`has_duplicates` metadata).
- **ID / OOD Lengths:** ID $L \in [5, 16]$; OOD $L \in \{24, 32, 48, 64\}$.
- **Metrics:** `token_accuracy` (primary), `exact_match` (secondary).
- **Mandatory V2 Targets:** $\ge 85\%$ exact-sequence match at $L=32$; $\ge 75\%$ exact-sequence match at $L=64$.

### Benchmark D: Sequence Copy & Reverse (`sequence_copy_reverse`)
- **Mode & Vocab:** `TaskMode.SEQ2SEQ`, `vocab_size=12` (`COPY=0`, `REV=1`, payload `2..9`, `SEP=10`, `MASK=11`), `output_dim=12`, `pos_mode="1d"`.
- **Task:** Conditional copy or reversal of payload tokens placed into the masked output segment after `SEP`, with held-out adjacent `(mode, token-pair)` combinations (`_COPY_REV_HELD_OUT_PAIRS`) excluded from `train`/`evo_val`/`hparam_val` and evaluated in `final_test`/`ood_test`.
- **ID / OOD Lengths:** ID payload $L_p \in [4, 16]$ (total $L \le 34$); OOD payload $L_p \in \{23, 31, 47, 63\}$ (total $L \in \{48, 64, 96, 128\}$).
- **Metrics:** `masked_token_accuracy` (primary), `exact_match` (secondary).
- **Mandatory V2 Targets:** $\ge 95\%$ exact match at $L=64$; $\ge 90\%$ exact match at $L=128$.

### Benchmark E: Modular Arithmetic (`modular_arithmetic`)
- **Mode & Vocab:** `TaskMode.SEQ_CLS`, `modulus=13`, `vocab_size=17` (`0..12`, `+`=13, `-`=14, `*`=15, `PAD=16`), `output_dim=13`, `pos_mode="1d"`. (Diagnostic 2-arg `modular_arithmetic_tabular` using `TaskMode.TABULAR` is also registered in `DIAGNOSTIC_TASK_REGISTRY`.)
- **Task:** Exact integer expression evaluation modulo 13 with `*` precedence over `+`/`-`, stratified into `simple` (1–2 ops) and `difficult` (3–5 ops with mixed `*` and `+`/`-`).
- **ID / OOD Splits:** ID 1–5 ops (including 3-op at 7 tokens and 5-op at 11 tokens); OOD 6–7 ops (7–8 terms).
- **Metrics:** `accuracy` (primary), `macro_f1` (secondary).
- **Mandatory V2 Targets:** $\ge 90\%$ exact match on 3-op; $\ge 80\%$ exact match on 5-op.

### Benchmark F: Grid Symbolic Transformation (`grid_symbolic`)
- **Mode & Vocab:** `TaskMode.GRID2GRID`, `vocab_size=5` (`empty=0`, `source=1`, `obstacle=2`, `target=3`, `pad=4`), `output_dim=5` (`empty=0`, `path=1`, `obstacle=2`, `target=3`, `reachable=4`), `pos_mode="2d"`.
- **Task:** 2D symbolic transformation across 4 regimes (`GRID_REGIMES = ("local", "position", "global", "combined")`):
  - `local`: Moore/4-neighbor terminal & obstacle adjacency rules.
  - `position`: border distance and source-parity coordinate rules.
  - `global`: connected-component reachability conditioned on global source-to-target connectivity.
  - `combined`: multi-hop BFS shortest path + reachability around obstacles.
- **ID / OOD Grid Sizes:** ID $4\times 4$ (`v2_cpu_small`) / $5\times 5$ (`v2_cpu_medium`); OOD $6\times 6$ / $7\times 7$.
- **Metrics:** `cell_accuracy` (primary), `exact_grid_match` (secondary).
- **Mandatory V2 Targets:** $\ge 25\%$ exact-grid match overall.

---

## 3. Independent Reference Verifiers (`src/vera/data/verifiers.py`)

All benchmark datasets and generated predictions can be audited independently of generator internals via pure-Python verifiers:

| Function | Benchmark | Verification Mechanism |
|---|---|---|
| `verify_cumulative_parity(inputs, targets, mask=None) -> bool` | A | Exact running XOR check over unmasked binary tokens |
| `verify_dyck2(tokens) -> tuple[bool, int]` | B | Stack-automaton recognizer returning `(is_valid, max_depth)` |
| `verify_sorting(inputs, targets, mask=None) -> bool` | C | Non-decreasing monotonicity + `collections.Counter` multiset equality |
| `verify_copy_reverse(inputs, targets, target_mask=None) -> bool` | D | Parses `MODE`, `SEP`, `MASK` slice and verifies copy/reverse + zero-outside mask |
| `verify_modular_expr(tokens, mod=13) -> int` | E | Recursive-descent precedence AST parser (`*` before `+`/`-`) |
| `verify_grid_transform(grid_in, regime, grid_out) -> bool` | F | Independent deterministic simulator (`local`, `position`, `global`) + BFS shortest-path solver (`combined`) |
| `verify_sample(task_name, sample_dict) -> bool` / `verify_dataset(dataset) -> tuple[int, int]` | A–F | Unified dispatcher verifying every sample in a `SyntheticTaskDataset` |
