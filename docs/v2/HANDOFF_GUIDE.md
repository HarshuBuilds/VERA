# VERA V2 — Agent Handoff Guide & Complete Project Brief

**READ THIS ENTIRE FILE BEFORE MODIFYING ANY CODE, CONFIG, RESULT, OR DOC.**

- **Repository:** `https://github.com/HarshuBuilds/VERA`
- **Active Branch:** `v2` (DO NOT touch `main` or `v1.0.0` — they are the frozen V1 baseline)
- **Current Tag:** `v2.0.10` (`v2.0.0` is **intentionally NOT tagged** until all 14 gates pass)
- **Tags Present:** `v0.0.1`, `v0.1.0`, `v0.2.0`, `v0.3.0`, `v0.4.0`, `v1.0.0`, `v2.0.1`, `v2.0.2`, `v2.0.3`, `v2.0.4`, `v2.0.5`, `v2.0.6`, `v2.0.7`, `v2.0.8`, `v2.0.9`, `v2.0.10`
- **Last Verified Full Test Suite:** **`249 passed, 0 failed, 0 skipped`** (`PYTHONPATH=src`, `v2.0.8`)
- **Hardware / Env:** Windows 11 AMD64, Intel Core i7-10510U (4C/8T, `~7.79 GiB` RAM), Python `3.13.14`, PyTorch `2.12.0+cpu` (`CUDA=False`, `float32`)

---

## 1. Mission & Motive of VERA V2

**Central Research Question:**
> Can a compact, CPU-only neural network (`<= 250k` total params, **`<= 100k` active params preferred**, `<= 1 GB` peak RSS) learn not only algorithmic tasks, but also how its own computational structure (`ComputationalGraph`), directional/attention pathways (`CausalNode`, `ATTN_MIX`), and adaptive recursion depth (`AdaptiveComputationController`) should evolve to solve them more efficiently and generalize out-of-distribution (OOD)?

**Non-Negotiable Scientific Rule (Zero Fabrication / Zero Relaxation):**
- **NEVER** fabricate, extrapolate, cherry-pick a single lucky seed, or round up metrics.
- **NEVER** lower benchmark targets, modify task difficulty, or overwrite historical V1 / `v2.0.1–v2.0.10` results.
- **NEVER** tag or declare `v2.0.0` as `RELEASED` / `PASS` until **ALL 14 gates (`G1–G14`) PASS** across **5 independent seeds (`[42, 123, 456, 789, 2026]`)**.
- Always label results strictly as **`PASS`**, **`NOT MET`**, or **`NOT RUN`**.
- Always make model/hyperparameter/topology decisions on **`hparam_val`** (and evolution probes/scores on **`evo_val`**), **never** on `final_test` or `ood_test`.

---

## 2. Current Gate Status (`9 / 14 PASS`, `5 / 14 NOT MET`)

| Gate | Requirement | Mandatory Target | Current Best 5-Seed Result | Status |
|---|---|---|---|---|
| **G1** | Cumulative Parity (`parity_cumulative`) | `L=64 >= 0.95`; `L=128 >= 0.90` EM | **`L=64: 0.9980 ± 0.0027`**; **`L=128: 0.9960 ± 0.0089`** (`v2.0.9`, `28,911` params, `[causal_gru, low_rank_ffn, causal_gated]`) | **`PASS`** |
| **G2** | Balanced Parentheses (`balanced_parens`) | `L=64 >= 0.90`; `L=128 >= 0.80` EM | `L=64: 0.6290 ± 0.0998`; `L=128: 0.5690 ± 0.0826` (`v2.0.10`, ID EM `0.8360`) | **`NOT MET`** |
| **G3** | Sorting (`sorting`) | `L=32 >= 0.85`; `L=64 >= 0.75` EM | `L=32/64: 0.0000` (1-seed ID EM jumped to **`0.9550`** w/ `ATTN_MIX` in `v2.0.8`) | **`NOT MET`** |
| **G4** | Copy & Reverse (`sequence_copy_reverse`) | `L=64 >= 0.95`; `L=128 >= 0.90` EM | `L=64/128: 0.0000` (1-seed ID EM jumped to **`0.9900`** w/ `ATTN_MIX` in `v2.0.8`) | **`NOT MET`** |
| **G5** | Modular Arithmetic (`modular_arithmetic`) | `3-op >= 0.90`; `5-op >= 0.80` EM | `3-op: 0.0870 ± 0.0143`; `5-op: 0.0940 ± 0.0276` (`v2.0.7`) | **`NOT MET`** |
| **G6** | Grid Symbolic (`grid_symbolic`) | `4x4 >= 0.25`; `6x6 >= 0.25` exact-grid | `4x4: 0.1740 ± 0.0311` (cell `0.7500`); `6x6: 0.1270 ± 0.0309` (cell `0.6890`, `v2.0.10`) | **`NOT MET`** |
| **G7** | Adaptive Compute Savings | `>= 15%` savings on `>= 3` tasks, `<= 1.0 pt` drop | **4/6 tasks** qualify (`15.60%–66.47%`, `v2.0.7`) | **`PASS`** |
| **G8** | 5-Seed Statistical Rigor | `[42, 123, 456, 789, 2026]`, mean/std/95% CI | `120/120` runs in `results/v2/tables/v2_5seed_runs.csv` | **`PASS`** |
| **G9** | CPU, Param & Memory Budgets | `CUDA=False`, `<=250k` total, `<=100k` active, `<=1 GB` RSS | Max active `46,627`, peak RSS `311.22 MB` | **`PASS`** |
| **G10** | 5-Split Integrity & Zero Leakage | Disjoint SHA-256 hashes | `all_splits_hash_disjoint = true` | **`PASS`** |
| **G11** | Checkpoint & Resume Audit | Schema `2.0` + bit-identical CPU resume | Passed in `tests/test_v2_acceptance.py` | **`PASS`** |
| **G12** | Full Test Suite | `0` failed, `0` skipped | **`249 passed, 0 failed, 0 skipped`** (`v2.0.8`) | **`PASS`** |
| **G13** | Complete Documentation | All 10 `docs/v2/*.md` + version reports | Complete through `v2.0.10` | **`PASS`** |
| **G14** | Git Hygiene | Strictly 1 file per commit | Verified via `check_commits.ps1` | **`PASS`** |

**Best Overall Model (`v2.0.7` 120-run 5-seed suite):** `vera_v2_full` (`causal_bidir` + `causal_gated` + `rule_based_v2` evolution + `hybrid` halting, `39,169` mean active params) ranked **#1 of 4** across all aggregate metrics (`ID PM 0.5979`, `ID EM 0.3510`, `OOD PM 0.4558`, `OOD EM 0.2593`), beating `vera_v2_no_evolution`, `small_gru`, and `static_recursive`.

---

## 3. Critical Engineering Rules & Known Gotchas

1. **Strict One-File-Per-Commit:**
   - Every single file create/edit/delete MUST be its own commit:
     ```powershell
     git add -- "<exact/file/path>"
     git commit -m "<type>(<scope>): <summary>"
     git show --stat HEAD   # MUST report "1 file changed"
     ```
   - NEVER use `git add -A` or `git add .`. Never squash commits.
   - Verify history with:
     ```powershell
     powershell -ExecutionPolicy Bypass -File "$HOME\.gemini\config\skills\one-file-commit\scripts\check_commits.ps1" -Count 20
     ```
2. **Always Set `PYTHONPATH="src"`:** Especially in git worktrees, otherwise Python imports the main repo's editable `.pth`!
3. **PowerShell 5.1:** Use `;` (not `&&` / `||`) to chain commands.
4. **Always keep `init_node_types` subset of `allowed_node_types`** in configs/experiments (learned in `v2.0.8`: checkpoint reload fails otherwise).
5. **Known `VERAConfig.validate` list (`src/vera/utils/config.py`):** If you add a new `NodeType`, you MUST add its string value to `valid_types` in `src/vera/utils/config.py` AND `_estimate_widen_added_params` in `src/vera/evolution/plasticity.py`.
6. **Known `OptimizerStatePreserver` behavior (`src/vera/evolution/controller.py`):** Fixed in `v2.0.7` to drop/re-init shape-mismatched optimizer tensors (e.g., when `causal_gru` is widened). Any new node with an internal recurrent matrix should name its output linear projection `w_out` so `.w_out.` Net2Wider scaling works automatically.
7. **Always read `model.graph` dynamically** after `trainer.fit()` (do NOT cache `model.graph` before training — `_restore_snapshot()` replaces `model.core.graph`).
8. **Historical Freeze:** Never edit `results/v2/v1_freeze_manifest.json`, `results/v2/v2.0.{1..10}/*`, or `results/v2/tables/*` — write new versioned artifacts under `results/v2/v2.0.11/`, etc., and only update `results/v2/release_gate.json` when a new full 5-seed gate audit is run.

---

## 4. Remaining Tasks to Pass All 14 Gates (`G2–G6`)

Do NOT simply add more epochs to the same architectures — we already tested that! Target the **exact algorithmic/representation bottleneck** for each failed gate:

### Task 1 — **G6 (`grid_symbolic`, Target: `4x4 >= 0.25` & `6x6 >= 0.25`)**
- **What we tried (do NOT repeat):** 1D `token_conv_mix` (`k=3`) + `causal_bidir`, and `h2_attn_attn_conv` (`v2.0.10`: `4x4 0.1740`, `6x6 0.1270` 5-seed).
- **Root cause:** Flattening an `H x W` grid to 1D breaks 2D spatial neighbor connectivity `(r-1, c), (r+1, c)`. `4x4` and `6x6` have different 1D stride lengths!
- **Next concrete task:** Add a lightweight **`NodeType.GRID_CONV_2D = "grid_conv_2d"`** (depthwise 2D `3x3` conv reading `grid_shape=(H, W)` from context/graph + `w_out`, `zero_init_output`, `widen_rank`) and run iterative multi-hop propagation (`t_max=8..10`, `N=3000–5000`). Confirm on `hparam_val`, then run 5 seeds (`42, 123, 456, 789, 2026`).

### Task 2 — **G2 (`balanced_parens`, Target: `L=64 >= 0.90` & `L=128 >= 0.80`)**
- **What we tried (do NOT repeat):** `v2.0.10` drift-free `[causal_gru, low_rank_ffn, causal_gated]` (`N=2000, ep=25`) gave ID `0.8360 ± 0.1557`, `L=64 0.6290 ± 0.0998`, `L=128 0.5690 ± 0.0826` (high variance across seeds!).
- **Root cause:** Mean attention pooling in `Decoder` (`SEQ_CLS`) dilutes single premature-close bracket violations on long `L=64/128` strings; the network needs **explicit last-token + min/max-depth pooling** (or a **differentiable stack / counter readout**).
- **Next concrete task:** Test `(mean + last + max)` masked pooling in `Decoder` + auxiliary `max_depth` / prefix-validity loss + `N=5000` with lower LR / cosine warmup + `causal_gru`. Verify low seed variance on `hparam_val`, then run 5 seeds.

### Task 3 — **G3 (`sorting`, Target: `L=32 >= 0.85` & `L=64 >= 0.75`)**
- **What we tried:** `NodeType.ATTN_MIX` achieved **`0.9550` ID EM** (up from `0.0000`!), but `L=32/64` OOD dropped to `0.0000`.
- **Root cause:** Absolute sinusoidal positional encodings let the model memorize fixed input/output slots for `L <= 16` instead of learning **permutation-equivariant value comparison / rank counting**.
- **Next concrete task:** Add a **relative/comparison-aware rank primitive** (e.g., pairwise value comparison attention or differentiable soft-rank / `NeuralSort`-inspired layer with **no absolute PE** on the encoder) inside `NodeModule`. Test on `L=32/64` OOD, then run 5 seeds.

### Task 4 — **G4 (`sequence_copy_reverse`, Target: `L=64 >= 0.95` & `L=128 >= 0.90`)**
- **What we tried:** `NodeType.ATTN_MIX` achieved **`0.9900` ID EM** (up from `0.0000`!), but `L=64/128` OOD dropped to `0.0000`.
- **Root cause:** Absolute PE memorized `pos(i) <-> pos(L_p + 1 + i)` only for `L_p <= 16`.
- **Next concrete task:** Implement **relative-position / `RoPE` / distance-from-`SEP` attention** inside `ATTN_MIX` (or a learned monotonic/reverse pointer readout keyed by relative index from `SEP`) so copying/reversing aligns `payload[i]` to `MASK[i]` (or `MASK[L_p-1-i]`) for ANY `L=64/128+`. Verify on `hparam_val`, then run 5 seeds.

### Task 5 — **G5 (`modular_arithmetic`, Target: `3-op >= 0.90` & `5-op >= 0.80`)**
- **What we tried:** Direct `SEQ_CLS` CE and `multistep_supervision` (`v2.0.8`: `0.1250` final, `0.1000` OOD, near `1/13 = 0.0769` chance).
- **Root cause:** Single-vector classification cannot learn nested modular `*`/`+`/`-` precedence in 2–6 steps without **explicit intermediate-state / scratchpad supervision** (as part of the neural forward pass, NOT an external calculator!).
- **Next concrete task:** Build an internal neural scratchpad / step-by-step sub-expression reduction head (trained with intermediate AST evaluation targets from `verifiers.py` during training only; pure neural forward pass at eval!) with `t_min >= num_ops`, `N=5000–10000`, and curriculum `1-op -> 2-op -> 3-op -> 5-op`. Verify on `hparam_val`, then run 5 seeds.

### Task 6 — **Final Full Gate Audit & `v2.0.0` Release**
1. Re-run `python -m pytest -v` (`0` failed, `0` skipped).
2. Re-run the complete 5-seed release-gate check confirming **G1–G14 ALL `PASS`**.
3. Update `results/v2/release_gate.json`, `docs/v2/versions/v2.0.0_release_gate.md`, `docs/v2/v2_final_report.md`, and `README.md`.
4. Only THEN bump `src/vera/__init__.py` to `"2.0.0"`, tag `v2.0.0`, and push to `origin/v2 --tags`.

---

## 5. Required Skills & Where to Find Them

All required skills are installed in **`H:\skills\`** and **`C:\Users\hp\.agents\skills\`** (plus `one-file-commit` in `C:\Users\hp\.gemini\config\skills\one-file-commit\`):

| Skill | Path | When to Use It |
|---|---|---|
| **`one-file-commit`** | `C:\Users\hp\.gemini\config\skills\one-file-commit\SKILL.md` | **Always** — enforces strict 1-file-per-commit & `check_commits.ps1`. |
| **`autoresearch`** | `H:\skills\autoresearch\SKILL.md` | Running the two-loop autonomous experiment/synthesis cycle (hypothesis → experiment → measure → keep/revert → reflect). |
| **`ml-training-recipes`** | `H:\skills\ml-training-recipes\SKILL.md` | Optimizer choice, LR schedules, warmup, gradient clipping, debugging plateaus/divergence, scaling laws. |
| **`scientific-visualization`** | `H:\skills\scientific-visualization\SKILL.md` | Designing truthful, accessible, colorblind-safe (Okabe-Ito) publication figures with CIs & direct annotations. |
| **`matplotlib`** | `H:\skills\matplotlib\SKILL.md` | Fine-grained headless `Agg` 300-DPI PNG plotting scripts. |
| **`ml-paper-writing`** | `H:\skills\ml-paper-writing\SKILL.md` | Structuring the final V2 research report/paper, tables, arguments, and limitations cleanly. |
| **`citation-verification`** | `H:\skills\citation-verification\SKILL.md` | Verifying every literature citation/URL/claim before putting it in `docs/v2/`. |

---

## 6. Graphs & `README.md` Showcase Rules

**Every figure committed to `results/v2/figures/` MUST:**
1. Be generated by a reproducible script in `experiments/v2/` reading **strictly from committed JSON/CSV artifacts** (never hardcode fabricated numbers).
2. Use headless `Agg` backend, **300 DPI**, colorblind-safe **Okabe-Ito palette**, clear axis labels with units, error bars / 95% CIs for 5-seed metrics, dashed target lines where applicable, and `tight_layout` / `bbox_inches="tight"`.
3. Be committed individually (`1 file changed`).

**Existing 9 Figures Already in `results/v2/figures/` (embedded in `README.md`):**
- `v2_0_8_gate_recovery.png` • `v2_0_8_attn_mix_ablation.png` • `v2_0_8_version_progression.png`
- `ood_generalization_L128.png` • `pareto_frontier.png` • `halting_distribution.png`
- `architecture_evolution.png` • `graph_topology.png` • `training_curves.png`

**New Figures to Generate & Embed in `README.md` as You Improve `G2–G6`:**
- `v2_final_gate_dashboard.png` — final 5-seed `G1–G6` EM with 95% CI error bars vs mandatory target lines (`PASS`/`NOT MET` badges).
- `v2_g5_scratchpad_ablation.png` — direct CE vs internal scratchpad supervision on `3-op`/`5-op` modular arithmetic.
- `v2_g3_g4_ood_generalization.png` — `ATTN_MIX` (abs PE) vs relative/RoPE/rank-aware attention at `L=16, 32, 64, 128`.
- `v2_g6_grid_2d_conv.png` — 1D flattened conv vs 2D grid neighborhood conv on `4x4` and `6x6` grids.

Whenever you complete a verified milestone, **update `README.md`** so GitHub always reflects the latest honest gate count, best model metrics, new embedded figures, and links to new version reports.

---

## 7. Key File Map & Verification Commands

```text
src/vera/
  models/       core.py, graph.py (incl. ATTN_MIX), causal.py (CausalNode), vera_model.py, baselines.py
  evolution/    metrics.py, plasticity.py, controller.py, learned_controller.py
  computation/  halting.py (FIXED, CONVERGENCE, PONDER, HYBRID, CONFIDENCE)
  data/         base.py (DatasetManifest), tasks.py (5-split A-F), verifiers.py, curriculum.py
  training/     losses.py, checkpoint.py (schema 2.0 + v1.0 shim), trainer.py, curriculum.py
  evaluation/   evaluator.py, benchmarks.py
  utils/        config.py, seed.py, profiling.py
configs/        v2_cpu_small.yaml, v2_cpu_medium.yaml, v2_experiments.yaml
experiments/v2/ run_v2_0_*.py, plot_v2_0_8_figures.py
results/v2/     v1_freeze_manifest.json, release_gate.json, tables/, figures/, v2.0.{1..10}/
docs/v2/        this file + roadmap + 10 core docs + versions/ + v2_0_{8,9,10}_*.md
tests/          test_phase{1..5}_*.py + test_v2_*.py (249 tests total)
```

```powershell
# Run full test suite (always set PYTHONPATH=src)
$env:PYTHONPATH="src"; python -m pytest -v

# Check CLI version
$env:PYTHONPATH="src"; python -m vera.cli --version

# Audit last 20 commits are strictly 1 file each
powershell -ExecutionPolicy Bypass -File "$HOME\.gemini\config\skills\one-file-commit\scripts\check_commits.ps1" -Count 20

# Tag a new verified milestone and push
git tag -a v2.0.11 -m "VERA V2.0.11: <summary>"
git push origin v2 --tags
```
