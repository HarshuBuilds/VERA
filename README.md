# VERA — Variable-structure Evolving Recursive Architecture (`v1.0.0`)

An experimental, CPU-first PyTorch research framework investigating whether compact neural networks (`10k–100k` active parameters, hard cap `250k`) can improve algorithmic reasoning, structural compactness, and variable-length generalization by combining **shared-weight recursive refinement**, **function-preserving modular graph plasticity**, **validation-gated self-evolution with rollback**, and **adaptive recursive computation**.

> **Final Research Report:** See [docs/final_report.md](file:///H:/HARSH_PROJECTS/PROMO%20things/VERA/docs/final_report.md) for all multi-seed `mean ± std` benchmarks, ablations, OOD length sweeps (`L = 8..48`), hypothesis verdicts (`H1–H5`), and 300-DPI figures (`results/figures/`).

---

## Core Architecture

1. **Shared-Weight Recursive Core (`src/vera/models/core.py`):** Maps unified sequence, tabular, and 2D grid inputs (`TaskBatch`) into `h_0` and persistent injection `u`, iterating `h_{t+1} = Core_theta(u, h_t, G)` with RMSNorm and damped gated residuals.
2. **Modular Computational Graph (`src/vera/models/graph.py`, `src/vera/evolution/plasticity.py`):** Directed acyclic graph `G = (V, E)` of lightweight `NodeModule` primitives (`low_rank_ffn`, `glu_mlp`, `token_conv_mix`, `global_ctx_mix`) with exact zero-init node insertion (`|delta| < 1e-6`), Net2Wider rank expansion (`< 1e-5`), multi-signal pruning (`ContributionTracker`), and DAG rewiring.
3. **Self-Evolution Controller (`src/vera/evolution/controller.py`):** Proposes structural edits, runs short CPU trials with `OptimizerStatePreserver` (AdamW moment preservation + `c_j^-2` Net2Wider scaling), scores via `ArchitectureScore = ValLoss + lambda*Param + mu*Compute + nu*Instability`, and rolls back regressions verbatim.
4. **Adaptive Computation Controller (`src/vera/computation/halting.py`):** Supports `fixed`, `convergence` (state residual + output KL stability), `ponder` (PonderNet geometric halting head), and `hybrid` early-exit inference with active-sample slicing and hard `T_max` cap.

---

## Installation (CPU-First)

Verified on Windows 11, Intel Core i7-10510U (4C/8T, 8 GB RAM), Python 3.13, PyTorch CPU (`CUDA=False`):

```powershell
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m vera.cli --version
```

Run the full test suite (Phases 1–5):

```powershell
python -m pytest -v
```

---

## Quickstart CLI Commands

```powershell
# Train & evolve VERA with Hybrid adaptive halting on parity_cumulative
python -m vera.cli evolve --config configs/cpu_small.yaml --task parity_cumulative --halting-mode hybrid --epochs 12 --batch-size 64

# Evaluate a saved checkpoint on OOD split with T_max=16
python -m vera.cli eval --checkpoint checkpoints/<run>/best.pt --split ood_test --halting-mode hybrid --t-max 16

# Inspect checkpoint schema, topology, and evolution metadata
python -m vera.cli inspect-ckpt checkpoints/<run>/best.pt

# Run multi-seed benchmarks, ablations, and generate 300-DPI figures
python -m vera.cli benchmark --config configs/cpu_small.yaml --tasks parity_cumulative sorting balanced_parens grid_symbolic --seeds 42 123 456 --epochs 8 --batch-size 64
python -m vera.cli ablate --config configs/cpu_small.yaml --tasks parity_cumulative balanced_parens grid_symbolic --seeds 42 123 456 --epochs 8 --batch-size 64
python -m vera.cli visualize --inputs results/tables/benchmark_summary.json results/tables/ood_sweep_summary.json results/v0.4.0/adaptive_summary.json --output-dir results/figures --dpi 300

# Reproduce the complete v1.0.0 benchmark + ablation + OOD + figure suite
python experiments/run_v1_final_suite.py
```

---

## Versioned Research Progression (`v0.0.1` $\to$ `v1.0.0`)

- **`v0.0.1` (Phase 0):** [Literature Review](file:///H:/HARSH_PROJECTS/PROMO%20things/VERA/docs/research_review.md), [Mathematical Model](file:///H:/HARSH_PROJECTS/PROMO%20things/VERA/docs/mathematical_model.md), [System Architecture](file:///H:/HARSH_PROJECTS/PROMO%20things/VERA/docs/architecture.md), [A-to-Z Roadmap](file:///H:/HARSH_PROJECTS/PROMO%20things/VERA/docs/roadmap_a_to_z.md), and [CPU Configs](file:///H:/HARSH_PROJECTS/PROMO%20things/VERA/configs/cpu_small.yaml).
- **`v0.1.0` (Phase 1):** Minimal shared-weight Recursive Core & 7-task synthetic benchmark ([v0.1.0 Report](file:///H:/HARSH_PROJECTS/PROMO%20things/VERA/docs/versions/v0.1.0_phase1_baseline.md)).
- **`v0.2.0` (Phase 2):** Modular `ComputationalGraph` & function-preserving structural plasticity ([v0.2.0 Report](file:///H:/HARSH_PROJECTS/PROMO%20things/VERA/docs/versions/v0.2.0_phase2_plasticity.md)).
- **`v0.3.0` (Phase 3):** `SelfEvolutionController` with `ArchitectureScore`, rollback, & AdamW state preservation ([v0.3.0 Report](file:///H:/HARSH_PROJECTS/PROMO%20things/VERA/docs/versions/v0.3.0_phase3_evolution.md)).
- **`v0.4.0` (Phase 4):** `AdaptiveComputationController` with PonderNet + convergence halting ([v0.4.0 Report](file:///H:/HARSH_PROJECTS/PROMO%20things/VERA/docs/versions/v0.4.0_phase4_adaptive_compute.md)).
- **`v1.0.0` (Phases 5–6):** Matched-budget baselines (`SmallGRUBaseline`, `SmallTransformerBaseline`), multi-seed ablations, OOD length sweeps, 300-DPI figures, and [Final Report](file:///H:/HARSH_PROJECTS/PROMO%20things/VERA/docs/final_report.md).
