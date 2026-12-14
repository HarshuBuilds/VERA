# VERA — Variable-structure Evolving Recursive Architecture

An experimental, CPU-first neural network research project investigating whether small neural networks can become more capable, adaptable, and computationally efficient by dynamically adapting their internal computational topology and learning how many recursive refinement steps each input requires.

## Core Research Hypotheses

1. **Shared-weight recursive computation** enables small networks to solve multi-step algorithmic and generalization tasks with far fewer parameters than unrolled deep networks.
2. **Function-preserving structural plasticity** (controlled module growth, multi-signal pruning, and connection rewiring) lets a network expand capacity only when needed without forgetting prior knowledge.
3. **Evaluated self-evolution** (proposing structural edits, scoring on validation loss + parameter/compute/instability penalties, and rolling back regressions) yields more efficient topologies than fixed or random growth.
4. **Adaptive halting** reduces average inference compute on easy inputs while preserving accuracy on harder or longer-horizon inputs.

## Versioning & Research Progression

- **v0.0.1 (Phase 0)**: Literature review, mathematical model, A-to-Z architecture plan, and CPU compute budgets.
- **v0.1.0 (Phase 1)**: Minimal shared-weight Recursive Core baseline, synthetic benchmark suite, training & checkpointing, baseline experiments.
- **v0.2.0 (Phase 2)**: Modular computational graph, activity/contribution tracking, function-preserving growth, multi-signal pruning, and rewiring.
- **v0.3.0 (Phase 3)**: Self-Evolution Controller with `ArchitectureScore`, proposal evaluation, rollback, and architecture history logging.
- **v0.4.0 (Phase 4)**: Adaptive Computation Controller (state-convergence and learned halting) with compute budgets.
- **v1.0.0 (Phase 5–6)**: Full baseline comparisons, multi-seed ablations, visualizations, optimizations, and final research report.

## CPU-First Environment

Designed and benchmarked for consumer CPU hardware (PyTorch CPU, NumPy, scikit-learn, Matplotlib, pytest — zero GPU or paid API requirements).
