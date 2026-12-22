# VERA `V2.0.8` Architecture Changes & Ablation Status

**Baseline Topology (`v2.0.6` / `v2.0.7`):** `init_node_types = [causal_gru, causal_bidir, causal_gated, global_ctx_mix]` (`34.9k–36.6k` active params on `v2_cpu_small`).

---

## 1. Architectural Hypotheses Defined in `run_v2_0_8_recovery.py`

| Exp | Hypothesis / Topology Change | Target Gates | Status in V2.0.8 |
|---|---|---|---|
| **A** | Baseline `v2.0.6` topology (`vera_v2_no_evolution`) at `N=800/10ep` & `2000/10ep` | G1–G6 | **Partial** (`5/6` at `N=800/10ep` completed; `G6` & `N=2000` `NOT RUN`) |
| **B** | Single-type causal recurrence (`causal_gru`, `causal_bidir`, `causal_gated`, no `global_ctx_mix`) | G1, G2 | **`NOT RUN`** (CPU budget) |
| **C** | Task-specific topologies (`[causal_gru, low_rank_ffn, causal_gated]`, `[causal_bidir, causal_bidir, glu_mlp]`, `[token_conv_mix, global_ctx_mix, causal_bidir]`) | G1–G4, G6 | **`NOT RUN`** (CPU budget) |
| **D** | Extended halting budget (`t_max=10, t_min=4, eps_state=0.05`) | G5, G6 | **`NOT RUN`** (CPU budget) |
| **E** | Final-step-only supervision vs `multistep_supervision=True` | G3, G5 | **`NOT RUN`** (CPU budget) |
| **F** | Curriculum (`replay_ratio=0.20`) vs shuffled | G1, G2, G6 | **`NOT RUN`** (CPU budget) |

---

## 2. Winners & Rejections

- **No core `src/vera/` architecture changes were merged in V2.0.8** because the recovery sweep was budgeted strictly for controlled baseline/ablation evaluation under `<= 100k` active params on CPU.
- **Confirmed failure mechanisms (from completed baseline runs):**
  - **G1 (`parity_cumulative`):** `hparam_val_em=1.0000` vs `ood_test_em=0.4450` confirms OOD length-generalization variance remains unresolved with `global_ctx_mix` present.
  - **G3 (`sorting`) & G4 (`sequence_copy_reverse`):** `0.0000` OOD EM confirms non-pointer recurrent topologies cannot bypass the comparison/addressing bottleneck.
  - **G5 (`modular_arithmetic`):** `avg_steps = 2.03 / 2.03` confirms premature adaptive halting at `t_min=2` under `eps_state=0.14`.


## Full Recovery Sweep Validation of `NodeType.ATTN_MIX`

- Added `attn_mix` support validation fix in `experiments/v2/run_v2_0_8_full_sweep.py` (`b67ba31`) so `init_node_types` are always included in `cfg.model.graph.allowed_node_types` before checkpoint save/load.
- Empirical impact of `attn_mix` (all runs `<= 35k` active params, CPU-only, `float32`):
  - **G3 (`sorting`):** `hparam_val_em` `0.6950 -> 0.9600` (`+0.2650`), `final_test_em` `0.6050 -> 0.9550` (`+0.3500`), `ood_test_em` `0.0000` (length extrapolation gap remains).
  - **G4 (`sequence_copy_reverse`):** `hparam_val_em` `0.0100 -> 1.0000` (`+0.9900`), `final_test_em` `0.0050 -> 0.9900` (`+0.9850`), `ood_test_em` `0.0000` (length extrapolation gap remains).
  - **G5 (`modular_arithmetic`):** `hparam_val_em=0.1100`, `final_test_em=0.1250`, `ood_test_em=0.1000` (`+0.0060` vs V2.0.7).
- **G1 (`parity_cumulative`):** Removing `global_ctx_mix` and using `causal_gru` (`[causal_gru, low_rank_ffn, causal_gated]` at `28,911` params or `[causal_gru]*3` at `34,935` params) solved `parity_cumulative` completely (`1.0000` ID & OOD EM).
