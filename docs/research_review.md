# VERA Literature & Research Review

**Project:** Variable-structure Evolving Recursive Architecture (VERA)  
**Scope:** Foundational literature review, comparative synthesis, CPU-constraint analysis, reproducible design primitives, and testable research hypotheses for VERA (`<250k` parameters, CPU-only PyTorch).  
**Evidence Policy:** All claims, author lists, methods, and benchmark numbers below are strictly grounded in publicly accessible paper abstracts, preprints, and verified search metadata. Where full text behind a publisher paywall or journal landing page was not directly accessible, this is explicitly noted and unverified implementation details are omitted rather than extrapolated. Existing literature results are cited solely as prior art and are never attributed to VERA.

---

## 1. Core Target Papers

### 1.1 Tiny Recursive Model (TRM)
- **Citation:** Alexia Jolicoeur-Martineau (Samsung SAIL Montréal), *"Less is More: Recursive Reasoning with Tiny Networks"*, `arXiv:2510.04871` (2025).
- **Access Status:** Public arXiv preprint metadata, abstract, and verified technical summaries accessible.
- **What It Accomplishes:** Demonstrates that a single compact network applied recursively can match or outperform vastly larger models and more complex hierarchical recurrent designs on structured algorithmic and abstract reasoning benchmarks (Sudoku-Extreme, Maze-Hard, ARC-AGI-1, ARC-AGI-2), using minimal training data augmented heavily.
- **Architectural & Training Details:**
  - **Critique & Simplification of HRM:** Simplifies the Hierarchical Reasoning Model (HRM) by replacing dual slow/fast recurrent networks and biological timescale justifications with a **single 2-layer shared-weight network** (~5M parameters for MLP-mixer variants on fixed small grids; ~7M parameters for attention-based variants on larger grids).
  - **Dual State Separation ($y$ and $z$):** Maintains an explicit decoded answer state $y$ and a continuous latent reasoning state $z$. The latent state $z$ is updated iteratively while conditioning on the problem input $x$, whereas $y$ is updated separately without directly conditioning on $x$ to preserve clean role separation.
  - **Nested Recursion Schedule:** Uses $n$ inner latent reasoning updates followed by outer answer-refinement steps ($T$ blocks; reported optimal configuration $T=3, n=6$).
  - **Backbone Selection:** On small, fixed-context grids (9×9 Sudoku-Extreme), replacing self-attention with a simpler MLP-mixer across grid positions yields better generalization; self-attention remains important for larger 30×30 contexts (Maze-Hard, ARC-AGI).
  - **Training Stabilization:** Uses **deep supervision** across recursive refinement steps to guide gradual error correction, along with an **Exponential Moving Average (EMA, 0.999)** of weights to prevent overfitting in small-data regimes (~1,000 core examples with data augmentation).
- **Reported Performance & Computational Requirements:**
  - **Benchmarks:** Sudoku-Extreme `87.4%` test accuracy; Maze-Hard `85.3%`; ARC-AGI-1 `44.6%` (summarized as ~45%); ARC-AGI-2 `7.8%` (summarized as ~8%).
  - **Hardware / Compute:** Despite being tiny relative to billion-parameter LLMs, training still relied on datacenter GPUs: Sudoku-Extreme took ~6–18 hours on 1× L40S GPU (40–48 GB VRAM); Maze-Hard took <24 hours on 4× L40S GPUs (or 1× L40S with smaller batch size); ARC-AGI took ~3 days (~72 hours) on 4× H100 GPUs (80 GB).

### 1.2 Self-Motivated Growing Neural Network (SMGrNN)
- **Citation:** Yiyang Jia and Chengxu Zhou (University College London), *"Self-Motivated Growing Neural Network for Adaptive Architecture via Local Structural Plasticity"*, `arXiv:2512.12713` [cs.NE] (2025) and *Neurocomputing*, Vol. 702, 134581 (2026), `doi:10.1016/j.neucom.2026.134581`.
- **Access Status:** Elsevier *Neurocomputing* article (`doi:10.1016/j.neucom.2026.134581`) is behind a publisher paywall; however, the corresponding arXiv preprint (`arXiv:2512.12713`) abstract and technical summary details are publicly accessible. Exact internal threshold formulas and hyperparameter tables not verified in accessible summaries are not fabricated here.
- **What It Accomplishes:** Addresses the rigidity of fixed-capacity Multilayer Perceptrons (MLPs) in reinforcement learning and continuous/discrete control by allowing network topology to grow and prune online during standard gradient-based training, without external Neural Architecture Search (NAS) loops or manual architecture schedules.
- **Architectural & Plasticity Details:**
  - **Structural Plasticity Module (SPM):** A local monitoring module that tracks neuron activations and edge-wise weight update statistics (such as mean and variance of updates) over short temporal rolling windows.
  - **Autonomous Growth:** Combines **edge-driven growth** (inserting new neurons/edges where local update statistics indicate representational bottlenecks or instability) with **random exploratory growth** to escape local capacity limits.
  - **Capacity Regulation (Pruning & Orphan Removal):** Prunes weak or near-static edges and removes resulting **orphan** (disconnected/isolated) nodes to prevent unbounded network bloat.
  - **Separation of Concerns:** Standard gradient descent updates synaptic weights, while local SPM signals asynchronously trigger structural edits.
- **Reported Performance & Computational Requirements:**
  - **Evaluation:** Tested via policy distillation on standard RL/control benchmarks including `CartPole-v1` and `LunarLander-v3`.
  - **Key Findings:** Harder tasks (`LunarLander-v3`) organically induce larger topologies than simpler tasks (`CartPole-v1`). SMGrNN achieves competitive or superior returns with lower reward variance than fixed-capacity MLP baselines; ablations confirm growth stabilizes rewards while pruning keeps topologies compact.

### 1.3 Autoplastic Neural Network
- **Citation:** Matthew Korban, Peter Youngs, and Scott T. Acton, *"Autoplastic neural network: self-evolving networks with dynamic connectivity and modality adaptation"*, *npj Artificial Intelligence* (Nature Portfolio, 2026), `doi:10.1038/s44387-026-00169-0`.
- **Access Status:** **Paywalled / Metadata & Abstract Only.** Only the publisher abstract and bibliographic metadata indexed via ResearchGate/Nature were accessible via web search; the full paper text, exact gating equations, supernetwork size, and per-benchmark numerical tables were not accessible and are therefore not reported.
- **What It Accomplishes (from Abstract):** Proposes a training-time framework that jointly learns network structure and weights inside a single optimization run, eliminating outer NAS loops while supporting both per-input dynamic routing and export to a compact static model.
- **Architectural Details (from Abstract):**
  - **Fixed Maximal Supernetwork:** Starts from a pre-allocated maximal supernetwork rather than growing memory allocations dynamically from zero.
  - **Joint Structural-Weight Optimization:** Concurrently optimizes layer inclusion, neuron-level connectivity, and per-layer operation mixing alongside gradient descent.
  - **Stability-Gated Coordination Rule:** Coordinates structural updates with gradient descent using a stability-gated mechanism reported in the abstract to yield convergence guarantees.
  - **Dual Deployment Modes:** Supports input-dependent dynamic routing at inference time or export as a pruned static architecture.
- **Computational Profile (from Abstract):** Reported to match or surpass static and dynamic baselines across vision, video, language, bioinformatics, and healthcare tasks with training cost comparable to training a single model (no multi-trial outer search). *Note: Because full-text supernetwork overhead figures are unavailable, its memory footprint under a strict 250k-parameter / 8 GB CPU budget cannot be directly verified from the abstract alone.*

### 1.4 Hierarchical Reasoning Model (HRM)
- **Citation:** Guan Wang, Jin Li, Yuhao Sun, Xing Chen, Changling Liu, Yue Wu, Meng Lu, Sen Song, and Yasin Abbasi Yadkori (Sapient Intelligence & Tsinghua University), *"Hierarchical Reasoning Model"*, `arXiv:2506.21734` (2025).
- **Access Status:** Public arXiv preprint metadata, abstract, and verified technical analyses accessible.
- **What It Accomplishes:** Demonstrates that a ~27M-parameter brain-inspired recurrent network can solve complex combinatorial and abstract reasoning tasks in latent space during a single forward pass—using ~1,000 training examples per task, zero pre-training, and no explicit Chain-of-Thought (CoT) token supervision.
- **Architectural & Training Details:**
  - **Dual-Timescale Recurrent Modules:**
    - **High-Level Module ($H$):** Slow-timescale recurrent module responsible for abstract planning and global state management.
    - **Low-Level Module ($L$):** Fast-timescale recurrent module responsible for rapid local refinement and detailed sub-computations.
  - **Hierarchical Convergence:** $L$ iterates for multiple fast steps toward a local equilibrium; $H$ then performs one slow update and resets $L$ for the next cycle, preventing premature fixed-point collapse in standard RNNs.
  - **One-Step Gradient Approximation:** Avoids the $O(T)$ memory and compute bottleneck of full Backpropagation Through Time (BPTT) by treating intermediate recurrent states as constants and backpropagating only through the final states and input embeddings ($O(1)$ temporal unrolling memory).
  - **Adaptive Computation Time (ACT):** Employs a Q-learning / reinforcement-style halting mechanism to dynamically choose how many high-level cycles to execute per input.
- **Reported Performance & Computational Requirements:**
  - **Benchmarks (~27M params, ~1,000 examples/task):** `55%` accuracy on Sudoku-Extreme (where tested frontier CoT LLMs scored 0%); `74.5%` optimal path rate on Maze-Hard (30×30); strong performance on ARC-AGI outperforming larger context-window baselines.
  - **Hardware / Compute:** ~2 GPU hours for Sudoku; ~50–200 GPU hours for ARC-AGI.

---

## 2. Related Literature Foundations

### 2.1 Structural Plasticity, Neuroevolution, and Dynamic Sparsity
1. **NEAT (Stanley & Miikkulainen, 2002)** — *"Evolving Neural Networks through Augmenting Topologies"* (*Evolutionary Computation*): Co-evolves weights and graph topology starting from minimal structures ("complexification"), using historical innovation numbers to align crossovers and speciation to protect novel topologies. *Relevance:* Inspired VERA's minimal-start modular graph $G=(V,E)$; *Limitation:* Population-based evolutionary search requires evaluating hundreds of candidate networks per generation, which is incompatible with gradient-trained single-model CPU budgets unless restricted to lightweight local proposals.
2. **Net2Net (Chen, Goodfellow, & Shlens, ICLR 2016)** — *"Net2Net: Accelerating Learning via Knowledge Transfer"*: Introduces exact **function-preserving** weight transformations (*Net2WiderNet* via weight replication/splitting and *Net2DeeperNet* via identity-initialized layers) so an expanded student network immediately reproduces the teacher's output. *Relevance:* Directly transferable to VERA's module/width growth so structural expansion never destroys learned representations (zero-init residual branches achieve an analogous function-preserving guarantee for graph nodes).
3. **Continual Backpropagation / Loss of Plasticity (Dohare, Hernandez-Garcia, Lan, Rahman, Mahmood, & Sutton, *Nature*, 2024)** — *"Loss of plasticity in deep continual learning"*: Demonstrates that networks trained continuously under standard gradient descent gradually lose their capacity to learn new tasks as hidden units become dormant/saturated, degrading toward shallow linear behavior. Proposes **Continual Backpropagation**, which periodically reinitializes a small fraction of the least-used hidden units. *Relevance:* Proves that pruning/re-injecting units based on sustained activity/utility counters plasticity collapse during long training or structural adaptation.
4. **SNIP (Lee, Ajanthan, & Torr, ICLR 2019)** — *"SNIP: Single-shot Network Pruning based on Connection Sensitivity"*: Computes a connection-sensitivity saliency score ($|\theta_j \odot \partial \mathcal{L} / \partial \theta_j|$) on a single minibatch at initialization to prune redundant connections before training. *Relevance:* Provides a zero-overhead gradient-times-weight saliency primitive usable for pruning decisions.
5. **RigL (Evci, Gale, Menick, Castro, & Elsen, ICML 2020)** — *"Rigging the Lottery: Making All Tickets Winners"*: Performs dynamic sparse training under a fixed parameter/FLOP budget by periodically dropping lowest-magnitude weights and regrowing connections with the highest gradient magnitude. *Relevance:* Shows how magnitude-based pruning and gradient-informed regrowth can rewire connectivity without dense supernetwork storage.

### 2.2 Recursive / Shared-Weight Networks
1. **Universal Transformers (Dehghani, Gouws, Vinyals, Uszkoreit, & Kaiser, ICLR 2019)**: Combines self-attention with a recurrent inductive bias by repeatedly applying a single shared-weight Transformer block across depth steps (augmented with per-step timing signals and ACT halting). Demonstrates stronger algorithmic/length generalization than fixed-depth Transformers while keeping parameter count independent of depth.
2. **Deep Equilibrium Models / DEQs (Bai, Kolter, & Koltun, NeurIPS 2019)**: Formulates an effectively infinite-depth shared-weight network by solving directly for the fixed point $z^* = f_\theta(z^*, x)$ via root-finding and differentiating analytically at the equilibrium via the implicit function theorem ($O(1)$ memory). *Caution for CPU:* Iterative root-finding (e.g., Broyden's method) can exhibit variable convergence speed and numerical instability if $f_\theta$ is non-contractive, making bounded damped recurrence (Pre-Norm + RMSNorm + residual damping) safer on CPU.

### 2.3 Adaptive Computation & Halting
1. **Adaptive Computation Time / ACT (Graves, 2016)**: Enables RNNs to emit a halting probability at each step and accumulate a weighted sum of intermediate states until cumulative halting probability crosses $1 - \varepsilon$, regularized with a ponder cost penalty. *Known Issue:* Deterministic threshold halting can produce biased/noisy gradients and sensitivity to the time-penalty hyperparameter.
2. **PonderNet (Banino, Balaguer, & Blundell, ICML Workshop / arXiv 2021)**: Reformulates adaptive halting as a probabilistic geometric distribution over stopping steps $p_t = \lambda_t \prod_{j<t}(1 - \lambda_j)$, trained end-to-end by minimizing expected task loss plus a KL divergence against a geometric prior $p_G(\lambda_p)$. Eliminates ACT's gradient bias while cleanly trading accuracy for expected compute steps.

---

## 3. Comparative Table of Existing Approaches

| Approach | Primary Mechanism | Topology Adaptation | Parameter / Compute Regime | Training Memory / Supervision | Key Strengths | Key Limitations for `<250k` CPU Research |
|---|---|---|---|---|---|---|
| **TRM** (2025) | Single 2-layer shared-weight recursive net ($y, z$ states) | Fixed topology | ~5M–7M params; 1–4 L40S/H100 GPUs (hours–days) | Deep supervision + EMA | Strong puzzle generalization; eliminates dual-module complexity of HRM | Still multi-million parameters; fixed architecture; GPU-dependent runtimes |
| **HRM** (2025) | Dual-timescale ($H$ slow, $L$ fast) recurrent modules + Q-ACT | Fixed topology | ~27M params; 2–200 GPU hours | 1-step gradient approx + Q-learning ACT | High accuracy from ~1k examples; $O(1)$-style unrolling memory | Heavy parameter count (27M); complex Q-ACT halting; 1-step approx assumes local convergence |
| **SMGrNN** (2025/2026) | MLP with local Structural Plasticity Module (SPM) | Online neuron/edge growth + pruning + orphan removal | Compact MLPs (RL control: CartPole, LunarLander) | Standard gradient descent + local rolling stats | Autonomous capacity scaling; prevents bloat via pruning; CPU-friendly scale | Non-recursive feedforward controller; no validation-gated rollback or adaptive depth |
| **Autoplastic NN** (2026, *abstract only*) | Maximal supernetwork with stability-gated joint structure/weight learning | Dynamic layer/neuron/op pruning & per-input routing | Unverified exact params (full text paywalled); single-run training | Stability-gated gradient descent | Joint optimization without outer NAS; exportable compact static model | Supernetwork pre-allocation wastes memory if maximal capacity exceeds budget; paywalled internals |
| **NEAT** (2002) | Genetic neuroevolution (innovation numbers, speciation) | Minimal-start node & edge complexification | Very small graphs (tens–hundreds of nodes) | Population fitness evaluation (derivative-free) | Principled minimal-to-complex graph evolution | Population-level search is slow; lacks gradient-descent sample efficiency |
| **Net2Net** (2016) | Function-preserving width/depth weight transforms | Expansion only (no pruning/rewiring) | Any feedforward/conv net | Gradient descent | Zero disruption when growing capacity | Does not shrink, rewire, or decide *when* to grow |
| **Continual Backprop** (2024) | Reinitializes low-utility hidden units periodically | Fixed topology (unit recycling) | Standard MLPs/CNNs | Gradient descent + utility tracking | Prevents loss of plasticity over long runs | Fixed outer graph; reinitialization is not function-preserving |
| **RigL / SNIP** (2019–2020) | Sparse mask optimization (magnitude prune + gradient regrow / init sensitivity) | Fixed total budget; sparse edge rewiring | Fixed sparse budget inside dense tensor shape | Gradient descent | Finds sparse subnetworks without pretraining | Unstructured sparsity often lacks real wall-clock speedup on CPU dense BLAS |
| **Universal Transformer + ACT / PonderNet** (2016–2021) | Shared-weight Transformer block + per-step halting | Fixed block structure; dynamic depth $T(x)$ | Typically millions of params | Full BPTT (or truncated) + Ponder KL / ACT | Length/depth generalization; principled differentiable halting (PonderNet) | Transformer attention quadratic cost + fixed internal block topology |

---

## 4. Architectural Limitations & CPU-Research Constraints

Designing a self-evolving recursive system for consumer CPU hardware (e.g., 4-core / 8-thread CPU, ~8 GB RAM, PyTorch CPU `float32`, zero GPU, hard parameter ceiling $P_{\max} = 250\text{k}$, active parameter target $10\text{k}\text{–}100\text{k}$, hidden dimension $d \in [32, 128]$) exposes five critical constraints in existing literature:

1. **Parameter Scale Mismatch in Recursive Reasoners:** Both HRM (~27M params) and TRM (~5M–7M params) remain 20×–250× larger than a `<250k` CPU research budget and rely on multi-hour/multi-day L40S/H100 GPU runs. Scaling recursive reasoning down to $10\text{k}\text{–}100\text{k}$ parameters requires lightweight node primitives (compact MLPs, gated units, low-rank/local mixing) rather than multi-head attention stacks.
2. **Unstructured Sparsity vs. CPU Wall-Clock Speed:** Methods like SNIP and RigL operate via element-wise binary masks over large weight matrices. On consumer CPUs using dense BLAS/MKL kernels, zeroing individual scalars does not yield proportional wall-clock speedups unless sparsity is **coarse-grained / module-level** (adding or removing whole `NodeModule` blocks or graph edges between modules).
3. **Memory Cost of Supernetworks & Deep Unrolling:** Autoplastic Neural Networks maintain a pre-allocated maximal supernetwork during training, which conflicts with tight RAM/parameter budgets if unused supernetwork branches occupy memory and compute. Similarly, unconstrained BPTT over large recursion depths increases CPU activation memory and runtime linearly with $T$.
4. **Destructive Structural Edits Without Rollback:** SMGrNN uses local rolling-window heuristics for growth/pruning, while Continual Backpropagation randomly reinitializes units. In small `<250k` recursive networks—where the same graph $G$ is applied $T$ times—an unvalidated structural edit or non-function-preserving change compounds across every recursion step and can destabilize state dynamics ($h_{t+1} = \text{Core}(x, h_t, G)$).
5. **Recursive Instability & Over-Thinking:** Without bounded normalization and damping, iterating a shared-weight evolving graph across $t = 1 \dots T_{\max}$ risks norm explosion/collapse. Conversely, running fixed $T_{\max}$ steps on every input wastes scarce CPU cycles on easy inputs.

---

## 5. Reproducible Techniques Suitable for VERA (CPU-Only PyTorch, `<250k` Params)

Synthesizing the verified literature above yields a clean set of CPU-reproducible mechanisms aligned with VERA's phased roadmap:

1. **Single Shared-Weight Recursive Core with Input Injection (from TRM / Universal Transformers):**
   - Use one shared-weight recursive transition conditioned on both the evolving state $h_t$ and a persistent input projection $u$ (analogous to TRM's input-anchored latent update), plus a lightweight sinusoidal step embedding $e_{\text{step}}(t)$ for depth awareness.
   - Stabilize state trajectories across evolving graphs using **Pre-Norm RMSNorm + residual gating + damping** ($\tilde{h}_{t+1} = h_t + \alpha_{\text{damp}}(g_t \odot \Delta h_t)$).
2. **Coarse-Grained Modular Graph $G=(V, E)$ (combining NEAT + SMGrNN):**
   - Represent structural plasticity at the level of small `NodeModule` blocks (typically 4–16 nodes, hidden dim $d \in [32, 128]$) in a DAG rather than unstructured weight-mask sparsity. Adding/removing a node or edge directly reduces or increases real CPU FLOPs and active parameter count.
3. **Function-Preserving Growth (from Net2Net):**
   - Initialize newly added residual `NodeModule` output projections (or gated residual scales) at zero ($\gamma_{\text{out}} = 0$ / zero-init output weights), or split existing channels via Net2WiderNet-style scaling, guaranteeing $\mathcal{F}_{G'}(s) \equiv \mathcal{F}_G(s)$ immediately at the moment of growth.
4. **Multi-Signal Pruning & Activity Tracking (from SMGrNN + SNIP + Continual Backprop):**
   - Track per-node and per-edge rolling activity norms, gradient-times-activation saliency (SNIP-inspired), and leave-one-out ablation impact; prune persistently dormant/low-contribution nodes and clean up orphan nodes/edges as in SMGrNN.
5. **Validation-Gated Self-Evolution with Rollback (addressing SMGrNN/Autoplastic gaps):**
   - Instead of irreversible local heuristics or a dense supernetwork, maintain an explicit `ArchitectureScore` combining validation loss with parameter, compute, and instability penalties. Clone state/optimizer statistics before proposing a small set of candidate structural mutations, evaluate briefly on validation data, and commit only improvements (rolling back regressions).
6. **Differentiable & Convergence-Aware Adaptive Halting (from PonderNet + TRM/HRM):**
   - Combine a learned **PonderNet-style geometric halting gate** (trained with a KL prior for unbiased expected-compute regularization) with **state-convergence early stopping** ($\|h_{t+1} - h_t\| < \tau_{\text{conv}}$) and a hard CPU safety ceiling $T_{\max} \le 8\text{–}16$.

---

## 6. Identified Research Gaps & Testable Hypotheses for VERA

### 6.1 Identified Research Gaps
1. **Structural Plasticity Inside Shared-Weight Recursive Cores:** Existing structural-plasticity methods (SMGrNN, NEAT, Net2Net, RigL) primarily modify feedforward or non-recursive networks, whereas recursive reasoners (TRM, HRM, Universal Transformers) keep their internal computational graph fixed throughout training.
2. **CPU-Scale Recursive Generalization (`<250k` Params):** TRM and HRM demonstrate strong reasoning at 5M–27M parameters on GPUs, leaving open whether recursive weight-sharing combined with modular graph evolution can yield measurable algorithmic and out-of-distribution (OOD) length generalization gains at $10\text{k}\text{–}100\text{k}$ active parameters on CPU.
3. **Validation-Scored Evolution vs. Blind Local Heuristics:** Local statistics (SMGrNN) lack global regression protection, while supernetwork optimization (Autoplastic NN) incurs maximal-network memory overhead; lightweight proposal-and-rollback scoring (`ArchitectureScore`) remains untested inside tiny recursive graphs.
4. **Interaction Between Adaptive Depth and Evolving Topology:** How learned halting (PonderNet) interacts with a changing internal graph $G_k$—specifically, whether structural growth reduces required recursion steps $T(x)$ or whether halting adapts cleanly after topology mutations—is an open empirical question.

### 6.2 Specific Testable Hypotheses for VERA
All hypotheses below are formulated to be tested directly via controlled multi-seed CPU experiments in VERA (`v0.1.0` $\to$ `v1.0.0`), never assuming literature results hold automatically at `<250k` scale:

- **H1 (Recursive Parameter Efficiency):** At matched parameter budgets ($P \le 100\text{k}$), a shared-weight Recursive Core with $T \in [4, 8]$ steps outperforms a non-recursive parameter-matched MLP/Transformer baseline on multi-step algorithmic benchmarks (Parity/Cumulative, Modular Arithmetic, Sorting, Balanced Parentheses) and OOD variable-length generalization.
- **H2 (Function-Preserving Growth Stability):** Initializing newly inserted `NodeModule` nodes with zero-output / Net2Net-style function-preserving transforms produces significantly lower immediate post-mutation validation loss spikes ($\Delta \mathcal{L}_{\text{val}} \approx 0$) and faster post-growth convergence than random Kaiming/Xavier initialization of new nodes.
- **H3 (Multi-Signal Pruning & Compactness):** Combining activation magnitude, gradient/SNIP-style saliency, and ablation sensitivity to prune redundant nodes/edges reduces active parameters and CPU inference latency by $\ge 20\%$ relative to unpruned growth while preserving or improving validation accuracy.
- **H4 (Validation-Gated Rollback Evolution):** Selecting structural edits via `ArchitectureScore` with rollback outperforms both fixed-topology recursive baselines and unvalidated random/local-only structural mutations in accuracy-per-parameter and accuracy-per-FLOP across multi-seed runs.
- **H5 (Adaptive Halting Efficiency):** Augmenting the evolved recursive core with a PonderNet-style halting gate plus state-convergence early stopping reduces average inference recursion steps $\mathbb{E}[T(x)]$ on easy/short inputs without degrading accuracy on hard or long-horizon OOD inputs compared to fixed-$T_{\max}$ execution.
