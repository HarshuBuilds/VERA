# VERA Mathematical Model Specification

**Project:** Variable-structure Evolving Recursive Architecture (VERA)  
**Target Environment:** CPU-only PyTorch (`float32`, hidden dim $d \in [32, 128]$, active parameters $P_{\text{active}} \in [10\text{k}, 100\text{k}]$, hard cap $P_{\max} = 250\text{k}$)  
**Version Scope:** `v0.0.1` $\to$ `v1.0.0`

---

## 1. Unified Notation & Problem Formulation

VERA solves supervised algorithmic, sequence, tabular, and small-grid symbolic tasks under a single tensor interface.

Let a mini-batch of size $B$ have unified sequence length $L \ge 1$ (for tabular/vector inputs, $L = 1$; for $H \times W$ grids, $L = H \cdot W$ flattened in row-major order with 2D positional encoding). Define:

| Symbol | Shape / Domain | Meaning |
|---|---|---|
| $x$ | $\mathbb{Z}^{B \times L}$ or $\mathbb{R}^{B \times L \times D_{\text{raw}}}$ | Raw discrete token IDs or continuous features |
| $m$ | $\{0, 1\}^{B \times L}$ | Valid-token binary mask ($1$ = valid, $0$ = padding) |
| $d$ | $\mathbb{Z}_{>0},\ d \in [32, 128]$ | Model latent width (hidden dimension) |
| $u$ | $\mathbb{R}^{B \times L \times d}$ | Projected input injection tensor (constant across recursion $t$) |
| $h_t$ | $\mathbb{R}^{B \times L \times d}$ | Latent recursive state at step $t \in \{0, 1, \dots, T_{\max}\}$ |
| $G = (V, E)$ | Directed Acyclic Graph | Modular computational graph inside the recursive core |
| $y, \hat{y}_t$ | $\mathbb{R}^{B \times C}$ or $\mathbb{R}^{B \times L \times C}$ | Ground-truth target and prediction at recursion step $t$ |
| $T(x)$ | $\{T_{\min}, \dots, T_{\max}\}$ | Sample-dependent halting step chosen by the controller |

---

## 2. Component 1: Shared-Weight Recursive Core

### 2.1 Input Encoding & Initial State

An input adapter maps raw inputs to a common latent space of width $d$, adding 1D sinusoidal/learned positional encodings (or 2D grid positional encodings for grid tasks):

$$e_{\text{in}} = \text{InputAdapter}_{\phi}(x) + P_{\text{pos}}(x) \in \mathbb{R}^{B \times L \times d}$$

From $e_{\text{in}}$, we compute both the **persistent input injection** $u$ (anchored to the original input at every recursion step to prevent input forgetting) and the **initial recursive state** $h_0$:

$$u = \text{RMSNorm}\!\left(W_u e_{\text{in}} + b_u\right) \in \mathbb{R}^{B \times L \times d}$$

$$h_0 = \text{Encoder}_{\phi}(e_{\text{in}}) = \text{RMSNorm}\!\left(\phi_{\text{act}}(W_0 e_{\text{in}} + b_0)\right) \in \mathbb{R}^{B \times L \times d}$$

where $\text{RMSNorm}(z) = \frac{z}{\sqrt{\frac{1}{d}\sum_{k=1}^d z_k^2 + \varepsilon}} \odot \gamma$, with $\varepsilon = 10^{-6}$ and learnable scale $\gamma \in \mathbb{R}^d$. RMSNorm avoids mean-subtraction overhead on CPU while bounding state norms.

### 2.2 Recursive Transition

At recursion step $t \in \{0, 1, \dots, T_{\max} - 1\}$, the shared-weight core evaluates the active computational graph $G = (V, E)$ parameterized by $\theta_G$:

$$s_t = \text{RMSNorm}\!\left(h_t + u + e_{\text{step}}(t)\right) \in \mathbb{R}^{B \times L \times d}$$

$$\Delta h_t = \mathcal{F}_G(s_t, m; \theta_G) \in \mathbb{R}^{B \times L \times d}$$

where $e_{\text{step}}(t) \in \mathbb{R}^d$ is a lightweight sinusoidal step embedding (broadcast over $B \times L$) so the shared-weight core remains aware of recursion depth $t$ without needing separate per-step weights, enabling length/depth extrapolation when $T > T_{\text{train}}$.

### 2.3 Residual & Normalization Stability

Unbounded repeated application of $\mathcal{F}_G$ can diverge or collapse. VERA enforces stability via a **gated, damped Pre-Norm residual update**:

$$g_t = \sigma\!\left(W_g [h_t \,;\, u] + b_g\right) \in (0, 1)^{B \times L \times d}$$

$$\tilde{h}_{t+1} = h_t + \alpha_{\text{damp}} \, \big(g_t \odot \Delta h_t\big)$$

$$h_{t+1} = \text{RMSNorm}\!\left(\tilde{h}_{t+1}\right) \odot m_{\text{exp}}$$

where:
- $\sigma(\cdot)$ is the element-wise logistic sigmoid,
- $\alpha_{\text{damp}} \in (0, 1]$ is a scalar residual damping factor (default $\alpha_{\text{damp}} = 0.5$ in `v0.1.0`, or learned clamped in $[0.1, 1.0]$),
- $m_{\text{exp}} \in \{0, 1\}^{B \times L \times 1}$ zeros out padded positions so padding never contaminates sequence mixing or norms.

**Boundedness Guarantee:** Because $h_{t+1}$ passes through $\text{RMSNorm}$, for every valid token position $(b, \ell)$,

$$\|h_{t+1}[b, \ell]\|_2 = \sqrt{d} \cdot \frac{\|\tilde{h}_{t+1}[b, \ell] \odot \gamma\|_2}{\|\tilde{h}_{t+1}[b, \ell]\|_2} \le \sqrt{d}\,\|\gamma\|_\infty,$$

preventing exponential state explosion across arbitrary $T_{\max}$. In addition, weight-norm / spectral clipping can optionally constrain linear operator norms inside $\mathcal{F}_G$ so $\|\Delta h_t\|_2$ remains well-conditioned for fixed-point convergence.

### 2.4 Output Decoder

Given state $h_t$ (at the halting step or for every $t$ under PonderNet training):

- **Token / Grid-cell mode** (`seq2seq`, `grid2grid`):
  $$\hat{y}_t = \text{Decoder}_{\psi}^{\text{tok}}(h_t) = W_{\text{dec}} \, \text{RMSNorm}(h_t) + b_{\text{dec}} \in \mathbb{R}^{B \times L \times C}$$
- **Pooled sequence / Tabular mode** (`seq_cls`, `tabular`):
  Using masked attention pooling (or masked mean+last pooling):
  $$a_t = \text{softmax}_{\ell}\!\left(w_{\text{pool}}^\top h_t + (1 - m)\cdot(-10^9)\right) \in [0, 1]^{B \times L}$$
  $$\bar{h}_t = \sum_{\ell=1}^{L} a_{t,\ell} \, h_{t,\ell} \in \mathbb{R}^{B \times d}, \qquad \hat{y}_t = W_{\text{dec}} \, \text{RMSNorm}(\bar{h}_t) + b_{\text{dec}} \in \mathbb{R}^{B \times C}$$

---

## 3. Component 2: Modular Computational Graph $G = (V, E)$

### 3.1 Graph Structure & Topological Execution

The core function $\mathcal{F}_G$ is represented as a directed acyclic graph (DAG):

$$G = (V \cup \{v_{\text{in}}, v_{\text{out}}\}, E)$$

where:
- $v_{\text{in}}$ is a virtual source node emitting $o_{\text{in}}^{(t)} = s_t \in \mathbb{R}^{B \times L \times d}$,
- $v_{\text{out}}$ is a virtual sink node producing $\Delta h_t = o_{\text{out}}^{(t)}$,
- $V$ is the set of active computational `NodeModule` units with $N_{\min} \le |V| \le N_{\max}$ (typically $4 \le |V| \le 16$),
- Every node $v \in V \cup \{v_{\text{in}}, v_{\text{out}}\}$ has an integer topological rank $\pi(v)$ with $\pi(v_{\text{in}}) = 0 < \pi(v) < \pi(v_{\text{out}})$, and every edge $(u, v) \in E$ satisfies $\pi(u) < \pi(v)$, strictly guaranteeing acyclicity inside a single recursion step.

Each edge $e = (u, v) \in E$ carries a learnable scalar gating weight $w_{uv} \in \mathbb{R}$. For any node $v \in V \cup \{v_{\text{out}}\}$ with incoming edge set $\mathcal{E}_{\text{in}}(v) = \{u : (u, v) \in E\}$, the aggregated input is:

$$\tilde{w}_{uv} = \frac{\exp(w_{uv})}{\sum_{u' \in \mathcal{E}_{\text{in}}(v)} \exp(w_{u'v}) + \varepsilon} \quad \text{(or bounded linear } \tanh(w_{uv}) \text{ when zero-init is active)}$$

To support exact zero-init residual insertion without softmax normalization artifacts, VERA uses **direct signed edge gates** $w_{uv} \in \mathbb{R}$ normalized by active fan-in $\frac{1}{\sqrt{|\mathcal{E}_{\text{in}}(v)|}}$ (with $w_{uv}=0$ allowed explicitly):

$$a_v^{(t)} = \frac{1}{\sqrt{\max(1, |\mathcal{E}_{\text{in}}(v)|)}} \sum_{u \in \mathcal{E}_{\text{in}}(v)} w_{uv} \, o_u^{(t)} \in \mathbb{R}^{B \times L \times d}$$

### 3.2 Lightweight `NodeModule` Primitives

All `NodeModule` variants preserve input/output shape $(B, L, d) \to (B, L, d)$ and maintain low parameter counts ($O(d \cdot r)$ with bottleneck rank $r \in [16, d]$):

1. **`LOW_RANK_FFN`** (default compute-light feature transform):
   $$f_v(a) = W_2 \big(\text{SiLU}(W_1 \, \text{RMSNorm}(a) + b_1)\big) + b_2, \quad W_1 \in \mathbb{R}^{d \times r},\ W_2 \in \mathbb{R}^{r \times d}$$
   Parameters: $2dr + r + d$ (e.g., $d=64, r=32 \implies 4{,}192$ params).
2. **`GLU_MLP`** (gated feature interaction):
   $$f_v(a) = W_{\text{out}} \big(\text{SiLU}(W_{\text{gate}} \hat{a}) \odot (W_{\text{val}} \hat{a})\big), \quad \hat{a} = \text{RMSNorm}(a),\ W_{\text{gate}}, W_{\text{val}} \in \mathbb{R}^{d \times r}$$
3. **`TOKEN_CONV_MIX`** (CPU-fast local sequence mixer, depthwise separable 1D conv + pointwise):
   $$f_v(a) = W_{\text{pw}} \big(\text{SiLU}(\text{DWConv1D}_{k=3}(\text{RMSNorm}(a)))\big)$$
   masked by $m$ so padding tokens do not leak across boundaries. Complexity: $O(B \cdot L \cdot d \cdot (k + d))$ — linear in $L$.
4. **`GLOBAL_CTX_MIX`** (linear-time global sequence context pooling + FiLM modulation):
   $$\bar{a} = \frac{\sum_{\ell=1}^{L} m_\ell \, \hat{a}_\ell}{\sum_{\ell=1}^{L} m_\ell + \varepsilon} \in \mathbb{R}^{B \times 1 \times d}, \qquad f_v(a) = W_{\text{ctx}} \big(\hat{a} \odot \sigma(W_s \bar{a} + b_s)\big)$$
   Enables long-range communication (needed for parity, balanced parentheses, and OOD lengths) in $O(B \cdot L \cdot d)$ time without $O(L^2)$ attention cost.

### 3.3 Activity, Gradient, and Ablation Contribution Metrics

During training/validation, `ContributionTracker` maintains exponential moving averages (EMA with decay $\rho = 0.95$) for each node $v \in V$ and edge $(u, v) \in E$:

1. **Normalized Activation Energy** (detects dead/dormant modules):
   $$A_v = \mathbb{E}_{B, L, t}\!\left[\frac{\|o_v^{(t)} \odot m_{\text{exp}}\|_2}{\sqrt{d}}\right], \qquad S_v = \mathbb{E}_{B, t}\!\left[\text{Var}_{\ell}(o_v^{(t)})\right]$$
2. **First-Order Taylor Gradient Saliency** (measures loss sensitivity to node output):
   $$I_v^{\text{grad}} = \mathbb{E}_{B, L, t}\!\left[\left|\sum_{k=1}^{d} \frac{\partial \mathcal{L}}{\partial o_{v, k}^{(t)}} \, o_{v, k}^{(t)}\right|\right], \qquad I_{uv}^{\text{grad}} = \mathbb{E}\!\left[\left|\frac{\partial \mathcal{L}}{\partial w_{uv}} \, w_{uv}\right|\right]$$
3. **Validation Ablation Delta** (causal necessity on a validation subset $\mathcal{D}_{\text{probe}}$):
   $$\Delta \mathcal{L}_{\text{ablate}}(v) = \mathcal{L}_{\text{val}}(G \setminus \{v\}; \mathcal{D}_{\text{probe}}) - \mathcal{L}_{\text{val}}(G; \mathcal{D}_{\text{probe}})$$
   where $G \setminus \{v\}$ masks $o_v^{(t)} \equiv 0$ (no weight copy required).
4. **Composite Multi-Signal Node Utility Score**:
   Using min-max normalization $\hat{z}_v = \frac{z_v - \min_u z_u}{\max_u z_u - \min_u z_u + \varepsilon}$ over $V$:
   $$U(v) = \beta_1 \hat{A}_v + \beta_2 \hat{I}_v^{\text{grad}} + \beta_3 \max\!\big(0, \widehat{\Delta \mathcal{L}}_{\text{ablate}}(v)\big) + \beta_4 \hat{W}_{\text{out}}(v)$$
   where $W_{\text{out}}(v) = \sum_{w : (v, w) \in E} |w_{vw}|$ and default weights $(\beta_1, \beta_2, \beta_3, \beta_4) = (0.15, 0.35, 0.35, 0.15)$.

### 3.4 Function-Preserving Growth

When expanding capacity, VERA guarantees exact (or $\varepsilon$-bounded) functional preservation before further training:

1. **Zero-Init Residual Node Insertion (`ADD_NODE`)**:
   - Choose a target source $u \in V \cup \{v_{\text{in}}\}$ and sink $w \in V \cup \{v_{\text{out}}\}$ with $\pi(u) < \pi(w)$ (e.g., node with highest gradient residual norm $\|\nabla_{a_w} \mathcal{L}\|_2$).
   - Insert new node $v_{\text{new}}$ with topological rank $\pi(v_{\text{new}})$ placed between $\pi(u)$ and $\pi(w)$ (renumbering $\pi$ sparsely in steps of $10$ or inserting at midpoint).
   - Set incoming edge weight $w_{u, v_{\text{new}}} = 1.0$, internal input weights $\theta_{v_{\text{new}}}^{\text{in}}$ via Kaiming/Xavier initialization, **output projection** $W_{\text{out}}^{(v_{\text{new}})} = 0$, $b_{\text{out}}^{(v_{\text{new}})} = 0$, and outgoing edge weight $w_{v_{\text{new}}, w} = 1.0$ (or vice versa: non-zero internal output weights and $w_{v_{\text{new}}, w} = 0$, though zeroing $W_{\text{out}}^{(v_{\text{new}})}$ keeps $w_{v_{\text{new}}, w}$ non-zero so gradients flow immediately into $W_{\text{out}}^{(v_{\text{new}})}$ on the very first backward pass!).
   - **Exactness Proof:** Since $o_{v_{\text{new}}}^{(t)} = 0$ for all inputs and steps $t$, node $w$ receives identical summed input $a_w^{(t)}$ up to the fan-in scaling factor $\frac{1}{\sqrt{|\mathcal{E}_{\text{in}}(w)|}}$. To preserve exact equality including the $\frac{1}{\sqrt{|\mathcal{E}_{\text{in}}(w)|}}$ factor, scale existing incoming weights of $w$ by $\sqrt{\frac{|\mathcal{E}_{\text{in}}(w)|_{\text{new}}}{|\mathcal{E}_{\text{in}}(w)|_{\text{old}}}}$ when adding the edge $(v_{\text{new}}, w)$. Then:
     $$\mathcal{F}_{G'}(s_t, m) \equiv \mathcal{F}_G(s_t, m) \quad \forall s_t, \qquad \|\mathcal{F}_{G'}(s_t) - \mathcal{F}_G(s_t)\|_\infty = 0.$$
   - Note: For `GLOBAL_CTX_MIX` / `GLU_MLP`, zeroing $W_{\text{out}}^{(v_{\text{new}})}$ similarly guarantees $o_{v_{\text{new}}}^{(t)} \equiv 0$.

2. **Net2Net-Style Width Expansion (`WIDEN_NODE`)**:
   - Given a `LOW_RANK_FFN` or `GLU_MLP` node $v$ with bottleneck rank $r < r_{\max}$, expand $r \to r' = \min(r + \Delta r, r_{\max})$:
   - Select $\Delta r$ existing bottleneck indices $\{j_1, \dots, j_{\Delta r}\}$ with probability proportional to weight norm $\|W_{1,:,j}\|_2 \|W_{2,j,:}\|_2$.
   - Let $c_j$ be the total replication count of index $j$ (original + copies). Set:
     $$W_1'[:, j'] = W_1[:, j], \quad b_1'[j'] = b_1[j], \quad W_2'[j', :] = \frac{1}{c_j} W_2[j, :]$$
   - Then $\sum_{j' \mapsto j} W_2'[j', :] \, \phi(W_1'[:, j']^\top \hat{a} + b_1'[j']) = c_j \cdot \frac{1}{c_j} W_2[j, :] \, \phi(W_1[:, j]^\top \hat{a} + b_1[j])$, preserving the exact node output $f_v(\hat{a})$. Add tiny symmetry-breaking noise $\eta \sim \mathcal{N}(0, 10^{-5})$ only after verifying exact preservation in tests (or keep $\eta=0$ during unit test and rely on dropout/data noise or $\eta=10^{-5}$ in evolution).

### 3.5 Multi-Signal Pruning

A node $v \in V$ is eligible for pruning (`PRUNE_NODE`) if and only if ALL safety conditions hold:
1. $|V| > N_{\min}$,
2. $\text{age}(v) \ge \tau_{\text{grace}}$ (default $\tau_{\text{grace}} = 2$ evolution cycles, preventing premature pruning of newly grown zero-init nodes),
3. Removing $v$ and its incident edges preserves at least one directed path from $v_{\text{in}}$ to $v_{\text{out}}$,
4. At least one redundancy condition triggers:
   - $U(v) < \theta_{\text{prune}}$ (low multi-signal utility), OR
   - $A_v < \theta_{\text{dormant}}$ and $I_v^{\text{grad}} < \theta_{\text{grad}}$, OR
   - $\Delta \mathcal{L}_{\text{ablate}}(v) \le \epsilon_{\text{ablate}}$ (removable without validation degradation).

An edge $e = (u, v) \in E$ is eligible for pruning (`PRUNE_EDGE`) if $|w_{uv}| < \theta_w$ and $I_{uv}^{\text{grad}} < \theta_{g,\text{edge}}$, provided $|\mathcal{E}_{\text{in}}(v)| > 1$ and $|\mathcal{E}_{\text{out}}(u)| > 1$ (and path $v_{\text{in}} \leadsto v_{\text{out}}$ remains intact). When removing $(u, v)$, rescale remaining incoming weights of $v$ by $\sqrt{\frac{|\mathcal{E}_{\text{in}}(v)|_{\text{new}}}{|\mathcal{E}_{\text{in}}(v)|_{\text{old}}}}$ to minimize distribution shift.

### 3.6 Connection Adaptation / Rewiring

Rewiring (`ADD_EDGE`, `REWIRE_EDGE`) adapts internal pathways without changing node count:
- **`ADD_EDGE(u, v)`**: Select candidate pair $(u, v)$ with $\pi(u) < \pi(v)$ and $(u, v) \notin E$ maximizing gradient-activation alignment $|\langle \nabla_{a_v} \mathcal{L},\, o_u \rangle|$. Initialize $w_{uv} = 0$ and rescale existing incoming weights of $v$ by $\sqrt{\frac{|\mathcal{E}_{\text{in}}(v)| + 1}{|\mathcal{E}_{\text{in}}(v)|}}$ so the forward pass is unchanged at insertion time.
- **`REWIRE_EDGE`**: Combine removing the lowest-saliency non-bridge edge $(u_{\text{weak}}, v)$ with adding the highest-alignment missing edge $(u_{\text{strong}}, v)$ ($\pi(u_{\text{strong}}) < \pi(v)$).

---

## 4. Component 3: Self-Evolution Controller

### 4.1 Triggers & Mutation Space

The Self-Evolution Controller runs at evolution checkpoints (every $K_{\text{evo}}$ training steps/epochs, or early when validation loss plateaus $\frac{\mathcal{L}_{\text{val}}^{(e-P)} - \mathcal{L}_{\text{val}}^{(e)}}{\mathcal{L}_{\text{val}}^{(e-P)} + \varepsilon} < \delta_{\text{plateau}}$ for $P$ epochs).

Allowed mutation operators:
$$\mathcal{M} = \{\texttt{ADD\_NODE},\ \texttt{WIDEN\_NODE},\ \texttt{PRUNE\_NODE},\ \texttt{ADD\_EDGE},\ \texttt{PRUNE\_EDGE},\ \texttt{REWIRE\_EDGE}\}$$
subject to hard resource bounds: $|V| \in [N_{\min}, N_{\max}]$, $P_{\text{active}}(G, \theta) \le P_{\max}$ (`max_params = 250_000`), and per-operator cooldown timers after rollback.

### 4.2 Architecture Scoring Objective

Every candidate topology $(G, \theta)$ is scored on the validation set $\mathcal{D}_{\text{val}}$:

$$\text{ArchitectureScore}(G, \theta) = \mathcal{L}_{\text{val}}(G, \theta) + \lambda \, \text{ParameterCost}(G, \theta) + \mu \, \text{ComputeCost}(G, \theta) + \nu \, \text{InstabilityPenalty}(G, \theta)$$

with normalized penalty terms:

1. **Parameter Cost:**
   $$\text{ParameterCost}(G, \theta) = \frac{P_{\text{active}}(G, \theta)}{P_{\text{budget}}}$$
   where $P_{\text{budget}} = P_{\max}$ (e.g., $100\text{k}$ for `cpu_small`, $250\text{k}$ for `cpu_medium`).
2. **Compute Cost:**
   $$\text{ComputeCost}(G, \theta) = \frac{\text{FLOPs}_{\text{step}}(G) \cdot \mathbb{E}_{x \sim \mathcal{D}_{\text{val}}}[T(x)]}{C_{\text{budget}}}$$
   where $\text{FLOPs}_{\text{step}}(G)$ is the analytical MAC/FLOP estimate per recursion step of active nodes in $G$, and $C_{\text{budget}}$ is the reference budget (e.g., $T_{\max} \cdot \text{FLOPs}_{\text{ref}}$).
3. **Instability Penalty:**
   $$\text{InstabilityPenalty}(G, \theta) = \gamma_1 \max\!\left(0,\, \max_t \frac{\|h_{t+1} - h_t\|_2}{\|h_t\|_2 + \varepsilon} - \tau_{\text{div}}\right) + \gamma_2 \max\!\left(0,\, \|\nabla_\theta \mathcal{L}\|_2 - \tau_{\text{grad}}\right) + \gamma_3 \mathbb{I}[\text{non-finite}]$$
   with $\gamma_3 = 10^6$ so any NaN/Inf candidate is strictly rejected.

### 4.3 Candidate Trial, Acceptance, & Rollback

At evolution step $k$:
1. Snapshot current baseline: $\mathcal{S}_{\text{base}} = \big(G_{\text{base}},\, \theta_{\text{base}},\, \text{Opt}_{\text{base}},\, \text{score}_{\text{base}}\big)$.
2. Propose $M_{\text{cand}}$ admissible structural mutations $\{m_1, \dots, m_{M_{\text{cand}}}\}$ (e.g. $M_{\text{cand}} = 3$: one growth/widen, one rewire, one prune when $|V| > N_{\min}$).
3. For each candidate $m_j$:
   - Clone $(G_{\text{base}}, \theta_{\text{base}}, \text{Opt}_{\text{base}})$ in memory (fast for $<250\text{k}$ float32 params $\approx 1\text{ MB}$!).
   - Apply structural edit $m_j$ (updating optimizer state cleanly).
   - Run $E_{\text{trial}}$ short fine-tuning steps (e.g., $30\text{--}50$ mini-batches on CPU) and compute $\text{score}_j = \text{ArchitectureScore}(G_j, \theta_j')$.
4. Let $j^* = \arg\min_j \text{score}_j$.
   - **Accept** if $\text{score}_{j^*} \le \text{score}_{\text{base}} - \delta_{\text{accept}}$ (or $\text{score}_{j^*} \le \text{score}_{\text{base}} + \epsilon_{\text{simplify}}$ when $P_{\text{active}}(G_{j^*}) < P_{\text{active}}(G_{\text{base}})$ and $\mathcal{L}_{\text{val}}$ does not regress by more than $\epsilon_{\text{loss}}$).
   - **Rollback** otherwise: restore $\mathcal{S}_{\text{base}}$ verbatim, log rejection reason, and increment operator cooldown.

### 4.4 Optimizer-State Preservation Rules

Standard PyTorch optimizers key state by tensor object identity, which breaks if modules are rebuilt or resized. VERA indexes optimizer state (`AdamW` first moment $m_p$, second moment $v_p$, and step $s_p$) by stable `(node_id, param_name)`:

| Structural Event | Parameter Handling | Optimizer State Rule (`m_p`, `v_p`, `step`) |
|---|---|---|
| **Retained node/param** | Weights unchanged | Preserve exact $(m_p, v_p, s_p)$ |
| **New node (`ADD_NODE`)** | Zero-init $W_{\text{out}}$, Xavier $W_{\text{in}}$ | Initialize $m_p = 0,\ v_p = 0,\ s_p = 0$ |
| **Widened node (`WIDEN_NODE`)** | Replicate $W_1[:, j]$, scale $W_2[j, :] / c_j$ | Copy $m_1[:, j], v_1[:, j]$; set $m_2[j', :] = m_2[j, :]/c_j$, $v_2[j', :] = v_2[j, :]/c_j^2$ |
| **Pruned node/edge** | Remove parameter tensors | Evict $(m_p, v_p, s_p)$ from optimizer state dict |
| **Edge weight rescale** | $w_{uv} \leftarrow \kappa \, w_{uv}$ | Scale $m_{uv} \leftarrow \kappa \, m_{uv}$, $v_{uv} \leftarrow \kappa^2 \, v_{uv}$ |

Scaling $v_p$ by $c_j^{-2}$ keeps the AdamW adaptive step ratio $\frac{m_p}{\sqrt{v_p} + \epsilon}$ invariant after Net2Wider replication.

---

## 5. Component 4: Adaptive Computation Controller

### 5.1 Halting Signals

At each recursion step $t \in \{1, \dots, T_{\max}\}$, the controller evaluates three signals per sample $b \in \{1, \dots, B\}$:

1. **State-Convergence Residual:**
   $$r_t^{(b)} = \frac{\big\|(h_t^{(b)} - h_{t-1}^{(b)}) \odot m_{\text{exp}}^{(b)}\big\|_2}{\big\|h_{t-1}^{(b)} \odot m_{\text{exp}}^{(b)}\big\|_2 + \varepsilon}$$
   Converged when $r_t^{(b)} < \epsilon_{\text{state}}$ for $k_{\text{patience}}$ consecutive steps.

2. **Output-Stability Divergence:**
   - Classification: $d_{\text{out}, t}^{(b)} = D_{\text{KL}}\!\left(\text{softmax}(\hat{y}_t^{(b)}) \,\big\|\, \text{softmax}(\hat{y}_{t-1}^{(b)})\right) < \epsilon_{\text{out}}$ (averaged over valid positions for `seq2seq`).
   - Regression: $d_{\text{out}, t}^{(b)} = \big\|\hat{y}_t^{(b)} - \hat{y}_{t-1}^{(b)}\big\|_2 < \epsilon_{\text{out}}$.

3. **Learned Halting Gate (PonderNet / Confidence Mode):**
   A lightweight halting head computes step-wise halting probability $\lambda_t^{(b)} \in (0, 1)$:
   $$\bar{h}_t^{(b)} = \text{MaskedMean}(h_t^{(b)}, m^{(b)}) \in \mathbb{R}^d, \qquad \lambda_t^{(b)} = \sigma\!\left(w_{\text{halt}}^\top \big[\bar{h}_t^{(b)} \,;\, r_t^{(b)}\big] + b_{\text{halt}}\right)$$

### 5.2 PonderNet Training Objective

Under `HaltingMode.PONDER`, the conditional halting probabilities $\lambda_1, \dots, \lambda_{T_{\max}}$ define an unrolled Markov stopping distribution over steps $t \in \{1, \dots, T_{\max}\}$:

$$p_t^{(b)} = \lambda_t^{(b)} \prod_{j=1}^{t-1} \big(1 - \lambda_j^{(b)}\big) \quad (1 \le t < T_{\max}), \qquad p_{T_{\max}}^{(b)} = \prod_{j=1}^{T_{\max}-1} \big(1 - \lambda_j^{(b)}\big)$$

so $\sum_{t=1}^{T_{\max}} p_t^{(b)} = 1$ identically. Training minimizes the expected task loss plus a KL regularization toward a truncated geometric prior $p_G(\lambda_{\text{prior}})$:

$$\mathcal{L}_{\text{ponder}} = \frac{1}{B} \sum_{b=1}^{B} \left[ \sum_{t=1}^{T_{\max}} p_t^{(b)} \, \mathcal{L}_{\text{task}}\!\big(\hat{y}_t^{(b)}, y^{(b)}\big) + \beta_{\text{ponder}} \, D_{\text{KL}}\!\big(p_{1:T_{\max}}^{(b)} \,\|\, p_G(\lambda_{\text{prior}})\big) \right]$$

where $p_G(t \mid \lambda_{\text{prior}}) \propto \lambda_{\text{prior}}(1 - \lambda_{\text{prior}})^{t-1}$ normalized over $\{1, \dots, T_{\max}\}$.

### 5.3 Inference-Time Halting Policies & Hard Cap

During inference/evaluation, for each sample $b$, execution stops at the earliest step $t \in [T_{\min}, T_{\max}]$ satisfying the configured policy:

- **`FIXED`**: Run exactly $t = T_{\max}$ steps (baseline / ablation mode).
- **`CONVERGENCE`**: Stop when $r_t^{(b)} < \epsilon_{\text{state}}$ and $d_{\text{out}, t}^{(b)} < \epsilon_{\text{out}}$ for $k_{\text{patience}}$ consecutive steps.
- **`PONDER`**: Stop when cumulative stopping CDF $F_t^{(b)} = \sum_{j=1}^t p_j^{(b)} \ge 1 - \delta_{\text{cdf}}$ (deterministic threshold mode, default $\delta_{\text{cdf}} = 0.1$) or sample $T^{(b)} \sim p_{1:T_{\max}}^{(b)}$, or when $\lambda_t^{(b)} \ge \tau_{\text{conf}}$.
- **`HYBRID`** (default in `v0.4.0+`): Stop if $t \ge T_{\min}$ and **either** (`PONDER` threshold triggers) **or** (`CONVERGENCE` holds for $k_{\text{patience}}$ steps), subject to the hard ceiling:
  $$T(x^{(b)}) \le T_{\max}$$

**Batch Execution on CPU:** During inference with active early exit on a mini-batch, active sample indices $\mathcal{I}_t = \{b : \text{not halted at } < t\}$ are sliced dynamically (`h_active = h_t[active_idx]`) so halted samples consume zero FLOPs on steps $> T(x^{(b)})$.

---

## 6. Summary of Hyperparameter Symbols & CPU Ranges

| Parameter | Symbol | `cpu_small` | `cpu_medium` | Hard Cap |
|---|---|---|---|---|
| Hidden width | $d$ | $48$ | $96$ | $128$ |
| Active node count | $\|V\|$ | $4\text{--}10$ | $6\text{--}16$ | $16$ |
| Active parameters | $P_{\text{active}}$ | $15\text{k--}60\text{k}$ | $40\text{k--}150\text{k}$ | $250\text{k}$ |
| Recursion bounds | $[T_{\min}, T_{\max}]$ | $[2, 6]$ | $[2, 8]$ | $8$ train / $24$ OOD eval |
| Residual damping | $\alpha_{\text{damp}}$ | $0.5$ | $0.5$ | $(0, 1]$ |
| Ponder prior & weight | $(\lambda_{\text{prior}}, \beta_{\text{ponder}})$ | $(0.30, 0.01)$ | $(0.25, 0.01)$ | — |
| Score weights | $(\lambda, \mu, \nu)$ | $(0.02, 0.02, 0.10)$ | $(0.02, 0.02, 0.10)$ | — |
