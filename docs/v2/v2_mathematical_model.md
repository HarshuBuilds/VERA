# VERA V2 Mathematical Model

This specification gives the exact formal equations implemented in **VERA V2** (through `v2.0.5`, branch `v2`). Every symbol, normalization factor, clamp, and default constant matches the source code cited in each section.

---

## 1. Directional & Causal Sequence Primitives (`src/vera/models/causal.py`)

Let the masked, optionally context-conditioned input sequence be:
$$
\tilde{h} = (h + g_{\text{ctx}}) \odot m, \qquad h \in \mathbb{R}^{B \times L \times d},\; m \in \{0, 1\}^{B \times L \times 1}.
$$

### 1.1 Associative Gated Prefix Scan (`associative_gated_scan`)

For `causal_gated`, define value and forget-gate projections:
$$
\tilde{x}_\ell = W_{\text{val}} \tilde{h}_\ell + b_{\text{val}}, \qquad f_\ell = \sigma(W_{\text{gate}} \tilde{h}_\ell + b_{\text{gate}}) \in (0, 1)^r, \qquad u_\ell = (1 - f_\ell) \odot \tilde{x}_\ell.
$$

The diagonal recurrence computes, for $\ell = 0, \dots, L-1$ with $s_{-1} = s_0$ (or $0$):
$$
s_\ell = f_\ell \odot s_{\ell-1} + (1 - f_\ell) \odot \tilde{x}_\ell.
$$

To eliminate Python loops over $L$, each position is lifted to an affine transition pair $(a_\ell, b_\ell)$ with mask identity semantics:
$$
a_\ell = \begin{cases} f_\ell & m_\ell = 1 \\ \mathbf{1} & m_\ell = 0 \end{cases}, \qquad
b_\ell = \begin{cases} u_\ell & m_\ell = 1 \\ \mathbf{0} & m_\ell = 0 \end{cases}.
$$

The associative operator $\bullet$ composes two transitions:
$$
(a_2, b_2) \bullet (a_1, b_1) = (a_2 \odot a_1,\; a_2 \odot b_1 + b_2).
$$

Running $\lceil \log_2 L \rceil$ Hillis–Steele prefix-doubling steps with offsets $\delta = 1, 2, 4, \dots < L$:
$$
(a_\ell, b_\ell) \leftarrow (a_\ell, b_\ell) \bullet (a_{\ell-\delta}, b_{\ell-\delta}) \quad (\ell \ge \delta),
$$
yields the exact cumulative state and final valid carry state:
$$
s_\ell = a_\ell \odot s_0 + b_\ell, \qquad h_{\text{final}} = s_{L-1}, \qquad y_\ell^{\text{seq}} = m_\ell \odot \bigl(W_{\text{out}} s_\ell + b_{\text{out}}\bigr).
$$
Output states at padded positions are masked to zero ($s_\ell \leftarrow m_\ell s_\ell$) *after* reading $h_{\text{final}} = s_{L-1}$ so the last valid state is preserved across trailing padding.

### 1.2 Causal Dilated Depthwise Convolution (`causal_conv_scan`)

Two strictly left-padded depthwise 1D convolutions ($k=3$, groups $= d$) precede the associative scan:
$$
c^{(1)} = m \odot \operatorname{SiLU}\!\bigl(\operatorname{DWConv}_{k=3, \text{dil}=1}(\operatorname{Pad}_{(2,0)}(\tilde{h}^\top))\bigr),
$$
$$
c^{(2)} = m \odot \operatorname{DWConv}_{k=3, \text{dil}=2}(\operatorname{Pad}_{(4,0)}(c^{(1)})),
$$
$$
z = m \odot \bigl(\tilde{h} + (c^{(2)})^\top\bigr).
$$
For `direction == "backward"`, $\tilde{h}$ and $m$ are reversed along the sequence axis before the stack and flipped back after adding the residual. The scan then operates on $\tilde{x} = W_{\text{val}} z$, $f = \sigma(W_{\text{gate}} z)$, producing output:
$$
y^{\text{seq}} = m \odot \bigl(W_{\text{out}} \operatorname{SiLU}(s) + b_{\text{out}}\bigr).
$$

### 1.3 Bidirectional Scan (`causal_bidir`)

Rank $r$ is partitioned into $r_{\text{fwd}} = \max(1, \lfloor r/2 \rfloor)$ and $r_{\text{bwd}} = \max(1, r - r_{\text{fwd}})$ with independent projections $(W_{\text{val}}^{\text{fwd}}, W_{\text{gate}}^{\text{fwd}})$ and $(W_{\text{val}}^{\text{bwd}}, W_{\text{gate}}^{\text{bwd}})$ and carry slices $s_0 = [s_0^{\text{fwd}} ; s_0^{\text{bwd}}]$:
$$
(s^{\text{fwd}}, h_{\text{final}}^{\text{fwd}}) = \operatorname{Scan}\!\bigl(\sigma(W_{\text{gate}}^{\text{fwd}}\tilde{h}),\; W_{\text{val}}^{\text{fwd}}\tilde{h},\; s_0^{\text{fwd}},\; m\bigr),
$$
$$
(s^{\text{bwd}}_{\text{rev}}, h_{\text{final}}^{\text{bwd}}) = \operatorname{Scan}\!\bigl(\operatorname{flip}(\sigma(W_{\text{gate}}^{\text{bwd}}\tilde{h})),\; \operatorname{flip}(W_{\text{val}}^{\text{bwd}}\tilde{h}),\; s_0^{\text{bwd}},\; \operatorname{flip}(m)\bigr), \quad s^{\text{bwd}} = \operatorname{flip}(s^{\text{bwd}}_{\text{rev}}).
$$
The concatenated states project back to hidden dimension $d$:
$$
s = [s^{\text{fwd}} ; s^{\text{bwd}}], \qquad h_{\text{final}} = [h_{\text{final}}^{\text{fwd}} ; h_{\text{final}}^{\text{bwd}}], \qquad y^{\text{seq}} = m \odot (W_{\text{out}} s + b_{\text{out}}).
$$
For single-projection mechanisms (`causal_gated`, `causal_gru`, `causal_conv_scan`) invoked with `direction == "bidirectional"`, forward and backward scans are averaged: $s = \tfrac{1}{2}(s^{\text{fwd}} + s^{\text{bwd}})$, $h_{\text{final}} = \tfrac{1}{2}(h_{\text{final}}^{\text{fwd}} + h_{\text{final}}^{\text{bwd}})$.

---

## 2. Decoupled Step-Gate Residual Update (`src/vera/models/core.py`)

Given current state $h_t \in \mathbb{R}^{B \times L \times d}$, persistent encoder injection $u$, and sinusoidal step embedding $e_t \in \mathbb{R}^{1 \times 1 \times d}$:

- **Decoupled mode (`decouple_step_embed=True`, V2 default):**
  $$
  s_t^{\text{base}} = \operatorname{RMSNorm}_{\text{step}}(h_t + u),
  $$
  $$
  g_t^{\text{step}} = \sigma\!\bigl(W_s [h_t ; e_t] + b_s\bigr) \quad (b_s \text{ initialized to } 0),
  $$
  $$
  s_t = s_t^{\text{base}} + g_t^{\text{step}} \odot (P_s e_t) \quad \bigl(P_s \sim \mathcal{N}(0, (0.1/\sqrt{d})^2),\text{ no bias}\bigr).
  $$
- **Legacy coupled mode (`decouple_step_embed=False`):**
  $$
  s_t = \operatorname{RMSNorm}_{\text{step}}(h_t + u + e_t).
  $$

The computational graph $G = (V, E)$ aggregates each node's incoming edges $\mathcal{N}_{\text{in}}(v)$ with variance-preserving $1/\sqrt{k}$ scaling:
$$
a_v = \frac{1}{\sqrt{|\mathcal{N}_{\text{in}}(v)|}} \sum_{u \in \mathcal{N}_{\text{in}}(v)} w_{u \to v}\, o_u, \qquad \Delta h_t = G(s_t, m).
$$

The damped gated residual update produces the next state and intrinsic state delta:
$$
g_t = \sigma\!\bigl(W_g [h_t ; u] + b_g\bigr), \qquad \tilde{h}_{t+1} = h_t + \alpha_{\text{damp}}\, (g_t \odot \Delta h_t),
$$
$$
h_{t+1} = m \odot \operatorname{RMSNorm}_{\text{out}}(\tilde{h}_{t+1}), \qquad \delta_t^{\text{int}} = h_{t+1} - h_t.
$$

Relative state residual (used in both convergence halting and `PonderHaltingHead` conditioning):
$$
r_t(b) = \frac{\|\,m_b \odot \delta_{t,b}^{\text{int}}\,\|_2}{\|\,m_b \odot h_{t,b}\,\|_2 + \epsilon}, \qquad \epsilon = 10^{-6}.
$$

---

## 3. Multi-Signal Structural Utility $U(v)$ (`src/vera/evolution/metrics.py`)

For each active node $v \in V$, `ContributionTracker` maintains EMA statistics ($\rho = 0.95$ default):
- **Activation energy:** $E(v) = \operatorname{EMA}\!\left(\frac{1}{|M|} \sum_{b,\ell} m_{b,\ell} \frac{\|o_{v,b,\ell}\|_2}{\sqrt{d}}\right)$
- **Activation variance:** $V_{\text{act}}(v) = \operatorname{EMA}\!\bigl(\operatorname{Var}_{b,\ell}(m \odot o_v)\bigr)$
- **Cross-step variance:** $V_{\text{step}}(v) = \operatorname{EMA}\!\bigl(\operatorname{Var}_{t}(o_v^{(t)})\bigr)$ (when unrolled $>1$ step)
- **First-order Taylor gradient saliency:** $S_{\text{grad}}(v) = \operatorname{EMA}\!\left(\frac{1}{|M|} \sum_{b,\ell} m_{b,\ell} \left|\langle \frac{\partial \mathcal{L}}{\partial o_{v,b,\ell}}, o_{v,b,\ell} \rangle\right|\right)$
- **Outgoing edge weight & flow:** $W_{\text{out}}(v) = \sum_{(v,w)\in E} |w_{v\to w}|$, $\; F(v) = \sum_{(v,w)\in E} \operatorname{EMA}(|w_{v\to w}| \cdot E(v))$
- **Causal validation ablation delta:** $\Delta_{\text{abl}}(v) = \max\!\bigl(0,\; \mathcal{L}_{\text{val}}(G \setminus \{v\}) - \mathcal{L}_{\text{val}}(G)\bigr)$

Each signal is min–max normalized across active nodes $V$ with $\epsilon = 10^{-8}$:
$$
\widehat{q}(v) = \frac{q(v) - \min_{u\in V} q(u)}{\max_{u\in V} q(u) - \min_{u\in V} q(u) + \epsilon}.
$$

Energy is variance-modulated when any node exhibits variance $> 10^{-8}$ so constant high-magnitude outputs are penalized:
$$
\widehat{E}_{\text{eff}}(v) = \widehat{E}(v)\cdot \bigl(0.25 + 0.75\,\widehat{V}_{\text{act}}(v)\bigr).
$$

Instantaneous utility combines base weights $(\beta_{\text{act}}, \beta_{\text{grad}}, \beta_{\text{abl}}, \beta_{\text{out}}) = (0.15, 0.35, 0.35, 0.15)$ and extra V2 weights $(w_{\text{var}}, w_{\text{step}}, w_{\text{flow}}) = (0.15, 0.10, 0.10)$ (including variance terms only when active):
$$
U_{\text{inst}}(v) = \frac{\beta_{\text{act}} \widehat{E}_{\text{eff}}(v) + \beta_{\text{grad}} \widehat{S}_{\text{grad}}(v) + \beta_{\text{abl}} \widehat{\Delta}_{\text{abl}}(v) + \beta_{\text{out}} \widehat{W}_{\text{out}}(v) + w_{\text{var}}\mathbf{1}_V \widehat{V}_{\text{act}}(v) + w_{\text{step}}\mathbf{1}_S \widehat{V}_{\text{step}}(v) + w_{\text{flow}} \widehat{F}(v)}{\beta_{\text{act}} + \beta_{\text{grad}} + \beta_{\text{abl}} + \beta_{\text{out}} + w_{\text{var}}\mathbf{1}_V + w_{\text{step}}\mathbf{1}_S + w_{\text{flow}}}.
$$
If variance/gradient/ablation signals exist globally yet node $v$ has none above $10^{-7}$, $U_{\text{inst}}(v) \leftarrow 0.25\,U_{\text{inst}}(v)$.

Historical smoothing ($w_{\text{hist}} = 0.15$) and relative parameter-cost adjustment ($\alpha_{\text{cost}} = 0.10$):
$$
U_{\text{hist}}^{(k)}(v) = \operatorname{EMA}\bigl(U_{\text{hist}}^{(k-1)}(v),\; U_{\text{inst}}(v)\bigr),
$$
$$
U(v) = (1 - w_{\text{hist}})\,U_{\text{inst}}(v) + w_{\text{hist}}\,U_{\text{hist}}^{(k)}(v) \quad (k > 0),
$$
$$
U_{\text{cost}}(v) = \frac{U(v)}{1 + \alpha_{\text{cost}} \cdot \max\!\left(0,\; \frac{\text{params}(v)}{\bar{p}} - 1\right)}, \qquad \bar{p} = \frac{1}{|V|}\sum_{u \in V} \max(1, \text{params}(u)).
$$

Candidate missing-edge alignment score (`compute_edge_alignments`):
$$
A(u, v) = \mathbb{E}\!\left[\left|\left\langle \frac{\partial \mathcal{L}}{\partial a_v},\; o_u \right\rangle\right|\right].
$$

---

## 4. Token-Normalized `ArchitectureScore` (`src/vera/evolution/controller.py`)

For a candidate graph/weight state $(G, \theta)$ evaluated on $N_{\text{tok}} = \max(1, \text{batch\_tokens})$ tokens with mean recursion steps $\bar{T}$:
$$
\operatorname{ParamCost} = \frac{P_{\text{active}}}{P_{\text{target}}}, \qquad
B_{\text{eff}} = \begin{cases} B_{\text{per-tok}} \cdot N_{\text{tok}} & \text{if } B_{\text{per-tok}} = 2 P_{\text{target}} T_{\max} \text{ (default)} \\ B_{\text{fixed}} & \text{otherwise} \end{cases},
$$
$$
\operatorname{ComputeCost} = \frac{\operatorname{StepFLOPs}(G, N_{\text{tok}}) \cdot \bar{T}}{\max(1, B_{\text{eff}})}.
$$

Instability penalty (returning $10^6$ penalty and $\infty$ total score on any NaN/Inf):
$$
\operatorname{Instability} = \max(0, \max_t r_t - \tau_{\text{div}}) + \max(0, \|g\|_2 - \tau_{\text{grad}}),
$$
with defaults $\tau_{\text{div}} = 2.5$, $\tau_{\text{grad}} = 5.0$.

Total objective (minimized):
$$
\operatorname{ArchitectureScore}(G, \theta) = \mathcal{L}_{\text{val}} + \lambda_P \operatorname{ParamCost} + \mu_C \operatorname{ComputeCost} + \nu_I \operatorname{Instability},
$$
with defaults $\lambda_P = 0.02$, $\mu_C = 0.02$, $\nu_I = 0.10$.

---

## 5. Function-Preserving Plasticity & AdamW Moment Scaling

### 5.1 Fan-In Edge Rescaling (`src/vera/evolution/plasticity.py`)

Whenever a destination node's in-degree changes from $k_{\text{old}} > 0$ to $k_{\text{new}} > 0$ (`add_node_zero_init`, `add_edge_zero_init`, `prune_node`, `prune_edge`, `rewire_edge`), all surviving incoming edges of that destination are rescaled by:
$$
\kappa = \sqrt{\frac{k_{\text{new}}}{k_{\text{old}}}}, \qquad w_{u \to v}' = \kappa\, w_{u \to v},
$$
keeping the $1/\sqrt{k}$-normalized aggregation invariant. Corresponding AdamW moments are scaled consistently:
$$
m' = \kappa\, m, \qquad v' = \kappa^2\, v.
$$

### 5.2 Net2Wider Expansion & $c_j^{-2}$ AdamW Scaling (`graph.py`, `causal.py`, `controller.py`)

For bottleneck unit $j \in \{0, \dots, r_{\text{old}} - 1\}$, compute saliency $s_j = \left(\sum_{W_{\text{in}}} \|W_{\text{in}}[j, :]\|_2\right) \cdot \|W_{\text{out}}[:, j]\|_2$ and sample $r_{\text{new}} - r_{\text{old}}$ duplicated slots with probability $p_j = s_j / \sum_k s_k$ (uniform if $\sum_k s_k \le 10^{-12}$). Let $\phi(i) \in \{0, \dots, r_{\text{old}} - 1\}$ be the source index of new slot $i$, and let $c_{\phi(i)} = |\{k : \phi(k) = \phi(i)\}|$ be its replication count:
- **Incoming rows (dim 0):** $W_{\text{in}}'[i, :] = W_{\text{in}}[\phi(i), :] + \eta_i$ ($\eta_i = 0$ for $i < r_{\text{old}}$), $b_{\text{in}}'[i] = b_{\text{in}}[\phi(i)]$, and moments replicated directly: $m'[i] = m[\phi(i)]$, $v'[i] = v[\phi(i)]$.
- **Outgoing columns (dim 1):**
  $$
  W_{\text{out}}'[:, i] = \frac{1}{c_{\phi(i)}} W_{\text{out}}[:, \phi(i)],
  $$
  preserving $\sum_i W_{\text{out}}'[:, i] z_i' = \sum_j W_{\text{out}}[:, j] z_j$ exactly at zero noise.
- **AdamW moment preservation (`OptimizerStatePreserver.remap_snapshot`):**
  For outgoing rank parameters (`.w2.`, `.w_out.`, `.pw_out.`, `.ctx_up.`), scaling the weights by $c_j^{-1}$ scales the effective gradient variance by $c_j^{-2}$, so:
  $$
  m'[:, i] = c_{\phi(i)}^{-1}\, m[:, \phi(i)], \qquad v'[:, i] = c_{\phi(i)}^{-2}\, v[:, \phi(i)].
  $$
  (1D outgoing tensors apply the same $c_{\phi(i)}^{-1}$ and $c_{\phi(i)}^{-2}$ scaling along dim 0.)

---

## 6. Adaptive Halting & PonderNet (`src/vera/computation/halting.py`, `src/vera/training/losses.py`)

### 6.1 Predictive Stability, Confidence Margin & Normalized Entropy

For logits $\ell_t$ with softmax probabilities $p_t = \operatorname{softmax}(\ell_t)$ over $C$ classes:
- **Output delta (KL divergence; L2 for regression / $C=1$):**
  $$
  d_{\text{out}, t} = \mathbb{E}_{m}\!\left[\operatorname{KL}(p_t \,\|\, p_{t-1})\right] = \mathbb{E}_m\!\left[\max\!\left(0,\; \sum_{c=1}^{C} p_{t,c} (\log p_{t,c} - \log p_{t-1,c})\right)\right].
  $$
- **Confidence margin (mean top-1 minus top-2 probability):**
  $$
  \gamma_t = \mathbb{E}_m\!\bigl[p_{t,(1)} - p_{t,(2)}\bigr].
  $$
- **Normalized predictive entropy $\in [0, 1]$:**
  $$
  H_t = \mathbb{E}_m\!\left[\frac{-\sum_{c=1}^{C} p_{t,c} \log p_{t,c}}{\log C}\right].
  $$

### 6.2 Signal-Conditioned `PonderHaltingHead`

Given mean-pooled state $\bar{h}_t = \frac{\sum_\ell m_\ell h_{t,\ell}}{\max(1, \sum_\ell m_\ell)}$, normalized step fraction $\tau_t = \frac{t+1}{T_{\max}}$, and detached signals $(r_t, H_t)$:
$$
\lambda_t^{\text{raw}} = \sigma\!\Bigl(W_p [\bar{h}_t ; \tau_t] + b_p + W_q [r_t^{\perp} ; H_t^{\perp}] + b_q\Bigr),
$$
clamped to $[10^{-5}, 1 - 10^{-5}]$, with $b_p$ initialized to $-1.0$ and $b_q = 0$. Enforcing minimum steps: $\lambda_t = 0$ if $t + 1 < T_{\min}$, else $\lambda_t^{\text{raw}}$.

The Markov stopping distribution over $t = 1, \dots, T_{\max}$ is:
$$
p_t = \lambda_t \prod_{j=1}^{t-1} (1 - \lambda_j) \quad (t < T_{\max}), \qquad p_{T_{\max}} = \prod_{j=1}^{T_{\max}-1} (1 - \lambda_j),
$$
renormalized defensively to sum to 1, with expected step count $\mathbb{E}[T] = \operatorname{clamp}\!\bigl(\sum_{t=1}^{T_{\max}} t\, p_t,\; T_{\min},\; T_{\max}\bigr)$.

### 6.3 PonderNet Training Objective

With truncated geometric prior $p_G(t) \propto \lambda_{\text{prior}}(1 - \lambda_{\text{prior}})^{t-1}$ normalized over $t = 1, \dots, T_{\max}$:
$$
\mathcal{L}_{\text{ponder}} = \frac{1}{B} \sum_{b=1}^{B} \sum_{t=1}^{T_{\max}} p_{b,t}\, \mathcal{L}_{\text{task}}(\hat{y}_{b,t}, y_b) + \beta_{\text{ponder}}\, \frac{1}{B} \sum_{b=1}^{B} \sum_{t=1}^{T_{\max}} p_{b,t} \log\frac{p_{b,t} + \epsilon}{p_G(t) + \epsilon}, \qquad \epsilon = 10^{-8}.
$$

### 6.4 Evaluation Halting Criteria ($t + 1 \ge T_{\min}$)

- `CONVERGENCE`: consecutive steps with $(r_t < \varepsilon_{\text{state}}) \wedge (d_{\text{out}, t} < \varepsilon_{\text{out}})$ reaches `patience`.
- `CONFIDENCE`: consecutive steps with $\bigl((\gamma_t \ge \tau_{\text{margin}}) \vee (H_t \le \tau_{\text{ent}})\bigr) \wedge (r_t < \varepsilon_{\text{state}})$ reaches `patience`.
- `PONDER`: cumulative CDF $\sum_{j \le t} p_j \ge \tau_{\text{cdf}}$ or $\lambda_t \ge \tau_{\text{conf}}$.
- `HYBRID`: disjunction of `CONVERGENCE` patience, CDF $\ge \tau_{\text{cdf}}$, and $\lambda_t \ge \tau_{\text{conf}}$.

All adaptive modes force halting at $t + 1 = T_{\max}$ and assign remaining probability mass so $\sum_t p_t = 1$.

---

## 7. Multi-Step Refinement Supervision (`src/vera/training/losses.py`)

For `CONVERGENCE`/`CONFIDENCE` training passes returning logits $\{\hat{y}_1, \dots, \hat{y}_T\}$ (`compute_multistep_refinement_loss`):
Let $\mathcal{I} = \{t_{\text{start}}, \dots, T - 2\}$ (0-indexed) where $t_{\text{start}} = \min(T - 1, \max(0, T_{\min} - 1))$ (falling back to $\{0, \dots, T - 2\}$ if empty). Using linear progressive weights $\tilde{w}_i = \frac{i + 1}{\sum_{j \in \mathcal{I}} (j + 1)}$:
$$
\mathcal{L}_{\text{refine}} = \mathcal{L}_{\text{task}}(\hat{y}_{T-1}, y) + w_{\text{step}} \sum_{i \in \mathcal{I}} \tilde{w}_i\, \mathcal{L}_{\text{task}}(\hat{y}_i, y),
$$
with default `multistep_weight` $w_{\text{step}} = 0.25$ in `v2_cpu_small.yaml` and `v2_cpu_medium.yaml`.

---

## 8. Difficulty-Aware Curriculum Gating (`src/vera/data/curriculum.py`, `src/vera/training/curriculum.py`)

Each sample $x \in \mathcal{D}_{\text{train}}$ is assigned a stage $d(x) \in \{0, 1, 2\}$ purely from input features and metadata (never reading target labels):
- Benchmark A (`parity_cumulative`): $L \le 8 \to 0$, $L \le 12 \to 1$, else $2$.
- Benchmark B (`balanced_parens`): $(d_{\max} \le 2, L \le 10) \to 0$, $(d_{\max} \le 4, L \le 18) \to 1$, else $2$.
- Benchmark C (`sorting`): $(L \le 8, \neg\text{dup}) \to 0$, $L \le 12 \to 1$, else $2$.
- Benchmark D (`sequence_copy_reverse`): $(\text{mode}=0, L_p \le 8) \to 0$, $L_p \le 12 \to 1$, else $2$.
- Benchmark E (`modular_arithmetic`): $n_{\text{op}} \le 1 \to 0$, $n_{\text{op}} \le 3 \to 1$, else $2$.
- Benchmark F (`grid_symbolic`): $\text{regime} \in \{\text{local}, \text{position}\} \to 0$, $\text{global}$ or obstacle ratio $\le 0.20 \to 1$, else $2$.

At active stage $s \in \{0, 1, 2\}$ with partition $\mathcal{I}_s = \{i : d(x_i) = s\}$ and earlier pool $\mathcal{I}_{<s} = \{i : d(x_i) < s\}$, the replay subset size is:
$$
n_{\text{replay}} = \begin{cases} 0 & s = 0 \text{ or } \rho_{\text{replay}} = 0 \text{ or } |\mathcal{I}_{<s}| = 0 \\ \max\!\bigl(1,\; \operatorname{round}(|\mathcal{I}_s| \cdot \rho_{\text{replay}})\bigr) & \text{otherwise} \end{cases},
$$
defaulting to $\rho_{\text{replay}} = 0.20$.

Stage advancement is evaluated strictly on a dev split (`split_name not in {"final_test", "ood_test", "test"}`):
$$
\text{advance}(s \to s+1) \iff (s < S - 1) \;\wedge\; \Bigl[\bigl(M_{\text{dev}} \ge \theta_s^{\text{mastery}} \wedge e_s \ge e_{\min}\bigr) \;\vee\; \bigl(e_s \ge e_s^{\max}\bigr)\Bigr],
$$
where $e_s$ is epochs elapsed in stage $s$, $e_{\min}$ is `min_stage_epochs`, and $(\theta_s^{\text{mastery}}, e_s^{\max})$ are defined per benchmark in `CurriculumStage`.
