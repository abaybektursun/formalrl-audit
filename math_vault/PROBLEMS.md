# Compendium of Open Applied Mathematics & Numerical Analysis Problems

All problems below arise in large-scale structured numerical linear algebra, computational physics, stochastic optimal control, and high-performance combinatorial scientific computing. Every solution must satisfy the Three-Gate Verification Standard in `CLAUDE.md` (analytical forward + adjoint proof, passing `pytest` script in `verify/`, and concrete FLOP/byte/communication complexity tables across $N \in \{10^3 \dots 3.2 \times 10^4\}$).

---

## Track A — Structured Semiseparable Operators, Associative Scans & Low-Mantissa Adjoint Error Theory

Consider chunked 1-semiseparable causal linear state-space operators over horizon $T = Q \cdot C$ (chunk size $C \in \{64, 128, 256\}$, state width $D_s \in \{64, 128\}$, channel dimension $D_p \in \{64, 128\}$, head count $H \in \{32, 64, 128\}$, group factor $G \in \{8, 16\}$):
$$h_t = e^{a_t} h_{t-1} + \Delta_t\, (b_t \otimes x_t), \qquad y_t = \langle c_t, h_t \rangle + d \cdot x_t, \qquad a_t = -e^{\alpha}\operatorname{softplus}(u_t) \le 0,\quad \Delta_t = \operatorname{softplus}(u_t) \ge 0.$$
Within each chunk $q$, define prefix decay sums $S_i = \sum_{r=1}^i a_{q,r}$ and lower-triangular 1-semiseparable mask $L_{ij} = \exp(S_i - S_j)$ for $i \ge j$ ($0$ for $i < j$), yielding intra-chunk contraction $Y_{\text{diag}} = (L \circ (C_q B_q^\top)) X_q$ plus inter-chunk rank-$D_s$ state propagation.

### Seeded Problems (Expand Deep & Wide)
- **A1 (Sub-3-GEMM Mixed-Precision Semiseparable Contractions & Adjoint Catastrophic Cancellation):**
  On hardware matrix engines with `(1,8,7)` operand rounding ($u = 2^{-7}$) and `binary32` accumulation ($u_{32} = 2^{-24}$), 1-term `(1,8,7)` evaluation suffers $\sim 10^{-2}$ relative error in the reverse-mode cotangent $\bar{a}_t$ due to catastrophic cancellation in $\bar{S}_i - \bar{S}_j$ and exponential scaling across wide dynamic range $S_i \in [-80, 0]$. Standard 2-term Ozaki splitting ($X = X_{\text{hi}} + X_{\text{lo}}$) requires **3 matrix multiplications** per contraction.
  1. Derive exact forward AND reverse-mode adjoint error bounds for 1-term, 2-term asymmetric, 2-term symmetric, and **row/column diagonal-equilibrated 1-term / 2-term** schemes.
  2. Can we achieve $< 10^{-5}$ forward relative $L_2$ error and $< 5 \times 10^{-5}$ adjoint $\bar{a}_t$ relative $L_2$ error in **strictly fewer than 3 matrix multiplications** on average (e.g., 1-GEMM forward + 2-GEMM selective adjoint, block-shared exponent shifting before `(1,8,7)` rounding, or rank-$k$ residual correction)?
- **A2 (Zero-5D Workspace Adjoint & Optimal Recomputation):**
  Eliminate all $O(T \cdot G \cdot C^2)$ or 5D intermediate tensor retention between forward and reverse-mode differentiation of chunked semiseparable scans with arbitrary interior segment resets ($\mathbb{I}[\text{seg}_i = \text{seg}_j]$). Prove exact algebraic equivalence across segment boundaries where chunk boundaries straddle reset indices ($L_P \not\equiv 0 \pmod C$).
- **A3 (Dynamic Causal Short-Filter Convolutions & Boundary State Algebra):**
  Derive minimal-workspace fused forward + adjoint algorithms and exact prefix-boundary state factorizations for input-dependent / static short causal depthwise convolutions ($K \in \{3, 4, 5\}$) composed with gated elementwise nonlinearities, proving exact equivalence when splitting sequences across $B_{\text{branch}}$ continuation branches sharing a common prefix $P$.
- **A4 (Higher-Order & Complex/Oscillatory Semiseparable Extensions):**
  Generalize chunked associative scan monoids and low-mantissa stability bounds to 2-semiseparable / damped-oscillatory complex-diagonal recurrences ($a_t \in \mathbb{C}_-$) and input-dependent Householder-plus-diagonal transition matrices $A_t = D_t - \beta_t v_t v_t^\top$ (Delta-rule / rank-1 state updates).

---

## Track B — Minimax Matrix Polynomials, Zolotarev Rational Maps & Subspace-Constrained Polar Mechanics

Given rectangular matrix $G \in \mathbb{R}^{m \times n}$ ($m \le n$, e.g., $m \in [16, 8192], n \in [1024, 32768]$) with singular values $\sigma_1 \ge \dots \ge \sigma_r > 0$, we seek the orthogonal polar factor $Q = U V^\top = \lim_{\epsilon \to 0^+} G (G^\top G + \epsilon I)^{-1/2}$ under strict `(1,8,7)` matrix-engine arithmetic ($u = 2^{-7}$) and zero `binary64` full-SVD calls.

### Seeded Problems (Expand Deep & Wide)
- **B1 (Optimal Finite-Precision Minimax Odd Polynomial Chains):**
  Standard 5-step odd quintic Newton–Schulz iterations preconditioned by $\|G\|_F^{-1}$ suffer severe singular-value compression $\sigma_{\min}/\|G\|_F \le m^{-1/2} \ll \sigma_{\min}/\sigma_{\max}$ and leave $\max_i |p_{1:5}(\sigma_i) - 1| \approx 0.32$.
  1. Formulate and solve the **exact multi-stage Remez / Zolotarev minimax problem** for $T \in \{2, 3, 4, 5\}$ composed odd degree-$d$ ($d \in \{3, 5, 7\}$) polynomials $p_T \circ \dots \circ p_1([l_0, u_0])$ **explicitly incorporating `(1,8,7)` rounding perturbations $\delta_t$ and upper-endpoint stability constraints $\sup_{x \in [0, u_t]} p_t(x) < \sqrt{3}$** (preventing runaway divergence under spectral norm estimation error!).
  2. Derive certified Kuczyński–Woźniakowski / Chebyshev-accelerated spectral norm estimators using $k \in \{2, 3, 4\}$ steps on the Gram matrix $A_0 = G G^\top$ with provable high-probability overshoot bounds.
- **B2 (Gram-Space Accumulation & Rectangular Complexity Reduction):**
  When $n \gg m$ (e.g., $n/m \in [4, 64]$), iterating $X_{t+1} = a_t X_t + b_t A_t X_t + c_t A_t^2 X_t$ performs $T$ rectangular $m \times m \times n$ products. Prove exact conditions under which accumulating $W_T \in \mathbb{R}^{m \times m}$ in Gram space ($Q = W_T X_0$, costing **only two** $m \times n$ contractions total!) remains numerically backward-stable in `(1,8,7)`/`binary32` arithmetic without inverting ill-conditioned factors, and find the optimal polynomial basis / scaling schedule that maximizes the stable condition-number horizon $\kappa_{\max}$.
- **B3 (Fused Polar Orthogonalization + Principal-Subspace Nulling):**
  Suppose we require $\Delta W \in \mathbb{R}^{m \times n}$ to both have well-conditioned / unit singular spectrum on an active subspace AND satisfy double-sided orthogonality $U_k^\top \Delta W = 0$, $\Delta W V_k = 0$ against fixed rank-$k$ ($k \ll m$) subspaces $(U_k, V_k)$. Notice that naive post-projection $(I - U_k U_k^\top) \operatorname{Polar}(G) (I - V_k V_k^\top)$ destroys unit singular values, while pre-projection introduces exact zero singular values into the polynomial iteration! Prove the exact spectral geometry of $\operatorname{Polar}((I - U_k U_k^\top) G (I - V_k V_k^\top))$, verify behavior of odd minimax polynomials at $x = 0$, and design minimum-FLOP algorithms.
- **B4 (SVD-Free Incremental Subspace Tracking on `1:64` FP64 Architectures):**
  Design randomized block-Krylov / Cholesky-QR / `eigh` algorithms running purely in `binary32` + `(1,8,7)` matrix contractions that extract and update top-$k$ singular subspaces $(U_k, V_k)$ to $< 10^{-6}$ subspace sine-theta error at $10\times$–$50\times$ lower cost than `binary64` SVD.

---

## Track C — Sparse Routed Gated Bilinear Tensor Contractions, Block-Quantized Algebra & Adjoint Recompute

Consider a sparse $K$-routed bank of $E$ gated bilinear operators ($E \in \{64, 128, 256\}$, $K \in \{2, 4, 8\}$ active per row $i \in \{1,\dots,N\}$):
$$y_i = \sum_{r \in S_i} w_{i,r}\, D_r \Big( \phi(G_r x_i + g_r) \odot (U_r x_i + u_r) \Big), \qquad \phi(z) = z\,\sigma(\beta z) \text{ or softcapped } \tau\tanh(\cdot/\tau).$$

### Seeded Problems (Expand Deep & Wide)
- **C1 (Pareto-Optimal Activation Checkpointing & Segmented Bias Adjoints):**
  Derive the exact workspace-vs-FLOP Pareto frontier for reverse-mode differentiation of packed $[G_r \mid U_r]$ grouped contractions with affine biases $(g_r, u_r, d_r)$, eliminating dense one-hot reduction matrices and redundant intermediate buffers $[N_{\text{tot}}, 2M] + [N_{\text{tot}}, M]$. Can custom algebraic checkpointing or reversible/semi-reversible sub-steps cut saved workspace $>45\%$ at $<10\%$ FLOP overhead?
- **C2 (Frozen Block-Microscaled 4-Bit Banks + Low-Rank Trainable Perturbations):**
  Suppose $G_r = \mathcal{Q}_4(G_r^{(0)}) + \alpha B_r^{(G)} A_r^{(G)}$ where $\mathcal{Q}_4$ is block-16 `E2M1` quantized and $(A_r, B_r)$ have thin rank $s \le 32$. Materializing dequantized $G_r$ in `(1,8,7)` memory twice per evaluation (forward + adjoint) dominates memory bandwidth by $4\times$–$8\times$. Derive exact algebraic contraction orders, associative factorings, and error bounds for fused register-level dequantization + low-rank bilinear accumulation across ragged routed batches, including exact cotangents $\bar{A}_r, \bar{B}_r, \bar{x}_i$.
- **C3 (Coordinate Capacity, Differential Sensitivity & Orthogonality Regularizers):**
  Analyze the Jacobian spectrum and Fréchet sensitivity of $\mathcal{B}(x; G, U, D) = D(\phi(Gx) \odot (Ux))$ with respect to perturbations $\Delta G, \Delta U, \Delta D$ on isotropic and power-law input covariance $\Sigma_x$. Prove rigorously why $\Delta G$ (gate perturbation) vs $\Delta U$ (linear-branch perturbation) exhibits asymmetric causal leverage at matched Frobenius norm, and derive $O(K^2 d)$ unbiased estimators for pairwise active-operator output orthogonality $\sum_{r \neq r' \in S_i} \langle y_{i,r}, y_{i,r'} \rangle^2$ and routing load variance without extra operator evaluations.

---

## Track D — Streaming Partition-Function Monoids, Coupled $f$-Divergences & Shard Collectives

Let $z^{(p)} = \tau \tanh((W^{(p)} h^{(p)} + b^{(p)})/\tau) \in \mathbb{R}^M$ and $z^{(q)} = \tau \tanh((W^{(q)} h^{(q)} + b^{(q)})/\tau) \in \mathbb{R}^M$ over large state dimension $M \in [1.28 \times 10^5, 2.62 \times 10^5]$ across $N \in [10^3, 3.2 \times 10^4]$ active rows, where $W^{(p)} = W_0 + \alpha B A$ may include a rank-$r$ update and $M$ may be partitioned across $P_{\text{shard}} \in \{2, 4, 8\}$ workers.

### Seeded Problems (Expand Deep & Wide)
- **D1 (Universal Single-Pass Online Paired-$f$-Divergence & Entropy-Weighted JSD Monoids):**
  Construct an algebraic associative monoid $(\mathcal{M}, \oplus)$ of minimal scalar dimension $k$ per row that computes in **one streaming pass** (with $O(1)$ workspace in $M$, never storing $M$-vectors!) and **one backward pass** the exact value and exact cotangents $(\bar{h}^{(p)}, \bar{W}_0, \bar{B}, \bar{A}, \bar{b})$ for:
  1. Generalized skew Jensen–Shannon divergence $\mathrm{JSD}_\lambda(p \| q)$ ($\lambda \in (0,1)$),
  2. Tsallis / $\alpha$-divergences and Rényi divergences,
  3. **Self-entropy-weighted divergences** $\mathcal{L} = w(H(p))\, D_f(p \| q)$ where $w(H) = e^{-\kappa H}$ (note $H(p)$ depends on $p$, coupling the partition derivative across all $M$ coordinates!),
  4. Decoupled-anchor partition laws where one special coordinate $m_0 \in \{1,\dots,M\}$ is scored under an independent binary potential while $M \setminus \{m_0\}$ forms a conditional Gibbs distribution.
- **D2 (Sparse Top-$K$ + Residual-Tail Divergence Bounds & Exact Bias Correction):**
  When $z^{(q)}$ comes from an external oracle transmitting only its top-$K$ coordinates ($K \in \{32, 64, 128\} \ll M$) plus scalar partition $\log Z_q$, derive the **minimax-optimal tail reconstruction** $q_{\text{tail}}$ maximizing worst-case Bregman/JSD fidelity, prove tight $O(\cdot)$ forward and gradient bias bounds in terms of tail mass $\epsilon_K = 1 - \sum_{j \in \text{Top}K} q_j$, and construct a $K+1$ bucket algebraic monoid.
- **D3 (Shard-Parallel Online Reductions with Minimal Collective Rounds):**
  Prove lower bounds on scalar communication volume and collective synchronization rounds for exact shard-parallel forward + adjoint evaluation of coupled divergences, softcapped cross-entropy, and rank-1 coordinate-mean penalties when $W$ is row-sharded across $P_{\text{shard}}$ nodes.

---

## Track E — Branched Monte Carlo Score Estimators, Stein Shrinkage, Tree Control Variates & Bandits

Consider Monte Carlo estimation of $\nabla_\theta J(\theta) = \nabla_\theta \mathbb{E}_{x \sim \mathcal{D}} \mathbb{E}_{\tau \sim p_\theta(\cdot \mid x)}[R(x, \tau)]$ from $B$ contexts, each sampling $G \in \{4, 8, 16\}$ branched Markov trajectories $\tau_{q,g} = (z_{q,g,1}, \dots, z_{q,g,L_{q,g}})$ of random stopping length $L_{q,g} \in [1, L_{\max}]$ with scalar/binary terminal payoff $R_{q,g} \in [0, 1]$.

### Seeded Problems (Expand Deep & Wide)
- **E1 (Minimum-Variance Unbiased Control Variates under Length-Reward Endogeneity):**
  When stopping length $L_{q,g}$ covaries strongly with $R_{q,g}$ (e.g., $\mathbb{E}[L \mid R=0] = 3\,\mathbb{E}[L \mid R=1]$) and empirical normalization divides by total active grid steps $\sum_{q,g} L_{q,g}$ or per-group mean length, standard group-mean centering introduces **prompt-difficulty tilt** ($w(p) \neq \text{const}$ as a function of Bernoulli success rate $p_q = \mathbb{E}[R \mid x_q]$) OR inflates variance when $\operatorname{Cov}(L, R) = 0$.
  1. Characterize the **complete space of strictly unbiased score-function baselines** $b_{q,-g}(R_{q,-g}, L_{q,-g}, \dots)$ under variable stopping times.
  2. Derive closed-form **Empirical-Bayes / James–Stein cross-context shrinkage control variates** that strictly dominate both constant Leave-One-Out and length-regression Leave-One-Out in mean-squared gradient error across ALL $(p_q, \operatorname{Corr}(L, R))$ regimes, with finite-sample non-asymptotic risk bounds!
- **E2 (Exact Prefix-Tree Rao–Blackwellization & Nonparametric Branching Credit):**
  When $G$ trajectories starting from $x_q$ share stochastic prefixes (forming a rooted radix tree $\mathcal{T}_q$ with branching vertices $\mathcal{V}_{\text{fork}}$), derive the **exact minimum-variance Rao–Blackwellized tree-structured score estimator** and prove when subtree-mean temporal differences $\hat{V}(v_{\text{child}}) - \hat{V}(v_{\text{parent}})$ are unbiased vs biased for $\nabla_\theta J(\theta)$! Furthermore, analyze continuous local-entropy modulation $\tilde{A}_{g,t} = A_g + \alpha \operatorname{sign}(A_g) H_{g,t}$: characterize the exact induced variational objective $\tilde{J}_\alpha(\theta)$ whose gradient equals $\mathbb{E}[\sum_t \tilde{A}_{g,t} \nabla_\theta \log p_\theta]$ (or prove non-conservativeness and derive its exact fixed point!).
- **E3 (Off-Policy Replay Bias-Variance Frontier & Covariance-Gated Trust Regions):**
  When injecting cached historical trajectories from $p_{\theta_{\text{old}}}$ ($k$ steps stale) into degenerate groups ($\sum_{g=1}^G R_{q,g} = 0$), derive tight total-variation / $\chi^2$-divergence bounds for clipped importance ratios $\rho_{g,t} = p_\theta / p_{\theta_{\text{old}}}$, optimal staleness-priority weighting $|A|^\gamma e^{-\lambda k}$, and exact analytical properties of detaching coordinates with extreme empirical covariance $(p_{g,t} - \bar{p})(A_{g,t} - \bar{A})$.
- **E4 (Optimal Bandit Allocation for Variance-Peaked Nonstationary Learning Progress):**
  Suppose querying context $q$ with current success rate $p_q(t) \in (0,1)$ yields expected squared gradient signal proportional to $I(p_q) = p_q^\alpha (1 - p_q)^\beta$ (e.g., $\alpha=\beta=1$ or harmonic Max-likelihood weighting) while $p_q(t)$ drifts upward upon sampling according to a logistic ODE $\dot{p}_q = \eta_q n_q p_q(1-p_q)$. Derive the Pontryagin-optimal dynamic sampling policy and a computationally $O(\log Q)$ bandit index algorithm with sublinear regret.

---

## Track F — Iterated Normalized Dynamical Systems, Optimal Stopping Gates & Escape Geometry

Consider an iterated residual dynamical system on $\mathbb{R}^d$ with RMS-sphere projection $\Pi(x) = \sqrt{d}\, x / \|x\|_2$:
$$x^{(l+1)} = x^{(l)} + \mathcal{F}_\theta(x^{(l)}), \qquad l = 0, 1, \dots, L-1,$$
where a recurrent middle block $\mathcal{F}_\theta$ is applied $P_{\text{train}} = 3$ times during parameter fitting and $P_{\text{eval}} \in \{3, 4, 6, 8\}$ times at evaluation, equipped with hazard gates $\lambda_l = \sigma(\langle w_{\text{halt}}, \Pi(x^{(l)}) \rangle + b_{\text{halt}})$ and survival probabilities $S_l = \prod_{j=1}^l (1 - \lambda_j)$.

### Seeded Problems (Expand Deep & Wide)
- **F1 (Contractivity, Extrapolation Stability & Optimal Multi-Depth Weighting):**
  When parameters $\theta$ are optimized using ONLY terminal loss $\mathcal{L}(\Pi(x^{(P_{\text{train}})}))$, prove necessary and sufficient spectral conditions on $D\mathcal{F}_\theta$ under which extrapolation to $P_{\text{eval}} > P_{\text{train}}$ diverges vs converges! Next, derive the optimal multi-step supervision weights $\{w_l\}_{l=1}^{P_{\text{train}}}$ and cumulative-distribution halting regularizers $D_{\mathrm{KL}}(q_{\text{halt}} \| p_0)$ that guarantee a strict discrete Lyapunov function $\mathcal{V}(x^{(l+1)}) \le \gamma \mathcal{V}(x^{(l)})$ ($\gamma < 1$) and monotone accuracy improvement for $P_{\text{eval}} > P_{\text{train}}$.
- **F2 (Angular Drift Compounding Law Across $L$ RMS-Normalized Stages):**
  Prove exact second-order spherical perturbation laws for angular deviation $\theta^{(l)} = \arccos(\langle \hat{x}^{(l)}, \hat{x}_0^{(l)} \rangle)$ under small parameter steps $\Delta \theta$ across $L = 48$ composed stages, showing how radial invariance of $\Pi(\cdot)$ interacts with tangential Jacobian amplification, and derive optimal stage-wise step-size scaling $\eta_l$.
- **F3 (Low-Rank Directional Perturbations for Escaping Zero-Measure Basins):**
  Analyze additive rank-$m$ interior state perturbations $x^{(l_*)} \leftarrow x^{(l_*)} + c\, v_m$ applied during trajectory exploration while evaluating parameter gradients at $c = 0$ (off-manifold score evaluation): prove importance-weight correction formulas, bias bounds when omitting the state-perturbation Radon–Nikodym derivative on positive-payoff events, and optimal spherical clustering of empirical difference vectors $\Delta x = x_+^{(l_*)} - x_-^{(l_*)}$.

---

## Track G — Combinatorial DAG Rematerialization, Parallel Segment-Tree Packing & Pipeline Scheduling

### Seeded Problems (Expand Deep & Wide)
- **G1 (Exact Stratified Rematerialization DP on Heterogeneous & Periodic DAGs):**
  Given a chain/periodic DAG of $N$ stages ($N \in [32, 80]$) partitioned into $K$ operator classes with persistent forward storage $s_i$, transient forward/backward workspace peak $a_i$, and recomputation time $c_i$ (plus $P_i$-fold loop multiplicity where shared parameters execute $P_i$ sequential passes), formulate and prove optimality of an **exact polynomial-time dynamic program** minimizing total recomputation wall time $\sum_i (1 - x_i) c_i$ subject to true peak memory (accounting simultaneously for forward build-up, backward peak transient $a_i$, retained checkpoints, and non-recomputable boundary buffers!) staying $\le M_{\text{max}}$. Extend to **sub-stage / partial activation compression** ($x_i \in \{\text{recompute}, \text{quantized-8bit}, \text{exact-16bit}\}$ — a 3-choice multi-dimensional knapsack with exact precision-budget constraint $\sum_i \epsilon_i^2 \le E_{\max}$!).
- **G2 (Bit-Exact Parallel / SIMD Segment-Tree Best-Fit-Decreasing (BFD) Bin Packing):**
  Sequential Best-Fit-Decreasing sorts $N$ items ($N \in [10^5, 5 \times 10^6]$) by non-increasing weight (ties broken by original index) and places each item $i$ into the existing bin of capacity $C$ with **minimum residual slack $r_b \ge w_i$** (ties broken by smallest bin index $b$, opening a new bin if none fits).
  1. Prove tight sequential and parallel complexity bounds for **100% bit-exact output equivalence** to sequential greedy BFD! Specifically: while general BFD is P-complete in the worst case, exploit **integer bounded weights $w_i \in \{1, \dots, C\}$ ($C \le 32768$)** after sorting! Notice that in sorted non-increasing order, all items of identical weight $w$ arrive consecutively—derive an **exact $O(C \log C + N)$ or parallel multi-core C++17/OpenMP algorithm** that produces **bit-for-bit identical bin assignments** to sequential segment-tree BFD, and implement + benchmark it on 16 CPU threads!
- **G3 (Optimal $k$-Slot Arena Ring Scheduling for Sharded Gather-Broadcast Pipelines):**
  A producer collects $T$ distributed array shards of heterogeneous sizes $\{s_j\}_{j=1}^T$ ($\sum s_j = S_{\text{tot}} \approx 40\text{–}85\text{ GiB}$) with per-item latency $\alpha_g + \beta_g s_j$, packs them into contiguous wire chunks of size $B_k$, and transmits them over a channel with latency $\alpha_w + \beta_w B_k$ (plus a mandatory consumer quiescence barrier of cost $\tau_{\text{pause}}$). Prove the exact makespan-minimizing schedule: optimal pre-quiescence gather fraction, optimal chunk size sequence $\{B_k\}$ (ramp-up + steady-state + tail drain!), and minimum arena slot count $k \in \{2, 3\}$ under memory cap $M_{\text{arena}} \le 2\text{ GiB}$.

---

## Track H — Open Conjecture Synthesis, Cross-Track Unification & Wildcard Breakthroughs

Do NOT restrict your swarm to Tracks A–G as static silos! Dedicated explorers MUST continuously:
1. **Unify across tracks:** For example:
   - Combine Track A (semiseparable state-space boundary factoring) + Track D (streaming paired-$f$-divergence monoid) + Track E (prefix-tree Rao–Blackwellization) into a **single exact tree-structured state-factoring + streaming variational engine** where $G$ trajectories branching multiple times share arbitrary interior state checkpoints!
   - Combine Track B (Remez polar polynomials + subspace nulling) + Track C (thin low-rank gated bilinear perturbations) + Track F (looped angular drift control) into **closed-form spectral step-size & Riemannian retraction operators**.
   - Combine Track C (block-4bit + thin low-rank algebra) + Track G (3-choice quantized/exact/recompute DP + double-buffered ring staging).
2. **Invent and Attack Brand-New Problems:** Whenever a theorem reveals a deeper bottleneck (e.g., optimal Chebyshev/Zolotarev rational approximations via parallel partial fractions, exact stochastic-rounding Markov chain stationary distributions, sub-quadraticbanded kernel approximations, communication-avoiding Tall-Skinny QR/polar collectives, randomized Hadamard/ Walsh–Hadamard incoherence transforms for 4-bit block quantization error suppression), **formalize the new problem in `FRONTIER_QUEUE.md`, spawn a parallel swarm to attack it, and prove or refute it!**
