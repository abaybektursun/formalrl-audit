# H3 theory: stochastic soft-Snell halting (coord-4, h3-theorist)

Scope: THM-F1 §7 GAP 6. Per-depth losses are random; `ell_hat` is an unbiased estimate of `ell` (shape `(..., P)`,
sample axis `K` first). Notation follows `impl/f1_contractivity_extrapolation_halting.py`: gate logits `a (..., P-1)`,
`lam = sigmoid(a)`, `mu = 1 - lam`, `lam_P = 1`, `a0 = logit(lam0)`, `S_l = prod_{j<=l} mu_j`, `q_l = S_{l-1} lam_l`,
`q_P = S_{P-1}`, `p0` = truncated geometric. `L(a; ell) = sum_l q_l ell_l + beta KL(q || p0) = V_1`.
Gibbs optimum `q*`, `W` and `a*_l = a0 + (W_{l+1} - ell_l)/beta` as in A6.1/A6.2. `q^(l)_j = q*_j / S*_{l-1}` (`j >= l`)
is the Gibbs law of the sub-problem restarted at depth `l`.

Labels: **PROVED** means a full proof is given here; **NUMERICAL** means measured only. Scripts:
`scratch/coord-4/h3-theorist/exp{1..6}_*.py` (numpy only; total runtime under 2 min).

---------------------------------------------------------------------------------------------------------------
## 0. Recommended defaults (what `impl/h3_stochastic_soft_snell.py` should ship)

| decision | default | reason (section) |
|---|---|---|
| gate training signal | **fixed-policy pathwise gradient `G(ell_hat)`** (`halting_loss(...)[2]`) | exactly unbiased for every noise correlation; SGD converges to `a*(E ell_hat)` (§1, §2.4) |
| noise design | **common random numbers**: every depth scored on the same sampled continuation | `J 1 = 0` -> variance x `(1 - rho)`; measured x5 cut at `rho = 0.8` (§1) |
| value / Gibbs-target estimate from K samples, when averaged over many steps | **jackknife** `W_JK = K W(ellbar) - (K-1) mean_k W(ellbar_{-k})` | persistent logit bias cut 15x at `beta = 0.2`, K = 4; correction bounded by `mean_k ||ell_hat^(k) - ellbar||_inf` for every `beta` (§2.2); DM has a 3.6x MSE tail as `beta -> 0`; one-shot MSE: plug-in and JK are equal |
| sampled-depth gradient (only when the forward must stop early in training) | **SV**: stop-value baseline, per-step | unbiased; with common random numbers it never beat pathwise in the grid (§3) |
| estimator choice | minimise `Var x cost`, both exact: `tr(J Sigma J^T) P (1+r)` vs `Var_SV E[L] (1+r)` | closed forms §1, §3.2 |
| (1,8,7) state tape (impl: `soft_snell(store="f187")` auto Z/W per row) | **normalised Z-form**: `Zhat_l` in (1,8,7), suffix minimum `m_l = min_{j>=l} ell_j` recomputed in fp32, `W_l = m_l - beta log Zhat_l` | logit error `<= u E_{q^(l+1)}[remaining depth]` for every `beta`; measured max 0.099 against 7.6 for W-form (§4) |
| inference guard | `use_gate = T_B(q)/N (1 + g + kappa_c) + kappa_kv (P - E[L]) < P` | §5; `g <= 3.9e-5` is negligible. Tile granularity is the binding term: no compaction means no saving |

---------------------------------------------------------------------------------------------------------------
## 1. Fixed-policy gate gradient (item 1)

**Theorem H3.1 (PROVED).** For fixed `a`, `G(ell) := dL/da` is affine, `G(ell) = J ell + G(0)`, with

    J[l,l] = q_l mu_l,   J[l,j] = -lam_l q_j  (j > l),   J[l,j] = 0  (j < l),       l = 1..P-1.

(a) `J 1 = 0`: a common shift of all depths does not change `G`.
(b) For any joint law of `ell_hat` with `E ell_hat = ell` (any cross-depth correlation, any marginals), `E G(ell_hat) = G(ell)`
    and `Cov G(ell_hat) = J Sigma J^T`, `Sigma = Cov(ell_hat)`. With K i.i.d. samples averaged, use `Sigma/K`.
(c) Equicorrelated noise `Sigma = s^2((1-rho) I + rho 11^T)`: `tr Cov = s^2 (1-rho) tr(J J^T)`,
    `tr(J J^T) = sum_l [q_l^2 mu_l^2 + lam_l^2 sum_{j>l} q_j^2]`.
(d) Full parameter gradient. Let `a = a_theta(x)` and `ell_hat` depend on `theta` pathwise, with `E grad_theta ell_hat = grad_theta ell`
    and a noise law that does not depend on `theta`. Then `sum_l q_l grad_theta ell_hat_l + sum_l G_l(ell_hat) grad_theta a_l` is unbiased for
    `grad_theta L`. If the noise law depends on `theta`, as for RL rollouts, `G(ell_hat)` stays unbiased for `dL/da`, and the `ell`-part
    needs the THM-E1/E2 score estimators.

*Proof.* A6.3(b): `dL/da_l = q_l mu_l c_l - lam_l sum_{j>l} q_j c_j`, `c_j = ell_j + beta log(q_j/p0_j)`, and `q` depends only on `a`.
So `dG_l/d ell_j` is `q_l mu_l` (j = l), `-lam_l q_j` (j > l), 0 otherwise. Row sum: `q_l mu_l - lam_l sum_{j>l} q_j = q_l mu_l - lam_l S_l
= S_{l-1} lam_l mu_l - lam_l S_{l-1} mu_l = 0`. (b) is linearity of expectation and `Cov(J X) = J Cov(X) J^T`. In (c), `J 11^T J^T = 0`.
In (d) every coefficient (`q`, `J`, `grad_theta a`) is a deterministic function of `(theta, x)`, so the estimator is affine in
`(ell_hat, grad_theta ell_hat)`. ∎

NUMERICAL (exp1): affine identity error 8e-16 and `max|J 1| = 1.4e-16` over 200 random instances. Monte Carlo with
correlated skewed noise (4e5 samples): `Cov` against `J Sigma J^T` has relative error 2.7e-3. Adding a common
exponential shift leaves `J Sigma J^T` unchanged. `rho = 0.5 / 0.9` gives `tr Cov` x 0.5 / x 0.1 exactly.

**Practical corollary (CRN).** Score all P depths on one sampled continuation or reward draw, not independent draws per
depth. Any shared noise component cancels exactly. This is a free variance cut of `(1 - rho)`, for example 80% at
`rho = 0.8`. It meets the charter's ">20% MC variance cut" bar.

---------------------------------------------------------------------------------------------------------------
## 2. Soft-Snell / Gibbs targets (item 2)

### 2.1 Exact bias law

**Theorem H3.2 (PROVED).** Let `ell_hat = ell + eps`, `E eps = 0`, `etil_l = eps_l - q*.eps` (centred under `q*`). Then exactly

    B := E W_1(ell_hat) - W_1(ell) = -beta E log sum_l q*_l exp(-etil_l / beta)  <=  0,

and:
1. (uniform in beta) `0 <= -B <= E max_l (q*.eps - eps_l) <= E[max_l eps_l - min_l eps_l]`;
2. (Gaussian, or each `etil_l` sub-Gaussian with proxy `d_l`) `0 <= -B <= beta log sum_l q*_l exp(d_l/(2 beta^2))`,
   `d_l = (e_l - q*)^T Sigma (e_l - q*)`; this lies in `[v/(2beta), max_l d_l/(2beta)]`;
3. (second order) `-B = v/(2 beta) - E kappa3_{q*}(eps)/(6 beta^2) + O(E|eps|^4/beta^3)`, with
   `v = sum_l q*_l Sigma_ll - q*^T Sigma q* = sum_l q*_l d_l = E Var_{l~q*}(eps_l)`, the variance over the depth index.
4. Depth `l` and target logits: replace `q*` by `q^(l)` and `Sigma` by `Sigma[l:, l:]` to get `B_l`. Because `ell_hat_l` is
   unbiased, `E a*_l(ell_hat) - a*_l = B_{l+1}/beta ~ -v_{l+1}/(2 beta^2)`. The gate is biased toward **continuing**: noise makes
   the future look better than it is (optimiser's curse). With K-sample means, `Sigma -> Sigma/K`, so bias `~ -v/(2 beta K)`.

*Proof.* `W_1(ell + eps) = -beta log sum_l p0_l e^{-ell_l/beta} e^{-eps_l/beta} = W_1(ell) - beta log sum_l q*_l e^{-eps_l/beta}`.
Factor out `e^{-q*.eps/beta}`; its contribution `q*.eps` has mean 0. Jensen (`log E_{q*} e^X >= E_{q*} X = 0`) gives
`B <= 0`. (1) `sum_l q_l e^{X_l} <= e^{max X}`. (2) Jensen for the concave log over `eps`, then `E e^{-etil_l/beta} <= e^{d_l/(2beta^2)}`.
The lower end of the bracket is Jensen applied to `exp`, the upper end is `log E <= max`. (3) Cumulant expansion of
`log E_{q*} e^X` with `X = -etil/beta`, `E_{q*} X = 0`. (4) The sub-problem started at `l` is the same problem with prior
`p0(j)/(1-lam0)^{l-1}`, whose Gibbs law is `q^(l)`. ∎

NUMERICAL (exp2, `ell = 2*0.6^l`, P = 8, `lam0 = 0.3`, `sigma = 0.3`, 2e5 samples):

| beta | K | MC bias | exact law | `-v/(2 beta K)` | Gaussian bound | uniform bound |
|---|---|---|---|---|---|---|
| 0.05 | 4 | -0.0914 | -0.0917 | -0.1205 | 0.223 | 0.214 |
| 0.20 | 4 | -0.0435 | -0.0436 | -0.0453 | 0.0456 | 0.214 |
| 1.00 | 4 | -0.0098 | -0.0097 | -0.0097 | 0.0097 | 0.213 |

The second-order term is accurate once `sigma/(beta sqrt K) <~ 1` and overshoots below that. The uniform bound
is the right one as `beta -> 0`.

### 2.2 Bias-corrected estimators and the default

* **Delta (DM):** `W_DM,l = W_l(ellbar) + vhat_l/(2 beta K)`, with `vhat_l` from `q^(l)(ellbar)` and the unbiased sample covariance
  (ddof = 1). Cost O(KP) per depth, no extra recursion.
* **Jackknife (JK):** `W_JK = K W(ellbar) - (K-1) mean_k W(ellbar_{-k})`, elementwise over `l`, and `a*_JK = a0 + (W_JK,l+1 - ellbar_l)/beta`.
  Cost K+1 soft-Snell recursions of P scalars each (O(KP)), reusing `soft_snell` unchanged.
* **Randomised truncation (Blanchet–Glynn 2015, the Russian-roulette option):** `N ~ Geom(r)` on {0,1,..}, `r = 1 - 2^{-3/2}`,
  `2^{N+1}` samples, `Delta_N = W(ellbar_{2^{N+1}}) - (W(ellbar_odd) + W(ellbar_even))/2`, `Z = W(ell_hat_1) + Delta_N / (r(1-r)^N)`.
  This is exactly unbiased for `W(E ell_hat)`. Expected samples `2r/(2r-1) = 4.41`, but `4(1-r) > 1` makes the cost
  variance infinite (one replicate drew 65536 samples). The variance is finite and grows like `beta^-2`, because
  `||Hess W|| <= 1/(2beta)`.

**Proposition H3.3 (selection bound, PROVED).** `W` is 1-Lipschitz in `||.||_inf`: its gradient is `q* >= 0` with `sum q* = 1`. Since
`ellbar_{-k} - ellbar = (ellbar - ell_hat^(k))/(K-1)`,

    |W_JK - W(ellbar)| <= mean_k ||ell_hat^(k) - ellbar||_inf        for every beta > 0,

while the DM correction `vhat/(2 beta K)` tends to infinity as `beta -> 0`. The true `|B|` stays below the
`beta`-free bound of H3.2(1). So DM must over-correct for every `beta < vhat/(2K E[range])`. Both corrections leave a residual
bias of `O(K^-2)` for smooth `W`: with `E W(ellbar_K) = W + a1/K + a2/K^2 + ...`, the jackknife gives
`E W_JK = W - a2/(K(K-1)) + O(K^-3)`. **Default: JK.**

NUMERICAL (exp2/exp3, Gaussian `sigma = 0.3`, R = 2e4 to 1e5):
* One-shot `W_1` MSE (grid `beta in {0.02, .., 1}`, K in {2, 4, 8, 16}): JK <= plug-in in 20 of 24 Gaussian cells and 17 of 24 Bernoulli
  cells. Worst MSE ratio to the best of the three: plug-in 1.23 / 1.41, **JK 1.24 / 1.56**, **DM 3.57 / 1.62** (Gaussian / Bernoulli).
  The JK losses are all in the hard-min corner `sigma/(beta sqrt K) >= 3.7`. DM at `beta = 0.02`, K = 2 has MSE 0.160 against 0.051 (plug-in)
  and 0.045 (JK). For a one-shot estimate, plug-in and JK are equivalent in MSE. JK wins where the bias accumulates (next bullet).
* Persistent target-logit bias (max over l): at `beta = 0.2`, K = 4 it is 0.218 for plug-in (predicted 0.226), 0.014 for JK and
  0.011 for DM. At `beta = 0.05`, K = 4 it is 1.85 / 0.49 / 0.42: neither correction is enough there.
* Blanchet–Glynn at an equal budget of 16 samples: MSE 5.6e-2 / 1.3e-2 / 3.9e-3 against JK's 3.3e-3 / 1.1e-3 / 7.6e-4 at
  `beta = 0.05 / 0.2 / 1`, i.e. 5 to 17 times worse. Unbiasedness confirmed (bias within 2 SE). **Not recommended.**

### 2.3 Variance dominates target logits

The plug-in logit has SD `sqrt(d^(l+1)_l / K)/beta` against bias `~ v_{l+1}/(2 beta^2 K)`. Their ratio is `~ sigma/(2 beta sqrt K)`.
Per sample, the variance dominates the target MSE (the JK/DM/plug-in logit MSEs agree within 11% (Gaussian) and 2.4% (Bernoulli) for `beta >= 0.1`). The bias still matters
because it **does not average out** over SGD steps.

### 2.4 Why the fixed-policy gradient removes the problem (PROVED)

`L(a; ell)` is affine in `ell`, so `E L(a; ell_hat) = L(a; ell)` for every `a`. SGD with the unbiased `G(ell_hat)` therefore targets the
stationary points of `L(.; ell)`. By A6.3(b) there is exactly one, `a*(ell)`. Regressing `a` onto plug-in targets `a*(ell_hat)`
instead converges to `E a*(ell_hat) != a*(ell)`. NUMERICAL (exp3, 2e5 steps, `beta = 0.2`, `sigma = 0.3`): SGD on `G` ends at max
logit error 0.027 (SGD noise), regression onto K = 1 plug-in targets at **0.78**. Use JK targets only when the gate is
distilled from closed-form targets.

---------------------------------------------------------------------------------------------------------------
## 3. Sampled-depth score-function estimators (item 3)

Halt at `L ~ q(a)`; the forward pass and the losses are only needed at depths `<= L`. Objective
`L(a) = E_{L~q}[C(L)]` with `C(L) = ell_L + beta log(q_L/p0_L)`, and
`grad = E[C(L) grad log q_L]` because `E[beta grad log q_L] = 0` (so the "+ ..." term may be added or dropped).
`d log q_L / d a_l = -lam_l [l < L] + mu_l [l = L < P]`.
`log(q_L/p0_L) = sum_{j<L} rho^c_j + [L<P] rho^s_L`, where `rho^c_j = softplus(a0) - softplus(a_j)` and `rho^s_j = softplus(-a0) - softplus(-a_j)`.

**Standing assumption (A).** The halting coins are independent of the loss noise field and of each other. The noise field may be
shared across depths and across draws.

### 3.1 Estimators

**SV (stop-value baseline, per step).** For `l = 1..P-1`:

    g_l = lam_l 1[L > l] ( ell_hat_l - ell_hat_L + beta (a_l - a0) - beta R_{l+1}(L) ),
    R_{l+1}(L) = sum_{j=l+1}^{min(L,P-1)} rho_j,   rho_j = rho^c_j (j < L),  rho_L = rho^s_L (L < P).

This is the per-step score function for the stop/continue coin at depth `l`, using the observed stop value
`Q^s_l = ell_hat_l + beta log(lam_l/lam0)` as the baseline.

**LOO-K (trajectory level).** `L_1..L_K` i.i.d. from `q`, sharing the forward pass. `C_k = ell_hat_{L_k} + beta log(q_{L_k}/p0_{L_k})`,
`g = (1/K) sum_k (C_k - b_k) grad log q_{L_k}`, `b_k = mean_{j != k} C_j`. Losses are needed only at the distinct `L_k`.

**Theorem H3.4 (PROVED).** Under (A):
(a) `E g_SV = G(ell)` exactly, for any cross-depth noise correlation.
(b) `E g_LOO = G(ell)` exactly, including when the K draws read one shared noise field.
(c) The inclusive-mean baseline `b = mean_j C_j` gives exactly `(1 - 1/K) g_LOO`: a rescaling, not a change of direction.
(d) Exact second moment of SV:

    E|g_SV|^2 = sum_{L=2}^{P} q_L sum_{l=1}^{L-1} lam_l^2 [ d_l(L)^2 + Sigma_ll + Sigma_LL - 2 Sigma_lL ],
    d_l(L) = ell_l - ell_L + beta(a_l - a0) - beta R_{l+1}(L),     Var_SV = E|g_SV|^2 - |G|^2.

*Proof.* (a) `Pr(L > l) = S_{l-1} mu_l`. Given `L > l`, the coins are independent of the noise, so `E[ell_hat_l | L>l] = ell_l`. The remaining
cost-to-go `C_{l+1} = ell_hat_L + beta R_{l+1}(L)` has, by linearity and (A), conditional mean `V_{l+1}(ell)`: the policy value from depth
`l+1`, computed under the coins' own law with `ell` replacing `ell_hat`. Hence `E g_l = S_{l-1} mu_l lam_l (ell_l - V_{l+1} + beta(a_l - a0))`, which is A6.3(b).
(This is the score-function form with `d log(1-lam)/da = -lam` and the action-independent baseline `Q^s_l`. That baseline is admissible because the
coin at `l` is independent of `ell_hat_l`. The `log` terms of steps `< l` are causally dropped.)
(b) Lemma B0 of THM-E2 with `c = 1`: `b_k` is a function of `(L_{-k}, eps)`, which is independent of `L_k`, so
`E[b_k grad log q(L_k)] = E[b_k] E[grad log q(L_k)] = 0`. Also `E[C_k grad log q(L_k)] = E_L[(ell_L + beta log(q_L/p0_L)) grad log q_L] = G` because `eps` is independent of `L_k`.
(c) `C_k - Cbar = (K-1)(C_k - b_k)/K`. (d) Given `L`, `g_l` is `lam_l (d_l(L) + eps_l - eps_L)` for `l < L` and 0 otherwise. ∎

Biased variants to avoid: any baseline that reads the sample's own `L_k` or its own `C_k` (THM-E2 Cor 0(iii)). Coins that see the
loss noise (for example, a gate fed the sampled continuation) violate (A).

NUMERICAL (exp4): SV exact mean minus `G` is 2.8e-17. SV Monte Carlo bias is 0.94 SE. LOO-4 bias is 1.5e-3 of `|G|` (4e5 samples).
The inclusive baseline ratio is 0.75 (theory 0.75), up to Monte Carlo noise on small coordinates.

### 3.2 Variance against the pathwise estimator, as a function of E[L]

Pathwise needs all P depths: cost `P (C_F + C_l)`. SV costs `E[L] (C_F + C_l)`. LOO-K costs `E[max_k L_k] C_F + E[#distinct L_k] C_l`.
Let `r = C_l/C_F`. For the per-depth LM head, `r = (2HM + 5M)/(24H^2 + 2NH)` is 1.6 to 9.2 for H in {2048, 4096, 6656} and
M in {131072, 262144}. For sampled-continuation rewards, `r >> 1`.

* **Without loss noise, pathwise has zero variance**, while SV and LOO keep the policy-sampling variance. So `Var_SV / Var_PW -> infinity` as `Sigma -> 0`.
* **With noise**, the comparison is `Var_PW P` against `Var_SV E[L]` (forward units; the `(1+r)` factor is common to both).

Cost-normalised efficiency `Var x cost` (exp4; `ell = 2*0.6^l`, `beta = 0.2`, constant gates `a_l = c`, `sigma = 0.3`, `r = 0`; bold marks the winner):

| P | E[L] | rho | PW | SV | LOO-4 | SV/PW |
|---|---|---|---|---|---|---|
| 8 | 1.22 | 0 / 0.8 | **2.8e-2** / **5.6e-3** | 1.5e-1 / 1.2e-1 | 6.7e-2 / 5.6e-2 | 5.3 / 22 |
| 8 | 4.39 | 0 / 0.8 | **5.9e-2** / **1.2e-2** | 1.1e-1 / 4.3e-2 | 3.2e-1 / 1.9e-1 | 1.9 / 3.6 |
| 16 | 5.26 | 0 / 0.8 | **1.1e-1** / **2.2e-2** | 1.7e-1 / 6.4e-2 | 5.3e-1 / 3.1e-1 | 1.6 / 3.0 |
| 48 | 2.00 | 0 / 0.8 | 4.8e-1 / **9.6e-2** | 2.5e-1 / 1.8e-1 | **2.4e-1** / 1.8e-1 | 0.52 / 1.8 |
| 48 | 5.48 | 0 / 0.8 | 3.2e-1 / **6.4e-2** | **1.9e-1** / 7.6e-2 | 6.0e-1 / 3.6e-1 | 0.61 / 1.2 |
| 48 | 19.0 | 0 / 0.8 | **1.0e-1** / **2.0e-2** | 9.7e-1 / 8.6e-1 | 6.7 / 5.9 | 9.6 / 42 |

Values are at `r = 0`. The winners are the same at `r = 3` and `r = 100`, except an SV / LOO-4 tie at P = 48, E[L] = 5.48, `r = 100`.
Reading (NUMERICAL): pathwise with common random numbers wins all 12 `rho = 0.8` configurations at every `r`. Sampled-depth
estimators win only with independent per-depth noise and `E[L]/P <= 0.12` (P = 48, E[L] <= 5.5), and then by at most 2.5x. The SV
variance is largest when the coins are most random (`lam ~ 1/2`; E[L] = 1.2 to 2 here). It does not fall uniformly with E[L]:
at P = 48 it is 5.1e-2 at E[L] = 19 against 3.5e-2 at E[L] = 5.5.
**Rule:** compute both exact variances (`tr(J Sigma J^T)` and H3.4(d), O(P^2) scalars, `Sigma` from the K samples) and pick the smaller
`Var x cost`. Otherwise default to pathwise with common random numbers. In training the backbone gradient under sampled depth is
`grad_theta ell_hat_L`, which is unbiased for `sum_l q_l grad_theta ell_l` (A6.3(a)) because `L ~ q`.

---------------------------------------------------------------------------------------------------------------
## 4. Rounded states (item 4)

Let `u = 2^-8` ((1,8,7) round to nearest) and `u32 = 2^-24`. All arithmetic is in fp32; only the per-depth state is stored rounded.

**Z-form, normalised (recommended).** `m_l = min_{j>=l} ell_j` (fp32, recomputable from `ell`, not stored), `x_l = e^{-(ell_l - m_l)/beta}`,
`y_l = e^{-(m_{l+1} - m_l)/beta}`, `Z_P = 1`,
`Z_l = lam0 x_l + (1 - lam0) y_l Z_{l+1}` with `Z_l in (0, 1]`, stored as `Zhat_l = rn187(.)`. Then `W_l = m_l - beta log Z_l` and
`a*_l = a0 - (ell_l - m_{l+1})/beta - log Z_{l+1}`. This is the flash-softmax running-max trick, so nothing underflows for
`(P-l) log(1/(1-lam0)) < 87`.

**Theorem H3.5 (PROVED to first order in u).** Let `rho_l = |Zhat_l - Z_l|/Z_l` and `eta = u/(1-u) + 6 u32`. Then
`rho_l <= (1 - lam*_l) rho_{l+1} + eta`, so

    rho_l <= eta E_{q^(l)}[L - l + 1],   |What_l - W_l| <= beta rho_l + O(u32 |W_l|),
    |ahat*_l - a*_l| <= eta E_{q^(l+1)}[L - l] + O(u32(|a*_l| + 1))     (independent of beta).

`E_{q^(l)}[L - l + 1] <= P - l + 1`. In the infinite horizon (A6.5(a), contraction `1 - lam0`), the absolute floor is
`|dZ| <= eta_abs/lam0`, which is the lead's `eta/(1 - gamma)` with `gamma = 1 - lam0`. The relative form above is sharper: the contraction
factor is the *optimal* continuation probability `1 - lam*_l`, and its sum is the expected remaining Gibbs depth.

*Proof.* A relative perturbation `delta` of `Z_{l+1}` changes `Z_l` by the relative amount `delta (1-lam0) y_l Z_{l+1}/Z_l = delta (1 - lam*_l)`
(A6.2: `1 - lam*_l = (1-lam0) Z_{l+1} e^{...}/Z_l`). Forming `x, y` costs `<= 2 u32` relative error each (exp plus the subtraction scaled by `1/beta`), the products and
sum `<= 3 u32`, and the store `u/(1+u) <= u/(1-u)`. Unroll: `sum_{j>=l} prod_{i=l}^{j-1}(1 - lam*_i) = sum_{j>=l} S^(l)_{j-1} = E_{q^(l)}[L - l + 1]`.
`W` and `a*` are `log` of `Z`, so a relative error becomes an absolute one. ∎

**W-form (log space) stored in (1,8,7), recentred.** Errors propagate with the same factor `1 - lam*_l`, but each store costs
`u Wtil_l` (`Wtil = W - min ell >= 0`). So `|da*_l| <= (u/beta) sum_{j>l} S^(l+1)_{j-1} Wtil_j`, which is worse than the Z-form by
`~Wtil/beta` and unbounded as `beta -> 0`. The bound is non-expansive per step (THM-F1 Thm 9.2).

NUMERICAL (exp5, 3000 instances, P in {8, 16, 48}, `beta in [0.01, 3.2]`, `a0 in [-4, 2]`, three loss shapes):

| storage | max logit error | median | worst cell |
|---|---|---|---|
| Z-form (1,8,7) | 0.099 | 0.0041 | P = 48, `beta < 0.1` |
| W-form (1,8,7) | 7.60 | 0.0076 | P = 48, `beta < 0.1` (median 16x the Z-form error) |
| W-form fp32 | 1.1e-4 | | |

Measured / H3.5 bound: at most 0.92 for logits and 0.92 for `W_l`. The W-form is slightly better only for `beta >= 1` (W/Z ratio 0.3 to 0.6).
F1 example (`beta = 0.2`, P = 8, `lam0 = 0.3`, `E_{q*}[L] = 6.0`): Z-form logit error 0.0023 against the a priori 1.2 quoted in THM-F1 §8.
**Rule:** run the P-scalar recursion in fp32 registers. If a tape is needed, store `Zhat` in (1,8,7) (2 bytes per depth per token)
and recompute `m_l` from `ell`. The gate-logit error is then `<= u (P - l)`, and `<= 0.1` measured at P = 48.

---------------------------------------------------------------------------------------------------------------
## 5. Cost model and guard (item 5)

Per token: block `C_F = 24 H^2 + 2 N H` (QKV+O `8H^2`, 4x MLP `16H^2`, causal-average attention `2NH`). Gate `C_g = 2H + 4`.

| N | g at H = 2048 | 2880 | 4096 | 6656 |
|---|---|---|---|---|
| 1024 | 3.9e-5 | 2.8e-5 | 2.0e-5 | 1.2e-5 |
| 4096 | 3.5e-5 | 2.6e-5 | 1.9e-5 | 1.2e-5 |
| 32768 | 1.8e-5 | 1.5e-5 | 1.2e-5 | 8.9e-6 |

The gate overhead `g = C_g/C_F` is negligible everywhere: break-even `E[L]/P = 1/(1+g) >= 0.99996`. **The binding cost is tile
granularity.** A `BLOCK_M`-row tile runs until its last token halts.

**Proposition H3.6 (PROVED; exact expectations).** With i.i.d. per-token halting laws `q` and `S_{l-1} = Pr(L >= l)`:
* no compaction: `T_B/N = E[max of B_M iid L] = sum_{l=1}^P (1 - (1 - S_{l-1})^{B_M})`;
* compaction of active rows before each depth: `T_B/N = sum_l ceil(N S_{l-1}/B_M) B_M / N <= E[L] + P B_M/N`.

Guarded per-token cost in `C_F` units: `C_halt = (T_B/N)(1 + g + kappa_c) + kappa_kv (P - E[L])`. Here `kappa_c` is the
compaction gather cost per active row and depth, and `kappa_kv` is the KV fill for halted tokens in a causal decoder
(`~4H^2/C_F <= 1/6`; 0 for per-sequence halting or encoders). **Guard:** `use_gate iff C_halt < P`, otherwise run fixed depth.
The cost is then `min(C_halt, P) <= P`, so there is zero regression at N = 1024 by construction.
Sufficient closed form (compaction, `kappa = 0`): **`E_q[L] <= P (1 - g - B_M/N)`**. Proof: `(E[L] + P B_M/N)(1+g) <= P(1-g)(1+g) < P`.
With `B_M = 128` the tile term is 0.125 at N = 1024 and 0.004 at N = 32768.

NUMERICAL (exp6; `q` = geometric with hazard `lam`, truncated at P), as a fraction of fixed-depth cost:

| P | lam | E[L]/P | no compaction B=16 / 64 / 128 | compaction B=128, N=1024 / 32768 |
|---|---|---|---|---|
| 8 | 0.3 | 0.393 | 0.943 / 0.999 / 1.000 | 0.422 / 0.395 |
| 16 | 0.3 | 0.208 | 0.613 / 0.821 / 0.905 | 0.273 / 0.210 |
| 48 | 0.3 | 0.069 | 0.208 / 0.288 / 0.328 | 0.174 / 0.073 |
| 48 | 0.1 | 0.207 | 0.658 / 0.872 / 0.945 | 0.284 / 0.209 |

Without compaction the saving disappears at P = 8 for `B_M >= 64`. With compaction it reaches `E[L]/P` up to `P B_M/N`.
`halting_cost` in impl/f1 models only the `B_M = 1` row.

---------------------------------------------------------------------------------------------------------------
## 6. Status

| claim | status |
|---|---|
| H3.1 affine gate gradient, `J 1 = 0`, unbiased under any correlation, `Cov = J Sigma J^T`, CRN factor `(1-rho)` | PROVED + numerical |
| H3.2 exact plug-in bias law, sign, uniform / Gaussian / second-order bounds, logit bias toward continuing | PROVED + numerical |
| H3.3 JK correction bounded uniformly in `beta`; DM unbounded as `beta -> 0` | PROVED; MSE / bias comparison NUMERICAL (JK ~ plug-in in one-shot MSE; persistent logit bias 2.6x to 27x lower over the grid: 3.8x at `beta = 0.05`, 15x at `beta = 0.2`, K = 4) |
| Blanchet–Glynn unbiased, 4.41 expected samples, infinite cost variance | PROVED (standard); 5–17x worse MSE NUMERICAL |
| SGD on `G(ell_hat)` converges to `a*(E ell_hat)`; plug-in regression does not | PROVED (stationarity) + numerical |
| H3.4 SV and LOO-K unbiased (shared noise allowed), inclusive baseline = `(1-1/K)` LOO, exact SV second moment | PROVED + numerical |
| estimator efficiency ranking against E[L] | NUMERICAL (grid in §3.2); the decision rule itself is exact |
| H3.5 Z-form relative floor `eta E_{q^(l)}[remaining depth]`, `beta`-free logit bound | PROVED to first order in u; bound/measured <= 0.92 |
| H3.6 tile-granular cost, guard, sufficient `E[L] <= P(1 - g - B_M/N)` | PROVED; table numerical |
| Open | rigorous (not first-order) Z-form bound; closed-form LOO-K variance under a shared noise field; residual JK bias at `sigma/(beta sqrt K) >> 1` |

---------------------------------------------------------------------------------------------------------------
## 7. Reconciliation with prior art, h3-precision and h3-impl (added after the wave-2 reports)

**Prior art** (`notes/coord-4/literature/prior_art_w2_H3_G6_H6.md`):
* KNOWN: PonderNet (arXiv 2107.05407, Eq. 3): expected per-step loss plus `beta KL` to a geometric prior with exact gradients.
  The soft-Snell recursion, the Gibbs law `q*` and `dW_1/d ell = q*` are elementary corollaries; do not claim them.
  Both the exact full-depth expectation (Ouro 2510.25741) and sampled depth with REINFORCE (RL-Halting 2606.29983; RLOO with an exit penalty, 2603.21376) are used.
* KNOWN building blocks for §2.2: Rhee–Glynn 2015 and Blanchet–Glynn WSC 2015 (unbiased `f(E X)`; used in §2.2),
  SUMO (Luo et al., ICLR 2020; possibly infinite variance), Shi–Cornish AISTATS 2021 (finite-variance MLMC), Nowozin ICLR 2018
  (jackknife variational inference: jackknife of the K-sample log-mean; our JK is the same construction applied to `W`).
* KNOWN (2026): arXiv 2610.32246, "average depth overstates the saving in batched runs". This is the no-compaction row of H3.6:
  `E[max over B_M of L]`, i.e. the batch-max depth for a synchronous batch.
* NOT FOUND, so this is what H3 contributes: gate gradients when the per-depth losses are noisy samples. That covers H3.1 (affine `G`, `J 1 = 0`,
  the common-random-numbers factor `1 - rho`), the exact bias law H3.2 with its direction (toward continuing), the `beta`-uniform jackknife bound H3.3,
  the fact that SGD on `G(ell_hat)` removes target bias (§2.4), SV/LOO unbiasedness under (A) with an exact SV second moment (H3.4),
  and the `beta`-free logit floor H3.5.

**Precision** (`notes/coord-4/h3_precision.md`, checks in `verify/h3_precision_checks.py`). These agree with H3.5 and supersede it:
* Lemma 1 there is the exact form of the H3.5 step (the relative factor is `1 - lam*_l`, not `1 - lam0`).
* Theorem Z1 makes H3.5 rigorous: `|dW_l|/beta <= R/(1-R)`, `R = eta_Z N_l (1+c)^{P-l}`, `N_l = E_{q*}[remaining depth] <= min(P-l+1, 1/(1-kappa))`
  with `kappa` from A6.5(b). This is the PROVED version; H3.5 remains its first-order specialisation.
* The A6.5(a) floor `eta/lam0` bounds only `|dZ|` and does not control logits. §4 agrees.
* W-state (Theorem W1): the per-step `eta = u(Delta/beta + L0) + 2 kappa1` carries the `1/beta` amplification measured in §4.
* Stochastic rounding (Theorem Z2): the error is zero-mean in Z with RMS `<= u sqrt(N2)`, so it acts as extra Monte Carlo noise.
  Switch the state to fp32 when `K > K*_SR/10`, `K*_SR = (sigma/beta)^2/(u^2 N2)`. Round-to-nearest gives a bias that does not average over a batch.

**Implementation alignment** (`impl/h3_stochastic_soft_snell.py`):
* Same definitions throughout, with the sample axis K first everywhere (impl, 36 tests). The impl's `soft_snell` is the loop-free reverse log-add-exp scan: `W_l = -beta(R_l + (l-1) L1)` and
  `a*_l = g_l - R_{l+1}`, which equal A6.2 because `a0 = L1 - L0`.
  `stopvalue_gate_grad` = SV, `score_function_grad(baseline="loo")` = LOO-K, and `snell_target_biascorr` = JK (default) / DM with
  the per-depth law `q^(l)`.
* The impl's (1,8,7) mode recentres by the *global* minimum, with range guard `Delta/beta + L0 <= Z_RANGE`, and picks Z or W per row by the smaller
  computed floor. That is consistent with §4 (W-state is slightly better at `beta >= 1`). The suffix-minimum normalisation of §4 is an optional
  refinement that removes the range guard.
* `loo_togo` (per-depth LOO among the other halts that reached depth `j`) is unbiased by Lemma B0, since its baseline uses only other halts.
  It does **not** dominate total-cost LOO: the impl measured it better at P = 6 and up to 6.6x worse at P = 48.
* Estimator efficiency: in the impl's benchmark (vocabulary head at 2.67 blocks), `Var x cost` relative to pathwise is 1.8x to 4.1x for SV,
  2.2x to 212x for LOO-K and 2.2x to 1388x for `loo_togo`. SV is the best sampled-depth option and needs no K. The §3.2 grid has
  pathwise ahead in 21 of 24 configurations. The sampled-depth wins are confined to independent per-depth noise, P = 48 and `E[L]/P <= 0.12`, by at most 2.5x.
  The two grids are consistent. Default: pathwise with common random numbers.
* Measured bias cut of JK / DM at K = 4, `sigma ~ beta` (impl): 23x (-1.57e-2 down to 6.8e-4). §2.2 measured 15x at `beta = 0.2`, `sigma = 0.3`.
* Guard: the impl's `halting_guard` is a roofline with compaction (rows `N P(tau >= l)` padded to `block_m`), i.e. the compaction row of H3.6.
  For synchronous batches without compaction, the active-tile count at depth `l` is `(N/B_M)(1 - (1 - S_{l-1})^{B_M})` (H3.6, 2610.32246).
