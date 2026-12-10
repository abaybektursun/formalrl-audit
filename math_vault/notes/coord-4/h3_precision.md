# H3 precision: how to store the soft-Snell halting state in (1,8,7)

Checks: `verify/h3_precision_checks.py` (`run_all()`, 0.5 s; 8 check functions). Tables: `scratch/coord-4/h3-precision/tables.py`.
Arithmetic is binary32 (u = 2^-24). Storage is (1,8,7) with u_s = 2^-8. The worst relative storage error is
u_st = u_s/(1+u_s) for RN and < 2^-7 for SR. SR is unbiased with relative variance at most u_s^2.
All errors are in **logit units**: |dW|/beta for the state, and |da| for the gate logits a*_l = a0 + (W_{l+1} - ell_l)/beta.
Notation: m = min ell, e_l = ell_l - m, Delta = max ell - m, L0 = -log lam0, L1 = -log(1-lam0),
lam*_l = sigma(a*_l), and S*_{l->k} = prod_{j=l}^{k-1}(1 - lam*_j). The bounds assume numpy binary32 exp, log and log1p
are within 4 ulp (c_f = 4).

## 0. Recommendation (for `h3-impl`)

| per-token r = Delta/beta + L0 | store | per-step logit error | why |
|---|---|---|---|
| r <= 1 | w = W - m in (1,8,7), SR | u_st * r <= u_st | absolute W error u_s*w is below beta*u_s |
| 1 < r <= 80 (`Z_GUARD`) | Z~ = exp(-(W - m)/beta) in (1,8,7), **SR** | u_st (no 1/beta) | the 8 exponent bits hold the integer part of log Z exactly |
| r > 80, or K > K_fp32 (Section 3) | w = W - m in **binary32** (the current F1 softmin form) | u (r + L1) + 2 kappa1 | Z~ underflows; w in (1,8,7) loses u_s*r per step |

The Z~ recursion, all in fp32 with a store after every step:
`t_l = exp(-(e_l/beta + L0))`, `Z~_P = st(exp(-e_P/beta))`, `Z~_l = st(t_l + (1-lam0) Z~_{l+1})`.
Logits: `a_l = (a0 - e_l/beta) - log Z~_{l+1}`. Loss value: `W_1 = m - beta log Z~_1`.
**Compute q\* as a binary32 softmax of `log p0(l) - e_l/beta`.** It needs no state and has measured |dlog q| <= 3.5e-5.
Do not compute q* as a product of stored hazards: that route accumulates sum_{j<=l}|da_j|, measured up to 0.043 at P = 48.
Never store raw W or raw Z. Raw W loses u_s|W|/beta per step. Raw Z is non-finite once |ell|/beta > 88 (checked).

## 1. Statements and proofs

**Lemma 1 (exact propagation in Z).** Suppose Z_{l+1} is replaced by Z_{l+1}(1+rho) and the step is exact. Then Z_l becomes
Z_l(1 + (1-lam*_l) rho). *Proof.* Z_l = lam0 e^{-e_l/beta} + (1-lam0)Z_{l+1}, and (1-lam0)Z_{l+1}/Z_l = 1-lam*_l (A6.2). ∎
So the propagation factor is **1-lam*_l** in logit units for both forms, and it is linear in Z. A6.5(b) gives
sup_l(1-lam*_l) <= kappa = (1-lam0)/((1-lam0) + lam0 e^{-Delta/beta}).

**Theorem Z1 (running bound for Z~).** Let z_l = Z~_l(1+rho_l) and define
- alpha_l = e^{gam_4(e_l/beta + L0)}(1+gam_cf) - 1, the error of t_l;
- R_P = (1+u_st)(1+alpha_P) - 1;
- R_l = (1+u_st)(1+u)[1 + lam*_l alpha_l + (1-lam*_l)((1+R_{l+1})(1+u)^4 - 1)] - 1.

Then |rho_l| <= R_l, |dW_l|/beta <= -log(1-R_l), and
|da_l| <= (1+gam_cf)(-log(1-R_{l+1})) + gam_{cf+3}(|log Z~_{l+1}| + 2e_l/beta + 2|a0| + |a*_l| + 1 + ...).
*Proof.* z_l = (1+sigma_l)(1+d_2)[t_l(1+alpha) + (1-lam0)(1+d_0) z_{l+1}(1+d_1)], with |sigma_l| <= u_st and
|d_i| <= u. The factor (1+u)^4 also absorbs one possible binary32 underflow (abs. error 2^-150 <= u Z~_l once r <= 80).
Divide by Z_l and use Lemma 1. Everything is nonnegative, so no cancellation occurs. For the logits,
|log z - log Z| <= -log(1-R), and the remaining three binary32 operations and the log account for the gam term. ∎

**Corollary Z1 (P-step bound and floor).** Let eta_Z = u_st + alpha_max + 6u and c = u_st + 5u. Let
N_l = sum_{k>=l} S*_{l->k} = E_{q*}[remaining depth from l]. Then

    |dW_l|/beta <= R/(1-R),   R = eta_Z N_l (1+c)^{P-l},   N_l <= min(P-l+1, 1/(1-kappa)).

The floor is eta_Z/(1 - kappa(1+c)) as P -> infinity. The A6.5(a) factor 1-lam0 bounds only the **absolute** Z error:
|z - Z~|_inf <= (u_st + 8u + alpha)/(lam0 - 5u), the "eta/(1-gamma)" floor with gamma = 1-lam0. Since logit error = |dZ|/Z
and Z~ can be as small as e^{-80}, that floor does not control the logits. Use N_l instead.
Constants for RN: P = 8, 16, 48 give 0.032, 0.067, 0.23. The closed form is 1.03 to 1.45 times the running bound (measured).

**Theorem Z2 (SR).** With SR stores and binary32 errors ignored, 1+rho_1 is multi-affine in the independent zero-mean
sigma_l. Hence E[z_1] = Z~_1: the Z form is exactly unbiased, and the logits carry only O(u_s^2) bias. Moreover
Var(rho_l) <= V_l, where V_l = v + (1+v)(1-lam*_l)^2 V_{l+1}, V_P = v = u_s^2.
So RMS <= u_s sqrt(N2), with N2 = sum_k (S*_{1->k})^2 <= min(P, 1/(1-kappa^2)), giving 0.011, 0.016, 0.027 at P = 8, 16, 48.
*Proof.* Expand the product; E[(1+sigma)^2] = 1 + Var(sigma). ∎ Measured RMS/bound is at most 0.95.

**Lemma W1.** softmin_beta(x+a', y+b') - softmin_beta(x,y) = -beta log(lam* e^{-a'/beta} + (1-lam*) e^{-b'/beta}).
Over |a'| <= beta A and |b'| <= beta B, the largest absolute value is beta G, where
G = max(log(lam* e^A + (1-lam*) e^B), -log(lam* e^{-A} + (1-lam*) e^{-B})). This G is at most A, B, and (lam* A + (1-lam*)B) e^{max(A,B)}.

**Theorem W1 (running bound for w).** Let A_l = gam_4(e_l/beta + L0) and B_l = D_{l+1}/beta + gam_3((w_{l+1}+D_{l+1})/beta + L1).
Define D^pre_l = beta G(lam*_l; A_l, B_l) + (1+u)beta kappa1 + u(w_l + D^pre) (kappa1 = 8.2u from P9 Thm 9.2), and
D_l = D^pre_l + u_st(w_l + D^pre_l). Then |dw_l| <= D_l and |da_l| <= (1+gam_2)(A_l+B_l) + gam_2|a*_l|.
In closed form (valid while E_max <= 1):

    |dW_l|/beta <= e N_l [u_st (Delta/beta + L0) + 2 kappa1 + 8u (Delta/beta + L0 + L1)].

Note the u_st Delta/beta term. The gate logit amplifies the stored-W error by 1/beta, because w <= Delta + beta L0
is stored with relative precision. At Delta/beta = 1e3 the error is >= 1 logit unit (asserted).

**Proposition R (range).** For l < P, Z~_l lies in [e^{-(Delta/beta + L0)}, 1], since m <= W_l <= ell_l + beta L0.
Hence Z~ stays (1,8,7)/binary32-normal iff r <= 126 ln 2 = 87.3. The guard 80 leaves margin for the factor (1-lam0) >= 1e-3.
Measured: finite at Delta/beta = 60 and 80 and non-finite at 120 (asserted); every guarded instance of the check grid (3264 of 4992) is finite.

**q\*.** (i) The binary32 Gibbs softmax has |dlog q_l| <= 2 eps_g + gam_{cf+P+4}(3 + log P), with
eps_g = gam_4 max(|log p0| + e/beta). It is independent of the storage. (ii) Via stored hazards, |dlog q_l| <= sum_{j<=min(l,P-1)}|da_j|,
because log q_l = -sum_{j<l} sp(a_j) - sp(-a_l) and softplus is 1-Lipschitz. TV = sum q|e^{dlog q}-1|.

## 2. Measured worst |da| (64 random ell per cell, lam0 in [1e-3, 0.999], beta in {1e-3, 1, 1e3})

| P | Delta/beta | w (1,8,7) RN | w SR | **Z~ RN** | **Z~ SR** | w fp32 |
|---|---|---|---|---|---|---|
| 8 | 1e-2 | 1.2e-4 | 1.4e-4 | 5.1e-3 | 8.2e-3 | 7.6e-7 |
| 8 | 10 | 4.5e-2 | 8.4e-2 | 9.9e-3 | 1.5e-2 | 1.7e-6 |
| 8 | 80 | 0.47 | 0.43 | 1.1e-2 | 1.5e-2 | 1.2e-5 |
| 8 | 1e3 / 1e6 | 4.3 / 2.0e3 | 4.7 / 3.7e3 | inf | inf | 1.3e-4 / 0.11 |
| 48 | 1e-2 | 2.6e-4 | 2.4e-4 | 6.8e-3 | 7.2e-3 | 8.0e-7 |
| 48 | 10 | 7.9e-2 | 9.4e-2 | 4.2e-2 | 3.4e-2 | 3.3e-6 |
| 48 | 80 | 0.79 | 0.72 | 4.3e-2 | 4.2e-2 | 1.7e-5 |
| 48 | 1e3 / 1e6 | 14 / 2.1e3 | 14 / 4.0e3 | inf | inf | 1.7e-4 / 0.17 |

The full grid behind `check_worst_case_bounds` covers beta in [1e-3, 1e3] (13 values), 6 values of lam0, spreads
{1e-3, 1, 30, 1e3}, P in {8, 16, 48}, offsets up to ±1e3, and RN, SR and fp32 storage. Over that grid, the measured
error divided by the running bound is at most 0.99 for w and 0.98 for Z~.
**Safe beta ranges** (target |da| <= 0.05):
- Z~ (1,8,7): the guard requires beta >= Delta/(80 - L0); the target holds for P <= 16 at RN worst case, and for P = 48
  as SR RMS (0.027).
- w (1,8,7): safe only while beta >= Delta/(0.05/(u_s N) - L0), meaning Delta/beta < 1.6 at P = 8. Outside that it is never the right choice.
- w fp32: safe while Delta/beta <~ 1e4 (error 1.3e-4 to 1.8e-3 there). At Delta/beta = 1e6 even fp32 gives 0.1 to 0.17.
  That error is inherent: the fp32 input ell itself carries u|ell|/beta.

## 3. Noisy ell_hat (K samples per depth, per-sample std sigma)

W_{l+1} depends only on ell_{j>l}, so **Var(a*_l) >= sigma^2/(K beta^2)** holds exactly. The Z~-SR rounding has RMS at most
u_s sqrt(N2_{l+1}) and is zero-mean, so it acts as extra MC noise with an equivalent sample count

    K*_SR = (sigma/beta)^2 / (u_s^2 N2),   N2 <= min(P, 1/(1-kappa^2)).

For P = 8, 16, 48 this is 8192, 4096, 1365 at sigma/beta = 1; 82, 41, 14 at 0.1; and 8.2e5, 4.1e5, 1.4e5 at 10.
Rounding dominates once K > K*_SR. **Switch to fp32 state when K > K_fp32 = K*_SR/10 = 6554 (sigma_hat/beta)^2/min(P, 1/(1-kappa^2))**,
which keeps the extra RMS from rounding below 5%. Asserted at K = K*/4: the rounding RMS is at most 0.35 times the measured MC std.
RN is worse at batch level. Its error is a deterministic bias that does not average over tokens.
Measured on 8192 near-identical tokens: the batch-mean logit error is 4.6e-3 for RN and 9.5e-5 for SR.
For a batch-averaged gate gradient, RN dominates once K > (sigma/beta)^2/(N_tok u_s^2 N_l^2), which is about 1 at
N_tok = 1024, P = 8 and sigma/beta = 1. Hence: **SR is required for training, and RN is acceptable only for per-token inference.**
W_1 (the loss value) has MC std sigma||q*||_2/sqrt(K). Its gradient weights q* come from the state-free softmax, so
storing the state never biases grad_theta W_1.
