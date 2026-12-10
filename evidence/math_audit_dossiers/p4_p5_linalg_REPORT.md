# Papers P4 & P5 Comprehensive Mathematical & Numerical Audit Report
## Minimax Odd-Polynomial Polar Orthogonalization (`THM-B1`, `THM-B2`), Sub-3-GEMM Semiseparable Contractions & `THM-A1 §8.6` Errata, plus Vault Families A, B, F, I

**Audit Date:** 2026-12-10  
**Scope:**
- **Paper P5 (`THM-A1` + Errata):** `Wave1/{Core,Statements,Proofs}/A1.lean`, `Wave2/{Statements,Proofs}/P5_TwoProductRounding.lean`, `THM_A1_8_6_ERRATA.md`, and Vault Family A (`THM-A1..A12`, `KILL-A*`).
- **Paper P4 (`THM-B1`, `THM-B2`):** `Wave2/{Statements,Proofs}/P4_MinimaxPolar.lean`, `Wave3/{Statements,Proofs}/Q5_ShiftedGramPolar.lean`, live production wiring in `halo-wt-ft-inkling/halo/optimizers/{spectral_polar.py,muon.py}`, and Vault Family B (`THM-B1..B16`, `KILL-B*`).
- **Adjacent Families Audited:** Family F (`THM-F1`, `THM-F6`, `KILL-F*`) and Family I (`THM-I1..I5`, `KILL-I*`).
- **Safety Compliance:** `/home/ubuntu/halo-scratch/` and `/home/ubuntu/projects/` treated strictly read-only. All independent verification scripts, logs, and JSON data written to `/home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p4_p5_linalg/`.

---

## Executive Summary & Headline Findings

| Audit Pillar | Result | Key Quantitative Verdict |
| :--- | :---: | :--- |
| **Lean 4.36.0 Formal Spine (P4 & P5)** | **10 / 10 PASS** | 100% SHA-256 match, `.olean` verified on disk, 0 `sorry`, 0 custom axioms (`[propext, Classical.choice, Quot.sound]` only), 100% `Meta.isDefEq` spec match in `CheckSpecs.lean`. |
| **`THM-A1 §8.6` Exact Rational Errata** | **100% CONFIRMED + SHARPENED** | Every rational number in `THM_A1_8_6_ERRATA.md` independently re-derived & exact: `1037/1441792` vs `69639609/94489280512` (`+2.470213%`) at $u_{32}=0$, `4563921134777/6192449487634432` (`+2.470655%`) at $u_{32}=2^{-24}$, unique box maximizer $\delta=(-u,+u,-u,+(u+u_{32}))$, $k^*: 22 \to 21$. **New insight:** leading omitted term is literally $+u^2$ (85.9% of the gap!). |
| **Pytest Suite (Families A, B, F, I)** | **954 / 968 PASS** *(955 / 968 isolated)* | **Family A:** 245/245 (100%). **Family I:** 229/229 (100%). **Family F:** 153/162 (8 `cvxpy` skips, 1 stale test tolerance in `test_geodesic_accuracy`). **Family B:** 328/332 isolated (1 multi-file `cost_table` import collision resolved in isolation; 4 BLAS-order floor-boundary tolerances on B10/B12/B14). |
| **Paper P4 BF16/FP8 Polar Stress Test** | **VALIDATED** | At $64\times 256$, $\kappa=10^2$ in BF16: Muon NS(H) = `3.20e-1`, Polar Express `S_H` = `3.50e-3`, `THM-B1 S_R` = **`2.38e-6`** (**1,470×** tighter than `S_H`, **134,000×** tighter than Muon NS!). At $\kappa=4096$: `G1-plain` = `1.015`, `T2-oza` = **`1.81e-4`** (**5,600×** gain). In FP8, $\kappa \ge 10^2$ explodes (`10^8..10^29`), confirming `THM-B1 Thm 2(5)` & `THM-B11`. |
| **NEW FINDING #1 (Live `ft-inkling`)** | **ACTIONABLE 921× BUG/SHARPENING** | `halo-wt-ft-inkling/halo/optimizers/spectral_polar.py:331-342` (`thin_polar_eigh`, called by live `nulled_polar_subspace` for $\min \le 64$) builds `gram` from BF16 `x_lowp` but applies $W$ to **unrounded FP32 `x_s`** — violating `THM-B2 Thm P1` Gram-consistency ($\omega_X \ne 0$)! Orthogonality degrades **`921×`** (`4.72e-6` → `4.35e-3`) for $\kappa \le 50$. |
| **NEW FINDING #2 (Vault `THM-F6`)** | **UNFIXED LIVE KILL** | `KILL-F6-fixed-lanczos-probe` is **STILL UNFIXED** in `impl/f6_extrapolation_certificate.py` (`seed=0` default at lines 90, 106, 130, 167, 219). Running the kill script reproduces `certified=True, rho_M_bound=0.546` on an **unstable** ($\rho(M)=2.0$) fixed point! |
| **NEW FINDING #3 (`THM-A1 §8.6` IEEE-754)** | **TIGHTER SCALAR WITNESS** | Full-FP32 extremal search for Prop B ($k=21$) attains $6.2861\times 10^{-4} = 2^{-10.636}$ at $(a^*, b^*)=(1.30542517, 1.00373077)$ — **3.1% higher** than HUNT-A's 16-bit search ($2^{-10.68}$), yet still strictly below $C_{\text{ms}}$ (`0.874×`) and $C_{\text{tight}}$ (`0.853×`) due to $21:1$ binade phase locking. |

---

## 1. Formal Lean 4.36.0 Verification Audit (Papers P4 & P5)

All 10 Lean theorems targeting **Paper P4 (6 theorems)** and **Paper P5 (4 theorems)** were read line-by-line, cross-checked against their vault source theorems, and verified for SHA-256 integrity, compiled `.olean` presence, `Meta.isDefEq` spec binding (`HaloUnified/Audit/CheckSpecs.lean`), zero `sorry`, and strict axiom whitelist (`[propext, Classical.choice, Quot.sound]`):

| Paper | Wave | Vault ID | Lean Declaration | SHA-256 / `.olean` | Lean vs. Vault Relationship |
| :---: | :---: | :--- | :--- | :---: | :--- |
| **P5** | Wave 1 | `THM-A1` | `Wave1.Proofs.A1.A1_PropB_Sterbenz` | MATCH / OK | Exact 3-term split, Sterbenz cancellation, tight bound, attainment at $(-u,+u,-u,+(u+u_{32}))$, strict `norm_num` proof $C_{\text{ms}}(21,2^{-8}) < C_{\text{tight}}(21,2^{-8},0)$. |
| **P5** | Wave 2 | `THM-A1` | `Wave2.Proofs.P5.P5_HiLoImpossibility` | MATCH / OK | **Stronger than vault:** holds for all real $b_0>0$ (not just $b_0\in\mathbb{F}_{24}$), explicit $a\in\mathbb{F}_{24}\cap[1,2)$ via first binade midpoint $\frac{257}{2}2^k$ forcing rel. error $>2^{-9}$. |
| **P5** | Wave 2 | `THM-A1` | `Wave2.Proofs.P5.P5_SterbenzExact` | MATCH / OK | General Sterbenz lemma on unbounded dyadic lattice $\mathbb{F}_p$ for all $p\ge 1$, $y/2 \le x \le 2y \implies x-y \in \mathbb{F}_p$. |
| **P5** | Wave 2 | `THM-A1` | `Wave2.Proofs.P5.P5_PropB_TightBound` | MATCH / OK | Independent Wave-2 proof of Prop B identity, tight bound, and exact attainment for all $k\ge 2, u>0, u_{32}\ge 0$. |
| **P4** | Wave 2 | `THM-B1` | `Wave2.Proofs.P4.P4_KKTGlobalOptimality` | MATCH / OK | **Stronger than vault:** generalizes `THM-B1 Prop 1(2)` to allow zero coefficients ($c_j=0$) via $\ell_1$ subgradient $|s_j|\le 1, s_j c_j = |c_j|$. |
| **P4** | Wave 2 | `THM-B1` | `Wave2.Proofs.P4.P4_StandardStallAndHorizon` | MATCH / OK | Exact stall iff ($g_j(\rho)\le \upsilon w_j$), constructive necessity via $s=1/(2j+1)$ (calculus-free!), cubic window $(\rho_-,\rho_+)$, horizon $\kappa_{\text{cert}}$, total collapse at $4\upsilon w_1\ge 1$. |
| **P4** | Wave 2 | `THM-B1` | `Wave2.Proofs.P4.P4_CentredQuadraticFloor` | MATCH / OK | **Non-asymptotic strengthening:** uses unrescaled $\mu=1$ cubic $p(x)=\frac32 x-\frac12 x^3$ to prove $1-r_R(4\upsilon^2)\le 4\upsilon^2$ for ALL $0<\upsilon\le 1/64$ with zero hidden $O(\upsilon)$ constants! |
| **P4** | Wave 3 | `THM-B2` | `Wave3.Proofs.Q5.Q5_OptimalCenteredShiftRatio` | MATCH / OK | **Upgrades vault:** adds exact finite-$\alpha$ maximizer $t^*=\sqrt{2(1-\alpha)}$, $G^*=1+(t^*-1)/\alpha$, $M^*=(3-\alpha-2t^*)/\alpha$ on top of $\varphi^*=\sqrt2-1$, plus greedy schedule optimality. |
| **P4** | Wave 3 | `THM-B2` | `Wave3.Proofs.Q5.Q5_CommutantLowerBound` | MATCH / OK | Closed $2\times 2$ circulant commutant algebra, Hadamard diagonalization, universal exact lower bound $\ge 214279/4194304 > 0.05$ over ALL $x,y\in\mathbb{F}_8$ at $(7/4, 49/32)$, attained at $(133/64,-152/64)$. |
| **P4** | Wave 3 | `THM-B2` | `Wave3.Proofs.Q5.Q5_GramPerturbationAndCertifiability` | MATCH / OK | Universal Gram lower bound $x/(1+x)$, optimal centering halving spread, exact two-sided threshold $\beta=\omega u_R/H_{\min}<1$ (using $E=-H_{\min}I$ for necessity), unconditional Tikhonov shift rescue $\mu=1/G^2$ and $\mu'=1/(G^2-1)$. |

*(Note: 5 additional Lean theorems for `THM-B9` live under Paper P3 — `Wave1.B9` and `Wave2.P3` — and directly certify the truncating tensor-core accumulation index $h_{\text{acc}}(K)$ inherited by `THM-B1`, `B2`, `B5`, and `B16`.)*

### Subtle Spec-vs-Manuscript Observations
1. **Lean `P4_CentredQuadraticFloor` vs. `THM-B1 §7 Thm 3(1)`:** The vault manuscript centers the cubic around $\mu=(l'+u')/2$, giving $F(e^*)=\frac72\upsilon^2 + \frac{45}{4}\upsilon^3 + O(\upsilon^4)$ ($\varepsilon_{\text{floor}}^R \le \frac74\upsilon^2$). Lean simplifies to $\mu=1$, giving $1 - r_R(4\upsilon^2) = \frac72\upsilon^2 + \frac{37}{2}\upsilon^3 + O(\upsilon^4) \le 4\upsilon^2$ for every $0 < \upsilon \le 1/64$ (verified slack $+4.994\times 10^{-5}$ at $\upsilon=1/64$) — **same leading coefficient $\frac72\upsilon^2$**, completely explicit without asymptotic $O(\upsilon)$ slack!
2. **Lean `Q5_OptimalCenteredShiftRatio` vs. `THM-B2 §3 Thm P2b`:** At $\alpha = \omega u/2 = 2^{-9}$ ($\omega=1, u=2^{-8}$), Lean's exact finite-$\alpha$ formula gives $G^* = 212.3699$ and net gain $M^* = 88.2602$ per segment, refining the manuscript's asymptotic $G^* \approx 0.83/(\omega u) \approx 212$, gain $\approx 88$.
3. **Lean `Q5_CommutantLowerBound` Attaining Set:** Exhaustive exact-rational enumeration over all $514^2 = 264{,}196$ pairs $(x,y) \in (\mathbb{F}_8 \cap \{\pm[1,4]\})^2$ confirms `214279/4194304 = 0.05108809...` is the global minimum, attained by **32 symmetric pairs** in $\mathbb{F}_8^2$ (every pair with $x+y = \pm 19/64$ and $|((x-y)\frac{7}{32})^2 - 1| \le L^*$), including Lean's witness `(133/64, -152/64)`.

---

## 2. Exact Rational & PyTorch Audit of `THM-A1 §8.6` Errata (Paper P5)

Independent script: [`verify_p5_thm_a1_errata.py`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p4_p5_linalg/verify_p5_thm_a1_errata.py) ([JSON results](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p4_p5_linalg/p5_thm_a1_audit_results.json)).

### 2.1 First-Principles Symbolic Re-Derivation & Sharper Excess Decomposition
Under $p_1 = a\frac{k}{k+1}(1+\delta_1)$, $p_2 = (a-p_1)(1+\delta_2)$, $q_1 = b(1+\delta_3)$, $q_2 = (b - k(q_1-b))(1+\delta_4)$:
- Exact 3-term identity verified symbolically:
  $$p_1 q_1 + p_2 q_2 - ab = ab\left[\frac{-\delta_2(\delta_1 k - 1)}{k+1} + \frac{\delta_3 k(\delta_1\delta_2 k + \delta_1 k + \delta_1 - \delta_2)}{k+1} + \frac{\delta_4(\delta_2+1)(\delta_1 k - 1)(\delta_3 k - 1)}{k+1}\right].$$
- Exact Sterbenz cancellation verified symbolically: $p_1 - k p_2 = k a \delta_1 - k(a - p_1)\delta_2$.
- **Exact Omitted Polynomial ($u_{32}=0$):**
  $$C_{\text{tight}}(k,u,0) - C_{\text{ms}}(k,u) = \frac{u^2\bigl(k^2 u^2 + 2 k^2 u + 2 k u + k + 1\bigr)}{k+1} = \mathbf{u^2} + \frac{2k(k+1)u^3 + k^2 u^4}{k+1}.$$
  **Sharper Audit Finding:** `THM_A1_8_6_ERRATA.md` L4 describes the dropped factors qualitatively as *"order $O(k^2 u^3)$ / $O(k u^2)$ multiplicative factors"*. Expanding the exact rational difference shows the leading additive error is **literally $+u^2 = 2^{-16} = 1.5259\times 10^{-5}$** (arising from $\frac{u}{k+1}\cdot (k+1)u$ inside Term 3's dropped $(1+ku)(1+u)$ factor!), which accounts for **85.9%** of the $+1.7767\times 10^{-5}$ gap at $k=21$, while Term 2's omitted $\frac{k^2 u^3}{k+1}$ contributes only $1.195\times 10^{-6}$ (6.7%) and Term 3's $O(ku^3 + k^2 u^4)$ terms contribute $1.313\times 10^{-6}$ (7.4%).

### 2.2 Exact Rational Numbers & Exhaustive 16-Vertex Box Verification
At $k=21, u=2^{-8}, u_{32}=2^{-24}$, every rational figure in `THM_A1_8_6_ERRATA.md` is verified bit-for-bit:

| Quantity | Exact `Fraction` | Decimal | Excess vs $C_{\text{ms}}$ |
| :--- | :--- | :---: | :---: |
| $C_{\text{ms}}(21, 2^{-8})$ | `1037 / 1441792` | `7.1924382990e-4` | baseline |
| $C_{\text{tight}}(21, 2^{-8}, 0)$ | `69639609 / 94489280512` | **`7.3701068124e-4`** | **`+2.470213%`** |
| $C_{\text{tight}}(21, 2^{-8}, 2^{-24})$ | `4563921134777 / 6192449487634432` | **`7.3701386566e-4`** | **`+2.470655%`** |
| Term 1 at $\delta=(-u,+u,-u,+u)$ | `277 / 1441792` | `1.921220e-4` | exact match |
| Term 2 at $\delta=(-u,+u,-u,+u)$ | `124089 / 369098752` | `3.361946e-4` | `+1.1948e-6` |
| Term 3 at $\delta=(-u,+u,-u,+u)$ | `19719353 / 94489280512` | `2.086941e-4` | `+1.6572e-5` |

- **Exhaustive 16-Corner Box Search:** Checking all $2^4=16$ sign corners of $[-u,u]^3\times[-(u+u_{32}),+(u+u_{32})]$ proves $\delta = (-u, +u, -u, +(u+u_{32}))$ is the **unique** maximizing corner (attaining $+C_{\text{tight}}$ with exact equality).
- **Integer $k \in [1, 40]$ Sweep:** Confirmed $\arg\min_{k\in\mathbb{Z}} C_{\text{ms}}(k, 2^{-8}) = \mathbf{22}$ (`7.191534e-4` vs `7.192438e-4` at $k=21$), whereas $\arg\min_{k\in\mathbb{Z}} C_{\text{tight}}(k, 2^{-8}, 0) = \arg\min_{k\in\mathbb{Z}} C_{\text{tight}}(k, 2^{-8}, 2^{-24}) = \mathbf{21}$ (`7.370107e-4` vs `7.370397e-4` at $k=22$).

### 2.3 Real IEEE-754 BF16/FP32 Realization & PyTorch Matrix Contractions
1. **Model vs. Hardware Subtlety:** In true IEEE-754 FP32/BF16, `fl32(21/22)` incurs `0.286 u32` (`1.703e-8`) relative error before multiplying by $a$, and `rn(fl32(b - k*(q1 - b)))` has worst-case factor $(1+u)(1+u_{32})-1 = u + u_{32} + u\cdot u_{32}$ (an extra $2^{-32}$ cross term). However, on 200k random scalars and 40k midpoint-targeted adversarial pairs, Sterbenz subtraction `a - p1` is **100% exact**, and no scalar pair even approaches $|\delta_1|=u$ and $|\delta_2|=u$ simultaneously.
2. **Global Extremal IEEE-754 Search ($131\text{k}\times 131\text{k}$ convex-hull projection):** Found `max_rel_err = 6.286112e-4 = 2^-10.636` at $a^*=1.30542517, b^*=1.00373077$ (`0.8740 * C_ms`, `0.8529 * C_tight`). This exceeds HUNT-A's 16-bit significand max (`2^-10.68 = 6.095e-4`) by 3.1%, yet explains why real BF16/FP32 can **never** violate $C_{\text{ms}}$: because $p_1 \approx \frac{21}{22}a$ and $a-p_1 \approx \frac{1}{22}a$ differ by factor $21 = 1.3125 \times 2^4$, binade phase locking prevents both from sitting at binade floor $1.000$ simultaneously!
3. **PyTorch BF16/FP32 Matrix Contraction Benchmark** (all entrywise bounds hold with `cw/bound <= 1.0`):

| Test Matrix | 1-GEMM BF16 (`rel_L2` / `cw/bnd`) | 2-GEMM Prop B $k=21$ (`rel_L2` / `cw/bnd`) | 3-GEMM Ozaki-2 (`rel_L2` / `cw/bnd`) | 4-GEMM Ozaki-2+LL (`rel_L2` / `cw/bnd`) |
| :--- | :---: | :---: | :---: | :---: |
| Gaussian `128×128` | `2.356e-3` / `0.178` | `1.207e-4` / `0.092` | **`4.401e-6`** / `0.074` | `3.455e-6` / `0.077` |
| Log-uniform $2^{[-10,10]}$ `128×128` | `2.164e-3` / `0.575` | `1.164e-4` / `0.387` | **`3.961e-6`** / `0.351` | `3.237e-6` / `0.365` |
| Adversarial Ozaki-2 tie $1+2^{-8}+2^{-17}$ | `7.782e-3` / `0.994` | `1.212e-4` / `0.164` | **`3.034e-5`** / `0.881` | `1.520e-5` / `0.792` |
| Adversarial Prop-B $(a^*, b^*)$ `64×64` | `4.280e-3` / `0.547` | **`6.286e-4`** / `0.849` | `1.079e-5` / `0.313` | `8.696e-6` / `0.453` |

*(Reproduces `THM-A1` T3 remark & `KILL-A1-K7`: Ozaki-2 hits `3.034e-5` vs $2u^2 = 3.052\times 10^{-5}$ on midpoint-tie matrices, proving no worst-case $10^{-5}$ certificate exists; Prop B sits cleanly at $\Theta(u^{3/2}) \approx 1.2\times 10^{-4}$ on generic data, 11× over the $10^{-5}$ target.)*

---

## 3. Paper P4 Numerical Stress Tests: Polar Chains, Shifted Gram Segments & Live `ft-inkling` Audit

Independent scripts: [`verify_p4_thm_b1_b2_polar.py`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p4_p5_linalg/verify_p4_thm_b1_b2_polar.py) ([JSON](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p4_p5_linalg/p4_thm_b1_b2_audit_results.json)) and [`verify_b3_b4_b5_b16_live.py`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p4_p5_linalg/verify_b3_b4_b5_b16_live.py) ([JSON](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p4_p5_linalg/b3_b4_b5_b16_audit_results.json)).

### 3.1 Muon Newton–Schulz vs. Polar Express vs. `THM-B1` vs. `THM-B2` (`64×256`, $\max_i|\sigma_i(Q)-1|$)

| Format | $\kappa$ | Muon NS (Form H, 5 st.) | Muon NS (Form B, 5 st.) | Polar Express Remez (`S_H`, 5 st.) | Polar Express Remez (`S_R`, 5 st.) | `THM-B1` (`safe=False`) | `THM-B1` (`safe=True`) | `THM-B2` (`polar_dispatch`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BF16** | $10^1$ | `3.202e-1` | `3.197e-1` | `4.017e-3` | `1.770e-6` | `2.002e-6` | **`2.395e-6`** | `3.159e-5` (`T2-cen`) |
| **BF16** | $10^2$ | `3.197e-1` | `3.190e-1` | `3.499e-3` | `3.147e-5` | `2.375e-6` | **`2.375e-6`** | `2.375e-6` (B1 fallback) |
| **BF16** | $10^4$ | `9.756e-1` | `9.043e-1` | `7.777e-1` | `7.669e-1` | `2.278e-6` | **`1.949e-6`** | `1.949e-6` (B1 fallback) |
| **BF16** | $10^6$ | `9.997e-1` | `9.368e-1` | `9.962e-1` | `7.667e-1` | `1.970e-6` | **`2.170e-6`** | `2.170e-6` (B1 fallback) |
| **FP8 (E4M3)** | $10^1$ | `1.975e+0` | `4.157e-1` | `6.762e-2` | **`4.520e-4`** | — | — | — |
| **FP8 (E4M3)** | $10^2$ | `4.577e-1` | `4.930e-1` | **`2.50e+10`** | **`1.22e+08`** | — | — | — |
| **FP8 (E4M3)** | $10^4$ | `9.665e-1` | `3.952e-1` | **`6.25e+06`** | **`4.30e+29`** | — | — | — |

**Key Takeaways:**
- Switching the *exact same* Polar Express Remez polynomial from standard monomial Horner `S_H` to `THM-B1`'s round-once centered `S_R` at **identical GEMM count** slashes BF16 error by **2,270×** at $\kappa=10$ (`4.02e-3` → `1.77e-6`) and FP8 error by **150×** (`6.76e-2` → `4.52e-4`), directly demonstrating the $O(\upsilon) \to O(\upsilon^2)$ quadratic floor of `P4_CentredQuadraticFloor`!
- Under FP8 E4M3 ($u_8=2^{-4}$), $\kappa \ge 10^2$ explodes catastrophically — empirically confirming `THM-B1 Thm 2(5)` and `THM-B11` (FP8 operands are certified *only* in middle stages on Blackwell `F=25` for $n\ge 4096$, never in early/last stages or Hopper `F=13`).
- On the **Hunter J5 / `KILL-B2-K3` rank-dropping Hadamard witness** ($64\times 504$, $\kappa=64.52$, `rn_bf16(X0)` drops rank from 64 to 63): `B1 safe=False` collapses (`err = 1.0000`), while `B1 safe=True` (binary32 prefix up to $2\sqrt{m}/257$) achieves **`4.327e-6`**, and `B2 polar_dispatch(safe=True)` detects the precondition violation and routes safely to B1 (`1.552e-5`).

### 3.2 `THM-B2` Shifted Centered Gram-Segmented Polar Across $\kappa \in [8, 4096]$ (`64×256`, BF16)

| $\kappa$ | `G1-plain` (2 rect) | `T2-cen` (4 rect) | `T2-oza` (5 rect) | `T3-cen` (6 rect) |
| :---: | :---: | :---: | :---: | :---: |
| `8` | `6.429e-3` | `1.703e-5` | **`5.736e-7`** | `1.501e-5` |
| `16` | `9.925e-3` | `6.640e-5` | **`1.030e-6`** | `1.522e-5` |
| `64` | `3.224e-2` | `1.002e-3` | **`2.402e-6`** | `1.513e-5` |
| `256` | `9.643e-2` | `6.941e-3` | **`1.076e-5`** | `1.345e-5` |
| `1024` | `3.348e-1` | `2.723e-2` | **`4.999e-5`** | `5.737e-5` |
| `4096` | `1.015e+0` | `1.058e-1` | **`1.806e-4`** | `4.748e-4` |

Unshifted `G1-plain` blows up linearly as $\Theta(u\kappa)$ (crossing $0.05$ near $\kappa\sim 15$ as proved in `Q5_CommutantLowerBound`), whereas Tikhonov shifting + centered contraction (`T2-oza` / `T3-cen`) pushes the horizon past $\kappa=4096$ with **`1.81e-4`** orthogonality error (**5,600× better**) at 1.3–2.6× fewer FLOPs and 2.7–4× less distributed wire volume than rectangular chains!

### 3.3 `THM-B3` Double-Sided Nulling & Live `ft-inkling` Audit (`spectral_polar.py` & `muon.py`)
1. **Exact Reduction & Ambient BF16 Zero-Repulsion Confirmed (`32×128`, $k=6$, $\kappa=20$):**
   - `T1`: $\|\text{Polar}(P_U G P_V) - U_\perp \text{Polar}(H) V_\perp^\top\|_2 = 5.853\times 10^{-15}$.
   - `T4.1` (naive post-projection $N = P_U \text{Polar}(G) P_V$): theoretical spectrum $\{0^k, 1^{m-2k}, \sqrt{1-s_j^2}\}$ matches to `8.882e-16`; $\min$ active singular value collapses to `0.8078`, $\| \tilde Q - N \|_2 = 0.740$, variational gap $\langle G, \tilde Q - N\rangle = 0.534$.
   - `FP2` (ambient BF16 `S_R` zero-repulsion): structural zero singular values grow geometrically at rate $p_t'(0) = c_1^{(t)} > 1$ across 5 stages: `1.24e-8 → 2.82e-3 → 1.16e-2 → 3.44e-2 → 6.92e-2 → 1.29e-1` ($\|U_k^\top Q\|_2 = 0.130$, active orth error `1.18e-3`), whereas reduced-coordinate `S_R` holds $\|U_k^\top Q\|_2 = 5.32\times 10^{-16}$ and active orth error **`1.91e-6`**!
2. **LIVE Production Wiring in `halo-wt-ft-inkling` (`halo/optimizers/muon.py:234-247`, `spectral_polar.py:314-592`):**
   - `THM-B1` (`sr_chain_rect`), `THM-B2` (`gram_polar_orthogonalize`), and `THM-B3` (`nulled_polar_subspace` via cached Compact-WY Householder blocks `I - Y T Y^T`) are wired **live** into `Muon` for LoRA/subspace-protected LLM training!
   - `nulled_polar_subspace` preserves exact FP32 nulling (`||U_k^T Q||_2 = 3.37e-7`, `||Q V_k||_2 = 1.94e-7` on `32×128`; `3.33e-7` / `2.76e-7` on `96×256`), and `sr_chain_rect` hits `3.06e-5` orth error.
   - **CRITICAL AUDIT FINDING ON LIVE `thin_polar_eigh` (`spectral_polar.py:331-342`):**
     `thin_polar_eigh` casts `x_lowp = x_s.to(torch.bfloat16)` to compute `gram = _bmm_fp32(x_lowp, x_lowp.mT)`, then applies `w = gram^{-1/2}` to **unrounded FP32 `x_s.float()`** (`q_pass1 = torch.bmm(w, x_s.float())`). When `nulled_polar_subspace` hands FP32 `h_mat` to `thin_polar_eigh` ($\kappa \le 50$, single pass), this breaks `THM-B2 Thm P1` Gram-consistency ($\omega_X \ne 0$):
     - FP32 input (Gram on BF16, apply to FP32 `x_s`): **`orth = 4.352e-3`** (and `5.060e-3` inside `nulled_polar_subspace`)
     - BF16 input (Gram on BF16, apply to BF16 `x_lowp`, $\omega_X = 0$): **`orth = 4.723e-6`** — **`921×` tighter**!
     - **1-line fix recommendation (for `halo-wt-ft-inkling`, not applied here):** either apply `w` to `x_lowp.float()` (matching `THM-B2` Gram-consistency) or compute `gram` directly in FP32 when `x_s.dtype == torch.float32`.

### 3.4 `THM-B5`, `THM-B9`, `THM-B16`, & `THM-B4/B10/B12/B14` Certificates for Muon / LLM Optimization
- **`THM-B5` (`B5-K1`):** On tie-coherent $\mathbf{1}_{257\times 257}$ ($\sigma_1=257$), naive BF16 Schatten ladder ($J=3$) undershoots to `256.1248` (`-0.3405%`, right inside `B1-K3`'s catastrophic divergence window for quintic polar chains!). `certified_nu` gives `257.0021` (`rn`, $+0.0008\%$) and `257.0045` (`tc_A100_chain`, $+0.0018\%$).
- **`THM-B9` (`B9-K1`):** On an $8\times 4096$ stagnation matrix run on the bit-accurate A100 chained tensor-core simulator (`tc_formats.matmul_tc`), the RN-derived `certified_nu` **undershoots** (`-2.558e-5`), whereas `THM-B9`'s `tc_A100_chain` index substitution ($h_{\text{acc}}(K) = \Delta\lceil K/N_{\text{FMA}}\rceil$) stays strictly above $\sigma_1$ (`+1.071e-4`).
- **`THM-B16` (A-Posteriori Polar Certificates on `256×1024`, $\kappa=100$):**
  - Measured $\max|\sigma_i-1| = 2.047\times 10^{-6}$; Collatz–Wielandt ratio $\rho_A/m = 0.6381$ (matches `Prop 3`'s theoretical $2/\pi = 0.6366$ to 0.2%!).
  - Deterministic Thm 1: `5.778e-3` under `tc_A100_chain` (`certified=False`), `6.807e-4` under `rn` (`certified=True`).
  - Randomized model-free Thm 2 ($\delta=10^{-12}$, fresh OS entropy): **`6.783e-6`** (**`3.31×` measured** — 100× tighter than deterministic `rn` and 850× tighter than `tc_A100_chain`!).
  - **Rank-Deficient Safety:** On a rank-255 matrix, calibrated `eps_model` silently lies (`3.433e-5` vs true error `0.9625` — **28,000× wrong!**), while both `THM-B16` Thm 1 (`None`) and Thm 2 (`2.004`) refuse immediately!
- **`THM-B4/B10` Warm Complement Probe (`B4-K4`):** Injecting a hidden orthogonal singular direction $\sigma_{\text{hid}} = 1.4 s_k$ fools raw unprobed `B4` (`sin_theta = 1.0000, certified=True`), while wave-5 `subspace_probe` catches it immediately on both `Probed B4` (`sin_theta = 1.814e-7, certified=True`) and `Probed B10` (`1.777e-7, certified=True`).

---

## 4. Exhaustive Pytest Verification Audit (Families A, B, F, I — 26 Files, 968 Tests)

Full log: [`pytest_vault_abfi.log`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p4_p5_linalg/pytest_vault_abfi.log) (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, `/home/ubuntu/halo-cpu-venv/bin/python3` with `formal_spine` `hypothesis` added read-only to `PYTHONPATH`).

| Family | Files | Collected | Passed (Batch / Isolated) | Failed (Batch / Isolated) | Skipped | Notes |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Family A** (`test_thm_a*.py`) | 8 | 245 | **245 / 245** | **0 / 0** | 0 | `A1`(37), `A2`(34), `A3`(73), `A4`(30), `A8`(17), `A9`(9), `A11`(21), `A12`(24) — **100% PASS** |
| **Family B** (`test_thm_b*.py`) | 11 | 332 | 327 / **328** | 5 / **4** | 0 | `B1`(45), `B2`(32), `B3`(37), `B4`(23), `B5`(60), `B9`(40), `B11`(23), `B16`(24) — **100% PASS**; 4 BLAS-sensitivity fails in `B10`(1), `B12`(1), `B14`(2) |
| **Family F** (`test_thm_f*.py`) | 2 | 162 | 153 / 153 | 1 / **1** | 8 | `F1`(127 pass, 8 `cvxpy` skip); `F6`(26 pass, 1 stale tolerance in `test_geodesic_accuracy`) |
| **Family I** (`test_thm_i*.py`) | 5 | 229 | **229 / 229** | **0 / 0** | 0 | `I1`(142), `I2`(37), `I3`(27), `I4`(10), `I5`(13) — **100% PASS** |
| **TOTAL** | **26** | **968** | **954 / 955** | **6 / 5** | **8** | **98.66% pass rate (99.48% of non-skipped)** |

### Forensic Root-Cause Diagnosis of All 6 Pytest Failures
1. **`test_thm_b14::test_cost_table_zero_regression_and_ratios` (RESOLVED — PASSES IN ISOLATION):** Only failed in multi-file batch because `test_thm_b10`, `b12`, and `b14` each import a module named `cost_table` from different directories, causing Python's `sys.modules["cost_table"]` cache to return `b10`'s module inside `b14` (`KeyError: 'tiles_b10_over_b14'`). Passes cleanly when run per file.
2. **`test_thm_b10` / `test_thm_b12` / `test_thm_b14` `warm_floor` tests (3 identical failures on `WF.case_b`):** `B4`, `B10`, `B12`, and `B14` agree **bit-for-bit** (`884.52 M` FLOPs, `certified == False`, `est = 1.0796e-6`). `WF.case_b` sits directly on the `tol = 1.0e-6` binary32 storage floor (`est = 9.8e-7` on the vault author's OpenBLAS vs `1.08e-6` on our OpenBLAS kernel — a 10% shift in rounding-floor noise, NOT a violation of B10/B12/B14 parity with B4!).
3. **`test_thm_b14::test_wave5_highkappa_no_premature_stall`:** At $\kappa_{\text{top}}=10^5$, B14 reaches `sin_theta = 3.060e-7` (3.3× below `TOL = 1e-6`, fully preventing the `2.1e-5` `B14-K5` premature stall!), failing only the tight BLAS-sensitive sub-assertion `e <= 1.2 * max(e10, 2e-7) = 2.4e-7`.
4. **`test_thm_f6::test_geodesic_accuracy` (GENUINE STALE TEST TOLERANCE):** `impl/f6_exact_kappa.py:97` adds a rigorous outward rounding slack `+ math.sqrt(d) * 4 * _gam(d + 4)` (`2.416e-13` at $d=64$, `1.165e-10` at $d=4096$). The test at `verify/test_thm_f6:814` asserts `s <= th * sqrt(d) * (1 + 1e-9) + 1e-14`, which is mathematically impossible for `th = 1e-12, d >= 64` once the outward slack was added!

---

## 5. Comprehensive Kill-File Analysis Across Families A, B, F, I

Across all **30 kill documents** in Families A, B, F, I, every kill encodes a sharp mathematical obstruction or adversarial counterexample that shaped the shipped designs:

| Family | Key Kills Analyzed | Mathematical Mechanism / Obstruction | Resolution Status in Vault |
| :---: | :--- | :--- | :--- |
| **A** | `KILL-A1` (K1–K7), `A2`, `A8`, `A9`, `A10`, `A11`, `A12` | Power-of-2 equilibration is a bitwise no-op (`L4`); rank-$k$ residuals are spectrally flat; SR averaging converges only as $K^{-1/2}$; hi/lo 2-GEMM fails $>u/2$ (`Prop A`); naive fp32 cumsum stagnates at $a_1=-70, a_t=-3\times 10^{-6}$; Ozaki-2 attains $3.03\times 10^{-5}$ on ties (`K7`); multiplicative resets leak `0 * NaN` across packed documents (`A3-K1`, `A8-K1`, `A11-K2`); `max->1` prescale underflows mixed-scale rows (`A8-K1`, fixed via `2^40` target). | **All fixed & regression-tested** (`245/245` tests pass). |
| **B** | `KILL-B1` (K1–K7), `B2` (K1–K3), `B3` (K1–K7), `B4` (K1–K7), `B5` (K1–K7), `B9` (K1–K5), `B10–B16` | Noise-free Remez fails under term-wise noise & diverges at $\tau \sim 10^{-4}$ overshoot (`B1-K1/K3`); unshifted Gram polar hits $\Theta(u\kappa)$ wall at $\kappa\approx 15$ (`B2-K2`); tie-coherent Hadamard drops rank on first BF16 cast (`B2-K3`); ambient BF16 `S_R` repels structural zeros at $c_1^t$ (`B3-K7`); TC truncation breaks RN spectral certificates (`B9-K1`); warm subspace updates miss hidden orthogonal directions (`B4-K4`), flat clusters (`B4-K5`), and public seeds (`B4-K6`, `B16-K1`); CW deterministic floor $|g_1|\gamma_A(2/\pi)m$ is intrinsic (`B16-K3`). | **Fixed except 2 documented open defects:** `B1-K7` (`impl/b1` scale crash outside $[10^{-19},10^{18}]$, fixed in `impl/b16`), `B4-K7` (coarse 2-slice double-count `g_h * X_lo`, tracked as B17). |
| **F** | `KILL-F1` (K3, K7, K8), `KILL-F6` (fixed probe, negative `m`) | Terminal-only loss says nothing beyond $P_{\text{train}}$ (`F1-K7`); pre-norm stability is algebraic with half-plane $\text{Re}\,\mu < c$ and huge finite-depth transients (`F1-K8`); 3-depth supervision strictly beats 2-depth for all $\Lambda>0$ (`F1-K3`: $\sqrt{1+4\Lambda^2}$ vs $1+2\Lambda$); `kappa_bound` returned negative $m$ when $\text{rel}_y \ge 1$ (`F6` negative, **FIXED**); fixed Lanczos probe `seed=0` certifies unstable $\rho(M)=2$ fixed point (`KILL-F6`, **UNFIXED IN SNAPSHOT!**). | `F1` & `F6-negative` fixed; **`KILL-F6-fixed-lanczos-probe` REMAINS LIVE/UNFIXED** in `impl/f6_extrapolation_certificate.py` (`seed=0`). |
| **I** | `KILL-I1-I2`, `I3` (1–4), `I4`, `I5` | GQA stacking overflows 192 KiB SRAM at $G\ge 23$ (`I1-K1`, fixed via `GMAX=16`); $D=512$ backward traffic dominated by dQ partial RMW (`I1-K2`); E4M3 RN drifts 0.33–3.4% (`I3-3`, fixed via unbiased SR + upward `amax/448` scale `I3-2`); zero/empty experts NaN naive scaled norm (`I3-4`). | **All fixed & regression-tested** (`229/229` tests pass). |

---

## 6. Research & Systems Implications for Muon / LLM Optimization & Paper Strategy

1. **Paper P4 (`THM-B1` + `THM-B2` + `THM-B3` + `THM-B5/B9/B16`) is a Genuine, Publication-Grade Breakthrough for Low-Precision Muon Optimization:**
   - Standard Muon (`(3.4445, -4.7750, 2.0315)`) and even Polar Express (`S_H`) hit an $O(u)\sim 3\times 10^{-3}$ orthogonality wall in BF16 and diverge on ill-conditioned or slightly under-scaled matrices.
   - `THM-B1`'s round-once centered `S_R` breaks this barrier to **$O(u^2) \sim 2\times 10^{-6}$** at **zero extra GEMMs**, backed by machine-verified Lean 4.36.0 proofs (`P4_KKTGlobalOptimality`, `P4_StandardStallAndHorizon`, `P4_CentredQuadraticFloor`).
   - `THM-B2`'s Tikhonov-shifted centered Gram segments (`Q5` Lean proofs) cut rectangular GEMMs to 4–6 total (1.3–2.6× fewer FLOPs, 2.7–4× less distributed all-reduce wire traffic than rectangular chains) while smashing the $\kappa\approx 15$ commutant wall up to $\kappa \ge 4096$.
   - `THM-B3` + `THM-B4/B10` directly enable **forgetting-free subspace-protected Muon/LoRA fine-tuning** (already deployed live in `halo-wt-ft-inkling`!), explaining why naive ambient BF16 nulling explodes via $p_t'(0) = c_1 > 1$ zero-repulsion and how Compact-WY reduced coordinates eliminate both zero-repulsion and $+2P$ buffer bloat.
   - `THM-B5/B9/B16` close the **end-to-end hardware certification loop** on real truncating NVIDIA A100/H100/B200 tensor cores, proving that runtime Collatz–Wielandt deterministic bounds hit an intrinsic $O(\gamma_A m)$ floor while 12-probe randomized model-free certificates (`Thm 2`) achieve **3.3× measured tightness** at $\delta=10^{-12}$ and catch silent rank-deficiency / wrong-$\kappa$ failures.

2. **Paper P5 (`THM-A1` + `THM-A2/A8/A9/A11/A12`) Forms an Air-Tight Floating-Point Theory for Mixed-Precision SSM / Mamba-2 Training:**
   - The `THM-A1 §8.6` errata is minor in downstream impact ($\Theta(u^{3/2})$ untouched, real IEEE-754 max `6.29e-4` remains strictly below even $C_{\text{ms}}$ due to $21:1$ binade phase locking), yet formally precious: Lean caught the dropped $+u^2 + O(ku^3)$ terms (`+2.470213%`) AND proved that the exact tight bound shifts the optimal integer parameter from $k^*=22$ back to the manuscript's chosen **$k^*=21$**!
   - Combined with `P5_HiLoImpossibility` and `P5_SterbenzExact` in Lean, Paper P5 establishes a clean trichotomy for BF16/FP32 tensor-core GEMMs: 1 GEMM = $\Theta(u)$, 2 oblivious full-size GEMMs = $\Theta(u^{3/2})$ (hi/lo impossible $>u/2$), 3 GEMMs (Ozaki-2) = $\Theta(u^2)$ (and $3\phi(C,t) \in [1.59, 1.875]$ via triangular tiling or `1.67` on representable primary operands).

3. **Three Concrete Actionable Fixes Surfaced by This Audit (Do Not Apply to Read-Only Repos Without Explicit Permission):**
   - **Live `halo-wt-ft-inkling/halo/optimizers/spectral_polar.py:342`:** Fix Gram-inconsistency in `thin_polar_eigh` (`q_pass1 = torch.bmm(w, x_lowp.float())` or compute `gram` in FP32 when `x_s` is FP32) for an immediate **921× orthogonality improvement** on $\kappa \le 50$ reduced subspace blocks.
   - **Vault `impl/f6_extrapolation_certificate.py:90,106,130,167,219`:** Change default `seed=0` → `seed=None` (fresh OS entropy) to close the still-live `KILL-F6-fixed-lanczos-probe` vulnerability, and update `test_thm_f6:814` upper slack from `+ 1e-14` to `+ 5 * math.sqrt(d) * _gam(d + 4)`.
   - **Vault `THM-A1` & `THM_A1_8_6_ERRATA.md`:** Apply the ready-to-apply diff in `THM_A1_8_6_ERRATA.md` §4 when the vault is unlocked, and optionally note the exact omitted polynomial $u^2 + \frac{2k(k+1)u^3 + k^2 u^4}{k+1}$ (85.9% from $+u^2$).

---

## Appendix: Scratch Audit Artifacts Generated
- [`verify_p5_thm_a1_errata.py`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p4_p5_linalg/verify_p5_thm_a1_errata.py) + [`p5_thm_a1_audit_results.json`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p4_p5_linalg/p5_thm_a1_audit_results.json)
- [`verify_p4_thm_b1_b2_polar.py`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p4_p5_linalg/verify_p4_thm_b1_b2_polar.py) + [`p4_thm_b1_b2_audit_results.json`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p4_p5_linalg/p4_thm_b1_b2_audit_results.json)
- [`verify_b3_b4_b5_b16_live.py`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p4_p5_linalg/verify_b3_b4_b5_b16_live.py) + [`b3_b4_b5_b16_audit_results.json`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p4_p5_linalg/b3_b4_b5_b16_audit_results.json)
- [`pytest_vault_abfi.log`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/p4_p5_linalg/pytest_vault_abfi.log)
