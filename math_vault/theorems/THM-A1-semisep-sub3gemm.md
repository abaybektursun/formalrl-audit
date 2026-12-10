# THM-A1 — Sub-3-GEMM mixed-precision 1-semiseparable contraction and its decay cotangent

**Problem:** A1 (Track A). **Coordinator:** `math-swarm-1-semisep-divergences`.
**Gate 2:** `verify/test_thm_a1_semisep_sub3gemm.py` (32 tests, < 1 s).
**Gate 3 data:** `benchmarks/a1_semisep/thm_a1_complexity.json`, `benchmarks/a1_semisep/thm_a1_measured.json`.

## 0. What is and is not claimed

| # | Statement | Status |
|---|-----------|--------|
| T1–T2 | Exact reverse map of the chunk contraction; rectangle identity $\bar a_r=\sum_{i\ge r>j}W_{ij}$; costate form | **Proved**, checked against complex-step differentiation to $<10^{-11}$ |
| L1–L4 | Exact 3-slice decomposition of binary32 into (1,8,7); exact engine products; power-of-two equilibration is a bitwise no-op | **Proved** (domain stated), checked bit-exactly |
| T3 | Componentwise error bounds for 1-term, asymmetric 2-term, Ozaki-2 (3 GEMMs), Ozaki-2+low-low (4 GEMMs), representable-operand variants | **Proved**, every bound asserted entrywise in the tests |
| T4 | Exponent-difference error: binary32 cumsum-difference vs double-binary32 prefix sums | **Proved**; stagnation witness attains the naive bound within a factor 0.72 |
| T5–T6 | Forward and $\bar a$ bounds for the pipeline; rectangle vs rowsum−colsum reduction | **Proved**, asserted entrywise |
| T7 | Schemes meeting forward $<10^{-5}$ and $\bar a<5\cdot10^{-5}$ (relative $L_2$) with $<3$ dense GEMM-equivalents per contraction | Counts **proved**; the two error targets are met **in measurement** (96 instances/scheme) and agree with a rounding-noise **model** — they are *not* worst-case guarantees (see T3 remark and §8) |
| §8 | Shortcuts that fail (1-GEMM forward, asymmetric split on generic operands, rank-$k$ residual, diagonal equilibration, averaging stochastically rounded GEMMs, naive exponent difference, un-guarded slicing of damped rows) | **Refuted** by explicit executable counterexamples; `kills/KILL-A1-*.md` |
| §8.6 | Two engine GEMMs for two generic operands | **Constructed**: componentwise error $\le 2u/(k+1)+ku^2\frac{k+2}{k+1}$ ($7\cdot10^{-4}$ at $k=21$, $1.1\cdot10^{-4}$ relative $L_2$ measured) — order $u^{3/2}$, *not* enough for either target. Whether $u^{3/2}$ is optimal for two products is **open** (follow-up A1-F1) |
| §12 | Prior art: the rectangle form and the 3-product two-slice correction are known in code/literature; what is new here is the proof chain, the engine-model bounds, the failure modes and the count below 3 | see §12 |

Convention: $u:=2^{-8}$ is the largest relative error of round-to-nearest into (1,8,7) (8 significant bits; the charter's "$u=2^{-7}$" is that format's ulp), and $u_{32}:=2^{-24}$. $\gamma_k:=k u_{32}/(1-k u_{32})$.

## 1. Setting

One chunk of length $C$. To keep $C$ for the chunk length, the matrices whose rows are $c_i^\top$ and $b_j^\top$ are called $U,V\in\mathbb R^{C\times n}$ ($n=D_s$); $X,\bar Y\in\mathbb R^{C\times p}$ ($p=D_p$); the step size $\Delta_t$ is folded into $b_t$. With $a_t\le 0$, $S_i=\sum_{r\le i}a_r$ and zero carry-in state:

$$G=UV^\top,\qquad L_{ij}=e^{S_i-S_j}\,[i\ge j],\qquad M=L\circ G,\qquad Y=MX. \tag{1}$$

**Engine model.** $\mathrm{MM}(A,B):=\mathrm{fl}_{32}\big(\mathrm{rn}(A)\,\mathrm{rn}(B)\big)$: both operands are rounded entrywise to (1,8,7) with round-to-nearest-even ($\mathrm{rn}$ = `rn_1_8_7`), scalar products are formed and accumulated in binary32 in an unspecified order. All other operations (exp, Hadamard products, prefix sums, adding GEMM results) are binary32 elementwise. $\mathbb F_{24}$ denotes binary32 numbers, $\mathbb F_8\subset\mathbb F_{24}$ those with an 8-bit significand. Cost unit: one dense GEMM of the contraction's shape = 1 *GEMM-equivalent* (multiply-accumulates, "MACs", divided by the dense count).

**Pipeline.** Forward: F1 $G=UV^\top$, F2 $Y=MX$. Backward: B1 $Z=\bar YX^\top$, B2 $\bar X=M^\top\bar Y$, B3 $\bar U=NV$, B4 $\bar V=N^\top U$ with $N=L\circ Z$. Six contractions; $\bar a$ needs no contraction of its own (T2).

**Standing assumptions for the floating-point statements.** No overflow; no product of two (1,8,7) values below $2^{-134}$ in magnitude (below that, products are no longer exact in binary32); every nonzero binary32 quantity that is sliced has magnitude in $[2^{-103},(2-2^{-8})2^{127})$ (L1 explains the lower limit; exhaustive enumeration over all $2.1\cdot10^9$ positive binary32 patterns by the audit, `notes/coord1/HUNT-A.md` §2, shows the two-slice bound holds down to $2^{-118}$ and three-slice exactness down to $2^{-110}$, and that both fail below). Since $e^{-80}\approx1.8\cdot10^{-35}<2^{-103}$, entries of $M=L\circ G$ and $N=L\circ Z$ with $S_i-S_j<-71.4$ fall outside. **This matters**: when a whole row of $M$ is damped (every entry carries $e^{-80}$), its low slice lands on the absolute subnormal grid $2^{-133}$ and the two-slice product degrades to first order — forward error $3.6\cdot10^{-4}$ at $|G|\sim10^{-3}$ (`test_low_slice_underflow_and_power_of_two_row_prescale`). The schemes of §7 therefore include a mandatory **underflow guard**: each row of the left operand $M$, $M^T$, $N$, $N^T$ is scaled by a power of two so that its largest entry lies in $[\frac12,1)$, and the product is scaled back. By L4 this is exact and a bitwise no-op on in-range data; with it the same inputs give $5\cdot10^{-6}$. A row that mixes $O(1)$ and sub-$2^{-118}$ entries keeps an absolute error $\le2^{-134}\cdot$(row scale) per damped entry, negligible unless $X$ vanishes exactly on the undamped columns. For the same reason $W$ is formed as $L\circ(G\circ Z)$, not $(L\circ G)\circ Z$ (`test_hadamard_order_of_W_matters_under_underflow`: $3.5\cdot10^{-3}$ vs $3.2\cdot10^{-6}$ componentwise on $\bar a$ when $G\sim10^{-9}$, $Z\sim10^{10}$).

## 2. Exact forward and reverse maps

**Theorem 1 (reverse map).** For the map $(a,U,V,X)\mapsto Y$ of (1) and a cotangent $\bar Y$, put $Z=\bar YX^\top$, $N=L\circ Z$, $W=L\circ G\circ Z$ (all lower triangular). Then

$$\bar X=M^\top\bar Y,\quad \bar U=NV,\quad \bar V=N^\top U,\quad \bar S_i=\sum_{j\le i}W_{ij}-\sum_{k\ge i}W_{ki},\quad \bar a_r=\sum_{i\ge r}\bar S_i .$$

*Proof.* $\langle\bar Y,dY\rangle=\langle\bar Y,dM\,X\rangle+\langle\bar Y,M\,dX\rangle=\langle \bar YX^\top,dM\rangle+\langle M^\top\bar Y,dX\rangle$, so $\bar X=M^\top\bar Y$ and, because $dM$ is lower triangular, $\bar M=\operatorname{tril}(Z)$. From $dM=dL\circ G+L\circ dG$: $\bar G=L\circ Z=N$ and $\bar L=G\circ\operatorname{tril}(Z)$. From $dG=dU\,V^\top+U\,dV^\top$: $\bar U=NV$, $\bar V=N^\top U$. For $i\ge j$, $dL_{ij}=L_{ij}(dS_i-dS_j)$, hence $\langle\bar L,dL\rangle=\sum_{i\ge j}W_{ij}(dS_i-dS_j)$, which gives $\bar S$. Finally $dS_i=\sum_{r\le i}da_r$ gives $\bar a_r=\sum_{i\ge r}\bar S_i$. $\square$

**Theorem 2 (rectangle identity and costate form).**

$$\boxed{\;\bar a_r=\sum_{i\ge r}\ \sum_{j<r}W_{ij}\;}=e^{a_r}\,\big\langle\Lambda_r,H_{r-1}\big\rangle_F,\qquad H_{r-1}=\sum_{j<r}e^{S_{r-1}-S_j}b_jx_j^\top,\quad \Lambda_r=\sum_{i\ge r}e^{S_i-S_r}c_i\bar y_i^\top .$$

In particular $\bar a_1=0$ and $\sum_i\bar S_i=0$.

*Proof.* $\sum_{i\ge r}\bar S_i=\sum_{(i,j):\,i\ge r,\ j\le i}W_{ij}-\sum_{(k,i):\,k\ge i\ge r}W_{ki}$. Renaming $(k,i)\to(i,j)$, the second index set is $\{i\ge j\ge r\}$, a subset of the first; the difference of the two sets is $\{i\ge r>j\}$. (Directly: $\partial L_{ij}/\partial a_r=L_{ij}[j<r\le i]$.) For the second form use $\langle c_i,b_j\rangle\langle\bar y_i,x_j\rangle=\langle c_i\bar y_i^\top,b_jx_j^\top\rangle_F$ and $e^{S_i-S_j}=e^{S_i-S_r}e^{a_r}e^{S_{r-1}-S_j}$ for $j<r\le i$. $\square$

The autodiff form of Theorem 1 adds and then subtracts every entry of the triangle $\{i\ge j\ge r\}$ — including the whole diagonal $W_{ii}$, where $L_{ii}=1$ — whereas every term of the rectangle carries the factor $e^{a_r}$. The rectangle is evaluated without any subtraction in $2C^2$ additions:

$$V_{rj}=\sum_{i\ge r}W_{ij}\ \ (\text{column suffix sums}),\qquad \bar a_r=\sum_{j<r}V_{rj}. \tag{2}$$

## 3. Floating-point lemmas

**Lemma 1 (exact slicing).** Let $A\in\mathbb F_{24}$ with $2^{e}\le|A|<2^{e+1}$, $e\ge-103$, $|A|<(2-2^{-8})2^{127}$, and $A_h=\mathrm{rn}(A)$, $A_l=\mathrm{rn}(A-A_h)$, $A_{ll}=\mathrm{rn}(A-A_h-A_l)$. Then
(i) both subtractions are exact in binary32;
(ii) $|A-A_h|\le2^{e-8}\le u|A|$, $|A_l|\le2^{e-8}\le u|A|$, $|A-A_h-A_l|\le2^{e-17}\le\tfrac12u^2|A|$;
(iii) $A=A_h+A_l+A_{ll}$ **exactly**.

*Proof.* $A$ is a multiple of $2^{e-23}$ and $A_h$ a multiple of $2^{e-7}$ with $|r_1|:=|A-A_h|\le2^{e-8}$, so $r_1=k_12^{e-23}$ with $|k_1|\le2^{15}$: representable (as $e-23\ge-126$), and an IEEE subtraction with a representable result is exact. If $r_1=0$ or $|r_1|=2^{e-8}$ (a power of two) then $A_l=r_1$ and the rest is trivial. Otherwise $2^{e_1}\le|r_1|<2^{e_1+1}$ with $e_1\le e-9$, and $r_1$ is normal because $|r_1|\ge2^{e-23}\ge2^{-126}$. If $e_1<e-16$ then $|k_1|<2^7$, $r_1\in\mathbb F_8$ and $A_l=r_1$. If $e_1\ge e-16$, $A_l$ is the nearest multiple of $2^{e_1-7}\ (\ge2^{e-23})$, so $r_2:=r_1-A_l$ is a multiple of $2^{e-23}$ with $|r_2|\le2^{e_1-8}\le2^{e-17}$, i.e. $r_2=k_22^{e-23}$ with $|k_2|\le2^6$: representable, in $\mathbb F_8$, and normal or zero. Hence the second subtraction is exact and $A_{ll}=r_2$. Monotonicity of rounding and $2^{e-8}\in\mathbb F_8$ give $|A_l|\le2^{e-8}$. $\square$

**Lemma 2 (exact products).** For $\hat a,\hat b\in\mathbb F_8$ the product $\hat a\hat b$ has a significand of at most 16 bits and is computed exactly in binary32 (absent over/underflow).

**Lemma 3 (engine).** $|\mathrm{MM}(A,B)-\hat A\hat B|\le\gamma_{n-1}|\hat A||\hat B|$ entrywise, $n$ the inner dimension, $\hat\cdot=\mathrm{rn}(\cdot)$, for every accumulation order (sequential, pairwise, SIMD-blocked, FMA).
*Proof.* By Lemma 2 each inner product is a binary32 sum of $n$ exactly known terms; any summation order satisfies $|\hat s-s|\le\gamma_{n-1}\sum|t_j|$ (Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., §4.2). $\square$

**Lemma 4 (power-of-two equilibration is a no-op).** For diagonal $D_r,D_m,D_c$ with power-of-two entries, absent over/underflow,
$\mathrm{MM}(D_rAD_m,\;D_m^{-1}BD_c)=D_r\,\mathrm{MM}(A,B)\,D_c$ **bitwise** (same accumulation order), and $\mathrm{rn}(D_rA)=D_r\mathrm{rn}(A)$.
*Proof.* Scaling by $2^k$ changes only the exponent field, so it commutes with $\mathrm{rn}$ and with every binary32 operation of a row's accumulation; the middle scaling cancels inside each scalar product. $\square$

Consequently *no* power-of-two row/column equilibration or block-shared exponent shift can change a relative error of any scheme below. Its only role is to move data into the domain of Lemma 1 (away from $2^{-103}$) and away from overflow — a role that is *required* for damped rows (§1, underflow guard). The identity itself fails once $|2^kx|<2^{-126}$ (e.g. $x=1+3\cdot2^{-8}$, $k=-130$). Non-power-of-two equilibration perturbs the rounding pattern but leaves the first-order term of T3(a) in place (§8.3).

## 4. One product

**Theorem 3.** Let $A\in\mathbb F_{24}^{m\times n}$, $B\in\mathbb F_{24}^{n\times q}$ satisfy the standing assumptions. Entrywise:

| | scheme | GEMMs | $\lvert\widehat{AB}-AB\rvert\le(\cdot)\,\lvert A\rvert\lvert B\rvert$ |
|---|---|---|---|
| (a) | 1-term $\mathrm{MM}(A,B)$ | 1 | $2u+u^2+\gamma_{n-1}(1+u)^2$ |
| (b) | 1-term, $A,B\in\mathbb F_8$ | 1 | $\gamma_{n-1}$ |
| (c) | asymmetric $\mathrm{MM}(A_h,B)+\mathrm{MM}(A_l,B)$, $B\in\mathbb F_8$ | 2 | $\tfrac12u^2+\gamma_n(1+2u)$ |
| (d) | asymmetric, generic $B$ | 2 | $u+\tfrac12u^2+\tfrac12u^3+\gamma_n(1+2u)(1+u)$ |
| (e) | Ozaki-2: $A_hB_h+A_hB_l+A_lB_h$ | 3 | $2u^2+\tfrac14u^4+\gamma_{n+1}(1+u)(1+3u)$ |
| (f) | Ozaki-2 + $A_lB_l$ | 4 | $u^2+\tfrac14u^4+\gamma_{n+2}(1+2u)^2$ |
| (g) | three slices of $A$, $B\in\mathbb F_8$ | 3 | $\gamma_{n+1}(1+u)^2$ |

*Proof.* Write $\hat A=A+\Delta A$, $|\Delta A|\le u|A|$, and by Lemma 1 $A=A_h+A_l+\rho_A$ with $|A_l|\le u|A|$, $|\rho_A|\le\frac12u^2|A|$, $|A_h|\le(1+u)|A|$; same for $B$.
(a) $\hat A\hat B-AB=\Delta A\,B+A\,\Delta B+\Delta A\,\Delta B$, plus Lemma 3 with $|\hat A||\hat B|\le(1+u)^2|A||B|$. (b) $\Delta A=\Delta B=0$.
(c) The operands $A_h,A_l,B$ are in $\mathbb F_8$, so the engine does not round them: $A_hB+A_lB=(A-\rho_A)B$. The two accumulation errors are bounded by $\gamma_{n-1}(|A_h|+|A_l|)|B|$ and the final binary32 addition by $u_{32}(1+\gamma_{n-1})(|A_h|+|A_l|)|B|$; with $|A_h|+|A_l|\le(1+2u)|A|$ and $\gamma_{n-1}+u_{32}(1+\gamma_{n-1})\le\gamma_n$ the claim follows.
(d) As (c) with $B$ replaced by $\hat B$: the extra error is $(A-\rho_A)\Delta B$, bounded by $(u+\frac12u^3)|A||B|$.
(e) All six operands are in $\mathbb F_8$: $A_hB_h+A_hB_l+A_lB_h=(A-\rho_A)(B-\rho_B)-A_lB_l$, so the truncation error is $-\rho_AB-A\rho_B+\rho_A\rho_B-A_lB_l$, bounded by $(\frac12+\frac12+1)u^2+\frac14u^4$. Accumulation: three GEMMs and two additions, $\gamma_{n+1}$ times $|A_h||B_h|+|A_h||B_l|+|A_l||B_h|\le(1+u)(1+3u)|A||B|$.
(f) The term $A_lB_l$ is no longer dropped. (g) By Lemma 1(iii) the three slices sum to $A$ exactly; only accumulation remains, with $|A_h|+|A_l|+|A_{ll}|\le(1+u)^2|A|$. $\square$

**Remark (no worst-case certificate of $10^{-5}$).** $2u^2=3.05\cdot10^{-5}$ and even $\gamma_{255}=1.5\cdot10^{-5}$ exceed $10^{-5}$, so no scheme in this engine model has a worst-case componentwise certificate at the target; the targets are statements about relative $L_2$ error on data whose rounding errors behave like noise. The bound (e) is attained within 1 %: for $A,B$ with all entries $1+2^{-8}+2^{-17}$ (so $A_h=1$, $A_l=2^{-8}$, residual $2^{-17}$) Ozaki-2 has relative error $3.03\cdot10^{-5}$ in *every* entry against $2u^2=3.05\cdot10^{-5}$, also with random signs and exponents (`test_ozaki2_bound_is_attained_within_one_percent`; found by the audit, reproduced here). With all entries $1+2^{-8}$ (an exact tie) the error is $2^{-16}/(1+2^{-8})^2=1.51\cdot10^{-5}$ and the 4th GEMM removes it (`test_ozaki2_worst_case_exceeds_1e5_on_midpoint_data`).

**Rounding-noise model (not a theorem).** For operands with log-uniform significands the relative rounding error of $\mathrm{rn}$ has RMS $\sigma_1=\frac{2^{-8}}{\sqrt3}\sqrt{\mathbb E[m^{-2}]}=0.425\,u=1.66\cdot10^{-3}$, and the two-slice residual $\rho_A$ has RMS $\sigma_2=\frac{2^{-16}}{\sqrt{21}}\cdot0.7355=0.16\,u^2=2.45\cdot10^{-6}$ (the first residual is uniform, so its binade is $e-9-k$ with probability $2^{-k-1}$, giving $\mathbb E\rho^2=2^{2(e-16)}/21$). With independent zero-mean errors and unstructured operands the relative $L_2$ error of a product adds the per-operand contributions in quadrature:

| scheme | model | measured (24 products, Gaussian, median) |
|---|---|---|
| per-operand $\sigma_1$, $\sigma_2$ | $1.659\cdot10^{-3}$, $2.449\cdot10^{-6}$ | $1.656\cdot10^{-3}$, $2.445\cdot10^{-6}$ |
| (a) 1-term | $\sqrt2\sigma_1=2.34\cdot10^{-3}$ | $2.36\cdot10^{-3}$ |
| (b) 1-term, representable | accumulation only | $7.3\cdot10^{-8}$ |
| (c) asymmetric, representable $B$ | $\sigma_2=2.45\cdot10^{-6}$ | $2.46\cdot10^{-6}$ |
| (d) asymmetric, generic $B$ | $\sigma_1=1.66\cdot10^{-3}$ | $1.67\cdot10^{-3}$ |
| (e) Ozaki-2 | $\sqrt{2\sigma_2^2+\sigma_1^4}=4.41\cdot10^{-6}$ | $4.46\cdot10^{-6}$ |
| (f) Ozaki-2 + low-low | $\sqrt2\sigma_2=3.46\cdot10^{-6}$ | $3.49\cdot10^{-6}$ |
| (g) three slices, representable $B$ | accumulation only | $7.6\cdot10^{-8}$ |

## 5. The exponent difference

**Theorem 4.** Let $a_t\le0$, $S_{\max}=|S_C|$, $D_{ij}=S_i-S_j$ and assume the binary32 `exp` has relative error at most $c_e u_{32}$ ($c_e=4$, i.e. 2 ulp, is assumed and asserted in the tests; this is a property of the platform's `exp`, not of IEEE 754 — the precision subagent measured $3.4\,u_{32}$ for numpy's binary32 `exp` on $[-87,0]$).
(a) *Naive:* $\hat S_i=\mathrm{fl}(\hat S_{i-1}+a_i)$, $\hat L_{ij}=\exp(\mathrm{fl}(\hat S_i-\hat S_j))$. Then to first order
$$\Big|\frac{\hat L_{ij}}{L_{ij}}-1\Big|\le u_{32}\big((i-j)\,S_{\max}+|D_{ij}|+c_e\big).$$
(b) *Double-binary32 prefix sums:* if $S_i=\mathrm{hi}_i+\mathrm{lo}_i$ up to $O(u_{32}^2S_{\max})$ and $\hat D_{ij}=\mathrm{fl}\big(\mathrm{fl}(\mathrm{hi}_i-\mathrm{hi}_j)+\mathrm{fl}(\mathrm{lo}_i-\mathrm{lo}_j)\big)$, then
$$\Big|\frac{\hat L_{ij}}{L_{ij}}-1\Big|\le u_{32}\big(2|D_{ij}|+c_e\big)+O(u_{32}^2S_{\max}),\qquad |\hat L_{ij}-L_{ij}|\le c_e\,u_{32}\quad(c_e\ge2).$$

*Proof.* (a) $\hat S_r=(\hat S_{r-1}+a_r)(1+\epsilon_r)$, $|\epsilon_r|\le u_{32}$, so $\hat S_i-\hat S_j-D_{ij}=\sum_{r=j+1}^{i}\epsilon_r(\hat S_{r-1}+a_r)$, each term bounded by $u_{32}S_{\max}(1+O(u_{32}))$ because partial sums of non-positive numbers are monotone. The subtraction adds $u_{32}|D_{ij}|$ and `exp` adds $c_eu_{32}$; $e^{\delta}-1=\delta+O(\delta^2)$.
(b) The two inner subtractions and the outer addition each commit a relative error $u_{32}$; $|\mathrm{hi}_i-\mathrm{hi}_j|\le|D_{ij}|+2u_{32}S_{\max}$ and $|\mathrm{lo}_i-\mathrm{lo}_j|\le2u_{32}S_{\max}$, so $|\hat D_{ij}-D_{ij}|\le2u_{32}|D_{ij}|+O(u_{32}^2S_{\max})$. The absolute bound follows from $\max_{x\ge0}(2x+c_e)e^{-x}=c_e$ for $c_e\ge2$. $\square$

*Tightness of (a).* $a_1=-70$, $a_t=-3\cdot10^{-6}$ for $t\ge2$: since $|a_t|<\frac12\mathrm{ulp}(70)=2^{-18}$ the cumulative sum stagnates, $\hat L_{ij}=1$ while $L_{ij}=e^{-3\cdot10^{-6}(i-j)}$, i.e. relative error $0.72\,(i-j)u_{32}S_{\max}$. At $C=256$ this alone gives forward error $3.2\cdot10^{-4}$ and $\bar a$ error $4.1\cdot10^{-4}$ **for every GEMM scheme, including Ozaki-2 everywhere**, while (b) restores $2.5\cdot10^{-6}$ / $5\cdot10^{-7}$ (`test_naive_exponent_difference_breaks_targets_regardless_of_gemm_count`). Within $S\in[-80,0]$ this — not the GEMM precision — is the largest single error source for inputs with one strong decay early in a chunk followed by slow decay. The pair $(\mathrm{hi},\mathrm{lo})$ costs $O(C)$ operations per chunk and head (TwoSum-compensated accumulation; double-word addition has relative error $\le2u_{32}^2$ per step, Joldes–Muller–Popescu 2017, so $2Cu_{32}^2S_{\max}\le1.5\cdot10^{-10}$).

## 6. Pipeline bounds

Let $\epsilon_L$ bound the relative error of $\hat L$ (Theorem 4), $\epsilon_G,\epsilon_Z,\epsilon_Y$ the Theorem-3 factors of the schemes used for F1, B1, F2, and
$$\mathcal M:=L\circ(|U||V|^\top)\ \ge|M|,\qquad \mathcal W:=L\circ(|U||V|^\top)\circ(|\bar Y||X|^\top)\ \ge|W| .$$

**Theorem 5 (forward).** With $\eta_M=(1+\epsilon_L)(1+\epsilon_G)(1+u_{32})-1$,
$$|\hat Y-Y|\le\big(\eta_M+\epsilon_Y(1+\eta_M)\big)\,\mathcal M|X|,\qquad \frac{\|\hat Y-Y\|_F}{\|Y\|_F}\le(\epsilon_L+\epsilon_G+\epsilon_Y+\text{h.o.t.})\cdot\frac{\|\mathcal M|X|\|_F}{\|Y\|_F}.$$
*Proof.* $\hat M=\mathrm{fl}(\hat L\circ\hat G)$ with $|\hat G-G|\le\epsilon_G|U||V|^\top$ gives $|\hat M-M|\le\eta_M\mathcal M$; then $|\hat Y-Y|\le|\hat Y-\hat MX|+|\hat M-M||X|$ and Theorem 3 applied to $\hat M,X$. $\square$

**Theorem 6 (decay cotangent).** Let $\hat W=\mathrm{fl}(\mathrm{fl}(\hat L\circ\hat G)\circ\hat Z)$ and $\eta_W=(1+\epsilon_L)(1+\epsilon_G)(1+\epsilon_Z)(1+u_{32})^2-1$. Write $\mathrm{Rect}_r(\cdot)=\sum_{i\ge r>j}$, $\mathrm{Tri}_r(\cdot)=\sum_{i\ge j\ge r}$.
(a) Rectangle reduction (2): $\ |\hat{\bar a}_r-\bar a_r|\le\big(\eta_W+\gamma_{C-1}(1+\eta_W)\big)\,\mathrm{Rect}_r(\mathcal W)$.
(b) Rowsum−colsum reduction of Theorem 1: $\ |\hat{\bar a}_r-\bar a_r|\le\eta_W\mathrm{Rect}_r(\mathcal W)+\gamma_{2C-1}(1+\eta_W)\big(\mathrm{Rect}_r(\mathcal W)+2\,\mathrm{Tri}_r(\mathcal W)\big)$.

*Proof.* $|\hat W-W|\le\eta_W\mathcal W$ entrywise. In (2) every entry of the rectangle passes through at most $C-1$ binary32 additions and nothing else is touched. In the autodiff form, exact arithmetic on $\hat W$ returns $\mathrm{Rect}_r(\hat W)$ by Theorem 2, but the computation sums, with at most $2C-1$ operations each, every $\hat W_{ij}$ with $i\ge r$ in a row sum and every $\hat W_{ij}$ with $j\ge r$ in a column sum: rectangle entries once, triangle entries twice. $\square$

Relative to $|\bar a_r|$ the amplification factors are $\kappa_r=\mathrm{Rect}_r(\mathcal W)/|\mathrm{Rect}_r(W)|$ (the intrinsic conditioning of the sum) versus $\kappa_r+2\,\mathrm{Tri}_r(\mathcal W)/|\mathrm{Rect}_r(W)|$. Every rectangle term contains $e^{a_r}$ and the triangle does not, so the second factor exceeds the first by $\gtrsim e^{-a_r}$: at a step with $a_r=-20$ the autodiff form has **no correct digit** in $\bar a_r$ in binary32 (measured relative error $>1$ and $>10^4$ times the rectangle form's, `test_rowcol_destroys_small_components_rectangle_does_not`). In relative $L_2$ over the whole chunk the effect is milder for $S\ge-80$ because those components are small: with exact $G,Z$ the rowcol form is worse by 3.6× in the medians and 5.4× in the maxima (§7), still below target. So the "catastrophic cancellation in $\bar S_i-\bar S_j$" is componentwise-catastrophic and $L_2$-benign in this range; the $10^{-2}$ error quoted in the problem statement is the first-order rounding of $G$ and $Z$ (T3(a)), reproduced in §7.

## 7. Sub-3-GEMM schemes (answer to A1.2)

**Theorem 7 (counts and bounds).** *(i) Representable primary operands* ($U,V,X,\bar Y\in\mathbb F_8$, i.e. activations stored in the engine's native format). Use F1, B1: 1 GEMM each (T3(b), exact up to $\gamma$); slice the binary32 intermediates $M$, $N$ and use T3(c) for F2, B2, B3, B4: 2 GEMMs each. Total **10 GEMMs for 6 contractions = 1.67 per contraction**, with
$$\epsilon_G=\gamma_{n-1},\quad\epsilon_Z=\gamma_{p-1},\quad\epsilon_Y=\tfrac12u^2+\gamma_C(1+2u),$$
so $\bar a$ carries **no $u$-dependent term at all**: $|\hat{\bar a}_r-\bar a_r|\lesssim(\gamma_{n-1}+\gamma_{p-1}+\gamma_{C-1}+\epsilon_L+2u_{32})\,\mathrm{Rect}_r(\mathcal W)$ with zero GEMMs beyond F1 and B1. If only the forward pass and $\bar a$ must be accurate ("selective"), B2–B4 may stay 1-term: **7 GEMMs = 1.17 per contraction**.
*(ii) Generic binary32 operands.* Every inexact operand must be sliced (T3(d) shows one-sided slicing stays first order), so Ozaki-2 on all six contractions costs 18 dense GEMMs = 3.0. Two exact reductions bring it below 3:
- *Triangularity.* Every contraction of the pipeline is triangular: F1 and B1 are needed only on $i\ge j$, and $M$, $N$ are lower triangular in F2, B2, B3, B4. Processing row tiles of height $t$ ($t\mid C$) with the trailing zero block omitted costs exactly a fraction $\phi(C,t)=\frac12(1+\frac tC)$ of the dense MACs for each of the six contractions (row tile $I$ needs columns $\le It$: $\sum_{I=1}^{C/t}t\cdot It=\frac{C(C+t)}2$). Ozaki-2 everywhere then costs $3\phi$: **1.59** ($C=256,t=16$) to **1.875** ($C=64,t=16$) dense GEMM-equivalents per contraction, with *all* cotangents at second-order accuracy.
- *Selectivity.* $\bar a$ needs only $G$ and $Z$; with B2–B4 left 1-term the dense count is 12 GEMMs = **2.0** per contraction ($\bar X,\bar U,\bar V$ then have first-order error $2.4\cdot10^{-3}$).
The bounds of Theorems 5–6 hold with $\epsilon_G=\epsilon_Z=\epsilon_Y=2u^2+\frac14u^4+\gamma_{\cdot+1}(1+u)(1+3u)$.

*Proof.* Counting, plus Theorem 3 inserted into Theorems 5–6; the tile count is asserted against an instrumented engine. $\square$

**Measured relative $L_2$ errors** (median / max over 96 instances per scheme: $(C,n,p)\in\{(64,64,64),(128,128,64),(256,64,128),(256,128,128)\}$ × 4 decay profiles with $S_C\in[-80,0]$ × 6 seeds; Gaussian operands; compensated exponent; `benchmarks/a1_semisep/measure_errors.py`):

| scheme | operands | dense GEMMs /6 | tiled ($C{=}256,t{=}16$) | forward | $\bar a$ (rectangle) | $\bar a$ (rowcol) | $\bar X,\bar U,\bar V$ |
|---|---|---|---|---|---|---|---|
| 1-term | generic | 1.00 | 0.53 | 3.3e-3 / 3.6e-3 | 3.3e-3 / **1.1e-2** | 3.3e-3 / 1.1e-2 | 3.3e-3 |
| Ozaki-2 everywhere | generic | 3.00 | **1.59** | 6.3e-6 / 7.1e-6 | 6.4e-6 / 1.7e-5 | 6.7e-6 / 1.7e-5 | 6.3e-6 / 7.3e-6 |
| generic selective | generic | **2.00** | 1.06 | 6.3e-6 / 7.1e-6 | 6.4e-6 / 1.7e-5 | — | 2.4e-3 |
| exact-product + asymmetric | representable | **1.67** | 0.89 | 2.45e-6 / 2.9e-6 | 1.5e-7 / 4.4e-7 | 5.1e-7 / 2.6e-6 | 2.45e-6 / 2.8e-6 |
| representable selective | representable | **1.17** | 0.62 | 2.45e-6 / 2.9e-6 | 1.5e-7 / 4.4e-7 | — | 1.7e-3 |

Targets: forward $<10^{-5}$, $\bar a<5\cdot10^{-5}$. All rows except 1-term meet both, with margins 1.4× (generic forward, worst instance) to 100× (representable $\bar a$). **Answer to A1.2: yes** — 1.67 (or 1.17 selective) dense GEMMs per contraction when the primary operands are (1,8,7)-representable, and $3\phi(C,t)\in[1.59,1.875]$ or 2.0 (selective) for generic binary32 operands. For generic operands with dense (untiled) GEMMs and all cotangents at second-order accuracy the count is exactly 3.0; I have no scheme below that (see §8.6).

Both the measured $6.3\cdot10^{-6}$ and $2.45\cdot10^{-6}$ agree with the model of §4 ($\sqrt2\cdot4.4\cdot10^{-6}$ and $\sigma_2$); the generic forward margin is therefore structural (a factor 1.6 on noise-like data) and is lost on tie-structured data (§4 remark), where the 4-GEMM variant (f) or a third slice (g) is required.

## 8. Shortcuts that fail (explicit counterexamples; see `kills/KILL-A1-*.md`)

1. **1 GEMM per contraction on generic operands.** T3(a) is first order; measured forward error $3.3\cdot10^{-3}$, 330× over target.
2. **Asymmetric 2-term on generic operands.** T3(d): the unsliced operand leaves $u|A||B|$; measured $2.3\cdot10^{-3}$.
3. **Diagonal equilibration / block-shared exponent shifts.** Power-of-two: bitwise no-op (L4). Non-power-of-two: the 1-term error stays $>10^{-3}$ in this test; the audit's optimised real diagonal scalings (150 random draws + coordinate sweeps) reach at best $1.40\cdot10^{-3}$ from $2.3\cdot10^{-3}$, and the precision subagent found 2–30 % gains from mantissa-aware scales (arbitrarily large only on lattice-structured data). A factor $\approx230$ would be needed.
4. **Rank-$k$ residual correction.** $A-\mathrm{rn}(A)$ is spectrally flat: for $n=128$ the best rank-32 approximation leaves $>50\%$ of its Frobenius norm and $\sigma_1/\mathrm{rms}(\sigma)<2.5$.
5. **Binary32 cumsum-difference exponent.** Theorem 4(a) tightness example: both targets missed by ~30× irrespective of GEMM count.
5a. **Averaging $K$ stochastically rounded GEMMs.** Unbiased rounding makes the error average out only like $K^{-1/2}$: measured $3.31\cdot10^{-3},1.67\cdot10^{-3},8.4\cdot10^{-4},4.2\cdot10^{-4}$ for $K=1,4,16,64$ (error$\cdot\sqrt K=3.3\cdot10^{-3}$ throughout), so $10^{-5}$ needs $K\approx10^5$ GEMMs (`test_averaging_stochastically_rounded_gemms_converges_like_inverse_sqrt_K`).
5b. **Slicing a damped row without the power-of-two guard**, and **forming $W$ as $(L\circ G)\circ Z$**: §1.
6. **Two products for two generic operands: order $u^{3/2}$, not $u^2$.** Consider "oblivious" two-product schemes $ab\approx p_1(a)q_1(b)+p_2(a)q_2(b)$ with slot maps $p,q:\mathbb F_{24}\to\mathbb F_8^2$ applied entrywise (two GEMMs).
   *Proposition A (proved; no hi/lo scheme).* If one slot vanishes somewhere, say $q_2(b_0)=0$, then $\sup_a|p_1(a)q_1(b_0)-ab_0|/(ab_0)>2^{-9}=u/2$. *Proof.* With $g=q_1(b_0)\in\mathbb F_8$ fixed, $x(a)=ab_0/g$ sweeps a full binade-length interval as $a$ ranges over $[1,2)$, so it passes through a midpoint of two consecutive elements of $\mathbb F_8$, where $\operatorname{dist}(x,\mathbb F_8)=\frac12\mathrm{ulp}_8(x)>2^{-9}|x|$; since $p_1(a)\in\mathbb F_8$, $|p_1(a)g-ab_0|=|g||p_1(a)-x|>2^{-9}ab_0$. $\square$ This covers every hi/lo-type split (the low slice of a representable number is 0).
   *Proposition B (proved; a full-size-slot scheme of order $u^{3/2}$).* For an integer $2\le k<2^8$ let $A_1=\mathrm{rn}(\mathrm{fl}(A\frac{k}{k+1}))$, $A_2=\mathrm{rn}(A-A_1)$, $B_1=\mathrm{rn}(B)$, $B_2=\mathrm{rn}(\mathrm{fl}(B-k(B_1-B)))$. Then, entrywise and to first order in $u_{32}$,
   $$|A_1B_1+A_2B_2-AB|\le\Big(\frac{2u}{k+1}(1+ku)+ku^2\frac{k+2}{k+1}\Big)|A||B|+O(ku_{32})|A||B|,$$
   plus the accumulation term $\gamma_n$ of the engine. *Proof.* Scalars: $f-ab=(p_1+p_2-a)b+(q_1-b)(p_1-kp_2)+p_2\,(q_2-(b-k(q_1-b)))$ (expand). $a-p_1$ is exact (Sterbenz, $p_1/a\in[\frac12,2]$), so $|p_1+p_2-a|\le u|a-p_1|\le\frac{u|a|}{k+1}(1+ku)$; $q_1-b$ and $k(q_1-b)$ are exact (16+8 significant bits), so $|q_2-(b-k(q_1-b))|\le(u+u_{32})(1+ku)|b|$ and $|p_2|\le\frac{|a|}{k+1}(1+ku)(1+u)$; finally $p_1-kp_2=ka\delta_1-k(a-p_1)\delta_2$ with $|\delta_i|\le u$, so $|(q_1-b)(p_1-kp_2)|\le ku^2|ab|\frac{k+2}{k+1}$. $\square$ The first-order error of $B_1$ is cancelled because $A_1-kA_2\approx0$. The bound is minimised near $k=\sqrt{2/u}\approx22.6$, where it is $\approx2\sqrt2\,u^{3/2}=6.9\cdot10^{-4}$ (bound $7.3\cdot10^{-4}$ at $k=21$ with the binary32 terms). Measured (`test_two_product_scheme_is_order_u_to_the_three_halves`): worst componentwise ratio to the bound 0.48; relative $L_2$ $1.0$–$1.3\cdot10^{-4}$ on Gaussian and log-uniform operands (1 GEMM: $2.3\cdot10^{-3}$; 3 GEMMs: $4.4\cdot10^{-6}$). The construction is the audit's (`notes/coord1/HUNT-A.md` K5, which also reports an exhaustive scalar maximum $2^{-10.68}$ over all $2^{30}$ pairs of 16-bit significands and $2^{-10.81}$ after table search); the bound and its proof are checked here.
   *Consequence.* Two GEMMs give an intermediate point (12 bits) but miss the forward target by 11× and the $\bar a$ target by 2×; dense generic operands at second-order accuracy still cost 3.
   *Open.* Is $\Theta(u^{3/2})$ optimal for two products, i.e. is there no two-product scheme with error $o(u^{3/2})$? The audit's 2×2-minor argument is heuristic. Registered as follow-up A1-F1; nothing in this theorem depends on it.

## 9. Complexity and crossover model (Gate 3)

Sequence length $N$ cut into $Q=\lceil N/C\rceil$ chunks; $H$ heads; $\mathrm{Gr}$ groups share $(U,V)$, so $G$ is formed once per group and, for B3/B4, $N$ is summed over the heads of a group before the GEMM. Dense MACs per chunk:
$$\text{F1, B3, B4: }\mathrm{Gr}\,nC^2\ \text{each},\qquad\text{F2, B1, B2: }H\,pC^2\ \text{each}.$$
A scheme multiplies each by its GEMM count (§7) and, when tiled, by $\phi(C,t)$. FLOPs $=2\times$MACs. Peak transient workspace per chunk (chunks processed serially): $G$ ($\mathrm{Gr}\,C^2$), $M$ and $Z$ with $W$ formed in place ($2HC^2$), one extra slice plane for $M$ or $N$ ($HC^2$): $(\mathrm{Gr}+3H)C^2$ binary32 scalars. Wire scalars if consecutive chunks live on different shards: one boundary state forward and one costate backward, $2(Q-1)Hnp$. The $O(C^2)$ elementwise work (exp, Hadamard products, slicing, rectangle sums: $\approx12\,HC^2$ binary32 operations per chunk) is a factor $\ge p/4$ below one GEMM and is not tabulated.

$n=p=64$, $H=64$, $\mathrm{Gr}=8$, $C=256$, $t=16$ ($\phi=0.53125$); MACs in units of $10^9$:

| $N$ | $Q$ | 1-term dense | Ozaki-2 dense (baseline) | Ozaki-2 tiled | repr. exact dense | repr. exact tiled | workspace (MiB) | wire scalars |
|---|---|---|---|---|---|---|---|---|
| 1024 | 4 | 3.62 | 10.87 | 5.78 | 6.04 | 3.21 | 50 | 1.57e6 |
| 2048 | 8 | 7.25 | 21.74 | 11.55 | 12.08 | 6.42 | 50 | 3.67e6 |
| 4096 | 16 | 14.50 | 43.49 | 23.10 | 24.16 | 12.83 | 50 | 7.86e6 |
| 8192 | 32 | 28.99 | 86.97 | 46.20 | 48.32 | 25.67 | 50 | 1.63e7 |
| 16384 | 64 | 57.98 | 173.95 | 92.41 | 96.64 | 51.34 | 50 | 3.30e7 |
| 32768 | 128 | 115.96 | 347.89 | 184.82 | 193.27 | 102.68 | 50 | 6.66e7 |

(For $C=64$: $\phi=0.625$, MACs are 4× smaller, workspace 3.1 MiB, wire scalars 5× larger; full table in the JSON.)

**Crossover guards (zero regression at $N=1024$).** (1) Tiling is used only if $C_{\text{eff}}=\min(C,N)\ge2t$ and $t\mid C_{\text{eff}}$; otherwise the contraction is dense, so the tiled cost is never above the dense cost. (2) Every scheme of §7 uses, contraction by contraction, at most as many GEMMs as Ozaki-2, so its cost is $\le$ the 3-GEMM baseline for every $N$, including $N=1024$ ($Q=4$): ratios 0.53 (Ozaki-2 tiled), 0.56 (representable dense), 0.30 (representable tiled). (3) The representable scheme is selected only if `rn(x) == x` holds for the primary operands (an $O(C(n+p))$ check) — otherwise the generic scheme is used; using it on non-representable operands would silently fall back to first-order accuracy (T3(d)). `test_complexity_table_and_crossover_guard` asserts (1)–(2) for all six $N$ and checks the MAC formula against the instrumented engine.

*Caveat on what the model does not say.* In MACs alone the fully sequential recurrence ($2np$ per step and head) is cheaper than any chunked quadratic form ($C(p+n\,\mathrm{Gr}/H)$ per step and head: 18432 vs 8192 at $C=256$, $n=p=64$). The chunked form is preferred for its parallel depth and GEMM shape, not its operation count; THM-A2 treats that trade-off.

## 10. Verification map

| claim | test |
|---|---|
| T1, T2 | `test_rectangle_costate_rowcol_identities_binary64` (complex-step, max abs err $<10^{-11}$; $C\in\{1,2,37,64\}$, $a_t=0$, zero rows) |
| L1 | `test_slicing_lemma_exactness` (2·10⁵ values, ties, binade edges, $2^{-103}$), `test_slicing_relative_bound_fails_below_2pow_minus103` |
| L2, L3, T3(b) | `test_engine_products_are_exact_for_representable_operands` |
| T3(a),(c)–(g) | `test_single_product_componentwise_bounds`, `test_ozaki2_worst_case_exceeds_1e5_on_midpoint_data` |
| L4 | `test_power_of_two_equilibration_is_an_exact_noop` |
| T4 | `test_exponent_difference_error`, `test_naive_exponent_difference_breaks_targets_regardless_of_gemm_count` |
| T6 | `test_abar_rectangle_bound_representable_regime`, `test_rowcol_destroys_small_components_rectangle_does_not` |
| T7 | `test_pipeline_targets_and_gemm_counts`, `test_tiled_triangular_pipeline_halves_the_macs`, `test_ragged_tiles_non_divisible_chunk_length`, `test_extreme_condition_numbers_and_zero_weights` ($\kappa_2\in\{1,10^4,10^8\}$) |
| §8 | `test_rank_k_residual_correction_fails`, `test_asymmetric_split_and_one_term_cannot_reach_1e5_on_generic_operands`, `test_averaging_stochastically_rounded_gemms_converges_like_inverse_sqrt_K`, `test_two_product_scheme_is_order_u_to_the_three_halves` |
| §1 guard | `test_low_slice_underflow_and_power_of_two_row_prescale`, `test_hadamard_order_of_W_matters_under_underflow` |
| T3 remark | `test_ozaki2_bound_is_attained_within_one_percent` |
| §9 | `test_complexity_table_and_crossover_guard` |

## 11. Limitations

- The error targets are met on noise-like (Gaussian) operands, not in the worst case (§4 remark).
- "Representable operands" is an assumption about the caller; guard (3) checks it.
- The (1,8,7) model has no subnormal-aware analysis below $2^{-103}$ beyond the absolute term noted in §1.
- The engine is simulated (`verify/float_formats.py`, numpy `matmul` in binary32); the bounds hold for any accumulation order, but real instructions that fuse or round products differently are outside the model.
- The lower bound "3 dense GEMMs are necessary for two generic operands at second-order accuracy" is not proved (§8.6); the literature scout found neither a sub-3 scheme nor a lower bound.
- Engine portability (literature scout, `notes/coord1/literature/LIT-A1-A2-D1.md` §2.2): binary32 round-to-nearest accumulation matches x86 `VDPBF16PS`-style semantics; Arm `BFDOT` (round-to-odd, subnormals flushed, `FPCR.EBF=0`) and NVIDIA tensor cores (round-toward-zero accumulator) need $2u_{32}$ per accumulation step in every $\gamma$ term. Products of two bf16 values are exact on all three, so the $u$-dependent parts of Theorem 3 are unaffected. Not re-verified by me against vendor documents.
- Cancellation inside $G=UV^T$ or $Z=\bar YX^T$ is intrinsic: all bounds are relative to $|U||V|^T$, $|\bar Y||X|^T$, and an adversarial near-orthogonal construction ($c_i\perp\mathrm{span}(b)$ up to $10^{-3}$) makes $\bar a$ lose three digits with any scheme (audit, HUNT-A §3 C2).
- The rounding-noise model can be defeated by accumulation order as well: 256 positive exact products chosen against sequential summation give $8\cdot10^{-6}$ from accumulation alone (audit, F4); within $\gamma_{255}$, as the bounds say.

## 12. Prior art and what is new

Source: the literature scout's report `notes/coord1/literature/LIT-A1-A2-D1.md` (items it fetched on 2026-12-03; I did not re-fetch them, and bibliographic details should be re-checked before external citation).

- **Costate adjoint** $\bar a_t=\gamma_t\langle\Lambda_t,H_{t-1}\rangle$: textbook adjoint of a linear recurrence (S. G. Johnson, MIT adjoint notes; Maclaurin, Duvenaud, Adams 2015 for a scalar decay). Not claimed.
- **Rectangle form and four-term boundary decomposition**: implemented in the official Mamba-2 Triton backward (`ssd_chunk_scan.py::_chunk_scan_bwd_ddAcs_stable_kernel` and the state-passing kernels); the rowsum−colsum form is kept in that repository "for reference" and commented as numerically unstable. The scout found no paper that states or proves the identity or gives a rounding bound. New here: Theorems 2, 6 (proof and bounds), the observation that rowsum−colsum is componentwise catastrophic but $L_2$-benign, and exact zeros at resets.
- **Cumsum-difference instability** of $L=\exp(S_i-S_j)$: documented by the Mamba-2 authors (NaNs "even with FP32"). New here: Theorem 4 (quantitative bound, double-binary32 remedy, stagnation witness).
- **Two-slice, three-product correction** ("Ozaki-2" in this document): Ootomo and Yokota 2022 (FP16 tensor cores, arXiv:2203.03341) drop the low×low term of Markidis' four-product scheme; Mukunoki, Ozaki, Ogita, Imamura 2020 and Ootomo, Ozaki, Yokota 2024 give $d(d+1)/2$ products for $d$ slices. The elementwise floating-point split used here is the Ootomo–Yokota form, not Ozaki's shared-exponent scheme. New here: bounds in the (1,8,7)/binary32 model with exact domains (Theorem 3), the near-attained worst case $2u^2$, the underflow guard, the representable-operand schemes at 1.67/1.17, the triangular tiling count $3\phi(C,t)$, and the two-product $u^{3/2}$ scheme with its proof.
- **Fewer than 3 products for two generic two-slice operands**: nothing found, in either direction.
