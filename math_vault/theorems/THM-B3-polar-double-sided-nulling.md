# THM-B3 — Polar factor under double-sided subspace nulling: exact spectral geometry, exact adjoints, minimum-FLOP algorithms, and (1,8,7) behaviour

**Problem:** B3. **Worker:** `math-swarm-2-minimax-bilinear` (Part I derived by the `algebra-b3` symbolic sub-worker and
re-checked by the coordinator; Part II by the coordinator).
**Gate 2:** `verify/test_thm_b3_polar_double_sided_nulling.py` (35 tests, ≈1 s; Part I: binary64 identities < 1e-11,
finite differences < 1e-10, 50-digit mpmath, exact SymPy; Part II: (1,8,7) engine).
**Gate 3:** §T8 and `benchmarks/b3_nulling/flops_b3.json` (generator `flops_b3.py` in the same directory).
**Depends on:** THM-B1 (certified chains, engine schemes `S_H`/`S_R`, `verify/b1_engine.py`).

## Answer in one paragraph

`Polar(P_U G P_V) = U_⊥ Polar(U_⊥ᵀ G V_⊥) V_⊥ᵀ` (T1). It satisfies both nulling constraints exactly, has exactly
`rank H` unit singular values and zeros otherwise (T2), and is the unique maximiser of `⟨G, Q⟩` over
`{‖Q‖₂ ≤ 1, U_kᵀQ = 0, QV_k = 0}` when `H = U_⊥ᵀGV_⊥` has full row rank (T3). The naive post-projection
`P_U Polar(G) P_V` has singular values `{0^k, 1^{m−k−p'}, √(1−s_j²)}` with `s = σ(P_U Polar(G) V_k)` — at least
`m − 2k` are exactly 1 — and equals the constrained polar factor iff three explicit conditions hold (T4); it is
second-order accurate for nearly paired singular subspaces (T4.6). Odd polynomials commute with the reduction and
keep exact zeros (`p(0) = 0`), so in exact arithmetic the pre-projected iteration converges on the active block (T5).
The Fréchet derivative is self-adjoint and PSD with norm `1/σ_{m−k}(H)` (T6); the algorithmic adjoint of the quintic
chain costs 3 rectangular + 1 square product per stage and equals the tangent sweep (T7). The FLOP argmin is the
**left-reduced** form (chain on the `(m−k)×n` matrix `U_⊥ᵀGP_V`), never the fused four-term projection (T8).
In (1,8,7) arithmetic the reduced form is also the only one that keeps the constraint: the exact zeros of the ambient
iteration are a *repelling* fixed point (multiplier `p_t'(0) = c₁ > 1`), rounding noise in the nulled directions grows
geometrically, while in reduced coordinates the nulling residual is lift-level and the active singular values inherit
the THM-B1 certificate (Part II).

# Part I — exact arithmetic

## 0.1 Claim ledger for Part I

| Claim | Status | Correction / sharpening |
|---|---|---|
| T1 reduction | **PROVEN** | none |
| T2 spectrum | **PROVEN** | `H` *can* be rank-deficient with `G` of full row rank (explicit example); exact rank formula; at most `k` singular values of `H` vanish; lower bound `σ_min(H) ≥ σ_m(G)·sin θ_min(range V_k, row G)` |
| T3 variational | **PROVEN** | maximiser set = lifted subdifferential of the nuclear norm; unique iff `rank H = m-k`; quadratic growth constant `σ_min(H)/2` |
| T3 Procrustes | **PROVEN with rank fixed at m-k and rank H = m-k; REFUTED otherwise** | rank-free version false (truncated polar keeping `σ_i(H) > 1/2` is nearer); rank-deficient `H`: `Q̃` is infeasible and the minimisers form a continuum |
| T4 naive post-projection | **PROVEN** | exact spectrum `{0^k, 1^{m-k-p'}, sqrt(1-s_j²)}`, `s = σ(P_U Q V_k)`; N&S condition has three parts (T4.3); gap identity and sharp two-sided bound; **new:** `‖Q̃-N‖_F` is second order in the misalignment (T4.6) |
| T5 odd polynomials | **PROVEN** | interlacing `σ_i(G) ≥ σ_i(H) ≥ σ_{i+2k}(G)` is correct and sharp at both ends |
| T6 derivative / adjoint | **PROVEN — the posed formulas are correct** | **new:** `DF` is self-adjoint and PSD (Hessian of `‖P_U G P_V‖_*`), so tangent formula = adjoint formula; `‖DF‖ = 1/σ_{m-k}(H)` (`n>m`) |
| T7 algorithmic adjoint | **PROVEN** (recursions and counts; minimality: forward proven in a stated model, backward UNRESOLVED) | forward 2R+1S, backward 3R+1S per stage. **Correction:** `X̄_0` is *not* nulled by itself; only `Ḡ = P_U X̄_0 P_V/ν` is (or pre-project `Q̄`). **New:** adjoint sweep = tangent sweep; Gram-space adjoint needs 3 rectangular products in total |
| T8 FLOPs | **PROVEN (closed forms = instrumented counts)** | **Correction:** the fused 4-term formula is not cheaper than two one-sided passes (10kmn literal / 8kmn regrouped vs 8kmn); left-reduced coordinates are the FLOP argmin |

Labels used below: **PROVEN** (complete proof here), **NUMERICALLY CONFIRMED** (max error and sizes given), **REFUTED** (explicit counterexample), **UNRESOLVED**.

---


## 0. Notation and standing lemmas

$G\in\mathbb R^{m\times n}$, $m\le n$; $U_k\in\mathbb R^{m\times k}$, $V_k\in\mathbb R^{n\times k}$ with orthonormal columns, $1\le k<m$; $p:=m-k$, $q:=n-k$ (so $1\le p\le q$).
$P_U=I-U_kU_k^\top$, $P_V=I-V_kV_k^\top$, $\tilde G=P_UGP_V$. $U_\perp\in\mathbb R^{m\times p}$, $V_\perp\in\mathbb R^{n\times q}$ are orthonormal bases of the complements, so $P_U=U_\perp U_\perp^\top$, $P_V=V_\perp V_\perp^\top$, and
$$H:=U_\perp^\top GV_\perp\in\mathbb R^{p\times q},\qquad \tilde G=U_\perp HV_\perp^\top .$$
For $M$ with compact SVD $M=A\Sigma B^\top$ ($\Sigma\in\mathbb R^{r\times r}$ positive diagonal, $r=\operatorname{rank}M$): $\operatorname{Polar}(M):=AB^\top$ ($:=0$ if $M=0$). $\langle X,Y\rangle=\operatorname{tr}(X^\top Y)$. $\sigma_1(\cdot)\ge\sigma_2(\cdot)\ge\dots$, with $\sigma_j:=0$ beyond the smaller dimension. $\tilde Q:=\operatorname{Polar}(\tilde G)$, $Q_H:=\operatorname{Polar}(H)$, $r:=\operatorname{rank}H$.

**Lemma 0.1 (well-definedness, limit form).** $\operatorname{Polar}(M)=M\,(M^\top M)^{+1/2}$, where $(\cdot)^{+1/2}$ is the Moore–Penrose inverse of the PSD square root; hence it does not depend on the choice of SVD. Moreover $\|M(M^\top M+\varepsilon I)^{-1/2}-\operatorname{Polar}(M)\|_2\le \varepsilon/(2\sigma_r(M)^2)\to0$.

*Proof.* $M^\top M=B\Sigma^2B^\top$, so $(M^\top M)^{+1/2}=B\Sigma^{-1}B^\top$ and $M(M^\top M)^{+1/2}=A\Sigma B^\top B\Sigma^{-1}B^\top=AB^\top$. Also $(M^\top M+\varepsilon I)^{-1/2}=B(\Sigma^2+\varepsilon)^{-1/2}B^\top+\varepsilon^{-1/2}(I-BB^\top)$ and $M(I-BB^\top)=0$, so $M(M^\top M+\varepsilon I)^{-1/2}=A\,\mathrm{diag}\big((1+\varepsilon/\sigma_i^2)^{-1/2}\big)B^\top$ and $0\le1-(1+x)^{-1/2}\le x/2$. ∎

**Lemma 0.2 (characterisation).** $Z=\operatorname{Polar}(M)$ iff (a) $MZ^\top$ is symmetric PSD, (b) $ZZ^\top Z=Z$, (c) $Z^\top Z$ is the orthogonal projector onto $\operatorname{range}(M^\top)$.

*Proof.* ($\Rightarrow$) $Z=AB^\top$: $MZ^\top=A\Sigma A^\top\succeq0$; $ZZ^\top Z=AB^\top$; $Z^\top Z=BB^\top$. ($\Leftarrow$) By (c), $M(I-Z^\top Z)=0$, so $M=PZ$ with $P:=MZ^\top\succeq0$ and $P^2=MZ^\top ZM^\top=MM^\top$, i.e. $P=(MM^\top)^{1/2}$. By (b),(c), $\operatorname{range}(Z)=Z\operatorname{range}(M^\top)=\operatorname{range}(ZM^\top)=\operatorname{range}(P)$, so $(I-P^+P)Z=0$ and $Z=P^+PZ=P^+M=(MM^\top)^{+1/2}M=\operatorname{Polar}(M)$ (Lemma 0.1 applied to $M^\top$). ∎

**Lemma 0.3 (isometric lift).** If $U\in\mathbb R^{m\times p}$, $V\in\mathbb R^{n\times q}$ have orthonormal columns then $\operatorname{Polar}(UHV^\top)=U\operatorname{Polar}(H)V^\top$, and $UHV^\top$, $H$ have the same nonzero singular values.

*Proof.* If $H=A\Sigma B^\top$ is a compact SVD then $UHV^\top=(UA)\Sigma(VB)^\top$ with $(UA)^\top(UA)=I_r=(VB)^\top(VB)$ is a compact SVD. ∎

**Block coordinates (used in T4).** For $G$ of full row rank write $G=SQ$, $S=(GG^\top)^{1/2}\succ0$, $Q=\operatorname{Polar}(G)$, $QQ^\top=I_m$. With $\hat U=[U_\perp\ U_k]$, $\hat V=[V_\perp\ V_k]$ orthogonal,
$$\hat U^\top Q\hat V=\begin{bmatrix}Z&E\\F&D\end{bmatrix},\qquad \hat U^\top S\hat U=\begin{bmatrix}S_{11}&S_{12}\\S_{21}&S_{22}\end{bmatrix},$$
$Z=U_\perp^\top QV_\perp$ ($p\times q$), $E=U_\perp^\top QV_k$ ($p\times k$), $F=U_k^\top QV_\perp$ ($k\times q$), $D=U_k^\top QV_k$ ($k\times k$). $QQ^\top=I$ gives
$$\text{(Q1)}\ ZZ^\top+EE^\top=I_p,\qquad\text{(Q2)}\ ZF^\top+ED^\top=0,\qquad\text{(Q3)}\ FF^\top+DD^\top=I_k,$$
and $H=U_\perp^\top SQV_\perp=S_{11}Z+S_{12}F$.

---

## T1 (reduction) — PROVEN

**Theorem T1.** For every $G$ (no rank assumption): $\operatorname{Polar}(P_UGP_V)=U_\perp\operatorname{Polar}(H)V_\perp^\top$, and the nonzero singular values of $\tilde G$ and $H$ coincide.

*Proof.* $\tilde G=U_\perp HV_\perp^\top$; apply Lemma 0.3. The right-hand side does not depend on the choice of $U_\perp,V_\perp$ because the left-hand side does not. ∎

*Numerics.* float64: max abs error 1.1e-13 over 30 instances (7 shapes × {generic, rank-deficient, $V_k\subset\operatorname{row}G$, singular subspaces}, incl. $k=1$, $k=m-1$, $m=n$); $\kappa(G)\in\{1,10^4,10^8\}$ via the well-conditioned characterisation of Lemma 0.2 (residuals ≤ 2.3e-15). mpmath 50 digits, $(m,n,k)=(4,6,1)$: 1.1e-50; the $\varepsilon$-limit with $\varepsilon=10^{-36}$: 3.6e-33.

---

## T2 (spectrum, exact nulling, rank) — PROVEN

**Theorem T2.**
1. $U_k^\top\tilde Q=0$ and $\tilde QV_k=0$ exactly.
2. $\tilde Q$ has exactly $r=\operatorname{rank}H$ singular values equal to 1 and $m-r$ equal to 0.
3. $\operatorname{rank}H=\operatorname{rank}(P_UG)-\dim\big(\operatorname{row}(P_UG)\cap\operatorname{range}V_k\big)$. Hence $r=m-k$ iff (c1) $G^\top$ is injective on $\operatorname{range}(U_k)^\perp$ and (c2) $\operatorname{row}(P_UG)\cap\operatorname{range}(V_k)=\{0\}$. If $G$ has full row rank, (c1) is automatic and the deficiency is
$$m-k-r=\dim\{v\in\operatorname{range}V_k\cap\operatorname{row}G:\ U_k^\top(GG^\top)^{-1}Gv=0\}.$$
4. (Genericity.) For fixed $(U_k,V_k)$ the set $\{G:\operatorname{rank}H<m-k\}$ is the zero set of the non-trivial polynomial $\det(HH^\top)$: closed and Lebesgue-null; its complement $\mathcal D$ is open and dense.
5. $\operatorname{rank}H\ge\operatorname{rank}G-2k$; so for full-row-rank $G$ at most $k$ of the $m-k$ singular values of $H$ vanish, and this is attained.
6. For full-row-rank $G$: $\ \sigma_{m-k}(H)\ \ge\ \sigma_m(G)\,\sqrt{1-\|\operatorname{Polar}(G)V_k\|_2^2}=\sigma_m(G)\,\sin\theta_{\min}$, with $\theta_{\min}$ the smallest principal angle between $\operatorname{range}V_k$ and $\operatorname{row}G$. Sharp.

*Proof.* (1) $U_k^\top U_\perp=0$, $V_\perp^\top V_k=0$ and T1. (2) By Lemma 0.3, $\tilde Q=(U_\perp A)(V_\perp B)^\top$ is a compact SVD with $r$ unit singular values; an $m\times n$ matrix has $m$ singular values. (3) $\operatorname{rank}H=\operatorname{rank}\tilde G=\dim P_V\mathcal R$ with $\mathcal R=\operatorname{range}(G^\top P_U)=\operatorname{row}(P_UG)$, and $\dim P_V\mathcal R=\dim\mathcal R-\dim(\mathcal R\cap\ker P_V)$, $\ker P_V=\operatorname{range}V_k$. For full row rank, $v\in\mathcal R$ iff $v=G^\top x$, $x\perp U_k$, and $x=(GG^\top)^{-1}Gv$ is determined by $v\in\operatorname{row}G$. (4) $\det(HH^\top)\ne0$ at $G=U_\perp[I_p\ 0]V_\perp^\top$. (5) Each projector lowers the rank by at most $k$; attained by case (E) of Corollary T4.4. (6) For unit $x\in\mathbb R^p$ put $g=G^\top U_\perp x\in\operatorname{row}G$, $\|g\|\ge\sigma_m(G)$. Then $\|H^\top x\|^2=\|P_Vg\|^2=\|g\|^2-\|V_k^\top g\|^2\ge\|g\|^2(1-\cos^2\theta_{\min})$, and $\cos\theta_{\min}=\|V_k^\top Q^\top\|_2$ because the columns of $Q^\top$ are an orthonormal basis of $\operatorname{row}G$. Sharpness: $V_k\perp\operatorname{row}G$ and $U_k$ = top-$k$ left singular vectors give $\sigma_{m-k}(H)=\sigma_m(G)$. ∎

**Explicit example (rank-deficient $H$, full-row-rank $G$).** $m=2,n=3,k=1$, $G=[I_2\ 0]$, $U_k=e_1$, $V_k=e_2$: $P_UGP_V=e_2e_2^\top[I_2\ 0](I-e_2e_2^\top)=0$, so $H=0$, $\tilde Q=0$, although $\sigma(G)=\{1,1\}$. Mechanism: $G^\top e_2=e_2\in\operatorname{range}V_k$.

*Numerics.* nulling residuals ≤ 1.3e-14; spectrum of $\tilde Q$ within 1.0e-15 of $\{1^r,0^{m-r}\}$; rank formula exact on all 30 instances (deficiencies 0, 1, 2, $k$); bound (6) verified on 40 random instances and attained to 4.4e-16.

---

## T3 (variational characterisation; constrained Procrustes)

Let $\mathcal F=\{Q:\ \|Q\|_2\le1,\ U_k^\top Q=0,\ QV_k=0\}$.

**Theorem T3.1 — PROVEN.** $\max_{Q\in\mathcal F}\langle G,Q\rangle=\|\tilde G\|_*=\|H\|_*$, attained at $\tilde Q$. With $H=A\Sigma B^\top$ a compact SVD and $A_\perp\in\mathbb R^{p\times(p-r)}$, $B_\perp\in\mathbb R^{q\times(q-r)}$ orthonormal complements, the full maximiser set is
$$\mathcal M=\{\,\tilde Q+U_\perp A_\perp CB_\perp^\top V_\perp^\top:\ C\in\mathbb R^{(p-r)\times(q-r)},\ \|C\|_2\le1\,\}.$$
The maximiser is unique iff $r=m-k$ ($H$ of full row rank). In that case, for all $Q\in\mathcal F$,
$$\langle G,\tilde Q\rangle-\langle G,Q\rangle\ \ge\ \tfrac12\,\sigma_{m-k}(H)\,\|Q-\tilde Q\|_F^2 .$$
In every case $\tilde Q$ is the element of $\mathcal M$ of least Frobenius norm and least rank. ($\mathcal M$ is the lift of the subdifferential $\partial\|\cdot\|_*(H)$.)

*Proof.* $Q\in\mathcal F$ iff $Q=P_UQP_V=U_\perp ZV_\perp^\top$ with $Z=U_\perp^\top QV_\perp$, $\|Z\|_2=\|Q\|_2\le1$; and $\langle G,Q\rangle=\langle U_\perp^\top GV_\perp,Z\rangle=\langle H,Z\rangle$. Now $\langle H,Z\rangle=\sum_{i\le r}\sigma_i\,a_i^\top Zb_i\le\sum_i\sigma_i$, with equality iff $a_i^\top Zb_i=1$ for all $i\le r$. Since $\|Zb_i\|\le1=\|a_i\|$, equality in Cauchy–Schwarz forces $Zb_i=a_i$, and likewise $Z^\top a_i=b_i$: $ZB=A$, $Z^\top A=B$. Then $A^\top ZB=I_r$, $A_\perp^\top ZB=A_\perp^\top A=0$, $A^\top ZB_\perp=(Z^\top A)^\top B_\perp=0$, so $Z=AB^\top+A_\perp CB_\perp^\top$ with $C=A_\perp^\top ZB_\perp$, and $\|Z\|_2\le1$ iff $\|C\|_2\le1$. Conversely every such $Z$ attains $\sum\sigma_i$. Because $p\le q$, the block $C$ is non-empty iff $r<p$; this gives uniqueness iff $r=p$. Quadratic growth for $r=p$: each $1-a_i^\top Zb_i\ge0$, so $\|H\|_*-\langle H,Z\rangle\ge\sigma_p\,(p-\langle Q_H,Z\rangle)$, and $\|Z-Q_H\|_F^2=\|Z\|_F^2+p-2\langle Q_H,Z\rangle\le2(p-\langle Q_H,Z\rangle)$ since $\|Z\|_F^2\le p\|Z\|_2^2\le p$. ∎

**Theorem T3.2 (constrained Procrustes).** For a partial isometry $Z$, $\|G-U_\perp ZV_\perp^\top\|_F^2=\|G\|_F^2-2\langle H,Z\rangle+\operatorname{rank}Z$.

* (a) **PROVEN.** If $\operatorname{rank}H=m-k$, then $\tilde Q$ is the unique nearest point to $G$ (Frobenius) among $\{Q:\ U_k^\top Q=0,\ QV_k=0,\ Q$ a partial isometry of rank $m-k\}$, at squared distance $\|G\|_F^2-2\|\tilde G\|_*+m-k$.
* (b) **REFUTED (rank-deficient $H$).** If $r<m-k$, $\tilde Q$ has rank $r$ and is not in that set; the nearest points are the continuum $\tilde Q+U_\perp A_\perp CB_\perp^\top V_\perp^\top$ with $CC^\top=I_{p-r}$, all at the same distance.
* (c) **REFUTED (rank not prescribed).** Among constraint-satisfying partial isometries of *any* rank the nearest one is the truncated polar factor $U_\perp\big(\sum_{i:\sigma_i(H)>1/2}a_ib_i^\top\big)V_\perp^\top$. So $\tilde Q$ is nearest iff $\sigma_r(H)\ge\tfrac12$, a scale-dependent condition. *Counterexample:* $m=n=2$, $k=1$, $U_k=V_k=e_1$, $G=\mathrm{diag}(g,0.2)$: $\tilde Q=e_2e_2^\top$ at squared distance $g^2+0.64$, while the feasible rank-0 partial isometry $Q=0$ is at $g^2+0.04$.
* (d) Remark: the Frobenius projection of $G$ onto the *convex* set $\mathcal F$ is $U_\perp A\min(\Sigma,1)B^\top V_\perp^\top$ (singular-value clipping), also $\ne\tilde Q$ in general.

*Proof.* The distance identity uses $\|Z\|_F^2=\operatorname{rank}Z$. (a),(b): at fixed rank $p$, minimising the distance is maximising $\langle H,Z\rangle$ over $\{ZZ^\top=I_p\}\subset\{\|Z\|_2\le1\}$; by T3.1 the maximisers in the larger set are $AB^\top+A_\perp CB_\perp^\top$, and those with orthonormal rows are exactly the ones with $CC^\top=I_{p-r}$. (c): by Ky Fan's maximum principle $\max\{\langle H,Z\rangle:Z$ partial isometry of rank $\rho\}=\sum_{i\le\rho}\sigma_i(H)$, so the minimal squared distance at rank $\rho$ is $\|G\|_F^2+\sum_{i\le\rho}(1-2\sigma_i(H))$, minimised by keeping exactly the indices with $\sigma_i>\tfrac12$. ∎

*Numerics.* $\langle G,\tilde Q\rangle=\|\tilde G\|_*$ to 2.1e-14 (relative); no violation by 270 random feasible points; alternative maximisers attain the same value to 3.6e-15 while differing from $\tilde Q$ by > 0.5; quadratic growth never violated (168 trials on the 21 full-rank instances); Procrustes distance formula 1.4e-16; truncated-polar gain $1-2\sigma$ reproduced to 3.2e-15; continuum of equidistant minimisers to 2.8e-14.

---

## T4 (naive post-projection $N=P_U\operatorname{Polar}(G)P_V$) — PROVEN

Assume $G$ has full row rank; block notation of §0; $C:=QV_k\in\mathbb R^{m\times k}$; $p':=\min(k,m-k)$; $s_1\ge\dots\ge s_{p'}\ge0$ the singular values of $E=U_\perp^\top QV_k$ (equivalently of $P_UQV_k$).

**Theorem T4.1 (spectrum).** $NN^\top=P_U(I-CC^\top)P_U=U_\perp(I_p-EE^\top)U_\perp^\top$. The $m$ singular values of $N$ are
$$\underbrace{0,\dots,0}_{k}\ ,\quad\underbrace{1,\dots,1}_{m-k-p'}\ ,\quad\sqrt{1-s_j^2}\ \ (j=1,\dots,p').$$
In particular at least $\max(m-2k,0)$ are exactly 1, all lie in $[0,1]$, exactly $\operatorname{rank}E$ of the non-structural ones are $<1$, and $N$ is a partial isometry of rank $m-k$ iff $P_UQV_k=0$.

*Proof.* $N=U_\perp ZV_\perp^\top$ and, by (Q1), $ZZ^\top=I_p-EE^\top$. The eigenvalues of $I_p-EE^\top$ are $1-s_j^2$ ($j\le p'$) and $1$ ($p-p'$ times); $p-p'=\max(m-2k,0)$. ∎

**Theorem T4.2 (angles / CS description).**
1. $\sigma(C)=\sigma(QV_k)=\{\cos\theta_j\}_{j=1}^k$, the cosines of the principal angles between $\operatorname{range}V_k$ and $\operatorname{row}G$ ($C$ is a contraction; $C=0$ iff $V_k\perp\operatorname{row}G$; all cosines are 1 iff $\operatorname{range}V_k\subseteq\operatorname{row}G$).
2. If $\operatorname{rank}C=k$ and $C=W\Gamma Y^\top$ is its thin SVD ($\Gamma=\operatorname{diag}\cos\theta_j$), then $E=(U_\perp^\top W)\,\Gamma Y^\top$, and by the CS decomposition of $W$ against $[U_k\ U_\perp]$: $\sigma(U_k^\top W)=\{\cos\varphi_j\}$, $\sigma(U_\perp^\top W)=\{\sin\varphi_j\}$, with $\varphi_j$ the principal angles between $\operatorname{range}U_k$ and $Q\operatorname{range}V_k$. Hence $s_j^2$ are the eigenvalues of $\Gamma\,(W^\top P_UW)\,\Gamma$, and
$$s_j\le\min\{\sin\varphi_{(j)}\cos\theta_{(1)},\ \sin\varphi_{(1)}\cos\theta_{(j)}\}$$
(decreasing orderings). For $k=1$: $s=\sin\varphi\cos\theta$ exactly, so the single deficient singular value of $N$ is $\sqrt{1-\sin^2\!\varphi\,\cos^2\!\theta}$.

*Proof.* (1) The columns of $Q^\top$ are an orthonormal basis of $\operatorname{row}G$; principal cosines are the singular values of $(Q^\top)^\top V_k$. (2) $W^\top(U_kU_k^\top+U_\perp U_\perp^\top)W=I_k$ gives the CS relation; the inequalities are $\sigma_j(XY)\le\sigma_j(X)\sigma_1(Y)$, $\sigma_j(XY)\le\sigma_1(X)\sigma_j(Y)$. ∎

**Theorem T4.3 (exact necessary and sufficient condition for $N=\tilde Q$).** $N=\tilde Q$ iff all three hold:

* (i) $EE^\top$ is an orthogonal projector $\Pi$ (all $s_j\in\{0,1\}$); equivalently $NN^\top$ is a projector;
* (ii) $S_{11}\Pi=\Pi S_{11}$; equivalently $P_USP_U$ commutes with $NN^\top$;
* (iii) $S_{12}F=0$; equivalently $S_{12}(I_k-DD^\top)=0$; equivalently $P_USU_kU_k^\top QP_V=0$; equivalently $\tilde G=(P_USP_U)\,N$.

In that case $\operatorname{rank}H=m-k-\operatorname{rank}E$. **Corollary (generic case).** If $\operatorname{rank}H=m-k$:
$$N=\tilde Q\iff P_UQV_k=0\ \text{ and }\ P_USU_k\,(I_k-DD^\top)=0,\qquad D=U_k^\top QV_k .$$

*Proof.* $N=\tilde Q$ iff $Z=\operatorname{Polar}(H)$ iff (a),(b),(c) of Lemma 0.2 hold for $(M,Z)=(H,Z)$. (b) $\Leftrightarrow$ $ZZ^\top=I-EE^\top$ is a projector $\Leftrightarrow$ (i). Assume (i) and write $E=XY^\top$ with $X\in\mathbb R^{p\times\rho}$, $Y\in\mathbb R^{k\times\rho}$ orthonormal. Then $X^\top ZZ^\top X=X^\top(I-XX^\top)X=0$, so $Z^\top X=0$; left-multiplying (Q2) by $X^\top$ gives $Y^\top D^\top=0$, hence $ED^\top=0$ and, by (Q2), $ZF^\top=0$. Therefore $HZ^\top=S_{11}ZZ^\top+S_{12}FZ^\top=S_{11}(I-\Pi)$, which is symmetric iff $S_{11}\Pi=\Pi S_{11}$, and then equals $(I-\Pi)S_{11}(I-\Pi)\succeq0$: (a) $\Leftrightarrow$ (ii). Finally $H^\top=Z^\top S_{11}+F^\top S_{21}$ with $\operatorname{range}Z^\top\perp\operatorname{range}F^\top$ (as $FZ^\top=0$), so $\operatorname{range}H^\top\subseteq\operatorname{range}Z^\top$ iff $F^\top S_{21}=0$; and if $S_{12}F=0$ then $H^\top=Z^\top S_{11}$ has range $\operatorname{range}Z^\top$ ($S_{11}\succ0$): (c) $\Leftrightarrow$ (iii). The equivalent forms of (iii): $\|S_{12}F\|_F^2=\operatorname{tr}S_{12}FF^\top S_{21}=\operatorname{tr}S_{12}(I-DD^\top)S_{21}$ by (Q3); and $\tilde G-(P_USP_U)N=P_US(I-P_U)QP_V=U_\perp S_{12}FV_\perp^\top$. Rank: $\operatorname{rank}H=\operatorname{rank}Z=p-\operatorname{rank}\Pi$. For the corollary, $\operatorname{rank}H=p$ forces $\Pi=0$, i.e. $E=0$, and (ii) is void. ∎

**Corollary T4.4 (special cases; all PROVEN by T4.3, all machine-checked).**

* (A) *Paired singular subspaces* ($U_k=[u_i]_{i\in I}$, $V_k=[v_i]_{i\in I}$): $E=0$, $F=0$, $S_{12}=0$; $N=\tilde Q=\sum_{i\notin I}u_iv_i^\top$ and $\sigma(H)=\{\sigma_i(G)\}_{i\notin I}$.
* (B) *Polar-matched pair*: $\operatorname{range}V_k\subseteq\operatorname{row}G$ and $Q\operatorname{range}V_k=\operatorname{range}U_k$ (i.e. $QV_k=U_kD$, $D$ orthogonal). Then $E=0$, $F=0$, and for **every** $S$ (no invariance needed) $\ \tilde Q=N=\operatorname{Polar}(G)-U_kDV_k^\top$: a rank-$k$ downdate, no pre-projection and no zero singular values in the iteration.
* (C) $V_k\perp\operatorname{row}G$ ($C=0$, $D=0$, $FF^\top=I$): $N=\tilde Q$ iff $S_{12}=0$ iff $\operatorname{range}U_k$ is an invariant subspace of $GG^\top$ (a left singular subspace). This is the one-sided statement $\operatorname{Polar}(P_UG)=P_U\operatorname{Polar}(G)\iff GG^\top\operatorname{range}U_k\subseteq\operatorname{range}U_k$.
* (D) $V_k\perp\operatorname{row}G$, generic $U_k$: $E=0$, so $N$ *is* a partial isometry of rank $m-k$ with exact nulling, yet $N\ne\tilde Q$ (condition (iii) fails).
* (E) *Unpaired singular subspaces* ($U_k=[u_i]_{i\in I}$, $V_k=[v_j]_{j\in J}$, $I\cap J=\emptyset$): $E\ne0$ with unit singular values, (i)–(iii) hold, $N=\tilde Q=\sum_{i\notin I\cup J}u_iv_i^\top$ of rank $m-2k$.
* (F) (ii) is not redundant: $U_k=u_1$, $V_k=(v_2+v_3)/\sqrt2$ with $\sigma_2\ne\sigma_3$ satisfies (i),(iii) but $N=\tfrac12(u_2-u_3)(v_2-v_3)^\top+\sum_{i\ge4}u_iv_i^\top\ne\tilde Q$, whose corresponding left vector is $\propto\sigma_2u_2-\sigma_3u_3$.

**Theorem T4.5 (objective gap).** $N\in\mathcal F$, hence $\mathrm{gap}:=\langle G,\tilde Q\rangle-\langle G,N\rangle\ge0$, and

1. (identity) $\ \mathrm{gap}=\|\tilde G\|_*-\operatorname{tr}(P_US)+\langle P_UQV_k,\ GV_k\rangle$.
2. (sharp two-sided bound) with $\delta:=\|\tilde Q-N\|_F^2+\|P_UQV_k\|_F^2-(m-k-r)$,
$$\tfrac12\,\sigma_r(H)\,\delta\ \le\ \mathrm{gap}\ \le\ \tfrac12\,\sigma_1(H)\,\delta ,$$
both sides attained when the nonzero singular values of $H$ are equal. In particular $\mathrm{gap}\ge\tfrac12\sigma_{m-k}(H)\|P_UQV_k\|_F^2$ when $\operatorname{rank}H=m-k$, and then $\mathrm{gap}=0\iff N=\tilde Q$.
3. (a-priori bound, not sharp) $\ \mathrm{gap}\le\|P_USU_kU_k^\top QP_V\|_*+\langle P_UQV_k,GV_k\rangle$.
4. (case $P_UQV_k=0$, exact) $\ \mathrm{gap}=\operatorname{tr}\big[(S_{11}^2+S_{12}FF^\top S_{21})^{1/2}\big]-\operatorname{tr}S_{11}\ \le\ \tfrac12\|S_{11}^{-1/2}S_{12}F\|_F^2$.

*Proof.* $\|N\|_2\le1$ and $N=P_UNP_V$, so $N\in\mathcal F$ and gap $\ge0$ by T3.1. (1) $\langle G,N\rangle=\langle H,Z\rangle=\operatorname{tr}(U_\perp^\top SQP_VQ^\top U_\perp)=\operatorname{tr}(P_US(I-CC^\top))=\operatorname{tr}(P_US)-\langle P_UC,SC\rangle$ and $SC=GV_k$. (2) $\mathrm{gap}=\sum_{i\le r}\sigma_i(1-a_i^\top Zb_i)$ with non-negative terms and $\sum_{i\le r}(1-a_i^\top Zb_i)=r-\langle Q_H,Z\rangle$; and $\|Q_H-Z\|_F^2=r-2\langle Q_H,Z\rangle+\|Z\|_F^2$, $\|Z\|_F^2=p-\|E\|_F^2$, so $r-\langle Q_H,Z\rangle=\delta/2$. (3) $\|H\|_*\le\|S_{11}Z\|_*+\|S_{12}F\|_*\le\operatorname{tr}S_{11}+\|S_{12}F\|_*$ and (1) with $\operatorname{tr}(P_US)=\operatorname{tr}S_{11}$. (4) $E=0$ gives $ZZ^\top=I$, $ZF^\top=0$, $HH^\top=S_{11}^2+S_{12}FF^\top S_{21}$, $\langle H,Z\rangle=\operatorname{tr}S_{11}$; the inequality is concavity of $\operatorname{tr}\sqrt{\cdot}$: $\operatorname{tr}(A+\Delta)^{1/2}\le\operatorname{tr}A^{1/2}+\tfrac12\operatorname{tr}(A^{-1/2}\Delta)$. ∎

**Theorem T4.6 (new: post-projection is second-order accurate).** Let $e_2:=\|E\|_2\|E\|_F$ and $\eta:=\|S_{11}\|_2\,e_2+\|S_{12}F\|_F$. If $\eta<\lambda_{\min}(S_{11})$ then
$$\|\tilde Q-N\|_F\ \le\ e_2+\frac{\eta}{\lambda_{\min}(S_{11})-\eta},\qquad \sigma_m(G)\le\lambda_{\min}(S_{11}),\quad\|S_{11}\|_2\le\sigma_1(G).$$
Consequently, if $(U_k,V_k)$ is an $\varepsilon$-perturbation of a pair of *paired singular subspaces* of $G$, then $E,F,S_{12}=O(\varepsilon)$, so $\|\tilde Q-N\|_F=O(\varepsilon^2)$ and $\mathrm{gap}=O(\varepsilon^2)$, and $N$'s singular values deviate from 1 by $O(\varepsilon^2)$. (For a perturbed polar-matched pair that is not a singular pair, $S_{12}=O(1)$ and the bound is only first order.)

*Proof.* $\|E\|_2<1$ (else $\eta\ge\|S_{11}\|_2\ge\lambda_{\min}$), so $\hat Z:=(I-EE^\top)^{-1/2}Z$ has orthonormal rows and $H_0:=S_{11}\hat Z$ has $\operatorname{Polar}(H_0)=\hat Z$ (Lemma 0.2), $\sigma_p(H_0)=\lambda_{\min}(S_{11})$. $\|Z-\hat Z\|_F=\|I-(I-EE^\top)^{1/2}\|_F=(\sum_j(1-\sqrt{1-s_j^2})^2)^{1/2}\le(\sum_js_j^4)^{1/2}\le e_2$. So $\|H-H_0\|_F\le\|S_{11}\|_2e_2+\|S_{12}F\|_F=\eta$. By the mean-value inequality along the segment $H_t$ (which stays in the full-row-rank set by Weyl) and $\|D\operatorname{Polar}(H_t)\|_{F\to F}\le1/\sigma_p(H_t)$ (T6.4): $\|\operatorname{Polar}(H)-\hat Z\|_F\le\eta/(\lambda_{\min}(S_{11})-\eta)$. Add $\|\hat Z-Z\|_F\le e_2$. Cauchy interlacing gives the bounds on $S_{11}$. ∎

*Numerics (T4).* spectrum identities ≤ 2.3e-15 (30 instances) and 1.3e-50 / 2.5e-50 at 50 digits; cosines 8.9e-16; CS relation 1.3e-15; $k=1$ product formula 2.2e-16; cases (A),(B) (with $D=I$ and with a random orthogonal $D$),(C),(E): $\|N-\tilde Q\|_{\max}\le$ 2.7e-15 (case (B) also 9.4e-51 at 50 digits); cases (D),(F),(G): $\|N-\tilde Q\|_{\max}>10^{-2}$ with exactly the predicted condition failing; gap identity 1.5e-15 (1.1e-50 at 50 digits); two-sided bound never violated and tight to 2.0e-15 for flat $H$; exact $E=0$ gap formula 1.1e-14; T4.6 bound satisfied in all tested cases and the $O(\varepsilon^2)$ rate observed ($\|\tilde Q-N\|_F$: ratio ≈ 100 per decade of $\varepsilon$).

---

## T5 (odd polynomial invariance; interlacing) — PROVEN

For an odd polynomial $f(x)=x\,g(x^2)$ define $f(M):=M\,g(M^\top M)=g(MM^\top)M$ ($=A f(\Sigma)B^\top$ for any SVD of $M$).

**Theorem T5.1.** $f(\tilde G)=P_Uf(\tilde G)P_V=U_\perp f(H)V_\perp^\top$. The singular values of $f(\tilde G)$ are $|f(\sigma_i(H))|$ ($i\le r$) and zeros: zero singular values stay exactly zero ($f(0)=0$), and $U_k^\top f(\tilde G)=0$, $f(\tilde G)V_k=0$.

*Proof.* $\tilde G(\tilde G^\top\tilde G)^j=U_\perp HV_\perp^\top(V_\perp H^\top HV_\perp^\top)^j=U_\perp H(H^\top H)^jV_\perp^\top$ for all $j\ge0$ (the case $j=0$ is $\tilde G$ itself). Sum over the monomials of $g$. ∎

**Corollary T5.2 (chains).** For the stage map $X\mapsto(a_tI+b_tA+c_tA^2)X$, $A=XX^\top$ (the odd polynomial $p_t(x)=a_tx+b_tx^3+c_tx^5$) and $X_0=\tilde G/\nu$: $X_T=U_\perp\,(p_T\circ\dots\circ p_1)(H/\nu)\,V_\perp^\top$ and every iterate satisfies $X_t=P_UX_tP_V$. If $f=p_T\circ\dots\circ p_1$ satisfies $|f(x)-1|\le\epsilon$ on $[\ell,1]$ and the nonzero singular values of $H/\nu$ lie in $[\ell,1]$, then $\|X_T-\tilde Q\|_2=\max_{i\le r}|f(\sigma_i(H)/\nu)-1|\le\epsilon$, including rank-deficient $H$.

*Proof.* Induction with T5.1 and $f_2(f_1(M))=(f_2\circ f_1)(M)$ in the SVD calculus; $X_T-\tilde Q=U_\perp A(f(\Sigma/\nu)-I)B^\top V_\perp^\top$. ∎

**Theorem T5.3 (interlacing).** For $i=1,\dots,m-k$: $\ \sigma_i(G)\ \ge\ \sigma_i(H)\ \ge\ \sigma_{i+2k}(G)$ (with $\sigma_j(G):=0$ for $j>m$). Both ends are attained simultaneously for all $i$. The lower bound is trivial for the last $k$ indices: $\sigma_{m-k}(H)$ has no positive lower bound in terms of $\sigma(G)$ alone (example of T2: $\sigma(G)=\{1,1\}$, $H=0$). Design consequences: any upper bound $\nu\ge\|G\|_2$ is valid for $H$; the lower design end must come from T2(6): $\sigma_{m-k}(H)\ge\sigma_m(G)\sin\theta_{\min}$.

*Proof.* $H$ is the leading $p\times q$ block of $\hat U^\top G\hat V$, obtained by deleting $k$ rows and $k$ columns. Deleting a row replaces $MM^\top$ by a principal submatrix (Cauchy interlacing); deleting a column $c$ replaces $MM^\top$ by $MM^\top-cc^\top$ (Weyl, rank-one downdate). Either way $\sigma_i(M)\ge\sigma_i(M')\ge\sigma_{i+1}(M)$; apply $2k$ times. Sharpness: $V_k=[v_1..v_k]$, $U_k=[u_{k+1}..u_{2k}]$ gives $\sigma(H)=\{\sigma_{2k+1},\dots,\sigma_m,0^{(k)}\}$; $U_k,V_k$ = bottom-$k$ pairs gives $\sigma_i(H)=\sigma_i(G)$. ∎

**Remark T5.4 (finite precision; first-order, NUMERICALLY CONFIRMED).** Exact zeros are a fixed point with multiplier $p_t'(0)=a_t$: a rounding perturbation $\delta\,uw^\top$ with $u\in\operatorname{range}U_k$ is a genuine singular triplet of size $\delta$ and is mapped to $f(\delta)\approx(\prod_ta_t)\,\delta$. For chains with large $a_t$ the nulled subspace is therefore *repelling*; the exact constraint must be re-imposed by a final projection (which does not change the exact result because $X_T=P_UX_TP_V$). Checked: $a_t=3.4445$, $T=3$, $\delta=10^{-9}$, $(m,n,k)=(8,12,2)$: leak $=\delta\prod a_t$ to relative 1.3e-8. A rounding-error bound is left to the precision analysis.

*Numerics.* invariance identities ≤ 2.8e-15 for random odd polynomials of degree 1,3,5,7 on all 30 instances; exact in SymPy over $\mathbb Q[a,b,c]$ (rational $U_k=(3/5,4/5,0)^\top$, $V_k=(5/13,0,12/13,0)^\top$, two composed stages); 9-stage Newton–Schulz quintic converges to $\tilde Q$ to 9.6e-14 (full rank) and 1.4e-13 (rank-deficient $H$, deficiency 2); zero singular values stay below 3.0e-15 under random odd polynomials; interlacing verified on all instances, both ends attained to 1.1e-15.

---

## T6 (exact Fréchet derivative and adjoint) — PROVEN; the posed formulas are correct

Let $\mathcal D=\{G:\operatorname{rank}H=p\}$ (open, dense, T2) and $F(G):=\operatorname{Polar}(P_UGP_V)$. On $\mathcal D$: $H=SQ_H$, $S=(HH^\top)^{1/2}\succ0$, $Q_HQ_H^\top=I_p$, $\Pi_\perp:=I_q-Q_H^\top Q_H$ (projector onto $\ker H$).

**Theorem T6.1 (reduced coordinates).** $H\mapsto Q_H=(HH^\top)^{-1/2}H$ is real-analytic on $\{\operatorname{rank}H=p\}$, and
$$dQ_H=\Omega Q_H+S^{-1}\,dH\,\Pi_\perp,\qquad S\Omega+\Omega S=dH\,Q_H^\top-Q_H\,dH^\top,$$
where $\Omega$ is the unique (skew) solution. The adjoint is
$$\bar H=YQ_H+S^{-1}\bar Q\,\Pi_\perp,\qquad SY+YS=\bar QQ_H^\top-Q_H\bar Q^\top .$$
The two formulas are the *same* linear map: $D\operatorname{Polar}(H)$ is self-adjoint.

*Proof.* Analyticity: $X\mapsto X^{-1/2}$ is analytic on SPD matrices. Differentiate $H=SQ_H$ and $Q_HQ_H^\top=I$: $dH=dS\,Q_H+S\,dQ_H$ and $\Omega:=dQ_H\,Q_H^\top$ is skew. Split $dQ_H=dQ_HQ_H^\top Q_H+dQ_H\Pi_\perp=\Omega Q_H+dQ_H\Pi_\perp$. Right-multiplying $dH$ by $\Pi_\perp$ ($Q_H\Pi_\perp=0$): $dH\,\Pi_\perp=S\,dQ_H\Pi_\perp$. Right-multiplying by $Q_H^\top$: $dH\,Q_H^\top=dS+S\Omega$; subtracting the transpose and using $dS=dS^\top$: $dH\,Q_H^\top-Q_H\,dH^\top=S\Omega+\Omega S$. The Sylvester operator $\mathcal L(X)=SX+XS$ is invertible ($S\succ0$), self-adjoint, and maps skew to skew. Adjoint: $\langle\bar Q,dQ_H\rangle=\langle\bar QQ_H^\top,\Omega\rangle+\langle S^{-1}\bar Q\Pi_\perp,dH\rangle$. Since $\Omega$ is skew, $\langle\bar QQ_H^\top,\Omega\rangle=\tfrac12\langle K,\Omega\rangle$ with $K=\bar QQ_H^\top-Q_H\bar Q^\top$; with $Y=\mathcal L^{-1}K$ (skew), $\tfrac12\langle K,\mathcal L^{-1}R\rangle=\tfrac12\langle Y,dH\,Q_H^\top-Q_H\,dH^\top\rangle=\langle YQ_H,dH\rangle$. ∎

**Theorem T6.2 (ambient coordinates; only $\tilde G,\tilde Q,P_U,P_V$).** Let $\tilde S:=\tilde G\tilde Q^\top=(\tilde G\tilde G^\top)^{1/2}$ and $\hat S:=\tilde S+c\,(I-P_U)$ for any $c>0$ ($\hat S\succ0$). Then
$$\boxed{\ DF(G)[dG]=\tilde\Omega\tilde Q+\hat S^{-1}P_U\,dG\,(P_V-\tilde Q^\top\tilde Q),\qquad \hat S\tilde\Omega+\tilde\Omega\hat S=P_U\,dG\,\tilde Q^\top-\tilde Q\,dG^\top P_U\ }$$
$$\boxed{\ \bar G=DF(G)^*[\bar Q]=\tilde Y\tilde Q+\hat S^{-1}P_U\bar Q\,(P_V-\tilde Q^\top\tilde Q),\qquad \hat S\tilde Y+\tilde Y\hat S=P_U\bar Q\tilde Q^\top-\tilde Q\bar Q^\top P_U\ }$$
The result does not depend on $c$; $\tilde\Omega=P_U\tilde\Omega P_U$; and $\hat S^{-1}P_U=\tilde S^{+}$. For $n=m$ the second term vanishes ($\tilde Q^\top\tilde Q=P_V$).

*Proof.* $F=U_\perp Q_H(U_\perp^\top\,\cdot\,V_\perp)V_\perp^\top$, so $DF[dG]=U_\perp\,dQ_H\,V_\perp^\top$ with $dH=U_\perp^\top dGV_\perp$ and $\bar G=U_\perp\bar HV_\perp^\top$ with $\bar Q_H=U_\perp^\top\bar QV_\perp$. $\hat S=U_\perp SU_\perp^\top+cU_kU_k^\top$, hence $\hat S^{-1}P_U=U_\perp S^{-1}U_\perp^\top$. $X=U_\perp\Omega U_\perp^\top$ satisfies $\hat SX+X\hat S=U_\perp(S\Omega+\Omega S)U_\perp^\top$, which is the stated right-hand side because $U_\perp Q_HV_\perp^\top=\tilde Q$ and $\tilde Q^\top P_U=\tilde Q^\top$; uniqueness since $\hat S\succ0$. $V_\perp\Pi_\perp V_\perp^\top=P_V-\tilde Q^\top\tilde Q$. ∎

**Theorem T6.3 (structure).** On $\mathcal D$:
1. $\bar G=P_U\bar GP_V$, i.e. $U_k^\top\bar G=0$, $\bar GV_k=0$; and $\bar G(\bar Q)=\bar G(P_U\bar QP_V)$.
2. $DF(G)^*=DF(G)\succeq0$: $F=\nabla\Phi$ with the convex $\Phi(G)=\|P_UGP_V\|_*$, so the Jacobian is a symmetric PSD matrix. *The reverse-mode map equals the forward-mode map.*
3. $Q_H\,dQ_H^\top+dQ_H\,Q_H^\top=0$ (tangency) and $DF[dG]=P_U\,DF[dG]\,P_V$.

*Proof.* Let $\mathcal P(X)=P_UXP_V$ (a self-adjoint projector on $\mathbb R^{m\times n}$). $F=F\circ\mathcal P$ gives $DF=DF\circ\mathcal P$, hence $DF^*=\mathcal P\circ DF^*$; $F=\mathcal P\circ F$ gives $DF=\mathcal P\circ DF$, hence $DF^*=DF^*\circ\mathcal P$. (2) Self-adjointness is the last sentence of T6.1 conjugated by the partial isometry $dG\mapsto U_\perp^\top dGV_\perp$; PSD follows from the spectral form T6.4 (all gains $\ge0$); the potential: $\nabla\|H\|_*=\operatorname{Polar}(H)$ where $H$ has full row rank (T3.1: the subdifferential is the singleton $\{Q_H\}$). (3) from T6.1/T6.2. ∎

**Theorem T6.4 (spectral form, norm).** With a full SVD $H=A[\Sigma\ 0][B\ B_\perp]^\top$ and $K=A^\top dH[B\ B_\perp]=[K_1\ K_2]$:
$$A^\top dQ_H[B\ B_\perp]=\Big[\ \frac{(K_1-K_1^\top)_{ij}}{\sigma_i+\sigma_j}\ \Big|\ \Sigma^{-1}K_2\ \Big].$$
So $D\operatorname{Polar}(H)$ is diagonal in an orthonormal basis with gains $0$ (symmetric part of $K_1$, multiplicity $p(p+1)/2$), $2/(\sigma_i+\sigma_j)$ ($i<j$, skew part) and $1/\sigma_i$ (the $p(q-p)$ entries of $K_2$); $\operatorname{rank}DF=p(p-1)/2+p(q-p)$ and
$$\|DF(G)\|_{F\to F}=\begin{cases}1/\sigma_{m-k}(H),&n>m,\\ 2/(\sigma_{m-k}(H)+\sigma_{m-k-1}(H)),&n=m,\ m-k\ge2,\\ 0,&n=m,\ m-k=1.\end{cases}$$

*Proof.* In T6.1, $A^\top\Omega A=\big[(A^\top(dHQ_H^\top-Q_HdH^\top)A)_{ij}/(\sigma_i+\sigma_j)\big]$ and $A^\top dH\,Q_H^\top A=K_1$; $S^{-1}dH\Pi_\perp=A\Sigma^{-1}K_2B_\perp^\top$. ∎

**Theorem T6.5 (boundary of $\mathcal D$).** $F$ is discontinuous at every $G$ with $\operatorname{rank}H<m-k$: for unit $a\perp\operatorname{range}H$, $b\perp\operatorname{range}H^\top$ and every $t\ne0$, $F(G+t\,U_\perp ab^\top V_\perp^\top)=F(G)+\operatorname{sign}(t)\,U_\perp ab^\top V_\perp^\top$: a jump of spectral norm 1 whose limit depends on the direction $(a,b)$ and on the sign of $t$. Approaching the boundary inside $\mathcal D$, $\|DF\|=1/\sigma_{m-k}(H)\to\infty$ ($n>m$).
*Explicit example.* $m=2,n=3,k=1$, $U_k=e_1$, $V_k=e_3$, $G=\begin{bmatrix}1&0&0\\0&0&1\end{bmatrix}$ (full row rank): $H=[0\ 0]$, $F(G)=0$, but $F(G+t\,e_2d^\top)=\operatorname{sign}(t)\,e_2d^\top$ for every unit $d\in\operatorname{span}(e_1,e_2)$ and every $t\ne0$.

*Proof.* $H+t\,ab^\top$ has the compact SVD $A\Sigma B^\top+|t|\,(\operatorname{sign}(t)a)b^\top$. ∎

*Numerics (T6).* dot-product test $|\langle\bar Q,DF[dG]\rangle-\langle\bar G,dG\rangle|\le$ 6.7e-15 (6 shapes incl. $k=1$, $k=m-1$, $m=n$) and ≤ 4.1e-16 relative to $\|DF\|\|\bar Q\|\|dG\|$ on all full-rank instance families ($V_k\subset\operatorname{row}G$, singular subspaces, …); $\kappa(H)=10^4$: 3.4e-16, $\kappa(H)=10^8$: 1.8e-12 (same normalisation); 6th-order central differences ($h=10^{-3}$): JVP 3.1e-12, full FD gradient vs VJP 1.8e-12; ambient = lifted reduced formulas 8.9e-15; independence of $c$ 2.9e-15; $\bar G=P_U\bar GP_V$ 2.2e-15; Jacobian symmetric 9.9e-16, PSD, rank and norm formulas 1.3e-15; boundary jump reproduced to 2.2e-16 for $t=\pm10^{-3},\pm10^{-9}$. mpmath 50 digits $(4,6,1)$: dot-product 4.0e-51; central FD with $h=10^{-17}$: JVP 4.1e-34, VJP 2.2e-34. Exact rational SymPy check of all defining relations and of the adjoint identity at a rational point ($S=\begin{bmatrix}3&1\\1&2\end{bmatrix}$, $Q$ from a Cayley transform).

---

## T7 (algorithmic adjoint of the quintic chain) — PROVEN

Chain: $X_0=P_UGP_V/\nu$ ($\nu$ a constant), $A_t=X_tX_t^\top$, $M_t=a_tI+b_tA_t+c_tA_t^2$, $X_{t+1}=M_tX_t$, $t=0..T-1$; output $X_T$. "R" = rectangular product ($m\times m\times n$ or $m\times n\times m$, $2m^2n$ flops), "S" = square product ($2m^3$ flops).

**Theorem T7.1 (forward sweep: 2R + 1S per stage).** $A_t=X_tX_t^\top$ (R, SYRK), $A_t^2$ (S), $X_{t+1}=M_tX_t$ (R).
*Minimality (PROVEN in the following model, for $c_t\ne0$):* straight-line programs in which each step multiplies two matrices taken from the linear span of $I$, the previously computed matrices and their transposes; linear combinations are free; the stage receives only $X_t$ and must output $X_{t+1}$. A product at most doubles the polynomial degree in the entries of $X_t$, so degree 5 needs at least 3 products. The first product can only be $X_tX_t^\top$ or $X_t^\top X_t$ (cost $\ge2m^2n$); some product must output an $m\times n$ matrix outside $\operatorname{span}\{X_t\}$, which has an $m\times n$ factor or result and costs $\ge2m^2n$; any third product costs $\ge2m^3$. Hence every scheme costs at least $4m^2n+2m^3$ per stage, which 2R+1S attains.
*Outside that model* (exact-arithmetic equivalents, stability deferred to B2): if $A_t$ is carried over from the previous stage by $A_{t+1}=(A_tM_t)M_t$ instead of being recomputed from the iterate, a stage costs 1R+3S ($2m^2n+6m^3$, cheaper when $n>2m$); carrying $W_t$ as well removes all per-stage rectangular products (T7.5).

**Theorem T7.2 (reverse sweep: 3R + 1S per stage).** With $R:=\bar X_{t+1}$:
$$\boxed{\ Z=RX_t^\top,\quad Z_s=Z+Z^\top,\quad K_t=b_tZ_s+c_t(Z_sA_t+A_tZ_s),\quad \bar X_t=M_tR+K_tX_t\ }$$
Products: $RX_t^\top$ (R; only $Z+Z^\top$ is needed, a SYR2K), $Z_sA_t$ (S; $A_tZ_s$ is its transpose), $M_tR$ (R), $K_tX_t$ (R). Stored from the forward sweep: $X_t$ ($mn$ scalars) and $A_t$, $M_t$ ($2m^2$ scalars) per stage; alternatively recompute $A_t,M_t$ from $X_t$ (+1R+1S per stage). Finally
$$\bar G=\tfrac1\nu P_U\bar X_0P_V .$$

*Proof.* $dX_{t+1}=M\,dX+dM\,X$, $dM=b\,dA+c(dA\,A+A\,dA)$, $dA=dX\,X^\top+X\,dX^\top$. Then $\langle R,dX_{t+1}\rangle=\langle MR,dX\rangle+\langle RX^\top,dM\rangle$ ($M$ symmetric); with $Z=RX^\top$: $\langle Z,dM\rangle=\langle bZ+c(ZA+AZ),dA\rangle=:\langle\hat Z,dA\rangle$ ($A$ symmetric), and $\langle\hat Z,dX\,X^\top+X\,dX^\top\rangle=\langle(\hat Z+\hat Z^\top)X,dX\rangle$; $\hat Z+\hat Z^\top=bZ_s+c(Z_sA+AZ_s)=K$. The last formula is the adjoint of $G\mapsto P_UGP_V/\nu$. ∎

*Optimality of 3R per stage in this direct form:* **UNRESOLVED** (we found no scheme with fewer rectangular products and proved no lower bound); T7.5 shows that in exact arithmetic the rectangular count amortises to 3 *in total*.

**Theorem T7.3 (nulling of the cotangent — with a correction).**
1. $\bar G=P_U\bar GP_V$ always, and $\bar G(\bar Q)=\bar G(P_U\bar QP_V)$.
2. **$\bar X_0$ itself is not nulled** in general: with $X_0=\tilde A\,\mathrm{diag}(x_i)\tilde B^\top$ (compact SVD), $f=p_T\circ\dots\circ p_1$, $\alpha=f'(0)=\prod_ta_t$,
$$U_k^\top\bar X_0=U_k^\top\bar Q\,\big[\alpha(I-\tilde B\tilde B^\top)+\tilde B\,\mathrm{diag}(f(x_i)/x_i)\,\tilde B^\top\big],\qquad \bar X_0V_k=\big[\alpha(I-\tilde A\tilde A^\top)+\tilde A\,\mathrm{diag}(f(x_i)/x_i)\tilde A^\top\big]\bar QV_k .$$
The constraint is produced by the final projection (the adjoint of the pre-projection), which must not be skipped.
3. If the seed is pre-projected ($\bar Q=P_U\bar QP_V$), every $\bar X_t$ satisfies $\bar X_t=P_U\bar X_tP_V$ exactly.
4. If $\nu=\|\tilde G\|_F$ is differentiated through: $\bar G=\tfrac1\nu P_U\big(\bar X_0-\langle\bar X_0,X_0\rangle X_0\big)P_V$, still nulled.

*Proof.* (1) as in T6.3(1), using $X_T=P_UX_TP_V$ (T5.2). (3) Induction on T7.2: if $R=P_URP_V$ and $X_t=P_UX_tP_V$ then $A_t=P_UA_tP_U$, $U_k^\top M_tR=a_tU_k^\top R=0$, $Z=P_UZP_U$, $K=P_UKP_U$, and $(M_tR+K_tX_t)V_k=0$. (2) from Lemma T7.4 and self-adjointness. (4) chain rule for $X_0=\tilde G/\|\tilde G\|_F$. ∎

**Lemma T7.4 (Daleckii–Krein form for odd polynomials).** Let $f$ be an odd polynomial and $X=A[\Sigma\ 0][B\ B_\perp]^\top\in\mathbb R^{p\times q}$ a full SVD, $K=A^\top dX[B\ B_\perp]=[K_1\ K_2]$. Then $A^\top Df(X)[dX]\,[B\ B_\perp]=[\Phi_1\ \Phi_2]$ with
$$(\Phi_1)_{ij}=f[\sigma_i,\sigma_j]\,\tfrac{(K_1+K_1^\top)_{ij}}2+f[\sigma_i,-\sigma_j]\,\tfrac{(K_1-K_1^\top)_{ij}}2,\qquad(\Phi_2)_{il}=\frac{f(\sigma_i)}{\sigma_i}(K_2)_{il},$$
$f[x,y]=\frac{f(x)-f(y)}{x-y}$ ($=f'(x)$ if $x=y$), so $f[\sigma_i,-\sigma_j]=\frac{f(\sigma_i)+f(\sigma_j)}{\sigma_i+\sigma_j}$ ($=f'(0)$ if both vanish, and $f(\sigma_i)/\sigma_i:=f'(0)$ if $\sigma_i=0$).

*Proof.* By linearity take $f(x)=x^{2j+1}$, $f(X)=XX^\top X\cdots X$ ($2j+1$ alternating factors). Replacing the factor in odd position $2l+1$ by $dX$ contributes $\sigma_i^{2l}K_{ij'}\sigma_{j'}^{2(j-l)}$; replacing the factor in even position $2l$ by $dX^\top$ contributes $\sigma_i^{2l-1}K_{j'i}\sigma_{j'}^{2(j-l)+1}$ (only for $j'\le p$). For $i,j'\le p$: $\Phi_{ij'}=h_eK_{ij'}+h_oK_{j'i}$ with $h_e=\sum_{l=0}^{j}x^{2l}y^{2j-2l}$, $h_o=\sum_{l=1}^{j}x^{2l-1}y^{2j-2l+1}$ at $(x,y)=(\sigma_i,\sigma_{j'})$, and $h_e+h_o=f[x,y]$, $h_e-h_o=f[x,-y]$. For $j'>p$ only $l=j$ survives: $\sigma_i^{2j}=f(\sigma_i)/\sigma_i$. ∎

**Corollary T7.5 (new: adjoint = tangent; tape-free and Gram-space adjoints).**
1. $Df(X)$ is self-adjoint (its coefficient arrays are symmetric in $(i,j)$), hence for constant $\nu$
$$\bar G=DF_{\text{chain}}(G)^*[\bar Q]=DF_{\text{chain}}(G)[\bar Q].$$
The reverse sweep can be replaced by the *forward tangent sweep* seeded with $\bar Q$ ($dX_{t+1}=M_tdX_t+dM_tX_t$, $dM_t=b_tdA_t+c_t(dA_tA_t+A_tdA_t)$, $dA_t=dX_tX_t^\top+X_tdX_t^\top$; also 3R+1S per stage): no tape at all, at the price of recomputing the primal alongside (total forward+adjoint $(7R+3S)T$ instead of $(5R+2S)T$ plus a tape of $T(mn+2m^2)$ scalars).
2. (Gram-space form; exact arithmetic.) With $W_0=I$, $W_{t+1}=M_tW_t$ (all $M_t,W_t,A_t$ are polynomials in $A_0$: symmetric and commuting), $X_t=W_tX_0$, $A_{t+1}=(A_tM_t)M_t$, $X_T=W_TX_0$: forward = **2R in total** + $(4T-3)$S. Unrolling T7.2,
$$\bar X_0=W_T\bar Q+K_{\rm tot}X_0,\qquad K_{\rm tot}=\sum_{t=0}^{T-1}W_tK_tW_t=D\,w(A_0)[\,\bar QX_0^\top+X_0\bar Q^\top\,],\quad w(A_0):=W_T,$$
driven by $\Psi_t:=\bar X_tX_0^\top$: $\Psi_T=\bar QX_0^\top$, $Z_t=\Psi_{t+1}W_t$, $\Psi_t=M_t\Psi_{t+1}+K_tW_tA_0$. Adjoint = **3R in total** + $(6T-5)$S, with a tape of $3Tm^2$ scalars. Its finite-precision stability is problem B2, not claimed here.

*Proof.* (1) Lemma T7.4. (2) $\bar X_0=M_0\cdots M_{T-1}\bar Q+\sum_tM_0\cdots M_{t-1}K_tW_tX_0$ and $M_0\cdots M_{t-1}=W_t$ by commutativity; $Z_t=\bar X_{t+1}X_t^\top=\Psi_{t+1}W_t$; $\Psi_t=(M_t\bar X_{t+1}+K_tX_t)X_0^\top$. The second expression for $K_{\rm tot}$ is the self-adjointness of the Fréchet derivative of a polynomial at a symmetric argument. ∎

**Corollary T7.6 (algorithmic adjoint vs exact adjoint of T6).** With $x_i=\sigma_i(H)/\nu$,
$$\nu\,\|DF_{\text{chain}}-DF\|_{F\to F}=\max\Big\{\max_i|f'(x_i)|,\ \max_{i<j}|f[x_i,x_j]|,\ \max_{i<j}\frac{|f(x_i)+f(x_j)-2|}{x_i+x_j},\ \max_i\frac{|f(x_i)-1|}{x_i}\ (n>m)\Big\}.$$
The algorithmic adjoint is the exact adjoint of the polynomial map actually computed; it approximates the exact polar adjoint only if $f'$ is small on the spectrum, which a forward error bound $|f-1|\le\epsilon$ does **not** imply. Converged Newton–Schulz ($f'(1)=0$) does converge to T6.

*Proof.* Subtract the diagonal forms of T6.4 and T7.4 in the common SVD basis of $H$. ∎

*Numerics (T7).* forward chain = $U_\perp f(\Sigma_H)V_\perp^\top$ to 8.8e-15; dot-product test 9.8e-15 (6 shapes) and 3.7e-14 on all 30 instance families incl. rank-deficient $H$; JVP and VJP vs complex-step derivative ($h=10^{-30}$; the chain is polynomial) 1.7e-15 / 2.7e-15; vs 6th-order central FD 5.4e-13; $\bar G=P_U\bar GP_V$ 6.1e-15; closed form of $U_k^\top\bar X_0$ 2.2e-15 (and $\|U_k^\top\bar X_0\|_{\max}>10^{-3}$: genuinely not nulled); pre-projected sweep stays nulled 1.7e-14; adjoint = tangent 1.6e-14; Gram-space forward / adjoint / tangent-as-adjoint = direct to 1.4e-15 / 3.5e-15 / 3.6e-15; product counts asserted by an instrumented GEMM counter (forward $2T$R+$T$S, backward $3T$R+$T$S, Gram $2$R+$(4T-3)$S and $3$R+$(6T-5)$S); Lemma T7.4 vs chain JVP 6.1e-15; converged 9-stage Newton–Schulz adjoint → T6 adjoint 4.2e-13; T7.6 norm formula to relative 2.3e-15; $\nu=\|\tilde G\|_F$ variant 5.6e-15. SymPy (exact, polynomial ring $\mathbb Z[x,r,a,b,c]$): $\nabla_X\langle R,M X\rangle=MR+KX$ for fully symbolic $2\times3$ and $3\times4$; one-stage Jacobian symmetric ($2\times3$); $X_{t+1}X_{t+1}^\top=(A_tM_t)M_t$.
*Illustration of T7.6:* $(m,n,k)=(12,20,3)$, coefficients $(3.4445,-4.7750,2.0315)\times5$: forward error $\|X_T-\tilde Q\|_2=0.318$, adjoint relative error $0.479$; $(5,7,2)$, $\times3$: $\max|f-1|=0.318$ but $\max|f'|=5.87=\nu\|DF_{\rm chain}-DF\|$.

---

## T8 (FLOPs) — closed forms PROVEN by enumeration, each equal to an instrumented GEMM count

Model: a $p\times q$ times $q\times r$ product costs $2pqr$; additions, scalings, transposes free.

**Forming $\tilde G$.** $B=U_k^\top G$ ($2kmn$), $C=GV_k$ ($2kmn$), $D=U_k^\top C$ ($2k^2m$).

| variant | products | flops |
|---|---|---|
| fused, as literally written | $B$, $C$, $D$, $U_kB$, $CV_k^\top$, $(U_kD)V_k^\top$ | $10kmn+4k^2m$ |
| fused, regrouped as one rank-$2k$ update $G-U_kB-(C-U_kD)V_k^\top$ | $B$, $C$, $D$, $U_kD$, $U_kB$, $(\cdot)V_k^\top$ | $8kmn+4k^2m$ |
| two successive one-sided projections | $U_k(U_k^\top G)$; $(G_1V_k)V_k^\top$ | $8kmn$ |
| lazy: folded into stage 0, $\tilde G$ never formed | $C$; $A_0=P_U(GG^\top-CC^\top)P_U/\nu^2$; $M_0'=a_0P_U+b_0A_0+c_0A_0^2$; $X_1=(M_0'G-(M_0'C)V_k^\top)/\nu$ | $4kmn+12km^2+4k^2m$ |
| left-reduced (chain runs on $(m-k)\times n$) | $U_\perp^\top G$ by a block Householder reflector $I-YTY^\top$ ($4kmn$); right projector ($4(m-k)kn$); lift $U_\perp X_T$ ($4kmn$) | $12kmn-4k^2n$ |
| fully reduced (chain runs on $(m-k)\times(n-k)$) | both sides by block reflectors ($4kmn+4(m-k)kn$), two lifts (same again) | $16kmn-8k^2n$ |

**Correction to the premise.** The fused 4-term formula is *not* cheaper than two one-sided passes: the leading term is the same $8kmn$ when regrouped ($+4k^2m$) and 25 % larger ($10kmn$) when evaluated as written. Its merit is memory traffic (one read and one write pass over the $m\times n$ operand instead of two each) and that $B$ and $C$ are both computed from the unrounded $G$. No scheme below $8kmn$ for explicit formation is known to us (lower bound **UNRESOLVED**); the lazy variant avoids explicit formation and costs $4kmn+O(km^2)$.

**Chain.** Forward stage $4m^2n+2m^3$ (2R+1S; $3m^2n+m^3$ if SYRK is used for $XX^\top$ and $A^2$); backward stage $6m^2n+2m^3$ (3R+1S, no symmetry saving in the GEMM model). Totals:
$$\text{ambient: }8kmn+T(4m^2n+2m^3),\qquad\text{left-reduced: }12kmn-4k^2n+T\big(4(m-k)^2n+2(m-k)^3\big).$$
Left-reduced beats ambient two-pass for every $T\ge1$: the difference is $T[4n(2mk-k^2)+2(m^3-(m-k)^3)]-4kn(m-k)>0$, relative saving $\approx(2-1/T)\,k/m$. Full reduction beats left reduction only if $T(m-k)^2>mn$ (never for $n=4m$, $T=4$). The Householder set-up ($\approx3mk^2$, non-GEMM) is one-time because $(U_k,V_k)$ are fixed. Gram-space reference (exact arithmetic; stability = B2): forward $4m^2n+(4T-3)2m^3+4kmn+14km^2+4k^2m$, adjoint $6m^2n+(6T-5)2m^3+8kmn$.

**Table** ($n=N$, $m=N/4$, $T=4$; flops; `save` = saving of the best direct variant vs ambient two-pass; `proj` = share of the projection in the two-pass total; full data incl. backward sweeps and workspace scalars in `benchmarks/b3_nulling/flops_b3.json`).

| N | m | k | two-pass total | fused literal | lazy stage-0 | left-reduced | fully reduced | best | save % | proj % | backward (ambient) | Gram fwd (ref.) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 256 | 4 | 1.2163e9 | 1.2185e9 | 1.2153e9 | 1.1810e9 | 1.1811e9 | left-red. | 2.91 | 0.69 | 1.7532e9 | 7.1252e8 |
| 1024 | 256 | 16 | 1.2415e9 | 1.2502e9 | 1.2376e9 | 1.1036e9 | 1.1046e9 | left-red. | 11.11 | 2.70 | 1.7784e9 | 7.3636e8 |
| 1024 | 256 | 64 | 1.3422e9 | 1.3799e9 | 1.3296e9 | 8.4515e8 | 8.5774e8 | left-red. | 37.03 | 10.00 | 1.8790e9 | 8.3467e8 |
| 2048 | 512 | 4 | 9.6972e9 | 9.7057e9 | 9.6931e9 | 9.5552e9 | 9.5553e9 | left-red. | 1.46 | 0.35 | 1.3992e10 | 5.6686e9 |
| 2048 | 512 | 16 | 9.7979e9 | 9.8320e9 | 9.7816e9 | 9.2369e9 | 9.2389e9 | left-red. | 5.73 | 1.37 | 1.4093e10 | 5.7635e9 |
| 2048 | 512 | 64 | 1.0201e10 | 1.0343e10 | 1.0142e10 | 8.0677e9 | 8.0971e9 | left-red. | 20.91 | 5.26 | 1.4496e10 | 6.1488e9 |
| 4096 | 1024 | 4 | 7.7444e10 | 7.7477e10 | 7.7427e10 | 7.6874e10 | 7.6875e10 | left-red. | 0.74 | 0.17 | 1.1180e11 | 4.5223e10 |
| 4096 | 1024 | 16 | 7.7846e10 | 7.7982e10 | 7.7780e10 | 7.5583e10 | 7.5588e10 | left-red. | 2.91 | 0.69 | 1.1221e11 | 4.5602e10 |
| 4096 | 1024 | 64 | 7.9457e10 | 8.0011e10 | 7.9205e10 | 7.0630e10 | 7.0693e10 | left-red. | 11.11 | 2.70 | 1.1382e11 | 4.7127e10 |
| 8192 | 2048 | 4 | 6.1901e11 | 6.1915e11 | 6.1895e11 | 6.1673e11 | 6.1673e11 | left-red. | 0.37 | 0.09 | 8.9389e11 | 3.6128e11 |
| 8192 | 2048 | 16 | 6.2062e11 | 6.2116e11 | 6.2036e11 | 6.1153e11 | 6.1154e11 | left-red. | 1.46 | 0.35 | 8.9550e11 | 3.6279e11 |
| 8192 | 2048 | 64 | 6.2707e11 | 6.2925e11 | 6.2603e11 | 5.9116e11 | 5.9129e11 | left-red. | 5.73 | 1.37 | 9.0194e11 | 3.6886e11 |
| 16384 | 4096 | 4 | 4.9499e12 | 4.9505e12 | 4.9497e12 | 4.9408e12 | 4.9408e12 | left-red. | 0.18 | 0.04 | 7.1490e12 | 2.8882e12 |
| 16384 | 4096 | 16 | 4.9564e12 | 4.9585e12 | 4.9553e12 | 4.9200e12 | 4.9200e12 | left-red. | 0.74 | 0.17 | 7.1554e12 | 2.8943e12 |
| 16384 | 4096 | 64 | 4.9822e12 | 4.9908e12 | 4.9779e12 | 4.8373e12 | 4.8376e12 | left-red. | 2.91 | 0.69 | 7.1812e12 | 2.9185e12 |
| 32768 | 8192 | 4 | 3.9591e13 | 3.9593e13 | 3.9590e13 | 3.9555e13 | 3.9555e13 | left-red. | 0.09 | 0.02 | 5.7183e13 | 2.3098e13 |
| 32768 | 8192 | 16 | 3.9617e13 | 3.9625e13 | 3.9612e13 | 3.9471e13 | 3.9471e13 | left-red. | 0.37 | 0.09 | 5.7209e13 | 2.3122e13 |
| 32768 | 8192 | 64 | 3.9720e13 | 3.9754e13 | 3.9703e13 | 3.9138e13 | 3.9139e13 | left-red. | 1.46 | 0.35 | 5.7312e13 | 2.3219e13 |

Zero-regression guard (all $N$, in particular $N=1024$; asserted in `test_T8_json_table_consistent`): lazy stage-0, left-reduced and fully reduced are $\le$ the two-pass baseline at every $(N,k)$ of the table, and left-reduced is the argmin. Both fused forms exceed the baseline: "fused literal" by 0.17 % ($k=4$) to 2.8 % ($k=64$) at $N=1024$, "fused regrouped" by $4k^2m$ flops; neither should be chosen on FLOP grounds. When $k/m\lesssim1/64$ the left-reduced saving is $<3\,\%$ and the simpler lazy/two-pass ambient forms are adequate.

*Verification.* `test_T8_flop_formulas_match_instrumented_counts`: every closed form equals the instrumented count exactly for $(m,n,k)\in\{(12,40,3),(9,30,1),(10,24,9),(16,64,4)\}$, and all six pipelines (three projection orders, lazy stage-0, left-reduced, fully reduced, Gram-space lazy) return the same matrix to ≤ 2.8e-14.

---

---

# Part II — finite precision: (1,8,7) operands, binary32 accumulation

Engine, unit roundoff `u = 2⁻⁸`, schemes `S_H` (monomial Horner) and `S_R` (round once, centred) and the certified
chains are those of THM-B1. "Certified" below always refers to THM-B1's interval certificate for the singular values.

## FP1 (reduced coordinates: exact nulling + inherited certificate) — PROVEN

**Theorem FP1.** Let `Û_⊥ ∈ ℝ^{m×p}`, `V̂_⊥ ∈ ℝ^{n×q}` (`p = m−k`, `q = n−k`) be the bases actually used, with
`‖Û_⊥ᵀÛ_⊥ − I‖₂ ≤ ε_o`, `‖V̂_⊥ᵀV̂_⊥ − I‖₂ ≤ ε_o`, `‖U_kᵀÛ_⊥‖₂ ≤ ε_u`, `‖V̂_⊥ᵀV_k‖₂ ≤ ε_u`. Let `X̂ ∈ ℝ^{p×q}` be **any**
matrix with `σ(X̂) ⊂ [1−ε, 1+ε]` and `Q̂ = Û_⊥X̂V̂_⊥ᵀ + Δ`, `‖Δ‖₂ ≤ e_lift`. Then

1. `‖U_kᵀQ̂‖₂ ≤ ε_u(1+ε)(1+ε_o)^{1/2} + e_lift` and `‖Q̂V_k‖₂ ≤ ε_u(1+ε)(1+ε_o)^{1/2} + e_lift`;
2. `σ_i(Q̂) ∈ [(1−ε)(1−ε_o) − e_lift, (1+ε)(1+ε_o) + e_lift]` for `i ≤ m−k`, and `σ_i(Q̂) ≤ e_lift` for `i > m−k`.

In particular, if `X̂` is the output of a THM-B1-certified chain run in the (1,8,7) engine on `X₀ = Ĥ/ν` with
`σ(X₀) ⊂ [ρ₀, 1]`, then `ε = ε_T` (the certified chain error) and **none of the constants in (1)–(2) contains the
(1,8,7) unit roundoff**: the nulling residual is determined by the quality of the bases and of the lift alone
(binary64 lift: `≈ 10⁻¹⁶`; binary32 lift with unrounded operands: `O(√m·2⁻²⁴)`).

*Proof.* `σ(Û_⊥), σ(V̂_⊥) ⊂ [(1−ε_o)^{1/2}, (1+ε_o)^{1/2}]`. For a full-column-rank `A`, full-row-rank `C` and `i ≤ p`:
`σ_min(A)σ_i(B)σ_min(C) ≤ σ_i(ABC) ≤ σ_max(A)σ_i(B)σ_max(C)`; `rank(Û_⊥X̂V̂_⊥ᵀ) ≤ p` gives the zeros; Weyl's inequality
adds `e_lift`. (1): `‖U_kᵀÛ_⊥‖₂‖X̂‖₂‖V̂_⊥‖₂ ≤ ε_u(1+ε)(1+ε_o)^{1/2}`. ∎

*Design input.* By T5.3 any `ν ≥ ‖G‖₂` is a valid upper bound for `H`; by T2(6) `σ_{m−k}(H) ≥ σ_m(G)·sin θ_min`. If `Ĥ`
is formed with error `‖Ĥ − H‖₂ ≤ e_H` (binary32, not the (1,8,7) engine), take `ρ₀ ≤ (σ_m(G) sin θ_min − e_H)/ν` (Weyl).
If the lift must itself run through (1,8,7) GEMMs, `e_lift = O(u)` and the constraint is lost at the `10⁻³` level; a
two-slice error-free split of `X̂` (3 GEMMs, THM-A1) restores `O(u²)`.

*Checked* (`test_FP1_…`): `(m−k, n−k, k) ∈ {(16,64,4), (32,128,4)}`, `ρ₀ ∈ {0.1, 0.2}`, both schemes, arbitrary content of
`G` in the nulled directions: nulling residuals `≤ 5.9·10⁻¹⁶` (binary64 lift), `≤ 2.6·10⁻⁷` (binary32 lift); all active
singular values inside the certified interval; `S_R` orthogonality error `≤ 4.4·10⁻⁶`.

## FP2 (ambient coordinates: the null space is repelling) — first-order model, MEASURED; kills "pre-project once"

Let `X̂_t` be the ambient iterates started from `X₀ = P_UGP_V/ν` and `z_t := σ_{m−k+1}(X̂_t)` the largest of the `k`
structurally-zero singular values. By T5.4 an exact zero is a fixed point of every stage with multiplier
`p_t'(0) = c₁^{(t)}`. To first order in `u`:

* **`S_R`** (`X̃ = rn(X̂)` is used in *every* product and in the axpy term): the rounding error `δ = rn(X̂_t) − X̂_t` has a
  component `ζ_t = ‖U_kᵀ δ (I − X̂_t⁺X̂_t)‖₂ = Θ(u)` in the (left-null)×(right-null) block, which is a genuine new singular
  triplet of `X̃` and is mapped by the polynomial: `z_{t+1} ≈ c₁^{(t+1)}(z_t + ζ_t)`.
* **`S_H`** (`X̂⁺ = c₁X̂ + rn(M̂)·rn(X̂)`): the same block of `X̂⁺` is `U_kᵀ(M + δM)(X̂ + δ)(I − X̂⁺X̂) = U_kᵀδM·δ·(…)`, because
  `U_kᵀM = 0` (`M = c₃A + c₅A²`, `range A ⊥ U_k`) and `X̂(I − X̂⁺X̂) = 0`: injection only at `O(u²)`,
  `z_{t+1} ≈ c₁^{(t+1)}z_t + O(ω²u²μ)`; the visible `O(u)` leak `‖U_kᵀX̂‖` is a *tilt* of the active singular vectors.

Every stage that makes certified progress in the normalised gauge and has `h(y) = p(√y)/√y` nonincreasing on `[0, ρ²]`
(all stages designed in THM-B1: `c₃ < 0`) has `c₁ ≥ p(ρ)/ρ > 1`; for the stored chains `c₁ ∈ [1.50, 4.12]` and `c₁ → 15/8`
at convergence. Hence `z_t` grows geometrically for as long as the iteration runs, and once `z_t` enters the
basin `[ρ, 1]` it is driven to 1: the constraint is lost completely.

*Measured* (`test_FP2_…`, `test_FP3_…`; `(m,n,k) = (20,68,4)`, `ρ₀ = 0.2`, rigorous THM-B1 chains, 6 stages):

| scheme / coordinates | `‖U_kᵀX̂_T‖₂` | largest null singular value | active-block orthogonality error |
|---|---|---|---|
| `S_R`, reduced (FP1) | 5.9e-16 | 3.4e-16 | 3.3e-6 … 4.4e-6 |
| `S_R`, ambient, no re-projection | 1.0e-1 | 1.0e-1 (per stage: 3.4e-3, 8.1e-3, 1.6e-2, 3.0e-2, 5.6e-2, 1.0e-1) | 1.0e-3 |
| `S_R`, ambient + final projection | 2.9e-16 | 3.8e-16 | 1.0e-3 (350× worse than reduced) |
| `S_H`, reduced | 4.6e-16 | 4.0e-16 | 5.1e-3 |
| `S_H`, ambient, no re-projection | 2.8e-3 … 3.3e-3 | 5.0e-5 | 4.6e-3 |
| `S_H`, ambient + final projection | 3.0e-16 | 3.9e-16 | 4.6e-3 |

Late-stage growth factors of the `S_R` null singular value are within 25 % of `c₁^{(t)}` (asserted). The loss of the
active-block accuracy of ambient `S_R` has a second cause: its error bound (THM-B1 Lemma R) is proportional to the
*spread of the spectrum around the centre* `c₀`, and `k` zeros make that spread `O(1)`.

**Consequences.** (a) "Pre-project once, then iterate in ambient coordinates" is not a valid (1,8,7) algorithm: with `S_R`
the nulling error reaches `10⁻¹` in 6 stages; with `S_H` it is `O(u)` plus a slowly growing `O(u²c₁ᵗ)` term, and a final
projection is mandatory. (b) Reduced coordinates give exact nulling **and** the `S_R` floor **and** the fewest FLOPs (T8).
(c) Per-stage re-projection in ambient coordinates costs `8kmn` per stage and still does not restore the `S_R` floor
(the spread argument); a deflated centring `R = A − c₀P_U` is the natural fix and is left as a follow-up.

## FP3 (what is *not* certified: distance to the exact constrained polar factor) — MEASURED

The certificates above bound orthogonality and nulling, not `‖Q̂ − Polar(P_UGP_V)‖`. By T6.4 the polar map has
`‖DF‖ = 1/σ_{m−k}(H)`, so an `O(u)` representation error of the input already moves the target by `O(u√p/ρ₀)`; the
rounding of the first iterate is such an error, for every scheme. Measured `‖Q̂ − Q̃‖₂`: `6.3·10⁻³` (`ρ₀ = 0.2`), `1.1·10⁻²`
(`ρ₀ = 0.1`), versus orthogonality errors of `4·10⁻⁶` — the direction error dominates by more than 50× and scales like
`1/ρ₀` (`test_FP_distance_…`). A rigorous bound would need a spectral-norm perturbation theorem for the polar factor along
the chain; only the first-order statement is claimed.

---

## 9. Gate summary

* **Forward map / adjoint (Gate 1).** Forward: T1, T2, T5. Exact reverse-mode adjoint of `G ↦ Polar(P_UGP_V)`: T6.1–T6.2
  (Sylvester form, ambient form, self-adjointness). Algorithmic adjoint of the polynomial chain: T7.2 (3R + 1S per stage),
  T7.3 (nulling of the cotangent), T7.6 (exact gap to the polar adjoint). Rounding: Part II.
* **Machine verification (Gate 2).** 35 tests; binary64 identities < 1e-11; adjoint dot-product tests ≤ 6.7e-15,
  `κ(H) ∈ {10⁴, 10⁸}`; rank-deficient, `k = 1`, `k = m−1`, `m = n` cases; (1,8,7) engine tests of Part II.
* **Complexity (Gate 3).** T8 table for `N ∈ {1024, …, 32768}`, `k ∈ {4, 16, 64}`; zero-regression guard at `N = 1024`:
  the recommended left-reduced form is below the two-pass ambient baseline at every table entry (2.9 % … 37 % at
  `N = 1024`); both fused forms are *above* it and must not be chosen on FLOP grounds. Workspace (binary32 scalars):
  ambient `2mn + 3m²` per stage (THM-B1) plus `2k(m+n)` for the bases; left-reduced `2(m−k)n + 3(m−k)²` plus the reflector
  `k(m + k)`; reverse mode adds the tape `T·(m−k)n` (+ `2T(m−k)²` if `A_t, M_t` are stored). Wire scalars for a
  column-sharded `X` (P shards): the Gram matrix only, `2(P−1)(m−k)(m−k+1)/2` per stage in reduced coordinates —
  a factor `((m−k)/m)²` below the ambient chain.

## 10. Refuted statements (recorded in `kills/KILL-B3-nulling-conjectures.md`)

1. "Naive post-projection gives the constrained polar factor / is a partial isometry": false unless T4.3 (i)–(iii).
2. "`H` has full rank whenever `G` has": false (`G = [I₂ 0]`, `U_k = e₁`, `V_k = e₂` gives `H = 0`).
3. "`Polar(P_UGP_V)` is the nearest constrained partial isometry of any rank": false (truncated polar, `σ_i(H) > 1/2`).
4. "The fused four-term projection is cheaper than two one-sided passes": false (`8kmn + 4k²m` vs `8kmn`).
5. "The cotangent `X̄₀` of the chain is nulled by itself": false; only `P_UX̄₀P_V` is.
6. "A forward error `ε` of the chain implies an adjoint error `O(ε)`": false (`max|f−1| = 0.318`, adjoint error `5.87`).
7. "Pre-project once and iterate in ambient coordinates" in (1,8,7): false (FP2).

## 11. Open

* Minimality of 3 rectangular products per stage for the direct reverse sweep; a lower bound for explicit formation of
  `P_UGP_V` (T7, T8).
* A rigorous (not first-order) bound for the null-direction recursion of FP2 and for the direction error of FP3.
* Deflated centring for an ambient `S_R`; derivative-aware chains (T7.6); stability of the Gram-space forms (problem B2).
