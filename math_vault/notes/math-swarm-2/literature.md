# Prior art for B1 / B3 / C2 (literature scout, math-swarm-2)

Compiled 2026-12-03. Every item carries a status tag:

- **VERIFIED-FROM-SOURCE** — I opened the primary text (arXiv TeX source, spec PDF, author-hosted PDF) and transcribed from it.
- **VERIFIED-SECONDARY** — statement is quoted/restated inside another paper whose source I opened; the original was not opened.
- **ABSTRACT-ONLY** — only the arXiv abstract/metadata was read.
- **UNVERIFIED** — could not open; do not cite a precise statement from this note.
- **OWN-COMPUTATION / OWN-INFERENCE** — not from the literature; my binary64 recomputation or my reasoning. Treat as conjecture until the swarm verifies.

(Downloaded sources and scratch check scripts were removed in the end-of-wave scratch cleanup; every source is cited above by arXiv id / DOI.)

---

## 0. Things that change how the theorems should be stated (read first)

1. **"Greedy composition is optimal" is already a theorem** (Polar Express, Thm 3.1, exact arithmetic, any odd degree, mixed degrees allowed). B1 must cite it and may only claim the *noise-aware / constrained* extension. (§1)
2. **The published Polar Express degree-5 list is NOT the pure greedy Remez optimum.** It is the cushioned + recentred variant (cushion constant `0.02407327424182761`, then optionally `/1.01` safety). Pure greedy stage 1 on [1e-3, 1] is (8.47033, -25.10807, 18.62928), not (8.28721, -23.59589, 17.30039). (§1.4, OWN-COMPUTATION reproduces both.)
3. **Inexact-target optimum is already a theorem** (CANS Prop. 4): for a tolerance band [1-δ, 1+δ] the optimal polynomial is the minimax polynomial on [a(d,δ), 1+δ] with ε(d,a,1+δ)=δ. Any B1 "noise-floor band" result must cite this. (§2)
4. **Gram-space accumulation (B2) is prior art twice over**: Polar Express App. "Fast Polynomial Iteration for Rectangular Matrices" (Alg. 4, restart every 3, +1e-3 I shift) and Dion3 "Gram Newton–Schulz" (Thm + restart after 2, spurious eigenvalue −4e-4 model, float16 over bfloat16). No backward-error theorem in either. (§1.6, §6.4)
5. **Unit-roundoff convention clash**: Polar Express writes ε_mach(bfloat16) = 2^-8; Huang writes ε_bf16 = 2^-7; PROBLEMS.md uses u = 2^-7 for (1,8,7). bfloat16 has 8 significand bits: ulp(1) = 2^-7, round-to-nearest unit roundoff = 2^-8. State which one every bound uses. (§6)
6. **B3 closed form appears not to be stated** in what I could open. Nearest prior art (Muon-OGD, arXiv:2605.08949) uses the *weaker bilinear* constraint U^T Δ V = 0, says it has no analytic form, and solves it by dual subgradient on msign(G + UΛV^T). The two-sided nulling case (U^TΔ=0, ΔV=0) with closed form Polar(P G P') is not there. (§8)
7. **Polar-factor perturbation in the rank-deficient / rectangular case is delicate**: Frobenius same-rank bound 2/(σ_r+σ̃_r) (Li–Sun) holds, its spectral-norm analogue is *false* (explicit 3×3 counterexample, Xu–Zhang 2025), and any rank change forces ‖Q−Q̃‖ ≥ 1. B3 statements about Polar(P G P') under rounding must be same-rank or polynomial-iteration statements, never "exact polar is continuous". (§7)
8. **MXFP4 per the OCP spec is block 32 with E8M0 power-of-two scale. Block 16 is NVFP4** (E4M3 block scale + FP32 tensor scale). C2's "block-16 E2M1" is NVFP4-like, not an OCP concrete format. (§9)

---

## 1. The Polar Express — Amsel, Persson, Musco, Gower

arXiv:2505.16932 (v1 2025-05-22; v5 2026-05-04, ICLR-2026 style; 34 pp.). TeX source read: `dl/2505.16932/src/main_iclr2026.tex`. **VERIFIED-FROM-SOURCE** throughout this section unless tagged.

### 1.1 Problem and main theorem

(Numbering caveat: I read the TeX source, not a rendered PDF. "Theorem 3.1 / 3.2" are inferred from the order of theorem environments in Section 3; the stable identifiers are the labels `theorem:greedy` and `theorem:convergence`. Check the rendered v5 PDF before printing a theorem number in a citation.)

Problem (their eq. (4)/(5)): for odd d, T stages, bounds 0 < ℓ ≤ u,

    p* = argmin_{p = p_T∘…∘p_1, p_t ∈ P_d^odd}  max_{σ(M) ⊂ [ℓ,u]} ‖polar(M) − p(M)‖_2
       = argmin  max_{x∈[ℓ,u]} |1 − p(x)|.

**Theorem 3.1 ("greedy", label `theorem:greedy`).** Let d be odd, ℓ_1 = ℓ, u_1 = u. For t = 1..T define

    p_t = argmin_{p ∈ P_d^odd} max_{x∈[ℓ_t,u_t]} |1 − p(x)|,
    ℓ_{t+1} = min_{x∈[ℓ_t,u_t]} p_t(x),   u_{t+1} = max_{x∈[ℓ_t,u_t]} p_t(x).

Then p* := p_T∘…∘p_1 is optimal and

    max_{[ℓ,u]} |1 − p*(x)| = min over all such compositions = 1 − ℓ_{T+1}.

Furthermore  ℓ_{t+1} = p_t(ℓ_t),  u_{t+1} = 2 − ℓ_{t+1},  max_{[ℓ_t,u_t]} |1 − p_t| = 1 − ℓ_{t+1}.

Remark after the theorem: degrees need not be equal (any sequence d_1..d_T); they cite Lee–Lee–No–Kim (IEEE TDSC 2022, Table 2) as supporting d_t = 5.

Proof structure (Appendix "Proof of Theorem"): Lemma (equioscillation for P_d^odd on [ℓ,u] ⊂ (0,∞), Haar condition, q+2 alternation points for d = 2q+1); Lemma (p*(ℓ) is the minimum, max = 2 − p*(ℓ)); induction using (i) output rescaling c·f with c = 2/(a+b) and (ii) invariance of P_d^odd under input scaling x ↦ bx. The key inequality is on the **ratio** a/b of the image interval: any (T−1)-composition has image ratio a/b ≤ ℓ_T/u_T.

**Theorem 3.2 (convergence).** σ(M) ⊂ [ℓ,1], X_T = p*(M), d = 2q+1:  ‖polar(M) − X_T‖_2 ≤ |1 − ℓ²|^{(q+1)^T}. (Caveat, VERIFIED: the appendix proof's displayed chain ends with exponent (d+1)^T, inconsistent with the statement's (q+1)^T; the statement is the one consistent with Kenney–Laub order q+1. Cite the statement, not the proof display.) Text also says: "When σ_min = ℓ, Polar Express is about twice as fast as Newton-Schulz (cf. Chen & Chow §3.1)".

### 1.2 Degree 3 closed form (their eq. `deg3_solution`)

p(x) = β p_NS(αx), p_NS(x) = (3/2)x − (1/2)x³,

    α = sqrt(3 / (u² + ℓu + ℓ²)),   β = 4 / (2 + ℓu(ℓ+u) α³),

interior extremum at 1/α, E = β − 1. "For u=1, x ↦ p_NS(αx) is the same polynomial derived in Chen & Chow". They state no closed form is known for d ≥ 5.

### 1.3 Degree 5: simplified Remez (Alg. `remezdeg5`)

Alternation set {ℓ, q, r, u}; solve the 4×4 system [x, x³, x⁵, ±1][a b c E]^T = 1 with signs (+,−,+,−); update q,r = sqrt((−3b ∓ sqrt(9b² − 20ac))/(10c)); init q=(3ℓ+u)/4, r=(ℓ+3u)/4; if ℓ/u ≥ 1 − ε_double^{1/3} return the Padé/NS quintic (15/8, −10/8, 3/8) scaled by u. Never more than 5 iterations observed.

### 1.4 Published degree-5 coefficients (Listing "Python code for Polar Express of degree = 5")

    coeffs_list = [
        (8.28721201814563, -23.595886519098837, 17.300387312530933),
        (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
        (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
        (3.3184196573706015, -2.488488024314874, 0.51004894012372),
        (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
        (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
        (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
        (1.875, -1.25, 0.375),  # subsequent coeffs equal this numerically
    ]
    # safety factor for numerical stability (but exclude last polynomial)
    coeffs_list = [(a / 1.01, b / 1.01**3, c / 1.01**5) for (a, b, c) in coeffs_list[:-1]] + [coeffs_list[-1]]

Online stage: `X = G.bfloat16()`; transpose if tall; `X = X / (X.norm(dim=(-2,-1), keepdim=True) * 1.01 + 1e-7)`; per stage `A = X @ X.mT; B = b*A + c*A@A; X = a*X + B@X`. Recommended d = 5, T = 5 or 6, ℓ_1 = 1e-3.

Generated by `optimal_composition(1e-3, 10)` in their offline listing, which (i) solves the quintic on `[max(l, cushion*u), u]` with `cushion=0.02407327424182761`, (ii) **recentres**: multiplies (a,b,c) by `2/(p(l)+p(u))` so that 1 − p(ℓ) = p(u) − 1 on the true [ℓ,u], (iii) sets `l = p(l); u = 2 − l`.

**OWN-COMPUTATION** (`check_published.py`): re-running the transcribed offline code reproduces the 8 published triples to ≤ 2e-14 (stages 1–6), 2.4e-11 (7), 3.9e-9 (8). Resulting certified lower ends (cushioned, no safety factor):

| T | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| ℓ_{T+1} | 0.00828719 | 0.0340343 | 0.134276 | 0.439583 | 0.876441 | 0.998815 | 1 − 1.04e-9 |
| 1 − ℓ_{T+1} | 0.9917 | 0.9660 | 0.8657 | 0.5604 | 0.1236 | 1.185e-3 | 1.04e-9 |

Pure greedy (cushion = 0, i.e. exactly Thm 3.1) from ℓ = 1e-3: ℓ_t = 0.0084703, 0.035428, 0.140229, 0.454107, 0.886552, 0.999084 → 5-stage error 0.1134 vs 0.1236 cushioned. Pure-greedy stage 1 = (8.47032880384807, −25.108074706661874, 18.629275599118014) with min_x p(x)/x = 0.0103 (at x ≈ 0.82); published stage 1 has min p(x)/x = 0.2416.

Other OWN-COMPUTATION facts about the published list (no safety factor): intermediate maxima max_{[0,u_t]} p_t = 1.9917, 1.9660, 1.8657, 1.5604, 1.1236, 1.0012 — i.e. **the iterates deliberately exceed √3 ≈ 1.732 for the first three stages**; cumulative ∏ a_t = 8.29, 34.0, 134.4, 446.0, 1026.1, 1940.6 (with 1.01 safety: 130.4, 428.6, 976.3, 1828.1 for T = 3,4,5,6).

The cushion constant: the optimal quintic on [0.02407327424182761, 1] has p(1) = 1.818182 = 20/11, i.e. E = 9/11 and image ratio (1−E)/(1+E) = 1/10 (OWN-COMPUTATION). So the code's cushion = "the ℓ/u at which one optimal quintic step produces an image of ratio exactly 1/10".

### 1.5 Finite-precision safeguards (§3.4 and Appendix "Finite precision considerations")

Three heuristic modifications, **no rounding-error theorem, no per-stage perturbation model**:

1. *Safety factor.* Round-off can create singular values slightly above u_t; "in some cases p_t(u_t + ε) > u_{t+1} + ε", and a singular value slightly above u_t "could grow to ∞". Fix: replace p_t(x) by p_t(x/1.01). Side effect: singular values converge to 0.999998 instead of 1; safety factor may be omitted in the final iteration. Fig. caption: the optimal quintic for [0.005, 1] "maps singular values near 0.8 down to almost zero and maps 1+ε to ≈ u_{t+1} + 25ε".
2. *Cushioning.* Cites Nakatsukasa–Higham 2012 and Chen–Chow: loss of precision occurs if p_t(σ_i)/σ_i ≪ max_{[σ_min,σ_max]} p_t(x) / σ_max; if p_t(σ_i) < 0 the i-th singular vector changes sign and the method converges to the polar factor of the wrong matrix. "Unlike Newton-Schulz, unscaled Newton, or QDWH, our method is affected by this loss of precision." Fix: "When ℓ_t ≥ u_t/10, we find that p_t(x)/x ≥ 0.236. Therefore, whenever ℓ_t < u_t/10 we select the update rule as though ℓ_t = u_t/10 … (The choice of 10 is somewhat arbitrary. In [the code], we use a different factor.)" Alg. 1 line: argmin over [max(ℓ_t, u_t/10), u_t]. (OWN-COMPUTATION: I could not reproduce "0.236" for the interval [0.1,1] — the optimal quintic there has min p(x)/x = 0.653; the code's cushion gives 0.2206 before recentring and 0.2416 for published stage 1. Treat 0.236 as approximate.)
3. *Normalisation.* Alg. 1 uses X_0 = M/(‖M‖_F + 1e-2), u_1 = 1 ("copied from the original Muon implementation"); the listing uses `norm*1.01 + 1e-7`.

Choice of ℓ: "It is difficult to efficiently find a good lower bound on σ_min, so we are forced to guess… For matrices stored in floating point arithmetic, the singular values are usually larger than machine precision [Boutsikas–Drineas–Ipsen, SIMAX 45(3) 2024, 'Small singular values can increase in lower precision']. We work in bfloat16, which has ε_mach = 2^-8 ≈ 3.91e-3, so we set ℓ = 1e-3."

Related-work claims (VERIFIED as claims made by the authors): Chen–Chow is "equivalent to ours for degree-3"; Lee et al. 2021 "developed a similar method" for scalar sign in homomorphic encryption; CANS is concurrent and "does not establish global optimality of the composed polynomial … or address finite precision considerations".

### 1.6 Appendix material relevant to B2 / B1.2

- **Alg. 4 "Fast Polynomial Iteration for Rectangular Matrices"** (X ∈ R^{m×n}, m > 1.5n, p_t(x) = x h_t(x²)): Y = X^T X; Q_0 = I; R_t = Q_{t−1}^T Y Q_{t−1}; Q_t = Q_{t−1} h_t(R_t); return X Q_T. Cost ((d+3)/2·T + 2α) n³ vs naive ((d−3)/2 + 2α) n³ per stage; cheaper when α > 1.5 T/(T−1). Numerical remedies: restart every 3 stages; first Gram Y = X^T X + 1e-3·I and normalise by ‖X‖_F + 1e-3. Footnote: Q_T → Y^{-1/2}. Speedups: ~2× at α=4, 5× at α=32 (T=6, d=5). No error theorem.
- **Spectral-gap initialisation**: with ‖M‖_F = 1 and power-method lower bound z ≥ 1/√2 on σ_1, σ_2..σ_n ≤ sqrt(1−z²); cubic p(x)=ax+bx³ with p(z)=p(sqrt(1−z²))=1:
  a = [z²(z + s) − s] / [z s (2z² − 1)], b = (s − z)/[z s (2z² − 1)], s = sqrt(1 − z²).
  General k: σ_i ∈ [σ̃_i, sqrt(‖M‖_F² − Σ_{j≠i, j≤k} σ̃_j²)] from subspace iteration (Cauchy interlacing gives σ̃_k ≤ σ_k).

---

## 2. CANS — Grishina, Smirnov, Rakhuba

"Accelerating Newton-Schulz Iteration for Orthogonalization via Chebyshev-type Polynomials", arXiv:2506.10935 (v1 2025-06-12, v2 2026-02-24). TeX source read: `dl/2506.10935/src/main.tex`. **VERIFIED-FROM-SOURCE.**

Notation: L_n = odd polynomials of degree 2n−1 (dim n); p_{n,a,b} = best uniform odd approximation of 1 on [a,b]; ε(n,a,b) its error.

- **Thm 1** (Chebyshev alternance for odd polynomials on [a,b], 0<a<b): uniqueness; optimal iff n+1 alternation points.
- **Prop. 1**: (i) alternation points include a and b; (ii) p(x_j) = 1 − (−1)^j ε; (iii) p' has a local max at 0, decreases on [0,x_1], and p'(0) ≥ (1−ε)/a; (iv) scale invariance ε(n,ta,tb) = ε(n,a,b), p_{n,ta,tb}(tx) = p_{n,a,b}(x).
- **Prop. 2 (degree 3 closed form).**

      p_{2,a,b}(x) = 2((a²+ab+b²) x − x³) / (2((a²+ab+b²)/3)^{3/2} + a²b + b²a),
      maximiser e = sqrt((a²+ab+b²)/3),
      ε(2,a,b) = [2((a²+ab+b²)/3)^{3/2} − a²b − b²a] / [2((a²+ab+b²)/3)^{3/2} + a²b + b²a].

  OWN-COMPUTATION: identical to Polar Express (α,β) form to 1e-15 on four test intervals.
- Recursion a_{n+1} = 1 − ε(2,a_n,b_n), b_{n+1} = 1 + ε(2,a_n,b_n). **Prop. 3**: ε_{n+1} ≤ ε_n² and lim ε_{n+1}/ε_n² = 3/4 (appendix: lim (b_{n+1}−a_{n+1})/(b_n−a_n)² = 3/8). **Cor.**: from [a_0, 1], n ≥ ⌈log_2(ln ε / ln(1 − a_0))⌉ stages suffice. (OWN-COMPUTATION confirms 0.7585 → 0.7502 → 0.7500.)
- Higher degrees: "finding explicit formulas seems to be unrealistic"; Remez (their Appendix) for degree ≥ 5. Composition optimality is **not** proven (they credit Polar Express for that and say Polar Express "is restricted to the exact case").
- **Normalisation via Gelfand's formula**: σ_1(A) ≤ ‖(A^T A)^k‖_F^{1/(2k)}; (A^TA)^i are reused by the first NS step, so "for third-degree polynomials, we do not need to save extra matrices". This is a *deterministic* upper bound (no overshoot probability). OWN-INFERENCE: overestimate factor ≤ r^{1/(4k)}, r = rank (e.g. 8192^{1/8} = 3.08 for k=2, 8192^{1/16} = 1.76 for k=4) — relevant to B1 part 2.
- **Inexact (δ-band) design, Prop. 4.** P_{d,δ} = {p ∈ L_d : x ≤ p(x) ≤ 1+δ on [0,1−δ]; 1−δ ≤ p(x) ≤ 1+δ on [1−δ,1+δ]}; 𝔞_δ(p) = sup{x ∈ [0,1−δ] : p(x) < 1−δ}. Then (i) there is a unique a = a(d,δ) ∈ (0,1−δ) with ε(d,a,1+δ) = δ; (ii) min_{p∈P_{d,δ}} 𝔞_δ(p) is uniquely attained by q_{d,δ} = p_{d,a,1+δ}; (iii) q_{d,δ}(x) ≥ c x on [0,a], c = (1−δ)/a > 1; (iv) if the third alternation point x_2 ≥ 1−δ, q_{d,δ} also maximises p'(0) over P_{d,δ}. Remark: (iv) holds for d=2 always; numerically for d=3 when δ ≥ 0.073, d=4 when δ ≥ 0.201. Compositions are built backwards from the target δ ("δ-orthogonalization", binary search on the left end).
- Published coefficient sets (Appendix "Polynomials"), e.g. "CANS, eps=0.3, order=5, iter=5, mm=15":
  (8.492217149995927, −25.194520609944842, 18.698048862325017), (4.219515965675824, −3.1341586924049167, 0.5835102469062495), (4.102486923388631, −3.0527342942729288, 0.5742243021935801), (3.6850049522776493, −2.756862315006488, 0.5405198817097779), (2.734387280007103, −2.036641382834855, 0.4592314693659632);
  and order-3 sets for eps = 0.3 (7 stages), 0.00188, 0.00443, 0.0035 (9 stages each); You Jiacheng's rational /1024 sets are also listed.

---

## 3. Chen & Chow 2014

Jie Chen, Edmond Chow, "A Stable Scaling of Newton-Schulz for Improving the Sign Function Computation of a Hermitian Matrix", Preprint ANL/MCS-P5059-0114 (23 pp.). The ANL URL returned 403; read from the author mirror `faculty.cc.gatech.edu/~echow/pubs/chen-chow-2014.pdf` (`txt/chenchow.txt`). **VERIFIED-FROM-SOURCE.** (The title "A Newton–Schulz variant for improving the initial convergence in matrix sign computation" appears in others' bibliographies with the same preprint number; I found only the "Stable Scaling" title on the PDF.)

- Thm 2.1: among odd cubics monotone on [0,1] mapping [0,1] to itself, NS f(x) = x(3−x²)/2 maximises g'(0) (= 3/2).
- Scaled mapping (their (3.3)–(3.5)): g(x) = (3/2)αx − (1/2)α³x³, 1 ≤ α ≤ √3; optimal α from g(x_0) = g(1):

      α_k = sqrt(3 / (1 + x_k + x_k²)),   x_{k+1} = (1/2) α_k x_k (3 − α_k² x_k²),
      X_{k+1} = (1/2) α_k X_k (3I − α_k² X_k²),   X_0 = A/λ_|max|,  x_0 = λ_|min|/λ_|max|.

  Normalisation differs from Polar Express/CANS: the maximum of g is 1 (image [g(x_0), 1]), not centred on 1.
- Thm 3.2: x_k → 1 quadratically, lim |h(x)−1|/|x−1|² = 3/8; early phase log(x_k/x_0) ≈ k log((3/2)√3) vs k log(3/2) for NS (ratio 2.35).
- Thm 3.3: convergence (quadratic) for *any* x_0 ∈ (0,1) — a wrong lower-bound guess only costs iterations.
- **Instability and fix (§4)**: the optimal scaling "is numerically unstable at convergence"; cause (per Nakatsukasa–Higham 2012): the mapping significantly decreases the largest eigenvalue (g(1) small). Fix: threshold t on g(1): solve (3/2)α̂ − (1/2)α̂³ = t and use α = min{sqrt(3/(1+x_0+x_0²)), α̂}; t = 0.1 chosen empirically (t = 0.01 stagnates above machine precision); α̂ = 1.69… (OWN-COMPUTATION: 1.6977), rate ratio 2.30 instead of 2.35.
- Table 4.1 (iterations to 1e-16 backward error): κ = 1e2/1e4/1e6/1e8/1e10/1e12/1e14/1e16 → NS 17/28/39/51/62/74/85/96; stable scaled NS 10/15/19/24/29/34/39/44; Newton (Byers–Xu) 6/7/7/8/8/8/9/9; DWH-QR 4/5/5/5/5/5/6/6.
- "Relation to polar decomposition": replace X_k² by X_k^* X_k; "mathematical and numerical properties can be established analogously".

---

## 4. Zolotarev compositions — Nakatsukasa & Freund 2016; QDWH

Nakatsukasa, Freund, SIAM Review 58(3):461–493, 2016. Read from `math.ucdavis.edu/~freund/zolosirev.pdf` (`txt/zolo.txt`). **VERIFIED-FROM-SOURCE.**

- Error of the type-(2r+1,2r) Zolotarev function on [−1,−ℓ]∪[ℓ,1] (their (3.7)–(3.8)): 2/(ρ^n + 1) ≤ ‖sign − Z_n‖_∞ ≤ 2/(ρ^n − 1), ρ(ℓ) = exp(π K(μ') / (4 K(μ))), μ = (1−√ℓ)/(1+√ℓ), μ' = sqrt(1−μ²); ‖sign − Z_{2r+1}(·;ℓ)‖_∞ = C_{2r+1} ρ^{−(2r+1)}, 1 ≤ C ≤ 2/(1−ρ^{-1}).
- **Thm 3.3 (composition).** With scaled Ẑ (Ẑ(1)=1) and ℓ_1 := Ẑ_{2r_1+1}(ℓ;ℓ): Ẑ_{2r_2+1}(Ẑ_{2r_1+1}(x;ℓ); ℓ_1) = Ẑ_{(2r_1+1)(2r_2+1)}(x;ℓ). **Cor. 3.4**: k-fold version, type (∏(2r_i+1), ∏(2r_i+1) − 1). So for rationals the composition is not merely optimal among compositions (as for polynomials) — it *is* the unconstrained best rational approximant of the composite type.
- **Thm 3.5**: error_{k+1} = C_{k,r} (error_k)^{2r+1}, (1−ρ^{-1})^{2r+1} ≤ C_{k,r} ≤ 1/(1−ρ^{-(2r+1)}).
- Table 3.1 (smallest k with Ẑ_{(2r+1)^k}([ℓ,1]) ⊂ [1−1e-15, 1]), κ = 1/ℓ ∈ {1.001, 1.01, 1.1, 1.2, 1.5, 2, 10, 1e2, 1e3, 1e5, 1e7, 1e16}: r=1 (QDWH) 2 2 2 3 3 3 4 4 4 5 5 6; r=2: 1 2 2 2 2 2 3 3 3 3 4 4; r=3: 1 1 2 2 2 2 2 2 3 3 3 3; r=8: 1 1 1 1 1 1 2 2 2 2 2 2. Type ≈ (281,280) needed for κ ≤ 1/u in double.
- QDWH (Nakatsukasa–Bai–Gygi, SIMAX 31(5) 2010): "For matrices with condition number no greater than 1e16, the DWH method needs at most six iterations for convergence with the tolerance 1e-16" — ABSTRACT-ONLY (abstract text read inside the Polar Express .bib). DWH coefficient formulas a_k = h(ℓ_k), b_k = (a_k−1)²/4, c_k = a_k + b_k − 1 are restated in Chen–Chow p. 3 (VERIFIED-SECONDARY).
- **Polynomial vs rational depth**: the only side-by-side table I found is Chen–Chow Table 4.1 above (44 cubic stages vs 6 DWH stages at κ = 1e16). No theorem comparing optimal polynomial-composition depth to Zolotarev depth was found.
- Nakatsukasa–Higham, SIMAX 33(2) 2012 (backward stability): ABSTRACT-ONLY — iteration X_{k+1} = f(X_k) is backward stable if (1) each step is mixed backward–forward stable and (2) "f does not significantly decrease the size of any singular value relative to the largest singular value"; "the Newton–Schulz iteration is only conditionally stable".
- Higham, *Functions of Matrices*, Ch. 5 (sample chapter, MIMS EPrint 2008.39) **VERIFIED-FROM-SOURCE**: Thm 5.8 (Kenney–Laub): Padé iteration X_{k+1} = X_k p_{ℓm}(I−X_k²) q_{ℓm}(I−X_k²)^{-1}; for ℓ ≥ m−1, ‖I − A²‖ < 1 ⇒ ‖I − X_k²‖ < ‖I − A²‖^{(ℓ+m+1)^k}. Thm 5.13: any superlinearly convergent sign iteration is stable with L_g(S,E) = (E − SES)/2; limiting accuracy estimate ‖S‖² u.

---

## 5. Best polynomial approximation of sgn on two intervals — Eremenko & Yuditskii

"Uniform approximation of sgn x by polynomials and entire functions", arXiv:math/0604324 (J. Anal. Math. 101 (2007) per the listing; journal pages not checked). TeX source read. **VERIFIED-FROM-SOURCE.**

p_m = best polynomial of degree ≤ 2m+1 to sgn on X(a) = [−1,−a]∪[a,1], L_m(a) its error.

**Theorem 1.**  lim_{m→∞} √m · ((1+a)/(1−a))^m · L_m(a) = (1−a)/√(πa).

Also: p_m(x) = x q_m(x²) with q_m minimising sup_{[a²,1]} √x |q(x) − 1/√x|; Thm 4: L_m(a) = 1/cosh B_m(a) (conformal-map parameter); Bernstein's unweighted analogue has constant (1−a²) a^{-3/2}/(2√π).

OWN-COMPUTATION from the asymptotic formula (not a bound!): single best polynomial of degree 125 / 625 / 3125 (= 5³, 5⁴, 5⁵) at a = 0.01: 0.205 / 6.2e-4 / 3.8e-15; at a = 1e-3: (formula > 1, pre-asymptotic) / 0.54 / 0.020. Compare the optimal 5-stage quintic composition at ℓ = 1e-3: 0.113 (degree 3125). So composition structure costs roughly one stage relative to the unconstrained degree-3125 optimum at ℓ = 1e-3.

---

## 6. Muon coefficients and low-precision Newton–Schulz

### 6.1 Keller Jordan, "Muon: An optimizer for hidden layers in neural networks" (blog, kellerjordan.github.io/posts/muon/) — **VERIFIED-FROM-SOURCE**

`newtonschulz5(G, steps=5, eps=1e-7)`: (a,b,c) = (3.4445, −4.7750, 2.0315); `X = G.bfloat16(); X /= (X.norm() + eps)`; `A = X@X.T; B = b*A + c*A@A; X = a*X + B@X`. Design statement: "our goal will be to maximize a subject to lim_{N→∞} φ^N(x) ∈ [0.7, 1.3]… We use an ad-hoc gradient based approach"; "ε can be as high as around 0.3 without harming the loss curve". Polar Express describes it as "plateaus at an error of ≈ 0.3"; CANS says singular values "fall into [0.7, 1.2]".

OWN-COMPUTATION for φ(x) = 3.4445x − 4.7750x³ + 2.0315x⁵: φ(1) = 0.7010; max_{[0,1]} φ = 1.20237 at x = 0.5545; positive fixed points 0.86803 (φ' = −1.582, repelling) and 1.26373 (φ' = 6.47); limit set after 400 iterations from (0,1.2] is the interval [0.68192, 1.13427] (chaotic band, no convergence); range of φ⁵ on [0.01,1] is [0.6818, 1.1344] ⇒ max|φ⁵ − 1| = 0.3182 (matches PROBLEMS.md "≈ 0.32"); but on [1e-3, 1] φ⁵(1e-3) = 0.4705 (a⁵ = 484.88) ⇒ max|φ⁵ − 1| = 0.5295. So "0.32 after 5 steps" requires σ_i/‖G‖_F ≳ 2e-3.

### 6.2 Hua Huang, "How Much Orthogonalization Does Muon Need?", arXiv:2606.00371 (2026-05-29) — **VERIFIED-FROM-SOURCE**

"Since Muon is used … with bfloat16 precision, a lower bound far below the relative precision is not practically meaningful. We therefore use l_0 = 7e-3 < ε_bf16 = 2^-7 = 0.0078125 as an effective lower bound." (With l_0 = 1e-3 the cubic schedule needs seven stages.) Relaxed cubic with peak u = 1.3, Chen–Chow style: f_t(x) = (u/2)(3α_t x − α_t³ x³), α_t = sqrt(3/(r_t² + r_t l_t + l_t²)); r_0 = 1, r_t = 1.3 for t ≥ 1; l_{t+1} = f_t(l_t). Table ("cubic5"):

| t | a_t | b_t | l_{t+1} |
|---|---|---|---|
| 0 | 3.3656576 | −3.3420992 | 0.0235585 |
| 1 | 2.5744352 | −1.4957376 | 0.0606302 |
| 2 | 2.5368962 | −1.4312570 | 0.1534934 |
| 3 | 2.4418906 | −1.2764040 | 0.3701983 |
| 4 | 2.2230472 | −0.9630650 | 0.7741077 |

(OWN-COMPUTATION reproduces all 15 numbers; ∏a_t = 119.3.) Ten matmuls vs fifteen for five quintics. Empirical claim (abstract): training quality "is not governed monotonically by polar-decomposition accuracy". No rounding-error analysis; the l_0 choice is a heuristic argument.

### 6.3 Other finite-precision / inexactness papers

- Amsel, Zhang, Ahn, Naeimi, Feng, Chen, Dao, Langford, "Dion3: Full-Stack Orthogonal Updates", arXiv:2608.11612 (2026-08-12) — **VERIFIED-FROM-SOURCE** (see §6.4).
- Shulgin, AlRashed, Orabona, Richtárik, "Beyond the Ideal: Analyzing the Inexact Muon Update", arXiv:2510.19933 — ABSTRACT-ONLY: additive-error LMO model; lower oracle precision ⇒ smaller step, larger momentum.
- Kim, Oh, "Convergence of Muon with Newton-Schulz", arXiv:2601.19156 — ABSTRACT-ONLY: same rate as SVD-polar up to a constant → 1 doubly exponentially in the number of NS steps; exact arithmetic.
- Do, Dereich, Jentzen, arXiv:2608.04607 — ABSTRACT-ONLY: generalised NS steps incl. Polar Express; non-convergence for a.e. batch size; error analysis in steps and batch size (stochastic, not rounding).
- Refael et al., "SUMO", arXiv:2505.24749 — ABSTRACT-ONLY: exact SVD inside a low-dim subspace; claims an upper bound on NS approximation error depending on the moment's condition number.
- Boissin et al., "Turbo-Muon", arXiv:2512.04632 — ABSTRACT-ONLY: "almost-orthogonal pre-conditioning" removes one of five NS iterations.
- Yang et al., "PRISM", arXiv:2601.22137 — ABSTRACT-ONLY: per-iteration sketched least-squares polynomial fit, "requires no explicit spectral bounds".
- Boutsikas, Drineas, Ipsen, SIMAX 45(3):1518–1540 (2024), DOI 10.1137/23M1557209 — bibliographic data only (from Polar Express .bib); **UNVERIFIED** content.
- Lee, Lee, No, Kim, "Minimax Approximation of Sign Function by Composite Polynomial for Homomorphic Comparison", IEEE TDSC 19(6) 2022 / ePrint 2020/834 — **UNVERIFIED** (ePrint returned 403). Per search snippets and Polar Express's description: composite minimax polynomials, optimality w.r.t. depth and non-scalar multiplications, dynamic programme over degree sequences. This is the most likely place for an earlier "composition of minimax polynomials is optimal" statement and possibly a noise-margin variant; someone should open it before B1 claims priority on degree-sequence DP.

I found **no** paper giving a rounding-error bound or noise floor theorem for composed polynomial polar iterations in bfloat16.

### 6.4 Dion3 "Gram Newton–Schulz" details (VERIFIED-FROM-SOURCE)

- Theorem (`thm:gram-ns`): if p_t(x) = x h_t(x²), then (p_T∘…∘p_1)(x) = q_T x with r_0 = x², q_0 = 1, z_t = h_t(r_{t−1}), r_t = r_{t−1} z_t², q_t = q_{t−1} z_t. Matrix form: R_0 = XX^T, Q_0 = I, Z_t = a_t I + b_t R_{t−1} + c_t R_{t−1}², Q_t = Q_{t−1} Z_t, R_t = Z_t R_{t−1} Z_t, output Q_T X.
- FLOPs (symmetric GEMMs, α = m/n): (4T + 3α − 3) n³ vs T(3α+1) n³; 55% saving at T=5, α=4.
- Instability: "spurious negative eigenvalues" of fl(XX^T) in half precision (most negative observed ≈ −4e-4), which grow like r_t < (15/8)² r_{t−1} and diverge; plus "eigenvector drift" even when all σ ≥ 0.017. "This problem cannot be fixed by choosing different polynomials."
- Remedy: restart after iteration 2 of 5 (cost 3(α−1) n³), chosen by sweeping restart positions under the −4e-4 corruption model (keeps eig(R_t) > −0.4 and eig(Q_t) ≲ 100); safety factor p_t(x/1.02), recommended 1.05; float16 instead of bfloat16 (range 6.1e-5 … 6.5e4 suffices); do not add a_t I explicitly in half precision — compute a_t Q + Q(b_t R + c_t R²) because a_t is otherwise rounded to float16 inside Z_t.
- "Since forming XX^T immediately squares the condition number, Gram Newton-Schulz may not be appropriate" for high accuracy.

---

## 7. Perturbation theory and Fréchet derivative of the polar factor

### 7.1 R.-C. Li, "New Perturbation Bounds for the Unitary Polar Factor"

SIAM J. Matrix Anal. Appl. 16 (1995) 327–332; read as UC Berkeley tech report UCB//CSD-94-852 (states "to appear in SIMAX"), `dl/li1994/CSD-94-852.pdf` (glyph-decoded text in `txt/li_new_dec.txt`). **VERIFIED-FROM-SOURCE (tech-report version).** Complex A, Ã of size m×n, full column rank, A = QH, Ã = Q̃H̃, smallest singular values σ_n, σ̃_n, |||·||| any unitarily invariant norm.

- Lemma 2: |||I − Q^*Q̃||| ≤ 2/(σ_n + σ̃_n) · |||A − Ã|||.
- **Theorem 1 (m = n):** |||Q − Q̃||| ≤ 2/(σ_n + σ̃_n) · |||A − Ã|||. Attained (take A, Ã unitary).
- **Theorem 2 (m > n):** |||Q − Q̃||| ≤ ( 2/(σ_n + σ̃_n) + 1/max{σ_n, σ̃_n} ) · |||A − Ã|||.
- **Theorem 3 (m > n, Frobenius):** ‖Q − Q̃‖_F ≤ sqrt( (2/(σ_n + σ̃_n))² + (1/max{σ_n, σ̃_n})² ) · ‖A − Ã‖_F.
- Remark 2: weaker one-matrix form |||Q − Q̃||| ≤ 2/(2σ_n − ‖A − Ã‖_2) · |||A − Ã||| if ‖A − Ã‖_2 < 2σ_n.
- Remark 3: Mathias (SIMAX 14 (1993)): −|||ΔA|||/‖ΔA‖_2 · ln(1 − ‖ΔA‖_2/σ_n), always weaker.
- Remark 4: Chen–Sun (J. Comp. Math. 7 (1989)): ‖Q − Q̃‖_F ≤ (2/σ_n) ‖ΔA‖_F for m ≥ n; Li (BIT 33 (1993)): ≤ ‖ΔA‖_F / min{σ_n, σ̃_n}.
- Remark 5: for real square A the sensitivity is ∝ 1/(σ_{n−1} + σ_n) (Barrlund; Kenney–Laub; Mathias); but **for m > n, even over the reals, it is ∝ 1/σ_n**, shown by the referee's 3×2 example A = [[1,0],[0,0.8e-6],[0,0]], Ã = [[1,0],[0,0.8e-6],[0,0.6e-6]], Q̃ = [[1,0],[0,0.8],[0,0.6]].

### 7.2 Rank-deficient (subunitary) factors

From Xu & Zhang, "Sharp perturbation bounds on the Frobenius norm of subunitary and positive polar factors", arXiv:2507.14940 (TeX source read). Their own results **VERIFIED-FROM-SOURCE**; the Li–Sun and Chen–Li theorems are **VERIFIED-SECONDARY** (restated there).

- (Li–Sun, SIMAX 23 (2002) 1183–1193) A, Ã = A + E both of rank r, canonical generalised polar factors Q = U_1V_1^*, Q̃: ‖Q − Q̃‖_F ≤ 2/(σ_r + σ̃_r) · ‖E‖_F.
- The same inequality with the spectral norm is **false**: A = Q = diag(1,1,0) and an explicit rank-2 Ã with σ(Ã) = (5/4, 1) give ‖Q − Q̃‖_2² = (9 − 4√3)/4 ≈ 0.5179 > ‖A − Ã‖_2² ≈ 0.4693, although 2/(σ_2 + σ̃_2) = 1 (disproves a conjecture in W. Li 2008, Remark 3.2).
- Rank change r ≠ s: ‖Q − Q̃‖ ≥ 1 for every normalised unitarily invariant norm and ‖Q − Q̃‖_F ≥ sqrt|r − s| (Mirsky); "no rank-independent continuity estimate can hold".
- (Chen–Li 2008) r ≤ s: ‖Q − Q̃‖_F ≤ ‖E‖_F / min{σ_r, σ̃_s}.
- (Xu–Zhang Thm 1.3, sharp) r ≤ s: ‖Q − Q̃‖_F ≤ sqrt( max_{0≤k≤r} (s − r + 4k) / [Σ_{j=1}^{r−k}(σ_j − σ̃_j)² + Σ_{j=1}^{k}(σ_{r+1−j} + σ̃_{s−k+j})² + Σ_{j=r−k+1}^{s−k} σ̃_j²] ) · ‖E‖_F.
- Araki–Yamagami: ‖H − H̃‖_F ≤ √2 ‖E‖_F (optimal constant).

### 7.3 Fréchet derivative

From Gawlik & Leok, "Computing the Fréchet Derivative of the Polar Decomposition", arXiv:1608.04491 (published as "Iterative Computation of the Fréchet Derivative of the Polar Decomposition", SIAM J. Matrix Anal. Appl. 2017, DOI 10.1137/16M108971X). **VERIFIED-FROM-SOURCE** for their statements; Higham FM Thm 8.9 and Kenney–Laub 1991 eq. (2.18) are **VERIFIED-SECONDARY** (cited there; FM Ch. 8 itself was not opened).

For full-rank A ∈ C^{m×n}, m ≥ n, A = UH, P(A) = U:

    L_P(A,E) = U Y + (I − UU^*) E H^{-1},
    H Y + Y H = U^*E − E^*U          (Y = U^* L_P(A,E) is skew-Hermitian).

(Their Lemma 3.2: L_P(A, E^⊥) = E^⊥ H^{-1} for E^⊥ = (I−UU^*)E; their eq. (syl) for Y; Lemma 3.3: U^*L_P(A,E) = L_P(H, skew(U^*E)), and L_P(H,S) = 0 for Hermitian S.) In the SVD basis A = PΣV^*: (V^*YV)_{ij} = (V^*(U^*E − E^*U)V)_{ij}/(σ_i + σ_j) — OWN-INFERENCE (solving the Lyapunov equation; standard).

Condition number (their §4.3, citing Higham FM Thm 8.9): κ(P,A) = ‖L_P(A,·)‖ = 1/σ_n for A ∈ C^{m×n}; "if A is real and square, the condition number with respect to real perturbations is 2(σ_n + σ_{n−1})^{-1}".

Also their Lemma 3.1: for g(X) = X h(X^*X), L_g(A,E) = E h(A^*A) + A L_h(A^*A, A^*E + E^*A) — this is the exact tangent map of one odd-polynomial stage (h polynomial), hence gives the reverse-mode adjoint of each B1/B3 stage: Ē = Ȳ h(G)^T + A·(sym part) with G = A^TA. For the cubic stage h(y) = a + b y: L_g(A,E) = aE + b(E A^TA + A E^TA + A A^TE); adjoint X̄ = aȲ + b(Ȳ A^TA + A Ȳ^TA + A A^TȲ) (OWN-INFERENCE, self-adjointness of each term under the trace pairing; verify symbolically).

---

## 8. Polar / orthogonalisation under linear nulling constraints

- **Muon-OGD** — Lu, Deng, Zhang, Hu, et al., "Muon-OGD: Muon-based Spectral Orthogonal Gradient Projection for LLM Continual Learning", arXiv:2605.08949 (listed at NeurIPS 2026). **VERIFIED-FROM-SOURCE.**
  Problem (their eq. `muon-OGD`): min_Δ ⟨G,Δ⟩ s.t. ‖Δ‖_2 ≤ η, ⟨C_i,Δ⟩ = 0, i = 1..k. They state "Unfortunately [it] does not have an analytical form"; Lagrangian gives Δ*(λ) = −η msign(G + Σλ_iC_i), dual min_λ ‖G + Σλ_iC_i‖_*, subgradient ∂_{λ_i} f = ⟨C_i, msign(G + Σλ_jC_j)⟩, dual subgradient steps with T_in ∈ {1,2}. Their low-rank instantiation uses top-k singular vectors U ∈ R^{m×k}, V ∈ R^{n×k} with the **bilinear** constraint U^TΔV = 0 (C_ab = u_a v_b^T, Λ ∈ R^{k×k}, shifted matrix G + UΛV^T, dual update Λ ← Λ − η_Λ U^T NS(H) V). The stronger two-sided constraint U^TΔ = 0, ΔV = 0 and the closed form msign((I−UU^T)G(I−VV^T)) do **not** appear.
- **Modular Manifolds** — J. Bernstein, Thinking Machines blog, 2025-09-26. **VERIFIED-FROM-SOURCE.** Manifold Muon on Stiefel: min ⟨G,A⟩ s.t. ‖A‖_spectral ≤ η and tangent condition A^TW + W^TA = 0; via Sion's minimax theorem A_opt(Λ) = −η·msign(G + 2W(Λ + Λ^T)), solved by dual ascent; credits Jianlin Su (fixed-point iteration) and Franz Louis Cesista (heuristic + follow-up). Hypersphere analogue has the closed form a_opt = −η (g − ww^Tg)/‖g − ww^Tg‖_2.
- Yang & Lai, "Manifold constrained steepest descent…", arXiv:2601.21487 — ABSTRACT-ONLY: avoids iterative tangent-space LMO solves; Stiefel/spectral specialisation "SPEL" via matrix-sign computations.
- Chen, Li, Liu, "Muon Optimizes Under Spectral Norm Constraints", arXiv:2506.15054 — ABSTRACT-ONLY: Muon = Lion-K with nuclear norm; implicit spectral-norm constraint on weights.
- NuMuon (arXiv:2603.03597, nuclear-norm budget on the update), OrthMuon / "Do Orthogonality Constraints Help…" (arXiv:2611.00593) — ABSTRACT-ONLY, tangentially related.
- O-LoRA, LoRA-Null, GPM / Adam-NSCL null-space continual learning, constrained Procrustes with nulling: **UNVERIFIED / not opened**; nothing in my searches indicated they state the spectral-LMO closed form.

**Answer to "is Polar(P_U G P_V) maximises ⟨G,Q⟩ over ‖Q‖_2 ≤ 1, U_k^TQ = 0, QV_k = 0 stated anywhere?"** Not found in any source I opened. It is, however, a two-line corollary of the standard fact (stated e.g. in Muon-OGD eq. `muon` and Polar Express §1.1) that the spectral-ball LMO is the polar factor, after the reparametrisation Q = U_⊥ Q' V_⊥^T. Claim it as a (easy) new lemma, cite Muon-OGD/Modular Manifolds as the nearest formulations, and emphasise the contrast: bilinear constraint ⇒ no closed form (iterative dual); separable two-sided nulling ⇒ closed form.

---

## 9. OCP MX v1.0 and NVFP4

### 9.1 OCP Microscaling Formats (MX) Specification v1.0 (Sep 2023; author of record Bita Darvish Rouhani), PDF read (`txt/mx_spec.txt`). **VERIFIED-FROM-SOURCE.**

- §5.1: block = scale X (w bits) + k elements P_i (d bits each), w + kd bits; v_i = X·P_i; if X = NaN all v_i = NaN; if |X P_i| > V_max(Float32) the value is implementation-defined; memory layout not prescribed.
- §5.2 Table 1: MXFP8 (E5M2 or E4M3), MXFP6 (E3M2 or E2M3), **MXFP4 = FP4 (E2M1), d = 4, k = 32, scale E8M0, w = 8**, MXINT8 — all k = 32, E8M0.
- §5.3: value rule: E > 0: (−1)^S 2^{E−bias}(1 + 2^{−m}M); E = 0: (−1)^S 2^{1−bias}(2^{−m}M) (subnormal).
- §5.3.3 Table 5 (E2M1): bias 1; no Inf/NaN encodings; zeros S 00 0; max normal ±2²×1.5 = ±6.0; min normal ±1.0; max subnormal = min subnormal = ±0.5. Hence the grid is exactly {±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6} (the NVFP4 paper lists the same set).
- Rounding/overflow for FP4 (mandatory): "An implementation must support the roundTiesToEven rounding mode for converting values to FP4. Other rounding modes may be supported." Overflow after rounding: must support clamping (saturating) to max magnitude preserving sign. Underflow: magnitude below the minimum subnormal after rounding must convert to zero. NaN conversion implementation-defined.
- §5.4.1 E8M0: unsigned biased exponent, bias 127, range −127..127, single NaN encoding 11111111₂, no zero, no Inf.
- §6.1 Dot (must be minimally supported): C = Dot(A,B) = X(A) X(B) Σ_{i=1}^k P_i(A) P_i(B). "The internal precision of the dot product and order of operations is implementation-defined."
- §6.2 DotGeneral: C = Σ_{j=1}^n Dot(A_j,B_j), "should be a scalar Float32 number"; vectors padded to a multiple of k.
- §6.3 Conversion (should): X = (largest power of two ≤ max_i |V_i|) / (largest power of two representable in the element type) [= 4 for E2M1]; P_i = V_i/X quantised to the element type with clamping to max normal; roundTiesToEven must be supported.

### 9.2 NVFP4 — NVIDIA, "Pretraining Large Language Models with NVFP4", arXiv:2509.25149 (TeX source read). **VERIFIED-FROM-SOURCE.**

- Table (Blackwell Tensor Cores): MXFP4 = E2M1 elements, UE8M0 scale, block 32; **NVFP4 = E2M1 elements, E4M3 block scale, block 16**, plus a per-tensor FP32 scale.
- Quantisation appendix: s_enc = 6·448/amax_x (6, 448 = max of E2M1, E4M3); s_dec = 1/s_enc stored FP32; s_dec,b = amax_b/6; s_dec,b,e4m3 = e4m3(s_dec,b · s_enc) with round-to-nearest-even; s_enc,b = 1/(fp32(s_dec,b,e4m3)·s_dec); x̂_i = q(x_i · s_enc,b).
- GEMM semantics: per block partial dot s^x_dec,b,e4m3 · s^y_dec,b,e4m3 · Σ_{k∈b} x_k y_k; "accumulate the partial results in higher precision to produce the final dot-product in FP32"; global decode scales applied to the final output.
- Rounding: Blackwell has "native support for several rounding modes including round-to-nearest-even and stochastic rounding"; recipe uses stochastic rounding for gradients, RNE for weights and activations.
- MXFP4 power-of-two scale can waste the ±4, ±6 samples and nearly one binade (2.58 of 3.58 binades used) when amax = 3 + δ.
- Rouhani et al., "Microscaling Data Formats for Deep Learning", arXiv:2310.10537 — ABSTRACT-ONLY (source downloaded, not read).

---

## 10. Low-rank adapters on quantised bases

- QLoRA (Dettmers et al., arXiv:2305.14314) — ABSTRACT-ONLY: frozen 4-bit (NF4) base, LoRA in higher precision, double quantisation. No arithmetic analysis claimed.
- LoftQ (Li et al., arXiv:2310.08659) — ABSTRACT-ONLY: jointly quantise and find a low-rank init to reduce the quantisation discrepancy.
- LQ-LoRA (Guo et al., arXiv:2311.12023) — ABSTRACT-ONLY: iterative low-rank + quantised decomposition, ILP over bit-width/block size.
- **QA-LoRA** (Xu et al., arXiv:2309.14717), TeX source read — **VERIFIED-FROM-SOURCE**: with column-wise quantisation w̃_ij = α_j ŵ_ij + β_j, ŵ ∈ {0..2^N−1}, merging W' = W̃ + s·AB in quantised form "is impossible in the original setting"; exact condition (footnote): for each j the adapter contributions c_ij must lie on an arithmetic progression with common difference α_j and keep ŵ + ĉ within a B-bit range; they enforce it by making all rows of A identical (group-wise pooling), after which the adapter "can be perfectly merged into the quantized weights by merely updating the zero-point matrix". This is a *lattice-representability* condition, not a rounding-error analysis.
- PEFT GitHub issue #1043 (merging LoRA into a 4-bit base changes logits) — **UNVERIFIED** (search snippet only, anecdotal).

I found **no** paper analysing floating-point operand exactness of fused dequantise + low-rank evaluation, nor a quantitative "absorption" threshold for merging a small low-rank delta into a low-precision dense weight.

---

## 11. Ozaki scheme and GEMM emulation on low-precision engines

- Ozaki, Ogita, Oishi, Rump, "Error-free transformations of matrix multiplication by using fast routines of matrix multiplication and its applications", Numerical Algorithms 59(1):95–118 (2012) — bibliographic data **VERIFIED-SECONDARY**; original not opened.
- Ootomo, Ozaki, Yokota, "DGEMM on Integer Matrix Multiplication Unit", arXiv:2306.11975 (TeX source read) — **VERIFIED-FROM-SOURCE**:
  - Exactness facts: a product of two floats is error-free if valid mantissa lengths satisfy ℓ̂_1 + ℓ̂_2 ≤ ℓ_m; split a = Σ a^{(i)}, b = Σ b^{(j)} so that every slice inner product a^{(i)T} b^{(j)} is computed without rounding.
  - Slice width: α = ⌊(−log_2 u_acc − log_2 k)/2⌋ bits (k = inner-product length, u_acc = accumulator unit roundoff); example: FP32 accumulation (u = 2^-24), k = 4096 ⇒ α = 6.
  - "it suffices to sum up A^{(i)} B^{(j)} for i + j ≤ s + 1" when input and output types coincide.
  - INT8-input/INT32-accumulate units are the best fit; bits-per-slice equals the INT8 payload for k < 2^18.
- Ozaki, Uchino, Imamura, "Ozaki Scheme II", arXiv:2504.08009 (TeX source read) — **VERIFIED-FROM-SOURCE**:
  - Ozaki-I with k slices uses **k(k+1)/2 matrix multiplications** (sum over i + j ≤ k+1); going from k to k+1 slices costs k+1 more products. So a 2-term split costs 3 GEMMs truncated (4 for the full 2×2 product).
  - FP16-input/FP32-accumulate Tensor Cores (after Mukunoki et al. 2020): slices D_iA_i, B_jE_j carry at most ⌊(24 − log_2 q)/2⌋ significand bits so that "the product of two such quantities and the subsequent accumulation of q terms fit within the 24-bit significand of FP32"; then (D_iA_i)(B_jE_j) is computed without rounding error. D_i, E_j are diagonal power-of-two scalings ("error-free diagonal scaling").
  - INT8 Tensor Cores: products error-free "when q ≤ 2^29"; 7-bit slices independent of q for q < 2^17.
  - Ozaki-II: CRT with s pairwise coprime moduli, one exact low-precision GEMM per modulus; accuracy grows linearly with the number of multiplications; 14–15 moduli for DGEMM-level accuracy at φ = 0.5.
- Uchino, Ozaki, Imamura: arXiv:2508.03984 (INT8 engines), arXiv:2602.02549 (deterministic error analysis of Ozaki-II), arXiv:2603.10634 (FP8 MMA units) — ABSTRACT-ONLY.

---

## 12. Known vs open, and exact testable statements

Tags below: [K] known/cite, [O] appears open, [T] testable statement for the swarm (all [T] items are OWN-INFERENCE unless a source is named).

### B1 — noise-robust minimax odd-polynomial chains

[K] Exact-arithmetic optimality of greedy compositions for any odd degrees (Polar Express Thm 3.1); cubic closed form (Chen–Chow; Polar Express eq. deg3; CANS Prop. 2); quadratic rate with constant 3/4 (CANS Prop. 3); δ-band optimal polynomial (CANS Prop. 4); heuristic safeguards 1.01 / cushion / restart (Polar Express, Dion3); effective lower bound ℓ_0 ≈ u heuristic (Huang; Polar Express).
[O] Any theorem with per-stage perturbations δ_t; any optimality statement under an overshoot/safety constraint; any certified noise floor for bfloat16-class arithmetic; the degree-sequence choice under a matmul budget with noise (check Lee et al. first).

- [T1] *Reproduction.* `optimal_composition(1e-3, T)` (cushion 0.02407327424182761) reproduces the published list to < 1e-10 for stages 1–7; the cushion is the unique c with ε_quintic(c,1) = 9/11.
- [T2] *Gauge freedom.* For any scalars s_t > 0, replacing p_t by s_t p_t and p_{t+1}(x) by p_{t+1}(x/s_t) leaves the composition unchanged; hence a cap "sup_{[0,u_t]} p_t < √3" on intermediate stages is non-binding in exact arithmetic and in any purely relative-error model. (Published Polar Express intermediates reach 1.99, 1.97, 1.87.) The constraint only has content relative to an explicit overshoot model (inputs up to (1+η)u_t) or a fixed final-stage polynomial — state B1 that way.
- [T3] *Greedy stays optimal under interval-inflation noise.* Model: after each stage the reachable set [ℓ,u] is replaced by [ℓ(1−η), u(1+η)]. Conjecture: the greedy choice on the inflated intervals is optimal among T-compositions, because the Polar Express induction only uses monotonicity of the minimax error in the ratio ℓ/u and inflation is a monotone map of that ratio. Check by brute-force optimisation for d = 3, T = 2,3.
- [T4] *Noise floor.* Under [T3] the cubic recursion is ε_{n+1} = ε(2, (1−ε_n)(1−η), (1+ε_n)(1+η)) ≈ (3/4)(ε_n + η)² and the observable error saturates at η + (3/4)(2η)² + O(η³); for degree 2q+1 the second term is O(η^{q+1}). So beyond the floor, extra stages or higher degree buy nothing — the optimal T is the first with 1 − ℓ_{T+1} ≲ η.
- [T5] *Additive (Weyl) model fixes ℓ_0.* If each stage perturbs singular values by up to η·u_t additively, any σ ≤ η·u_1 can be driven to the wrong side of 0 (sign flip ⇒ wrong polar factor, cf. Polar Express App.); designs with ℓ_0 < η have no guarantee. Test: for (1,8,7) with u = 2^-7 vs 2^-8, measure the smallest relative σ that is still recovered with correct sign after 5 stages.
- [T6] *Overshoot amplification.* For the pure-greedy quintic on [0.005,1], p(1+ε) − u_2 ≈ 25ε (claimed in the Polar Express figure caption); with the /1.01 safety, all x ≤ 1.01 map to ≤ u_2. Verify and tabulate p_t'(u_t) for d ∈ {3,5,7}.
- [T7] *Jordan baseline.* max_{x∈[0.01,1]} |φ⁵(x) − 1| = 0.3182, limit band [0.68192, 1.13427]; φ⁵(1e-3) = 0.4705.
- [T8] *Deterministic spectral bound.* σ_1(G) ≤ ‖(GG^T)^k‖_F^{1/(2k)} ≤ rank(G)^{1/(4k)} σ_1(G) (CANS Gelfand normalisation + norm equivalence) — a zero-overshoot competitor to the probabilistic Kuczyński–Woźniakowski estimator in B1 part 2.

### B3 — polar factor of the doubly projected matrix

[K] Spectral-ball LMO = polar factor; constrained spectral LMOs solved by dual iteration (Muon-OGD, Modular Manifolds); odd polynomials fix 0 (Polar Express defines p(M) on the rank-reduced SVD); same-rank Frobenius perturbation bound (Li–Sun), rank-change discontinuity (Xu–Zhang).
[O] The closed form for two-sided nulling; its uniqueness condition; spectrum of the post-projected alternative; behaviour of polynomial chains on the numerically-zero directions.

- [T1] With P = I − U_kU_k^T, P' = I − V_kV_k^T and Q* = subunitary polar factor of PGP': Q* ∈ argmax{⟨G,Q⟩ : ‖Q‖_2 ≤ 1, U_k^TQ = 0, QV_k = 0}, optimal value ‖PGP'‖_*; the maximiser is unique iff rank(PGP') = min(m,n) − k.
- [T2] ‖PGP'‖_* ≤ min_Λ ‖G + U_kΛV_k^T‖_* (two-sided feasible set ⊂ Muon-OGD's bilinear feasible set), with strict inequality generically.
- [T3] For m ≤ n and row-orthonormal Q = Polar(G): P Q P' has at least m − 2k singular values equal to 1 and at most k in [0,1) besides the k forced zeros (interlacing on I − QV_kV_k^TQ^T); so post-projection damages at most k directions, while pre-projection gives exactly m − k unit singular values.
- (Sanity run, OWN-COMPUTATION, `check/check3_b3.py`, 40 random binary64 instances with m ≤ n, k ≤ 3: [T1] value/feasibility hold to 3e-14 and no random feasible competitor beats Q*; [T2] no sampled Λ gave a value below ‖PGP'‖_*; [T3] counts hold in every trial, e.g. m=8, n=16, k=2 gives sv(P·Polar(G)·P') = (1,1,1,1,0.711,0.484,0,0). This is a smoke test, not a proof; uniqueness in [T1] was not tested.)
- [T4] *Leakage amplification.* Odd polynomials keep exact zeros, but rounding re-populates the null directions at level c·u·‖X‖; a T-stage chain multiplies that by ∏_t a_t = (composition)'(0): ≈ 976 for 5-stage Polar Express with safety factor, 484.9 for Jordan⁵, 119.3 for Huang's cubic5. With u = 2^-8..2^-7 the product exceeds 1, so ‖U_k^T X_T‖_2 = O(1) unless a re-projection is applied after (or inside) the chain. Test in (1,8,7): compare pre-project only, pre+post, and per-stage projection.
- [T5] Same-rank Frobenius stability: if Ẽ = PEP' (perturbation stays in the projected subspaces) and rank is preserved, ‖Q* − Q̃*‖_F ≤ 2‖Ẽ‖_F/(σ_r + σ̃_r); the spectral-norm version must not be claimed (counterexample in §7.2).
- [T6] Adjoint: with A = PGP' full rank on the subspaces, the cotangent of G ↦ Q* is Ḡ = P · L_P(A,·)^*[Q̄] · P' where L_P(A,E) = UY + (I − UU^T)EH^{-1}, HY + YH = U^TE − E^TU, restricted to the reduced coordinates; check against finite differences at κ up to 1e8.

### C2 — frozen block-scaled E2M1 + low-rank term

[K] Formats and mandated rounding (MX spec; NVFP4); Dot semantics X(A)X(B)ΣP_iP_i with implementation-defined internal precision; Ozaki exactness rules (slice width ⌊(24 − log_2 q)/2⌋ for FP32 accumulation; k(k+1)/2 products); QA-LoRA's lattice condition for exact merging.
[O] Operand-exactness and error bounds for fused dequantise + low-rank evaluation; absorption threshold in (1,8,7); exact cotangents with the base never materialised.

- [T1] *E2M1 products are exact.* Every E2M1 value is j/2 with j ∈ {0, ±1, ±2, ±3, ±4, ±6, ±8, ±12} (odd part ≤ 3, i.e. ≤ 2 significant bits). The product of an E2M1 element with a p-bit-significand float needs ≤ p + 2 bits: exact in binary32 for p ≤ 22, in (1,8,7) only if the other operand has ≤ 6 significant bits.
- [T2] *Block-16 dot is exact in binary32 under an exponent-spread condition.* For x_i with 8-bit significands and exponent spread Δe within the block, Σ_{i≤16} P_i x_i has all partial sums on a common grid with magnitude < 2^{4 + log_2 12 + 8 + Δe}; exact (any summation order) whenever Δe ≤ 8. Ozaki-style rule: bits(P) + bits(x) + log_2 k + Δe ≤ 24.
- [T3] *One rounding per block.* Following the spec's Dot factoring (scale applied after the element sum), the fused evaluation y = Σ_b s_b (Σ_{i∈b} P_i x_i) + α B(Ax) commits at most one rounding per block for the base term (zero for power-of-two E8M0 scales, absent overflow), versus two roundings per element if s_bP_i is first materialised in (1,8,7).
- [T4] *Materialisation is lossless for E8M0, lossy for E4M3 only in the 8-bit sense.* s_b·P_i with a 4-bit-significand E4M3 scale has ≤ 6 significant bits ⇒ exactly representable in (1,8,7); so dense dequantised base weights are exact, and all loss in the "materialise" path comes from adding αBA.
- [T5] *Absorption.* fl_{(1,8,7)}(W_ij + δ_ij) = W_ij whenever |δ_ij| < ulp(W_ij)/2 (= 2^-8 |W_ij| at the top of a binade); a merged delta with ‖αBA‖_max ≤ 2^-9 min|W_ij ≠ 0| is annihilated entirely, while the fused form retains it to relative accuracy u. Quantify the fraction absorbed for rank s ≤ 32 Gaussian factors.
- [T6] *Two-term split cost.* If x is split into two slices to restore exactness under large Δe, the base contraction costs 2 GEMMs (the weight operand needs no split since it is already ≤ 2 bits), versus 3 for a symmetric 2-slice Ozaki-I product.
- [T7] *Cotangents without materialisation.* For y = Q_4(G^{(0)})x + αB(Ax): x̄ = Q_4(G^{(0)})^T ȳ + αA^T(B^Tȳ), Ā = α(B^Tȳ)x^T, B̄ = αȳ(Ax)^T; the two base contractions reuse the same packed (P, s_b) operands, so the adjoint needs no dequantised buffer. (Routine; listed for completeness.)

---

## 13. Sources opened (primary texts)

- arXiv:2505.16932v5 (Polar Express) — TeX source
- arXiv:2506.10935v2 (CANS) — TeX source
- Chen & Chow, ANL/MCS-P5059-0114 — PDF at faculty.cc.gatech.edu/~echow/pubs/chen-chow-2014.pdf
- Nakatsukasa & Freund, SIREV 2016 — PDF at math.ucdavis.edu/~freund/zolosirev.pdf
- Eremenko & Yuditskii, arXiv:math/0604324 — TeX source
- Higham, Functions of Matrices, Ch. 5 sample — MIMS EPrint 2008.39
- R.-C. Li, UCB//CSD-94-852 (tech-report version of SIMAX 16 (1995) 327–332)
- Xu & Zhang, arXiv:2507.14940 — TeX source
- Gawlik & Leok, arXiv:1608.04491 — TeX source
- K. Jordan, Muon blog post (kellerjordan.github.io/posts/muon/)
- Huang, arXiv:2606.00371 — TeX source
- Amsel et al., Dion3, arXiv:2608.11612 — TeX source
- Lu et al., Muon-OGD, arXiv:2605.08949 — TeX source
- Bernstein, Modular Manifolds (thinkingmachines.ai/blog/modular-manifolds/)
- OCP MX Specification v1.0 — PDF from opencompute.org
- NVIDIA, arXiv:2509.25149 (NVFP4) — TeX source
- Xu et al., QA-LoRA, arXiv:2309.14717 — TeX source
- Ootomo, Ozaki, Yokota, arXiv:2306.11975 — TeX source
- Ozaki, Uchino, Imamura, arXiv:2504.08009 — TeX source

Could not open: ANL preprint server (403, used mirror); IACR ePrint 2020/834 (403); SIAM-hosted papers (Li–Sun 2002, Nakatsukasa–Higham 2012, NBG 2010, Boutsikas–Drineas–Ipsen 2024, Higham FM Ch. 8); Ozaki et al. 2012 (Numer. Algorithms).
