# THM-B9 — Tensor-core-faithful certificates for the polar pipeline (B1 / B2 / B5) under truncating block-FMA accumulation

**Problem:** B9. **Worker:** `math-swarm-2-minimax-bilinear` (bit-accurate tensor-core model by the `tc-model` sub-worker,
certificate re-derivations and drop-in switches by `tc-cert`, adversarial inputs by `hunter-w3`, sources by `lit-w3`;
default policy, guards and registration by the coordinator).
**Model:** `verify/tc_formats.py` (156 lines): `matmul_tc(a, b, arch, c=None, in_fmt="bf16"|"fp16")`, `gamma_tc`,
`lower_factor_tc`, `DELTA`. **Drop-ins:** `impl/b5_certified_spectral_brackets.py` (`ACC_MODEL`, `TC_ARCH`, `h_acc`,
`eta_acc`, `certified_nu(acc=, engine=)`), `impl/b2_gram_segmented_polar.py` (`ACC_MODEL`, rank-retention and chain-bias
guards in `polar_dispatch`), `impl/b1_noise_penalised_minimax_chains.py` (`ACC_MODEL`, chain `eps_model`); all three default to `"tc_A100_chain"`.
**Gate 2:** `verify/test_thm_b9_truncating_accumulator_certificates.py` (40 tests, ≈ 7 s; includes `verify/tc_piece_model.py`).
Kills: `kills/KILL-B9-rn-certificates-on-tensor-cores.md`; reproducers `kills/wave3_hunter/break_B9_K{1,2}.py`.

## Answer

Every certified bound of THM-B1/B2/B5 was derived for round-to-nearest binary32 accumulation. NVIDIA tensor cores
instead fuse `N_FMA` products per block, align them to the block maximum with `neab` extra bits, **truncate** at
alignment and at normalisation, and chain the blocks through the fp32 accumulator. On that arithmetic the RN-derived
`ν̂ ≥ σ₁` certificate **does undershoot** (−2.3·10⁻⁴ on a structured input, inside the window where noise-free polar
chains diverge), the interim "use `u = 2⁻²²`" patch also undershoots, and the B2 Gram dispatcher can pick a scheme whose
engine Gram has lost rank (orthogonality error 10¹⁰). All certificates are restored by **one substitution** — the
summation-tree height `h` in `γ_h` is replaced by a per-architecture index `h_acc(K)` — and the drop-ins now default to a
model that is safe on every characterised bf16 tensor core. Practical recommendation: **promote per 128-long K-tile**
(fresh MMA fragment per tile, one RN fp32 add, DeepGEMM-style); then the certificates are as tight as RN (identical on
H100/B200 for `K ≥ 20`) and the B1/B2 calibrated accuracies survive.

## 1. Tensor-core arithmetic model (`tc-model`; validated bit-for-bit)

Per output entry, `d ← BFMA(d; next N_FMA products)` over `B = ⌈K/N_FMA⌉` blocks. Inside a block: products exact and
unnormalised; `E = max(e_p, e_c, ELIM)`, `F = 23 + neab`, `q = 2^{E−F}`; each addend truncated in sign-magnitude
`t = sgn(x)q⌊|x|/q⌋` (no sticky bit); `d = RZ_binary32(Σt)`.

| arch (bf16/fp16 → fp32) | N_FMA | neab | ELIM | aliases |
|---|---|---|---|---|
| V100 (fp16 path) | 4 | 0 | — | |
| A100 | 8 | 1 | −132 | A2, A30, L40S, Ada |
| H100 | 16 | 2 | −133 | H200, B200, RTX PRO 6000 |

Validation: 5000/5000 published GPU vectors bit-identical for each of A100 bf16, H100 bf16, B200 bf16, V100 fp16 (RN of the
exact sum matches only 62–68 %, RZ 68–96 %); every example of Khattak–Mikaitis (arXiv:2512.07004) reproduced; bit-identical
to an independent exact-rational oracle on 210 adversarial cases; the "c added last with RNE" behaviour is fp8-`mma.sync`
only (independently confirmed by MMA-Sim, arXiv:2511.10909). **Not covered:** fp8 inputs (`F = 13`, constants ≈ 2¹⁰ worse),
AMD MI300 (late `c`, final RNE — two-sided, needs its own platform gate).

**Lemma 1 (one block, PROVEN).** For addends `x₀ = c, x₁…x_k` (`k ≤ N_FMA`), `X = Σx_i`, `A = Σ|x_i|`, no overflow:
(i) `|X − d| ≤ ΔA + η`; (ii) if all `x_i ≥ 0`: `X − ΔX − η ≤ d ≤ X`, with
`Δ = max((N + 2^{neab} − 1)2^{−F}, (N − 1)2^{−(F+1)} + 2^{−23})` = **8u / 9u / 9.5u** (V100 / A100 / H100, `u = 2⁻²⁴`),
`η = 5·2⁻¹⁴⁹` (the same formula holds with `k < N_FMA` products in a partial block). Earlier estimates (e.g. `11u` for
A100 in the wave-2 notes) are valid but loose: the addend that sets `E` is never truncated, and the normalisation loss is
`≤ 2^{E−23} − q`. *Proof sketch.* The addend attaining `E` is a multiple of `q`, so at most `N` addends are truncated, each
losing `< q` with its own sign; under the normal-operand hypothesis `A ≥ 2^E` gives `q ≤ 2^{−F}A`; normalisation loses
`≤ 2^{e−23} − q` when the sum carries above `E − neab`; the subnormal/ELIM case costs `< 2⁻¹⁴⁷`. (ii): truncation and RZ
only decrease nonnegative sums. ∎ Sharp: an explicit block reaches `0.992Δ` on every architecture; a single block already
exceeds the RN per-operation model (V100 7.94u > `γ₄`, A100 8.93u > `γ₈`).

**Theorem 2 (K-term chain).** `|fl − T| ≤ γ_tc(K)·R + Bη(1+Δ)^{B−1}`, `γ_tc(K) = (1+Δ)^B − 1 ≤ BΔ/(1 − BΔ)`; for nonnegative
terms `(1−Δ)^B T − Bη ≤ fl ≤ T`. Stagnation input `[1, g, g, …]` (`g²` just below `q`) reaches 0.99 / 0.88 / 0.83 of
`γ_tc` at `K = 4096`. Typical one-signed bias of `Σv²` (A100, `K = 8192`): −743u (uniform), −1008u (lognormal), versus an RN
margin of 190u.

## 2. Lemma T — the index substitution (PROVEN, `tc-cert`)

For a length-`K` engine dot product, `|ŝ − s| ≤ gam(h)·Σ|p_k| + K·2⁻¹²⁶` with `gam(h) = hu/(1 − hu)`:

* **whole-K chain** (plain cuBLAS, `tl.dot(a, b, acc)`): `h = Δ⌈K/N⌉`;
* **promoted** (each 128-long K-tile chained from 0, then one RN binary32 add per tile — the loop nest of `impl/b1.mm`):
  `h = Δ⌈min(K,128)/N⌉ + ⌈K/128⌉ − 1`.

*Proof.* Induction: `|ĉ_b| ≤ (1+Δ)^b S_b`, `E_{b+1} ≤ E_b + Δ(|ĉ_b| + |P_b|)` ⇒ `E_B ≤ ((1+Δ)^B − 1)Σ|p|`; the RN tile
sum of perturbed partials gives `(1+Δ)^{B_t}(1+u)^{T−1} − 1 ≤ θ/(1 − θ)`, `θ = B_tΔ + (T−1)u`; `2⁻¹²⁶` per product is
FTZ-safe and dominates `5·2⁻¹⁴⁹` per block. ∎ Sharpness (measured): the tile adversary reaches 251/256 (V100), 142.8/144
(A100), 74.6/76 (H100) of the per-tile bound; the hunter's worst promoted construction 380.9 / 399 (0.955) at `K = 32768`.

**Constants `h` (units of `2⁻²⁴`):**

| model | K = 128 | 1024 | 8192 | 32768 |
|---|---|---|---|---|
| rn (128-tile tree) | 127 | 134 | 190 | 382 |
| tc_V100 (promoted) | 256 | 263 | 319 | 511 |
| tc_A100 (promoted) | 144 | 151 | 207 | 399 |
| tc_H100 / tc_B200 (promoted) | 76 | 83 | 139 | 331 |
| tc_V100_chain | 256 | 2048 | 16384 | 65536 |
| tc_A100_chain | 144 | 1152 | 9216 | 36864 |
| tc_H100_chain | 76 | 608 | 4864 | 19456 |

**H100/B200 promoted is never looser than RN** for `K ≥ 20` (`h_acc ≤ tree_height`; exceptions `K ∈ {1…10, 17, 18, 19}`),
so every RN certificate is already valid there (PROVEN; inflation terms are monotone in `γ`).

## 3. Corrected certificates

**Theorem L' (B5, PROVEN).** THM-B5 Theorem L holds on tensor-core arithmetic after replacing `γ(tree_height(K))` by
`γ(h_acc(K))` in `e_G` (`K = n`) and in every `a_j` (`K = m`), and `η` by `2⁻¹²⁶`. Only step (i) (the tree lemma) uses the
accumulator; steps (ii)–(iv), (vi)–(viii) are exact algebra or binary64; step (v) (the Frobenius sum) runs on CUDA cores in
RN — on tensor cores its addends are nonnegative, so it can only undershoot and `1/(1 − γ(h_acc(2m)))` covers it. The
operand conversion mode is irrelevant (`d_j` uses the exact difference `B_j − rn(B_j)`). Safe one-sided steps: the final
Frobenius sum, `diag(C₀)`; two-sided steps needing the new index: the mixed-sign Gram off-diagonals and the squarings.

**B1 (PROVEN constant substitution).** In Lemmas H and R, `γ_{n−1}(u₃₂)` → `γ(h_acc(n))`, `γ_{m−1}(u₃₂)` → `γ(h_acc(m))`;
the CUDA-core axpy `γ₂` and the diagonal shift are unchanged. **`safe_floor = 2√m/257` is unchanged** (it bounds only the
operand conversion `‖rn(X) − X‖₂ ≤ u'‖X‖_F`; `cvt.rn.bf16.f32` is RNE — a truncating conversion would need `2√m/128`).
Calibrated tables (`RHO_ENGINE_MIN`, `SR_TABLE`) are measured valid on promoted tensor-core arithmetic (orthogonality
1.9–2.8·10⁻⁶ vs 1.9–2.0·10⁻⁶ on RN, `48×200`, `96×384`, `κ = 100`) — but **not on a whole-K chain at large `n`**: the
calibrated `eps` is violated 30× at `m = 4, n = 32768` (1.28·10⁻⁴ vs 3.9·10⁻⁶; floor ≈ half the coherent Gram truncation
bias). `impl/b1` (`ACC_MODEL`) therefore reports `info["eps_model"] = max(eps, γ(h_acc(n))/2)` on chain
models (1.37·10⁻⁴ at `n = 4096`, 1.1·10⁻³ at 32768 on A100). Rank retention and safe mode are unaffected (the chain is
multiplicative and self-correcting: 1.2·10⁻⁷ on the Gram-killing input). (`impl/b1` uses the same chain-safe default as
`impl/b5`/`impl/b2`, so its reported `eps_model` is the conservative chain value unless `ACC_MODEL` is set to `"rn"` or a
promoted model.)

**B2 (PROVEN substitution + new guard).** In Lemma S', `‖F_A‖ ≤ γ(h_acc(n))ρ(|X̃||X̃|ᵀ) + 2mnη` and
`‖F_c‖ ≤ γ(h_acc(m))‖|W' − w₀I||X̃|‖`; Prop C's `β` and the drop-in `φ` involve only the conversion (unchanged).
**Rank-retention guard (PROVEN, Weyl):** `‖F_A‖ ≤ γ(h_acc(n))‖X̃‖_F² ≤ γmσ₁²` and `σ_min(X̃) ≥ σ_min/2`, so if
`γ(h_acc(n))·m·κ² ≤ 1/8` the engine Gram keeps `λ_min ≥ σ₁²/(8κ²)`. `polar_dispatch` enforces it under `*_chain` models
(plus a typical-bias budget `κ²(0.5√n + 0.22n)u₃₂ ≤ 0.02`, i.e. `κ_max = 37` at `n = 1024` and 6.7 at `n = 32768`),
otherwise it falls back to the B1 chain. Under RN and promoted
tiles the same worst-case argument holds only for `κ ≤ (8γm)^{−1/2}`; beyond it the dispatcher still relies on THM-B2's
MEASURED horizons (measured promoted Gram error 2.3–11.9`u₃₂`, `n`-independent, below the model `0.5√n u₃₂`; whole-K chains
show a one-signed diagonal bias of 0.035n / 0.082n / 0.115n `u₃₂` on H100 / A100 / V100; a first-version typical-bias
horizon table for chains did **not** stop the adversarial input below — the adversarial coherent bias is `0.45n u₃₂` and the
worst case `γ(h_acc) ≈ 1.125n u₃₂` (A100) — so it was dropped in favour of the two guards).

## 4. Drop-in policy (copy-paste)

* `impl/b5` and `impl/b2`: **`ACC_MODEL = "tc_A100_chain"` by default** — dominates `rn`, every promoted model and the
  A100/H100/B200 bf16 chains for every `K` (Lemma 1 holds with `k ≤ N_FMA` products in a partial block, so a partial H100
  block of `k ≤ 8` products costs `≤ 5.5u < 9u`, and per-block constants add: with `K = 16q + r`, the H100 chain costs
  `≤ 9.5q + Δ_r ≤ 18q + 9⌈r/8⌉`); V100 fp16 needs `"tc_V100_chain"`. (The drop-in's own `h_acc(K, "tc_H100*")` still
  charges a full 9.5 per partial block, so the *index* comparison fails for `K ≤ 8` while the hardware bound holds.) Tighten explicitly: `"rn"` for the simulated/CPU engine, `"tc_H100"` / `"tc_A100"` for promoted
  kernels. **`ACC_MODEL` must describe the GEMM that really runs**: `"rn"` on tensor cores undershoots (−2.3·10⁻⁴), and a
  promoted model on a kernel that does not promote per 128-tile undershoots too (−8·10⁻⁵).
* `impl/b1`: same default (its guards depend only on the RNE operand conversion; on `*_chain` the reported `eps_model`
  becomes `max(eps, γ(h_acc(n))/2)`).

## 5. Cost of the correction (Gaussian `G`, `m = N/4`, `J = 3`; extra quintic stages = `log(ν_tc/ν_rn)/log 4.257`)

| N | rn `ν̂/σ₁` | A100 promoted | V100 promoted | H100 promoted | A100 chain | H100 chain |
|---|---|---|---|---|---|---|
| 1024 | 1.0710 | +0.0000 | +0.0002 | −0.0001 | +0.0014 | +0.0006 |
| 2048 | 1.0973 | +0.0000 | +0.0004 | −0.0001 | +0.0055 | +0.0027 |
| 4096 | 1.1280 | +0.0001 | +0.0007 | −0.0003 | +0.0211 | +0.0109 |
| 8192 | 1.1736 | +0.0002 | +0.0012 | −0.0005 | +0.0743 | +0.0405 |
| 16384 / 32768 (model, matches 8192 to 0.6 %) | — | +0.0004 / +0.0006 | ≈ +0.002 / +0.004 | ≈ −0.001 | ≈ +0.21 / +0.49 | — |

The safe default costs `+0.001` extra stages at `N = 1024` (zero regression in practice) but up to `≈ +0.5` stage at
`N = 32768` on a chain (`ν̂/σ₁ ≈ 2.6`); with promoted kernels the cost vanishes. B1's rigorous `B_R` changes by
`×0.45 / 0.26 / 0.16` (promoted V100/A100/H100) or `×2.44 / 1.24 / 0.65` (chain) at `256×1024` — bounded height is what tames
the higher-order `γm` term at production `m`.

## 6. Kills (`kills/KILL-B9-rn-certificates-on-tensor-cores.md`)

B9-K1 the RN-derived `ν̂` never undershoots on tensor cores (structured `1₈gᵀ`, `n = 32768`: −8.1·10⁻⁵ chained; `8 × 32768`
rows `[1, 2⁻¹³, …]`: −2.32·10⁻⁴ on V100/A100/H100/B200 chains); B9-K2 "use `u = 2⁻²²`" (still −4.6·10⁻⁵ / −3.7·10⁻⁵); B9-K3
a promoted model on a chained kernel (−8.0·10⁻⁵); B9-K4 THM-B2's operand precondition protects the Gram path on a chained
engine (`2 × 32768`, `κ = 34`, precondition 0.374 ≤ 1, engine Gram `λ_min = 0`, T2-cen orthogonality 9.7·10⁹); B9-K5 THM-B1's
calibrated `eps` holds on a chained engine at large `n` (1.28·10⁻⁴ vs 3.9·10⁻⁶ at `n = 32768`).

## 7. Open

fp8 tensor-core paths (`F = 13`; DeepSeek-V3's 128-element promotion is exactly the promoted model with these constants);
MI300 two-sided model; Hopper `wgmma` bf16 is assumed equal to the characterised HMMA path (the chain fallback covers a
smaller `N_FMA`).
