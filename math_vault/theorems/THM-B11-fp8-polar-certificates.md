# THM-B11 — fp8 (e4m3) operands in the polar pipeline: where they are certified, where they are refused

**Problem:** B11 (follow-up of THM-B9). **Worker:** `math-swarm-2-minimax-bilinear` (certificates, decisions and drop-in switches
by the `fp8-cert` sub-worker; fp8 tensor-core model by `fp8-model`; sources by `lit-w4`; adversarial pass by `hunter-w4`;
review and registration by the coordinator).
**Code:** `verify/b11_fp8.py` (fp8 block-FMA simulator incl. the Hopper E8M13 accumulator, Lemma R8 `sr8_bound`, gain model);
drop-in switches in `impl/b1_noise_penalised_minimax_chains.py` (`OPERAND_FMT`, `FP8_STAGES`, `FP8_EPS`, `FP8_ACC`),
`impl/b5_certified_spectral_brackets.py` (`operand="fp8"`, `acc="tc_H100fp8"`), `impl/b2_gram_segmented_polar.py` (refusal).
**Gate 2:** `verify/test_thm_b11_fp8_polar_certificates.py` (23 tests, ≈ 1.4 s). Kills: `kills/KILL-B11-fp8.md`;
reproducers `kills/wave4_hunter/break_B11_K4*.py`.

## Answer

e4m3 can replace (1,8,7) **only** (i) in the two rectangular GEMMs (Gram and contraction) of the **middle** `S_R` stages of B1,
(ii) on Blackwell-class fp8 accumulation (`F = 25`), and (iii) for `n ≥ 4096`. Every other step is refused, each with a proof
or a kill: Hopper fp8 accumulation (13 fractional bits) for the Gram, the last `S_R` stage, B2 segment contractions, and the
B5 ladder (valid but looser — not recommended). The modelled chain-time saving on B200 is 0 at `N ≤ 2048` (guard off),
1–5 % at `N = 4096`, 5–29 % at `N = 32768`; on H100 the guard always falls back to (1,8,7).

## 1. fp8 per-block lemma and Lemma T (PROVEN)

For fp8 products (e4m3 significands, products in `[1, 4)`), if `F < 23` and `F + 2 + ⌈log₂(N+1)⌉ ≤ 24`, the aligned block sum fits
in 24 bits, so normalisation is exact and only the addends below the block maximum are truncated — **including a binary32
accumulator `c` that is itself the block maximum** (it is truncated to the `2^{E−F}` grid). Hence `Δ = (N + 1)·2^{−F}`
(the first statement `N·2^{−F}` was broken by the hunter: 32.37·2⁻¹³ on a block where `c` is the maximum — kill B11-K1).
With an E8M13 accumulator (Hopper, per MMA-Sim arXiv:2511.10909) `c` is not truncated but the output truncation costs
`≤ 2⁻¹³A`, so `(N+1)2^{−F}` covers both accumulator models.

* **H100 fp8** (`N = 32`, `F = 13`): `Δ = 33·2⁻¹³` (67 584`u₃₂`); promoted (128-element, DeepSeek-V3 style) index
  `h = 4Δ + T − 1`, `γ = 1.64·10⁻²`; unpromoted chain at `K = 4096` (TransformerEngine per-tensor default): `γ ≥ 1` —
  nothing certifiable.
* **B200 fp8** (`tcgen05`, `F = 25`, MXFP8 block 32 with no promotion): THM-B9 Lemma 1 with `neab = 2` gives `Δ = 17.5u₃₂`,
  chain index `h = 17.5⌈K/32⌉` (`γ = 1.07·10⁻³` at `K = 32768`); promoted `h = 70 + T − 1` is `≤` the RN tree height for
  `K ≥ 128`, so every RN certificate holds there.
* Sharpness: rows `[1, a × 127]` with `a = 1.375·2⁻⁷` lose 1.44 % of `Σ|p|` on Hopper fp8 and nothing on B200. Fuzz over 800
  adversarial cases: worst 0.52 of the bound.

## 2. Operands and scales

e4m3 (4-bit significand, `u₈ = 2⁻⁴`) with **power-of-two block scales** `2^{⌈log₂(amax/448)⌉}` (MXFP8 rule, arXiv:2506.08027
Alg. 1, no saturation; OCP v1's floor rule saturates and caused training failures): `|q − x| ≤ u₈|x| + 2⁻¹⁰s`, measured
`ω₈ = 0.43`. Power-of-two e4m3 lattices are nested and every e4m3 value is exactly a (1,8,7) value, so `S_R`'s round-once
lattice survives 1×128, 128×128 and MX tiles. Worst case (`ω = √m`): an e4m3 iterate is uncertifiable for `m ≥ 64` (rank
floor `2√m u₈ ≥ 1`) — fp8 is therefore used only where the calibrated model is accepted (`safe=False` semantics).
DeepGEMM SM90 fp32 scales add one RN per tile (`h += T`); power-of-two scales (SM100 UE8M0, TE default) add nothing.

## 3. Lemma R8 (PROVEN form; certified values CALIBRATED: `ω = 0.5`, `α = 1`)

Operand levels `υ_X, υ_R, υ_M, υ_XC` and accumulation levels `γ_A, γ_R, γ_C` (`sr8_bound`). The accumulation-structure constants
`α` (e.g. `α_r2` for the `R²` product) are `m` in the worst case; the certified tables use the **calibrated** `α = 1` and
`ω = 0.5` (measured effective `α` on the B200 MXFP8 chain at `64×4096`: 0.012 for the Gram, 0.003 for the contraction). With the
worst-case `α = m` **neither fp8 nor bf16 chains certify at production `m`** (the bf16-only `1/160` chain at `m = 1024` gives
`5.3·10⁻²`; the `m`-growth comes from the `R²` GEMM, which runs in (1,8,7) in both chains — kill B11-K4, a looseness of R8, not
an fp8 failure). First-order floor `ε* ≈ υ_Mυ_X + C₅υ_X³ + |g₁|γ_Aα_A² + γ_Cα_Cυ_X`: contraction errors scale with
`‖M‖` (the spectral spread), but the Gram accumulation and the axpy lattice do **not**.

## 4. Decisions

* **B1 Hopper fp8 Gram — REFUSED:** `|g₁|γ_A = 7.9·10⁻³ > 2⁻⁸`.
* **B1 last stage — REFUSED:** the bf16 calibrated `eps = 3.9·10⁻⁶` would be violated (measured 3.6·10⁻⁴); R8 holds.
* **B1 middle stages on B200 — CERTIFIED in the calibrated R8 model:** `FP8_STAGES = {1/160: (6,), 1/128: (5,), 1/64: (3, 4),
  1/32: (2, 3), 1/16: (1, 2, 3), 1/8: (1, 2), 1/4: (0, 1, 2)}`, with reported `FP8_EPS = {1/160: 6.3·10⁻⁵, 1/128: 9.6·10⁻⁵,
  1/64: 1.53·10⁻⁴, 1/32: 8.6·10⁻⁴, 1/16: 1.26·10⁻³, 1/8: 2.46·10⁻⁴, 1/4: 4.09·10⁻⁴}` — the worst calibrated R8 eps over
  `m ∈ {8, 64, n/4, n/2, n}`, `n ∈ [4096, 32768]`, promoted and MXFP8-chain constants (all `≤ 2⁻⁸`, all but the `1/16` chain
  `≤ 10⁻³`); guard `FP8_MAX_N = 32768` (no fp8 stages outside the tabulated range); `polar_187` reports
  `eps_model = max(eps, FP8_EPS[key])` when fp8 stages run (kill B11-K3 fixed an over-claim of 6–215×). Measured orthogonality
  is unchanged at `2–6·10⁻⁶` (coherent Hadamard inputs `64×4096`, `κ = 10…1000`: `6·10⁻⁸…8·10⁻⁷`). Cost: polar-factor drift
  grows by about `u₈` absolute (≈ 0.06). A naive all-fp8 chain cannot be certified; the textbook axpy `g₀X` with fp8 operands
  floors at 1.3·10⁻² (kill B11-K2).
* **B2 — REFUSED (PROVEN):** `φ = ωu₈(G_eff − 1)/2` gives `G*₈ = 0.83/(ωu₈) = 13.3/ω` and a per-segment gain of 5.5 instead of
  88, so any fp8 schedule costs `≥ 1.31×` the bf16 time even at 2× throughput.
* **B5 — valid, not recommended:** the bf16-derived certificate on Hopper fp8 undershoots `σ₁` by 0.7 % (kill); the corrected one
  (`operand="fp8"`, `acc="tc_H100fp8"`) holds but adds `≈ ωu₈‖G‖_F/σ₁` to `ν̂`.

## 5. Gate 3 — gain model (B200, fused-free roofline, chain time ratio fp8/bf16)

`N = 1024, 2048`: 1.000 (guard on — no fp8, zero regression); `N = 4096`: 0.95–0.99; `N = 32768`: 0.71–0.95. H100: 1.000
(refused everywhere).

## 6. Status

PROVEN: the fp8 per-block constant `(N+1)2^{−F}` under the stated validity condition, Lemma T for promoted/chain fp8, the form of
Lemma R8, the refusals' arithmetic (Gram, B2 shift cap). CALIBRATED (`ω = 0.5`, `α = 1`): `FP8_STAGES`, `FP8_EPS`. MEASURED: `ω₈`,
effective `α`, orthogonality, the gain table, fuzz sharpness. Follow-up B16: a runtime Collatz–Wielandt bound on `ρ(|R̃|²)` and
`ρ(|X̃||X̃|ᵀ)` (`O(m² + mn)` binary64 matvecs per stage) would turn the calibrated `α` into an a-posteriori rigorous one at production
`m`, for bf16 and fp8 alike. The bit-level fp8
datapath model is the sub-worker's simulator (`verify/b11_fp8.py`, built from MMA-Sim arXiv:2511.10909 and the published
tcgen05/MXFP8 descriptions); **it was not independently cross-checked against fp8 GPU vectors at registration** (the planned
`verify/tc_formats.py` fp8 extension did not land) — any later discrepancy in `Δ = (N+1)2^{−F}` or in `F` will be recorded as
a kill against B11. Adversarial status: hunter-w4's K4 items all fixed or closed (dense off-grid sweep of `FP8_EPS` over 9
`n` × 13 `m` values, both accumulators, all keys: no violation, worst within 0.1–0.4 % of the table).
