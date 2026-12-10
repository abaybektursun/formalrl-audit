# THEO-W4 — D9 gradient error of the clipped student tail vs the true teacher (metric, theorems, production study, pytest, mix option)

Agent `theo-w4` (coord1 wave 4, D9 of `notes/coord1/BRIEF_W4.md`). All code and outputs: `scratch/coord1/theo-w4/`.
binary64 throughout. Labels: PROVED / VERIFIED (script, seed) / MEASURED / CONJECTURED.

## 0. Summary

| # | statement | status |
|---|---|---|
| G1 | **Metric.** Logit-gradient error of a head vs the true teacher: `e = (p − q̂) − (p − q) = (0_I, q_T − q̂_T)`. It does not depend on p. Per row `E1 = ‖e‖₁`, `E2 = ‖e‖₂`, relative `E_k/‖p − q‖_k`. Per-row ratio `ρ_k = E_k(clip)/E_k(unclipped)`. Aggregates: median / mean / max of ρ_k, and the pooled ratio `sqrt(Σ_rows E2(clip)²/Σ_rows E2(ss)²)`, which is the Frobenius ratio of the [rows × M] error | definition §1 |
| G2 | **Why ℓ2 is the operative metric.** If the unembedding rows are `w_j = μ + ξ_j` (common mean, independent zero-mean `ξ_j`, `E ξξᵀ = σ²I`), and there is no softcap, then `E‖∂_h error‖² = σ²H‖e‖₂²`. The mean term vanishes because `Σ_j e_j = 0`. With iid zero-mean hidden states, `E‖∂_W error‖_F² = σ_h²H Σ_rows ‖e_r‖₂²`, i.e. the pooled ℓ2. ℓ1 is the total-variation error of the target distribution, not of the propagated gradient | PROVED (under the stated model) §1 |
| G3 | **ℓ1 dominance.** For every consistent teacher tail `q_T ∈ Q`, `‖q_T − clip‖₁ ≤ ‖q_T − ss‖₁`, with or without floors. The inequality is strict whenever something clips, except for measure-zero ties | PROVED §2; VERIFIED max ρ1 = 1 + 7e-15 on 1440 production rows |
| G4 | **KL dominance (Pythagoras).** `KL(q_T‖ss) ≥ KL(q_T‖clip) + KL(clip‖ss)` for every `q_T ∈ Q`, because clip is the I-projection of ss onto Q | PROVED §2; VERIFIED residual ≥ −8.9e-17 |
| G5 | **No ℓ2 dominance in general.** Clean instance: ss = (0.6, 0.3, 0.1), c = 0.5 gives clip = (0.5, 0.375, 0.125); the teacher q = (0.5, 0, 0.5) has `‖q − clip‖₂ = 0.530 > ‖q − ss‖₂ = 0.510`. Random search over adversarial teachers reaches ρ2 = 1.18. Comonotone teachers can also lose (LP: ρ2² up to 1.71). On realistic rows ρ2 ≤ 1 + 1.2e-14 (1440 rows) | PROVED (instance) / VERIFIED §2 |
| G6 | **ℓ1 gains are small by construction.** `E1(ss) − E1(clip) ≤ 2D`, where `D = Σ(ss − clip)₊` is the moved mass. Measured `2D/E1(ss)`: median 0.087. The realised gain was ≤ 0.52 of the bound. **A > 20 % ℓ1 target is unreachable on the THEO-D2 families** (best family median ρ1 = 0.90) | PROVED §2 / MEASURED |
| G7 | **Production study** (1200 rows: 5 teachers × 5 students × 8 rows × K ∈ {32, 64, 128} × M ∈ {131072, 262144}). The cap binds on 77.5 % of rows and the floor on 0. **Pooled ℓ2 ratio 0.635 over all rows** (36.5 % lower). On cap-binding rows: ℓ2 median 0.763, pooled 0.604. Noisy students (iid1.0/1.5): median 0.718, pooled 0.577. Overconfident students (temp1.25): median 0.66–0.71. Well-trained iid0.5: median 0.92. Teacher softcap 10 (s10_mid): 0.99. ℓ1: pooled 0.976. Non-binding rows: ratio 1 ± 1.2e-14 | VERIFIED `w4_tables.out` §3 |
| G8 | **Pytest design** (`d9_graderr_snippet.py`, numpy only): M = 16384, K = 64, 6 families × 8 rows, 0.16 s (dense reference), 0.9 s through the impl heads. Thresholds: binding median ρ2 ≤ 0.80 and pooled ρ2 ≤ 0.80 per family; ρ1 ≤ 1 + 1e-12 and ρ2 ≤ 1.005 on every row; non-binding rows `|ρ − 1| ≤ 1e-12`. Measured at the default seed: median 0.680; pooled 0.457 / 0.484 / 0.721. Over 300 seeds: 300/300 pass, worst median 0.680, worst pooled 0.581 / 0.622 / 0.762 | VERIFIED §4 |
| G9 | **Mix `(clip + unif)/2` when head-KL > 0.2: not worth exposing.** It fires on 26 % of rows. On those rows ℓ2 is 12.6 % lower (median), but ℓ1 is 16.5 % higher (max +65 %), and 8 % of fired rows get worse in ℓ2 (max +32 %). Pooled ℓ2 over all rows: −7.4 %. The switch loses the ℓ1/KL dominance, the certified lower bound and bitwise-D8 rows. The head-KL trigger misses the family where shrinkage would help most (temp1.25) | VERIFIED `w4_mix.out` §5 |

**Recommended registry wording for D9's target:** "> 20 % lower **ℓ2** logit-gradient error (pooled over rows, and median over cap-binding rows) than the unclipped tail on production-like teachers. ℓ1 error never higher (theorem). Bitwise D8 when nothing clips." The ℓ2 claim is VERIFIED; G6 shows that the same claim in ℓ1 is false.

## 1. Metric (precise)

The loss is forward `KL(q‖p)`, where q is the full teacher softmax and p the student softmax over the M logits z (post softcap). A head with target `q̂ = (q_I, r_T)`, `Σ r_T = ε`, returns `∂L/∂z = S_Q p − q̂` (`S_Q = 1` in binary64). The true gradient is `p − q`. So `e = q − q̂`: zero on the K slots, `q_T − r_T` on the tail, and independent of p.
* Per row: `E1 = Σ_T |q_j − r_j|`, `E2 = (Σ_T (q_j − r_j)²)^{1/2}`. Relative: `e1 = E1/‖p − q‖₁`, `e2 = E2/‖p − q‖₂`.
* Comparison on the same row: `ρ_k = E_k(clip)/E_k(ss)`. The relative versions give the same ratio.
* Aggregation over rows: median / mean / max of ρ_k. Pooled `Σ E1(clip)/Σ E1(ss)` and `(Σ E2(clip)²/Σ E2(ss)²)^{1/2}`; the latter is the Frobenius ratio of the error matrix, which by G2 is the expected W-gradient error ratio.
* "Cap binds" on a row: `max_T ε p_j/p_T > c`. "Floor binds": `min_T ε p_j/p_T < ℓ`. D9 routes exactly the rows with neither to the D8 path.

G2 proof: `∂L/∂h_r = Σ_j s_rj e_rj w_j` (`s = sech²(u/τ)`). With `s ≡ 1`, `E‖Σ_j e_j(μ + ξ_j)‖² = ‖μ‖²(Σ_j e_j)² + σ²H Σ_j e_j² = σ²H‖e‖₂²`. With the softcap an extra `‖μ‖²(Σ_j e_j(s_j − 1))²` remains, small when `|u| ≪ τ`. For W: `∂L/∂w_j = Σ_r s_rj e_rj h_r`, so with iid zero-mean isotropic `h_r`, `E‖·‖² = σ_h²H Σ_r e_rj² s_rj²`, and summing over j gives the pooled ℓ2. ∎

## 2. Theorems

**G3 (ℓ1 dominance; PROVED).** Setup: `u = λ₀s` (unclipped, `λ₀ = ε/Σs`) and `r = clip(λ*s, ℓ, c)`, both with mass ε; `q ∈ Q`. For equal-mass vectors, `‖a − b‖₁ = 2Σ(a − b)₊ = 2Σ(b − a)₊`.
*Case λ* ≥ λ₀.* For each j, `(q_j − r_j)₊ ≤ (q_j − u_j)₊`. If `r_j ≥ u_j` this is immediate. If `r_j < u_j ≤ λ*s_j`, then r_j was clipped from above, so `r_j = c ≥ q_j` and the left side is 0.
*Case λ* < λ₀.* For each j, `(r_j − q_j)₊ ≤ (u_j − q_j)₊`. If `r_j > u_j ≥ λ*s_j`, then r_j was clipped from below, so `r_j = ℓ ≤ q_j` and the left side is 0.
Summing gives the claim. Equality requires `q_j ≤ u_j` on `{r > u}`; together with the mass balance this forces `{r = u} ≠ ∅` with q above u there, which happens only at exact ties `c = λ₀s_j` or `ℓ = λ₀s_j`. ∎
VERIFIED: max ρ1 = 1 + 7e-15 over 1200 rows, ≤ 0.977 on the 240 floor-active rows (`w4_extra_tables.out`), and 1 + 1.1e-15 over 300 × 48 snippet rows.

**G4 (KL Pythagoras; PROVED).** By THM-D2 Thm 2, clip minimises `KL(r‖ss)` over the convex set Q (I-projection). Csiszár's Pythagorean inequality (Csiszár 1975, Thm 2.2; apply it to the normalised tails `/ε`) gives `KL(q_T‖ss) ≥ KL(q_T‖clip) + KL(clip‖ss)` for every `q_T ∈ Q`. ∎ VERIFIED: residual min −8.9e-17 (1200 rows), +6.2e-4 (240 floor-active rows).

**G5 (no ℓ2 dominance; PROVED by instance).** `‖q − r‖² − ‖q − u‖² = 2⟨q, u − r⟩ + ‖r‖² − ‖u‖²` is linear in q, so its maximum over Q sits at a vertex. That vertex puts c on the tokens with the largest `u_j − r_j`, i.e. the over-cap tokens, and the remaining mass on the tokens the clip raised least. The instance is in the table (`l2_cex.py`, `l2_cex.out`). Ordering q like s does not save it (`l2_comonotone.py`: 2750 LPs, worst `ρ2² = 1.71`). The realistic `ρ2 ≤ 1` is therefore MEASURED, not a theorem. The pytest threshold `ρ2 ≤ 1.005` is an empirical guard.

**G6 (ℓ1 gain bound; PROVED).** Triangle inequality: `E1(ss) − E1(clip) ≤ ‖u − r‖₁ = 2D`. On the 930 cap-binding rows, `2D/E1(ss)` has median 0.087 and 90th percentile 0.23. The realised gain divided by 2D has median 0.35 and max 0.52 (`moved` field, `w4_*.json`).

## 3. Production study (`w4_study.py` → `w4_131072.json`, `w4_262144.json`; `w4_tables.py` → `w4_tables.out`)

Generators are the THEO-D2/D8 families (`d8_gen.gen` convention: the zipf student is softcapped at 30). Teachers: llm_low / llm_mid / llm_high (Gaussian bulk sd 2 + 2000-token Zipf head, softcap 30), zipf (no floor), s10_mid (softcap 10 on teacher and student). Students: THEO-D2's iid0.5, iid1.5, temp0.8, plus iid1.0 and temp1.25 (overconfident). Seeds: `crc32(f"{kind}-{student}-{row}-{M}")`, as in THEO-D2.
Reproduction (`xcheck.out`): THEO-D2's rel-ℓ2 numbers for the llm families reproduce to 2.5e-15. The water-filling agrees with `d2_tail.waterfill` to 4.7e-15 (300 instances, half with floors).

Per family: 48 rows (2 M × 3 K × 8). ρ = clip/ss; bind = fraction of rows where the cap binds; viol = number of over-cap tokens.

| teacher | student | bind | viol med/max | rel-ℓ2 med ss / clip / unif | ρ2 med / mean / max | ρ2 pooled | ρ1 med / max |
|---|---|---|---|---|---|---|---|
| llm_low | iid0.5 | 0.90 | 4/36 | .0019/.0018/.0040 | .912/.889/1.000 | .832 | .992/1.000 |
| llm_low | iid1.0 | 0.96 | 9/67 | .0012/.0009/.0011 | .761/.756/1.000 | .741 | .980/1.000 |
| llm_low | iid1.5 | 0.98 | 15/119 | .0018/.0012/.0010 | .674/.706/1.000 | .716 | .978/1.000 |
| llm_low | temp0.8 | 0.06 | 0/1 | .0008/.0008/.0016 | 1/1/1 | 1.000 | 1/1 |
| llm_low | temp1.25 | 1.00 | 21/97 | .0051/.0033/.0053 | .671/.660/.875 | .611 | .931/.963 |
| llm_mid | iid0.5 | 0.98 | 5/15 | .0115/.0097/.0255 | .878/.843/1.000 | .840 | .975/1.000 |
| llm_mid | iid1.0 | 1.00 | 9/22 | .0157/.0097/.0151 | .695/.695/.961 | .691 | .959/.990 |
| llm_mid | iid1.5 | 1.00 | 10/30 | .0180/.0124/.0133 | .652/.643/.970 | .618 | .955/.995 |
| llm_mid | temp0.8 | 0.00 | 0/0 | .0108/.0108/.0205 | 1/1/1 | 1.000 | 1/1 |
| llm_mid | temp1.25 | 1.00 | 19/51 | .0238/.0173/.0315 | .705/.710/.874 | .731 | .902/.954 |
| llm_high | iid0.5 | 1.00 | 9/27 | .118/.094/.232 | .872/.860/.968 | .852 | .975/.993 |
| llm_high | iid1.0 | 1.00 | 19/44 | .141/.099/.132 | .717/.719/.943 | .704 | .958/.990 |
| llm_high | iid1.5 | 1.00 | 26/56 | .154/.087/.089 | .604/.582/.796 | .566 | .945/.975 |
| llm_high | temp0.8 | 0.06 | 0/2 | .068/.068/.139 | 1/1/1 | 1.000 | 1/1 |
| llm_high | temp1.25 | 1.00 | 33/72 | .088/.063/.138 | .708/.714/.841 | .723 | .917/.960 |
| zipf | iid0.5 | 0.96 | 5/17 | .083/.075/.179 | .953/.940/1.000 | .937 | .993/1.000 |
| zipf | iid1.0 | 1.00 | 13/39 | .110/.079/.105 | .768/.750/.945 | .718 | .974/.994 |
| zipf | iid1.5 | 1.00 | 22/54 | .123/.065/.065 | .542/.536/.813 | .415 | .956/.984 |
| zipf | temp0.8 | 0.00 | 0/0 | .047/.047/.081 | 1/1/1 | 1.000 | 1/1 |
| zipf | temp1.25 | 1.00 | 29/56 | .040/.027/.063 | .697/.692/.773 | .681 | .907/.932 |
| s10_mid | iid0.5 | 0.96 | 4/14 | .739/.726/2.82 | .985/.983/1.000 | .984 | .998/1.000 |
| s10_mid | iid1.0 | 0.94 | 5/23 | .685/.676/1.36 | .986/.982/1.000 | .983 | .998/1.000 |
| s10_mid | iid1.5 | 0.83 | 3/19 | .611/.608/.886 | .993/.989/1.000 | .990 | .999/1.000 |
| s10_mid | temp0.8 | 0.08 | 0/1 | .701/.701/2.17 | 1/1/1 | 1.000 | 1/1 |
| s10_mid | temp1.25 | 0.67 | 4/30 | .366/.363/1.87 | .996/.987/1.000 | .988 | .999/1.000 |

Aggregates:

| rows | n | ρ2 med / mean / max | ρ2 pooled | fraction with ρ2 ≤ 0.8 | ρ1 med / pooled |
|---|---|---|---|---|---|
| all | 1200 | .863 / .825 / 1.000 | **.635** | .43 | .981 / .976 |
| cap-binding | 930 | **.763** / .775 / 1.000 | **.604** | .56 | .971 / .970 |
| non-binding | 270 | 1 ± 1.2e-14 | 1.000 | 0 | 1 / 1 |
| iid1.0/1.5, binding | 466 | .718 / .728 / 1.000 | .577 | .66 | .971 / .972 |
| same, excl. s10_mid | 381 | .684 / .671 / .982 | .543 | .81 | .963 / .957 |
| iid0.5, binding | 230 | .920 / .899 / 1.000 | .895 | .11 | .989 / .988 |
| s10_mid, binding | 167 | .987 / .983 / 1.000 | .985 | 0 | .998 / .998 |

* By K (all rows): K = 32: bind 0.71, ρ2 median .893, pooled .626. K = 64: 0.80, .843, .641. K = 128: 0.82, .833, .665.
* **What predicts the gain:** the over-cap share `X = Σ(ss − c)₊/E1(ss)`. Median ρ2 by X: X < 1e-3 → .998; [1e-3, 1e-2) → .976; [1e-2, 3e-2) → .889; [3e-2, 0.1) → .702; ≥ 0.1 → .643.
  * Strong-softcap teachers (s10_mid) have huge bulk errors (rel-ℓ2 0.6–0.74), so X is tiny and the gain is ≈ 1 %.
* Uniform tail vs clip: ℓ2 1.6–3.2× worse (median per teacher), ℓ1 2.4–4.4× worse. Uniform beats clip in ℓ2 on some noisy-student rows (min ratio 0.76; llm_low iid1.5 has median .0010 vs .0012).
* **Softcap mismatch (extra family `s10_t30`: teacher softcap 10, student softcap 30, 240 rows, `w4_extra_tables.out`).**
  * The cap binds on 100 % of rows; the floor binds on 0–100 % depending on the student (median 0–71 floored tokens).
  * ρ2 median 0.28–0.50, pooled 0.21–0.42. ρ1 median 0.64–0.88.
  * This is the one regime where the clip also gains > 20 % in ℓ1. The gain comes through the floor path, which the THEO-D2 families never exercised.

## 4. Pytest for D9 (`scratch/coord1/theo-w4/d9_graderr_snippet.py`, 177 lines, numpy only; code below)

* **Generator.** THEO-D2 families scaled down to M = 16384 (Zipf head of M//64 tokens instead of 2000), K = 64, 8 rows per family.
  * BINDING = (llm_high, iid1.5), (zipf, iid1.5), (zipf, temp1.25): the cap binds on every row.
  * OTHER = (llm_mid, temp0.8) [0 % binding], (llm_high, temp0.8) [38 % weakly binding], (s10_mid, iid1.5) [teacher softcap 10, student 30; the floor binds on 100 %].
  * Seeds: `20261203 + 1000·family`.
* **Oracle.** The teacher wire comes from full teacher logits. `ref_dz` gives the dense binary64 `p − q̂` for both heads (exact sort/bisection water-filling with floors). `grad_err` compares against the true `p − q`.
* **Impl hookup.** `dz_from_head(head, U)` sets h = I_N, W = Uᵀ, b = 0, weight = 1. Then `gW[:, r] = sech²(u_r/τ)·dz_r`, so `dz = gW.T·cosh²(U/τ)`.
  * VERIFIED against the real `impl/d8_topk_distill_head.topk_kd`: it equals `ref_dz(clipped=False)` to 3.4e-15 (`check_dz_from_head.out`), 0.5 s.
  * Use `check(run(dz_fn=make_impl_dz_fn(<D9 head>, D8.topk_kd)))`. The D9 head receives `tau_q=`; adapt to the final signature.
* **Thresholds and measured values** (default seed; dense reference):

| assertion | threshold | measured | 300-seed worst |
|---|---|---|---|
| ρ1 on every row (G3) | ≤ 1 + 1e-12 | max 1 − 0.04 (binding) / 1 + 1e-15 | 1 + 1.1e-15 |
| ρ2 on every row | ≤ 1.005 | OTHER max 1.0000 | 1.000000 |
| non-binding rows: \|ρ2 − 1\| | ≤ 1e-12 (impl: bitwise) | 0 | 0 |
| median ρ2 over the 24 binding rows | ≤ 0.80 | **0.680** | 0.680 (the default seed is the worst of 300) |
| pooled ρ2 per binding family | ≤ 0.80 | 0.457 / 0.484 / 0.721 | 0.581 / 0.622 / 0.762 |

* **Shape robustness** (`snippet_final_sweep.out`, 100 seeds each):
  * K = 32: 100/100 (worst median .693; pooled .639/.656/.743).
  * K = 128: 100/100.
  * M = 32768: 100/100.
  * M = 4096: 99/100. The one failure is the "cap binds on every BINDING row" assertion: one llm_high row did not bind, because a head of M//64 = 64 tokens equals K. Keep M ≥ 16384.
* **Runtime.** Dense reference 0.16 s (pytest 0.3 s). Through impl/d8 for both heads: 0.86 s. D9 should be similar.

## 5. Mix option `(clip + unif)/2` when head-only KL > 0.2 (`w4_mix.py` → `w4_mix.out`)

* **Where it fires.** At the 0.2 threshold the rule fires on 26 % of the 1200 rows: the iid1.0/iid1.5 cells of the softcap-30 and zipf teachers, plus 4 % of zipf temp0.8. It never fires on temp1.25 or s10_mid.
* **Effect on fired rows (mix/clip).**
  * ℓ2: median **0.874**, max 1.317; 8 % of fired rows get worse.
  * ℓ1: median **1.165**, max 1.649.
* **Over all rows:** pooled ℓ2 0.926 (−7.4 %), mean 0.969.
* **Threshold scan:**
  * Lower thresholds fire more often and hurt more: at 0.05, 42 % of fired rows get worse.
  * Higher thresholds are safer but nearly inert: at 1.0, 3 % fire and pooled ℓ2 is .982.
* **Ceiling on any shrinkage toward uniform.** The oracle weight `w* = ⟨q − clip, u − clip⟩/‖u − clip‖²` (needs the true teacher) gives ℓ2 ratio median 0.929 and mean 0.856.
  * The head-KL trigger correlates only weakly with w* (Spearman 0.50).
  * It misses temp1.25, the family with the largest potential (w* 0.26–0.39, oracle ratio 0.43–0.59).
  * In the softcap-mismatch family it fires on 100 % of rows. There it gains in ℓ2 for 4 of 5 students (0.37–0.62) but is 1.31× worse (max 2.0×) for temp0.8, and up to 2.7× worse in ℓ1.
* **What it would break:**
  * G3/G4 dominance: mix is worse in ℓ1.
  * The certified-lower-bound value: mix is not `argmin_Q KL`.
  * Bitwise-D8 behaviour on fired rows where nothing clips.
* **Cost** is trivial (+1 FMA per element; +1 tail accumulator `Σ_T z` for the value). Cost is not the objection.
* **Verdict:** do not expose. If kept at all, make it an undocumented experimental knob, off by default, with no registry claim.
* A temperature-matched tail `clip(λ p^β)` would target the temp1.25 regime better. That would be a separate follow-up and is not studied here (THEO-D2 X found that β estimated from the head is attenuated for iid students).

## 6. Files (`/workspace/claude-work/scratch/coord1/theo-w4/`)

| file | content |
|---|---|
| `w4_core.py` | exact water-filling (cap + floor), oracle, tails, metrics |
| `w4_study.py` → `w4_{131072,262144}[_extra].json` | production study, 1200 + 240 rows (`OMP_NUM_THREADS=1 python w4_study.py <M> 8 [extra]`, 17–35 s) |
| `w4_tables.py`, `w4_extra_tables.py`, `w4_mix.py` → `.out` | §3 and §5 tables, theorem checks |
| `xcheck.py` → `.out` | THEO-D2 reproduction, water-filling cross-check |
| `l2_cex.py`, `l2_comonotone.py` → `.out` | G5 counterexamples |
| `d9_graderr_snippet.py` | pytest snippet (§4); `snippet_sweep.py`, `snippet_final_sweep.py` → `.out` seed/shape margins; `check_dz_from_head.py` → `.out` impl hookup check |

## 7. Limitations

* **Synthetic families.** The ℓ2 gains scale with the student's over-cap mass, which is largest for noisy or overconfident students. A well-trained student (iid0.5) gains only 8 % median.
* **Not checked against D9 itself.** The snippet's impl path was validated only through impl/d8, because D9 does not exist yet.
* **G2 is a model statement.** Real unembeddings are anisotropic, so the ℓ2 metric is a proxy for the weight/trunk gradient error.

## Appendix — `d9_graderr_snippet.py`

```python
"""D9 gradient-error acceptance test vs the TRUE teacher (self-contained, numpy only).  THEO-W4 §3.

Metric (forward KL(q || p), logit gradient): true g = p - q (full teacher softmax q, known to the generator);
a head returns g^ = p - q^ (q^ = q_I on the K slots, a tail reconstruction r_T elsewhere).  Error e = g^ - g = q - q^.
Per row E1 = ||e||_1, E2 = ||e||_2; ratio rho_k = E_k(clipped head) / E_k(unclipped D8 head) on the same row.
Pooled l2 ratio = sqrt(sum_rows E2(clip)^2 / sum_rows E2(ss)^2)  (Frobenius ratio of the [rows x M] error).

Acceptance (thresholds; measured values and margins in notes/coord1/THEO-W4.md §3):
  every row        : rho_1 <= 1 + 1e-12  (PROVED: l1 dominance of the clipped tail for every consistent teacher)
                     rho_2 <= 1.005      (<= 0.5 % loss; measured max 1 + 1e-14)
  non-binding rows : clipped dz == unclipped dz (bitwise in impl; here |rho - 1| <= 1e-12)
  binding families : median rho_2 <= 0.80 and pooled rho_2 <= 0.80   (> 20 % lower l2 error)
Impl hookup: check(run(dz_fn=make_impl_dz_fn(D9_head, D8.topk_kd))) (logit gradients via dz_from_head)."""
import numpy as np

TAU = 30.0


def _lse(a, axis=-1):
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


def gen_rows(M, n_rows, seed, teacher, student):
    """Production-like rows scaled to small M (THEO-D2 families; head size M // 64 instead of 2000).
    teacher in {"llm_mid", "llm_high", "zipf", "s10_mid"} (s10_mid: llm_mid with teacher softcap 10, so the floor
    ell = e^{-10}/Z_q is active); student in {"iid<sigma>", "temp<beta>"}.
    Returns teacher logits y [n, M] (softcapped at tau_q), student PRE-cap logits u [n, M], tau_q (None = no floor)."""
    rng = np.random.default_rng(seed)
    Y, U = np.empty((n_rows, M)), np.empty((n_rows, M))
    tau_q = {"zipf": None, "s10_mid": 10.0}.get(teacher, TAU)
    for r in range(n_rows):
        if teacher == "zipf":
            t = -1.1 * np.log(rng.permutation(M) + 1.0)
        else:
            s, frac = {"llm_mid": (2.0, 0.995), "llm_high": (1.2, 0.9), "s10_mid": (2.0, 0.995)}[teacher]
            t = 2.0 * rng.standard_normal(M)
            Hh = M // 64
            idx = rng.choice(M, Hh, replace=False)
            head = -s * np.log(np.arange(1, Hh + 1)) + 0.3 * rng.standard_normal(Hh)
            t[idx] = _lse(t) + np.log(frac / (1 - frac)) - _lse(head) + head
        if student.startswith("temp"):
            U[r] = float(student[4:]) * t + 0.3 * rng.standard_normal(M)
        else:
            U[r] = t + float(student[3:]) * rng.standard_normal(M)
        Y[r] = t if tau_q is None else tau_q * np.tanh(t / tau_q)
    return Y, U, tau_q


def wire(Y, K):
    """Teacher oracle per row: I (top-K), y_I, log Z_q, log Z_tail^q (direct)."""
    I = np.argsort(-Y, axis=1, kind="stable")[:, :K]
    mask = np.zeros(Y.shape, bool)
    np.put_along_axis(mask, I, True, 1)
    return I, np.take_along_axis(Y, I, 1), _lse(Y), _lse(np.where(mask, -np.inf, Y))


def waterfill(s, eps, c, ell=0.0):
    """r = clip(lam s, ell, c), sum r = eps; exact (bisection on the clip pattern, then linear solve)."""
    n, sa = s.size, np.sort(s)
    cs = np.concatenate([[0.0], np.cumsum(sa)])

    def pat(lam):
        A = n - int(np.searchsorted(sa, c / lam, side="left"))
        B = min(int(np.searchsorted(sa, ell / lam, side="right")) if ell > 0 else 0, n - A)
        return A, B

    lo, hi = np.log((eps - n * ell) / cs[-1]), np.log(c / sa[0])
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        A, B = pat(np.exp(mid))
        lo, hi = (mid, hi) if A * c + B * ell + np.exp(mid) * (cs[n - A] - cs[B]) < eps else (lo, mid)
        if hi - lo < 1e-15:
            break
    lam = np.exp(0.5 * (lo + hi))
    for _ in range(4):
        A, B = pat(lam)
        lam = (eps - A * c - B * ell) / (cs[n - A] - cs[B])
    return np.clip(lam * s, ell, c)


def ref_dz(Z, I, yI, lZq, lZtq, tau_q, clipped):
    """Dense binary64 logit gradient p - q^ of the bucket head (clipped=False: D8) or the clipped head (D9)."""
    P = np.exp(Z - _lse(Z)[:, None])
    Qh = np.empty_like(P)
    for r in range(Z.shape[0]):
        mask = np.ones(Z.shape[1], bool)
        mask[I[r]] = False
        eps, c = np.exp(lZtq[r] - lZq[r]), np.exp(yI[r].min() - lZq[r])
        ell = 0.0 if tau_q is None else np.exp(-tau_q - lZq[r])
        pt = P[r, mask]
        Qh[r, mask] = waterfill(pt, eps, c, ell) if clipped else eps * pt / pt.sum()
        Qh[r, I[r]] = np.exp(yI[r] - lZq[r])
    return P - Qh


def dz_from_head(head, U, tau=TAU, **kw):
    """Logit gradients from a fused head `head(h, W, b, weight=..., **kw) -> (loss, gh, gW, gb, ...)` via h = I_N,
    W = U^T, b = 0, weight = 1: then gW[:, r] = sech^2(u_r / tau) * dz_r."""
    N, M = U.shape
    out = head(np.eye(N), np.ascontiguousarray(U.T), np.zeros(M), weight=np.ones(N), tau=tau, **kw)
    return out[2].T * np.cosh(U / tau) ** 2


def grad_err(dz, Y, Z):
    """Per-row (E1, E2) of a logit gradient dz against the true p - q, and the true-gradient norms."""
    g = np.exp(Z - _lse(Z)[:, None]) - np.exp(Y - _lse(Y)[:, None])
    e = dz - g
    return np.abs(e).sum(1), np.sqrt((e * e).sum(1)), np.abs(g).sum(1), np.sqrt((g * g).sum(1))


BINDING = [("llm_high", "iid1.5"), ("zipf", "iid1.5"), ("zipf", "temp1.25")]      # cap binds on every row
OTHER = [("llm_mid", "temp0.8"), ("llm_high", "temp0.8"), ("s10_mid", "iid1.5")]     # rarely / weakly binding, floor


def run(M=16384, K=64, rows=8, seed=20261203, families=BINDING + OTHER, dz_fn=None):
    """Returns per-family dict of arrays rho1, rho2, bind (cap binds), pooled2.  dz_fn(Y, U, tau_q, K, clipped) -> dz
    (default: the dense reference above; the impl test passes the D9 / D8 heads through dz_from_head)."""
    res = {}
    for f, (t, s) in enumerate(families):
        Y, U, tq = gen_rows(M, rows, seed + 1000 * f, t, s)
        Z = TAU * np.tanh(U / TAU)
        I, yI, lZq, lZtq = wire(Y, K)
        if dz_fn is None:
            dc, du = (ref_dz(Z, I, yI, lZq, lZtq, tq, cl) for cl in (True, False))
        else:
            dc, du = dz_fn(Y, U, tq, K, True), dz_fn(Y, U, tq, K, False)
        c1, c2, _, _ = grad_err(dc, Y, Z)
        u1, u2, _, _ = grad_err(du, Y, Z)
        P = np.exp(Z - _lse(Z)[:, None])
        bind, flo = np.zeros(rows, bool), np.zeros(rows, bool)
        for r in range(rows):
            ss = np.exp(lZtq[r] - lZq[r]) * np.delete(P[r], I[r]) / np.delete(P[r], I[r]).sum()
            bind[r] = ss.max() > np.exp(yI[r].min() - lZq[r])
            flo[r] = tq is not None and ss.min() < np.exp(-tq - lZq[r])
        res[(t, s)] = dict(rho1=c1 / u1, rho2=c2 / u2, bind=bind, floor=flo, pooled2=np.sqrt((c2 ** 2).sum() / (u2 ** 2).sum()))
    return res


def check(res):
    """Acceptance assertions (thresholds from THEO-W4 §3; measured values at the default seed in the comments)."""
    for fam, d in res.items():
        assert np.all(d["rho1"] <= 1 + 1e-12), fam                       # l1 dominance (PROVED); max 1 + 1.1e-15
        assert np.all(d["rho2"] <= 1.005), fam                           # <= 0.5 % l2 loss anywhere; max 1 + 1e-14
        same = ~(d["bind"] | d["floor"])
        assert np.all(np.abs(d["rho2"][same] - 1) <= 1e-12), fam         # nothing clips -> same gradient
    assert all(res[f]["bind"].all() for f in BINDING)
    rho2 = np.concatenate([res[f]["rho2"] for f in BINDING])
    assert np.median(rho2) <= 0.80                                       # measured 0.680 (= worst of 300 seeds)
    assert all(res[f]["pooled2"] <= 0.80 for f in BINDING)               # measured 0.457 / 0.484 / 0.721
    #                                                                      (300 seeds: worst 0.581 / 0.622 / 0.762)


def make_impl_dz_fn(clipped_head, unclipped_head, **clip_kw):
    """dz_fn for run(): logit gradients of the impl heads through dz_from_head, e.g.
    run(dz_fn=make_impl_dz_fn(D9.<head fn>, D8.topk_kd)) (the D9 head gets tau_q=...; adjust to its signature)."""
    def f(Y, U, tq, K, clipped):
        I, yI, lZq, lZtq = wire(Y, K)
        kw = dict(I=I, yI=yI, logZq=lZq, logZtq=lZtq)
        return dz_from_head(clipped_head, U, tau_q=tq, **kw, **clip_kw) if clipped else dz_from_head(unclipped_head, U, **kw)
    return f


def test_d9_gradient_error_vs_true_teacher():
    check(run())


if __name__ == "__main__":
    import time
    t0 = time.time()
    r = run()
    for k, d in r.items():
        print(k, f"bind {d['bind'].mean():.2f} floor {d['floor'].mean():.2f} rho2 med {np.median(d['rho2']):.3f} max {d['rho2'].max():.4f} "
                 f"pooled {d['pooled2']:.3f} | rho1 med {np.median(d['rho1']):.4f} max {d['rho1'].max():.6f}")
    print("median rho2 over binding rows", np.median(np.concatenate([r[f]["rho2"] for f in BINDING])))
    check(r)
    print(f"{time.time() - t0:.2f}s")
```
