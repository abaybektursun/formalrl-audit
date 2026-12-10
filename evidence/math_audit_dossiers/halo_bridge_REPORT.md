# Live Halo Code-to-Math Bridge Audit Report

**Auditor:** Live Halo Code-to-Math Bridge Auditor  
**Scope:** All 7 Halo worktrees under `/home/ubuntu/projects/halo-wt-*`, formal Lean/Vault specs under `/home/ubuntu/halo-scratch/{formal_spine,claude-math-vault}`, and empirical weight-space physics in `/home/ubuntu/halo-scratch/ft_inkling_evidence_bundle/07_mechanistic_physics/`.  
**Read-Only Guarantee:** `/home/ubuntu/projects/` and `/home/ubuntu/halo-scratch/` were treated as strictly read-only (`PYTHONDONTWRITEBYTECODE=1`, native compilation cache routed into `scratch/math_audit/halo_bridge/_native_cache/`).  
**Executable Verification Artifacts:**
- [test_e9_live_curl.py](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/halo_bridge/test_e9_live_curl.py) (`exit 0`, all assertions passed)
- [test_cross_worktree_bridge.py](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/halo_bridge/test_cross_worktree_bridge.py) (`exit 0`, all assertions passed)
- [cross_worktree_results.json](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/halo_bridge/cross_worktree_results.json) (machine-readable test outputs)

---

## Executive Summary & Critical Branch-State Note

> [!IMPORTANT]
> **Critical Worktree Freshness Finding (`halo-wt-ft-inkling`):** Six worktrees (`halo-wt-hf`, `halo-wt-inkling`, `halo-wt-gpt-oss`, `halo-wt-nemotron`, `halo-wt-meta`, `halo-wt-docsurgeon`) are at parity with their `origin/*` branches. **However, `/home/ubuntu/projects/halo-wt-ft-inkling` sits at local HEAD `819b62a9` (+ uncommitted Blackwell SM100/103 working-tree edits), 17 commits behind `origin/ft-inkling-kernelforge` (`537de81f`).**
> Crucially, `origin/ft-inkling-kernelforge` already landed:
> - Commit `7c30f11e` (`fix(kernels,muon,m8-fast): land 7 formal-audit P0/P1 fixes`) — integrates **exact `THM-H10 splitmix1` counter-keyed SR** into `scripts/environments/preparation/merge_m8_fast.py` (**0-bit mismatch** vs Vault `h10_keyed_sr.py`). The stale local checkout still runs stateful `torch.randint`.
> - Commit `2b45e3f5` — ships `EAFT` (`train_sparse_expert_lora.py:291-304`), SVHT denoiser (`denoise_lora_svht.py`), and SIGReg/PION hooks (`rlvr_sigreg_pion_hooks.py`).
> - Commit `cbaae90f` — ships Theseus 2.0 (`theseus_spec_decode.py`).
>
> All other audited files (`v7_reward.py` `THM-E9`, `environment.py` `loo_group_advantages`, `r3_sspo_switcher.py`, `spectral_polar.py`, `divergences.py`, `distillation_divergences.py`) are **identical** between local HEAD and `origin/ft-inkling-kernelforge`. Where local and `origin` diverge (`THM-H10`, `EAFT`), both states are reported explicitly below.

### Top-Line Findings (Bugs, Silent Drifts & Unshipped Claims)

1. **Live `THM-E9` (`v7_reward.py:268-332`) is EXACT (curl $\le 5.55 \times 10^{-17}$, `0.0` error vs Lean `E9.lean`),** with three benign-in-practice edge caveats (total-minus-self subtraction instead of inside-outside prefix sums; caller-side length clamping; `bool(negative_float) -> True`). However:
   - **`BUG` (latent/test-only) in `r3_sspo_switcher.py:228-239` (`compute_loo_advantages`):** Claims *"Exact unbiased THM-E2 Leave-One-Out (LOO) group-relative advantages"* while dividing by sample-inclusive `std + eps`, producing **`curl = 0.0493` (`G=2`) / `0.0575` (`G=3`)** and `err_vs_gradJR = 0.211` (unused by live `kernelforge_sdpg_bakeoff.py`).
   - **`MINOR_DRIFT` in `environment.py:596-624` (`loo_group_advantages`):** Defaults properly to `normalize_std=False`, but applies `round(..., 6)`, breaking exact zero-sum (`sum = 1e-6` at `G=4` binary `[1,0,0,0]`) and inducing `curl = 1.86e-8` on graded float rewards.
2. **`BUG` in `halo-wt-ft-inkling/halo/optimizers/spectral_polar.py:259-311` (`certified_spectral_upper_bound`, `THM-B5`):** Advertises *"Certified tight upper bound `nu >= sigma_1(G)`"*, but implements 12-step unreorthogonalized Lanczos (a **lower** bound!) times heuristic `1.035` instead of `THM-B5`'s deterministic Schatten squaring ladder. On a $1024 \times 1024$ matrix with a $2 \times 2$ anti-symmetric block (`a=50`, $\sigma_1 = 100$) at rows `(322, 854)`, `v0[322] == v0[854]` **bit-exactly** in FP32, returning **`nu = 1.035` (96.6× undershoot)** and causing **DEFAULT-ARGUMENT `sr_chain_rect(G)` and `gram_polar_orthogonalize(G)` to blow up to `Inf`/`NaN`** (`THM-B1` kill `B1-K3`). Even a natural Walsh-Hadamard mode (`m=256, k=157, s_top=1.05`) undershoots (`nu = 1.035 < 1.05`). Because `FP32_GRAM_REMEZ_CHAINS[(100, 5)]` explodes past `|p(x)| > 10` at **`x = 1.001`** (just 0.1% overshoot!), a genuine `THM-B5` certificate is essential.
3. **`BUG` / Critical CUDA-vs-CPU Drift in `halo-wt-ft-inkling` `THM-D1` (`divergences.py` vs `distillation_divergences.py`):** `compensated_opd_divergence` (`divergences.py:142-247`) implements `THM-D1` Thm 5a compensated Bregman `_phi_bregman(t) = expm1(t) - t` **only on CPU/eager**. On CUDA, it dispatches to Triton kernels using naive uncompensated `pt*(lt - mix) + ps*(ls - mix)` (`_jsd_fwd_kernel:486-489`) and 1-pass `acc - log_zp + log_zq` (`_rkl_fwd_kernel:267`). At `V = 131,072` and `p ≈ q` (`eps = 1e-3, 1e-4`), CUDA relative error explodes to **`78.5%`–`11,000%` (JSD)** and **`100%`–`38,200%` (RKL, with negative rows clamped to 0)** vs `0.01%`–`0.12%` on CPU!
4. **`BUG` / Missing NaN-Isolation Select Guards in `halo-wt-nemotron` (`triton_mamba2_ssd.py`, `THM-A8`/`A11`):** While `_prescale_split_rows` (`lines 118-132`) is **EXACT** across the entire IEEE-754 dynamic range `2^-149..2^127` (`2-slice` max row rel error `2.64e-6` vs `1.73e-3` 1-slice), K6a (`lines 906, 924`) and K6c (`lines 1052, 1063`) omit the mandatory `tl.where(ml_J, ..., 0.0)` select guards explicitly required by `THM-A8` item (7) (*"The K6 row term `w_L` is a select"*), allowing `0.0 * inf = NaN` poison propagation across masked/invalid segment boundaries.
5. **Unshipped Worktree Theorems (Accurately NOT Claimed in `SUBMISSION.md`, But Important for Library Accounting):**
   - `halo-wt-hf` (`opt-hf`, `12.93×`): `is_bfd_fifo.c` implements **Succ64 Greedy BFD-FIFO** (200/200 bit-exact TRL 1.14.2 parity), **NOT** `THM-G2` Interval-Sweep or `THM-G4` Phase-Split (`UNSHIPPED`). Reproduces Vault kill `G2-K1` (`C=20, w=[11,10,6,5,4,2,1]`) and diverges from Lean `P1_BinPacking` smallest-index placement on **65/200 (32.5%)** random instances (0/200 bin-count differences).
   - `halo-wt-gpt-oss` (`opt-gpt-oss`): `staging.py` hardcodes a `k = 2`-slot ring (`PackedChunkStager`); `THM-G3` / Lean `Wave1/G3` (`k ≥ 3` variable ring, chunk-partition DP, optimal quiescence barrier `t_q*`) is **`UNSHIPPED`**.
   - `halo-wt-meta` (`opt-meta`): Ships **NO** `THM-C*`, `THM-H*`, or `THM-I*` kernels (`UNSHIPPED`). Its `softcap_linear_ce.py` also suffers **`7.29%` small-$u$** and **`19.21%` confident-target** cancellation drift compared to `halo-wt-inkling`'s `2.2e-8` version.

---

## Master Math-to-Code Traceability Table

| Theorem / Spec | Lean / Vault Reference | Worktree & Live `File:Line` | Fidelity Verdict | Key Evidence / Drift / Bug Summary |
|---|---|---|---|---|
| **`THM-E9` (Theorem LP)** | `Wave1/{Core,Statements}/E9.lean`; `THM-E9-estimator-toolkit.md` | `halo-wt-ft-inkling`: [v7_reward.py:268-332](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/environments/tasks/kernelforge/v7_reward.py#L268-L332) | **EXACT** *(3 minor edge caveats)* | `err_vs_lean == 0.0`, analytic curl `<= 5.55e-17` (Lean witness `G∈{2,3,4}`), `<= 1.39e-16` across 7 graded/edge cases. Caveats: total-minus-self cancellation at `1e16`, caller-side length clamp (`kernelforge_sdpg_bakeoff.py:984,3628` do clamp), `bool(-0.25) -> True`. |
| **`THM-E9` (LOO default)** | `Wave1/Core/E9.lean` (`normalize_std=False`) | `halo-wt-ft-inkling`: [environment.py:596-624](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/environments/tasks/kernelforge/environment.py#L596-L624) | **MINOR_DRIFT** | Correctly defaults `normalize_std=False`, but `round(..., 6)` breaks zero-sum (`sum=1e-6` on `[1,0,0,0]`) and adds `curl = 1.86e-8` on graded floats. (`normalize_std=True` gives `curl = 0.0987`.) |
| **`THM-E2` (LOO in `r3_sspo`)** | `THM-E2-prefix-tree-rb.md`; `Wave1/E9.lean` | `halo-wt-ft-inkling`: [r3_sspo_switcher.py:228-239](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/environments/tasks/kernelforge/r3_sspo_switcher.py#L228-L239) | **BUG** *(latent/test-only)* | Claims *"Exact unbiased THM-E2 LOO"*, yet divides by sample-inclusive `std + eps` → **`curl = 0.0493` (`G=2`) / `0.0575` (`G=3`)**, `err_vs_gradJR = 0.211`. Not called by live bakeoff trainer. |
| **`THM-E3` (SSPO gate)** | `THM-E3-stale-replay-cov-gate.md`; `Wave3/Q2` | `halo-wt-ft-inkling`: [r3_sspo_switcher.py:270-306](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/environments/tasks/kernelforge/r3_sspo_switcher.py#L270-L306) | **MINOR_DRIFT** | Checks `seq_sum_delta.var(unbiased=False) <= 0.3574` instead of `THM-E3`'s `k_j * s2_q` (unbiased variance over stale cached successes); telemetry-only. |
| **`THM-B1` / `P4`** | `Wave2/P4_MinimaxPolar.lean`; `THM-B1` | `halo-wt-ft-inkling`: [spectral_polar.py:16-160, 366-450](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/optimizers/spectral_polar.py#L16-L160) | **EXACT** *(table)* / **BUG** *(via `B5`)* | Centered-basis `S_R` Remez polynomials (`SR_187_REMEZ_CHAINS`, `FP32_GRAM_REMEZ_CHAINS`) match `THM-B1` equioscillation (`max_err_band <= eps_model`). However, `(64,4)`/`(100,5)` explode at `x = 1.001` when `certified_spectral_upper_bound` undershoots. |
| **`THM-B2` / `Q5.3(2)`** | `Wave3/Q5_ShiftedGramPolar.lean`; `THM-B2` | `halo-wt-ft-inkling`: [spectral_polar.py:453-497](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/optimizers/spectral_polar.py#L453-L497) | **EXACT** *(given valid `nu`)* | Implements 2-GEMM Gram-space polar with optimal midpoint centering `w0 = 0.5*(1 + w_max)/nu` (`rel_err = 2.20e-3`, `sv ∈ [0.9979, 1.0020]`). Vulnerable to `B5` undershoot when `use_spectral_pi=True`. |
| **`THM-B3` (Null-Space Polar)** | `THM-B3-polar-double-sided-nulling.md` | `halo-wt-ft-inkling`: [spectral_polar.py:499-592](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/optimizers/spectral_polar.py#L499-L592), [kernelforge_sdpg_bakeoff.py:4669-4977](file:///home/ubuntu/projects/halo-wt-ft-inkling/scripts/environments/preparation/kernelforge_sdpg_bakeoff.py#L4669-L4977) | **EXACT** | Compact-WY Householder (`solve_triangular`) + reduced-coordinate `Polar(U_perp^T G V_perp)` lift: random subspace `||U_k^T X|| = 9.25e-7`, `||X V_k|| = 1.07e-6`, `nulled_sv <= 3.41e-7`; canonical `tau==0` edge `0.00e+00` residual! |
| **`THM-B5` (Spectral Bracket)** | `THM-B5-certified-spectral-brackets.md` | `halo-wt-ft-inkling`: [spectral_polar.py:259-311](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/optimizers/spectral_polar.py#L259-L311) | **BUG** | **Not a certified upper bound!** Runs 12-step unreorthogonalized Lanczos (lower bound!) × `1.035`. Proven `96.6×` undershoot (`nu=1.035` vs `sigma_1=100.0`) → `Inf/NaN` blowup in default `sr_chain_rect` & `gram_polar_orthogonalize`; natural Walsh mode `1.05` also undershoots (`1.035`). |
| **`THM-D1` (Thm 5a & Monoid)** | `Wave2/P2_DivergenceMonoids.lean`; `THM-D1` | `halo-wt-ft-inkling`: [divergences.py:142-247](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/trainers/distillation/divergences.py#L142-L247), [distillation_divergences.py:220-520](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/kernels/distillation_divergences.py#L220-L520) | **BUG** *(CUDA path)* / **EXACT** *(CPU path & bwd)* | CPU fallback uses compensated `_phi_bregman(t) = expm1(t) - t` (`1e-4` rel err at `eps=1e-3`). CUDA Triton forward kernels omit compensation (`_jsd_fwd_kernel:486-489` naive `pt*(lt-mix)`, `_rkl_fwd_kernel:267` 1-pass `acc - log_zp + log_zq`), suffering **`78.5%`–`41,500×` error** near `p ≈ q` (`V=131072`) with negative values clamped to 0. Analytical backward kernels are exact. |
| **`THM-D3` (Softcap CE)** | `THM-D3`; `Wave3/Q4` | `halo-wt-inkling`: [softcap_linear_ce.py:23-45, 200-275](file:///home/ubuntu/projects/halo-wt-inkling/halo/kernels/softcap_linear_ce.py#L23-L45) | **EXACT** | Pre-cap `sech^2(u/s)` chain rule, 5th-order odd Taylor for small `tanh` (`2.27e-8` rel err at `u=1e-5`), `_triton_expm1(z - lse)` target gradient (`2.11e-8` at `-1e-7`). |
| **`THM-D3` (Meta Softcap CE)** | `THM-D3` | `halo-wt-meta`: [softcap_linear_ce.py:1-260](file:///home/ubuntu/projects/halo-wt-meta/halo/kernels/softcap_linear_ce.py#L1-L260) | **MINOR_DRIFT** | Uses `2*sigmoid(2u/s) - 1` (`7.29%` rel err at `u=1e-5`) and `exp(z-lse) - 1` (`19.21%` rel err at `-1e-7`). `mm_fp32` `out=` accumulation verified sound. |
| **`THM-H1` (Shared-Prefix LSE)** | `THM-H1-shared-prefix.md` | `halo-wt-ft-inkling`: [prefix_cache.py:413-655](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/trainers/distillation/prefix_cache.py#L413-L655) | **EXACT** | `MergeLSE` passes FP64 `gradcheck`, matches monolithic GQA+SWA+sinks to `6.66e-16` fwd / `3.55e-15` bwd, and safely handles `(-inf, -inf)`. |
| **`THM-H9` Prop 2 (Batch Probe)** | `THM-H9-halting-compaction.md` | `halo-wt-ft-inkling`: [zygote_verifier.py:3107-3170](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/environments/tasks/kernelforge/zygote_verifier.py#L3107-L3170) | **EXACT** | Enforces `probe_dtype=torch.float32` so BF16 RTN cannot mask `SPLIT_K` non-invariance. |
| **`THM-H10` (Keyed SR / M8-Fast)** | `THM-H10-keyed-sr.md`; `impl/h10_keyed_sr.py` | `origin/ft-inkling-kernelforge`: `merge_m8_fast.py:44-400` *(local WT stale at `819b62a9`)* | **EXACT** *(on `origin` `7c30f11e`)* / **MINOR_DRIFT** *(stale local WT)* | Exhaustive `2^16` Fair Cast bias `== 0.0` (exact!). `origin` `splitmix1` has **0-bit mismatch** across TP=2 row/col shards, row perms, and Vault `h10_keyed_sr.py`. Local stale checkout uses stateful `torch.randint` (`16.55%` row / `33.10%` col mismatch). Note: `halo/optimizers/stochastic_rounding.py` uses shard-local offsets (explicitly documented as non-reshard-invariant). |
| **`THM-G1` (Selective GC)** | `THM-G1-prefix-remat-dp.md` | `halo-wt-inkling`: [inkling2_selective_gc.py:85-165](file:///home/ubuntu/projects/halo-wt-inkling/halo/models/families/inkling2_selective_gc.py#L85-L165); `halo-wt-ft-inkling`: [selective_checkpointing.py:251-356](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/models/selective_checkpointing.py#L251-L356) | **EXACT** | `inkling2_selective_gc` matches Claim 1 & 4–5 two-phase `{R,X}` suffix peak (`K=19/24` tight to budget). `solve_unrolled_remat_dp` matches `2^12` brute-force exact 0-1 optimum with **`0.0` gap**. (3-choice `{R,Q,X}` quantized variant unused.) |
| **`THM-G2`/`G4` / `P1`** | `Wave2/P1_BinPacking.lean`; `THM-G2`, `THM-G4` | `halo-wt-hf`: [bfd_packer.py:471-576](file:///home/ubuntu/projects/halo-wt-hf/halo/data/pipeline/bfd_packer.py#L471-L576), [is_bfd_fifo.c:382-423](file:///home/ubuntu/projects/halo-wt-hf/halo/data/pipeline/is_bfd_fifo.c#L382-L423) | **UNSHIPPED** *(Succ64 BFD-FIFO shipped; `SUBMISSION.md` accurate)* | Live C99 packer uses Succ64 FIFO-per-residual (**200/200 bit-exact TRL 1.14.2 parity**, pure `i32/i64`, zero float rounding). Does NOT implement Interval-Sweep (`G2`) or Phase-Split (`G4`); diverges from Lean `P1` smallest-index placement on `G2-K1` and **65/200** random instances (0/200 bin-count diffs). |
| **`THM-G3` (Arena Ring)** | `Wave1/{Core,Statements}/G3.lean`; `THM-G3` | `halo-wt-gpt-oss`: [staging.py:104-189](file:///home/ubuntu/projects/halo-wt-gpt-oss/halo/trainers/grpo/sync/staging.py#L104-L189), [weight_push.py:450-817](file:///home/ubuntu/projects/halo-wt-gpt-oss/halo/trainers/grpo/sync/weight_push.py#L450-L817) | **UNSHIPPED** *(fixed `k=2` ring shipped; `SUBMISSION.md` accurate)* | `PackedChunkStager` hardcodes `k=2` slots (`_next_slot ^= 1`). Variable `k ≥ 3` ring, chunk DP, and optimal quiescence barrier `t_q*` are unshipped (Lean `G3_Claim5` proves `k=2` can be strictly suboptimal vs `k=3`). |
| **`THM-A1`/`A8` (SSD/Ozaki)** | `Wave1/A1.lean`; `THM-A1`, `THM-A8` | `halo-wt-nemotron`: [triton_mamba2_ssd.py:118-165, 880-1070](file:///home/ubuntu/projects/halo-wt-nemotron/halo/kernels/triton_mamba2_ssd.py#L118-L165) | **BUG** *(K6 NaN select)* / **EXACT** *(prescale + Ozaki + TwoSum)* | `_prescale_split_rows` exact across `2^-149..2^127` (`2.64e-6` 2-slice error), TwoSum `_ds_add` & `L*(G*Z)` order exact. **Missing `tl.where(ml_J, ..., 0.0)` select guards** at K6a lines `906, 924` & K6c lines `1052, 1063` (violating `THM-A8` item 7; `0.0 * inf -> NaN`) + `tri_J` lines `883, 886, 1046`. |
| **`THM-A3` (ShortConv)** | `THM-A3`; `impl/a3_short_conv.py` | `halo-wt-inkling`: [short_conv.py:1-250](file:///home/ubuntu/projects/halo-wt-inkling/halo/kernels/short_conv.py#L1-L250) | **EXACT** | Segment-aware `tl.where(seg_mask, w_k * x_k, 0.0)` select guard prevents cross-segment NaN leakage. |
| **`THM-A9`/`A11`/`A12`** | `THM-A9`, `THM-A11`, `THM-A12` | `halo-wt-nemotron` | **UNSHIPPED** | Fused conv+scan (`A9`), variable segment-aligned chunks (`A11`), grouped short-segment packing (`A12`), and `THM-A1 §8.6 Prop B` (2-product $u^{3/2}$) are not shipped. |
| **`THM-C*`/`H*`/`I*` (Meta)** | Vault `THM-C*`, `H*`, `I*` | `halo-wt-meta` | **UNSHIPPED** | Ships only `softcap_linear_ce.py`, Liger MuseGlimmer wiring, and Rayon tokenization. |
| **`EAFT` Gating** | `SUBMISSION.md` / `RESEARCH_NOTES.md` | `origin/ft-inkling-kernelforge`: `train_sparse_expert_lora.py:291-304` *(absent in local WT)* | **MINOR_DRIFT** *(on `origin`)* / **UNSHIPPED** *(local WT)* | Shipped on `origin` as `(H / clamp(mean(H), 0.1)).clamp(0.15, 1.5)` with 16-token EOS tail clamp `>= 1.0` and mean-1 normalization — slightly refined vs `max(0.1, H/H_max)` shorthand in notes. |
| **`LoopCD-Hidden`** | Empirical exit extrapolation (`THM-F1/F6` family) | `halo-wt-ft-inkling`: [fast_inkling2_decode.py:514-586](file:///home/ubuntu/projects/halo-wt-ft-inkling/scripts/environments/inference/fast_inkling2_decode.py#L514-L586) | **EXACT** *(empirical heuristic)* | Clean FP32 linear extrapolation `h_final + alpha * (h_final - h_pass0)`; no formal `THM-` claim overstated. |
| **Top-K Sigmoid Router** | Analytical Jacobian | `halo-wt-ft-inkling`: [inkling2_topk_router.py:63-217](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/kernels/inkling2_topk_router.py#L63-L217) | **EXACT** | Analytical backward `(scale * g - dot_gy) / wsum * s * (1 - s)` matches FP64 autograd to **`1.11e-16`**. |
| **Orthogonal LoRA Soup** | Reduced QR + truncated SVD | `halo-wt-ft-inkling`: [r3_sspo_switcher.py:400-491](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/environments/tasks/kernelforge/r3_sspo_switcher.py#L400-L491) | **EXACT** | Matches dense rank-$r$ truncated SVD of `B0 A0 + w_a ΔW_a + w_b ΔW_b` to **`7.80e-7`** relative Frobenius error. |

---

## Section 1: Pillar 1 — Live `THM-E9` Zero-Curl Audit (`halo-wt-ft-inkling`)

### 1.1 Exact Formula & Lean Parity
Live [v7_reward.py:268-332](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/environments/tasks/kernelforge/v7_reward.py#L268-L332) (`compute_thm_e9_length_advantages`) implements the dual-channel $(R, S)$ Theorem LP advantage estimator for the scalar potential
$$U(\theta) = J_R(\theta) - \beta_{\text{eff}}\bigl(\ell_0 + \ell_1 J_S(\theta)\bigr)\,\mathbb{E}_\theta[\tilde{L}]$$
via the exact leave-one-out formula
$$A_g = (R_g - \bar{R}_{-g}) - \beta_{\text{eff}}\ell_1 \bar{L}_{-g}(S_g - \bar{S}_{-g}) - \beta_{\text{eff}}(\ell_0 + \ell_1 \bar{S}_{-g})(L_g - \bar{L}_{-g}),$$
with monotonicity-preserving cap $\beta_{\text{eff}} = \min\!\left(\beta,\;\frac{\gamma_{\text{guard}}}{\ell_1 \cdot \max(\text{max\_norm\_length}, \epsilon)}\right)$. When $R_g = S_g$, this algebraically reduces bit-for-bit to Lean's `HaloUnified/Wave1/Core/E9.lean` (`e9Adv`).

### 1.2 Independent Curl-Test Results (`test_e9_live_curl.py`)
Enumerating all $3^G$ discrete trajectories on Lean's `softmax3` policy family ($\theta \in \mathbb{R}^2$, exact expectations + analytic Jacobian $\partial_i F_j - \partial_j F_i$ and 4th-order finite-difference curl at $h=10^{-4}$):

| Test Case / Live Estimator | `G` | `err_vs_lean` | `err_vs_gradU` | Analytic Curl `\|∂₀F₁ − ∂₁F₀\|` | 4th-Order FD Curl | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **`v7_reward` Lean `softmax3` witness** ($\theta=(0,0)$) | 2 | **`0.0`** | `2.78e-17` | **`4.86e-17`** | `1.73e-11` | **EXACT** |
| **`v7_reward` Lean `softmax3` witness** ($\theta=(0,0)$) | 3 | **`0.0`** | `5.55e-17` | **`5.55e-17`** | `9.37e-11` | **EXACT** |
| **`v7_reward` Lean `softmax3` witness** ($\theta=(0,0)$) | 4 | **`0.0`** | `1.94e-16` | **`1.39e-17`** | `1.63e-10` | **EXACT** |
| **`v7_reward` Lean witness** ($\theta=(0.7,-0.4), (-1.2,0.9)$) | 2–4 | **`0.0`** | `<= 1.11e-16` | **`<= 1.99e-17`** | `<= 3.59e-11` | **EXACT** |
| **Naive dropped chain-rule control** ($\theta=(0,0)$) | 2–4 | — | nonzero | **`6.17e-04`** | `6.17e-04` | Non-conservative (matches Lean witness!) |
| **`v7_reward` 7 graded & edge cases** *(mixed KernelForge, all-fail, all-pass, constant rewards, length ties, huge $\beta$ guard, neg lengths)* | 2–3 | — | `<= 1.67e-16` | **`<= 1.39e-16`** | `<= 1.97e-10` | **EXACT** (`G=0 -> ([],[])`, `G=1 -> ([0.0],[0])`) |
| **`environment.py::loo_group_advantages(normalize_std=False)`** *(clean binary)* | 2–3 | — | `5.55e-17` | `6.94e-17` | — | Exact on dyadic rewards; **drifts on graded floats** (`curl = 1.86e-8` at `G=4` due to `round(..., 6)`) |
| **`environment.py::loo_group_advantages(normalize_std=True)`** | 2 / 3 | — | `0.0218 / 0.0314` | **`0.0987 / 0.0863`** | — | Non-conservative (disabled by default!) |
| **`r3_sspo_switcher.py::compute_loo_advantages`** *(BUG!)* | 2 / 3 | — | **`0.2115 / 0.1474`** | **`0.0493 / 0.0575`** | — | **BUG:** claims exact `THM-E2` LOO, divides by sample-inclusive `std + eps`, collapses `G=2` to `±1.0` |
| **Live SDPG positive-gated `eff_adv > 0` (`bakeoff:3854-3920`)** | 2 / 3 | — | `0.2318 / 0.2500` | **`0.00069 / 0.00841`** | — | By design (winner-only distillation filter, not signed REINFORCE) |

### 1.3 Three Subtle Edge Drifts Caught in `v7_reward.py:268-332`
1. **Total-minus-self subtraction vs Vault `THM-E9` Cor 6 inside-outside exclusive prefix/suffix sums:** Computing `(r_sum - r_g) / denom` leaks `r_0` into $\bar{R}_{-0}$ under large dynamic range: for `r = [1e16, 0.1, 0.2, 0.3]`, `rbar_0` evaluates to **`0.0`** instead of **`0.2`** (`abs_error = 0.2`, `tau_0` leaked). Benign at KernelForge reward scale `[-1, 5]`, but violates strict floating-point independence from $\tau_g$.
2. **Caller-dependent `lengths` clamping:** `compute_thm_e9_length_advantages` clamps `lengths` below at `0.0` (`max(0.0, l)`), **not** above at `max_norm_length`. Passing `rewards=[1.0, 0.0], lengths=[5.0, 5.0]` with `max_norm_length=1.0, beta=0.5, l1=1.0` produces `solve_coupling = 2.5 > 1.0`, flipping advantages to **`[-1.5, +1.5]`** (winner gets negative advantage, violating `THM-E9` Cor 3 monotonicity!). Verified safe at live callers ([kernelforge_sdpg_bakeoff.py:984, 3628](file:///home/ubuntu/projects/halo-wt-ft-inkling/scripts/environments/preparation/kernelforge_sdpg_bakeoff.py#L984)), which clamp lengths to `2.0` and pass `max_norm_length=2.0`.
3. **`bool(f)` conversion on `solved_flags`:** Line 295 maps `1.0 if bool(f) else 0.0`, silently treating negative floats (`-0.25`) as `1.0` (`True`). Live callers pass explicit booleans, so this is only a defensive API hazard.

---

## Section 2: Pillar 2 — Worktree-by-Worktree Math Bridge Audit

### 2.1 `halo-wt-ft-inkling` (`ft-inkling`)

#### A. `THM-B1` / `B2` / `B3` / `B5` (`halo/optimizers/spectral_polar.py`, `muon.py`, `kernelforge_sdpg_bakeoff.py`)
- **`THM-B5` BUG (`certified_spectral_upper_bound`, [spectral_polar.py:259-311](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/optimizers/spectral_polar.py#L259-L311)):**
  - Uses deterministic `v0 = sqrt(diag(gram)) + 1e-4 * cos(idx * 1.6180339887 + 0.5) * sqrt(tr/m)` and 12-step unreorthogonalized Lanczos, returning `min(fro_ub, sqrt(max_ritz) * 1.035)`.
  - **Smoking-gun proof (`test_cross_worktree_bridge.py` Test B):** In $m = 1024$, rows `(322, 854)` have `|tie_break[322] - tie_break[854]| = 3.35e-10`, below FP32 ULP of `sqrt(diag)` for a $2\times 2$ anti-symmetric block `[[a, -a], [-a, a]]` (`a = 50`, true $\sigma_1 = 100.0$). Hence `|v0[322] - v0[854]| == 0.0` bit-exactly; `v0` stays strictly orthogonal to the top singular vector `(e_322 - e_854)/sqrt(2)`. `certified_spectral_upper_bound` returns **`nu = 1.035000` (`ratio = 0.01035`)**, and calling **default-argument** `sr_chain_rect(G)` or `gram_polar_orthogonalize(G)` (`use_spectral_pi=True`) produces **`Inf`/`NaN` (`finite=False, max|X|=inf`)**.
  - Even on a non-adversarial natural Walsh-Hadamard matrix (`m=256, k=157, s_top=1.05`, dense bulk `[0.05, 1.0]`), `certified_spectral_upper_bound` returns **`1.034999 < 1.050000`**.
  - **Why this matters (`THM-B1` kill `B1-K3`):** Auditing all 11 chains in `FP32_GRAM_REMEZ_CHAINS` shows that `(64, 4)` and `(100, 5)` explode past `|p(x)| > 10` at **`x = 1.001`** (just `0.1%` above `1.0`!). Replacing the Lanczos heuristic with `THM-B5`'s true Collatz–Wielandt / Schatten-power upper bound closes this vulnerability completely.
- **`THM-B1` / `P4` & `THM-B2` / `Q5.3(2)`:** Every entry of `SR_187_REMEZ_CHAINS` and `FP32_GRAM_REMEZ_CHAINS` matches its documented centered-basis minimax accuracy (`max_err_band <= eps_model`). `gram_polar_orthogonalize` implements `Q5.3(2)`'s exact midpoint centering `w0 = 0.5 * (1 + w_max) / nu` (`rel_err = 2.20e-3`, `sv ∈ [0.9979, 1.0020]` on well-conditioned `128x64`).
- **`THM-B3` (`compact_wy_householder`, `nulled_polar_subspace`, SST `sst_protect_rank=16`):** **EXACT.** Verified against FP64 SVD ground truth `U_perp Polar(U_perp^T G V_perp) V_perp^T`:
  - Random $96\times 80$, $k=16$: `||U_k^T X|| = 9.25e-7`, `||X V_k|| = 1.07e-6`, `nulled_sv_max = 3.41e-7`, `active_sv ∈ [0.9917, 1.0067]`, `rel_err = 3.05e-3`.
  - Canonical basis `I[:, :k]` (`tau_i == 0` edge case): `||X[:k, :]|| = 0.00e+00`, `||X[:, :k]|| = 0.00e+00`, `rel_err = 2.71e-3`.

#### B. `THM-D1` Thm 5a CUDA-vs-CPU Cancellation Drift (`divergences.py` vs `distillation_divergences.py`)
On CPU, [divergences.py:142-247](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/trainers/distillation/divergences.py#L142-L247) uses `THM-D1` Thm 5a's non-negative compensated Bregman generator `_phi_bregman(t) = expm1(t) - t`. On CUDA, lines `156-181` dispatch to [distillation_divergences.py](file:///home/ubuntu/projects/halo-wt-ft-inkling/halo/kernels/distillation_divergences.py), where `_jsd_fwd_kernel:486-489` evaluates uncompensated `pt*(lt - mix) + ps*(ls - mix)` and `_rkl_fwd_kernel:267` evaluates uncompensated 1-pass `acc - log_zp + log_zq` (clamped via `.clamp_min(0.0)` instead of `THM-D1` §6 pilot monoid `T^c`). Measured at Inkling-2-Mini vocabulary size `V = 131,072` (`B = 8`, FP32 vs FP64 ground truth):

| Perturbation `eps` (`s = t + eps·N(0,1)`) | True JSD | CPU `_phi_bregman` JSD Rel Err | CUDA `_jsd_fwd_kernel` Rel Err (Neg Rows) | True RKL | CPU `_phi_bregman` RKL Rel Err | CUDA `_rkl_fwd_kernel` Rel Err (Neg Rows) |
|---:|---:|---:|---:|---:|---:|---:|
| `1e-2` | `1.27e-05` | `7.84e-06` | **`6.76e-03`** *(862× worse)* (0/8) | `5.07e-05` | `1.02e-05` | **`4.07e-02`** *(4,000× worse)* (0/8) |
| `1e-3` | `1.20e-07` | `1.12e-04` | **`7.85e-01`** *(78.5%!)* (0/8) | `4.81e-07` | `1.18e-04` | **`1.00e+00`** *(100%!)* (**1/8 neg**) |
| `1e-4` | `1.21e-09` | `1.23e-03` | **`1.10e+02`** *(11,000%!)* (**1/8 neg**) | `4.85e-09` | `1.16e-03` | **`3.82e+02`** *(38,200%!)* (**2/8 neg**) |
| `1e-5` | `1.21e-11` | `1.76e-02` | **`5.61e+03`** *(561,000%!)* (0/8) | `4.86e-11` | `1.13e-02` | **`4.15e+04`** *(4.15M%!)* (0/8) |

*(Note: The analytical backward kernels `_rkl_bwd_kernel`, `_fkl_bwd_kernel`, `_jsd_bwd_kernel` compute `p_s - p_t` directly without log-entropy cancellation, so training gradients remain well-behaved, while reported CUDA loss telemetry / KL penalties near convergence are severely corrupted!)*

#### C. `THM-H10` / `M8-Fast`, `EAFT`, `THM-H1`, `THM-H9`, `THM-G1`, `LoopCD-Hidden`, Top-K Router
- **`THM-H10` (`merge_m8_fast.py`):**
  - Exhaustive check over all $2^{16} = 65{,}536$ noise integers on 9 critical FP32 values (normals, binade boundary, subnormals `2^-149`, `±0.0`, `max_bf16`): **`max |E[SR(x)] - x| == 0.0` (exact!)** and `-0.0` sign bit preserved (`0x8000`).
  - **Local stale checkout (`819b62a9`):** Uses stateful `torch.randint` → fails TP=2 sharding invariance with **`16.55%` row-shard** and **`33.10%` col-shard** BF16 bit mismatches!
  - **`origin/ft-inkling-kernelforge` (commit `7c30f11e`):** Upgrades to pure-PyTorch `THM-H10 splitmix1` (`sr_backend = "h10_splitmix1"`), achieving **`0`-bit mismatch** across TP=2 row shards, TP=2 col shards, row permutations, canonical HF vs ThinkingMachines key names, AND **`0`-bit mismatch against Vault `claude-math-vault/snapshot/impl/h10_keyed_sr.py`**!
- **`EAFT` (`origin/ft-inkling-kernelforge:scripts/environments/preparation/train_sparse_expert_lora.py:291-304`):** Absent in local stale WT; shipped on `origin` (commit `2b45e3f5`) as `compute_eaft_weights(ref_entropy)` = mean-normalized `(H / clamp(mean(H), 0.1)).clamp(0.15, 1.5)` with `protect_tail_tokens=16` clamped `>= 1.0`. Clean practical refinement of the `max(0.1, H/H_max)` shorthand.
- **`THM-H1` (`prefix_cache.py:447-655`):** `MergeLSE` passes FP64 `gradcheck`, matches monolithic GQA+SWA+sinks to **`6.66e-16` fwd / `3.55e-15` bwd**, and safely guards `(-inf, -inf)`.
- **`THM-G1` (`selective_checkpointing.py:251-356`):** `solve_unrolled_remat_dp` matches exact `2^12` brute-force optimum with **`0.0` cost gap** and exact feasibility.
- **`THM-H9 Prop 2` (`zygote_verifier.py:3107-3170`):** Faithfully forces `probe_dtype=torch.float32` on batch-invariance probes.
- **`inkling2_topk_router.py:63-217`:** Analytical backward matches FP64 autograd to **`1.11e-16`**.
- **`LoopCD-Hidden` (`fast_inkling2_decode.py:514-586`):** Clean FP32 exit extrapolation `h_final + alpha * (h_final - h_pass0)`.

---

### 2.2 `halo-wt-hf` (`opt-hf`, `12.93×`) — `THM-G2`/`G4` vs `bfd_packer.py` / `is_bfd_fifo.c`
- **Architecture:** Despite the filename [is_bfd_fifo.c](file:///home/ubuntu/projects/halo-wt-hf/halo/data/pipeline/is_bfd_fifo.c) and unused struct fields `T_records`/`D_distinct`, lines `382-423` implement per-item **Greedy BFD with a 64-ary hierarchical successor bitmap (`Succ64`) and FIFO per residual bucket** — NOT `THM-G2` Interval-Sweep or `THM-G4` Phase-Split (`UNSHIPPED`; `SUBMISSION.md` accurately describes it as BFD-FIFO / TRL parity without claiming `THM-G2/G4`).
- **Numerical Verification (`test_cross_worktree_bridge.py` Test A):**
  - Native C99 `is_bfd_fifo.c` compiled cleanly and passed **200/200 (100% bit-exact)** parity against TRL 1.14.2 `_pack_bfd` across edge capacities `C ∈ {1, 2, 3, 20, 63, 64, 65, 127, 128, 129, 256, 4096, 8192}`.
  - Pure `int32`/`int64` arithmetic → **zero `1-8-7` float/rounding issues**.
  - **Exact tie-break divergence vs Lean `P1_BinPacking` (`G2-K1`):** On `C = 20, w = [11, 10, 6, 5, 4, 2, 1]`, live C99 / TRL FIFO outputs `[[0, 2, 5], [1, 3, 4, 6]]` (weight `1` → Bin 1), while Lean `P1_BinPacking` (`refRun`/`isRunAll`/`psRunAll`, smallest-index tie-breaking) outputs `[[0, 2, 5, 6], [1, 3, 4]]` (weight `1` → Bin 0). Across the 200 random fuzz instances, FIFO diverges from Lean `P1` placement on **65/200 (32.5%)** instances with **0/200** bin-count differences (residual multiset invariance).

---

### 2.3 `halo-wt-inkling` (`opt-inkling`, `1.786×`) — `THM-D3`, `THM-G1`, `THM-A3`
- **`THM-G1` ([inkling2_selective_gc.py:85-165](file:///home/ubuntu/projects/halo-wt-inkling/halo/models/families/inkling2_selective_gc.py#L85-L165)):** **EXACT** realization of `THM-G1` Claim 1 & Claim 4–5 (`{R, X}` suffix optimality under two-phase peak `max(eff_step1_peak, eff_head_peak + sum(saved[N-K:N]) + saved[N-1])`). Verified tight optimality (`K=19/24`, `peak(19) <= budget < peak(20)`). (Note: `halo-wt-ft-inkling` adds a conservative `max(opt_state_growth, 4 * trainable_bytes)` improvement on line 302.)
- **`THM-D3` ([softcap_linear_ce.py:23-45, 200-275](file:///home/ubuntu/projects/halo-wt-inkling/halo/kernels/softcap_linear_ce.py#L23-L45)):** **EXACT.** Uses pre-cap `sech^2(u/softcap)`, 5th-order odd Taylor for small `tanh` (`2.27e-8` rel err at `u=1e-5`), and `_triton_expm1(z - lse)` (`2.11e-8` rel err at `-1e-7`), plus SM120 SMEM guards and `M_chunk` OOB clamp (`dd8692dd`, `94db6fbc`). *(Note: `distillation_divergences.py` lives only in `halo-wt-ft-inkling`, not `halo-wt-inkling`.)*
- **`THM-A3` ([short_conv.py](file:///home/ubuntu/projects/halo-wt-inkling/halo/kernels/short_conv.py)):** **EXACT** `tl.where(seg_mask, w_k * x_k, 0.0)` select guard isolating cross-segment NaNs.

---

### 2.4 `halo-wt-gpt-oss` (`opt-gpt-oss`) — `THM-G3`
- [staging.py:104-189](file:///home/ubuntu/projects/halo-wt-gpt-oss/halo/trainers/grpo/sync/staging.py#L104-L189) (`PackedChunkStager`) hardcodes a fixed **`k = 2`-slot ring** (`self._slots = [None, None]`, `self._next_slot ^= 1`) with lone-tensor zero-copy bypass and per-slot reader CUDA events.
- **`THM-G3` / Lean `Wave1/G3` is `UNSHIPPED`** (`SUBMISSION.md` does not claim `THM-G3`): neither the variable `k ≥ 3` ring buffer, nor chunk-partition DP, nor optimal quiescence barrier `t_q*` is implemented. Per Lean `G3_Claim5_DoubleBufferingRefutation_Spec`, fixed `k=2` can be strictly suboptimal when transfer latency exceeds single-stage pack/consume slack.

---

### 2.5 `halo-wt-nemotron` (`opt-nemotron`) — `THM-A1`/`A8`/`A9`/`A11`
- **Strong Faithful Core ([triton_mamba2_ssd.py](file:///home/ubuntu/projects/halo-wt-nemotron/halo/kernels/triton_mamba2_ssd.py)):**
  - `THM-A1` Thm 2 rectangle `dA` + `L * (G * Z)` Hadamard ordering, Thm 3c/e 2-slice/3-GEMM BF16 Ozaki (`_mm`, lines 135–165), Thm 4b TwoSum `_ds_add` (lines 100–108), and `THM-A8` K1–K6 decomposition are faithfully realized.
  - **`_prescale_split_rows` (`lines 118-132`) Verified Exact:** Across all exponents `2^-149..2^127` + exact zero rows, every non-zero row lands in `[2^39, 2^40)` with `all_finite=True`, zero subnormal flush, and **2-slice max row relative error `2.64e-6`** vs `1.73e-3` for 1-slice BF16 (654× sharper!).
- **`BUG` / Missing `THM-A8` Item (7) NaN-Isolation Select Guards:**
  - [triton_mamba2_ssd.py:906](file:///home/ubuntu/projects/halo-wt-nemotron/halo/kernels/triton_mamba2_ssd.py#L906) (`_k6a`): `gX_tilde_J += le_J[:, None] * BL_J` (missing `tl.where(ml_J[:, None], ..., 0.0)`)
  - [triton_mamba2_ssd.py:924](file:///home/ubuntu/projects/halo-wt-nemotron/halo/kernels/triton_mamba2_ssd.py#L924) (`_k6a`): `wL_J = le_J * wL_sum` — directly violates `THM-A8` item (7) (*"The K6 row term `w_L` is a select"*). Verified in Test E: when an invalid boundary yields `0.0 * inf` or `inf * 0.0`, bare `le_J * wL_sum` produces **`[nan, 2.0, nan]`**, while `tl.where(ml_J, le_J * wL_sum, 0.0)` isolates **`[0.0, 2.0, 0.0]`**.
  - [triton_mamba2_ssd.py:1052, 1063](file:///home/ubuntu/projects/halo-wt-nemotron/halo/kernels/triton_mamba2_ssd.py#L1052-L1063) (`_k6c`): `B_bar_J0/J1 += le_J[:, None] * XL_0/1` (missing `tl.where(ml_J[:, None], ..., 0.0)`), plus lines `883, 886, 1046` (`L_J * (G_J * Z_J)`, `L_J * G_J`, `L_J * Z_J` without `tl.where(tri_J, ...)`).
- **`THM-A9`, `THM-A11`, `THM-A12`, `THM-A1 §8.6 Prop B`:** All **`UNSHIPPED`** (deliberately; fixed chunk size + standard 2-slice Ozaki shipped).

---

### 2.6 `halo-wt-meta` (`opt-meta`) — `THM-C*`/`H*`/`I*` & `softcap_linear_ce.py`
- Ships **NO** `THM-C*`, `THM-H*`, or `THM-I*` kernels (`UNSHIPPED`).
- [halo-wt-meta/halo/kernels/softcap_linear_ce.py](file:///home/ubuntu/projects/halo-wt-meta/halo/kernels/softcap_linear_ce.py) has **`MINOR_DRIFT`** relative to `halo-wt-inkling`'s hardened version:
  - Small logit `u = 1e-5` (`softcap=30`): `2*sigmoid(2u/s) - 1` yields **`7.29%` relative error (`7.29e-2`)** vs `halo-wt-inkling`'s odd Taylor **`2.27e-8`** (`3.2M×` worse).
  - Confident target `z - lse = -1e-7`: `exp(z - lse) - 1` yields **`19.21%` relative error (`1.92e-1`)** vs `halo-wt-inkling`'s `expm1(z - lse)` **`2.11e-8`** (`9.1M×` worse).
  - `fp32_matmul.py` (`mm_fp32(..., out=grad_w_fp32)`) uses `torch.addmm`/`.add_` correctly with no chunk overwrite bug.

---

## Section 3: Pillar 3 — `07_mechanistic_physics` Bridge to Formal Math Library

Inspecting `/home/ubuntu/halo-scratch/ft_inkling_evidence_bundle/07_mechanistic_physics/` (`wave17_sigreg_pion_denoising`, `theseus2_research`) reveals **four direct mechanistic bridges** between live 26.4B `Inkling-2-Mini` weight-space physics and the Lean/Vault theorem library:

1. **BF16 Implicit Denoising & Looped `down_proj` Phase Transition ↔ `THM-H10` & `Q1_QuantizedTieFlip` (`wave17a_p1_denoising_and_gauge.json`):**
   - **Empirical Finding:** Naive BF16 RTN merge (`v75_rtn`) collapses Ring 2 v3 correctness `85.0% → 78.3%` (`-6.7 pts`) because looped `message_gate_down` (`down_proj`) has ultra-small `||ΔW|| <= 0.015`, causing **`91.21%` BF16 stuck-zero absorption** (`bf16_zero_move_frac = 0.9121`, `delta_quant_rel_l2 = 0.9231`) — literally falling inside BF16 RTN's `[-0.5 ULP, +0.5 ULP]` zero-move Voronoi cell! Meanwhile, on larger-scale `self_attn` (`38.15%` stuck-zero, `rel_l2 = 0.1364`), keeping `down_proj` in FP32 while applying **M8-Fast SR (`THM-H10`)** lifts `v75_soup` to `corr=88.3%, fast@1.0=70.0%, fast@1.5=23.3%, ΔNLL=-0.0227` (`s43`; 3-seed mean `ΔNLL = -0.0183 ± 0.0057`, `top1 = 91.35%`)!
   - **Gauge-Sensitivity & `Q1_QuantizedTieFlip` Link:** Pure FP32-exact LoRA gauge rotation `(B, A) -> (B R, R^-1 A)` (`M8_svd_gauge_bf16`, `0.0%` FP32 delta!) before BF16 quantization jumps `v75_soup` to `fast@1.0=71.7%, fast@1.2=50.0%, geo=1.207×, ΔNLL=-0.0098`! Why? Because `Q1_QuantizedTieFlip` proves BF16 RTN is discontinuous across half-ULP boundaries (verified in Test D: at `w = 387/256`, a single FP32 ULP `-2^-23` flips BF16 by a full `2^-7`, **`65,536×` amplification**; in real arithmetic `-2^-24` gives `2^17 = 131,072×`), whereas `THM-H10` Fair Cast SR linearizes the quantizer in expectation (`E[SR(x)] == x` to `0.0` exact bias) and removes sharding/order non-determinism.
2. **Orthogonal LoRA Soup (`cos = -0.003746`) ↔ `THM-B3` Subspace Geometry (`r3_sspo_switcher.py:400-491`):**
   - `V7.5-RL` and `V7.5-SDPO` task vectors are nearly orthogonal (`cos = -0.003746`), so `merge_lora_orthogonal_soup`'s exact reduced-QR + rank-16 SVD projection preserves **`99.9928%` Frobenius energy** (`rel_err = 7.2e-5` on live 26.4B weights; verified `7.80e-7` vs dense truncated SVD in Test F).
   - **Looped-Core Phase Transition (`||ΔW|| <= 0.015`) & K-FAC General-Text Null-Space (`70.5–81.5%` energy nulled in `theseus2_research`):** Both empirically motivate `THM-B3` (double-sided null-space polar updates `Polar(U_perp^T G V_perp)` with `sst_protect_rank=16` in `kernelforge_sdpg_bakeoff.py:4669-4977`) to prevent looped-core spectral drift and general-capability forgetting.
3. **Wave 17B SIGReg + HighPass PION (`wave17b_26b_sigreg_pion_rlvr.json`) ↔ `THM-B1`/`B2` Spectral Conditioning:**
   - `Arm2_UniformMuon_SIGReg` collapses `RankMe` (`139.1 → 31.8`, `hard_rank 31.2 → 5.9`) yet wins Ring 2 v4 (`corr=85.0%, fast@1.0=65.0%, fast@1.2=50.0%, geo=1.206×`) with a `+6.7 pt` M8-Fast merge gain over unmerged.
   - `Arm3_HighPassPion_SIGReg` (damping bottom 35% LoRA singular values, `7.48%` tail energy) rescues `RankMe` (`141.4`, `+109.5` vs Arm2) and edges GSM8K (`92%` vs `90%`), **but degrades Ring 2 v4 execution (`corr=73.3%, fast@1.0=51.7%, geo=1.150×`)** — corroborating Wave 17A's finding that aggressive SVHT truncation hurts looped `Inkling-2-Mini` (`corr=73.3%`) even though it improves non-looped `Qwen2.5-Coder-1.5B` (`ΔNLL = -0.0646`). This empirically validates keeping `THM-B1`/`B2` polar conditioning full-rank in the active orthogonal complement (`THM-B3`) rather than hard-truncating LoRA spectral tails on looped cores.
4. **Theseus 2.0 Self-Speculative Decoding (`theseus2_research`) ↔ `Q1_QuantizedTieFlip` (48-Layer BF16 MoE Parity):**
   - `Theseus-1P Var A` (`21.9 MiB` Ridge + UCKA + D-MNN + KL bridge, `0` frozen base grads) achieves **`1.494×` real H200 lossless speedup** across 8/8 `Strat-20` prompts (`8.79` vs `5.89 tok/s`, peaking `1.81×`) and **`1.325×`** on 4/4 OOD `eval_math` (and `2.45×` peak with `Var B Quiet-15 SWA`).
   - Crucially, the greedy parity diagnostic (`theseus_1p_spec_summary.md` §3B) confirms **100% bit-exact parity in FP32 CPU (`16/16`)**, while in live BF16 H200 across 48 looped layers × `top_k=8/128` MoE routing (`384` gate decisions/token), a 1-ULP `M=1` GEMV vs `M=6` GEMM difference flips the 8th/9th expert tie (`spec_tok` actually matched `use_cache=False` ground truth on 2/3 divergences!) — a real-world macroscopic manifestation of `Q1_QuantizedTieFlip`'s finite-precision boundary sensitivity!

---

## Section 4: Reproduction Commands

```bash
# 1. THM-E9 Zero-Curl, Lean Parity, and Live Variant Audit
PYTHONDONTWRITEBYTECODE=1 /home/ubuntu/halo-cpu-venv/bin/python3 \
  /home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/halo_bridge/test_e9_live_curl.py

# 2. Cross-Worktree Bridge Verification (Tests A–F across all worktrees)
PYTHONDONTWRITEBYTECODE=1 /home/ubuntu/halo-cpu-venv/bin/python3 \
  /home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/halo_bridge/test_cross_worktree_bridge.py
```
