# PR 01 — `huggingface/trl`: Clarify `mask_truncated_completions` + `get_soft_overlong_punishment` Interaction

- **Target repository:** `https://github.com/huggingface/trl`
- **Base commit (`HEAD`):** `0ddb8f9d162c18faf0ac8de3960bccd916e7c758`
- **Patch file:** [`patches/trl_overlong_masking.patch`](patches/trl_overlong_masking.patch)
- **Proposed PR Title:** `docs(grpo): clarify mask_truncated_completions bias and warn when combined with soft overlong punishment`

---

## PR Description (Ready to Paste)

### Summary

This backwards-compatible PR updates the DAPO and 80/20 Rule recipes in `docs/source/paper_index.md`, clarifies the `mask_truncated_completions` documentation in `GRPOConfig` and `get_soft_overlong_punishment`, and adds a non-breaking `UserWarning` in `GRPOTrainer.__init__` when `mask_truncated_completions=True` is combined with `get_soft_overlong_punishment`.

No default training behavior is changed.

### Motivation

Currently, both the DAPO and 80/20 Rule recipes in `docs/source/paper_index.md` enable `mask_truncated_completions=True` together with `get_soft_overlong_punishment(...)` (the DAPO snippet also omits the `get_soft_overlong_punishment` import).

As also noted in `verl`'s DAPO documentation (`verl/docs/algo/dapo.md`), overlong filtering and soft overlong punishment are intended as alternatives rather than simultaneous settings:

1. **Mechanism:** In `GRPOTrainer`, `mask_truncated_completions=True` zeroes `completion_mask` for truncated rollouts (removing their policy gradient), while their rewards—including any `-c` penalty from `get_soft_overlong_punishment`—still enter `mean_grouped_rewards` and `std_rewards`.
2. **Formal analysis (`c = 0` alone vs `+ SOP`):** Under zero-sum group advantages $J a_1 + (1 - J) a_0 = 0$, `mask_truncated_completions=True` alone (`c = 0`) already shifts the expected policy-gradient direction from $Q \nabla J$ to $Q J \nabla(\log J + P_{\text{trunc}})$ (machine-checked in Lean 4: [`ComparatorChallenges.OverlongMasking`](https://github.com/abaybektursun/formalrl-audit/blob/main/lean/ComparatorChallenges/OverlongMasking/Challenge.lean), pairing exact potential identities with the unmasked $\rho = 0$ restoration and `DROP` identity). This matches both Tier-2 `F3` (`A2` `KEEP` only: `0.78%` Pass@1, `81.25%` truncation) and `G2-S1 s43` (`A2` `KEEP` only: `31.25%` Pass@1 vs `44.53%` unmasked). Adding `-c` soft-overlong penalties to truncated rollouts lowers the group mean further while zeroing those rollouts' own gradients, amplifying surviving-mass drift and KL/length collapse further.
3. **Finite-$G$ soft-penalty amplification (scoped model):** Scoped to `scale_rewards="none"` (mean-centered advantages without standard-deviation division) and a hard truncation cutoff $L_{\text{cache}} = 0$ (three classes: success $p_s$ with reward $1$, failure $p_f$ with reward $0$, truncated $p_{\text{tr}}$ with penalty $-c$, $c \ge 0$), [`ComparatorChallenges.OverlongSoftAmplification`](https://github.com/abaybektursun/formalrl-audit/blob/main/lean/ComparatorChallenges/OverlongSoftAmplification/Challenge.lean) proves exact finite-$G$ ($G \ge 2$) sign-reversal and amplification laws under `KEEP` masking: (i) failed non-truncated rollouts have strictly positive expected weight iff $c > p_s / p_{\text{tr}}$; (ii) for $0 < c < p_s / p_{\text{tr}}$, the failure-vs-truncation boundary score reverses sign relative to unmasked updates; and (iii) the net active expected weight $\mathbb{E}[w_{\text{KEEP}}] = \frac{G-1}{G}\,p_{\text{tr}}(p_s + c(1 - p_{\text{tr}}))$ is amplified by exact factor $1 + c(1 - p_{\text{tr}})/p_s$ relative to $c = 0$ at every finite $G \ge 2$ (and in the $G \to \infty$ limit for the class-conditional KEEP-minus-DROP shift). At Step-0 `F3` rates ($p_s = 79/128 = 0.6172$, $p_{\text{tr}} = 17/128 = 0.1328$, $c = 1$), this net amplification factor is $190/79 = 2.405\times$, with $0 < c < p_s / p_{\text{tr}} = 4.647$ already in the boundary sign-flip regime.
4. **Recommended default (`mask_truncated_completions=False`):** Keep `mask_truncated_completions=False` as the unbiased default (optionally paired with `get_soft_overlong_punishment` when smooth length shaping is desired) to preserve alignment with unconditioned accuracy $J$.

### Empirical Summary

*(Note: Tier-2 `F3` and `v0.9.0` `G2-S1` runs below are single-seed directional probes at `n = 128`, followed by the `v1.0.0` `3`-seed `N = 600` + `A1b` KL-unmasked control `G2-S2`. Earlier Tier-1 `E1.1` LoRA measurements were retired in `ERRATA.md` `v0.8.0` due to 3-way denominator/scale and tight-`L_cache` confounds and are omitted here.)*

#### Tier-2 Full-Weight Validation (`F3`: 7-Arm Confound-Free Full-Weight BF16 `Qwen/Qwen2.5-1.5B-Instruct`, GSM8K)

Receipt: [`results/tier2_flagships/f3_e11_v2_gsm8k_s42.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/cooperative_empirical/results/tier2_flagships/f3_e11_v2_gsm8k_s42.json) (canonical merge of [`f3_e11_v2_gsm8k_s42_part1_A1_A5.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/cooperative_empirical/results/tier2_flagships/f3_e11_v2_gsm8k_s42_part1_A1_A5.json) & [`f3_e11_v2_gsm8k_s42_part2_A6_A7.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/cooperative_empirical/results/tier2_flagships/f3_e11_v2_gsm8k_s42_part2_A6_A7.json); `1,543,714,304` full-weight BF16 params with FP32 master AdamW, `1× H200`, `G=8`, `batch_prompts=16`, `μ=2` disjoint mini-batches, `L_cache=48`, `N_eval=128` greedy `temp=0.0`, `seed=42`, single-factor orthogonal design eliminating Tier-1 denominator/scale and tight-`L_cache` confounds):

| Arm (Single-Factor Orthogonal Ladder) | `L_max` | Step-0 Pass@1 (`P_trunc`) | Final Pass@1 (`Δ`) | Eval `P_trunc` | Eval Mean Len | `2×L_max` Pass@1 | Train-Tail `J` | NaN Steps |
| :--- | :-: | --: | --: | --: | --: | --: | --: | :-: |
| `A1_unmasked_std_const` *(unmasked baseline)* | `400` | `0.6172` (`13.28%`) | **`0.6719`** (`+5.47 pp`) | `0.0312` | `214.7` | `0.6875` | `0.7474` | `0` |
| `A2_trl_keep_std_const` *(Δ vs `A1`: ONLY `KEEP` mask)* | `400` | `0.6172` (`13.28%`) | `0.0078` (`-60.94 pp`) | `0.8125` | `378.8` | `0.0156` | `0.0221` | `2` |
| `A3_drop_std_const` *(Δ vs `A2`: ONLY `KEEP → DROP`)* | `400` | `0.6172` (`13.28%`) | `0.5938` (`-2.34 pp`) | `0.2812` | `314.7` | **`0.7656`** | `0.6771` | `2` |
| `A4_trl_keep_sop_std_const` *(Δ vs `A2`: ONLY add SOP)* | `400` | `0.6172` (`13.28%`) | `0.0000` (`-61.72 pp`) | `0.2266`¹ | `208.0` | `0.0000` | `0.0013` | `2` |
| `A5_trl_keep_sop_std_active` *(exact `paper_index.md` recipe)* | `400` | `0.6172` (`13.28%`) | **`0.0000`** (`-61.72 pp`) | `0.0078`¹ | `117.0` | `0.0000` | `0.0013` | `2` |
| `A6_unmasked_sop_std_const` *(matched `L_max=400`, step-12 ckpt)* | `400` | `0.6172` (`13.28%`) | **`0.6875`** (`+7.03 pp`)² | `0.0469` | `248.7` | — | — | **`0`** |
| **`A6_unmasked_sop_std_const`** *(full 48 steps, `mask=False` + SOP)* | `368`³ | `0.5938` (`21.09%`) | **`0.6797`** (`+8.59 pp`) | **`0.0234`** | `210.6` | `0.6719` | **`0.7904`** | **`0`** |
| **`A7_unmasked_sop_loo_const`** *(Δ vs `A6`: ONLY `std → c₀·LOO`)* | `368`³ | `0.5938` (`21.09%`) | **`0.6406`** (`+4.69 pp`) | **`0.0000`** | `141.4` | `0.6719` | `0.7513` | **`0`** |

> ¹ *Collapse trajectory for `A4` & `A5`:* Both `KEEP + SOP` arms drop to `0.0000` Pass@1 by step 24 with **`89.06%` (`0.8906`) eval truncation** (`len = 384.0` / `387.4`) before degenerating into short outputs by step 48 (`A5`: `0.0000` Pass@1, `117.0` tok, `KL = 3.090`).
> ² *Matched `L_max = 400` step-12 checkpoint:* At step 12 under identical `L_max = 400`, `A6` reaches **`0.6875`** (`4.69%` trunc, `nan = 0`), outperforming matched `A4` (`0.3359`, `+35.16 pp`) and `A5` (`0.1719`, `+51.56 pp`).
> ³ *Part-2 calibration note:* Part 2 (`A6`, `A7`) ran under `torch.backends.cuda.enable_cudnn_sdp(False)` to avoid the upstream PyTorch 2.11 / cuDNN SDPA backward bug (`pytorch/pytorch#196678`), achieving **`total_nan_steps = 0`**. Disabling that kernel slightly tightened the 24-prompt CoT p75 calibration (`L_max: 400 → 368`, `L_cache = 48` unchanged), making Step-0 harder (`P_trunc: 21.09%` vs `13.28%`, `Pass@1: 0.5938` vs `0.6172`). Even from this harder start, flipping only `mask_truncated_completions=False` (`A6`) reaches **`67.97%`** (`2.34%` trunc, `train_tail_J = 0.7904`), and replacing `group_std` with zero-curl LOO (`A7`) drives eval truncation to exact **`0.00%`** from step 24 through step 48 (`nan = 0`). Meanwhile, `A3` (`DROP`) confirms its exact $J/(1-P_{\text{trunc}})$ objective: highest conditional accuracy (`q_drop = 0.8261`) and highest `2×L_max` Pass@1 (`0.7656`), at the cost of `28.12%` truncation at `L_max`.

#### `v0.9.0` TRL Default Validation (`G2-S0` & `G2-S1`: `scale_rewards="group"` + DAPO Linear Soft Ramp on Full-Weight BF16 `Qwen/Qwen2.5-3B-Instruct`)

Receipts: [`g2_s0_overlong_phase.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/v090_empirical/results/wave_a/g2_s0_overlong_phase.json), [`g2_s1_trl_group_soft_ramp_s42.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/v090_empirical/results/wave_b/g2_s1_trl_group_soft_ramp_s42.json), [`g2_s1_trl_group_soft_ramp_s43.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/v090_empirical/results/wave_c/g2_s1_trl_group_soft_ramp_s43.json) (`3.09B` full-weight BF16, `MATH-lighteval:train L3-5 -> MATH-500:test L3-5`, `n=128` greedy, `24` steps, `G=8`, `0` NaNs across both seeds).

- **Phase diagram (`G2-S0`, `ddof=1, std+1e-4`, `L_cache = 0.25*L_max`):** Across all 9 `(regime, G)` cells at `c = 1.0`, `KEEP+SOP` injects net positive drift `E[w_net] in [+0.1445, +0.3712]` (`1.249x–2.223x` vs `KEEP(c=0)`) vs exact `0.0000` (`<= 7.86e-18`) for `DROP+SOP` and `unmasked+SOP`, with `288/288` (`100%`) `ddof=0` vs `ddof=1` sign-flip agreement.
- **Live `Qwen2.5-3B` `s42` (low-truncation `L_max=1024, L_cache=256, lr=1e-6`, `9.1%–12.0%` train trunc, KL `2.8e-4–5.8e-4`):** `A3_unmasked_plus_sop` (`56.25%`, `17.97%` eval trunc) and `A4_drop_from_mean_plus_sop` (`56.25%`, `adv_surv=0.0000`) both exceed `A1_keep_plus_sop` (`51.56%`, `21.09%` trunc) and `A2_keep_only` (`51.56%`, `20.31%` trunc), with `1.933x` live `A1/A2` `all_net` amplification.
- **Live `Qwen2.5-3B` `s43` (high-truncation `L_max=512, L_cache=128, lr=3e-6`, `33.7%–54.7%` train trunc, Step-0 `25.00%` pass@1 / `67.97%` trunc):**

| `G2-S1 s43` Arm (`scale_rewards="group"`, `0` NaNs) | Step-24 Pass@1 (`Delta`) | Eval Trunc | Eval Mean Len | Eval Final KL | Pooled `adv_surv_net` (`all_net`) |
| :--- | --: | --: | --: | --: | --: |
| `A3_unmasked_plus_sop` (`mask=False + SOP`) | **`44.53%`** (`+19.53 pp`) | `36.72%` | `396.72` | `0.015561` | `+0.2605` (`0.0000`) |
| `A4_drop_from_mean_plus_sop` (`DROP + SOP`) | `38.28%` (`+13.28 pp`) | `49.22%` | `427.27` | `0.011625` | **`0.0000`** (`0.0000`) |
| `A1_keep_plus_sop` (`mask=True + SOP`) | `35.94%` (`+10.94 pp`) | `7.03%` | **`264.53`** (`-132.2`) | **`0.207645`** (`13.34x`) | `+0.1699` (`+0.1126`) |
| `A2_keep_only` (`mask=True, c=0`) | `31.25%` (`+6.25 pp`) | `46.88%` | `410.71` | `0.079019` | `+0.1542` (`+0.0771`) |

*(Methodological notes: In `G2-S1`, `eff_rmask` masks both the PG term and `beta_kl * KL` on truncated rows in `A1`/`A2`/`A4` while retaining KL anchoring on truncated rows in `A3`; `A4` also zeroes groups with `<= 1` non-truncated survivor, lowering its effective update norm under `54.7%` truncation.)*

#### `v1.0.0` 3-Seed Validation & KL-Unmasked Control (`G2-S2`: `N = 600`, Full-Weight BF16 `Qwen/Qwen2.5-3B-Instruct`)

Receipt: [`g2_s2_trl_multiseed_klcontrol_pooled.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/v100_empirical/results/gpu/g2_s2/g2_s2_trl_multiseed_klcontrol_pooled.json) (summary in [`RESULTS_V100_EMPIRICAL.md`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/v100_empirical/RESULTS_V100_EMPIRICAL.md); `3.09B` full-weight BF16 + FP32 master AdamW, `MATH-lighteval:train L3-5 -> MATH-500:test L3-5`, `3` seeds `101, 102, 103`, `n = 200` greedy/seed -> `N = 600` pooled, `20` steps, `G = 8`, `L_max = 512`, `L_cache = 128`, `lr = 3e-6`, `beta_kl = 0.01`, Step-0 `27.00%` Pass@1 / `67.00%` trunc / `467.79` tok, `0` NaNs across `15/15` arms). Arm `A1b_keep_plus_sop_kl_unmasked` matches `A1`'s `KEEP` PG mask while restoring full KL anchoring (`kl_cov = 1.0000`) on truncated rows to isolate pure PG drift from KL masking.

| `G2-S2` Arm (`3` Seeds Pooled `N = 600`, `0` NaNs) | Pooled Pass@1 (`n/600`, Seeds `101 / 102 / 103`) | Eval Trunc | Eval Mean Len | Eval Final KL (`Mean ± SE`) | KL Ratio vs `A3` | PG / KL Cov | Pooled `adv_surv_net` (`all_net`) |
| :--- | --: | --: | --: | --: | --: | :-: | --: |
| `A1_keep_plus_sop` (`mask=True + SOP`) | `42.00%` (`252/600`; `43.5 / 42.0 / 40.5%`) | `23.00%` | `347.44` | `0.1685 ± 0.0305` | `16.92x` | `0.55 / 0.55` | `+0.3281` (`+0.1802`) |
| `A1b_keep_plus_sop_kl_unmasked` (`KEEP PG + unmasked KL`) | `37.67%` (`226/600`; `28.5 / 42.5 / 42.0%`) | `21.67%` | `330.73` | `0.1570 ± 0.0709` | `15.77x` | `0.55 / 1.00` | `+0.2959` (`+0.1647`) |
| `A2_keep_only` (`mask=True, c=0`) | `42.00%` (`252/600`; `42.5 / 38.5 / 45.0%`) | `38.50%` | `405.72` | `0.0943 ± 0.0061` | `9.47x` | `0.42 / 0.42` | `+0.2436` (`+0.1017`) |
| `A3_unmasked_plus_sop` (`mask=False + SOP`) | `38.83%` (`233/600`; `38.0 / 41.5 / 37.0%`) | `45.00%` | `417.04` | `0.0100 ± 0.0005` | `1.00x` | `1.00 / 1.00` | `+0.3727` (`0.0000`) |
| `A4_drop_from_mean_plus_sop` (`DROP + SOP`) | `33.17%` (`199/600`; `29.5 / 35.5 / 34.5%`) | `56.83%` | `446.14` | `0.0045 ± 0.0011` | `0.45x` | `0.35 / 0.35` | `0.0000` (`0.0000`) |

- **Causal KL decomposition:** Restoring full KL anchoring on truncated rows (`A1b`, `kl_cov = 1.0000`) leaves `92.8%` of excess KL (`15.77x` vs `16.92x` for `A1`) intact, confirming that the KL surge is pure policy-gradient drift from `KEEP + SOP` rather than KL masking. On Seed 101, `A1b` collapsed from `39.50%` (step 10) to `28.50%` (step 20) at `KL = 0.2934` (`8.50%` trunc, `294.76` tok).
- **Short-horizon tradeoff disclosure:** On these short `20`-step `L_max = 512` runs (`67.00%` initial truncation), `A1` and `A2` (`42.00%`) edged `A3` (`38.83%`, `-3.17 pp`, exact McNemar `p = 0.1014` non-significant; paired 95% CI `[-6.67, +0.50] pp`; item-clustered 95% CI `[-7.17, +0.83] pp`) because `KEEP`'s surviving-mass drift rapidly compressed truncation (`45.00% -> 23.00%`, `-69.60` tok) at the cost of `16.92x` KL divergence (`0.1685` vs `0.0100`). `A4` (`33.17%`, `p = 4.95e-6` vs `A1`, `p = 5.88e-4` vs `A3`, `56.83%` trunc) underperformed due to single-survivor group zeroing (`mean_grad_norm = 0.3877` vs `0.7053` `A3`).

### Changes Included

- `docs/source/paper_index.md`: Update DAPO and 80/20 Rule snippets to set `mask_truncated_completions=False` alongside `get_soft_overlong_punishment`, add the missing `get_soft_overlong_punishment` import in the DAPO example, and add a warning stating that `mask_truncated_completions=True` alone (`c = 0`) shifts the objective to `log J + P_trunc`, adding `-c` soft shaping amplifies surviving-mass drift further (`1 + c(1 - p_tr)/p_s` under mean-centered GRPO), and `mask_truncated_completions=False` should be kept as the unbiased default.
- `trl/trainer/grpo_config.py` & `trl/rewards/other_rewards.py`: Clarify that `mask_truncated_completions=True` alone shifts `log J` to `log J + P_trunc`, that soft overlong shaping amplifies surviving-mass drift further, and recommend keeping `mask_truncated_completions=False`.
- `trl/trainer/grpo_trainer.py`: Emit a `UserWarning` in `__init__` when both `mask_truncated_completions=True` and `get_soft_overlong_punishment` are active (documenting `log J + P_trunc`, the `1 + c(1 - p_tr)/p_s` amplification factor, and recommending `mask_truncated_completions=False`).
- `tests/test_grpo_trainer.py`: Add `test_mask_truncated_completions_warns_with_soft_overlong_punishment` verifying the warning text (`log J + P_trunc`, `1 + c(1 - p_tr)/p_s`, `mask_truncated_completions=False`) and the silent `mask_truncated_completions=False` path.

### Verification

- `pytest -v tests/test_grpo_trainer.py -k "mask_truncated_completions"` (3 passed)
- `pytest -q tests/test_rewards.py -k "soft_overlong"` (3 passed)
- `git apply --check` passed against `huggingface/trl@0ddb8f9d162c18faf0ac8de3960bccd916e7c758`.

### Disclosure

Prepared as part of the FormalRL-Audit project with AI-assisted drafting (Gemini) and machine-checked Lean 4 verification (`ComparatorChallenges.OverlongMasking`, `ComparatorChallenges.OverlongSoftAmplification`); all code changes and unit tests were executed and reviewed directly against upstream `HEAD`.
