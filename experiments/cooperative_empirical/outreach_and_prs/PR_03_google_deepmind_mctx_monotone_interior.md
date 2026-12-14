# [WITHDRAWN IN v0.9.1] PR 03 — `google-deepmind/mctx`: Opt-In `use_monotone_interior_backup` for `qtransform_completed_by_mix_value`

> **STATUS: WITHDRAWN IN `v0.9.1` — DO NOT SUBMIT UPSTREAM.**
>
> During our internal 11-agent adversarial audit (`v0.9.1`), we formally proved in Lean 4.36 ([`ComparatorChallenges/GumbelMuZero/Challenge.lean::v_monotone_interior_violates_policy_improvement`](https://github.com/abaybektursun/formalrl-audit/blob/main/lean/ComparatorChallenges/GumbelMuZero/Challenge.lean), verified across 6 independent Lean kernels via `lake comparator --paranoid`) that replacing `v_mix` with `v_monotone_interior = max(v_mix, v_backup)` **violates Gumbel MuZero's policy-improvement guarantee** ($\mathbb{E}_{\pi'}[q] < v_\pi$).
>
> - **Formal counterexample (`pi = [0.45, 0.05, 0.50]`, `q = [0.2, 1.0, -1.0]`, `N = [1, 9, 0]`, `v_pi = -9/25 = -0.3600`, `v_mix = 61/275`, `v_backup = 221/275`, `mctx` defaults `maxvisit_init = 50`, `value_scale = 0.1`):**
>   - `v_monotone_interior = max(v_mix, v_backup) = 221/275` places `> 2/3` (`rescale_values=True`: `0.6699`) / `> 7/10` (`rescale_values=False`: `0.7311`) of the improved policy mass onto the unvisited losing action (`q_2 = -1.0`), yielding $\mathbb{E}_{\pi'}[q] = -0.3986$ (`rescale=True`) and $\mathbb{E}_{\pi'}[q] = -0.5032$ (`rescale=False`), both strictly below $v_\pi = -0.3600$.
>   - Unmodified `mctx` `v_mix = 61/275` strictly preserves policy improvement in both modes: $\mathbb{E}_{\pi'_{\text{mix}}}[q] = +0.9204$ (`rescale=True`) and $+0.7741$ (`rescale=False`), both strictly above $v_\pi = -0.3600$.
> - **Retracted theorem claim:** The previous claim `v_monotone_interior_preserves_policy_improvement_lower_bound` is retracted and renamed `v_monotone_interior_scalar_lower_bound` in `Challenge.lean`. That theorem establishes only the scalar inequality $v_\pi \le v_{\text{mix}} \le \max(v_{\text{mix}}, v_{\text{backup}})$, which does **not** imply policy improvement $\mathbb{E}_{\pi'}[q] \ge v_\pi$.
> - **Complete `F1` empirical win/loss tally (`39` distinct cells vs `v_mix`):** `3` paired-CI+ vs `5` paired-CI- (`1` Wilson-CI+ vs `3` Wilson-CI-), including statistically significant clean-arena losses on `go_9x9` (`n=32, m=16`: `-15.62` Elo `[-22.93, -8.32]`) and `othello` (`n=32, m=8`: `-15.28` Elo `[-27.91, -2.69]`), a non-significant `go_9x9` `n=32, m=8` point estimate (`+12.90` `[-3.1, +28.95]`), and slightly worse `go_9x9` in-tree backup MAE vs PUCT-128 (`0.1196` vs `0.1159` for `v_mix`).
> - **Disposition:** This PR package and [`patches/mctx_monotone_interior.patch`](patches/mctx_monotone_interior.patch) are retained strictly for audit traceability (`ERRATA.md`, `v0.9.1`). Do not apply or submit upstream.

- **Target repository:** `https://github.com/google-deepmind/mctx` *(withdrawn; not submitted)*
- **Base commit (`HEAD`):** `428bfb7e1c931715cd3d74f9c65e9991afd86df8`
- **Archived patch file:** [`patches/mctx_monotone_interior.patch`](patches/mctx_monotone_interior.patch) *(withdrawn; do not apply)*
- **Status:** **WITHDRAWN IN `v0.9.1`** (see [`ERRATA.md`](../../../ERRATA.md))

---

## Audit Record & Empirical Summary (Retained for Traceability)

### 1. What Holds vs What Failed in Lean 4.36 (`ComparatorChallenges.GumbelMuZero`)

Verified across 6 independent kernels via Lean 4.36 `lake comparator --paranoid` ([`ComparatorChallenges/GumbelMuZero/Challenge.lean`](https://github.com/abaybektursun/formalrl-audit/blob/main/lean/ComparatorChallenges/GumbelMuZero/Challenge.lean), `4` exported theorems):

1. **`vmix_violates_interior_monotonicity` (holds):** On the 3-action witness `pi = (9/20, 1/20, 1/2)`, `N = (1, 9, 0)`, `q = (1/5, 1, -1)` (`v_pi = -9/25 = -0.3600`), prior-weighted `v_mix = 61/275` strictly undervalues the empirical subtree backup `v_backup = 221/275` by `32/55`.
2. **`v_monotone_interior_dominates_both` & `v_monotone_interior_scalar_lower_bound` (scalar bounds only):** `max(v_mix, v_backup)` dominates both `v_mix` and `v_backup` as a real scalar and satisfies $v_\pi \le v_{\text{mix}} \le \max(v_{\text{mix}}, v_{\text{backup}})$ whenever the prior-weighted visited average is $\ge v_\pi$. This scalar lower bound does not preserve policy improvement.
3. **`v_monotone_interior_violates_policy_improvement` (refutes proposed patch):** On the same 3-action witness under `mctx` defaults (`maxvisit_init = 50`, `value_scale = 1/10`), substituting `v_monotone_interior = 221/275` into `_complete_qvalues` inflates the completion value of the unvisited losing action `a = 2` (`q_2 = -1`) above the visited suboptimal action `a = 0` (`q_0 = 0.2`) and close to `a = 1` (`q_1 = 1.0`), shifting `> 2/3` (`rescale_values = True`: `0.6699`) / `> 7/10` (`rescale_values = False`: `0.7311`) of the improved policy mass onto `a = 2` and yielding:
   - `v_monotone_interior`: $\mathbb{E}_{\pi'}[q] = -0.3986$ (`rescale=True`) / $-0.5032$ (`rescale=False`) $< -0.3600 = v_\pi$ (policy degradation).
   - Unmodified `mctx` `v_mix`: $\mathbb{E}_{\pi'_{\text{mix}}}[q] = +0.9204$ (`rescale=True`) / $+0.7741$ (`rescale=False`) $> -0.3600 = v_\pi$ (policy improvement preserved).

### 2. Full Tier-2 `F1` Pretrained `Pgx` Arena Win/Loss Tally (`39` Distinct Cells)

Receipt: [`results/tier2_flagships/f1_mctx_pretrained_pgx_results.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/cooperative_empirical/results/tier2_flagships/f1_mctx_pretrained_pgx_results.json) (`mctx 0.0.71`, `Pgx 2.6.0`, live `mctx` parity `max_diff = 9.54e-8`, `N = 1,024` color-swapped duplicate games/cell from 6-ply randomized openings, `0` fake truncation draws across `117` distinct matchups / `119,808` unique games). *(Note: Tier-1 untrained Go 9x9 `e3_1_mctx_go_9x9_results.json` was retired in `ERRATA.md` `v0.8.0` due to 50-step untrained nets and `52.3%` truncation draws, and is omitted here.)*

Across all `39` distinct `v_monotone_interior` vs `v_mix` cells (excluding the duplicate `bias=+0.00` alias of clean `n=32, m=16`), **`v_monotone_interior` had `3` paired-CI+ wins vs `5` paired-CI- losses (`1` Wilson-CI+ win vs `3` Wilson-CI- losses)**:

- **Paired-CI+ (`3` cells; `1` Wilson-CI+):**
  - `hex_v0` clean `n=64, m=16`: `+35.41` Elo (paired 95% CI `[+20.56, +50.38]`, Wilson 95% CI `[+14.03, +56.79]`)
  - `gardner_chess_v0` CRN `gs=1.0, n=32, m=16`: `+9.16` Elo (paired `[+1.07, +17.26]`, Wilson `[-12.11, +30.44]`)
  - `othello_v0` bias `+0.02`: `+14.26` Elo (paired `[+1.65, +26.91]`, Wilson `[-7.03, +35.54]`)
- **Paired-CI- (`5` cells; `3` Wilson-CI-):**
  - `go_9x9_v0` clean `n=32, m=16`: `-15.62` Elo (paired `[-22.93, -8.32]`, Wilson `[-36.91, +5.67]`)
  - `othello_v0` clean `n=32, m=8`: `-15.28` Elo (paired `[-27.91, -2.69]`, Wilson `[-36.57, +6.01]`)
  - `othello_v0` bias `+0.05`: `-36.09` Elo (paired `[-47.27, -24.99]`, Wilson `[-57.48, -14.71]`)
  - `othello_v0` bias `+0.10`: `-27.88` Elo (paired `[-42.03, -13.82]`, Wilson `[-49.22, -6.55]`)
  - `othello_v0` bias `+0.20`: `-39.87` Elo (paired `[-53.64, -26.23]`, Wilson `[-61.28, -18.46]`)
- **Non-significant headline check:** `go_9x9_v0` clean `n=32, m=8` (`+12.90` Elo) has paired 95% CI `[-3.1, +28.95]` and Wilson 95% CI `[-8.38, +34.18]`, both spanning zero.

| Game (`Pgx` Pretrained Checkpoint) | Clean `n=16/32/64 (m=16)` & `n=32 (m=8)` Elo (`v_mono_int` vs `v_mix`) | `v_exact` vs `v_mix` Clean Worst (`n=64` / `m=8`) | CRN `gs=1.0` (`m=16` / `m=8`) Elo | Optimistic Bias Stress (`n=32`, `+0.02/+0.05/+0.10/+0.20`) | Interior `v_mix < v_node` Rate |
| :--- | :--- | --: | --: | :--- | --: |
| `go_9x9_v0` (`84.96%` uniq) | `+0.00 / -15.62 [-22.93, -8.32] / +3.39 / +12.90 [-3.1, +28.95]` | `-34.04` / `-30.62` | `-2.04` / `+1.36` | `-2.71 / +4.07 / -6.11 / -7.47` | `31.4%–34.4%` |
| `othello_v0` (`29.69%` uniq) | `+2.38 / -6.11 / +1.70 / -15.28 [-27.91, -2.69]` | `-29.25` / `-60.66` | `-0.68` / `-5.77` | `+14.26 / -36.09 / -27.88 / -39.87` | `17.0%–26.7%` |
| `gardner_chess_v0` (`98.44%` uniq) | `-1.02 / +2.71 / +0.68 / +2.04` | `-9.50` / `-20.72` | `+9.16 [+1.07, +17.26]` / `+6.11` | `-2.04 / +6.79 / +3.73` *(to `+0.10`)* | `28.7%–36.1%` |
| `hex_v0` (`89.45%` uniq) | `+0.00 / -3.39 / +35.41 [+20.56, +50.38] / +8.14` | `+8.82` / `-14.94` | `-2.04` / `+8.82` | `-2.04 / -4.75 / -1.36 / -4.07` | `22.7%–27.0%` |

### 3. Real-Game `go_9x9_v0` Tactical Probe (`256` Triggered Positions)

Scanning `512` real `go_9x9_v0` game states triggered interior `v_mix < v_node` on `389/512` (`75.98%`) positions; evaluating the first `256` triggered positions (`32`-sim / `m=8` probe tree vs `128`-sim PUCT reference):

| Arm | In-Tree Backup MAE vs PUCT-128 | In-Tree Best-PUCT-128 Starvation | In-Tree Best-Q Starvation | Isolated `n=32` Raw-`v̂` Best-Unvisited | Isolated `n=32` Raw-`v̂` `v < v_node` Violations | Isolated `n=32` Exact-`v_π` Best-Unvisited | Isolated `n=32` Exact-`v_π` Violations |
| :--- | --: | --: | --: | --: | --: | --: | --: |
| `v_mix` *(unmodified `mctx`)* | `0.1159` (`0.115854`) | `11.33%` | `14.06%` | `15.23%` | `4,248` (`55.31%`) | `19.53%` | `3,334` (`43.41%`) |
| `v_monotone_interior` *(withdrawn)* | `0.1196` (`0.119619`) | `0.00%` | `3.12%` | `1.17%` | `0` (`0.00%`) | `5.86%` | `0` (`0.00%`) |
| `v_exact` (`use_mixed_value=False`) | `0.1158` (`0.115769`) | `11.33%` | `10.94%` | `4.30%` | `5,304` (`55.35%`) | `9.38%` | `7,681` (`43.41%`) |

Although `v_monotone_interior` reduced unvisited-action starvation on triggered states, it yielded slightly worse in-tree backup MAE vs PUCT-128 (`0.1196` vs `0.1159`), net negative significant head-to-head Elo cells (`3` paired-CI+ vs `5` paired-CI-), and a formally proved violation of Gumbel MuZero's policy-improvement guarantee.

### Disclosure

Withdrawn in `v0.9.1` following internal 11-agent adversarial audit and 6-kernel Lean 4.36 verification of `ComparatorChallenges.GumbelMuZero.v_monotone_interior_violates_policy_improvement`.
