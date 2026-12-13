# PR 03 — `google-deepmind/mctx`: Opt-In `use_monotone_interior_backup` for `qtransform_completed_by_mix_value`

- **Target repository:** `https://github.com/google-deepmind/mctx`
- **Base commit (`HEAD`):** `428bfb7e1c931715cd3d74f9c65e9991afd86df8`
- **Patch file:** [`patches/mctx_monotone_interior.patch`](patches/mctx_monotone_interior.patch)
- **Proposed PR Title:** `Add opt-in use_monotone_interior_backup to qtransform_completed_by_mix_value`

---

## PR Description (Ready to Paste)

### Summary

This PR adds a small, strictly opt-in `use_monotone_interior_backup: bool = False` keyword argument to `qtransform_completed_by_mix_value`.

When `use_monotone_interior_backup=False` (default), behavior is **100% unchanged**. When enabled alongside `use_mixed_value=True`, interior (non-root) nodes use:

```python
node_value = tree.node_values[node_index]
value = jnp.where(
    node_index != tree.ROOT_INDEX,
    jnp.maximum(value, node_value),
    value,
)
```

as the completion value for unvisited actions, while the root node (`node_index == tree.ROOT_INDEX`) continues to use standard `mixed_value`.

### Motivation

1. **What `mixed_value` already protects (positive companion):** Standard `mixed_value` plays an important protective role when the value network is optimistically biased or at low simulation budgets, where `use_mixed_value=False` (`raw_value`) suffers severe Elo drops (up to `-60` to `-69` Elo on Go 9×9 and `-36` to `-51` Elo on Connect4 under optimistic value bias).
2. **Interior backup drop under `mixed_value`:** At interior nodes, `_compute_mixed_value` weights visited child Q-values by their normalized *prior* probabilities (`prior_probs`), rather than visit counts. When a high-prior action turns out to be a tactical blunder with a low Q-value and search redirects visits to a low-prior rescuing action, `mixed_value` can drop strictly below the node's own backed-up search value `tree.node_values[node_index]` (and below the true policy value $v_\pi$). In our diagnostics, this occurs on `5.3%–8.9%` of random Dirichlet interior nodes and `44%–50%` of interior checks in Go 9×9 search, suppressing exploration of rescuing actions.
3. **Why `jnp.maximum(mixed_value, tree.node_values[node_index])` at interior nodes only (machine-checked in Lean 4):** Formalized and verified across 6 independent kernels via Lean 4.36 `lake comparator --paranoid` in [`ComparatorChallenges.GumbelMuZero`](https://github.com/abaybektursun/formalrl-audit/blob/main/lean/ComparatorChallenges/GumbelMuZero/Challenge.lean) (`vmix_violates_interior_monotonicity`, `v_monotone_interior_dominates_both`, `v_monotone_interior_preserves_policy_improvement_lower_bound`):
   - proves an exact 2-action witness (`v_π = 0`, `π = (9/10, 1/10)`, `N = (1, 9)`, `q = (0, 1)`) where `v_mix = 1/11 < 9/11 = v_backup` (gap `8/11`),
   - proves universally that `v_monotone_interior = max(v_mix, v_backup)` eliminates `< v_backup` interior violations (`0.0%`) while preserving Gumbel MuZero's visited-Q policy-improvement lower bound `v_monotone_interior ≥ v_mix ≥ v_π`,
   - preserves root `mixed_value` bit-for-bit for Sequential Halving and optimistic value-head safety,
   - requires zero extra tree fields, zero extra forward evaluations, and remains fully `jax.jit` / `jax.vmap` compatible.

### Empirical Receipts

#### 1. Tier-1 CPU Exact Diagnostics & Neural `mctx` + `Pgx` Arena

Receipts: [`e3_1_mctx_cpu_ab_results.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/cooperative_empirical/results/e3_deeprl/e3_1_mctx_cpu_ab_results.json), [`e3_1_mctx_connect4_results.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/cooperative_empirical/results/e3_deeprl/e3_1_mctx_connect4_results.json), [`e3_1_mctx_go_9x9_results.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/cooperative_empirical/results/e3_deeprl/e3_1_mctx_go_9x9_results.json)

- **10,000 random Dirichlet interior nodes (`n = 60` / `200`, `mctx` scaling):** Reduces `< v_π` violations from `5.30%` / `5.18%` to **`0.00%`**, lowers best-arm-unvisited rate from `75.64%` to **`42.54%` / `39.37%`**, and lifts mean backup value from `0.6959 / 0.7030` to **`0.7566 / 0.7889`**.
- **Go-scale (`k=361`) tactical blunder rescue & optimistic bias stress:** Rescues the blunder position with **`49/60` visits** (`v = 0.8269` clean, `0.8228` at `+0.05` bias) vs **`0/60` visits** (`v = 0.2941`) for `mixed_value`, while matching `mixed_value` bit-for-bit under root optimistic bias where `use_mixed_value=False` collapses (`41/50` → `1/50` visits).
- **Neural `mctx 0.0.71` + `Pgx 2.6.0` (384 duplicate games/cell, 3 seeds):** Zero significant regressions across clean & optimistically biased Connect4 (`n=2..32`, bias `+0.00..+0.10`) and Go 9×9 (`n=2..32`), completely avoiding `use_mixed_value=False`'s `-60.3` to `-68.7` Elo Go 9×9 collapse (`+9.0` to `+4.5` Elo parity with `mixed_value`).

#### 2. Tier-2 Flagship (`F1`: 4-Game Official Pretrained `Pgx` AlphaZero Arena + Real-Game Tactical Blunder Probe)

Receipt: [`results/tier2_flagships/f1_mctx_pretrained_pgx_results.json`](https://github.com/abaybektursun/formalrl-audit/blob/main/experiments/cooperative_empirical/results/tier2_flagships/f1_mctx_pretrained_pgx_results.json) (`mctx 0.0.71`, `Pgx 2.6.0`, live `mctx` parity `max_diff = 9.54e-8`, `N = 1,024` color-swapped duplicate games/cell from 6-ply randomized openings, **`0` fake truncation draws** across all `117` distinct head-to-head matchups / `119,808` unique games [`129` reported cells including `bias=+0.00` alias]):

| Game (`Pgx` Pretrained Checkpoint) | Clean `n=16/32/64 (m=16)` & `n=32 (m=8)` Elo (`v_mono_int` vs `v_mix`) | `v_exact` vs `v_mix` Clean Worst (`n=64` / `m=8`) | CRN `gs=1.0` (`m=16` / `m=8`) Elo | Optimistic Bias Stress (`n=32`, `+0.02/+0.05/+0.10/+0.20`) | Interior `v_mix < v_node` Rate |
| :--- | :--- | --: | --: | :--- | --: |
| `go_9x9_v0` (`84.96%` uniq) | `+0.00 / -15.62 / +3.39 / `**`+12.90`** | `-34.04` / `-30.62` | `-2.04` / `+1.36` | `-2.71 / +4.07 / -6.11 / -7.47` *(vs `v_exact` `-30.62` at `+0.05`)* | `31.4%–34.4%` |
| `othello_v0` (`29.69%` uniq) | `+2.38 / -6.11 / +1.70 / -15.28` | `-29.25` / **`-60.66`** | `-0.68` / `-5.77` | `+14.26 / -36.09 / -27.88 / -39.87`¹ *(vs `v_exact` `-90.91` at `+0.10`)* | `17.0%–26.7%` |
| `gardner_chess_v0` (`98.44%` uniq) | `-1.02 / +2.71 / +0.68 / +2.04` | `-9.50` / `-20.72` | **`+9.16`** `[+1.1,+17.3]` / `+6.11` | `-2.04 / +6.79 / +3.73` *(to `+0.10`)* | `28.7%–36.1%` |
| `hex_v0` (`89.45%` uniq) | `+0.00 / -3.39 / `**`+35.41`** `[+14.0,+56.8]`² / `+8.14` | `+8.82` / `-14.94` | `-2.04` / `+8.82` | `-2.04 / -4.75 / -1.36 / -4.07` *(vs `v_exact` `-25.83` at `+0.02`)* | `22.7%–27.0%` |

> ¹ *Candid Othello high-bias calibration:* Under strong synthetic optimistic bias (`+0.05` to `+0.20`) on `othello_v0`, interior flooring gives `-27.9` to `-39.9` Elo vs `v_mix` (still far better than `v_exact`'s `-90.91` Elo at `+0.10`, and `+14.26` `[+1.6, +26.9]` at `+0.02`), reinforcing why keeping `use_monotone_interior_backup=False` as the default and offering it opt-in is the right API design.
> ² `hex_v0` `n=64, m=16`: `564-0-460`, `+35.41` Elo (Wilson 95% CI `[+14.03, +56.79]`, paired 95% CI `[+20.56, +50.38]`).

**Real-Game `go_9x9_v0` Tactical Blunder Probe** (`512` game states scanned → `389` triggered [`75.98%`], `256` evaluated vs `128`-sim PUCT reference, `32`-sim / `m=8` tree):

| Arm | In-Tree Best-PUCT-128 Starvation | In-Tree Best-Q Starvation | Isolated `n=32` Raw-`v̂` Best-Unvisited | Isolated `n=32` Raw-`v̂` `v < v_node` Violations | Isolated `n=32` Exact-`v_π` Best-Unvisited | Isolated `n=32` Exact-`v_π` Violations |
| :--- | --: | --: | --: | --: | --: | --: |
| `v_mix` *(current default)* | `11.33%` | `14.06%` | `15.23%` | `4,248` (`55.31%`) | `19.53%` | `3,334` (`43.41%`) |
| **`v_monotone_interior`** *(2-line opt-in)* | **`0.00%`** | **`3.12%`** (`4.5×` cut) | **`1.17%`** (**`13.0×` cut**) | **`0`** (`0.00%`) | **`5.86%`** (`3.3×` cut) | **`0`** (`0.00%`) |
| `v_exact` (`use_mixed_value=False`) | `11.33%` | `10.94%` | `4.30%` | `5,304` (`55.35%`) | `9.38%` | `7,681` (`43.41%`) |

### Changes Included

- `mctx/_src/qtransforms.py`: Add `use_monotone_interior_backup: bool = False` to `qtransform_completed_by_mix_value`, applying `jnp.maximum(value, tree.node_values[node_index])` at `node_index != tree.ROOT_INDEX`.
- `mctx/_src/tests/qtransforms_test.py`: Add `test_monotone_interior_backup` verifying under `jax.jit` that (i) interior completion strictly dominates `mixed_value` and equals `tree.node_values[node_index]` when `v_mix < backed_up_v`, (ii) visited actions are unchanged, and (iii) root completion preserves `mixed_value` identically.

### Verification

- `pytest -v mctx/_src/tests/` (full `mctx` JAX test suite passed on CPU)
- `git apply --check` verified cleanly against `google-deepmind/mctx@428bfb7e1c931715cd3d74f9c65e9991afd86df8`.

### Disclosure

Prepared as part of the FormalRL-Audit project with AI-assisted drafting (Gemini) and 6-kernel Lean 4 formal verification ([`ComparatorChallenges.GumbelMuZero`](https://github.com/abaybektursun/formalrl-audit/blob/main/lean/ComparatorChallenges/GumbelMuZero/Challenge.lean), `lake comparator --paranoid`); all JAX/chex code changes and unit tests were executed and reviewed directly against upstream `HEAD`.
