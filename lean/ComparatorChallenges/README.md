# Lean 4.36 `lake comparator` Paired Challenges (`v0.7.0`)

Six minimal, self-contained `import Mathlib` challenge/solution pairs (40–85 lines each, zero custom framework dependencies), built on Lean v4.36.0's core `lake comparator` referee workflow.

Every challenge pairs an **exact printed scope-boundary witness** with its **positive companion theorem**:

| # | Directory | Exact Witness | Positive Companion Theorem |
| :-: | :--- | :--- | :--- |
| 1 | `TRPO/` | 3-state rational `W1` (`123/1666 > 3/56`, certify-but-degrade `423/392 > 15/14 > 18/17`) | 4-state `W2` sharpness of arXiv v5 constant `4` + Algorithm 1 Pinsker survival |
| 2 | `CQL/` | 1-state bias-free `W1` (`f(π) = -1/8`, `E[Qhat^1] = 1/2 + α/8 > 1/4` `∀ α ≥ 0`) | General `Fin n` linear-MDP aggregate PSD lower bound whenever `1 ∈ span(Φ)` |
| 3 | `Retrace/` | Invariant polygon `P` keeping `Q(a) ≤ 817/160` (`∀ α ∈ [0, 1/10]`) + `(4,4)` Filippov balance | General `Fin S × Fin A` common-effective-step affine commutation restoring `(u.k+1)` |
| 4 | `C51/` | 2-point `W_2` witness (`√2 > 1`) refuting Lemma 1 & Lemma 7 | General finite `W_p^p` mixture-convexity repair (`∀ p`, exact Lemma 1 & 7 at `p = 1`) |
| 5 | `KTO/` | Exact `L_KTO(1/2) = 4/5 < 5/6 = L_KTO(1⁻)` witness (`β=2, ρ=1/5, p=2/3`) | Universal 2-step proof of majority preference `q* > 1/2` (`∀ β > 0, ρ ∈ (0, 1)`) |
| 6 | `OverlongMasking/` | Exact KEEP identity `Q · J · d(log J + P_trunc)` + `D1` reversal witness | Exact `ρ = 0` restoration, DROP identity, and `log J ≤ log J + t ≤ log(J/(1-t))` |

## Independent Verification

From `lean/`:
```bash
# With bubblewrap sandbox (default, recommended):
for c in TRPO CQL Retrace C51 KTO OverlongMasking; do
  lake comparator --config "ComparatorChallenges/${c}/comparator.json" --paranoid
done

# In container environments without `bwrap` (still runs Lean kernel + all 5 paranoid external checkers):
for c in TRPO CQL Retrace C51 KTO OverlongMasking; do
  lake comparator --config "ComparatorChallenges/${c}/comparator.json" --paranoid --inadvisably-no-sandbox
done
```
