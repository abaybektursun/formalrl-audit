# Comparator Challenge 3: Retrace(λ) Asynchronous Invariant Polygon & Common-Effective-Step Lemma

- **Paper:** R. Munos, T. Stepleton, A. Harutyunyan, M. G. Bellemare, *"Safe and Efficient Off-Policy Reinforcement Learning"*, NeurIPS 2016 / `arXiv:1606.02647v2` (Appendix D, Theorem 4).
- **Status:** `scope_refined` (Appendix D step `(u.k+1)` requires a common scalar effective step size across state-action pairs; natural visitation-weighted Watkins `Q(λ)` remains open).
- **Deployed Algorithm Affected:** Synchronous / common-effective-step Retrace control restores the exact affine commutation used in Appendix D.

## Formalized Statements (`Challenge.lean`)
1. `retrace_polygon_bound`: Proves every point in the convex polygon `P` around `(4, 4)` satisfies `Q(a) ≤ 817/160`, bounded at distance `≥ 783/160` from `Q*(a) = 10`.
2. `retrace_polygon_invariant_and_filippov`: Proves `P` is positively invariant under asynchronous Retrace(`λ=1`, `γ=9/10`, `ε=1/3`, using step `(7/32 · α, α)` when `Q.1 ≥ Q.2` and `(α, α)` when `Q.1 < Q.2`) for every `α ∈ [0, 1/10]`, with exact zero-drift Filippov balance at `(4, 4) ∈ P` (`θ = 8/15`).
3. `retrace_trajectory_bounded_away_from_Qstar`: Induction (`Nat.rec`) corollary proving that iterates starting at `(4, 4)` under any schedule `α : ℕ → ℝ` with `α_k ∈ [0, 1/10]` remain inside `P` at distance `≥ 783/160` from `Q* = (10, 9)` for all `k`.
4. `retrace_common_step_commutes` *(Positive Companion)*: For any finite `Fin S × Fin A` MDP and any scalar effective step `α ≥ 0`, proves `T^π((1 - α) Q + α RQ) = (1 - α) T^π Q + α T^π RQ` and restores Appendix D step `(u.k+1)` verbatim.

## Verification
```bash
cd lean
lake comparator --config ComparatorChallenges/Retrace/comparator.json --paranoid
```
