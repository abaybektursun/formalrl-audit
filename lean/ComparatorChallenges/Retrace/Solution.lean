import Mathlib

namespace ComparatorChallenges.Retrace

/-! ### Witness: 1-state, 2-action MDP (`γ = 9/10`, `r = (1, 0)`, `Q* = (10, 9)`)
    Exact Retrace(λ=1) drift under ε-greedy behaviour (`ε = 1/3`, `μ(greedy) = 5/6`)
    with per-pair step `(7/32 · α, α)` when `Q.1 ≥ Q.2` and `(α, α)` when `Q.1 < Q.2`. -/

/-- Exact Retrace(λ=1) drift `R Q - Q` on the 1-state 2-action MDP (`γ = 9/10, μ_g = 5/6`). -/
noncomputable def retraceDrift (Q : ℝ × ℝ) : ℝ × ℝ :=
  if Q.1 ≥ Q.2 then
    (4 - (2 / 5) * Q.1, 3 + (3 / 5) * Q.1 - Q.2)
  else
    (1 + (3 / 5) * Q.2 - Q.1, -(2 / 5) * Q.2)

/-- One asynchronous Retrace step: step `(7/32 · α, α)` when `Q.1 ≥ Q.2` and `(α, α)` when `Q.1 < Q.2`. -/
noncomputable def asyncStep (α : ℝ) (Q : ℝ × ℝ) : ℝ × ℝ :=
  let F := retraceDrift Q
  if Q.1 ≥ Q.2 then
    (Q.1 + (7 / 32) * α * F.1, Q.2 + α * F.2)
  else
    (Q.1 + α * F.1, Q.2 + α * F.2)

/-- Convex invariant polygon `P` around `(4, 4)` in coordinates `L = 8A/5 - 3B/5, D = B - A`. -/
def inPolygon (Q : ℝ × ℝ) : Prop :=
  let L := (8 / 5 : ℝ) * Q.1 - (3 / 5) * Q.2
  let D := Q.2 - Q.1
  (-3 / 10 : ℝ) ≤ D ∧ D ≤ 1 / 8 ∧ L - (1 / 4) * D ≤ 5 ∧ 3 ≤ L + (1 / 5) * D

private lemma inPolygon_convex {P1 P2 : ℝ × ℝ} {t : ℝ}
    (h1 : inPolygon P1) (h2 : inPolygon P2) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    inPolygon ((1 - t) * P1.1 + t * P2.1, (1 - t) * P1.2 + t * P2.2) := by
  rcases h1 with ⟨h1a, h1b, h1c, h1d⟩
  rcases h2 with ⟨h2a, h2b, h2c, h2d⟩
  have h1t : 0 ≤ 1 - t := by linarith
  dsimp only [inPolygon]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> nlinarith

/-- 1a. Every point in the invariant polygon satisfies `Q(a) ≤ 817/160` (distance `≥ 783/160` from `Q*(a) = 10`). -/
theorem retrace_polygon_bound {Q : ℝ × ℝ} (hQ : inPolygon Q) :
    Q.1 ≤ 817 / 160 ∧ (783 / 160 : ℝ) ≤ 10 - Q.1 := by
  rcases hQ with ⟨_, hD2, hLtop, _⟩
  have hA : Q.1 ≤ 817 / 160 := by linarith
  exact ⟨hA, by linarith⟩

/-- 1b. The polygon `P` is positively invariant under `asyncStep α` for EVERY `α ∈ [0, 1/10]`,
    and `(4, 4) ∈ P` is a zero-net-drift Filippov balance (`θ = 8/15`). -/
theorem retrace_polygon_invariant_and_filippov {Q : ℝ × ℝ} {α : ℝ}
    (hQ : inPolygon Q) (hα0 : 0 ≤ α) (hα1 : α ≤ 1 / 10) :
    inPolygon (asyncStep α Q) ∧
    inPolygon (4, 4) ∧
    (8 / 15 : ℝ) * ((7 / 32) * (4 - (2 / 5) * 4)) + (7 / 15) * (1 + (3 / 5) * 4 - 4) = 0 ∧
    (8 / 15 : ℝ) * (3 + (3 / 5) * 4 - 4) + (7 / 15) * (-(2 / 5) * 4) = 0 := by
  have hstepMax : inPolygon (asyncStep (1 / 10) Q) := by
    rcases hQ with ⟨hD1, hD2, hLtop, hLbot⟩
    unfold asyncStep retraceDrift inPolygon
    by_cases hge : Q.1 ≥ Q.2
    · simp only [hge, ↓reduceIte]
      refine ⟨by linarith, by linarith, by linarith, by linarith⟩
    · simp only [hge, ↓reduceIte]
      have hlt : Q.1 < Q.2 := lt_of_not_ge hge
      refine ⟨by linarith, by linarith, by linarith, by linarith⟩
  have hstep : inPolygon (asyncStep α Q) := by
    have hconv := inPolygon_convex hQ hstepMax (t := 10 * α) (by linarith) (by linarith)
    have heq : asyncStep α Q =
        ((1 - 10 * α) * Q.1 + (10 * α) * (asyncStep (1 / 10) Q).1,
         (1 - 10 * α) * Q.2 + (10 * α) * (asyncStep (1 / 10) Q).2) := by
      unfold asyncStep retraceDrift
      by_cases hge : Q.1 ≥ Q.2
      · simp only [hge, ↓reduceIte]
        ext <;> ring
      · simp only [hge, ↓reduceIte]
        ext <;> ring
    rw [heq]
    exact hconv
  have h44 : inPolygon (4, 4) := by
    dsimp only [inPolygon]
    norm_num
  refine ⟨hstep, h44, by norm_num, by norm_num⟩

/-- Asynchronous Retrace iterates starting at `(4, 4)` under step-size schedule `α : ℕ → ℝ`. -/
noncomputable def asyncIter (α : ℕ → ℝ) : ℕ → ℝ × ℝ
  | 0 => (4, 4)
  | k + 1 => asyncStep (α k) (asyncIter α k)

/-- 1c. Trajectory non-convergence: starting at `(4, 4)` under any `α : ℕ → ℝ` with `α k ∈ [0, 1/10]`,
    every iterate remains inside `P` at distance `≥ 783/160` from `Q* = (10, 9)`. -/
theorem retrace_trajectory_bounded_away_from_Qstar (α : ℕ → ℝ)
    (hα : ∀ k, 0 ≤ α k ∧ α k ≤ 1 / 10) :
    ∀ k, inPolygon (asyncIter α k) ∧ (asyncIter α k).1 ≤ 817 / 160 ∧
      (783 / 160 : ℝ) ≤ 10 - (asyncIter α k).1 := by
  have hinv : ∀ k, inPolygon (asyncIter α k) := fun k =>
    Nat.rec (by dsimp [asyncIter, inPolygon]; norm_num)
      (fun n hn => (retrace_polygon_invariant_and_filippov hn (hα n).1 (hα n).2).1) k
  exact fun k => ⟨hinv k, retrace_polygon_bound (hinv k)⟩

/-! ### Positive companion: Common-effective-step affine commutation restores App. D step `(u.k+1)` -/

/-- Policy Bellman operator `(T^π Q)(s, a) = r(s, a) + γ ∑_{s', a'} P(s, a, s') π(s', a') Q(s', a')`. -/
def bellmanOp {S A : ℕ} (r : Fin S → Fin A → ℝ) (P : Fin S → Fin A → Fin S → ℝ)
    (π : Fin S → Fin A → ℝ) (γ : ℝ) (Q : Fin S → Fin A → ℝ) (s : Fin S) (a : Fin A) : ℝ :=
  r s a + γ * ∑ s', ∑ a', P s a s' * π s' a' * Q s' a'

/-- 2. Positive companion (Common-Effective-Step Lemma): any scalar effective step `α ∈ [0, 1]`
    commutes affinely with `T^π` and restores App. D step `(u.k+1)` verbatim. -/
theorem retrace_common_step_commutes {S A : ℕ}
    (r : Fin S → Fin A → ℝ) (P : Fin S → Fin A → Fin S → ℝ)
    (π : Fin S → Fin A → ℝ) (γ α : ℝ) (Q RQ Bxi : Fin S → Fin A → ℝ)
    (hα0 : 0 ≤ α)
    (hB : ∀ s a, Bxi s a ≤ bellmanOp r P π γ RQ s a - RQ s a) :
    let Qnext := fun s a => (1 - α) * Q s a + α * RQ s a
    (∀ s a, bellmanOp r P π γ Qnext s a =
      (1 - α) * bellmanOp r P π γ Q s a + α * bellmanOp r P π γ RQ s a) ∧
    (∀ s a, (1 - α) * (bellmanOp r P π γ Q s a - Q s a) + α * Bxi s a ≤
      bellmanOp r P π γ Qnext s a - Qnext s a) := by
  intro Qnext
  have hcomm : ∀ s a, bellmanOp r P π γ Qnext s a =
      (1 - α) * bellmanOp r P π γ Q s a + α * bellmanOp r P π γ RQ s a := by
    intro s a
    unfold bellmanOp
    have hsum :
        ∑ s', ∑ a', P s a s' * π s' a' * Qnext s' a' =
          (1 - α) * (∑ s', ∑ a', P s a s' * π s' a' * Q s' a') +
            α * (∑ s', ∑ a', P s a s' * π s' a' * RQ s' a') := by
      calc
        ∑ s', ∑ a', P s a s' * π s' a' * Qnext s' a'
            = ∑ s', ∑ a', ((1 - α) * (P s a s' * π s' a' * Q s' a') +
                α * (P s a s' * π s' a' * RQ s' a')) := by
                refine Finset.sum_congr rfl fun s' _ => Finset.sum_congr rfl fun a' _ => ?_
                dsimp only [Qnext]; ring
        _ = (∑ s', ∑ a', (1 - α) * (P s a s' * π s' a' * Q s' a')) +
              ∑ s', ∑ a', α * (P s a s' * π s' a' * RQ s' a') := by
                simp only [Finset.sum_add_distrib]
        _ = (1 - α) * (∑ s', ∑ a', P s a s' * π s' a' * Q s' a') +
              α * (∑ s', ∑ a', P s a s' * π s' a' * RQ s' a') := by
                simp only [← Finset.mul_sum]
    rw [hsum]
    ring
  refine ⟨hcomm, ?_⟩
  intro s a
  rw [hcomm s a]
  dsimp only [Qnext]
  have hstep := mul_le_mul_of_nonneg_left (hB s a) hα0
  linarith

end ComparatorChallenges.Retrace
