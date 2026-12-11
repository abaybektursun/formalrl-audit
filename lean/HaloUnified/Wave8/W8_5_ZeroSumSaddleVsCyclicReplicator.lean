import HaloUnified.Wave8.W8_1_CyclicTournamentAndGibbsMax
import Mathlib.Analysis.Calculus.FDeriv.Symmetric
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

/-!
# M5 — Symmetric Zero-Sum Regularized Saddle Uniqueness vs. Cyclic Replicator Non-Convergence

Pure game theory and dynamical systems on the 2-simplex `Δ_2`:
1. Cyclic skew-symmetric 3×3 payoff bilinear form `B(p, q) = p0*(q1 - q2) + p1*(q2 - q0) + p2*(q0 - q1)`
   vanishes on the diagonal (`B(p, p) = 0`) and at uniform `u = (1/3, 1/3, 1/3)`.
2. For every `τ > 0`, `u` is the unique symmetric `τ`-KL-regularized saddle equilibrium.
3. Without regularization, the cyclic replicator vector field `R(x, y) = (x*(x + 2*y - 1), y*(1 - 2*x - y))`
   has exact nonzero curl `-2 * (x + y) < 0` on `x > 0, y > 0` → NO `C^2` potential exists!
4. Every `C^1` solution `(x(t), y(t))` of `ẋ = R1(x, y), ẏ = R2(x, y)` conserves `V(t) = x(t) * y(t) * (1 - x(t) - y(t))`
   identically (`deriv V t = 0`).
5. By AM-GM (`x * y * (1 - x - y) < 1/27` off `(1/3, 1/3)`), no off-center orbit ever reaches `(1/3, 1/3)`.
-/

namespace PureMathWave8.M5

open scoped BigOperators
open PureMathWave8.M1

def cyclicBilinear (p q : Fin 3 → ℝ) : ℝ :=
  p 0 * (q 1 - q 2) + p 1 * (q 2 - q 0) + p 2 * (q 0 - q 1)

noncomputable def unif3 : Fin 3 → ℝ := fun _ => 1 / 3

theorem M5_1_SkewSymmetricZeroDiagonal (p : Fin 3 → ℝ) :
    cyclicBilinear p p = 0 ∧ cyclicBilinear p unif3 = 0 ∧ cyclicBilinear unif3 p = 0 := by
  refine ⟨?_, ?_, ?_⟩ <;> simp only [cyclicBilinear, unif3] <;> ring

theorem M5_2_RegularizedSaddleUniqueness {τ : ℝ} (hτ : 0 < τ)
    (p : Fin 3 → ℝ) (hp_pos : ∀ i, 0 < p i) (hp_sum : ∑ i : Fin 3, p i = 1) :
    cyclicBilinear p unif3 - τ * klDiv p unif3 ≤ 0 ∧
      (cyclicBilinear p unif3 - τ * klDiv p unif3 = 0 ↔ p = unif3) := by
  have h0 : cyclicBilinear p unif3 = 0 := (M5_1_SkewSymmetricZeroDiagonal p).2.1
  have hu_pos : ∀ i, 0 < unif3 i := fun _ => by
    unfold unif3
    norm_num
  have hu_sum : ∑ i : Fin 3, unif3 i = 1 := by
    rw [Fin.sum_univ_three]
    simp only [unif3]
    norm_num
  obtain ⟨hk, hiff⟩ := M1_4_FiniteKLNonnegAndZeroIff p unif3 hp_pos hu_pos hp_sum hu_sum
  rw [h0]
  constructor
  · linarith [mul_nonneg hτ.le hk]
  · constructor
    · intro h
      have h1 : τ * klDiv p unif3 = 0 := by linarith
      rcases mul_eq_zero.mp h1 with h2 | h2
      · exact absurd h2 hτ.ne'
      · exact hiff.mp h2
    · intro h
      rw [hiff.mpr h]
      ring

def replicatorField (z : ℝ × ℝ) : ℝ × ℝ :=
  (z.1 * (z.1 + 2 * z.2 - 1), z.2 * (1 - 2 * z.1 - z.2))

theorem M5_3_ReplicatorExactCurl (z : ℝ × ℝ) :
    deriv (fun x => (replicatorField (x, z.2)).2) z.1 -
      deriv (fun y => (replicatorField (z.1, y)).1) z.2 =
    -2 * (z.1 + z.2) := by
  have hA : HasDerivAt (fun x : ℝ => (replicatorField (x, z.2)).2) (-2 * z.2) z.1 :=
    (((((hasDerivAt_id z.1).const_mul 2).const_sub 1).sub_const z.2).const_mul z.2).congr_deriv
      (by ring)
  have hB : HasDerivAt (fun y : ℝ => (replicatorField (z.1, y)).1) (2 * z.1) z.2 :=
    (((((hasDerivAt_id z.2).const_mul 2).const_add z.1).sub_const 1).const_mul z.1).congr_deriv
      (by ring)
  rw [hA.deriv, hB.deriv]
  ring

lemma schwarz_curl {g1 g2 : ℝ × ℝ → ℝ} {z0 : ℝ × ℝ} {U : ℝ × ℝ → ℝ}
    (hU : ContDiffAt ℝ 2 U z0)
    (hev : ∀ᶠ z in nhds z0, fderiv ℝ U z (1, 0) = g1 z ∧ fderiv ℝ U z (0, 1) = g2 z) :
    deriv (fun x => g2 (x, z0.2)) z0.1 = deriv (fun y => g1 (z0.1, y)) z0.2 := by
  have hD : DifferentiableAt ℝ (fderiv ℝ U) z0 :=
    (hU.fderiv_right (m := 1) (by norm_num)).differentiableAt (by norm_num)
  have hsymm := (hU.isSymmSndFDerivAt (by simp)).eq
  have key : ∀ (v : ℝ × ℝ) (g : ℝ × ℝ → ℝ), (∀ᶠ z in nhds z0, fderiv ℝ U z v = g z) →
      HasFDerivAt g ((ContinuousLinearMap.apply ℝ ℝ v).comp (fderiv ℝ (fderiv ℝ U) z0)) z0 := by
    intro v g hg
    have h1 : HasFDerivAt (fun z => fderiv ℝ U z v)
        ((ContinuousLinearMap.apply ℝ ℝ v).comp (fderiv ℝ (fderiv ℝ U) z0)) z0 :=
      (ContinuousLinearMap.apply ℝ ℝ v).hasFDerivAt.comp z0 hD.hasFDerivAt
    exact h1.congr_of_eventuallyEq (hg.mono fun z hz => hz.symm)
  have k1 := key (1, 0) g1 (hev.mono fun z hz => hz.1)
  have k2 := key (0, 1) g2 (hev.mono fun z hz => hz.2)
  have p1 : HasDerivAt (fun x : ℝ => (x, z0.2)) ((1 : ℝ), (0 : ℝ)) z0.1 :=
    (hasDerivAt_id z0.1).prodMk (hasDerivAt_const z0.1 z0.2)
  have p2 : HasDerivAt (fun y : ℝ => (z0.1, y)) ((0 : ℝ), (1 : ℝ)) z0.2 :=
    (hasDerivAt_const z0.2 z0.1).prodMk (hasDerivAt_id z0.2)
  have d2 : HasDerivAt (fun x => g2 (x, z0.2)) _ z0.1 := k2.comp_hasDerivAt z0.1 p1
  have d1 : HasDerivAt (fun y => g1 (z0.1, y)) _ z0.2 := k1.comp_hasDerivAt z0.2 p2
  rw [d2.deriv, d1.deriv]
  simp only [ContinuousLinearMap.comp_apply, ContinuousLinearMap.apply_apply]
  exact hsymm _ _

theorem M5_4_ReplicatorNoC2Potential {z0 : ℝ × ℝ} (hpos : 0 < z0.1 + z0.2) :
    ¬ ∃ U : ℝ × ℝ → ℝ,
        ContDiffAt ℝ 2 U z0 ∧
        ∀ᶠ z in nhds z0,
          fderiv ℝ U z (1, 0) = (replicatorField z).1 ∧
          fderiv ℝ U z (0, 1) = (replicatorField z).2 := by
  rintro ⟨U, hU, hev⟩
  have h := schwarz_curl (g1 := fun z => (replicatorField z).1)
    (g2 := fun z => (replicatorField z).2) hU hev
  have e : -2 * (z0.1 + z0.2) = 0 :=
    (M5_3_ReplicatorExactCurl z0).symm.trans (sub_eq_zero.mpr h)
  linarith

theorem M5_5_ReplicatorConservedVolume {x y : ℝ → ℝ}
    (hx : ∀ t, HasDerivAt x (x t * (x t + 2 * y t - 1)) t)
    (hy : ∀ t, HasDerivAt y (y t * (1 - 2 * x t - y t)) t) (t : ℝ) :
    HasDerivAt (fun s => x s * y s * (1 - x s - y s)) 0 t := by
  have hxt := hx t
  have hyt := hy t
  have h : HasDerivAt (fun s => x s * y s * (1 - x s - y s))
      ((x t * (x t + 2 * y t - 1) * y t + x t * (y t * (1 - 2 * x t - y t))) * (1 - x t - y t) +
        x t * y t * (-(x t * (x t + 2 * y t - 1)) - y t * (1 - 2 * x t - y t))) t :=
    (hxt.mul hyt).mul ((hxt.const_sub 1).sub hyt)
  exact h.congr_deriv (by ring)

lemma amgm_eq {a b c : ℝ} (ha : 0 < a) (hb : 0 < b) (hc : 0 < c)
    (hs : a + b + c = 1) (hp : a * b * c = 1 / 27) : a = b ∧ b = c := by
  have key : (a + b + c) ^ 3 - 27 * (a * b * c) =
      (a + b + c) / 2 * ((a - b) ^ 2 + (b - c) ^ 2 + (c - a) ^ 2) +
        3 * (a * (b - c) ^ 2 + b * (c - a) ^ 2 + c * (a - b) ^ 2) := by ring
  rw [hs, hp] at key
  have n1 : 0 ≤ (a - b) ^ 2 + (b - c) ^ 2 + (c - a) ^ 2 := by positivity
  have t1 : 0 ≤ a * (b - c) ^ 2 := by positivity
  have t2 : 0 ≤ b * (c - a) ^ 2 := by positivity
  have t3 : 0 ≤ c * (a - b) ^ 2 := by positivity
  have z1 : a * (b - c) ^ 2 = 0 := by linarith
  have z3 : c * (a - b) ^ 2 = 0 := by linarith
  have e1 : (b - c) ^ 2 = 0 := by
    rcases mul_eq_zero.mp z1 with h | h
    · exact absurd h ha.ne'
    · exact h
  have e3 : (a - b) ^ 2 = 0 := by
    rcases mul_eq_zero.mp z3 with h | h
    · exact absurd h hc.ne'
    · exact h
  have f1 : b - c = 0 := by simpa using e1
  have f3 : a - b = 0 := by simpa using e3
  exact ⟨by linarith, by linarith⟩

theorem M5_6_UnregularizedNonConvergence {x y : ℝ → ℝ}
    (hx : ∀ t, HasDerivAt x (x t * (x t + 2 * y t - 1)) t)
    (hy : ∀ t, HasDerivAt y (y t * (1 - 2 * x t - y t)) t)
    (hx0 : 0 < x 0) (hy0 : 0 < y 0) (hz0 : 0 < 1 - x 0 - y 0)
    (hneq : x 0 ≠ 1 / 3 ∨ y 0 ≠ 1 / 3) :
    ∀ t : ℝ, ¬ (x t = 1 / 3 ∧ y t = 1 / 3) := by
  rintro t ⟨hxt, hyt⟩
  have hc : ∀ s, deriv (fun s => x s * y s * (1 - x s - y s)) s = 0 := fun s =>
    (M5_5_ReplicatorConservedVolume hx hy s).deriv
  have hdiff : Differentiable ℝ (fun s => x s * y s * (1 - x s - y s)) := fun s =>
    (M5_5_ReplicatorConservedVolume hx hy s).differentiableAt
  have hconst := is_const_of_deriv_eq_zero hdiff hc t 0
  simp only [hxt, hyt] at hconst
  obtain ⟨hab, hbc⟩ := amgm_eq hx0 hy0 hz0 (by ring) (by linarith)
  rcases hneq with h | h
  · exact h (by linarith)
  · exact h (by linarith)

end PureMathWave8.M5
