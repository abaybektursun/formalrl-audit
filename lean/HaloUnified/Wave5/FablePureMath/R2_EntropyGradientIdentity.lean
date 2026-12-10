import HaloUnified.Wave5.FablePureMath.R2_Core

/-!
# R2.3 — Exact Shannon Entropy Derivative & Unbiased Score-Identity

Pure multivariable calculus on finite probability spaces:
1. Exact derivative of Shannon entropy `H(p_θ) = - ∑ ω, p_θ(ω) log p_θ(ω)`:
   `fderiv ℝ (fun θ' => shannonEntropy (p θ')) θ = - ∑ ω, (p θ ω * (Real.log (p θ ω) + shannonEntropy (p θ))) • scoreFn p θ ω`.
2. Exact expectation of the centered log-probability score estimator
   `E_p[-(log p(ω) + H(p)) • ∇ log p(ω)] = ∇ H(p_θ)`.
3. Exact conservative derivative of entropy-regularized payoff `J(θ) + β * H(p_θ)` with
   `0` exterior derivative (exact `C^2` potential).
-/

namespace PureMathWave5.R2

open scoped BigOperators Topology

/-- Exact derivative of Shannon entropy on any finite outcome space `Ω` and normed space `E`. -/
theorem R2_3_ShannonEntropyFderiv {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    (p : E → Ω → ℝ) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    fderiv ℝ (fun θ' => shannonEntropy (p θ')) θ =
      - ∑ ω : Ω, (p θ ω * (Real.log (p θ ω) + shannonEntropy (p θ))) • scoreFn p θ ω := by
  exact shannonEntropy_fderiv_centered hpos hdiff hsum

/-- Exact derivative of regularized scalar functional `U_β(θ) = E_p[R] + β * H(p_θ)`. -/
theorem R2_3_EntropyRegularizedFderiv {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    (p : E → Ω → ℝ) (R : Ω → ℝ) (β : ℝ) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    fderiv ℝ (fun θ' => expectedVal (p θ') R + β * shannonEntropy (p θ')) θ =
      ∑ ω : Ω, (p θ ω * (R ω - expectedVal (p θ) R - β * (Real.log (p θ ω) + shannonEntropy (p θ)))) •
        scoreFn p θ ω := by
  have hJ := expectedVal_hasFDerivAt R hpos hdiff
  have hH := shannonEntropy_hasFDerivAt_score hpos hdiff hsum
  have hS0 : ∑ ω : Ω, p θ ω • scoreFn p θ ω = 0 := expected_score_eq_zero hpos hdiff hsum
  have hU : HasFDerivAt (fun θ' => expectedVal (p θ') R + β * shannonEntropy (p θ'))
      (∑ ω : Ω, (p θ ω * R ω) • scoreFn p θ ω +
        β • ∑ ω : Ω, (p θ ω * (-Real.log (p θ ω))) • scoreFn p θ ω) θ :=
    hJ.add (hH.const_mul β)
  have hkey : ∑ ω : Ω, (p θ ω * (R ω - expectedVal (p θ) R -
        β * (Real.log (p θ ω) + shannonEntropy (p θ)))) • scoreFn p θ ω =
      ∑ ω : Ω, (p θ ω * R ω) • scoreFn p θ ω +
        β • ∑ ω : Ω, (p θ ω * (-Real.log (p θ ω))) • scoreFn p θ ω -
      (expectedVal (p θ) R + β * shannonEntropy (p θ)) • ∑ ω : Ω, p θ ω • scoreFn p θ ω := by
    rw [Finset.smul_sum, Finset.smul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun ω _ => ?_
    rw [smul_smul, smul_smul, ← add_smul, ← sub_smul]
    congr 1
    ring
  rw [hU.fderiv, hkey, hS0, smul_zero, sub_zero]

end PureMathWave5.R2
