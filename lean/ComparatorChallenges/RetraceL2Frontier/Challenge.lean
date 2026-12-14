import Mathlib

/-!
# Retrace / Trace-Cut `ℓ2(d_π)` Contraction Frontier

Sharp uniform `ℓ2(d)` contraction thresholds for the finite-horizon off-policy trace-cut
operator `T_c V = V + ∑_{t < L} (γ P_c)^t (b + γ P V - V)` on a finite state space `Fin S`,
where `P` is a row-stochastic target Bellman transition kernel, `0 ≤ P_c ≤ P` is any admissible
trace-cut kernel, and `d` satisfies `d ᵥ* P = d`.

Important modeling scope:
- The weighting `d` is the stationary distribution `d = d_π` of the target Bellman kernel `P`
  (`d ᵥ* P = d`), NOT an arbitrary off-policy behavior distribution `d_μ`.
- Contrasting with Touati et al. (ICML 2018), who showed divergence of Retrace under linear
  function approximation (`Π_d T_c`), these theorems show that the pure tabular trace-cut
  operator `T_c` itself already fails `ℓ2(d_π)` contraction as soon as `∑_{t=1}^L γ^{2t} ≥ 1`
  (giving strict contraction for each fixed finite horizon `L ≥ 1` iff `2 γ² ≤ 1`, i.e.,
  `|γ| ≤ 1 / √2`, where `ρ_L = √(1 - 2^{-L}) → 1` at `|γ| = 1 / √2`; a single horizon-uniform
  contraction factor `ρ < 1` across all `L` requires the strict inequality `2 γ² < 1`), while
  remaining a `γ`-contraction in unweighted `ℓ∞` for every admissible cut.
-/

namespace ComparatorChallenges.RetraceL2Frontier

open Matrix

noncomputable section

/-- Row-stochasticity of a transition kernel `P` on `Fin S`. -/
def IsStochastic {S : ℕ} (P : Matrix (Fin S) (Fin S) ℝ) : Prop :=
  (∀ s s', 0 ≤ P s s') ∧ ∀ s, ∑ s', P s s' = 1

/-- Admissible trace-cut kernel: `0 ≤ Pc ≤ P` entrywise (equivalently `Pc = c ∘ P` with
    trace-cut weights `c s s' ∈ [0, 1]`). -/
def IsCut {S : ℕ} (P Pc : Matrix (Fin S) (Fin S) ℝ) : Prop :=
  ∀ s s', 0 ≤ Pc s s' ∧ Pc s s' ≤ P s s'

/-- Multi-step trace-cut operator `T_c V = V + ∑_{t < L} (γ Pc)^t (b + γ P V - V)`. -/
def traceCutOp {S : ℕ} (γ : ℝ) (P Pc : Matrix (Fin S) (Fin S) ℝ) (L : ℕ) (b V : Fin S → ℝ) :
    Fin S → ℝ :=
  V + ∑ t ∈ Finset.range L, ((γ • Pc) ^ t) *ᵥ (b + γ • (P *ᵥ V) - V)

/-- Squared `d`-weighted `ℓ2` norm `‖V‖²_{2,d} = ∑_s d s * V s ^ 2`. -/
def sqNorm {S : ℕ} (d V : Fin S → ℝ) : ℝ :=
  ∑ s, d s * V s ^ 2

/-- The `d`-weighted `ℓ2` norm `‖V‖_{2,d} = √(∑_s d s * V s ^ 2)`. -/
def l2Norm {S : ℕ} (d V : Fin S → ℝ) : ℝ :=
  Real.sqrt (sqNorm d V)

/-- Lipschitz predicate for `F` in the `d`-weighted `ℓ2` norm. -/
def IsL2Lipschitz {S : ℕ} (d : Fin S → ℝ) (ρ : ℝ) (F : (Fin S → ℝ) → (Fin S → ℝ)) : Prop :=
  ∀ V1 V2, l2Norm d (F V1 - F V2) ≤ ρ * l2Norm d (V1 - V2)

/-- The `u`-weighted sup norm `‖V‖_{∞,u} = max_s |V s| / u s` (`0` if `S = 0`). -/
def wSupNorm {S : ℕ} (u V : Fin S → ℝ) : ℝ :=
  ⨆ s, |V s| / u s

/-- Lipschitz predicate for `F` in the `u`-weighted sup norm. -/
def IsWSupLipschitz {S : ℕ} (u : Fin S → ℝ) (ρ : ℝ) (F : (Fin S → ℝ) → (Fin S → ℝ)) : Prop :=
  ∀ V1 V2, wSupNorm u (F V1 - F V2) ≤ ρ * wSupNorm u (V1 - V2)

/-- Worst-case squared `ℓ2(d_π)` modulus `c_L(γ) = ∑_{t=1}^L γ^{2t}` across admissible cuts. -/
def l2Const (γ : ℝ) (L : ℕ) : ℝ :=
  ∑ t ∈ Finset.range L, (γ ^ 2) ^ (t + 1)

/-- Explicit 2-state primitive target chain `P = [[1/10, 9/10], [9/10, 1/10]]`. -/
def cexP : Matrix (Fin 2) (Fin 2) ℝ :=
  !![1 / 10, 9 / 10; 9 / 10, 1 / 10]

/-- Explicit `0/1` cut kernel `Pc = [[0, 9/10], [0, 1/10]]` (cutting on entering state `0`). -/
def cexPc : Matrix (Fin 2) (Fin 2) ℝ :=
  !![0, 9 / 10; 0, 1 / 10]

/-- Unique stationary distribution `d = (1/2, 1/2)` of `cexP` (`cexD ᵥ* cexP = cexD`). -/
def cexD : Fin 2 → ℝ :=
  ![1 / 2, 1 / 2]

/-- 1. Fixed-horizon uniform `ℓ2(d_π)` contraction frontier:
    for fixed discount `γ` and horizon `L ≥ 1`, the tabular trace-cut operator `T_c` is a strict
    `ℓ2(d)` contraction across all irreducible row-stochastic target kernels `P`, their positive
    stationary distributions `d` (`d ᵥ* P = d`, NOT arbitrary behavior distributions `d_μ`), and
    all admissible trace cuts `0 ≤ Pc ≤ P` if and only if `∑_{t=1}^L γ^{2t} < 1`. -/
theorem l2_uniform_strict_contraction_iff (γ : ℝ) {L : ℕ} (hL : 1 ≤ L) :
    (∀ (S : ℕ) (P Pc : Matrix (Fin S) (Fin S) ℝ) (d b : Fin S → ℝ),
        IsStochastic P → P.IsIrreducible → IsCut P Pc → (∀ s, 0 < d s) → ∑ s, d s = 1 →
        d ᵥ* P = d → ∃ ρ < 1, IsL2Lipschitz d ρ (traceCutOp γ P Pc L b)) ↔
      l2Const γ L < 1 := by
  sorry

/-- 2. All-finite-horizons `ℓ2(d_π)` strict-contraction frontier (`|γ| ≤ 1 / √2`):
    for EVERY fixed finite horizon `L ≥ 1`, the tabular trace-cut operator `T_c` admits a strict
    `ℓ2(d)` contraction factor `ρ_L < 1` across all irreducible row-stochastic target kernels `P`
    with target stationary distribution `d` (`d ᵥ* P = d`) and all admissible cuts `0 ≤ Pc ≤ P`
    if and only if `2 * γ^2 ≤ 1`.
    Note on quantifier order: at the boundary `2 * γ^2 = 1` (`|γ| = 1 / √2`), each fixed finite
    horizon `L ≥ 1` contracts strictly with `ρ_L = √(1 - 2^{-L}) < 1` (`ρ_L → 1` as `L → ∞`),
    whereas a single horizon-uniform contraction factor `ρ < 1` requires strict `2 * γ^2 < 1`. -/
theorem l2_uniform_all_horizons_iff (γ : ℝ) :
    (∀ (L : ℕ), 1 ≤ L → ∀ (S : ℕ) (P Pc : Matrix (Fin S) (Fin S) ℝ) (d b : Fin S → ℝ),
        IsStochastic P → P.IsIrreducible → IsCut P Pc → (∀ s, 0 < d s) → ∑ s, d s = 1 →
        d ᵥ* P = d → ∃ ρ < 1, IsL2Lipschitz d ρ (traceCutOp γ P Pc L b)) ↔
      2 * γ ^ 2 ≤ 1 := by
  sorry

/-- 3. Explicit 2-state primitive separation between `ℓ2(d_π)` expansion and `ℓ∞` contraction:
    for `cexP = [[1/10, 9/10], [9/10, 1/10]]`, `cexPc = [[0, 9/10], [0, 1/10]]`, target
    stationary distribution `cexD = (1/2, 1/2)` (`cexD ᵥ* cexP = cexD`), `γ = 9/10`, and `L = 2`:
    - `cexP` is stochastic and primitive, `cexD` is strictly positive, sums to `1`, and is
      stationary for `cexP`, and `cexPc` is an admissible cut;
    - For every offset `b : Fin 2 → ℝ`, the pure tabular operator `T_c` expands `V1 = (1, 0)` vs
      `V2 = 0` from squared `ℓ2(d_π)` norm `1/2` to `66808881/100000000`, so every `ℓ2(d_π)`
      Lipschitz constant satisfies `23/20 < ρ` (contrasting with Touati et al., ICML 2018, where
      divergence arose from linear function-approximation projection);
    - Simultaneously, the same operator contracts in unweighted `ℓ∞` with Lipschitz constant `9/10`
      and exact `ℓ∞` modulus `891/1000`. -/
theorem exists_l2_expansion_with_sup_contraction :
    IsStochastic cexP ∧
    cexP.IsPrimitive ∧
    (∀ s, 0 < cexD s) ∧
    (∑ s, cexD s = 1) ∧
    cexD ᵥ* cexP = cexD ∧
    IsCut cexP cexPc ∧
    ∀ b : Fin 2 → ℝ,
      sqNorm cexD (traceCutOp (9 / 10) cexP cexPc 2 b ![1, 0] -
          traceCutOp (9 / 10) cexP cexPc 2 b 0) = 66808881 / 100000000 ∧
      sqNorm cexD ((![1, 0] : Fin 2 → ℝ) - 0) = 1 / 2 ∧
      (∀ ρ : ℝ, IsL2Lipschitz cexD ρ (traceCutOp (9 / 10) cexP cexPc 2 b) → 23 / 20 < ρ) ∧
      IsWSupLipschitz (1 : Fin 2 → ℝ) (9 / 10) (traceCutOp (9 / 10) cexP cexPc 2 b) ∧
      IsLeast {ρ : ℝ | IsWSupLipschitz (1 : Fin 2 → ℝ) ρ (traceCutOp (9 / 10) cexP cexPc 2 b)}
        (891 / 1000) := by
  sorry

end

end ComparatorChallenges.RetraceL2Frontier
