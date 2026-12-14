import Mathlib

namespace ComparatorChallenges.PairwiseLOOLowerBound

/-!
Exact deterministic adaptive query complexity (`2K - 3`) for pairwise leave-one-out (LOO)
tournament score differentials, paired with the exact 2-query randomized unbiased separation.

Scope: noise-free exact pairwise entry queries `(a, b) ↦ P a b` on valid skew-symmetric
tournaments (`P a b + P b a = 1`, `P a b ∈ [0, 1]`). Deterministic exact computation for any
distinct pair `(i, j)` (`K ≥ 2`) requires and achieves exactly `2K - 3` queries on every valid
input (even adaptively via arbitrary real-branching decision trees), whereas relaxing deterministic
exactness to randomized unbiasedness drops the query count to 2 uniformly sampled entries for all
`K ≥ 2` (strictly below `2K - 3` whenever `K ≥ 3`).
-/

/-- Skew-symmetric pairwise win-rate matrix condition `P a b + P b a = 1`. -/
def IsSkewTournament {K : ℕ} (P : Fin K → Fin K → ℝ) : Prop :=
  ∀ a b : Fin K, P a b + P b a = 1

/-- Valid `[0, 1]`-valued skew-symmetric probability tournament. -/
def ValidTournament {K : ℕ} (P : Fin K → Fin K → ℝ) : Prop :=
  IsSkewTournament P ∧ ∀ a b : Fin K, 0 ≤ P a b ∧ P a b ≤ 1

/-- Leave-one-out row mean `P̄_i = (K - 1)⁻¹ ∑_{m ≠ i} P i m`. -/
noncomputable def looRowMean {K : ℕ} (P : Fin K → Fin K → ℝ) (i : Fin K) : ℝ :=
  (∑ m ∈ Finset.univ.erase i, P i m) / ((K : ℝ) - 1)

/-- Exact leave-one-out pairwise score differential `P̄_i - P̄_j`. -/
noncomputable def looDiff {K : ℕ} (P : Fin K → Fin K → ℝ) (i j : Fin K) : ℝ :=
  looRowMean P i - looRowMean P j

/-- The `2K - 3` unordered (upper-triangular) comparison pairs incident to `i` or `j`. -/
def starPairs {K : ℕ} (i j : Fin K) : Finset (Fin K × Fin K) :=
  Finset.univ.filter (fun p : Fin K × Fin K =>
    p.1 < p.2 ∧ (p.1 = i ∨ p.1 = j ∨ p.2 = i ∨ p.2 = j))

/-- Deterministic adaptive pairwise comparison algorithm (real-branching decision tree):
    either halt and output a real value, or query an ordered entry `(a, b)` and branch
    arbitrarily on the revealed value `P a b`. -/
inductive QAlg (K : ℕ) : Type
  | answer (r : ℝ) : QAlg K
  | query (a b : Fin K) (next : ℝ → QAlg K) : QAlg K

/-- Output returned by decision tree `alg` on tournament `P`. -/
noncomputable def QAlg.run {K : ℕ} (alg : QAlg K) (P : Fin K → Fin K → ℝ) : ℝ :=
  QAlg.rec (fun r => r) (fun a b _ ih => ih (P a b)) alg

/-- Ordered list of pairwise entries queried by `alg` along its execution on `P`. -/
noncomputable def QAlg.asked {K : ℕ} (alg : QAlg K) (P : Fin K → Fin K → ℝ) : List (Fin K × Fin K) :=
  QAlg.rec (fun _ => []) (fun a b _ ih => (a, b) :: ih (P a b)) alg

/-- 1. Exact `2K - 3` deterministic adaptive query lower bound (`∀ K ≥ 2`, `i ≠ j`):
    any deterministic adaptive decision tree `alg : QAlg K` outputting exact `looDiff P i j`
    on every valid tournament `P` must, on EVERY valid input `P`, query every one of the
    `2K - 3` unordered star pairs `p ∈ starPairs i j` in at least one orientation, and hence
    make at least `2K - 3` queries. -/
theorem deterministic_adaptive_loo_query_lower_bound {K : ℕ} {i j : Fin K} (hij : i ≠ j)
    (alg : QAlg K)
    (hexact : ∀ P : Fin K → Fin K → ℝ, ValidTournament P → alg.run P = looDiff P i j)
    (P : Fin K → Fin K → ℝ) (hP : ValidTournament P) :
    2 ≤ K ∧
    (starPairs i j).card = 2 * K - 3 ∧
    (∀ p ∈ starPairs i j, p ∈ alg.asked P ∨ p.swap ∈ alg.asked P) ∧
    2 * K - 3 ≤ (alg.asked P).length := by
  sorry

/-- 2. Exact `2K - 3` deterministic tightness and round-robin query savings:
    (i) `starPairs i j` has exact cardinality `2K - 3` and determines `looDiff P i j` on all
        skew-symmetric tournaments;
    (ii) there exists a deterministic algorithm `alg : QAlg K` that outputs exact `looDiff P i j`
         on every skew-symmetric tournament (hence every valid tournament) using exactly
         `2K - 3` queries on every input;
    (iii) for all `K ≥ 4`, `2K - 3` is strictly smaller than the full `K(K - 1) / 2` round-robin. -/
theorem deterministic_adaptive_loo_query_tight {K : ℕ} {i j : Fin K} (hij : i ≠ j) :
    (starPairs i j).card = 2 * K - 3 ∧
    (∀ P P' : Fin K → Fin K → ℝ, IsSkewTournament P → IsSkewTournament P' →
      (∀ q ∈ starPairs i j, P q.1 q.2 = P' q.1 q.2) → looDiff P i j = looDiff P' i j) ∧
    (∃ alg : QAlg K,
      (∀ P : Fin K → Fin K → ℝ, IsSkewTournament P → alg.run P = looDiff P i j) ∧
      ∀ P : Fin K → Fin K → ℝ, (alg.asked P).length = 2 * K - 3) ∧
    (4 ≤ K → 2 * K - 3 < K * (K - 1) / 2) := by
  sorry

/-- 3. Exact 2-query randomized unbiased separation:
    for all `K ≥ 2`, ANY matrix `P : Fin K → Fin K → ℝ`, and any `i j : Fin K`, drawing
    `m ≠ i` and `m' ≠ j` independently and uniformly (2 pairwise entry queries `P i m`, `P j m'`)
    yields an exact unbiased estimator of `looDiff P i j`; for all `K ≥ 3`, `2 < 2K - 3`,
    separating randomized unbiased estimation from deterministic exact computation. -/
theorem randomized_two_query_unbiased_separation {K : ℕ} (hK : 2 ≤ K)
    (P : Fin K → Fin K → ℝ) (i j : Fin K) :
    (∑ m ∈ Finset.univ.erase i, ∑ m' ∈ Finset.univ.erase j, (P i m - P j m')) /
        (((K : ℝ) - 1) * ((K : ℝ) - 1)) = looDiff P i j ∧
    (3 ≤ K → 2 < 2 * K - 3) := by
  sorry

end ComparatorChallenges.PairwiseLOOLowerBound
