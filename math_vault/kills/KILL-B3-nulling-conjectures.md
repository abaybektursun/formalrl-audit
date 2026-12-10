# KILL-B3 — conjectures about polar orthogonalisation under double-sided nulling that are false

Parent problem: B3 (`theorems/THM-B3-polar-double-sided-nulling.md`). Recorded by `math-swarm-2-minimax-bilinear`.
Executable counterexamples: `python kills/kill_b3_counterexamples.py` (about 1 s; one function per entry, exits non-zero
if a counterexample stops working), plus the pytest nodes of `verify/test_thm_b3_polar_double_sided_nulling.py`.
Notation: `P_U = I − U_kU_kᵀ`, `P_V = I − V_kV_kᵀ`, `H = U_⊥ᵀGV_⊥`, `Q̃ = Polar(P_UGP_V)`.

| id | conjecture (dead) | counterexample | measured |
|---|---|---|---|
| B3-K1 | Post-projection `N = P_U Polar(G) P_V` equals `Q̃` (or at least is a partial isometry) | Random `6×9`, `k = 2`: `σ(N)` = `{0^k, 1^{m−2k}, √(1−s_j²)}` with `s = σ(P_U Polar(G) V_k)`, `‖N − Q̃‖₂ > 10⁻²`. Even when `N` *is* a rank-`(m−k)` partial isometry (`V_k ⊥ row G`) it differs from `Q̃` unless `range U_k` is invariant under `GGᵀ` (THM-B3 T4.3) | `k1_…` |
| B3-K2 | Full row rank of `G` implies full row rank of `H` | `G = [I₂ 0]`, `U_k = e₁`, `V_k = e₂`: `P_UGP_V = 0` | `k2_…` |
| B3-K3 | `Q̃` is the nearest constrained partial isometry (any rank) to `G` | `G = diag(3, 0.2)`, `U_k = V_k = e₁`: `‖G − Q̃‖²_F = 9.64` but the feasible `Q = 0` gives `9.04`; the nearest one is the truncated polar factor keeping `σ_i(H) > 1/2` | `k3_…` |
| B3-K4 | The fused four-term projection is cheaper than two one-sided passes | `10kmn + 4k²m` (as written) and `8kmn + 4k²m` (regrouped) vs `8kmn`; the FLOP argmin is the left-reduced form | `k4_…` |
| B3-K5 | The chain cotangent `X̄₀` is nulled by itself | `‖U_kᵀX̄₀‖₂ = 124` (`6×9`, `k = 2`, three tuned quintic stages); only `P_U X̄₀ P_V` is nulled | `k5_…` |
| B3-K6 | A small forward error of the chain implies a small adjoint error | `f = p∘p∘…` with `p = (3.4445, −4.7750, 2.0315)`: `max|f − 1| = 0.318` on the converged set while `max|f'| = 33` (`T = 3`) / 85 (`T = 5`); the adjoint gap is governed by `max|f'|` (THM-B3 T7.6) | `k6_…` |
| B3-K7 | Pre-project once and iterate in ambient coordinates in the (1,8,7) engine | Rigorous THM-B1 `S_R` chain, `(m,n,k) = (20,68,4)`, `ρ₀ = 0.2`: the 4 structural zeros grow `3.0·10⁻³ → 1.2·10⁻¹` in 6 stages (rate `p'(0) = c₁`), while reduced coordinates keep `‖U_kᵀQ‖₂ = 5·10⁻¹⁶` and orthogonality `4.5·10⁻⁶` | `k7_…` |
