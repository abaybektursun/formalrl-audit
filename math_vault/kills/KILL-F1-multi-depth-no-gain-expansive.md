# KILL-F1 (K3): three supervised depths strictly beat the best two-depth weighting for every Lipschitz constant, including `Lambda >= 1`

*Status:* kill, registered by coordinator `math-swarm-3-stochastic-dynamical` (problem F1, Part B, Thm B5 / Cor B3).
*Reproduction:* self-contained script below (symbolic certificate + explicit extremal orbits + random sanity check, about 3 s, exit 0).
*Theorem document:* `theorems/THM-F1-contractivity-extrapolation-halting.md`, Part B §3–4.

## False statement
Lead's heuristic when the problem was split up: "multi-depth supervision helps only for contractions; for `Lambda >= 1`
(non-expansive or expansive blocks) no weighting of three or more depths has a smaller worst-case extrapolation error than
the best weighting of the last two depths".

Setting: `Phi` is `Lambda`-Lipschitz on a Hilbert space, `d_l` is the distance of iterate `l` to the target, the training
constraint is `sum_l w_l d_l^2 <= eps^2`, and the quantity is the worst case of `d_{P+k}` over all admissible maps and orbits.

## Counterexample (exact, `k = 1`, every `Lambda > 0`)
* **Best two-depth value is `eps (1 + 2 Lambda)`** (Thm B1, tight): the affine map `x -> Lambda x + t` on the real line
  realises `d_{P+1} = (1 + Lambda) d_P + Lambda d_{P-1}`, so every split `(w_{P-1}, w_P)` has worst case
  `eps sqrt((1+Lambda)^2/w_P + Lambda^2/w_{P-1}) >= eps (1 + 2 Lambda)`. Non-adjacent pairs are worse
  (for `Lambda >= 1` infinite, Part B Prop B7).
* **Three depths guarantee `eps sqrt(1 + 4 Lambda^2)`** with `w proportional to (Lambda^2, Lambda^2, 1 + 2 Lambda^2)` on depths
  `P-2, P-1, P`: the identity
  `Lambda^2|u_1|^2 + Lambda^2|u_2|^2 + (1+2Lambda^2)|u_3|^2 - |u_4|^2 = (Lambda^2/2)|u_1+u_3|^2 + |u_4 - Lambda^2 u_2 - (1+Lambda^2) u_3|^2/(2 Lambda^2) + (1/2)(Lambda^2|u_1-u_3|^2 - |u_2-u_4|^2) + mu (Lambda^2|u_2-u_3|^2 - |u_3-u_4|^2)`,
  `mu = (1+Lambda^2)/(2 Lambda^2)`, has non-negative terms for every `Lambda`-Lipschitz orbit.
* `(1 + 2 Lambda)^2 - (1 + 4 Lambda^2) = 4 Lambda > 0`. At `Lambda = 1`: `sqrt 5 = 2.236` against `3`.

The value `sqrt(1 + 4 Lambda^2)` is attained by a planar similarity (Part B Thm B5), so the three-depth weights are optimal.

## Further statements refuted in Part B (recorded here, not registered separately)
* "A bound `d_0 <= D` on the initial distance makes terminal-only extrapolation finite": false for `Lambda >= 1` whenever
  `P` does not divide `k` (Part B Thm B6(b2): rotation of order `P` about a far centre).
* "The terminal-only worst case with bound `D` is `max_zeta |eps + (D + eps) R(zeta)|`": false (relative gap up to `3e-3`
  against the SDP); the phase of `u_0` must be optimised (Part B §5, Remark (ii)).
* "Optimal weights are geometric in depth": false; they are non-monotone and can vanish exactly
  (e.g. `P = 3, k = 2, Lambda = 1`: `w ≈ (0.333, 0, 0.667)`, exact zero on the middle depth by Part B Thm B4).

## Reproduction (self-contained; source copy `scratch/coord-3/kills-lead/kill_f1_multidepth.py`)
```python
# KILL: "for Lambda >= 1, supervising three depths cannot beat the best two-depth weighting" (worst-case extrapolation).
# Setting: Phi is Lambda-Lipschitz on a Hilbert space, target y*, u_l = (iterate at depth l) - y*, d_l = |u_l|.
# Training constraint sum_l w_l d_l^2 <= eps^2 over the supervised depths; worst-case error at depth P+1 (k = 1).
import numpy as np
import sympy as sp

# (1) Three depths P-2, P-1, P with w proportional to (L^2, L^2, 1+2L^2): exact certificate (identity checked symbolically)
L = sp.symbols('L', positive=True)
U = [sp.Matrix(sp.symbols(f'u{i}_1:4')) for i in range(1, 5)]          # u1..u4 = depths P-2, P-1, P, P+1, in R^3
n2 = lambda v: (v.T * v)[0]
mu = (1 + L**2) / (2 * L**2)
lhs = L**2 * n2(U[0]) + L**2 * n2(U[1]) + (1 + 2 * L**2) * n2(U[2]) - n2(U[3])
rhs = (L**2 / 2 * n2(U[0] + U[2])                                       # >= 0
       + n2(U[3] - L**2 * U[1] - (1 + L**2) * U[2]) / (2 * L**2)        # >= 0
       + sp.Rational(1, 2) * (L**2 * n2(U[0] - U[2]) - n2(U[1] - U[3]))  # >= 0: Lipschitz on the pair (P-2, P)
       + mu * (L**2 * n2(U[1] - U[2]) - n2(U[2] - U[3])))               # >= 0: Lipschitz on the pair (P-1, P)
assert sp.expand(lhs - rhs) == 0
print("certificate identity holds symbolically  =>  d_{P+1}^2 <= (1+4L^2) * sum_l w_l d_l^2,  w = (L^2, L^2, 1+2L^2)/(1+4L^2)")

# (2) Every two-depth weighting (w_{P-1}, w_P) has worst case >= eps*(1+2L): the 1-D affine map x -> L x + t realises
#     u_{P+1} = (1+L) u_P - L u_{P-1}; with u_P = alpha >= 0, u_{P-1} = -beta <= 0 the error is (1+L) alpha + L beta.
def two_depth_worst(Lam, wP, eps=1.0):
    a, b = 1 + Lam, Lam
    return eps * np.sqrt(a * a / wP + b * b / (1 - wP))                # max of a*alpha + b*beta on the ellipse

for Lam in (1.0, 1.5, 3.0, 10.0):
    grid = np.linspace(1e-4, 1 - 1e-4, 200001)
    best2 = two_depth_worst(Lam, grid).min()
    three = np.sqrt(1 + 4 * Lam**2)
    # explicit 1-D orbit attaining the two-depth value at the optimal split w_P = a/(a+b)
    a, b = 1 + Lam, Lam; wP = a / (a + b)
    alpha, beta = a / wP / np.sqrt(a * a / wP + b * b / (1 - wP)), b / (1 - wP) / np.sqrt(a * a / wP + b * b / (1 - wP))
    t = alpha - Lam * (-beta)                                           # Phi(x) = Lam x + t maps u_{P-1} -> u_P
    assert abs(wP * alpha**2 + (1 - wP) * beta**2 - 1) < 1e-12
    assert abs((Lam * alpha + t) - (a * alpha + b * beta)) < 1e-12
    print(f"Lambda={Lam:5.1f}: best two-depth worst case = {best2:.6f} (= 1+2L = {1 + 2 * Lam:.6f});  "
          f"three-depth weights guarantee sqrt(1+4L^2) = {three:.6f}")
    assert abs(best2 - (1 + 2 * Lam)) < 1e-6 and three < best2 - 0.1

# (3) Sanity: random linear Lambda-Lipschitz maps (with translation) never violate the three-depth guarantee
rng = np.random.default_rng(0)
worst_ratio = 0.0
for _ in range(20000):
    Lam = float(np.exp(rng.uniform(-1, 1.5))); d = 4
    M = rng.standard_normal((d, d)); M *= Lam / np.linalg.norm(M, 2)
    x = rng.standard_normal(d); t = rng.standard_normal(d); ystar = rng.standard_normal(d) * rng.uniform(0, 3)
    orb = [x]
    for _ in range(3):
        orb.append(M @ orb[-1] + t)
    u = [o - ystar for o in orb]
    w = np.array([Lam**2, Lam**2, 1 + 2 * Lam**2]) / (1 + 4 * Lam**2)
    loss = sum(wi * float(ui @ ui) for wi, ui in zip(w, u[:3]))
    worst_ratio = max(worst_ratio, float(u[3] @ u[3]) / ((1 + 4 * Lam**2) * loss))
print(f"random affine maps: max d_(P+1)^2 / ((1+4L^2) * loss) = {worst_ratio:.6f} (must be <= 1)")
assert worst_ratio <= 1 + 1e-9
print("KILL CONFIRMED")
```
