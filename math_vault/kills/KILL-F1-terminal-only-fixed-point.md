# KILL-F1 (K7): zero terminal loss at depth 3 says nothing about depths 4, 6, 8; zero loss at two consecutive depths gives a fixed point but not a stable one

*Status:* kill written by the coord-3 adversarial counterexample hunter (`math-swarm-3-stochastic-dynamical`), 2026-12-03. Reproduction verified: script below, exit 0, 3.5s.

Map: `u_{l+1} = Phi(u_l) = Pi(u_l + F(u_l))`, `Pi(x) = sqrt(d) x/|x|`.

## False statements
(1) "Zero terminal loss at depth `P_train = 3` implies bounded/small error at `P_eval` in {4, 6, 8}."
(2) "Zero loss at depths P-1 and P implies the target is a STABLE fixed point."

## Counterexamples
**(A1) Maximal error, exact.** `F(u) = -2u` (so `Phi(u) = -u`), any d; d = 4, `u_0 = (1,1,1,1)`, target `u* = -u_0`.
`|u_P - u*| = (4, 0, 4, 0, 4, 0, 4, 0, 4)` for `P = 0..8`: loss 0 at depth 3, and the error at depths 4, 6, 8 equals the
sphere diameter `2 sqrt(d) = 4`, the largest value any point of the sphere can have. "Bounded" is vacuous (compactness)
and "small" is false.

**(A2) Any error profile.** d = 2, `u + F(u) = Rot(phi) u`, target `u_3`: `error(P) = 2 sqrt(2) |sin((P-3) phi / 2)|`;
e.g. `phi = pi/2`: 0.7071 of the diameter at depths 4, 6 and 8.

**(A3) Generic, not pathological.** d = 3, linear `F(u) = A u` fitted from random initialisation to depth-3 terminal loss
< 1e-9 (300/300 fits succeed): median error / diameter = 0.40 (P=4), 0.65 (P=6), 0.54 (P=8); 80-82% of the fits have
error > 10% of the diameter. Terminal-only supervision generically selects a transient, not a fixed point.

**(B) Fixed point: yes. Stable: no.** d = 2 with complex notation, `F(u) = u^2/sqrt(2) - u` (so `u + F(u) = u^2/sqrt 2`,
the angle-doubling map). `u_0 = i sqrt 2 -> -sqrt 2 -> sqrt 2 -> sqrt 2` exactly: zero loss at depths 2 AND 3 for the
target `u* = sqrt 2`. `u*` is a fixed point with `F(u*) = 0` (c = 0) and tangent multiplier `(1 + DF)/(1 + c) = 2 > 1`.
An input angle perturbation eps gives error `2 sqrt 2 |sin(2^P eps / 2)|`: for `eps = 1e-3`, 0.0113 at depth 3 and
0.361 at depth 8; for `eps = 1e-2`, 2.71 at depth 8 (96% of the diameter).

## What is true instead
* `u_{P-1} = u_P = u*` iff `Phi(u*) = u*` iff `F(u*) = c u*` with `c > -1` (claim C3, survived); stability needs the
  additional spectral condition `rho(P_perp (I + DF) P_perp) < 1 + c`, and even then only locally (C3 part 3: basin
  radius can shrink like K^-2 for non-normal Jacobians at fixed spectral radius 0.9).
* Quantitative two-depth statement that does hold (claim C4, survived, sharp): for a Lambda-Lipschitz Phi,
  `d_{P+k} <= (sum_{j=0}^k Lambda^j) d_P + (sum_{j=1}^k Lambda^j) d_{P-1}`. Example (B) has Lambda = 2 and is consistent.

## Reproduction (self-contained; source copy `scratch/coord-3/cx/kill_scripts/kill_k7.py`)
```python
"""K7 attack: post-norm iteration u_{l+1} = Phi(u_l) = Pi(u_l + F(u_l)), Pi(x) = sqrt(d) x/|x|.
Part A  zero terminal loss at depth 3 does NOT bound the error at depths 4, 6, 8 (beyond the trivial diameter 2 sqrt(d)).
        A1: F(u) = -2u (2-cycle): error at every even depth is the maximum possible, exactly.
        A2: rotation family in d=2: error(P) = 2 sqrt(d) |sin((P-3) phi/2)|.
        A3: genericity: random linear F fitted to zero depth-3 loss; error statistics at depth 4, 6, 8.
Part B  zero loss at depths P-1 and P  =>  fixed point (yes), stable (NO):
        F(u) = u^2/sqrt(2) - u  (complex square, d=2):  u0=(0,sqrt2) -> (-sqrt2,0) -> (sqrt2,0) -> (sqrt2,0) exactly,
        tangent multiplier 2 at the fixed point; an input perturbation eps is amplified to 2^P eps.
"""
import numpy as np, sympy as sp, time
from scipy.optimize import least_squares
t0 = time.time()

def Pi(x):
    return np.sqrt(len(x)) * x / np.linalg.norm(x)

def iterate(F, u0, n):
    out = [u0]
    for _ in range(n):
        out.append(Pi(out[-1] + F(out[-1])))
    return out

# ---- A1 (exact, sympy) --------------------------------------------------------------------
d = 4
u0 = sp.Matrix([1, 1, 1, 1])                         # |u0| = sqrt(d) = 2
Pis = lambda x: sp.sqrt(d) * x / sp.sqrt(x.dot(x))
orb = [u0]
for l in range(8):
    orb.append(sp.simplify(Pis(orb[-1] + (-2) * orb[-1])))
target = orb[3]
errs = [sp.sqrt((o - target).dot(o - target)) for o in orb]
print("[A1] F(u) = -2u, d=4, u0=(1,1,1,1), target := u_3 = -u0.   |u_P - target| for P=0..8:", errs)
print("     depth-3 loss = 0; error at P = 4, 6, 8 =", errs[4], errs[6], errs[8], "= 2 sqrt(d) (sphere diameter)")

# ---- A2 -------------------------------------------------------------------------------------
print("[A2] d=2, u+F(u) = Rot(phi) u, target := u_3.  error(P)/(2 sqrt 2) = |sin((P-3) phi/2)|:")
for phi in (np.pi, 2 * np.pi / 3, np.pi / 2, 0.3):
    R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    orb = iterate(lambda u: R @ u - u, np.array([np.sqrt(2), 0.0]), 8)
    e = [np.linalg.norm(o - orb[3]) / (2 * np.sqrt(2)) for o in orb]
    print(f"     phi={phi:.4f}: depth 3: {e[3]:.1e} | depth 4: {e[4]:.4f}  6: {e[6]:.4f}  8: {e[8]:.4f}"
          f"   (formula {abs(np.sin(phi/2)):.4f} {abs(np.sin(3*phi/2)):.4f} {abs(np.sin(5*phi/2)):.4f})")

# ---- A3: generic linear F trained on terminal loss only ----------------------------------------
rng = np.random.default_rng(0)
d = 3; stats = {4: [], 6: [], 8: []}; nfit = 0
for trial in range(300):
    u0 = Pi(rng.normal(size=d)); tgt = Pi(rng.normal(size=d))
    A0 = rng.normal(size=(d, d)) * 0.7
    res = least_squares(lambda a: iterate(lambda u: a.reshape(d, d) @ u, u0, 3)[3] - tgt, A0.ravel(), xtol=1e-15, ftol=1e-15, gtol=1e-15)
    if np.linalg.norm(res.fun) < 1e-9:
        nfit += 1
        orb = iterate(lambda u: res.x.reshape(d, d) @ u, u0, 8)
        for P in stats:
            stats[P].append(np.linalg.norm(orb[P] - tgt) / (2 * np.sqrt(d)))
print(f"[A3] d=3, F(u)=Au fitted to depth-3 terminal loss < 1e-9 from random init: {nfit}/300 fits; error / diameter at depth")
for P in stats:
    a = np.array(stats[P])
    print(f"     P={P}: median {np.median(a):.3f}  90% {np.quantile(a, .9):.3f}  max {a.max():.3f}   fraction with error > 0.1*diameter: {(a > 0.1).mean():.2f}")

# ---- B (exact orbit + perturbation growth) -----------------------------------------------------
print("[B] d=2, F(u) = u^2/sqrt(2) - u (complex square).")
z = sp.I * sp.sqrt(2)
orb = [z]
for l in range(3):
    w = orb[-1] + (orb[-1] ** 2 / sp.sqrt(2) - orb[-1])
    orb.append(sp.simplify(sp.sqrt(2) * w / sp.Abs(w)))
print("    exact orbit u0..u3 =", orb, " => zero loss at depths 2 AND 3 for target sqrt(2); F(u*) = 0 (c=0), I+DF = 2I on the tangent")
Fc = lambda u: np.array([(u[0] ** 2 - u[1] ** 2) / np.sqrt(2) - u[0], 2 * u[0] * u[1] / np.sqrt(2) - u[1]])
ustar = np.array([np.sqrt(2), 0.0])
for eps in (1e-6, 1e-3, 1e-2):
    u0 = np.sqrt(2) * np.array([np.cos(np.pi / 2 + eps), np.sin(np.pi / 2 + eps)])
    orb = iterate(Fc, u0, 8)
    e = [np.linalg.norm(o - ustar) for o in orb]
    print(f"    input angle perturbation {eps:g}: error at depth 2: {e[2]:.3e}, 3: {e[3]:.3e}, 4: {e[4]:.3e}, 6: {e[6]:.3e}, 8: {e[8]:.3e}"
          f"   (prediction 2 sqrt2 sin(2^P eps/2) at P=8: {2*np.sqrt(2)*abs(np.sin(256*eps/2)):.3e})")
```
Output:
```
[A1] F(u) = -2u, d=4, u0=(1,1,1,1), target := u_3 = -u0.   |u_P - target| for P=0..8: [4, 0, 4, 0, 4, 0, 4, 0, 4]
     depth-3 loss = 0; error at P = 4, 6, 8 = 4 4 4 = 2 sqrt(d) (sphere diameter)
[A2] d=2, u+F(u) = Rot(phi) u, target := u_3.  error(P)/(2 sqrt 2) = |sin((P-3) phi/2)|:
     phi=3.1416: depth 3: 0.0e+00 | depth 4: 1.0000  6: 1.0000  8: 1.0000   (formula 1.0000 1.0000 1.0000)
     phi=2.0944: depth 3: 0.0e+00 | depth 4: 0.8660  6: 0.0000  8: 0.8660   (formula 0.8660 0.0000 0.8660)
     phi=1.5708: depth 3: 0.0e+00 | depth 4: 0.7071  6: 0.7071  8: 0.7071   (formula 0.7071 0.7071 0.7071)
     phi=0.3000: depth 3: 0.0e+00 | depth 4: 0.1494  6: 0.4350  8: 0.6816   (formula 0.1494 0.4350 0.6816)
[A3] d=3, F(u)=Au fitted to depth-3 terminal loss < 1e-9 from random init: 300/300 fits; error / diameter at depth
     P=4: median 0.402  90% 0.810  max 1.000   fraction with error > 0.1*diameter: 0.80
     P=6: median 0.645  90% 0.989  max 1.000   fraction with error > 0.1*diameter: 0.82
     P=8: median 0.544  90% 0.963  max 1.000   fraction with error > 0.1*diameter: 0.82
[B] d=2, F(u) = u^2/sqrt(2) - u (complex square).
    exact orbit u0..u3 = [sqrt(2)*I, -sqrt(2), sqrt(2), sqrt(2)]  => zero loss at depths 2 AND 3 for target sqrt(2); F(u*) = 0 (c=0), I+DF = 2I on the tangent
    input angle perturbation 1e-06: error at depth 2: 5.657e-06, 3: 1.131e-05, 4: 2.263e-05, 6: 9.051e-05, 8: 3.620e-04   (prediction 2 sqrt2 sin(2^P eps/2) at P=8: 3.620e-04)
    input angle perturbation 0.001: error at depth 2: 5.657e-03, 3: 1.131e-02, 4: 2.263e-02, 6: 9.049e-02, 8: 3.611e-01   (prediction 2 sqrt2 sin(2^P eps/2) at P=8: 3.611e-01)
    input angle perturbation 0.01: error at depth 2: 5.656e-02, 3: 1.131e-01, 4: 2.260e-01, 6: 8.897e-01, 8: 2.710e+00   (prediction 2 sqrt2 sin(2^P eps/2) at P=8: 2.710e+00)
```
