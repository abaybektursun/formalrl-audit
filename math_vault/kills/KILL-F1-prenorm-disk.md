# KILL-F1 (K8): the pre-norm iteration does not share the post-norm stability disk or its geometric rate

*Status:* kill written by the coord-3 adversarial counterexample hunter (`math-swarm-3-stochastic-dynamical`), 2026-12-03. Reproduction verified: script below, exit 0, 0.2s.

Post-norm: `u_{l+1} = Pi(u_l + f(u_l))`. Pre-norm: `x_{l+1} = x_l + f(Pi(x_l))`. Invariant direction `f(u*) = c u*`,
`mu` = eigenvalue of the tangent Jacobian `P_perp Df(u*) P_perp`.

## False statement
"Pre-norm and post-norm have the same stability condition `|1 + mu| < 1 + c` and the same geometric rate `|1+mu|/(1+c)`."

## Counterexamples (fully nonlinear simulation, d = 3, `f(u) = c u* + M (u - u*)`, input angle 1e-7)
| mu, c | in post disk | post-norm error after 40 steps | pre-norm error after 40 / 400 steps | lead's product formula |
|---|---|---|---|---|
| `mu = 0`, `c = 1/2` | yes | 9.0e-8 x input (geometric, ratio 2/3) | 4.762e-2 / 4.975e-3 x input (algebraic) | 4.762e-2 / 4.975e-3 |
| `mu = -1 + 2.5i`, `c = 1/2` | **no** (`|1+mu| = 2.5 > 1.5`) | 1.2e+7 x input (diverged to O(1) angle) | 4.866e-2 / 6.908e-5 x input (converges) | 4.866e-2 / 6.908e-5 |
| `mu = 0.4 + 0.5i`, `c = 1/2` | yes | geometric factor 0.99107 | slope -0.1995 in log-log (prediction -0.2) | matches |
| `mu = 0.6`, `c = 1/2` | no | grows | grows like `l^0.2` (1.747, 2.738 at l = 40, 400) | 1.747, 2.738 |

* `mu = 0` (constant field `f = c u*`): post-norm contracts by exactly `1/(1+c) = 2/3` per step, pre-norm error is
  exactly `rho_0/(rho_0 + l c)` (0.166667, 0.019608, 0.001996, 0.000500 at l = 10, 100, 1000, 4000): rate ~ 1/l.
* `mu = -1 + 2.5i`: inside the half-plane `Re mu < c`, outside the disk: post-norm unstable, pre-norm stable with
  algebraic exponent `(Re mu - c)/c = -3` (measured -2.99).
* The other direction does not exist: for `c > -1` the disk `|1+mu| < 1+c` is contained in `Re mu < c`.

**Verdict on the two predictions:** the seductive claim is wrong; the lead's prediction (half-plane `Re mu < c`,
tangent error `prod_l (rho_l + mu)/(rho_l + c)`, `rho_l = rho_0 + l c`) matches the nonlinear simulation to 4 digits in
every case with `c > 0`.

## Errors / missing hypotheses in the lead's pre-norm prediction
(a) `c = 0`: `rho_l = rho_0` and the multiplier is `(rho_0 + mu)/rho_0`: the stability region is the disk
    `|rho_0 + mu| < rho_0`, which depends on the initial radius and is not the half-plane `Re mu < 0`
    (`mu = -0.5`: gain 9.3e-10 after 30 steps for `rho_0 = 1`, 1.9e+5 for `rho_0 = 0.2`).
(b) `c < 0`: `rho_l = rho_0 + l c` reaches 0 after `rho_0/|c|` steps and the ray through `u*` is abandoned (the state flips
    to the antipodal ray); `Re mu < c` wrongly predicts stability (`mu = -2`, `c = -0.3`: angle pi after 4 steps).
    The half-plane law needs `c > 0`.
(c) Finite depth: the half-plane is an asymptotic statement. The gain at depth L is
    `prod_{l<L} |rho_l + mu|/(rho_l + c)`, which exceeds 1 while `rho_l < (|mu|^2 - c^2) / (2 (c - Re mu))`; for
    `mu = -10.2`, `c = 1/2`, `rho_0 = 1` it is 225 / 774 / 1216 at depths 4 / 6 / 8 (simulated depth-8 gain 1216; an input
    angle of 1e-3 becomes 0.49 rad at depth 8), for `mu = -20.2` it is 1.2e+6 at depth 8 and peaks at 2.3e+8.
    "Stable" pre-norm modes can therefore be the worst ones for `P_eval` in {4, 6, 8}.
(d) `Re mu = c`, `Im mu != 0`: neither decay nor growth; the product converges to a constant > 1 (gain 11.36 at l = 400 for `mu = 0.5 + 2i`).

## Reproduction (self-contained; source copy `scratch/coord-3/cx/kill_scripts/kill_k8.py`)
```python
"""K8 attack: pre-norm  x_{l+1} = x_l + f(Pi(x_l))  versus post-norm  u_{l+1} = Pi(u_l + f(u_l)).
Seductive claim: same stability region (|1+mu| < 1+c) and same geometric rate.
Lead's prediction: pre-norm stable iff Re mu < c, tangent error ~ prod_l (rho_l+mu)/(rho_l+c), rho_l = rho_0 + l c.

Test field (d=3): u* = sqrt(3) e3,  f(u) = c u* + M (u - u*),  M = [[a,-b,0],[b,a,0],[0,0,0]]  => f(u*) = c u*,
tangent Jacobian P_perp Df P_perp has eigenvalues mu = a +- i b.  Fully nonlinear simulation in float64 (the maps are
nonlinear through Pi); angle error theta_l = angle(x_l, u*).
"""
import numpy as np, time
t0 = time.time()
d = 3
ustar = np.sqrt(3) * np.array([0, 0, 1.0])
Pi = lambda x: np.sqrt(d) * x / np.linalg.norm(x)
uh = ustar / np.sqrt(d)
ang = lambda x: np.arctan2(np.linalg.norm(x - (x @ uh) * uh), x @ uh)     # accurate for tiny angles

def field(mu, c):
    a, b = mu.real, mu.imag
    M = np.array([[a, -b, 0], [b, a, 0], [0, 0, 0.0]])
    return lambda u: c * ustar + M @ (u - ustar)

def start(eps, rho0=1.0):
    return rho0 * (ustar + eps * np.sqrt(3) * np.array([1.0, 0, 0]))     # tangent offset => angle ~ eps

def run_post(mu, c, eps, n):
    f = field(mu, c); u = Pi(start(eps)); out = [ang(u)]
    for _ in range(n):
        u = Pi(u + f(u)); out.append(ang(u))
    return np.array(out)

def run_pre(mu, c, eps, n, rho0=1.0):
    f = field(mu, c); x = start(eps, rho0); out = [ang(x)]
    for _ in range(n):
        x = x + f(Pi(x)); out.append(ang(x))
    return np.array(out)

def pred_pre(mu, c, n, rho0=1.0):
    g = [1.0]
    for l in range(n):
        g.append(g[-1] * abs(rho0 + l * c + mu) / (rho0 + l * c + c))
    return np.array(g)

eps = 1e-7
print("case                              | in post disk | in pre half-plane | post err(l=40)/eps | pre err(l=40)/eps | lead's pre prediction | pre err(400)/eps  pred")
for name, mu, c in [("mu=0, c=1/2", 0j, 0.5),
                    ("mu=-1+2.5i, c=1/2", -1 + 2.5j, 0.5),
                    ("mu=-3.3, c=1/2", -3.3 + 0j, 0.5),
                    ("mu=0.4+0.5i, c=1/2", 0.4 + 0.5j, 0.5),
                    ("mu=0.6, c=1/2", 0.6 + 0j, 0.5),
                    ("mu=0.5+2i, c=1/2 (Re mu = c)", 0.5 + 2j, 0.5)]:
    po = run_post(mu, c, eps, 40); pr = run_pre(mu, c, eps, 400); pp = pred_pre(mu, c, 400)
    print(f"{name:33s} | {str(abs(1+mu) < 1+c):12s} | {str(mu.real < c):17s} | {po[40]/eps:18.3e} | {pr[40]/eps:17.3e} | {pp[40]:21.3e} | {pr[400]/eps:.3e}  {pp[400]:.3e}")

print("\nrate check, mu=0, c=1/2 (post: geometric (1/(1+c))^l ; pre: algebraic rho0/(rho0 + l c)):")
po = run_post(0j, 0.5, eps, 40); pr = run_pre(0j, 0.5, eps, 4000)
print("   post err ratio per step (l=10..12):", (po[11:13] / po[10:12]).round(6), " = 1/(1+c) =", round(1 / 1.5, 6))
for l in (10, 100, 1000, 4000):
    print(f"   pre  l={l:5d}: err/eps = {pr[l]/eps:.6f}   rho0/(rho0+l c) = {1/(1+0.5*l):.6f}")
print("   log-log slope of pre error between l=1000 and 4000:", round(np.log(pr[4000] / pr[1000]) / np.log(4), 4), " (prediction (Re mu - c)/c = -1)")
pr = run_pre(-1 + 2.5j, 0.5, eps, 4000)
print("   mu=-1+2.5i: slope", round(np.log(pr[4000] / pr[1000]) / np.log(4), 4), " (prediction (Re mu - c)/c = -3)")
pr = run_pre(0.4 + 0.5j, 0.5, eps, 4000)
print("   mu=0.4+0.5i: slope", round(np.log(pr[4000] / pr[1000]) / np.log(4), 4), " (prediction -0.2);  post-norm geometric factor |1+mu|/(1+c) =", round(abs(1.4 + 0.5j) / 1.5, 5))

print("\nERRORS / missing hypotheses in the lead's pre-norm prediction:")
print(" (a) c = 0: rho_l == rho_0, multiplier (rho_0+mu)/rho_0 -> stability region is the DISK |rho_0+mu| < rho_0, not Re mu < 0")
for rho0 in (1.0, 0.2):
    pr = run_pre(-0.5 + 0j, 0.0, eps, 30, rho0)
    print(f"     mu=-0.5, c=0, rho0={rho0}: err(30)/err(0) = {pr[30]/pr[0]:.3e}   ((rho0+mu)/rho0)^30 = {abs((rho0-0.5)/rho0)**30:.3e}")
print(" (b) c < 0: rho_l = rho_0 + l c reaches 0 after rho_0/|c| steps; the ray through u* is abandoned (Re mu < c predicts 'stable'):")
pr = run_pre(-2 + 0j, -0.3, eps, 12)
print("     mu=-2, c=-0.3, rho0=1: angle to u* at l=0..12 (rad):", pr.round(4))
print(" (c) finite-depth transient: 'stable' (Re mu < c) but the 8-step gain prod_{l<8} |rho_l+mu|/(rho_l+c) can be huge:")
for mu in (-3.3, -6.2, -10.2, -20.2):
    pp = pred_pre(mu + 0j, 0.5, 60); pr = run_pre(mu + 0j, 0.5, 1e-10, 8)
    print(f"     mu={mu:6.1f}, c=1/2, rho0=1: predicted gain at depth 4/6/8 = {pp[4]:.3e} / {pp[6]:.3e} / {pp[8]:.3e};  simulated depth-8 gain {pr[8]/pr[0]:.3e};"
          f" peak gain {pp.max():.3e} at l={pp.argmax()}")
pr = run_pre(-10.2 + 0j, 0.5, 1e-3, 60)
print("     nonlinear consequence, mu=-10.2, c=1/2, input angle 1e-3: angle at l=2,4,8,20,60 =", pr[[2, 4, 8, 20, 60]].round(4), "(x486 at depth 8; decay only starts once rho_l > |mu| - ..., i.e. l > 18)")
```
Output:
```
case                              | in post disk | in pre half-plane | post err(l=40)/eps | pre err(l=40)/eps | lead's pre prediction | pre err(400)/eps  pred
mu=0, c=1/2                       | True         | True              |          9.044e-08 |         4.762e-02 |             4.762e-02 | 4.975e-03  4.975e-03
mu=-1+2.5i, c=1/2                 | False        | True              |          1.230e+07 |         4.866e-02 |             4.866e-02 | 6.908e-05  6.908e-05
mu=-3.3, c=1/2                    | False        | True              |          1.033e+07 |         3.236e-11 |             3.236e-11 | 6.404e-19  6.404e-19
mu=0.4+0.5i, c=1/2                | True         | True              |          6.985e-01 |         6.862e-01 |             6.862e-01 | 4.422e-01  4.422e-01
mu=0.6, c=1/2                     | False        | False             |          1.322e+01 |         1.747e+00 |             1.747e+00 | 2.738e+00  2.738e+00
mu=0.5+2i, c=1/2 (Re mu = c)      | False        | False             |          1.230e+07 |         9.601e+00 |             9.601e+00 | 1.136e+01  1.136e+01

rate check, mu=0, c=1/2 (post: geometric (1/(1+c))^l ; pre: algebraic rho0/(rho0 + l c)):
   post err ratio per step (l=10..12): [0.666667 0.666667]  = 1/(1+c) = 0.666667
   pre  l=   10: err/eps = 0.166667   rho0/(rho0+l c) = 0.166667
   pre  l=  100: err/eps = 0.019608   rho0/(rho0+l c) = 0.019608
   pre  l= 1000: err/eps = 0.001996   rho0/(rho0+l c) = 0.001996
   pre  l= 4000: err/eps = 0.000500   rho0/(rho0+l c) = 0.000500
   log-log slope of pre error between l=1000 and 4000: -0.9989  (prediction (Re mu - c)/c = -1)
   mu=-1+2.5i: slope -2.9916  (prediction (Re mu - c)/c = -3)
   mu=0.4+0.5i: slope -0.1995  (prediction -0.2);  post-norm geometric factor |1+mu|/(1+c) = 0.99107

ERRORS / missing hypotheses in the lead's pre-norm prediction:
 (a) c = 0: rho_l == rho_0, multiplier (rho_0+mu)/rho_0 -> stability region is the DISK |rho_0+mu| < rho_0, not Re mu < 0
     mu=-0.5, c=0, rho0=1.0: err(30)/err(0) = 9.313e-10   ((rho0+mu)/rho0)^30 = 9.313e-10
     mu=-0.5, c=0, rho0=0.2: err(30)/err(0) = 1.917e+05   ((rho0+mu)/rho0)^30 = 1.918e+05
 (b) c < 0: rho_l = rho_0 + l c reaches 0 after rho_0/|c| steps; the ray through u* is abandoned (Re mu < c predicts 'stable'):
     mu=-2, c=-0.3, rho0=1: angle to u* at l=0..12 (rad): [0.     0.     0.     0.     3.1415 3.1413 3.1411 3.1411 3.1413 3.1415
 3.1416 3.1416 3.1416]
 (c) finite-depth transient: 'stable' (Re mu < c) but the 8-step gain prod_{l<8} |rho_l+mu|/(rho_l+c) can be huge:
     mu=  -3.3, c=1/2, rho0=1: predicted gain at depth 4/6/8 = 1.914e-01 / 8.201e-04 / 3.062e-05;  simulated depth-8 gain 3.062e-05; peak gain 1.533e+00 at l=1
     mu=  -6.2, c=1/2, rho0=1: predicted gain at depth 4/6/8 = 1.688e+01 / 1.042e+01 / 1.732e+00;  simulated depth-8 gain 1.732e+00; peak gain 1.688e+01 at l=4
     mu= -10.2, c=1/2, rho0=1: predicted gain at depth 4/6/8 = 2.246e+02 / 7.739e+02 / 1.216e+03;  simulated depth-8 gain 1.216e+03; peak gain 1.216e+03 at l=8
     mu= -20.2, c=1/2, rho0=1: predicted gain at depth 4/6/8 = 5.140e+03 / 1.055e+05 / 1.192e+06;  simulated depth-8 gain 1.192e+06; peak gain 2.270e+08 at l=18
     nonlinear consequence, mu=-10.2, c=1/2, input angle 1e-3: angle at l=2,4,8,20,60 = [0.0267 0.2198 0.4862 0.     0.    ] (x486 at depth 8; decay only starts once rho_l > |mu| - ..., i.e. l > 18)
```
