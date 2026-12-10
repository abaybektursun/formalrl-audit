# KILL-G3-F1: "a makespan-optimal fluid schedule exists, and `g3_fluid_ref` returns it, for every documented parameter set" (alpha_w = 0)

Track G3 (fluid closed forms, `notes/coord-4` claims R3/R5). Hunter: h-hunter. Scratch: `scratch/coord-4/h-hunter/g3_attack.py`,
`g3_attack2.py`, `g3_attack3.py`. The hunter did not edit the file.

**Status: implementation defect FIXED upstream at 02:07Z** (`FIX 1` in `verify/g3_fluid_ref.py`: `_Kstar` and the
`idle_budget` path now raise `ValueError("alpha_w must be > 0 ...")`). The behaviour below was observed on the 01:5x
version. The mathematical part (no optimum exists at alpha_w = 0) stands, and the snippet asserts it on either version.

**False statement.** For every parameter set with chunk sizes > 0, gather time b_g*B_i and wire time alpha_w + beta_w*B_i,
including alpha_w = 0 (a free wire latency), a makespan-minimising (K, B) exists and `optimal_schedule` returns it.

**Counterexamples (minimal; pre-fix version).**
* `optimal_schedule(10, 1, 0, 0.5)` (rho = 0.5 < 1) raises `OverflowError: cannot convert float infinity to integer`.
  The source is `_Kstar`, `math.ceil((S - cum[-1]) / last)` with last = 0. The same happens with a cap L = 2.
* `optimal_schedule(10, 1, 0, 1.0)` (rho = 1) **never returns**. `_Kstar` loops forever because Phi_K = 0 < S for every K,
  and neither exit condition fires.
* rho > 1 with alpha_w = 0 "works" through 0*inf = NaN arithmetic. It returns K = 1023 and C = 20.0 = beta_w*S, which is
  the infimum (not attained), and emits RuntimeWarnings.

With alpha_w = 0 no optimum exists. C*(K) is strictly decreasing in K, and the LP gives 15, 11.67, 10.71, 10.33, 10.16,
10.08 for K = 1..6 at (S, b_g, beta_w) = (10, 1, 0.5). The infimum is b_g*S = 10 for rho <= 1 and beta_w*S for rho >= 1,
i.e. max(b_g, beta_w)*S. The code should return that limit, or reject alpha_w = 0 explicitly.

**Survivors (no mismatch).** On 300 random instances (S in [1e-3, 1e2], rho in {0.2, 0.6, 0.95, 1, 1.3, 2.5, U(0.05, 3)},
alpha_w down to 1e-9*S*b_g, release r in {0, U(0, 2S b_g)}, cap L in {none, U(0.05, 1.2)*S} with binding caps included),
`optimal_schedule` agrees with `numeric_opt` (exact per-K epigraph LP) to relative 1e-7. The returned chunk vector
re-evaluated through `spec_recurrence` reproduces C to 1e-13. A first pass flagged 9 "mismatches". All were artefacts of
the LP's K range (capped at Kmin + 80 while the closed form chose K = 105 to 372). Rerunning the LP over K* +- 2
reproduced the closed form exactly (5/5 rechecked). tiny S (1e-12), beta_w = 0, rho = 1, L = S and L = 0.55 (ramp+cap
regime, K = 19) also match. alpha_w = 1e-12 at rho = 1 runs in 0.07 s with K = 1,414,214.

```python
import sys, math, signal, warnings; sys.path.insert(0, "/workspace/claude-work/verify")
warnings.filterwarnings("ignore")
import g3_fluid_ref as g
# (1) no optimum exists at alpha_w = 0: the exact per-K LP optimum is strictly decreasing in K toward
#     max(b_g, beta_w)*S = 10 and never reaches it
tab = g.numeric_opt(10.0, 1.0, 0.0, 0.5, Ks=range(1, 7))[3]
vals = [tab[k] for k in range(1, 7)]; print(vals)
assert all(a > b for a, b in zip(vals, vals[1:])) and vals[-1] > 10.0
# (2) the reference must not claim an optimum: pre-fix it crashed (OverflowError) or hung (rho = 1);
#     post-fix (FIX 1) it raises ValueError.  Any *returned* finite schedule would be a bug.
class Hang(Exception): pass
def _alarm(sig, frm): raise Hang()
signal.signal(signal.SIGALRM, _alarm)
for rho in (0.5, 1.0):
    signal.alarm(3)
    try:
        res = g.optimal_schedule(10.0, 1.0, 0.0, rho); signal.alarm(0)
        raise AssertionError(f"returned a schedule {res['K']} for alpha_w = 0")
    except (ValueError, OverflowError, Hang) as e:
        signal.alarm(0); print(f"rho={rho}: {type(e).__name__}")
```

**What is true instead.** For alpha_w > 0 the closed forms survived every attack listed above. For alpha_w = 0, the
module's own formula C*(r) = beta_w*S + min_K [K*alpha_w + max(r, c_K)] with c_K = b_g*S/sigma_K gives
inf C = beta_w*S + max(r, (b_g - beta_w)^+ * S). If r > (b_g - beta_w)^+ * S, the infimum is attained at the finite K
where c_K first drops to r or below (barrier mode). Otherwise it is approached only as K -> infinity, so the code
should return the value with K = inf or raise ValueError. With r = 0 the limit is max(b_g, beta_w)*S, which matches the
LP column above. `_Kstar` (used by `optimal_K`, `pareto_points` and `tq_star`) needs the same guard.

**Residual issue in the fix (minor).** FIX 1 rejects *every* alpha_w = 0 instance, including solvable ones. Take
(S, b_g, alpha_w, beta_w, r) = (10, 1, 0, 2, 1). The exact LP gives C_K = 30, 23.33, 21.43, **21.0**, 21.0, ... for
K = 1..8, so the optimum 21 = beta_w*S + r is attained at K = 4. That matches the formula above:
c_K = 10/(2^K - 1) <= r = 1 first at K = 4. Yet `optimal_schedule` raises ValueError. A complete fix would return the
barrier optimum whenever r > (b_g - beta_w)^+ * S.
