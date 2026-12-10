# KILL-G6-2: "the monotone threshold structure (THM-G1 claim 4) still holds with an active E_max budget" (for real ε_i²)

Problem G6. Hunter: w2-hunter (coord-4, wave 3). Scratch: `scratch/coord-4/w2-hunter/`.

**What survives.** Under exact H1 (e class-shared), the exchange argument keeps Σ e, so the claim holds with any E_max:
over 400 random H1–H3 instances (76 with E_max active), brute force and `solve_threshold_enum` agree, 0 mismatches.

**False for the precision model THM-G1 §5 actually derives.** ε_i² = Σ_k |A_i e_k|² σ_ik² depends on the position through A_i,
while (m, a, t) remain class-shared. Then an active E_max breaks the threshold structure even when H2 and H3 hold.
Counterexample: one class, two stages, m = (0, 1, 9), a = (1, 1, 9), t = (1, 0.1, 0), M = 2, e_1(Q) = 1, e_2(Q) = 2, E_max = 1.5.
The optimum is **(Q, R), cost 1.1**, which is an inversion. Every R..Q..X pattern is precision-infeasible or costs **2.0**. With a smooth
geometric sensitivity profile e_i(Q) = g^{N−i} (g ∈ [0.7, 1.4], N ≤ 8, e(X) = e(Q)/256) the threshold enumeration is
up to **20 %** worse (scratch `g6_attack`). If E_max is inactive, position-dependent e does no harm.

```python
import itertools
# one class, two stages; (m, a, t) class-shared, H2 (M constant), H3 (a - m non-increasing in m) hold.
m = [0, 1, 9]; a = [1, 1, 9]; t = [1.0, 0.1, 0.0]; M = 2.0; E_max = 1.5
e = [[0, 1.0, 0], [0, 2.0, 0]]            # e_i(Q) = eps^2 |A_i|^2 depends on position (THM-G1 s5)
def cost(y):
    P = 0
    for i, yi in enumerate(y):
        if P + a[yi] > M: return None
        P += m[yi]
    return sum(t[yi] for yi in y) if sum(e[i][yi] for i, yi in enumerate(y)) <= E_max else None
opt = min(c for y in itertools.product(range(3), repeat=2) if (c := cost(y)) is not None)
mono = [y for y in itertools.product(range(3), repeat=2) if m[y[0]] <= m[y[1]]]    # threshold (R..Q..X) patterns
thr = min(c for y in mono if (c := cost(y)) is not None)
print("OPT", opt, "at (Q, R); best threshold pattern", thr); assert opt == 1.1 and thr == 2.0
```

**What is true instead.** With an active budget the threshold theorem needs (H1-e): e class-shared, or at least
e_i(y) non-increasing in position along each class for every y with larger m, so the swap toward later positions does not
raise Σe. Otherwise run the exact 3-D DP (claim 2) or use the threshold result as a warm start or upper bound only. The
precision-aware G6 solver must call `solve_threshold_enum(strict=True)` and fall back when H1m fails.
