# KILL-G1-K8: T1 is false as an equality unless a_i >= m_i and U_i is phase-independent

*Status:* DRAFT kill, written by the coord-4 adversarial auditor (g-hunter). Reproduction verified (22 lines, 0.0s, exit 0).
*Definitions:* `notes/coord-4/SPEC.md`.

## False statement
For arbitrary non-negative data (the SPEC states that a_i(y) >= m_i(y) is 'NOT assumed in general') the true forward+backward peak equals max_i [U_i + P_{i-1} + a_i(y_i)].

## Counterexample
(1) N = 2, U = 0, fixed choices with m = (1, 5), a = (1, 3): formula max(1, 1+3) = 4, true peak 6 (both persistent blocks are alive at the turn-around between forward(2) and backward(2)). (2) N = 1, m = 0, forward: U = 10, footprint 0; backward: U = 0, footprint 10. True peak 10; with U_1 := max = 10 and a_1 := max = 10 the formula gives 20.

## Reproduction (self-contained; paste into `python -`; source copy: `scratch/coord-4/g-hunter/kill_snippets/G1-K8.py`)
```python
def true_peak(m, af, ab, Uf, Ub):
    """event-level timeline for a FIXED choice: persistent block i is alive from end fwd(i) to end bwd(i)."""
    N, P, peak = len(m), 0, 0
    for i in range(N):                                   # forward sweep
        peak = max(peak, Uf[i] + P + af[i]); P += m[i]
        peak = max(peak, P)                              # instant between two stages
    for i in reversed(range(N)):                         # backward sweep (bytes of stage i >= its own persistent block)
        peak = max(peak, Ub[i] + (P - m[i]) + max(ab[i], m[i])); P -= m[i]
    return peak
def formula_T1(m, a, U):
    P, best = 0, 0
    for i in range(len(m)):
        best = max(best, U[i] + P + a[i]); P += m[i]
    return best
# (1) a_i < m_i  (SPEC G1: "a_i(y) >= m_i(y)?? NOT assumed in general"):  formula UNDER-estimates
m, a = [1, 5], [1, 3]
assert true_peak(m, a, a, [0, 0], [0, 0]) == 6 and formula_T1(m, a, [0, 0]) == 4
# (2) U_i differs between forward(i) and backward(i) and one takes U_i := max, a_i := max:  formula OVER-estimates
assert true_peak([0], [0], [10], [10], [0]) == 10 and formula_T1([0], [max(0, 10)], [max(10, 0)]) == 20
# with a_i >= m_i and phase-independent U_i the two agree (sanity)
assert true_peak([2, 3], [4, 3], [5, 6], [1, 1], [1, 1]) == formula_T1([2, 3], [5, 6], [1, 1])
print("KILL reproduced: T1 formula 4 vs true peak 6 (a<m);  20 vs 10 (phase-dependent U)")
```
Output (last line): `KILL reproduced: T1 formula 4 vs true peak 6 (a<m);  20 vs 10 (phase-dependent U)`

## Notes / what is true instead
T1 SURVIVES (20,000 random timelines against an independent block-level simulator, and 1,200 against the official simulate_peak) when (i) a_i(y) >= m_i(y) - which is automatic if a_i is DEFINED as in the SPEC to include the stage's own persistent bytes, so the '?? NOT assumed' remark must be deleted - and (ii) U_i is the same number during forward(i) and backward(i). If U differs by phase, fold it into the stage term: A_i(y) = max(U_i^f + fwd_i(y), U_i^b + bwd_i(y)) and constrain P_{i-1} + A_i(y_i) <= M_max; (ii) otherwise makes the constraint merely sufficient (the DP can return a non-optimal or 'infeasible' answer for a feasible problem). The official simulator reproduces case (1): simulate_peak = 6, peak_formula = 4.
