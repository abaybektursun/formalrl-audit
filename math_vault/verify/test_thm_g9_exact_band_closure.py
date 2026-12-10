"""Machine verification of the G9 exact band closure impl/g9_exact_band_closure.py (notes/coord-4/g9_proofs.md).

  1  exact against the 3-D table DP (verify/g1_remat_ref.solve_table_dp) on the K = 3 family of
     verify/test_thm_g1_prefix_constrained_remat_dp.py::_scenario, budgets 0..100% in 5% steps (N = 160), N = 320 at 50/75%, N = 72, 96
  2  band soundness: every state of an optimal plan satisfies f_i(P) + h_i(P) <= Theta = q UB + p E_max (independent
     numpy f, h at the reported mu), and q OPT + p E* <= Theta
  3  kills G9-1 (stale mu / gap below OPT - L), G9-2 (band = whole state space), G9-3 (optimum with E < E_max)
Run:  pytest -q verify/test_thm_g9_exact_band_closure.py
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "impl"))
import g1_remat_ref as g1  # noqa: E402
import g9_exact_band_closure as g9  # noqa: E402


def scenario(N, frac):
    """test_thm_g1_prefix_constrained_remat_dp._scenario (K = 3, M = 50% of the all-X peak) + E_max = frac * all-Q E."""
    params = [dict(s=96, c=12, d=1.0, eps2=4, wf=64, wb=96), dict(s=40, c=5, d=0.5, eps2=2, wf=12, wb=12),
              dict(s=12, c=1, d=0.25, eps2=1)]
    base = g1.make_class_instance(([2, 0, 2, 1] * (N // 4 + 1))[:N], params, M_max=1e18, U=lambda i: 256 + 2 * i)
    inst = base.with_budget(M_max=0.5 * g1.peak_formula(base, [2] * N))
    return inst.with_budget(E_max=float(math.floor(frac * inst.e.max(axis=1).sum())))


def run(inst, st=None):
    return g9.plan_exact(inst.m, inst.a, inst.t, inst.e, inst.M, inst.E_max, stats=st)


def check_exact(inst, res, ref):
    cost, y, lb, status = res
    if math.isinf(ref):
        assert status == "infeasible"
        return
    ev = g1.evaluate(inst, y)
    assert status == "optimal" and ev["feasible"] and ev["E"] <= inst.E_max
    assert cost == ref == lb and ev["cost"] == cost


@pytest.fixture(scope="module")
def sweep():
    out = []
    for N, k in [(160, k) for k in range(21)] + [(320, 10), (320, 15)]:
        inst = scenario(N, k / 20)
        st = {}
        out.append((inst, run(inst, st), st, g1.solve_table_dp(inst, want_assignment=False)["cost"]))
    return out


def test_exact_all_budgets(sweep):
    n_band = n_below = 0
    for inst, res, st, ref in sweep:
        check_exact(inst, res, ref)
        if st.get("method", "").startswith("band"):
            n_band += 1; n_below += st["E"] < st["Ei"] * st["step"]     # KILL-G9-3 on the family
    assert n_band >= 4 and n_below >= 1                  # genuine G6 gaps exist and are closed by the band DP


@pytest.mark.parametrize("N", [72, 96])
def test_exact_medium_n(N):
    for frac in (0.3, 0.5, 0.65, 0.75):
        inst = scenario(N, frac)
        check_exact(inst, run(inst), g1.solve_table_dp(inst, want_assignment=False)["cost"])


def lagrangian_tables(inst, p, q, step):
    """Independent binary64 f, h (dyadic data: exact) on the P grid of g6 (bytes / gcd)."""
    m = np.rint(inst.m).astype(np.int64); g = int(np.gcd.reduce(m.reshape(-1))) or 1; mq = m // g
    N, W = inst.N, int(mq.max(axis=1).sum()) + 1
    c = q * inst.t + p * (inst.e / step)
    f = np.full((N + 1, W), np.inf); f[0, 0] = 0.0; h = np.full((N + 1, W), np.inf); h[N] = 0.0
    P = np.arange(W)
    for i in range(N):
        for y in range(inst.C):
            ok = P * g + inst.a[i, y] <= inst.M[i]
            src = np.where(ok, f[i], np.inf)[:W - mq[i, y]]
            f[i + 1, mq[i, y]:] = np.minimum(f[i + 1, mq[i, y]:], src + c[i, y])
    for i in range(N - 1, -1, -1):
        for y in range(inst.C):
            ok = (P * g + inst.a[i, y] <= inst.M[i]) & (P + mq[i, y] < W)
            nxt = np.full(W, np.inf); nxt[:W - mq[i, y]] = h[i + 1, mq[i, y]:]
            h[i] = np.minimum(h[i], np.where(ok, nxt + c[i, y], np.inf))
    return f, h, mq


def test_band_soundness(sweep):
    for inst, res, st, ref in sweep:
        if not st.get("method", "").startswith("band"):
            continue
        p, q, step, Ei = st["p"], st["q"], st["step"], st["Ei"]
        f, h, mq = lagrangian_tables(inst, p, q, step)
        assert h[0, 0] == st["phi"] == f[-1].min()        # same mu, same phi as the logged G6 evaluation
        theta = q * st["UB0"] + p * Ei
        assert theta == st["theta0"]
        y = res[1]; idx = np.arange(inst.N)
        Topt, Eopt = inst.t[idx, y].sum(), inst.e[idx, y].sum() / step
        assert q * Topt + p * Eopt <= theta              # q OPT + p E* <= phi + q (UB - L)
        Pk = np.concatenate(([0], np.cumsum(mq[idx, y])))
        assert np.all(f[idx, Pk[:-1]] + h[idx, Pk[:-1]] <= theta)   # every state of the optimum is in the band
        band = int(np.sum(f + h <= theta))   # stages 0..N
        assert band == st["band_states"]                 # measured band size matches the independent count


def padded(ch, N=8):
    """Stages given as lists of (m, t, e) choices, padded with no-op stages to N > 7 (so G6's Lagrangian path runs)."""
    C = max(len(c) for c in ch)
    ch = [c + [c[-1]] * (C - len(c)) for c in ch] + [[(0, 0, 0)] * C] * (N - len(ch))
    arr = np.array(ch, float)
    m, t, e = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    return g1.make_instance(np.zeros(len(ch)), m, a=m.copy(), t=t, e=e, M=np.full(len(ch), 1e9))


def test_kill_g9_1_band_uses_consistent_theta():
    """KILL-G9-1 instance (OPT 3 = BA, mu* = 4/3, L = 8/3).  Theta = q UB + p E_max refers neither to L nor to the
    grid-rounded bound, so the band at any mu (here mu* and the stale mu = 1) contains BA and the answer is exact."""
    inst = padded([[(1, 0, 2), (0, 3, 0)], [(1, 0, 3), (0, 4, 0)]]).with_budget(E_max=3.0)
    st = {}
    res = run(inst, st)
    assert res[0] == 3 and res[3] == "optimal" and g1.evaluate(inst, res[1])["E"] == 3
    for p, q in ((4.0, 3.0), (1.0, 1.0)):
        f, h, mq = lagrangian_tables(inst, p, q, 1.0)
        theta = q * 3 + p * 3                            # UB = OPT = 3 (worst case: UB already optimal)
        y = [1, 0] + [0] * 6; Pk = np.concatenate(([0], np.cumsum(mq[np.arange(8), y])))
        assert np.all(f[np.arange(8), Pk[:-1]] + h[np.arange(8), Pk[:-1]] <= theta)
        L = (h[0, 0] - p * 3) / q
        assert math.isclose(q * 3 + p * 3, h[0, 0] + q * (3 - L))    # Theta = phi(mu) + q (UB - L(mu)) exactly
    # the false variant of the kill (gap = UB - ceil(L) = 0 at mu*) would drop BA: f + h at (1, 0) is 7 > 20/3
    f, h, _ = lagrangian_tables(inst, 4.0, 3.0, 1.0)
    assert f[1, 0] + h[1, 0] == 21 and 21 > h[0, 0] + 3 * (3 - 3)


def test_kill_g9_2_homogeneous_band_is_full():
    """KILL-G9-2: identical stages, A/D/B tie at mu* = 1; the band is 100% of the states.  The planner reports it
    (method 'band-full-3d') and is still exact (OPT 201 < G6 cost or bound 200)."""
    N = 67
    inst = padded([[(1, 0, 6), (1, 3, 3), (0, 6, 0), (0, 1, 100)]] * N, N).with_budget(E_max=3.0 * N + 1)
    st = {}
    res = run(inst, st)
    assert res[0] == 201 and res[3] == "optimal" and st["g6_status"] == "gap"
    assert st["band_frac"] == 1.0 and st["method"] == "band-full-3d"
    assert g1.evaluate(inst, res[1])["E"] == 201 < inst.E_max                  # also KILL-G9-3 (lattice)


def test_kill_g9_3_optimum_below_emax():
    """KILL-G9-3 counterexample 1: E_max = 4 achievable, unique optimum ABA has T = 1, E = 3."""
    inst = padded([[(0, 0, 3), (0, 5, 0)], [(0, 0, 2), (0, 1, 0)], [(0, 0, 0), (0, 100, 1)]]).with_budget(E_max=4.0)
    res = run(inst)
    assert res[0] == 1 and res[3] == "optimal" and g1.evaluate(inst, res[1])["E"] == 3


_RUN = g9._Band.run


def _forced_ub(monkeypatch, ub):
    """Run the band DP with the incumbent forced to `ub` (UB = OPT: the optimum lies ON the band boundary)."""
    monkeypatch.setattr(g9._Band, "run", lambda self, p, q, UB, Ei, st: _RUN(self, p, q, ub, Ei, st))


def test_band_is_non_strict_when_ub_equals_opt(monkeypatch, sweep):
    """Hunter finding: the band test must be  q T + p E + h <= Theta  (non-strict).  With UB = OPT and E* = E_max the
    optimum's final label has q T + p E = Theta exactly; a strict test would drop it."""
    # unique optimum on the boundary: KILL-G9-1 instance, BA (T 3, E 3 = E_max) is the only plan with T <= 3, E <= 3
    inst = padded([[(1, 0, 2), (0, 3, 0)], [(1, 0, 3), (0, 4, 0)]]).with_budget(E_max=3.0)
    _forced_ub(monkeypatch, 3.0)
    st = {}
    res = run(inst, st)
    assert st["method"].startswith("band") and res[0] == 3 and res[3] == "optimal"
    assert st["q"] * 3 + st["p"] * 3 == st["theta0"]                     # on the boundary, Theta = q OPT + p E_max
    # the family: every band case rerun with UB = OPT from the start; at least one has E* = E_max (boundary)
    on_boundary = 0
    for inst, res0, st0, ref in sweep:
        if not st0.get("method", "").startswith("band"):
            continue
        _forced_ub(monkeypatch, ref)
        st = {}
        res = run(inst, st)
        check_exact(inst, res, ref)
        assert st["UB0"] >= ref and st["UB_final"] == ref
        on_boundary += st["E"] == st["Ei"] * st["step"]
    assert on_boundary >= 1


def test_ub_reaches_opt_and_g6_ub_equal_opt(sweep):
    """Online tightening: in every band case UB reaches OPT, and the rest of the DP runs with UB = OPT; cases where
    G6's own incumbent already equals OPT (but is uncertified) are closed exactly too."""
    n_eq = 0
    for inst, res, st, ref in sweep:
        if st.get("method", "").startswith("band"):
            assert st["UB_final"] == ref
            n_eq += st["UB0"] == ref
    assert n_eq >= 1                                     # N = 160, 75%: G6 cost 128.75 = OPT, status 'gap'
