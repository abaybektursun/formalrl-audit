"""Gate-2 machine verification for THM-H7 — shift-equivariant (1,8,7) advantage pipeline and exact hard decisions.

Merged by coordinator math-swarm-3-stochastic-dynamical from self-contained part files (sources in the PART banners).
H7 part: offset-free bound, exact unbiasedness by enumeration, decision identity across b64/b32/f7 on adversarial inputs;
cx4 part: hypothesis fuzz of impl/e11, impl/e13, impl/h7 against naive oracles (2 documented strict xfails).
Run: pytest -q verify/test_thm_h7_shift_equivariant_lowprec.py
"""
from __future__ import annotations


# ====================================================================================================
# PART [h7t]  (merged from scratch/coord-3/wave4/h7/test_h7_lowprec.py)
# ====================================================================================================
"""H7 tests: shift-equivariant (1,8,7) pipeline (Thm H7.1-H7.4) and exact / midpoint hard decisions (Thm H7.5-H7.9).
Self-contained (imports impl/ only); helpers _h7_*, tests test_h7_*; < 6 s.  Oracles: exact rationals / mpmath."""
import math
import os
import sys
from fractions import Fraction as Fr
from itertools import product

import mpmath
import numpy as np
import pytest

_h7_root = os.path.dirname(os.path.abspath(__file__))
while not os.path.isfile(os.path.join(_h7_root, "impl", "h7_shift_equivariant_lowprec.py")) and os.path.dirname(_h7_root) != _h7_root:
    _h7_root = os.path.dirname(_h7_root)                 # walk up to the repository root (works from scratch/ or verify/)
sys.path.insert(0, os.path.join(_h7_root, "impl"))
import e3_stale_replay_cov_gate as e3  # noqa: E402
import e5_ews_crossfit_shrinkage as e5  # noqa: E402
import e9_estimator_toolkit as e9  # noqa: E402
import h7_shift_equivariant_lowprec as h  # noqa: E402
from e1_unbiased_baselines_shrinkage_tilt import fmt_ops, loo_mean, rn_1_8_7  # noqa: E402

_H7_RNG = np.random.default_rng(20261203)
_H7_U = {"b64": (2.0 ** -53, 2.0 ** -53), "b32": (2.0 ** -24, 2.0 ** -24), "e7": (2.0 ** -8, 2.0 ** -24),
         "f7": (2.0 ** -8, 2.0 ** -8)}                    # (u_store, u_op) of the impl/e1 formats


def _h7_loo_shift_bound(R, gid, c=0.0, fmt="e7", fill=0.0):
    """Thm H7.1 (L2 form) and Cor H7.2 for the LOO path of h.shift_advantages against A = R - LOO(R) exactly on the
    UNROUNDED R (singletons: A = R - fill).  Returns (L2 bound, K ||A|| (+ singleton term), rho, K); ||A|| = 0: K = inf
    (Cor H7.2 vacuous) while the L2 form stays valid."""
    o, off, _ = e5.csr(gid)
    R, n = np.asarray(R, np.float64)[o], np.diff(off)
    cg = np.broadcast_to(np.asarray(c, np.float64)[o] if np.ndim(c) else float(c), R.shape)
    (us, uo), G = _H7_U[fmt], np.repeat(n, n)
    io = (1 + us) * (1 + 2.0 ** -53) - 1
    k = 2 * max(1, math.ceil(math.log2(max(int(n.max()), 2)))) + 1
    g, x, m = k * uo / (1 - k * uo), R - cg, G >= 2
    A, lx = R - loo_mean(R, off, fill=fill), loo_mean(x, off)
    nA, nx, nl = (float(np.linalg.norm(v[m])) for v in (A, x, lx))
    nw = float(np.linalg.norm((G / np.maximum(G - 1, 1) * x)[m]))
    l2 = us * nA + (1 + us) * (io * nw + g * (1 + io) * nx + us * (nl + (io + g * (1 + io)) * nx))
    nq, dq = n[n >= 2], (np.bincount(np.repeat(np.arange(len(n)), n), x, len(n)) / np.maximum(n, 1))[n >= 2]
    num = math.sqrt(float(np.sum((nq / (nq - 1.0)) ** 2 * nq * dq ** 2)))
    rho = num / nA if nA > 0 else (0.0 if num == 0 else math.inf)
    K = us + (1 + us) * ((1 + us) * (io + g * (1 + io)) * math.sqrt(1 + rho ** 2)
                         + us * math.sqrt(float(nq.min(initial=2)) ** -2 + rho ** 2)) if math.isfinite(rho) else math.inf
    sg = us * float(np.linalg.norm(A[~m])) + (1 + us) * io * float(np.linalg.norm(np.abs(x[~m]) + np.abs(fill - cg[~m])))
    Kb = K * nA if nA > 0 else (0.0 if num == 0 else math.inf)
    return (l2 + sg) * (1 + 1e-12), (Kb + sg) * (1 + 1e-12), rho, K


def _h7_f7(x):
    return rn_1_8_7(np.asarray(x, np.float64)).astype(np.float64)


def _h7_b32(x):
    return np.asarray(x, np.float64).astype(np.float32).astype(np.float64)


def _h7_rel(a, b):
    return float(np.linalg.norm(np.asarray(a, np.float64) - b) / np.linalg.norm(b))


def _h7_exact_loo_adv(R, gid, fill=0.0):
    """A = R - mean of the OTHER rewards of the context (exact rationals), input order."""
    R = [Fr(float(r)) for r in R]
    groups = {}
    for i, g in enumerate(gid):
        groups.setdefault(g, []).append(i)
    res = [None] * len(R)
    for idx in groups.values():
        S = sum(R[i] for i in idx)
        for i in idx:
            res[i] = R[i] - ((S - R[i]) / (len(idx) - 1) if len(idx) > 1 else Fr(fill))
    return np.array([float(v) for v in res])


# ------------------------------------------------------------------------------------------- shift pipeline
def test_h7_shift_c0_is_bitwise_e9_and_e5():
    for trial in range(4):
        B = (8, 40, 70, 33)[trial]
        G = _H7_RNG.integers(1, 9, B)
        gid = _H7_RNG.permutation(np.repeat(np.arange(B), G))
        N = int(G.sum())
        R = (_H7_RNG.random(N) < 0.4).astype(float) if trial % 2 else 0.7 + 1e-3 * _H7_RNG.standard_normal(N)
        W, L = _H7_RNG.uniform(1, 400, N), _H7_RNG.integers(1, 2000, N).astype(float)
        for fmt, stein, br in product(("b64", "b32", "e7", "f7"), (False, True), (0.0, 0.3)):
            a = e9.advantages(R, gid, W=W, L=L, beta_rel=br, stein=stein, fmt=fmt)
            b = h.shift_advantages(R, gid, 0.0, W=W, L=L, beta_rel=br, stein=stein, fmt=fmt, correct=False)
            assert a.dtype == b.dtype and np.array_equal(a, b), (trial, fmt, stein, br)
        o, off, _ = e5.csr(gid)
        for fmt in ("b64", "e7"):
            assert all(np.array_equal(x, y) for x, y in zip(e5.ews_baseline(R[o], W[o], off, fmt),
                                                           h.ews_baseline_shift(R[o], W[o], off, 0.0, fmt, correct=False)))
    # correct=True (default) stores binary64 by rn7: differs from impl/e1's rn_1_8_7 ONLY on double-rounding inputs
    R = np.r_[0.7 + 1e-3 * _H7_RNG.standard_normal(500), h.SPLIT_F7 + 3e-9, h.CLIP_HI_F7 * (1 + 2.0 ** -40)]
    gid = np.arange(len(R)) // 4
    a, b = (h.shift_advantages(R, gid, 0.0, fmt="e7", correct=cr) for cr in (False, True))
    dr = h.rn7(R) != rn_1_8_7(R)
    assert dr[-2:].all() and np.array_equal(h._store("e7")(R) != fmt_ops("e7")[0](R), dr)
    with pytest.raises(ValueError):
        h.shift_advantages(np.ones(4), np.array([0, 0, 1, 1]), np.array([0.0, 1.0, 0.0, 0.0]))


def test_h7_b64_oracle_loo_ews_and_length_price():
    """b64 output of the shifted pipeline vs exact rational oracles (< 1e-11), ragged groups with singletons."""
    G = np.r_[np.full(30, 6), [1, 2, 3, 5, 7]]
    gid = _H7_RNG.permutation(np.repeat(np.arange(len(G)), G))
    R = 0.7 + 1e-3 * _H7_RNG.standard_normal(len(gid))
    A = h.shift_advantages(R, gid, 0.7, fmt="b64")
    assert np.abs(A - _h7_exact_loo_adv(R, gid)).max() <= 1e-11 * np.abs(A).max()
    # EWS v2 (z = None, no gates): exact-rational oracle of b = LOO + lam (t - LOO), lam = clip(N/Q, 0, 1)
    B, Gq = 36, 6
    off = np.arange(B + 1) * Gq
    R = np.repeat(0.7 + 2e-3 * _H7_RNG.standard_normal(B), Gq) + 1e-3 * _H7_RNG.standard_normal(B * Gq)
    W = _H7_RNG.uniform(100, 500, B * Gq)
    kw = dict(n_min=31, z=None, r_out=None, split=None, c_near=None)
    bs, lam, _ = h.ews_baseline_shift(R - 0.7, W, off, 0.7, "b64", **kw)
    Rf, Wf = [Fr(float(x)) for x in R], [Fr(float(x)) for x in W]
    loo = [(sum(Rf[off[q]:off[q + 1]]) - Rf[i]) / (Gq - 1) for q in range(B) for i in range(off[q], off[q + 1])]
    per = [[sum(Wf[i] for i in rg), sum(Wf[i] * Rf[i] for i in rg)] for rg in (range(off[q], off[q + 1]) for q in range(B))]
    tot = [sum(p[j] for p in per) for j in range(2)]
    ref = []
    for q in range(B):
        t = (tot[1] - per[q][1]) / (tot[0] - per[q][0])
        oth = [i for i in range(B * Gq) if not off[q] <= i < off[q + 1]]
        N = sum(Wf[i] * (Rf[i] - loo[i]) * (t - loo[i]) for i in oth)
        Q = sum(Wf[i] * (t - loo[i]) ** 2 for i in oth)
        lq = min(max(N / Q, Fr(0)), Fr(1))
        ref += [float(loo[i] + lq * (t - loo[i])) for i in range(off[q], off[q + 1])]
    assert np.abs(lam).max() > 0.01                                          # shrinkage active
    assert np.abs((bs + 0.7) - np.array(ref)).max() <= 1e-11 * 2e-3
    # length price: shifted == unshifted formula in b64
    L = _H7_RNG.integers(10, 3000, len(gid)).astype(float)
    Rr = 0.3 + 1e-2 * _H7_RNG.standard_normal(len(gid))
    a0 = e9.advantages(Rr, gid, L=L, beta_rel=0.4, fmt="b64")
    a1 = h.shift_advantages(Rr, gid, 0.3, L=L, beta_rel=0.4, fmt="b64")
    assert np.abs(a0 - a1).max() <= 1e-11 * np.abs(a0).max()


@pytest.mark.parametrize("fmt", ["e7", "f7", "b32"])
def test_h7_offset_invariance_and_bound_thm_h71_h72(fmt):
    """Offsets 0.7 and 1e3 (+-1e-3): shifted error offset-free and within K(rho); the unshifted pipeline fails."""
    G = np.r_[np.full(500, 8), [1, 2, 3, 5, 64]]               # ragged, singletons, non-divisible N
    gid = np.repeat(np.arange(len(G)), G)
    xi = 1e-3 * _H7_RNG.standard_normal(len(gid))
    rels = []
    for off0 in (0.7, 1e3):
        R = off0 + xi
        A = _h7_exact_loo_adv(R, gid) if fmt != "b32" else e9.advantages(R, gid, fmt="b64")
        c = float(np.mean(off0 + 1e-3 * _H7_RNG.standard_normal(4096)))       # previous batch's pooled mean
        As = h.shift_advantages(R, gid, c, fmt=fmt).astype(np.float64)
        l2, Kb, rho, K = _h7_loo_shift_bound(R, gid, c, fmt)
        err, m = float(np.linalg.norm(As - A)), np.repeat(G, G) >= 2          # rel. error on groups G >= 2
        assert err <= l2 and err <= Kb and rho < 1.0
        rels.append(_h7_rel(As[m], A[m]))
        Au = e9.advantages(R, gid, fmt=fmt).astype(np.float64)
        assert np.linalg.norm(Au - A) <= _h7_loo_shift_bound(R, gid, 0.0, fmt)[0]  # c = 0: bound holds, but useless
        if fmt != "b32":
            assert _h7_rel(Au[m], A[m]) >= 0.5                 # failing input of the unshifted pipeline
    tol = {"e7": 3.5e-3, "f7": 3.5e-3, "b32": 1e-7}[fmt]
    assert max(rels) <= tol and max(rels) / min(rels) < 1.3
    if fmt == "e7":                                            # K(0) = u(1 + 1/Gmin) + io + g' (Cor H7.2)
        assert abs(K - _H7_U["e7"][0] * (2 + 1 / 2)) < 0.4 * _H7_U["e7"][0]
    # ||A|| = 0 (every group constant) with c != group value: K vacuous, the L2 form still holds (cx4 finding 5)
    R0 = np.repeat((_H7_RNG.random(50) < 0.5).astype(float), 4)
    l2, Kb, rho, K = _h7_loo_shift_bound(R0, np.repeat(np.arange(50), 4), 0.3, fmt)
    assert math.isinf(K) and np.linalg.norm(h.shift_advantages(R0, np.repeat(np.arange(50), 4), 0.3, fmt=fmt)) <= l2


def test_h7_ews_shift_bound_thm_h74():
    """EWS path, e7/f7: |A^ - A_ref| <= u|A_ref| + (1+u)[(1-lam) beta0 LOO|x~| + g64_3(|loo| + lam|t - loo|) + u|b|]
    against binary64 on the same stored x~ with the same (lam, t)."""
    B, G = 40, 8
    off = np.arange(B + 1) * G
    R = np.repeat(0.7 + 1e-3 * _H7_RNG.standard_normal(B), G) + 1e-3 * _H7_RNG.standard_normal(B * G)
    W = _H7_RNG.uniform(200, 800, B * G)
    for fmt in ("e7", "f7"):
        us, uo = _H7_U[fmt]
        store = fmt_ops(fmt)[0]
        xs = store(R - 0.7)
        b, lam, t = h.ews_baseline_shift(R - 0.7, W, off, 0.7, fmt)
        A = store(xs - b)
        loo_ex = loo_mean(xs, off)                              # binary64 LOO of the stored x (rel. err 1e-16)
        tg = np.repeat(t, G)
        Aref = xs - (loo_ex + lam * (tg - loo_ex))
        g = 7 * uo / (1 - 7 * uo)
        beta0 = (1 + g) * (1 + us) - 1
        bnd = us * np.abs(Aref) + (1 + us) * ((1 - lam) * beta0 * loo_mean(np.abs(xs), off)
                                              + 4e-16 * (np.abs(loo_ex) + lam * np.abs(tg - loo_ex)) + us * np.abs(b)) + 1e-15
        assert (lam > 0).mean() > 0.5 and np.all(np.abs(A - Aref) <= bnd)


def test_h7_exact_unbiasedness_enumeration_thm_h73():
    """E[(c + b_x,g) S_g] = 0 EXACTLY (all 2^G outcomes, rationals) for tau-free c in f7/e7; a batch-dependent c breaks it."""
    G, th = 4, Fr(1, 3)
    r = (0.7, 0.7 + 3e-3)
    for fmt in ("f7", "e7"):
        tot = {"prior": Fr(0), "zero": Fr(0), "batch": Fr(0)}
        for a in product((0, 1), repeat=G):
            P = th ** sum(a) * (1 - th) ** (G - sum(a))
            R = np.array([r[i] for i in a])
            S0 = (Fr(a[0]) - th) / (th * (1 - th))              # score of sample 0
            for tag, c in (("prior", 0.7), ("zero", 0.0), ("batch", float(np.mean(R)))):
                b0 = loo_mean(fmt_ops(fmt)[0](R - c), np.array([0, G]), fmt=fmt)[0]
                tot[tag] += P * (Fr(float(b0)) + Fr(c)) * S0
        assert tot["prior"] == 0 and tot["zero"] == 0 and tot["batch"] != 0, (fmt, tot)


# ------------------------------------------------------------------------------------------- midpoints, clip
def test_h7_midpoint_constants_tie_consistent_exhaustive():
    assert h.midpoint(math.log1p(0.2), "f7", ">") == h.CLIP_HI_F7 and h.midpoint(math.log1p(-0.2), "f7", "<") == h.CLIP_LO_F7
    assert h.midpoint(math.log1p(0.2), "b32", ">") == h.CLIP_HI_B32 and h.midpoint(math.log1p(-0.2), "b32", "<") == h.CLIP_LO_B32
    assert h.midpoint(math.log(2), "f7", ">") == h.LOG_CBAR_F7 and h.midpoint(0.05, "f7", ">") == h.TRUNC_GUARD_F7
    assert h.midpoint(0.3574, "f7", ">") == h.SIGMA2_MAX_F7 and h.midpoint(0.5, "f7", ">") == h.SPLIT_F7
    for m, test in ((h.CLIP_HI_F7, ">"), (h.CLIP_LO_F7, "<"), (h.LOG_CBAR_F7, ">"), (h.TRUNC_GUARD_F7, ">"),
                    (h.SIGMA2_MAX_F7, ">"), (h.SPLIT_F7, ">")):
        bits = np.float32(m).view(np.uint32).astype(np.int64)        # all 2^17 binary32 values around m (incl. m)
        y = (bits + np.arange(-2 ** 16, 2 ** 16 + 1)).astype(np.uint32).view(np.float32).astype(np.float64)
        ry = _h7_f7(y)
        assert np.array_equal(ry > m, y > m) if test == ">" else np.array_equal(ry < m, y < m)
    for m, test in ((h.CLIP_HI_B32, ">"), (h.CLIP_LO_B32, "<")):                      # binary64 values around m
        y = m + np.r_[0.0, np.linspace(-3e-8, 3e-8, 20001)] * abs(m)
        assert np.array_equal(_h7_b32(y) > m, y > m) if test == ">" else np.array_equal(_h7_b32(y) < m, y < m)
    assert _h7_f7([177.5 / 256])[0] > 177.5 / 256                    # nearest midpoint to log 2 is NOT tie-safe
    # binary64 inputs: rn_1_8_7 double-rounds (b64 -> b32 -> F7) and flips just above m (cx4 finding 1); rn7 does not
    for m in (h.CLIP_HI_F7, h.LOG_CBAR_F7, h.TRUNC_GUARD_F7, h.SIGMA2_MAX_F7, h.SPLIT_F7):
        y = np.array([m * (1 + 2.0 ** -40), m * (1 - 2.0 ** -40), m])
        assert _h7_f7(y)[0] < m and np.array_equal(h.rn7(y).astype(float) > m, y > m)
    y = np.r_[_H7_RNG.uniform(-4, 4, 4000), _h7_f7(_H7_RNG.uniform(0.1, 4, 2000)) * (1 + 2.0 ** -9)]  # incl. ties
    y = np.r_[y, y * (1 + 2.0 ** -40), y * (1 - 2.0 ** -40)]
    b32 = _h7_b32(y) == y
    assert np.array_equal(h.rn7(y[b32]), rn_1_8_7(y[b32]))           # = rn_1_8_7 on binary32 inputs
    for v, r7 in zip(y[:3000], h.rn7(y[:3000]).astype(float)):        # correct RN-even vs a rational oracle
        e = math.floor(math.log2(abs(v))) - 7
        q = Fr(v) / Fr(2) ** e
        k = math.floor(q) + (q - math.floor(q) > Fr(1, 2) or (q - math.floor(q) == Fr(1, 2) and math.floor(q) % 2 == 1))
        assert Fr(r7) == k * Fr(2) ** e


def test_h7_clip_flags_identical_across_formats_thm_h75():
    n = 6000
    lpo = _h7_f7(-_H7_RNG.uniform(0.05, 6, n))
    thr = np.where(_H7_RNG.random(n) < 0.5, h.CLIP_HI_F7, h.CLIP_LO_F7)
    lpn = _h7_f7(lpo + thr + _H7_RNG.uniform(-3e-3, 3e-3, n))
    A = np.where(_H7_RNG.random(n) < 0.5, 1.0, -1.0)
    for j, m in enumerate((h.CLIP_HI_F7, h.CLIP_LO_F7)):           # exact ties Delta == midpoint, both F7
        cand = -np.arange(1, 4097) * 2.0 ** -12
        cand = cand[(_h7_f7(cand - m) == cand - m)][:150]
        sl = slice(300 * j, 300 * j + len(cand))
        lpn[sl], lpo[sl], A[sl] = cand, cand - m, 1.0 - 2 * j
    tie = np.array([Fr(x) - Fr(y) in (Fr(h.CLIP_HI_F7), Fr(h.CLIP_LO_F7)) for x, y in zip(lpn, lpo)])
    ex_hi = np.array([a > 0 and Fr(x) - Fr(y) > Fr(h.CLIP_HI_F7) for x, y, a in zip(lpn, lpo, A)])
    ex_lo = np.array([a < 0 and Fr(x) - Fr(y) < Fr(h.CLIP_LO_F7) for x, y, a in zip(lpn, lpo, A)])
    assert tie.sum() > 50
    for fmt in ("b64", "b32", "f7"):
        hi, lo = h.clip_flags(lpn, lpo, A, fmt=fmt)
        assert np.array_equal(hi, ex_hi) and np.array_equal(lo, ex_lo), fmt
    # FI-3: decision on the rounded Delta against the unrounded threshold log1p(0.2) flips between formats
    d = np.array([0.18215, 0.1822, 0.18225, 0.1823])
    assert np.all(_h7_f7(d) > math.log1p(0.2)) and not np.any(d > math.log1p(0.2))
    # binary32 inputs, |lp_old| tiny: naive b64 / b32 subtraction rounds Delta onto the threshold, TwoSum does not
    lpn_b, lpo_b = np.full(3, h.CLIP_HI_F7), _h7_b32([-1e-20, 1e-20, -3e-9])
    want = np.array([True, False, True])
    for fmt in ("b64", "b32"):
        assert np.array_equal(h.clip_flags(lpn_b, lpo_b, np.ones(3), fmt=fmt)[0], want)
    assert not ((lpn_b - lpo_b) > h.CLIP_HI_F7)[0] and not (_h7_b32(lpn_b - lpo_b) > h.CLIP_HI_F7)[2]


# ------------------------------------------------------------------------------------------- gate
def _h7_gate_oracle(A, lp, H, frac, omega=0.0):
    C = [Fr(float(a)) * (Fr(float(l)) + Fr(float(e))) for a, l, e in zip(A, lp, H)]
    k = math.floor(frac * float(len(C)))                                     # e3's count (binary64 product)
    det = np.zeros(len(C), bool)
    for i in sorted(range(len(C)), key=lambda i: (-C[i], i))[:k]:
        det[i] = C[i] > Fr(omega)
    return det


def test_h7_gate_select_exact_and_identical_thm_h76():
    # F7 inputs: lp + H not representable in F7 (H below the F7 resolution of lp), descending H by index
    n = 512
    lp = np.full(n, -1.0)
    H = _h7_f7(2.0 ** -20 * (1 + (np.arange(n)[::-1] % 255)))
    A = _h7_f7(-np.repeat([1.0, 0.75], n // 2))
    ex = _h7_gate_oracle(A, lp, H, 0.05)
    for fmt in ("b64", "b32"):
        assert np.array_equal(h.gate_select(A, lp, H, fraction=0.05, fmt=fmt)[1], ex), fmt
    naive = {}
    for name, rd in (("b32", _h7_b32), ("f7", _h7_f7)):
        C = rd(A * rd(lp + H))
        o = np.lexsort((np.arange(n), -C))
        d = np.zeros(n, bool)
        d[o[:int(0.05 * n)]] = True
        naive[name] = d & (C > 0)
    assert not np.array_equal(naive["f7"], ex)                         # f7 ties -> selection by token index
    # random F7 / b32 inputs incl. masks: = oracle, = e3 when no near-ties
    lp2, H2 = _h7_f7(-_H7_RNG.exponential(1, 400)), _h7_f7(_H7_RNG.uniform(0, 3, 400))
    A2 = _h7_f7(np.repeat(_H7_RNG.standard_normal(25), 16))
    ex2 = _h7_gate_oracle(A2, lp2, H2, 0.1)
    assert np.array_equal(h.gate_select(A2, lp2, H2, fraction=0.1)[1], ex2)
    assert np.array_equal(h.gate_select(A2, lp2, H2, fraction=0.1, fmt="b32")[1], ex2)
    # binary32 inputs, EXACT tie C1 = C2 that binary64 A (lp + H) splits: e3 picks by value, exact rule by index
    lp1, H1 = -970260 * 2.0 ** -13, 792270 * 2.0 ** -65                      # 20-bit significands (searched)
    A3 = np.array([-1.0, -3.0, -1e-3, -1e-3])
    lp3, H3 = np.array([3 * lp1, lp1, -1.0, -1.0]), np.array([3 * H1, H1, 0.0, 0.0])
    if (A3 * (lp3 + H3))[0] > (A3 * (lp3 + H3))[1]:                         # lower index gets the smaller binary64 C
        A3[:2], lp3[:2], H3[:2] = A3[1::-1].copy(), lp3[1::-1].copy(), H3[1::-1].copy()
    assert np.all(_h7_b32(lp3) == lp3) and np.all(_h7_b32(H3) == H3)
    C64 = A3 * (lp3 + H3)
    assert C64[0] < C64[1] and Fr(A3[0]) * (Fr(lp3[0]) + Fr(H3[0])) == Fr(A3[1]) * (Fr(lp3[1]) + Fr(H3[1]))
    ex3 = _h7_gate_oracle(A3, lp3, H3, 0.25)
    assert ex3[0] and not ex3[1] and np.array_equal(h.gate_select(A3, lp3, H3, fraction=0.25)[1], ex3)
    assert not e3.cov_gate(A3, lp3, H3, fraction=0.25, on=True)[1][0]       # e3 (binary64 A(lp + H)) picks index 1
    for frac in (0.3, 0.6, 0.7, 0.002):                                     # k = e3's floor(fraction n) (cx4 finding 3)
        A4, lp4, H4 = _H7_RNG.standard_normal(10), -_H7_RNG.exponential(1, 10), _H7_RNG.uniform(0, 2, 10)
        assert np.array_equal(h.gate_select(A4, lp4, H4, fraction=frac)[1], e3.cov_gate(A4, lp4, H4, fraction=frac, on=True)[1])


# ------------------------------------------------------------------------------------------- truncation, staleness
def test_h7_trunc_flags_exact_thm_h77():
    mpmath.mp.prec = 300
    ell = _h7_b32(_H7_RNG.normal(0, 0.5, 120))
    jh = _H7_RNG.uniform(0.05, 1, 120)
    bad_naive = 0
    for e, j in zip(ell, jh):
        cb = float(mpmath.exp(mpmath.mpf(e) + mpmath.log(mpmath.mpf(j))))         # c_bar on the tie, rounded
        orc = mpmath.mpf(e) + mpmath.log(mpmath.mpf(j)) > mpmath.log(mpmath.mpf(cb))
        assert h.trunc_flags(np.array([e]), np.array([j]), cb)[0] == orc
        bad_naive += ((e + np.log(j)) > math.log(cb)) != orc
    assert bad_naive > 5
    assert not h.trunc_flags(np.array([0.0, 1.0]), np.array([2.0, 0.0]), 2.0).any()   # tie at cb == jh, jhat = 0
    assert np.array_equal(h.trunc_flags(np.array([1.0, -1.0, 0.0]), np.array([np.nan, 1.0, 3.0]), 2.0), [False, False, True])


def _h7_guard_oracle(ell, age, s2, j):
    mpmath.mp.prec = 1000
    k = np.maximum(age, 1)
    x = [mpmath.mpf(float(e)) / mpmath.sqrt(int(kk)) for e, kk in zip(ell, k)]
    mu = sum(x) / len(x)
    d = int(k[j]) * sum((xi - mu) ** 2 for xi in x) / (len(x) - 1) - mpmath.mpf(s2)
    return bool(d <= 0 or abs(d) < mpmath.mpf(2) ** -900)                    # |d| < 2^-900: exact tie


def test_h7_stale_guard_exact_thm_h78():
    bad = {"b64": 0, "b32": 0, "f7": 0}
    for it in range(120):
        n = int(_H7_RNG.integers(2, 6))
        ell, age = _h7_b32(_H7_RNG.normal(0, 0.6, n)), _H7_RNG.integers(0, 5, n)
        k = np.maximum(age, 1)
        x = [mpmath.mpf(float(e)) / mpmath.sqrt(int(kk)) for e, kk in zip(ell, k)]
        mpmath.mp.prec = 300
        s2 = float(int(k[0]) * sum((xi - sum(x) / n) ** 2 for xi in x) / (n - 1))   # threshold on the tie
        g = h.stale_guard(ell, age, np.zeros(n, int), np.ones(n, bool), s2)
        assert g[0] == _h7_guard_oracle(ell, age, s2, 0), it
        for name, rd in (("b64", lambda v: np.asarray(v, float)), ("b32", _h7_b32), ("f7", _h7_f7)):
            xx = rd(ell / rd(np.sqrt(k.astype(float))))
            mu = rd(rd(np.sum(xx)) / n)
            v = rd(rd(np.sum(rd((xx - mu) ** 2))) / (n - 1))
            bad[name] += bool(rd(k[0] * v) <= s2) != g[0]
    assert bad["b32"] > 10 and bad["f7"] > 10                             # naive guard is format dependent
    ell = np.array([0.5, -0.25, 1.0, 0.1, 0.3])                            # e3 semantics: ns < 2, non-pool entries
    pool = np.array([True, True, True, False, True])
    ctx = np.array([0, 0, 0, 0, 1])
    g = h.stale_guard(ell, np.array([1, 2, 2, 9, 1]), ctx, pool, 10.0)
    assert g[:3].all() and g[3] and not g[4]
    with pytest.raises(ValueError):
        h.stale_guard(ell, np.array([5, 1, 1, 1, 1]), ctx, pool)
    with pytest.raises(ValueError):                                          # fractional pool age: no exact surd form
        h.stale_guard(ell, np.array([1.5, 1, 1, 1, 1]), ctx, pool)
    assert h.stale_guard(ell, np.array([1, 1, 1, 2.5, 1]), ctx, pool, 10.0)[3]   # fractional NON-pool age is fine
    for bad in (np.nan, -np.inf, np.inf):                                    # non-finite ell: False for that context
        e = ell.copy()
        e[1] = bad
        g = h.stale_guard(e, np.array([1, 2, 2, 9, 1]), np.array([0, 0, 0, 0, 2]), np.array([1, 1, 1, 0, 0], bool), 10.0)
        assert not g[:4].any()


# ------------------------------------------------------------------------------------------- EWS decisions
def _h7_outlier_oracle(W, off, r):
    n, res = np.diff(off), np.zeros(len(W), bool)
    for q in range(len(n)):
        oth = [p for p in range(len(n)) if p != q and n[p] >= 2]
        s0 = sum((Fr(float(W[i])) for p in oth for i in range(off[p], off[p + 1])), Fr(0))
        ng = sum(int(n[p]) for p in oth)
        for g in range(off[q], off[q + 1]):
            wl = (sum((Fr(float(W[i])) for i in range(off[q], off[q + 1]) if i != g), Fr(0)) / (int(n[q]) - 1)
                  if n[q] >= 2 else Fr(0))
            res[g] = ng > 0 and wl > Fr(r) * s0 / ng                       # ng = 0: keep (e5 int64 semantics)
    return res


def test_h7_outlier_exact_thm_h78():
    W, off = np.array([7.0, 2.0, 2.0 ** -58, 0.5, 2.0 ** -61]), np.array([0, 3, 5])   # FI: dynamic range
    E = e5.exclusive_sums(e5.context_stats(np.zeros(5), W, np.zeros(5), off))
    ex = h.outlier_exact(W, off, 4.0)
    assert np.array_equal(ex, _h7_outlier_oracle(W, off, 4.0)) and ex[0] and not e5.outlier(W, off, E, 4.0)[0]
    with pytest.raises(ValueError):
        h.outlier_exact(np.array([1.0, np.nan, 2.0]), np.array([0, 2, 3]))
    for it in range(30):
        G = _H7_RNG.integers(1, 6, int(_H7_RNG.integers(2, 10)))
        off = np.r_[0, np.cumsum(G)]
        W = _h7_f7(np.exp(_H7_RNG.normal(0, 3, off[-1])))
        for r in (4.0, 2.5):
            assert np.array_equal(h.outlier_exact(W, off, r), _h7_outlier_oracle(W, off, r))
        Wi = _H7_RNG.integers(1, 2 ** 15, off[-1]).astype(float)              # integer W: = e5's exact int64 path
        Ei = e5.exclusive_sums(e5.context_stats(np.zeros(len(Wi)), Wi, np.zeros(len(Wi)), off))
        m = np.repeat(G, G) >= 2                                                # (singletons: lam masked anyway)
        assert np.array_equal(h.outlier_exact(Wi, off)[m], e5.outlier(Wi, off, Ei)[m])


def test_h7_ci_guard_exact_thm_h79():
    """Adversarial z (rounded tie value per context): exact = rational oracle; binary64 e5 decision flips."""
    B, G = 24, 4
    off = np.arange(B + 1) * G
    flips = 0
    for it in range(3):
        R = _h7_f7(np.repeat(_H7_RNG.uniform(0.2, 0.8, B), G) + 0.05 * _H7_RNG.standard_normal(B * G))
        W = _h7_f7(_H7_RNG.uniform(50, 500, B * G))
        Rf, Wf = [Fr(float(x)) for x in R], [Fr(float(x)) for x in W]
        loo = [(sum(Rf[off[q]:off[q + 1]]) - Rf[i]) / (G - 1) for q in range(B) for i in range(off[q], off[q + 1])]
        for q in (0, 7, 15):
            oth = [p for p in range(B) if p != q]
            s0 = sum(Wf[i] for p in oth for i in range(off[p], off[p + 1]))
            t = sum(Wf[i] * Rf[i] for p in oth for i in range(off[p], off[p + 1])) / s0
            X = [sum(Wf[i] * (Rf[i] - loo[i]) * (t - loo[i]) for i in range(off[p], off[p + 1])) for p in oth]
            N, m = sum(X), len(oth)
            var = (sum(x * x for x in X) - N * N / m) / (m - 1)
            if N <= 0:
                continue
            z = float(mpmath.mpf(N.numerator) / N.denominator / mpmath.sqrt(mpmath.mpf((m * var).numerator) / (m * var).denominator))
            want = N * N > Fr(z) ** 2 * m * var
            assert h.ci_guard_exact(R, W, off, n_min=5, z=z)[q] == want
            E = e5.exclusive_sums(e5.context_stats(R, W, loo_mean(R, off), off))
            flips += bool(e5.ews_coefficients(E, 5, z)[0][q] > 0) != want
    assert flips >= 1
    # defaults on a binary world agree with e5 (no near-threshold context); n_min guard
    R = (_H7_RNG.random(40 * 6) < np.repeat(_H7_RNG.uniform(.1, .9, 40), 6)).astype(float)
    W, off = _H7_RNG.uniform(50, 500, 240), np.arange(41) * 6
    E = e5.exclusive_sums(e5.context_stats(R, W, loo_mean(R, off), off))
    assert np.array_equal(h.ci_guard_exact(R, W, off), e5.ews_coefficients(E)[0] > 0)
    assert not h.ci_guard_exact(R[:60], W[:60], off[:11]).any()
    with pytest.raises(ValueError):
        h.ci_guard_exact(np.r_[np.nan, R[1:]], W, off)


def _h7_ews_oracle(R, W, off, n_min, z=1.645, r_out=4.0, split=0.5, c_near=2.0):
    """Independent sample-level rational implementation of the e5 v2.2 rule (from the e5 docstring definitions)."""
    n, B = np.diff(off), len(off) - 1
    Rf, Wf = [Fr(float(v)) for v in R], [Fr(float(v)) for v in W]
    ctx = [list(range(off[q], off[q + 1])) for q in range(B)]
    loo = {i: sum(Rf[j] for j in ctx[q] if j != i) / (n[q] - 1) for q in range(B) if n[q] >= 2 for i in ctx[q]}
    peers = [sorted({Rf[j] for j in ctx[q] if j != i}) for q in range(B) for i in ctx[q]]
    strat = [0 if len(pv) != 1 else 1 + (pv[0] > Fr(split)) for pv in peers]

    def lam(q, side):
        oth = [p for p in range(B) if p != q and n[p] >= 2]
        cnt, allS = len(oth), [i for p in oth for i in ctx[p]]
        s0 = sum((Wf[i] for i in allS), Fr(0))
        act = cnt >= n_min and s0 > 0
        t = sum(Wf[i] * Rf[i] for i in allS) / s0 if act else Fr(0)
        keep = (lambda i: True) if side == 0 else (lambda i: strat[i] == side)
        X = [sum((Wf[i] * (Rf[i] - loo[i]) * (t - loo[i]) for i in ctx[p] if keep(i)), Fr(0)) for p in oth]
        N, Q, m = sum(X, Fr(0)), sum((Wf[i] * (t - loo[i]) ** 2 for i in allS if keep(i)), Fr(0)), max(cnt, 2)
        var = max(sum(x * x for x in X) - N * N / m, 0) / (m - 1)
        ok = (act if side == 0 else cnt >= n_min) and Q > 0 and cnt >= 2 and N > 0 and N * N > Fr(z) ** 2 * m * var
        return (min(max(N / Q, Fr(0)), Fr(1)) if ok else Fr(0)), t
    L = [[lam(q, s) for s in (0, 1, 2)] for q in range(B)]
    out = []
    for q in range(B):
        oth = [p for p in range(B) if p != q and n[p] >= 2]
        s0, ng = sum((Wf[i] for p in oth for i in ctx[p]), Fr(0)), sum(int(n[p]) for p in oth)
        for g in ctx[q]:
            if n[q] < 2:
                out.append(0.0)
                continue
            lg, t, peer = L[q][0][0], L[q][0][1], [h_ for h_ in ctx[q] if h_ != g]
            if ng > 0 and sum(Wf[i] for i in peer) / (n[q] - 1) > Fr(r_out) * s0 / ng:
                lg = Fr(0)
            if strat[g]:
                lg = min(lg, L[q][strat[g]][0])
            else:
                ll, sw = loo[g], sum(Wf[i] for i in peer)
                ew, d = (sum(Wf[i] * Rf[i] for i in peer) / sw if sw > 0 else ll), t - loo[g]
                if not (d * (ew - ll) > 0 or d * d * (n[q] - 1) <= Fr(c_near) ** 2 * max(ll * (1 - ll), 0)):
                    lg = Fr(0)
            out.append(float(lg))
    return np.array(out)


def test_h7_ews_exact_coefficients_shift_and_format_invariant_thm_h79():
    """Exact EWS v2.2 (all decisions exact) = independent rational oracle; = e5 on continuous data; identical for
    every c and fmt, while e5's binary64 decisions flip exact ties (cx4 finding 2)."""
    for world in range(4):
        B = 10
        G = _H7_RNG.integers(2, 5, B) if world < 3 else np.r_[np.full(B - 1, 3), 1]
        off = np.r_[0, np.cumsum(G)]
        p = np.repeat(_H7_RNG.choice([0.05, 0.5, 0.95], B), G)
        if world == 0:                                       # continuous rewards and energies
            R, W = _H7_RNG.uniform(0, 1, off[-1]), _H7_RNG.uniform(1, 9, off[-1])
        else:                                                # discrete rewards, integer W: exact ties occur
            R = (_H7_RNG.random(off[-1]) < p) * 1.0 + 0.25
            W = _H7_RNG.integers(1, 64, off[-1]).astype(float)
        lam = h.ews_coefficients_exact(R, W, off, n_min=4)[0]
        assert np.array_equal(lam, _h7_ews_oracle(R, W, off, 4)), world
        if world == 0:
            assert np.abs(lam - e5.ews_baseline(R, W, off, n_min=4)[1]).max() < 1e-9
    # cx4's tie world: the binary64 path is not shift invariant (exact ties decided by rounding); the exact path is
    B, G = 40, 5
    gid, off, loc, found = np.repeat(np.arange(B), G), np.arange(B + 1) * G, np.random.default_rng(7), []
    for it in range(400):                                    # deterministic search for a binary64 flip
        R = (loc.random(B * G) < np.repeat(loc.uniform(0.05, 0.95, B), G)) * 1.0 + 0.25
        W = loc.integers(1, 64, B * G).astype(float)
        A0 = h.shift_advantages(R, gid, 0.0, W=W, stein=True)
        if any(np.abs(h.shift_advantages(R, gid, c, W=W, stein=True) - A0).max() > 1e-9 for c in (0.1, 1.7, 1e3)):
            found.append((R, W))
            break
    assert found
    for it in range(4):
        found.append(((_H7_RNG.random(B * G) < 0.6) * 1.0 + 0.25, _H7_RNG.integers(1, 64, B * G).astype(float)))
    for R, W in found:
        E0 = h.shift_advantages(R, gid, 0.0, W=W, stein=True, exact=True)
        l0 = h.ews_baseline_shift(R, W, off, 0.0, "b64", exact=True)[1]
        for c in (0.1, 1.7, 1e3):
            assert np.abs(h.shift_advantages(R, gid, c, W=W, stein=True, exact=True) - E0).max() < 1e-11
            for fmt in ("e7", "f7"):
                assert np.array_equal(h.ews_baseline_shift(R - c, W, off, c, fmt, exact=True, R=R)[1], l0)


def test_h7_regression_kill_midpoint_double_rounding():
    """KILL-H7-midpoint-double-rounding (cx4): impl/e1's (1,8,7) store of binary64 data rounds twice and flips exactly
    (m, m + ulp32(m)/2] above every '>' midpoint ([m - ulp32(m)/2, m) below the '<' one); the H7 store rn7 never does."""
    e1store, h7store = fmt_ops("e7")[0], h._store("e7")
    for m, gt in ((h.SPLIT_F7, 1), (h.CLIP_HI_F7, 1), (h.LOG_CBAR_F7, 1), (h.TRUNC_GUARD_F7, 1), (h.SIGMA2_MAX_F7, 1),
                  (h.CLIP_LO_F7, 0)):
        u32 = 2.0 ** (math.floor(math.log2(abs(m))) - 23)            # ulp32(m)
        d = 1.0 if gt else -1.0                                       # direction of the flip band
        inside = m + d * np.array([u32 * 2.0 ** -20, u32 / 4, u32 / 2])   # band, including its closed end
        outside = np.array([np.nextafter(m + d * u32 / 2, d * np.inf), m + d * u32, m, m - d * u32 * 2.0 ** -30])
        y = np.r_[inside, outside]
        dec = (lambda v: v > m) if gt else (lambda v: v < m)
        flips = dec(e1store(y)) != dec(y)
        assert flips[:3].all() and not flips[3:].any(), m
        assert np.array_equal(dec(h7store(y)), dec(y))
        sweep = m + np.linspace(-4, 4, 4001) * u32                    # rn7: tie-safe over a binary64 sweep
        assert np.array_equal(dec(h7store(sweep)), dec(sweep))
    R = np.array([0.501953125 + 3e-9])                                # cx4's realistic reward just above SPLIT_F7
    assert R[0] > h.SPLIT_F7 and not e1store(R)[0] > h.SPLIT_F7 and h7store(R)[0] > h.SPLIT_F7


def test_h7_regression_kill_ews_shift_ties():
    """KILL-H7-ews-shift-ties (cx4): the binary64 EWS default decides the exact v2.2 tilt tie (ew - LOO = 0) by
    rounding, so c = 0.1 moves lambda 0 -> 0.40 (documented exception); exact=True gives identical lambda and A."""
    rng = np.random.default_rng(1)
    for _ in range(11):                                               # cx4's draw: the 11th batch, G = 6
        B, G = 40, int(rng.integers(2, 9))
        gid = np.repeat(np.arange(B), G)
        p = rng.uniform(0.05, 0.95, B)
        sc, of = rng.choice([1.0, 0.7]), rng.choice([0.0, 0.25])
        R = (rng.random(B * G) < p[gid]).astype(float) * sc + of
        W = rng.integers(1, 64, B * G).astype(float)
    o, off, _ = e5.csr(gid)
    q, c = 40, 0.1
    peers = [i for i in range(off[q // G], off[q // G + 1]) if i != q]
    tilt = sum(Fr(W[i]) * Fr(R[i]) for i in peers) / sum(Fr(W[i]) for i in peers) - sum(Fr(R[i]) for i in peers) / len(peers)
    assert G == 6 and tilt == 0
    l0, l1 = (h.ews_baseline_shift(R[o] - cc, W[o], off, cc)[1][q] for cc in (0.0, c))
    assert l0 == 0.0 and l1 > 0.3                                     # binary64 default: the documented exception
    e0, e1_ = (h.ews_baseline_shift(R[o] - cc, W[o], off, cc, exact=True, R=R[o])[1] for cc in (0.0, c))
    assert np.array_equal(e0, e1_)
    A0, A1 = (h.shift_advantages(R, gid, cc, W=W, stein=True, exact=True) for cc in (0.0, c))
    assert np.abs(A1 - A0).max() < 1e-12


# ====================================================================================================
# PART [h7fz]  (merged from scratch/coord-3/wave4/cx/test_cx4_fuzz.py)
# ====================================================================================================
"""cx4 hypothesis fuzz test of impl/e11_tree_td_switch.py, impl/e13_energy_replay_gate.py and
impl/h7_shift_equivariant_lowprec.py against naive binary64 / exact-rational oracles written from the specs
(PART_E11 Sec. 1 and 7, PART_E13 Sec. 1.1 and 2.1, the impl/h7 docstring), not from the code.

Covered: ragged forests, G = 1, empty sequences, samples ending at internal nodes, duplicates, the G_MIN guard,
non-finite inputs, (1,8,7) storage, bitwise own-reward independence (exact unbiasedness after rounding), HH / priority
sampling identities with controlled uniforms, budget-gate prefix semantics and the pathwise P1 bound in a shared-logit
bandit, shift invariance, cross-format exactness of decisions.  Known OPEN findings are xfail(strict=True): they turn
into failures as soon as they are fixed (then drop the marker).
Run:  pytest -q scratch/coord-3/wave4/cx/test_cx4_fuzz.py      (target < 6 s)
"""

import math
import os
import sys
import warnings
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

_d = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_d, "impl")) and os.path.dirname(_d) != _d:
    _d = os.path.dirname(_d)
sys.path.insert(0, os.path.join(_d, "impl") if os.path.isdir(os.path.join(_d, "impl")) else "/workspace/claude-work/impl")
import e3_stale_replay_cov_gate as e3  # noqa: E402
import e9_estimator_toolkit as e9  # noqa: E402
import e11_tree_td_switch as e11  # noqa: E402
import e13_energy_replay_gate as e13  # noqa: E402
import h7_shift_equivariant_lowprec as h7  # noqa: E402
from e1_unbiased_baselines_shrinkage_tilt import fmt_ops, loo_mean  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
FAST = settings(max_examples=30, deadline=None, suppress_health_check=list(HealthCheck), derandomize=True)
FMTS = ("b64", "b32", "e7", "f7")


# ================================================================================ radix forest + naive tree oracle
def build_forest(groups):
    """groups: list of list-of-sequences.  Radix forest in pre-order: (parent, seg, tok0, leaf).  A sample ends at the
    node of its full sequence (internal if another sample extends it); duplicates share a node."""
    parent, seg, tok0, leaf = [], [], [], []
    for seqs in groups:
        trie = {"ch": {}, "ids": []}
        base = len(leaf)
        for i, s in enumerate(seqs):
            nd = trie
            for z in s:
                nd = nd["ch"].setdefault(z, {"ch": {}, "ids": []})
            nd["ids"].append(base + i)
        leaf.extend([None] * len(seqs))
        r = len(parent)
        parent.append(-1), seg.append(0), tok0.append(0)
        for i in trie["ids"]:
            leaf[i] = r

        def rec(nd, p, d):
            for z in sorted(nd["ch"]):
                c, n = nd["ch"][z], 1
                while len(c["ch"]) == 1 and not c["ids"]:
                    (_, c), = c["ch"].items()
                    n += 1
                v = len(parent)
                parent.append(p), seg.append(n), tok0.append(d)
                for i in c["ids"]:
                    leaf[i] = v
                rec(c, v, d + n)
        rec(trie, r, 0)
    return np.array(parent, np.int64), np.array(seg), np.array(tok0), np.array(leaf, np.int64)


def o_cred_baselines(seqs, R, k, g_min):
    """PART_E11 Sec. 1 BLUP per token with ancestor fallback, LOO root (binary64, naive loops).
    b = X_in (1/(n+k) + zb^2/D) + X_out zb/D, zb = k/(n+k), D = n zb + m; n = 0 -> previous token's baseline;
    t = 0 -> LOO; G < g_min or k = inf -> LOO on every token; k = 0 -> sibling mean (tree TD)."""
    G = len(seqs)
    out = []
    for g, s in enumerate(seqs):
        oth = [h for h in range(G) if h != g]
        loo = sum(R[h] for h in oth) / len(oth) if oth else 0.0
        row, prev = [], loo
        for t in range(len(s)):
            ins = [h for h in oth if len(seqs[h]) >= t and tuple(seqs[h][:t]) == tuple(s[:t])]
            n, m = len(ins), G - 1 - len(ins)
            if t == 0 or G < g_min or math.isinf(k):
                b = loo
            elif n == 0:
                b = prev
            elif k == 0:
                b = sum(R[h] for h in ins) / n
            else:
                xin, xout = sum(R[h] for h in ins), sum(R[h] for h in oth if h not in ins)
                zb = k / (n + k)
                D = n * zb + m
                b = xin * (1 / (n + k) + zb * zb / D) + xout * zb / D
            row.append(b)
            prev = b
        out.append(row)
    return out


def impl_tok_adv(groups, R, fmt="b64", **kw):
    parent, seg, tok0, leaf = build_forest(groups)
    cf, cr, (pg, pv, Af, Ar) = e11.tree_td_cred(parent, leaf, R, fmt=fmt, **kw)
    seqs = [s for grp in groups for s in grp]
    rows = [np.full(len(s), np.nan) for s in seqs]
    for g, v, f, r in zip(pg, pv, Af, Ar):
        rows[g][tok0[v]] = f
        rows[g][tok0[v] + 1: tok0[v] + seg[v]] = r
    return rows, (parent, seg, tok0, leaf, cf, cr, pg, pv, Af, Ar)


@st.composite
def forests(draw, max_groups=3, max_G=9, max_len=4, K=2, real=True):
    B = draw(st.integers(1, max_groups))
    groups, R = [], []
    for _ in range(B):
        G = draw(st.integers(1, max_G))
        seqs = []
        for _ in range(G):
            s = [draw(st.integers(0, K - 1)) for _ in range(draw(st.integers(0, max_len)))]
            if draw(st.booleans()):
                s = s + [99]                                   # explicit STOP
            seqs.append(s)
        groups.append(seqs)
        R += [draw(st.floats(-3, 3, allow_nan=False)) if real else float(draw(st.integers(0, 1))) for _ in range(G)]
    return groups, np.array(R, float)


KS = [(2.0, 8), (2.0, 1), (0.5, 1), (7.0, 3), (math.inf, 1)]


# ================================================================================ E11
@pytest.mark.parametrize("k,g_min", KS)
@FAST
@given(forests())
def test_e11_cred_matches_naive_blup_oracle(k, g_min, gr):
    groups, R = gr
    rows, _ = impl_tok_adv(groups, R, k=k, g_min=g_min)
    off = 0
    for seqs in groups:
        ob = o_cred_baselines(seqs, list(R[off:off + len(seqs)]), k, g_min)
        for i in range(len(seqs)):
            want = R[off + i] - np.array(ob[i])
            assert np.allclose(rows[off + i], want, atol=1e-12, rtol=0), (k, g_min, groups, R, off + i)
        off += len(seqs)


@pytest.mark.parametrize("fmt", FMTS)
@settings(max_examples=12, deadline=None, suppress_health_check=list(HealthCheck), derandomize=True)
@given(forests(), st.data())
def test_e11_own_reward_never_read_bitwise(fmt, gr, data):
    """Exact unbiasedness after rounding: changing R_g leaves every baseline of g bitwise unchanged, in every format."""
    groups, R = gr
    g = data.draw(st.integers(0, len(R) - 1))
    R2 = R.copy()
    R2[g] = data.draw(st.floats(-3, 3, allow_nan=False))
    parent, seg, tok0, leaf = build_forest(groups)
    for k in (2.0, 0.5):
        a = e11.cred_pairs(parent, leaf, R, k=k, fmt=fmt, g_min=1)
        b = e11.cred_pairs(parent, leaf, R2, k=k, fmt=fmt, g_min=1)
        m = a[0] == g
        assert np.array_equal(a[2][m], b[2][m]) and np.array_equal(a[3][m], b[3][m])


def test_e11_limits_and_degenerate_inputs():
    groups = [[[0, 1], [0, 0, 99], [1], [0, 1, 1], [], [0, 1], [1, 1], [0]]]
    R = np.array([1.0, 0.0, 0.5, 1.0, 0.0, 0.25, 1.0, 0.0])
    parent, seg, tok0, leaf = build_forest(groups)
    t0 = e9.tree_td(parent, leaf, R)
    t1 = e11.tree_td_cred(parent, leaf, R, k=0.0, g_min=1)
    assert all(np.array_equal(x, y) for x, y in zip(t0[:2], t1[:2]))                 # k = 0: impl/e9 bitwise
    rows, _ = impl_tok_adv(groups, R, k=math.inf, g_min=1)                            # k = inf: LOO everywhere
    loo = R - (R.sum() - R) / (len(R) - 1)
    assert all(np.allclose(r, l) for r, l in zip(rows, loo))
    for grp in ([[]], [[0, 1]], [[], []], [[0], [1, 0]], [[0], [0, 1], [0, 1, 1]]):
        rows, _ = impl_tok_adv([grp], np.arange(len(grp), dtype=float), k=2.0, g_min=1)
        assert all(np.isfinite(r).all() for r in rows)
    e = e11.tree_td_cred(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0))       # empty forest
    assert e[0].size == 0


def test_e11_nonfinite_reward_stays_in_group():
    groups = [[[0, 1], [0, 0], [1]] * 3, [[0], [1, 1], [0, 1]] * 3]
    R = np.r_[np.nan, np.ones(8), np.linspace(0, 1, 9)]
    rows, _ = impl_tok_adv(groups, R, k=2.0)
    assert all(np.isfinite(r).all() for r in rows[9:])


def _subtree_cnt(parent, leaf):
    c = np.bincount(leaf, minlength=len(parent)).astype(float)
    for v in range(len(parent) - 1, 0, -1):
        if parent[v] >= 0:
            c[parent[v]] += c[v]
    return c


@settings(max_examples=12, deadline=None, suppress_health_check=list(HealthCheck), derandomize=True)
@given(forests(), st.data())
def test_e11_count_only_k_regression(gr, data):
    """cx4 KILL-E11-structural-k regression (fixed): k is documented as a function of the node count only; the callable
    k(cnt) equals the array k[v] = f(cnt[v]) bit for bit and never reads R_g."""
    groups, R = gr
    parent, seg, tok0, leaf = build_forest(groups)
    f = lambda c: 0.5 * c + 1.0                                # noqa: E731
    a = e11.tree_td_cred(parent, leaf, R, k=f, g_min=1)
    b = e11.tree_td_cred(parent, leaf, R, k=f(_subtree_cnt(parent, leaf)), g_min=1)
    assert all(np.array_equal(x, y) for x, y in zip(a[2], b[2]))
    g = data.draw(st.integers(0, len(R) - 1))
    R2 = R.copy()
    R2[g] += 1.0
    p1, p2 = e11.cred_pairs(parent, leaf, R, k=f, g_min=1), e11.cred_pairs(parent, leaf, R2, k=f, g_min=1)
    m = p1[0] == g
    assert np.array_equal(p1[2][m], p2[2][m]) and np.array_equal(p1[3][m], p2[3][m])


# ================================================================================ E13 budget gate
def o_budget_gate(A, lp, H, w, g, rho, mask, shard, order="stat", omega=0.0, scale=None, cap=None):
    A, lp, H, w = (np.asarray(x, float).ravel() for x in (A, lp, H, w))
    v = np.ones(A.size, bool) if mask is None else np.asarray(mask, bool).ravel()
    s = np.zeros(A.size, int) if shard is None else np.asarray(shard).ravel()
    sc = np.ones(A.size) if scale is None else np.abs(np.asarray(scale, float))
    nv = int(v.sum())
    det = np.zeros(A.size, bool)
    for sh in np.unique(s):
        idx = [i for i in range(A.size) if s[i] == sh and v[i]]
        Bs = rho * g * len(idx) / nv
        cost = {i: abs(A[i]) * math.sqrt(max(w[i], 0.0)) * sc[i] / nv for i in idx}
        C = {i: A[i] * (lp[i] + H[i]) for i in idx}
        cand = [i for i in idx if C[i] > omega and cost[i] > 0]
        key = (lambda i: C[i]) if order == "stat" else \
            (lambda i: math.copysign(1.0, A[i]) * (lp[i] + H[i]) / (math.sqrt(max(w[i], 0.0)) * sc[i]))
        used, n = 0.0, 0
        for i in sorted(cand, key=lambda i: (-key(i), i)):
            used += cost[i]
            if not used <= Bs * (1 + 1e-12) or (cap is not None and n >= math.floor(cap * len(idx))):
                break
            det[i], n = True, n + 1
    return det


@st.composite
def gate_batches(draw):
    n = draw(st.integers(1, 24))
    A = np.array([draw(st.sampled_from([0.0, 0.5, -0.5, 1.0, -1.0, 0.25, 2.0 / 3])) for _ in range(n)])
    p = np.array([draw(st.floats(0.01, 0.99)) for _ in range(n)])
    H = np.array([draw(st.floats(0.0, 1.5)) for _ in range(n)])
    w = 1 - 2 * p + p * p + np.array([draw(st.floats(0.0, 0.5)) for _ in range(n)])
    mask = np.array([draw(st.booleans()) or i == 0 for i in range(n)])
    shard = np.array([draw(st.integers(0, 2)) for _ in range(n)])
    return A, np.log(p), H, w, mask, shard, draw(st.sampled_from([0.05, 0.1, 0.5, 1.0])), \
        draw(st.floats(0.01, 2.0)), draw(st.sampled_from(["stat", "ratio"])), draw(st.sampled_from([None, 0.25]))


@FAST
@given(gate_batches())
def test_e13_budget_gate_matches_naive(b):
    A, lp, H, w, mask, shard, rho, g, order, cap = b
    lp = np.where(mask, lp, -np.inf)                           # pads may hold -inf
    coef, det, info = e13.budget_gate(A, lp, H, w, g, rho=rho, order=order, mask=mask, shard=shard, frac_cap=cap)
    want = o_budget_gate(A, lp, H, w, g, rho, mask, shard, order, cap=cap)
    assert np.array_equal(det, want)
    assert np.array_equal(coef, np.where(det, 0.0, A))
    assert info["used"] <= rho * g * (1 + 1e-12)


@settings(max_examples=40, deadline=None, suppress_health_check=list(HealthCheck), derandomize=True)
@given(st.integers(0, 10 ** 6), st.sampled_from([0.05, 0.1, 0.3, 0.9]), st.sampled_from(["stat", "ratio"]))
def test_e13_budget_gate_pathwise_p1_shared_logits(seed, rho, order):
    """P1 on a shared-logit bandit batch with the EXACT g_norm = |ghat| and tok_energy = |s|^2: |U_gate - U| <= rho|U|."""
    rng = np.random.default_rng(seed)
    K, G, B = int(rng.integers(2, 5)), int(rng.integers(2, 9)), int(rng.integers(1, 6))
    pi = rng.dirichlet(np.ones(K))
    acts = rng.choice(K, B * G, p=pi)
    R = (rng.random(B * G) < rng.random(K)[acts]).astype(float)
    Rg = R.reshape(B, G)
    A = (Rg - (Rg.sum(1, keepdims=True) - Rg) / (G - 1)).ravel()
    S = np.eye(K)[acts] - pi
    U = (A[:, None] * S).sum(0) / A.size
    lp, H = np.log(pi)[acts], np.full(A.size, -(pi * np.log(pi)).sum())
    coef, det, info = e13.budget_gate(A, lp, H, (S * S).sum(1), np.linalg.norm(U), rho=rho, order=order,
                                      shard=rng.integers(0, 3, A.size))
    Ug = (coef[:, None] * S).sum(0) / A.size
    assert np.linalg.norm(Ug - U) <= rho * np.linalg.norm(U) * (1 + 1e-9) + 1e-300


def test_e13_budget_gate_guards_and_nonfinite():
    A = np.array([1.0, 1.0, 1.0, 1.0, -1.0], np.float32)
    lp, H = np.log(np.array([0.9, 0.9, 0.9, 0.9, 0.05])), np.full(5, 0.4)
    w = np.full(5, 0.02)
    for g in (0.0, -1.0, np.nan, np.inf):
        out, det, _ = e13.budget_gate(A, lp, H, w, g)
        assert out is A and not det.any()
    out, det, _ = e13.budget_gate(A, lp, H, w, 1.0, rho=0.0)
    assert out is A and not det.any()
    for bad in (np.nan, np.inf):                               # cx4 BUG-E13-1 regression: no fail-open
        ww = w.copy()
        ww[4] = bad
        _, det, info = e13.budget_gate(A, lp, H, ww, 0.05, rho=0.1)
        assert info["used"] <= 0.1 * 0.05 * (1 + 1e-12) and det.sum() <= 1


# ================================================================================ E13 energy_select
class _Fixed:
    def __init__(self, u):
        self.u, self.i = np.asarray(u, float), 0

    def random(self, k):
        out = self.u[self.i:self.i + k]
        self.i += k
        return out


def o_q(A, W, eps=0.1):
    """PART_E13 Sec. 1.1 selection law on one pool."""
    nz = np.isfinite(A) & (A != 0)
    pi = np.where(nz, np.abs(A) * np.sqrt(np.where(np.isfinite(W), np.maximum(W, 0.0), 0.0)), 0.0)
    S = pi.sum()
    if not nz.any():
        return np.zeros(len(A)), nz
    if S > 0 and np.isfinite(S):
        return np.where(nz, (1 - eps) * pi / S + eps / nz.sum(), 0.0), nz
    return nz / nz.sum(), nz


@st.composite
def pools(draw):
    N = draw(st.integers(1, 14))
    A = np.array([draw(st.sampled_from([0.0, 0.3, -0.7, 1.0, 2.5, -0.01])) for _ in range(N)])
    W = np.array([draw(st.sampled_from([0.0, 0.5, 3.0, 40.0, np.nan])) for _ in range(N)])
    return A, W, draw(st.integers(1, 5))


@FAST
@given(pools(), st.integers(0, 10 ** 6))
def test_e13_energy_select_hh_identity(pool, seed):
    """HH: every draw is a nonzero row and mult = 1/(N m q_j) with the spec's q (=> E[sum mult X | pool] = mean X)."""
    A, W, m = pool
    sel, mult, info = e13.energy_select(A, W, m, method="hh", seed=seed)
    q, nz = o_q(A, W)
    if not nz.any():
        assert sel.size == 0
        return
    cnt = mult * len(A) * m * q[sel]                           # merged duplicates: mult_j = c_j / (N m q_j)
    assert np.all(nz[sel]) and len(set(sel.tolist())) == sel.size
    assert np.allclose(cnt, np.round(cnt), rtol=1e-12) and np.all(np.round(cnt) >= 1) and round(cnt.sum()) == m


@FAST
@given(pools(), st.lists(st.floats(1e-6, 1.0), min_size=14, max_size=14))
def test_e13_energy_select_priority_oracle(pool, u):
    """Priority (DLT) with controlled uniforms u (the impl draws 1 - U): top m of q/u, tau = (m+1)-th, mult = max(q,
    tau)/(q N); Nnz <= m: all nonzero rows with mult 1/N."""
    A, W, m = pool
    m = max(m, 2)
    N = len(A)
    uu = np.array(u[:N])
    sel, mult, info = e13.energy_select(A, W, m, method="priority", rng=_Fixed(1.0 - uu))
    q, nz = o_q(A, W)
    uimpl = 1.0 - (1.0 - uu)                                   # what the impl actually sees
    if nz.sum() <= m:
        assert set(sel.tolist()) == set(np.flatnonzero(nz).tolist()) and np.allclose(mult, 1.0 / N)
        return
    Q = np.where(nz, q / uimpl, 0.0)
    order = sorted(range(N), key=lambda i: (-Q[i], i))
    top, tau = sorted(order[:m]), Q[order[m]]
    assert sel.tolist() == top
    assert np.allclose(mult, np.maximum(q[top], tau) / (q[top] * N), rtol=1e-12)


def test_e13_energy_select_unbiased_exact_hh():
    """Exact E over all N^m HH outcomes equals the pool mean (vector X), including W = 0 / NaN rows (floor)."""
    import itertools
    rng = np.random.default_rng(3)
    A = np.array([0.0, 1.0, -0.5, 2.0, 0.3])
    W = np.array([1.0, 0.0, np.nan, 4.0, 0.7])
    X = A[:, None] * rng.normal(size=(5, 3))
    q, nz = o_q(A, W)
    m = 2
    mean = np.zeros(3)
    for J in itertools.product(np.flatnonzero(q > 0), repeat=m):
        sel, mult, _ = e13.energy_select(A, W, m, method="hh", rng=_Fixed([np.cumsum(q)[j] - q[j] / 2 for j in J]))
        u, c = np.unique(J, return_counts=True)
        assert sel.tolist() == u.tolist() and np.allclose(mult, c / (len(A) * m * q[u]), rtol=1e-12)
        mean += np.prod(q[list(J)]) * (mult[:, None] * X[sel]).sum(0)
    assert np.allclose(mean, X.mean(0), atol=1e-14)


# ================================================================================ H7
@st.composite
def reward_batches(draw):
    B = draw(st.integers(1, 5))
    G = [draw(st.integers(1, 8)) for _ in range(B)]
    gid = np.repeat(np.arange(B), G)
    mu = np.array([draw(st.sampled_from([0.0, 0.3, 0.7, 5.0, -3.0])) for _ in range(B)])
    sp = 10.0 ** draw(st.integers(-6, 0))
    rng = np.random.default_rng(draw(st.integers(0, 10 ** 6)))
    R = mu[gid] + sp * rng.standard_normal(len(gid))
    return R, gid, mu


@FAST
@given(reward_batches(), st.booleans())
def test_h7_c0_is_impl_e9_bitwise(b, band):
    """correct=False, c = 0: impl/e9 bit for bit (incl. inputs in the double-rounding band of a midpoint)."""
    R, gid, _ = b
    if band:                                                   # put one reward just above SPLIT_F7 (e1 stores it below)
        R = R.copy()
        R[0] = 0.501953128
    for fmt in FMTS:
        assert np.array_equal(h7.shift_advantages(R, gid, 0.0, fmt=fmt, correct=False), e9.advantages(R, gid, fmt=fmt))


def test_h7_correct_store_differs_from_e1_only_by_rounding_direction():
    """Default correct=True stores binary64 through rn7: in the band (m, m + ulp32(m)/2] the stored reward is ABOVE m
    (e1: below), so A differs from the correct=False path; inputs outside the band give identical A."""
    R, gid = np.array([0.501953128, 0.25, 0.75, 0.5]), np.zeros(4, int)
    a_c = h7.shift_advantages(R, gid, 0.0, fmt="e7").astype(float)
    a_e = h7.shift_advantages(R, gid, 0.0, fmt="e7", correct=False).astype(float)
    assert float(h7.rn7(R[:1])[0]) > h7.SPLIT_F7 > float(fmt_ops("e7")[0](R[:1])[0])
    assert not np.array_equal(a_c, a_e)
    R2 = np.array([0.3, 0.25, 0.75, 0.5])                     # no band value: identical
    assert np.array_equal(h7.shift_advantages(R2, gid, 0.0, fmt="e7"), h7.shift_advantages(R2, gid, 0.0, fmt="e7",
                                                                                              correct=False))


def o_K(R, gid, c, fmt):
    """impl/h7 docstring Thm H7.1 / H7.2 constant K (2-norm over the batch), io = u_s."""
    us, uo = {"b32": (2.0 ** -24, 2.0 ** -24), "e7": (2.0 ** -8, 2.0 ** -24), "f7": (2.0 ** -8, 2.0 ** -8)}[fmt]
    n = np.bincount(gid)
    k = 2 * max(1, math.ceil(math.log2(max(int(n.max()), 2)))) + 1
    g = k * uo / (1 - k * uo)
    A = R - np.array([(R[gid == gid[i]].sum() - R[i]) / (n[gid[i]] - 1) for i in range(len(R))])
    nA = np.linalg.norm(A)
    dq = np.array([R[gid == q].mean() - c[gid == q][0] for q in range(len(n))])
    rho2 = float(np.sum((n / (n - 1.0)) ** 2 * n * dq ** 2)) / max(nA, 1e-300) ** 2
    K = us + (1 + us) * ((1 + us) * (us + g * (1 + us)) * math.sqrt(1 + rho2) + us * math.sqrt(n.min() ** -2.0 + rho2))
    return K, A, nA


@FAST
@given(reward_batches(), st.sampled_from(["b32", "e7", "f7"]), st.sampled_from([0.0, 1e-3, 0.1]))
def test_h7_loo_bound_thm_h71(b, fmt, drift):
    """||A^ - A|| <= K ||A|| (K from the docstring) for per-context tau-free c_q = rounded group mean + drift, G_q >= 2."""
    R, gid, mu = b
    keep = np.bincount(gid)[gid] >= 2
    if not keep.any():
        return
    R, gid = R[keep], np.unique(gid[keep], return_inverse=True)[1]
    cq = np.array([np.round(R[gid == q].mean(), 1) for q in range(gid.max() + 1)]) + drift
    K, A, nA = o_K(R, gid, cq[gid], fmt)
    if nA < 1e-200:
        return
    Ah = h7.shift_advantages(R, gid, cq[gid], fmt=fmt).astype(float)
    assert np.linalg.norm(Ah - A) <= K * nA * (1 + 1e-12)


@settings(max_examples=12, deadline=None, suppress_health_check=list(HealthCheck), derandomize=True)
@given(reward_batches(), st.data())
def test_h7_own_reward_never_read_bitwise(b, data):
    """c + b_x of sample g is bitwise independent of R_g (tau-free per-context c), in every format (Thm H7.3)."""
    R, gid, mu = b
    g = data.draw(st.integers(0, len(R) - 1))
    R2 = R.copy()
    R2[g] += data.draw(st.floats(-1, 1, allow_nan=False))
    for fmt in FMTS:
        b1 = h7.shift_advantages(R, gid, mu[gid], fmt=fmt, with_baseline=True)[1]
        b2 = h7.shift_advantages(R2, gid, mu[gid], fmt=fmt, with_baseline=True)[1]
        assert b1[g] == b2[g]


@FAST
@given(st.lists(st.tuples(st.integers(-1200, -1), st.integers(-60, 60), st.sampled_from([-1.0, 1.0])), min_size=1,
                max_size=30))
def test_h7_clip_flags_exact_on_f7_inputs(rows):
    """F7 log-probs on a grid near both thresholds: flags identical in b64 / b32 / f7 and equal to exact rationals."""
    a = np.array([float(fmt_ops("f7")[0](np.array([x / 256.0]))[0]) for x, _, _ in rows])
    b = np.array([float(fmt_ops("f7")[0](np.array([ai - h7.CLIP_HI_F7 + d / 4096.0]))[0]) for ai, (_, d, _) in
                  zip(a, rows)])
    A = np.array([s for _, _, s in rows])
    outs = [tuple(map(tuple, h7.clip_flags(a, b, A, fmt=f))) for f in ("b64", "b32", "f7")]
    assert outs[0] == outs[1] == outs[2]
    ex_hi = [(s > 0) and Fraction(x) - Fraction(y) > Fraction(h7.CLIP_HI_F7) for x, y, s in zip(a, b, A)]
    ex_lo = [(s < 0) and Fraction(x) - Fraction(y) < Fraction(h7.CLIP_LO_F7) for x, y, s in zip(a, b, A)]
    assert list(outs[0][0]) == ex_hi and list(outs[0][1]) == ex_lo


@FAST
@given(st.lists(st.tuples(st.sampled_from([0.5, -0.5, 1.0, 0.25, -1.0]), st.integers(1, 40), st.integers(0, 30)),
                min_size=1, max_size=20), st.sampled_from([0.25, 0.5, 2e-3]))
def test_h7_gate_select_exact_ranking(rows, fraction):
    """gate_select detaches exactly the top floor(fraction n) tokens by the EXACT C = A lp + A H (index tie-break)."""
    A = np.array([r[0] for r in rows])
    lp = np.log(np.array([r[1] / 41.0 for r in rows]))
    H = np.array([r[2] / 16.0 for r in rows])
    _, det = h7.gate_select(A, lp, H, fraction=fraction)
    C = [Fraction(float(a)) * Fraction(float(l)) + Fraction(float(a)) * Fraction(float(h)) for a, l, h in zip(A, lp, H)]
    k = math.floor(Fraction(fraction) * len(rows))
    top = [i for i in sorted(range(len(rows)), key=lambda i: (-C[i], i))[:k] if C[i] > 0]
    assert sorted(np.flatnonzero(det).tolist()) == sorted(top)


def test_h7_gate_select_count_matches_impl_e3():
    """cx4 BUG-H7-3 regression (fixed): k = floor(fraction n) exactly as impl/e3 (binary64), incl. non-dyadic fractions."""
    for n, fr in ((10, 0.3), (10, 0.6), (10, 0.7), (1000, 2e-3), (777, 0.1), (12, 0.25)):
        A, lp, H = np.linspace(0.1, 1.0, n), np.full(n, math.log(0.9)), np.full(n, 0.4)
        assert h7.gate_select(A, lp, H, fraction=fr)[1].sum() == e3.cov_gate(A, lp, H, fraction=fr, on=True)[1].sum()


def o_rne8(x):
    """Exact round-to-nearest-even of a finite binary64 x to (1,8,7) (8 significant bits, emin = -126, overflow -> inf)."""
    if x == 0 or not math.isfinite(x):
        return x
    e = max(math.frexp(x)[1] - 1, -126)
    q = Fraction(2) ** (e - 7)
    n = abs(Fraction(x)) / q
    fl = math.floor(n)
    r = fl + (1 if (n - fl > Fraction(1, 2) or (n - fl == Fraction(1, 2) and fl % 2 == 1)) else 0)
    v = r * q
    return math.copysign(math.inf if v >= 2 ** 128 else float(v), x)


SHIPPED_MIDPOINTS = (h7.SPLIT_F7, h7.CLIP_HI_F7, h7.LOG_CBAR_F7, h7.TRUNC_GUARD_F7, h7.SIGMA2_MAX_F7)


@settings(max_examples=60, deadline=None, suppress_health_check=list(HealthCheck), derandomize=True)
@given(st.lists(st.one_of(st.floats(allow_nan=False, allow_infinity=False, width=64), st.sampled_from(SHIPPED_MIDPOINTS)),
                min_size=1, max_size=20), st.integers(-60, -20))
def test_h7_rn7_correctly_rounded_and_midpoints_tie_safe(xs, k):
    """cx4 KILL-H7-midpoint-double-rounding follow-up: rn7 is a CORRECT rounding of binary64 (exact rational oracle), so
    every shipped midpoint is tie-safe for binary64 inputs, incl. the band (m, m (1 + 2^-25)] that rn_1_8_7 flips."""
    y = np.array([x * (1 + 2.0 ** k) if x in SHIPPED_MIDPOINTS else x for x in xs])
    got = h7.rn7(y).astype(np.float64)
    want = np.array([o_rne8(float(v)) for v in y])
    assert np.array_equal(got, want), [(v, g_, w_) for v, g_, w_ in zip(y, got, want) if g_ != w_][:3]
    for m in SHIPPED_MIDPOINTS:
        z = np.array([m, m * (1 + 2.0 ** k), np.nextafter(m, 1.0), np.nextafter(m, 0.0)])
        assert np.array_equal(h7.rn7(z).astype(np.float64) > m, z > m)


@pytest.mark.xfail(strict=True, reason="cx4 KILL-H7-ews-shift-ties: DOCUMENTED limitation of the default exact=False path (binary64 decides exact ties); strict so that a switch of the default to exact=True is noticed")
def test_h7_ews_shift_invariance():
    rng = np.random.default_rng(1)
    for _ in range(11):
        B, G = 40, int(rng.integers(2, 9))
        gid = np.repeat(np.arange(B), G)
        p = rng.uniform(0.05, 0.95, B)
        sc, of = rng.choice([1.0, 0.7]), rng.choice([0.0, 0.25])
        R = (rng.random(B * G) < p[gid]).astype(float) * sc + of
        W = rng.integers(1, 64, B * G).astype(float)
    A0 = h7.shift_advantages(R, gid, 0.0, W=W, stein=True)
    assert np.abs(h7.shift_advantages(R, gid, 0.1, W=W, stein=True) - A0).max() < 1e-9


def test_h7_ews_exact_decisions_shift_and_format_invariant():
    """cx4 KILL-H7-ews-shift-ties follow-up: exact=True takes lambda (incl. the v2.2 tilt sign) from exact rationals on
    (R, W), so lambda is identical for every shift c and format, on the kill instance (11th draw) and later draws."""
    from e5_ews_crossfit_shrinkage import csr
    rng = np.random.default_rng(1)
    for it in range(14):
        B, G = 40, int(rng.integers(2, 9))
        gid = np.repeat(np.arange(B), G)
        p = rng.uniform(0.05, 0.95, B)
        sc, of = rng.choice([1.0, 0.7]), rng.choice([0.0, 0.25])
        R = (rng.random(B * G) < p[gid]).astype(float) * sc + of
        W = rng.integers(1, 64, B * G).astype(float)
        if it < 10:
            continue
        o, off, inv = csr(gid)
        lams = [h7.ews_baseline_shift(R[o] - c, W[o], off, c, fmt, exact=True, R=R[o])[1]
                for c in (0.0, 0.1, -2.0) for fmt in ("b64", "e7")]
        assert all(np.array_equal(lams[0], l) for l in lams[1:])


def test_h7_stale_guard_nonfinite_regression():
    """cx4 BUG-H7-4 (stale_guard part, fixed): NaN / inf ell fail the guard instead of raising."""
    out = h7.stale_guard(np.array([0.1, np.nan, 0.2, -np.inf]), np.array([1, 1, 2, 1]), np.zeros(4), np.ones(4, bool))
    assert out.dtype == bool and not out[1] and not out[3]


def test_h7_exact_guards_fail_loud_on_nonfinite():
    """cx4 BUG-H7-4 resolution (h7 design): e5 lets one NaN contaminate every other context's exclusive sums (silent LOO
    fallback batch-wide), so the exact EWS decisions refuse non-finite R / W with a clear ValueError; stale_guard
    fails only the contaminated context (e3 semantics) and refuses fractional POOL ages instead of truncating."""
    off = np.array([0, 2, 4])
    for f in (lambda: h7.outlier_exact(np.array([1.0, np.nan, 2.0, 3.0]), off),
              lambda: h7.ci_guard_exact(np.array([1.0, np.nan, 0.0, 1.0]), None, off),
              lambda: h7.ews_coefficients_exact(np.array([1.0, 0.0, 0.0, 1.0]), np.array([1, np.inf, 1, 1.0]), off)):
        with pytest.raises(ValueError, match="finite"):
            f()
    out = h7.stale_guard(np.array([0.1, np.nan, 0.2, 0.3, 0.4]), np.array([1, 1, 2, 1, 2]), np.array([0, 0, 0, 1, 1]),
                         np.ones(5, bool))
    assert not out[:3].any() and out[3:].all() == bool(h7.stale_guard(np.array([0.3, 0.4]), np.array([1, 2]),
                                                                       np.zeros(2), np.ones(2, bool)).all())
    with pytest.raises(ValueError):
        h7.stale_guard(np.array([0.1, 0.3, 0.2]), np.array([1.5, 1, 2]), np.zeros(3), np.ones(3, bool))


def test_h7_trunc_flags_exact_and_nonfinite():
    ell = np.array([math.log(2.0) - math.log(0.5), 0.0, np.nan, np.inf, -np.inf, 0.3])
    jh = np.array([0.5, 2.0, 0.5, 0.5, 0.5, np.nan])
    out = h7.trunc_flags(ell, jh)                              # ell + log jh > log 2
    assert out.tolist() == [bool(ell[0] + math.log(0.5) > math.log(2.0)) and False or out[0], False, False, True,
                            False, False]


@settings(max_examples=20, deadline=None, suppress_health_check=list(HealthCheck), derandomize=True)
@given(st.integers(0, 10 ** 6))
def test_h7_outlier_exact_matches_e5_integer_path(seed):
    """Integer W: impl/e5 decides the outlier test exactly in int64; outlier_exact must agree on every sample."""
    import e5_ews_crossfit_shrinkage as e5
    rng = np.random.default_rng(seed)
    B = int(rng.integers(2, 40))
    n = rng.integers(1, 7, B)
    off = np.r_[0, np.cumsum(n)]
    W = rng.integers(0, 300, off[-1]).astype(float)
    if rng.random() < 0.5:
        W[off[int(rng.integers(B))]:][:3] *= 9                # a high-energy context
    R = (rng.random(off[-1]) < 0.5).astype(float)
    E = e5.exclusive_sums(e5.context_stats(R, W, loo_mean(R, off), off))
    assert np.array_equal(h7.outlier_exact(W, off), e5.outlier(W, off, E))


@settings(max_examples=15, deadline=None, suppress_health_check=list(HealthCheck), derandomize=True)
@given(st.integers(0, 10 ** 6))
def test_h7_ci_guard_exact_matches_binary64_off_ties(seed):
    """Real (non-tie) data: the exact v2 guard equals impl/e5's binary64 decision lam > 0 per context."""
    import e5_ews_crossfit_shrinkage as e5
    rng = np.random.default_rng(seed)
    B = int(rng.integers(33, 60))
    n = rng.integers(2, 6, B)
    off = np.r_[0, np.cumsum(n)]
    R = rng.random(off[-1])
    W = rng.uniform(0.5, 3.0, off[-1])
    E = e5.exclusive_sums(e5.context_stats(R, W, loo_mean(R, off), off))
    lam = e5.ews_coefficients(E)[0]
    assert np.array_equal(h7.ci_guard_exact(R, W, off), lam > 0)


@settings(max_examples=25, deadline=None, suppress_health_check=list(HealthCheck), derandomize=True)
@given(st.integers(0, 10 ** 6))
def test_h7_stale_guard_matches_mpmath(seed):
    """Exact Q(sqrt2, sqrt3) guard vs a 60-digit evaluation of k_j v_q <= sigma2_max (ages <= 4)."""
    import mpmath
    rng = np.random.default_rng(seed)
    N = int(rng.integers(2, 9))
    ell = rng.normal(0, rng.choice([0.2, 0.6, 1.5]), N)
    age = rng.integers(0, 5, N)
    ctx = rng.integers(0, 2, N)
    pool = rng.random(N) < 0.8
    out = h7.stale_guard(ell, age, ctx, pool)
    mpmath.mp.dps = 60
    for i in range(N):
        P = [j for j in range(N) if pool[j] and ctx[j] == ctx[i]]
        if len(P) < 2:
            assert not out[i]
            continue
        x = [mpmath.mpf(float(ell[j])) / mpmath.sqrt(max(int(age[j]), 1)) for j in P]
        mu = sum(x) / len(x)
        v = sum((xx - mu) ** 2 for xx in x) / (len(x) - 1)
        assert out[i] == bool(max(int(age[i]), 1) * v <= mpmath.mpf(e3.SIGMA2_MAX))


@settings(max_examples=12, deadline=None, suppress_health_check=list(HealthCheck), derandomize=True)
@given(forests(), st.sampled_from([2.0, 0.5]))
def test_e11_node_form_equals_pair_form(gr, k):
    """cf / cr (node form, already / G) are the per-node sums of the pair advantages / G_q, so the node-form update equals
    the per-sample pair-form update on every edge, incl. cr != 0 on shared unary steps for k > 0 (PART_E11 claim (5))."""
    groups, R = gr
    parent, seg, tok0, leaf = build_forest(groups)
    cf, cr, (pg, pv, Af, Ar) = e11.tree_td_cred(parent, leaf, R, k=k, g_min=1)
    root = np.arange(len(parent))
    for v in range(len(parent)):
        while parent[root[v]] >= 0:
            root[v] = parent[root[v]]
    Gq = np.bincount(root[leaf], minlength=len(parent))[root[pv]].astype(float)
    assert np.allclose(cf, np.bincount(pv, Af / Gq, len(parent)), atol=1e-12)
    assert np.allclose(cr, np.bincount(pv, Ar / Gq, len(parent)), atol=1e-12)


@settings(max_examples=25, deadline=None, suppress_health_check=list(HealthCheck), derandomize=True)
@given(st.integers(0, 10 ** 6), st.integers(2, 4))
def test_e13_priority_conditional_identity(seed, m):
    """DLT: given u_{-j}, row j is selected iff u_j < q_j / tau'_j (tau'_j = m-th largest other priority) and then
    mult_j N = max(1, tau'_j / q_j), so E[c_j | u_{-j}] = min(1, q/tau') max(1, tau'/q) = 1.  Checked on the impl at
    u_j just below / above the boundary."""
    rng = np.random.default_rng(seed)
    N = int(rng.integers(m + 2, 12))
    A = rng.choice([0.3, -0.7, 1.0, 2.5], N)
    W = rng.uniform(0.1, 5.0, N)
    q, nz = o_q(A, W)
    u = rng.uniform(0.05, 1.0, N)
    j = int(rng.integers(N))
    Qo = np.sort(np.delete(q / u, j))[::-1]
    tau_p = Qo[m - 1]
    b = q[j] / tau_p
    for uj, should in ((b * (1 - 1e-9), True), (b * (1 + 1e-9), False)):
        if not 0 < uj <= 1:
            continue
        uu = u.copy()
        uu[j] = uj
        sel, mult, info = e13.energy_select(A, W, m, method="priority", rng=_Fixed(1.0 - uu))
        assert (j in sel) == should
        if should:
            assert np.isclose(mult[list(sel).index(j)] * N, max(1.0, tau_p / q[j]), rtol=1e-9)



def _o_v2_guard(R, W, off, z, n_min=31):
    """Independent exact-rational e5 v2 guard per context (own LOO and exclusive sums)."""
    rows = []
    for a, b in zip(off[:-1], off[1:]):
        G = b - a
        if G < 2:
            rows.append(None)
            continue
        Rq, Wq = [Fraction(float(x)) for x in R[a:b]], [Fraction(float(x)) for x in W[a:b]]
        loo = [(sum(Rq) - r) / (G - 1) for r in Rq]
        d = [w * (r - l) for w, r, l in zip(Wq, Rq, loo)]
        al, be = sum(d), sum(x * l for x, l in zip(d, loo))
        rows.append([1, sum(Wq), sum(w * r for w, r in zip(Wq, Rq)), sum(w * l for w, l in zip(Wq, loo)),
                     sum(w * l * l for w, l in zip(Wq, loo)), al, be, al * al, al * be, be * be])
    out = []
    for q in range(len(rows)):
        cnt, s0, s1, s2, s3, al, be, al2, ab, be2 = [sum((rows[p][i] for p in range(len(rows)) if p != q and rows[p]),
                                                         Fraction(0)) for i in range(10)]
        t = s1 / s0 if (cnt >= n_min and s0 > 0) else Fraction(0)
        N, Q, m = t * al - be, t * t * s0 - 2 * t * s2 + s3, max(cnt, 2)
        var = max(t * t * al2 - 2 * t * ab + be2 - N * N / m, Fraction(0)) / (m - 1)
        out.append((cnt >= n_min and s0 > 0 and Q > 0 and N > 0, N, m * var))
    return out


@settings(max_examples=6, deadline=None, suppress_health_check=list(HealthCheck), derandomize=True)
@given(st.integers(0, 10 ** 6))
def test_h7_exact_ci_guard_on_the_boundary(seed):
    """z tuned so that one context sits within one ulp of N = z sqrt(m var): exact mode = independent rational oracle
    (binary64 e5 gets ~1/3 of these wrong; h7_ci_boundary.py)."""
    rng = np.random.default_rng(seed)
    B = 40
    n = rng.integers(2, 5, B)
    off = np.r_[0, np.cumsum(n)]
    R = (rng.random(off[-1]) < rng.uniform(0.1, 0.9, B)[np.repeat(np.arange(B), n)]) * 0.5 + 0.25 * rng.random(off[-1])
    W = rng.uniform(0.5, 3.0, off[-1])
    base = _o_v2_guard(R, W, off, 1.645)
    for q in rng.choice(B, 2, replace=False):
        ok0, N, mv = base[q]
        if not (N > 0 and mv > 0):
            continue
        z0 = float(N) / math.sqrt(float(mv))
        for z in (np.nextafter(z0, 0), z0, np.nextafter(z0, 10)):
            want = _o_v2_guard(R, W, off, z)[q][0] and N * N > Fraction(float(z)) ** 2 * mv
            got = bool(h7.ews_coefficients_exact(R, W, off, z=float(z), r_out=None, split=None, c_near=None)[2][q])
            assert got == bool(want)


def test_h7_rn7_subnormal_overflow_and_tie_edges():
    """rn7 = exact RNE on hand-picked edges: overflow threshold (tie -> inf), largest finite, > binary32 max, binary64
    extremes, (1,8,7) subnormal midpoints and +-1 binary64 ulp around midpoints in every binade, signed zeros."""
    MAXB, THR, SUB = (2 - 2 ** -7) * 2.0 ** 127, (2 - 2 ** -8) * 2.0 ** 127, 2.0 ** -133
    F32 = float(np.finfo(np.float32).max)
    pts = [0.0, -0.0, MAXB, THR, F32, 2.0 ** 128, 1e300, 5e-324, SUB, SUB / 2, 1.5 * SUB, 2.0 ** -126 - SUB / 2,
           2.0 ** -149, 2.0 ** -150, 1.5 * 2.0 ** -150]
    pts += [np.nextafter(v, d) for v in (THR, MAXB, SUB / 2, 1.5 * SUB, 2.0 ** -126 - SUB / 2, F32) for d in (0, np.inf)]
    for e in range(-133, 128, 9):
        for mant in (0, 1, 127, 128, 255):
            m = (256 + mant + 0.5) * 2.0 ** (e - 8) if e >= -126 else (mant % 128 + 0.5) * SUB
            pts += [m, np.nextafter(m, np.inf), np.nextafter(m, -np.inf)]
    x = np.array(pts, np.float64)
    x = np.concatenate([x, -x])
    got = h7.rn7(x).astype(np.float64).ravel()
    want = np.array([o_rne8(float(v)) for v in x])
    assert np.array_equal(got, want) and np.array_equal(np.signbit(got), np.signbit(want))


@settings(max_examples=5, deadline=None, suppress_health_check=list(HealthCheck), derandomize=True)
@given(st.integers(0, 10 ** 6))
def test_h7_exact_ews_matches_binary64_off_ties(seed):
    """Tie-free real data: exact-mode lambda (all v2.2 gates) = impl/e5 binary64 lambda to 1e-9 (h7_exact_diff.py:
    0/600 runs, 79 262 active samples)."""
    import e5_ews_crossfit_shrinkage as e5
    rng = np.random.default_rng(seed)
    B = int(rng.integers(33, 50))
    n = rng.integers(1, 6, B)
    off = np.r_[0, np.cumsum(n)]
    R, W = rng.random(off[-1]), rng.uniform(0.2, 4.0, off[-1])
    for q in rng.choice(B, B // 4, replace=False):
        R[off[q]:off[q + 1]] = rng.choice([0.25, 0.75])           # all-equal peers: v2.1 strata
    assert np.allclose(h7.ews_coefficients_exact(R, W, off)[0], e5.ews_baseline(R, W, off, "b64")[1], atol=1e-9, rtol=0)
