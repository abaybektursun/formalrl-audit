"""
C2 (frozen block-scaled 4-bit banks + thin low-rank perturbations): exact-arithmetic-level verification of
the forward / reverse-mode contraction algebra of DERIVATION.md.   Run:  pytest -q test_c2_algebra_piece.py

Oracle  : c2_ref.forward_ref / adjoint_ref   (dense dequantised + merged matrices, dense M x d cotangents,
          plain loop over routing entries) and c2_ref.jvp_complex_step (derivative-free JVP).
Subject : c2_ref.forward_fused / adjoint_fused (bucketed; strategy 'F' never forms an M x d object).

Checks  : forward agreement (< 1e-12 rel), every cotangent against the oracle (< 1e-11 abs), by the
          dot-product test with a complex-step JVP (< 1e-11 abs) and by central finite differences, for
          both activations, K in {1,2,3}, s in {0,1,4}, ragged routing and all edge cases of section 8;
          80-digit mpmath and symbolic (generic phi) runs of the very same code; exact FLOP ledger.
"""
import itertools
import os
import sys
from fractions import Fraction

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c2_ref as C  # noqa: E402

N, D_IN, M, P_OUT, E = 37, 48, 32, 24, 6
TOL_FWD_REL = 1e-12
TOL_ADJ_ABS = 1e-11
TOL_DOT_ABS = 1e-11
TOL_FD_REL = 1e-6


# --------------------------------------------------------------------------------------------- helpers
ALL_CHECKS = []          # worst errors of every _full_check call (reported by test_zz_report)


def _problem(seed, K=2, s=4, phi="silu", shared=False, d=D_IN, n=N, e=E, alpha=0.5, block=16, repeat=False):
    rng = np.random.default_rng(seed)
    bank, P = C.make_bank(rng, e, d, M, P_OUT, s, phi=phi, beta=1.3, tau=1.7, shared_A=shared, block=block,
                          alpha=alpha)
    rt = C.make_routing_topk(rng, n, e, K, allow_repeat=repeat)
    x = rng.standard_normal((n, d))
    ybar = rng.standard_normal((n, P_OUT))
    return rng, bank, P, rt, x, ybar


def _ragged_routing(rng, n=N, e=E, empty_op=5):
    """Variable K per row (0..e-1 operators), one operator never used, zero weights, repeated operators."""
    rows, ops = [], []
    for i in range(n):
        k = int(rng.integers(0, e))                       # some rows have no operator at all
        for r in rng.permutation(e - 1)[:k]:
            r = int(r) if r < empty_op else int(r) + 1
            if r != empty_op:
                rows.append(i)
                ops.append(r)
    rows += [3, 3, 7]                                     # repeated (row, op) pairs
    ops += [ops[rows.index(3)] if 3 in rows[:-3] else 0] * 2 + [1]
    rows.append(7)
    ops.append(1)
    rows, ops = np.array(rows), np.array(ops)
    w = rng.standard_normal(len(rows))
    w[::5] = 0.0                                          # exact zero weights
    return C.Routing(rows, ops, w, n, e)


def _maxabs(a):
    a = np.asarray(a, dtype=float)
    return float(np.max(np.abs(a))) if a.size else 0.0


def _cot_err(a, b):
    assert set(a) == set(b)
    return max(_maxabs(np.asarray(a[k], dtype=float) - np.asarray(b[k], dtype=float)) for k in a)


def _directions(rng, P, x, rt):
    dirs = {k: rng.standard_normal(np.shape(P[k])) for k in P}
    dirs["x"] = rng.standard_normal(x.shape)
    dirs["w"] = rng.standard_normal(rt.w.shape)
    return dirs


def _jvp(bank, P, x, rt, k, dv):
    if k == "x":
        return C.jvp_complex_step(bank, P, x, rt, dx=dv)
    if k == "w":
        return C.jvp_complex_step(bank, P, x, rt, dw=dv)
    return C.jvp_complex_step(bank, P, x, rt, dparams={k: dv})


def _dot_errors(rng, bank, P, x, rt, ybar, cot):
    """Per-cotangent dot-product test  <ybar, J_k dv> == <cot_k, dv>  with the complex-step JVP oracle."""
    out = {}
    for k, dv in _directions(rng, P, x, rt).items():
        lhs = float(np.sum(ybar * _jvp(bank, P, x, rt, k, dv)))
        rhs = float(np.sum(np.asarray(cot[k]) * dv))
        out[k] = (abs(lhs - rhs), abs(lhs))
    return out


def _fd_errors(rng, bank, P, x, rt, ybar, cot, h_unit=3e-5):
    """Per-cotangent central finite difference of  L = <ybar, forward_ref>  along a random direction
    (step h_unit measured along the UNIT direction, so truncation does not grow with the group size)."""
    out = {}

    def L(Pp, xx, ww):
        return float(np.sum(ybar * C.forward_ref(bank, Pp, xx, rt.with_w(ww))))

    for k, dv in _directions(rng, P, x, rt).items():
        h = h_unit / max(float(np.linalg.norm(dv)), 1e-300)
        if k == "x":
            fd = (L(P, x + h * dv, rt.w) - L(P, x - h * dv, rt.w)) / (2 * h)
        elif k == "w":
            fd = (L(P, x, rt.w + h * dv) - L(P, x, rt.w - h * dv)) / (2 * h)
        else:
            Pp, Pm = dict(P), dict(P)
            Pp[k] = P[k] + h * dv
            Pm[k] = P[k] - h * dv
            fd = (L(Pp, x, rt.w) - L(Pm, x, rt.w)) / (2 * h)
        an = float(np.sum(np.asarray(cot[k]) * dv))
        out[k] = abs(fd - an) / max(1.0, abs(an))
    return out


def _full_check(seed, bank, P, rt, x, ybar, variants=(("F", False, "full"),), fd=True):
    """Forward + all cotangents: fused vs oracle, dot-product test, finite differences.  Returns worst errors."""
    rng = np.random.default_rng(seed + 991)
    y0 = C.forward_ref(bank, P, x, rt)
    a0 = C.adjoint_ref(bank, P, x, rt, ybar)
    scale = max(_maxabs(y0), 1e-300)
    worst = {"fwd": 0.0, "adj": 0.0, "dot": 0.0, "fd": 0.0}
    cot = None
    for st, packed, save in variants:
        y1, cache = C.forward_fused(bank, P, x, rt, save=save, packed=packed, strategy=st)
        cot = C.adjoint_fused(bank, P, x, rt, ybar, cache, packed=packed)
        worst["fwd"] = max(worst["fwd"], _maxabs(y1 - y0) / scale)
        worst["adj"] = max(worst["adj"], _cot_err(cot, a0))
        for k, (err, _) in _dot_errors(rng, bank, P, x, rt, ybar, cot).items():
            worst["dot"] = max(worst["dot"], err)
            assert err < TOL_DOT_ABS, (st, packed, save, k, err)
    if fd:
        for k, err in _fd_errors(rng, bank, P, x, rt, ybar, cot).items():
            worst["fd"] = max(worst["fd"], err)
            assert err < TOL_FD_REL, (k, err)
    assert worst["fwd"] < TOL_FWD_REL, worst
    assert worst["adj"] < TOL_ADJ_ABS, worst
    ALL_CHECKS.append(worst)
    return worst


# --------------------------------------------------------------------------------------------- kernels (sec. 1-2)
@pytest.mark.parametrize("d,block", [(48, 16), (40, 16), (16, 16), (7, 16), (50, 8)])
def test_kernel_forward_adjoint_duality(d, block):
    rng = np.random.default_rng(d * 100 + block)
    Q = C.quantize_rows(rng.standard_normal((M, d)), block)
    What = Q.dense()
    # codes on the 4-bit grid, one scale per (row, block of `block` input columns)
    assert set(np.unique(np.abs(Q.codes))) <= {0, .5, 1, 1.5, 2, 3, 4, 6}
    assert Q.scales.shape == (M, -(-d // block))
    X = rng.standard_normal((11, d))
    Zb = rng.standard_normal((11, M))
    Z = C.qmul_after(X, Q)
    Xb = C.qmul_before(Zb, Q)
    # Prop 1.1 (forward) and Prop 2.1 (adjoint = scale-before contraction)
    assert _maxabs(Z - X @ What.T) / _maxabs(Z) < 1e-14
    assert _maxabs(Xb - Zb @ What) / _maxabs(Xb) < 1e-14
    assert abs(np.sum(Z * Zb) - np.sum(X * Xb)) < 1e-11
    # loop-interchanged (register dequantisation) kernels compute the same maps
    assert _maxabs(C.qmul_regdequant(X, Q) - Z) / _maxabs(Z) < 1e-14
    assert _maxabs(C.qmul_regdequant_T(Zb, Q) - Xb) / _maxabs(Xb) < 1e-14
    # merged register strips  Sc*C + alpha*B*A
    A, B, al = rng.standard_normal((3, d)), rng.standard_normal((M, 3)), 0.37
    W = What + al * B @ A
    assert _maxabs(C.qlr_strip_forward(X, Q, B, A, al) - X @ W.T) / _maxabs(X @ W.T) < 1e-14
    assert _maxabs(C.qlr_strip_adjoint(Zb, Q, B, A, al) - Zb @ W) / _maxabs(Zb @ W) < 1e-14
    # the same merged contraction one M x block block-column at a time (BLAS-3 form of strategy R)
    Zc = np.zeros_like(Z)
    for b in range(Q.nb):
        sl = Q.cols(b)
        Zc += X[:, sl] @ (Q.scales[:, b][:, None] * Q.codes[:, sl] + (al * B) @ A[:, sl]).T
    assert _maxabs(Zc - X @ W.T) / _maxabs(X @ W.T) < 1e-14


def test_dual_layout_is_the_adjoint_contraction():
    """Layout L2 (blocks along the OUTPUT axis): W2 = L2(C', S') with C' (M x d), S' (d x M/16).
    Its forward X W2^T is literally qmul_before(X, Qt) with Qt = L1-layout of W2^T, and its adjoint is
    qmul_after: forward of one layout == adjoint contraction of the other (Prop. 2.1)."""
    rng = np.random.default_rng(5)
    d = 40
    Qt = C.quantize_rows(rng.standard_normal((d, M)), 16)     # rows = input index k, blocks along output j
    W2 = Qt.dense().T                                         # M x d, one scale per (output block, column k)
    Sp = Qt.scales                                            # (d, M/16)
    for c in range(M // 16):                                  # check the L2 structure entrywise
        blk = slice(16 * c, 16 * c + 16)
        assert np.array_equal(W2[blk, :], Qt.codes[:, blk].T * Sp[:, c][None, :])
    X = rng.standard_normal((9, d))
    Zb = rng.standard_normal((9, M))
    assert _maxabs(C.qmul_before(X, Qt) - X @ W2.T) < 1e-13          # L2 forward  = "scale, then accumulate"
    assert _maxabs(C.qmul_after(Zb, Qt) - Zb @ W2) < 1e-13           # L2 adjoint  = "accumulate, then scale"


def test_kernel_exact_operation_counts():
    """Prop. 1.2: accumulate-then-scale and scale-then-accumulate use exactly d + nb multiplies and d - 1
    additions per (i, j) (dense: d and d - 1); the register-dequantised order uses M*d extra multiplies
    per sweep independent of n.  Counted on scalar loops."""
    for d, block in [(48, 16), (40, 16), (7, 4)]:
        nb = -(-d // block)
        blocks = [range(b * block, min((b + 1) * block, d)) for b in range(nb)]
        n, m = 3, 2
        mul = add = 0
        for _i in range(n):                                   # accumulate, then scale
            for _j in range(m):
                first_blk = True
                for B in blocks:
                    mul += len(B)
                    add += len(B) - 1
                    mul += 1                                  # scale
                    add += 0 if first_blk else 1              # into Z[i, j]
                    first_blk = False
        assert (mul, add) == (n * m * (d + nb), n * m * (d - 1))
        mul = add = 0
        fresh = set()
        for _i in range(n):                                   # scale, then accumulate (adjoint)
            for j in range(m):
                for b, B in enumerate(blocks):
                    mul += 1                                  # Zbar[i, j] * Sc[j, b]
                    for k in B:
                        mul += 1
                        key = (_i, k)
                        add += 0 if key not in fresh and not fresh.add(key) else 1
        assert mul == n * m * (d + nb) and add == n * d * (m - 1)       # dense adjoint: n*m*d mult, n*d*(m-1) add
        assert C.Flops() == {}
        fl_a, fl_r = C.Flops(), C.Flops()
        Q = C.quantize_rows(np.ones((m, d)), block)
        C.qmul_after(np.ones((n, d)), Q, fl_a)
        C.qmul_regdequant(np.ones((n, d)), Q, fl_r)
        assert fl_a["q"] == 2 * n * m * d + n * m * nb and fl_r["q"] == 2 * n * m * d + m * d


# --------------------------------------------------------------------------------------------- main grid (sec. 3)
RESULTS = {}


@pytest.mark.parametrize("phi,K,s", list(itertools.product(("silu", "softcap"), (1, 2, 3), (0, 1, 4))))
def test_forward_and_every_cotangent(phi, K, s):
    seed = 1000 + 100 * K + 10 * s + (phi == "silu")
    rng, bank, P, rt, x, ybar = _problem(seed, K=K, s=s, phi=phi)
    variants = [("F", False, "full"), ("F", True, "lean"), ("F", False, "none")]
    RESULTS[(phi, K, s)] = _full_check(seed, bank, P, rt, x, ybar, variants)


@pytest.mark.parametrize("phi,s", [("silu", 4), ("softcap", 1), ("silu", 0)])
def test_shared_right_factor_and_packed(phi, s):
    """Packed [G; U]: shared A (rank s) and general (rank 2s, block-diagonal left factor)."""
    for shared in (True, False):
        rng, bank, P, rt, x, ybar = _problem(77 + s, K=3, s=s, phi=phi, shared=shared)
        assert ("AU" in P) == (not shared)
        variants = [("F", pk, sv) for pk in (True, False) for sv in ("full", "lean", "none")]
        _full_check(77 + s, bank, P, rt, x, ybar, variants, fd=shared)


@pytest.mark.parametrize("st", ["Fr", "R", "MF", "M", "Hy"])
def test_other_strategies_compute_the_same_map(st):
    rng, bank, P, rt, x, ybar = _problem(31, K=2, s=4, phi="softcap")
    y0 = C.forward_ref(bank, P, x, rt)
    a0 = C.adjoint_ref(bank, P, x, rt, ybar)
    thr = float(np.median(rt.bucket_sizes()))
    for save in ("full", "none"):
        y1, cache = C.forward_fused(bank, P, x, rt, save=save, strategy=st, hy_threshold=thr)
        a1 = C.adjoint_fused(bank, P, x, rt, ybar, cache)
        assert _maxabs(y1 - y0) / _maxabs(y0) < TOL_FWD_REL
        assert _cot_err(a1, a0) < TOL_ADJ_ABS


def test_no_dense_M_by_d_object_shape_audit():
    """Theorem 3.2: every named intermediate of strategy 'F' has one of the thin shapes; none carries both
    an output-width (M or 2M) and the input-width d."""
    for shared, packed, save, s in itertools.product((False, True), (False, True), ("full", "none"), (0, 4)):
        rng, bank, P, rt, x, ybar = _problem(9, K=2, s=s, shared=shared)
        au = C.Audit()
        y, cache = C.forward_fused(bank, P, x, rt, save=save, packed=packed, audit=au)
        C.adjoint_fused(bank, P, x, rt, ybar, cache, packed=packed, audit=au)
        sizes = rt.bucket_sizes()
        assert len(au) > 0
        for name, shape, sym in au:
            assert not ({"M", "2M"} & set(sym) and "d" in sym), (name, sym)
            val = {"d": D_IN, "M": M, "2M": 2 * M, "s": s, "2s": 2 * s, "p": P_OUT}
            assert len(shape) == len(sym)
            for got, sy in zip(shape, sym):
                assert (got in sizes) if sy == "N_r" else (got == val[sy]), (name, shape, sym)
        assert not cache["W"]


# --------------------------------------------------------------------------------------------- edge cases (sec. 8)
def test_ragged_routing_empty_buckets_zero_weights_repeats():
    for phi in ("silu", "softcap"):
        rng, bank, P, _, x, ybar = _problem(4242, s=4, phi=phi)
        rt = _ragged_routing(rng)
        sizes = rt.bucket_sizes()
        assert sizes[5] == 0 and len(set(sizes)) > 2                       # empty bucket, ragged
        assert np.sum(rt.w == 0) >= 5
        key = rt.rows * E + rt.ops
        assert len(np.unique(key)) < len(key)                              # repeated (row, op) pairs present
        variants = [("F", False, "full"), ("F", True, "none")]
        _full_check(4242, bank, P, rt, x, ybar, variants)
        y, cache = C.forward_fused(bank, P, x, rt)
        cot = C.adjoint_fused(bank, P, x, rt, ybar, cache)
        ora = C.adjoint_ref(bank, P, x, rt, ybar)
        # (a) empty bucket: exact zeros; skipping it changes nothing
        for k in ("AG", "BG", "AU", "BU", "g", "u", "D"):
            assert not np.any(cot[k][5])
        y2, c2 = C.forward_fused(bank, P, x, rt, skip_empty=True)
        cot2 = C.adjoint_fused(bank, P, x, rt, ybar, c2, skip_empty=True)
        assert np.array_equal(y, y2) and _cot_err(cot, cot2) == 0.0
        # (b) w = 0: the entry contributes nothing to y / parameters / x, but its own cotangent is NOT zero
        z = rt.w == 0
        assert np.min(np.abs(cot["w"][z])) > 1e-6 and _maxabs(cot["w"][z] - ora["w"][z]) < TOL_ADJ_ABS
        rt_drop = C.Routing(rt.rows[~z], rt.ops[~z], rt.w[~z], rt.N, rt.E)
        y3, c3 = C.forward_fused(bank, P, x, rt_drop)
        cot3 = C.adjoint_fused(bank, P, x, rt_drop, ybar, c3)
        assert _maxabs(y3 - y) < 1e-12
        for k in cot:
            if k != "w":
                assert _maxabs(np.asarray(cot3[k]) - np.asarray(cot[k])) < TOL_ADJ_ABS, k
        # (c) repeated operators == coalesced routing (weights add; each repeat gets the same wbar)
        rt_c, inv = rt.coalesce()
        y4, c4 = C.forward_fused(bank, P, x, rt_c)
        cot4 = C.adjoint_fused(bank, P, x, rt_c, ybar, c4)
        assert _maxabs(y4 - y) < 1e-12
        assert _maxabs(cot4["w"][inv] - cot["w"]) < TOL_ADJ_ABS
        for k in cot:
            if k != "w":
                assert _maxabs(np.asarray(cot4[k]) - np.asarray(cot[k])) < TOL_ADJ_ABS, k


def test_buffered_scatter_is_wrong_with_repeated_operators(monkeypatch):
    """Refuted implementation claim (Prop. 8.4): `dst[I_r] += vals` is NOT a valid scatter when a row lists
    the same operator twice -- it must accumulate."""
    rng, bank, P, _, x, ybar = _problem(5151, s=1)
    rt = _ragged_routing(rng)
    y0 = C.forward_ref(bank, P, x, rt)
    a0 = C.adjoint_ref(bank, P, x, rt, ybar)

    def buffered(dst, idx, vals):
        dst[idx] += vals

    monkeypatch.setattr(C, "_scatter_add", buffered)
    y1, cache = C.forward_fused(bank, P, x, rt)
    cot = C.adjoint_fused(bank, P, x, rt, ybar, cache)
    assert _maxabs(y1 - y0) > 1e-3 and _maxabs(cot["x"] - a0["x"]) > 1e-3
    monkeypatch.undo()
    y2, cache = C.forward_fused(bank, P, x, rt)
    assert _maxabs(y2 - y0) < 1e-12


def test_alpha_zero_and_rank_zero():
    # alpha = 0: A-, B-cotangents vanish identically, alpha-cotangent does not
    rng, bank, P, rt, x, ybar = _problem(606, K=3, s=4, alpha=0.0)
    w = _full_check(606, bank, P, rt, x, ybar, [("F", False, "full"), ("F", True, "none")])
    y, cache = C.forward_fused(bank, P, x, rt)
    cot = C.adjoint_fused(bank, P, x, rt, ybar, cache)
    for k in ("AG", "BG", "AU", "BU"):
        assert not np.any(cot[k])
    assert abs(cot["alpha"]) > 1e-3 and w["dot"] < TOL_DOT_ABS
    # s = 0: all low-rank objects are empty, alpha-cotangent is exactly 0
    rng, bank, P, rt, x, ybar = _problem(607, K=3, s=0)
    y, cache = C.forward_fused(bank, P, x, rt, packed=True)
    cot = C.adjoint_fused(bank, P, x, rt, ybar, cache, packed=True)
    assert cot["AG"].shape == (E, 0, D_IN) and cot["BG"].shape == (E, M, 0) and float(cot["alpha"]) == 0.0
    assert _cot_err(cot, C.adjoint_ref(bank, P, x, rt, ybar)) < TOL_ADJ_ABS


def test_d_not_divisible_by_block_and_padding_statement():
    """Prop. 8.5: the identities hold for an arbitrary partition of the columns; d % 16 != 0 is a ragged last
    block == zero padding of the weight columns (pad codes exactly 0, scales untouched)."""
    d = 40
    rng, bank, P, rt, x, ybar = _problem(808, K=2, s=4, d=d)
    assert bank.Gq[0].nb == 3 and bank.Gq[0].codes.shape == (M, d)
    _full_check(808, bank, P, rt, x, ybar, [("F", False, "full"), ("F", True, "lean")])
    quant = C._load_quantizer()
    W0 = rng.standard_normal((M, d))
    with pytest.raises(AssertionError):
        quant(W0)                                                    # the raw quantiser refuses d % 16 != 0
    Q = C.quantize_rows(W0)
    qpad, scpad = quant(np.concatenate([W0, np.zeros((M, 8))], axis=1))
    assert not np.any(np.asarray(qpad)[:, d:])                       # pad codes are exactly zero
    assert np.array_equal(np.asarray(qpad, float)[:, :d], Q.codes) and np.array_equal(np.asarray(scpad, float), Q.scales)
    Qpad = C.QBlock(np.asarray(qpad, float), np.asarray(scpad, float), 16)
    X = rng.standard_normal((6, d))
    junk = rng.standard_normal((6, 8))                               # ANY padding of x gives the same Z
    assert np.array_equal(C.qmul_after(np.concatenate([X, junk], 1), Qpad), C.qmul_after(X, Q))
    Zb = rng.standard_normal((6, M))
    Xb_pad = C.qmul_before(Zb, Qpad)
    assert not np.any(Xb_pad[:, d:]) and np.array_equal(Xb_pad[:, :d], C.qmul_before(Zb, Q))


def test_K_equals_E_and_degenerate_batches():
    rng, bank, P, rt, x, ybar = _problem(909, K=E, s=1)                # dense routing: every bucket = all rows
    assert np.all(rt.bucket_sizes() == N)
    _full_check(909, bank, P, rt, x, ybar, [("F", True, "full")], fd=False)
    # no routing entries at all: everything is an empty sum
    rt0 = C.Routing(np.zeros(0, int), np.zeros(0, int), np.zeros(0), N, E)
    y, cache = C.forward_fused(bank, P, x, rt0)
    cot = C.adjoint_fused(bank, P, x, rt0, ybar, cache)
    assert not np.any(y) and all(not np.any(np.asarray(v)) for v in cot.values())
    assert _cot_err(cot, C.adjoint_ref(bank, P, x, rt0, ybar)) == 0.0
    # a single entry (N_r = 1 for one operator, 0 for the others)
    rt1 = C.Routing(np.array([4]), np.array([2]), np.array([0.8]), N, E)
    _full_check(910, bank, P, rt1, x, ybar, [("F", False, "none")], fd=False)


# --------------------------------------------------------------------------------------------- FLOPs (sec. 6-7)
def test_flop_ledger_equals_closed_forms():
    """The instrumented implementation executes exactly the products claimed: sum of 2pqr over executed
    products == closed-form totals, as integers, for every strategy / saved-state / packing variant."""
    rng0 = np.random.default_rng(3)
    for shared, s in itertools.product((False, True), (0, 4)):
        rng, bank, P, _, x, ybar = _problem(12 + s, s=s, shared=shared)
        rt = _ragged_routing(rng0)
        sizes = [int(v) for v in rt.bucket_sizes()]
        for st, packed, save in itertools.product(("F", "Fr", "R", "MF", "M"), (False, True), ("full", "lean", "none")):
            if st in C.DENSE and save != "full":
                continue
            fl = C.Flops()
            y, cache = C.forward_fused(bank, P, x, rt, save=save, packed=packed, strategy=st, skip_empty=True, flops=fl)
            inf = fl.contraction()
            C.adjoint_fused(bank, P, x, rt, ybar, cache, packed=packed, skip_empty=True, flops=fl)
            kw = dict(shared_A=shared)
            assert inf == sum(C.flops_bucket(st, "infer", n, D_IN, M, s, **kw) for n in sizes), (st, packed, save)
            assert fl.contraction() == sum(C.flops_bucket(st, "train", n, D_IN, M, s, save=save, **kw) for n in sizes), \
                (st, packed, save, shared, s)
            assert fl["D"] == 6 * sum(sizes) * M * P_OUT                  # output map: 2 fwd + 4 rev, all strategies


def test_closed_form_totals_and_crossovers():
    for d, m, s in [(48, 32, 4), (1024, 1024, 32), (256, 1024, 8), (128, 128, 32), (64, 64, 16), (512, 256, 1)]:
        nb = -(-d // 16)
        n = 7
        # leading-constant totals, both matrices, one bucket (sec. 7)
        assert C.flops_bucket("F", "infer", n, d, m, s) == 2 * (2 * n * m * d + n * m * nb) + 4 * n * s * (d + m)
        assert C.flops_bucket("F", "train", n, d, m, s) == 4 * (2 * n * m * d + n * m * nb) + 12 * n * s * (d + m)
        assert C.flops_bucket("F", "train", n, d, m, s, shared_A=True) == 4 * (2 * n * m * d + n * m * nb) + 6 * n * s * d + 12 * n * s * m
        assert C.flops_bucket("M", "train", n, d, m, s) == 12 * n * m * d + 12 * m * d * s + 2 * m * d
        assert C.flops_bucket("MF", "train", n, d, m, s) == 8 * n * m * d + 8 * n * s * (d + m) + 4 * m * d * s + 2 * m * d
        assert C.flops_bucket("M", "infer", n, d, m, s) == 4 * n * m * d + 4 * m * d * s + 2 * m * d
        assert C.flops_bucket("Fr", "train", n, d, m, s) == 8 * n * m * d + 4 * m * d + 12 * n * s * (d + m)
        assert C.flops_bucket("R", "train", n, d, m, s) == 8 * n * m * d + 8 * n * s * (d + m) + 2 * (4 * m * d * s + 2 * m * d)
        # crossovers (exact rationals), per matrix: cW = 2Mds + Md
        cW = Fraction(2 * m * d * s + m * d)
        assert C.crossover_inference(d, m, s) == cW / (m * nb + 2 * s * (d + m))
        assert C.crossover_inference(d, m, s, nu=5) == cW / (5 * (m * nb + 2 * s * (d + m)))
        assert C.crossover_train(d, m, s) == cW / (2 * m * nb + 2 * s * (d + m))
        den = 6 * s * (d + m) - 2 * m * d + 2 * m * nb
        got = C.crossover_train_dense_cotangent(d, m, s)
        assert got == (Fraction(6 * m * d * s + m * d, den) if den > 0 else float("inf"))
        # refined kernels: F | Fr at the block size; Fr | R at dM/(d+M) (infer) and 2dM/(d+M) (train);
        # Fr | MF (train) at dM(2s-1)/(2s(d+M))
        assert C.crossover("F", "Fr", "infer", d, m, s) == 16 and C.crossover("F", "Fr", "train", d, m, s) == 16
        assert C.crossover("Fr", "R", "infer", d, m, s) == Fraction(d * m, d + m)
        assert C.crossover("Fr", "R", "train", d, m, s) == Fraction(2 * d * m, d + m)
        assert C.crossover("Fr", "MF", "train", d, m, s) == Fraction(d * m * (2 * s - 1), 2 * s * (d + m))
        # brute force: F cheaper than MF exactly for N_r < N*
        ns = C.crossover_train(d, m, s)
        for k in range(1, int(ns) + 3):
            assert (C.flops_bucket("F", "train", k, d, m, s) < C.flops_bucket("MF", "train", k, d, m, s)) == (k < ns)
    # the numbers quoted in DERIVATION.md
    assert C.crossover_inference(1024, 1024, 32) == Fraction(1040, 3) and C.crossover_train(1024, 1024, 32) == 260
    assert C.crossover_inference(1024, 1024, 0) == 16 and C.crossover_train(1024, 1024, 0) == 8
    assert C.crossover_train_dense_cotangent(1024, 1024, 32) == float("inf")
    assert C.crossover_train_dense_cotangent(128, 128, 32) == Fraction(1544, 9)


def test_harmonic_criterion_and_menu_envelope():
    """Lemma 6.1/6.2: thin order optimal iff 1/N_r + 1/s >= 1/d + 1/M (all four chains);
    Theorem 6.4: over the 16-strategy menu the optimum is F or MF whenever M d >= 2 s (d + M)."""
    rng = np.random.default_rng(17)
    q = Fraction(1, 16)
    for _ in range(400):
        n, d, m, s = (int(v) for v in rng.integers(1, 200, size=4))
        thin, dense = 2 * n * s * (d + m), 2 * d * m * (n + s)
        assert (thin <= dense) == (Fraction(1, n) + Fraction(1, s) >= Fraction(1, d) + Fraction(1, m))
        cW = 2 * m * d * s + m * d
        inter = {"T": 2 * n * d * s, "P": 2 * n * m * s, "Wbar": 2 * n * m * d, "W": cW}
        opt = {
            "fwd": {"F": ((2 + q) * n * m * d + 2 * n * s * m, "T"), "D": (2 * n * m * d, "W")},
            "xbar": {"F": ((2 + q) * n * m * d + 2 * n * s * d, "P"), "D": (2 * n * m * d, "W")},
            "Bbar": {"T": (2 * n * m * s, "T"), "W": (2 * m * d * s, "Wbar")},
            "Abar": {"P": (2 * n * s * d, "P"), "W": (2 * m * d * s, "Wbar")},
        }
        costs = {}
        for combo in itertools.product("FD", "FD", "TW", "PW"):
            tot, need = 0, set()
            for key, ch in zip(("fwd", "xbar", "Bbar", "Abar"), combo):
                tot += opt[key][ch][0]
                need.add(opt[key][ch][1])
            costs[combo] = tot + sum(inter[i] for i in need)
        best = min(costs.values())
        cF, cMF = costs[("F", "F", "T", "P")], costs[("D", "D", "T", "P")]
        if m * d >= 2 * s * (d + m):
            assert best == min(cF, cMF)
            assert (cF <= cMF) == (n <= Fraction(cW) / (2 * q * m * d + 2 * s * (d + m)))
        # the ledger model (both matrices, 16 | d) is twice the per-matrix menu entry
        if d % 16 == 0:
            assert C.flops_bucket("F", "train", n, d, m, s) == 2 * cF
            assert C.flops_bucket("MF", "train", n, d, m, s) == 2 * cMF
            assert C.flops_bucket("M", "train", n, d, m, s) == 2 * costs[("D", "D", "W", "W")]


def test_hybrid_never_worse_and_strict_gain_when_ragged():
    d, m, s = 1024, 1024, 32
    ns = C.crossover_train(d, m, s)                                   # 260
    bal = [128] * 64                                                  # balanced, all below N*
    t = C.hybrid_total(bal, "train", d, m, s)
    assert t["Hy"] == t["F"] < t["MF"] < t["M"]
    rag = [8] * 60 + [2000] * 4                                       # ragged, straddles N*
    t = C.hybrid_total(rag, "train", d, m, s)
    assert t["Hy"] < min(t["F"], t["MF"], t["M"])
    rng = np.random.default_rng(1)
    for mode in ("train", "infer"):
        for _ in range(50):
            sizes = rng.integers(0, 3 * int(ns), size=32)
            t = C.hybrid_total(sizes, mode, d, m, s)
            assert t["Hy"] <= min(t["F"], t["MF"], t["M"])
    # executed hybrid (per-bucket choice) reproduces the oracle and the predicted ledger
    rng, bank, P, rt, x, ybar = _problem(2, K=3, s=4)
    thr = C.crossover_train(D_IN, M, 4)
    fl = C.Flops()
    y, cache = C.forward_fused(bank, P, x, rt, strategy="Hy", hy_threshold=thr, flops=fl)
    cot = C.adjoint_fused(bank, P, x, rt, ybar, cache, flops=fl)
    assert _cot_err(cot, C.adjoint_ref(bank, P, x, rt, ybar)) < TOL_ADJ_ABS
    sizes = rt.bucket_sizes()
    assert any(n > thr for n in sizes) and any(n <= thr for n in sizes)
    assert fl.contraction() == C.hybrid_total(sizes, "train", D_IN, M, 4, menu=("F", "MF"))["Hy"]


# --------------------------------------------------------------------------------------------- high precision
def test_mpmath_80_digits_same_code_path():
    """The same fused / oracle code on dtype=object arrays of 80-digit mpf: agreement ~1e-79, and the
    dot-product test with an mpc complex-step JVP (h = 1e-45)."""
    mp = pytest.importorskip("mpmath")
    old = mp.mp.dps
    mp.mp.dps = 80
    try:
        conv = lambda v: mp.mpf(float(v))                             # noqa: E731
        tomp = np.frompyfunc(conv, 1, 1)
        mpify = lambda a: tomp(np.asarray(a, float)).astype(object) if np.ndim(a) else conv(a)   # noqa: E731
        h = mp.mpf(10) ** (-45)
        cplx = np.frompyfunc(lambda v, dv: mp.mpc(v, h * dv), 2, 1)
        worst = mp.mpf(0)
        for phi, shared, packed, save in [("silu", False, False, "full"), ("softcap", True, True, "none")]:
            rng = np.random.default_rng(2 + shared)
            n, d, m, p, e, s = 5, 7, 3, 2, 3, 2                       # ragged last block (block = 4)
            bank, P = C.make_bank(rng, e, d, m, p, s, phi=phi, shared_A=shared, block=4, beta=1.25, tau=1.5)
            rt = C.make_routing_topk(rng, n, e, 2)
            rt = C.Routing(np.append(rt.rows, rt.rows[0]), np.append(rt.ops, rt.ops[0]), np.append(rt.w, 0.7), n, e)
            rt.w[3] = 0.0
            x, ybar = rng.standard_normal((n, d)), rng.standard_normal((n, p))
            bm = C.Bank([q.astype(conv) for q in bank.Gq], [q.astype(conv) for q in bank.Uq], phi=phi,
                        beta=mp.mpf(1.25), tau=mp.mpf(1.5), shared_A=shared)
            Pm = {k: mpify(v) for k, v in P.items()}
            xm, ybm, rtm = mpify(x), mpify(ybar), rt.with_w(mpify(rt.w))
            y0 = C.forward_ref(bm, Pm, xm, rtm)
            a0 = C.adjoint_ref(bm, Pm, xm, rtm, ybm)
            y1, cache = C.forward_fused(bm, Pm, xm, rtm, save=save, packed=packed)
            a1 = C.adjoint_fused(bm, Pm, xm, rtm, ybm, cache, packed=packed)
            worst = max([worst] + [abs(v) for v in np.ravel(y1 - y0)])
            for k in a0:
                diff = np.ravel(np.asarray(a1[k], dtype=object) - np.asarray(a0[k], dtype=object))
                worst = max([worst] + [abs(v) for v in diff])
            for k in list(P) + ["x", "w"]:
                base = xm if k == "x" else rtm.w if k == "w" else Pm[k]
                dv = mpify(rng.standard_normal(np.shape(base)))
                pert = cplx(base, dv).astype(object) if np.ndim(base) else mp.mpc(base, h * dv)
                Pc = dict(Pm)
                xc, wc = xm, rtm.w
                if k == "x":
                    xc = pert
                elif k == "w":
                    wc = pert
                else:
                    Pc[k] = pert
                yc = C.forward_ref(bm, Pc, xc, rtm.with_w(wc))
                dy = np.frompyfunc(lambda z: mp.im(z) / h, 1, 1)(yc)
                lhs = np.sum(ybm * dy)
                rhs = np.sum(np.asarray(a1[k], dtype=object) * dv)
                worst = max(worst, abs(lhs - rhs))
        RESULTS["mp80"] = float(worst)
        assert worst < mp.mpf(10) ** (-70), mp.nstr(worst, 5)
    finally:
        mp.mp.dps = old


def test_sympy_generic_phi_identities_small():
    """Exact symbolic identity (generic phi, symbolic codes/scales/params) through the fused code path;
    the larger instances live in c2_symbolic_adjoint.py."""
    pytest.importorskip("sympy")
    S = pytest.importorskip("c2_symbolic_adjoint")
    nchk = S.check(2, 3, 2, 1, 3, 1, 2, [(0, 0), (1, 1), (1, 1)], shared=False, packed=True, save="none",
                   verbose=False)
    assert nchk >= 40


def test_zz_report():
    """Not a test of the theorem: prints the measured worst-case errors (pytest -s) for the write-up."""
    grid = [v for k, v in RESULTS.items() if isinstance(k, tuple)]
    if grid:
        print("\n[c2] main grid worst: " + ", ".join(f"{k}={max(g[k] for g in grid):.2e}" for k in ("fwd", "adj", "dot", "fd")))
    if ALL_CHECKS:
        print(f"[c2] all {len(ALL_CHECKS)} full checks (incl. edge cases) worst: "
              + ", ".join(f"{k}={max(g[k] for g in ALL_CHECKS):.2e}" for k in ("fwd", "adj", "dot", "fd")))
    if "mp80" in RESULTS:
        print(f"[c2] mpmath-80 worst abs error: {RESULTS['mp80']:.2e}")
