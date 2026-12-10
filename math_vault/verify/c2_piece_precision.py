"""
Machine checks for the floating-point half of theorem C2 (statements: c2_engine.py module docstring).

    pytest -q test_c2_precision_piece.py        # ~2 s on an idle core, budget < 8 s

Sections follow the coordinator's task numbering:
  T1 exhaustive dequantisation rounding set      T5 absorption threshold
  T2 SAA forward vs materialised                 T6 quantiser audit
  T3 SBR adjoint vs materialised                 T7 combined fused vs merged bound
  T4 low-rank path, power-of-two bit-exactness
"""
from __future__ import annotations

import os
import sys
from fractions import Fraction

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import c2_engine as E

ff = E.ff
M, N = 64, 32


def _weights(kind: str, rng, m: int, d: int) -> np.ndarray:
    if kind == "gauss":
        g = rng.standard_normal((m, d))
    elif kind == "t3":
        g = rng.standard_t(3, (m, d))
    elif kind == "dynrange":          # 16 decades of dynamic range across rows and blocks
        g = rng.standard_normal((m, d)) * 10.0 ** rng.uniform(-8, 8, (m, d // 16)).repeat(16, axis=1)
    else:
        raise ValueError(kind)
    return g.astype(np.float32)


# ------------------------------------------------------------------------------------------ T1
def test_t1_rounding_set_exhaustive():
    ks = np.arange(128, 256)
    r = E.rn3k_residual(ks)
    three = E.is_three_type(E.GRID)
    n_bad = 0
    for e in range(-100, 101):                      # 201 binades, all inside the normal range
        s = np.ldexp(ks / 128.0, e).astype(np.float32)
        assert np.array_equal(ff.rn_1_8_7(s), s)    # every scale is a (1,8,7) number
        p32 = s[:, None] * E.GRID[None, :]          # binary32 product
        p64 = s[:, None].astype(np.float64) * E.GRID[None, :].astype(np.float64)
        assert np.array_equal(p32.astype(np.float64), p64)          # ... which is exact
        got = ff.rn_1_8_7(p32).astype(np.float64)
        # closed form: rn(s c) = s c (3k + r(k)) / (3k) on 3-type codes, s c otherwise  (exact in binary64)
        pred = np.where(three[None, :], p64 / (3.0 * ks[:, None]) * (3.0 * ks + r)[:, None], p64)
        n_bad += int((got != pred).sum())
        inexact = got != p64
        assert np.array_equal(inexact, three[None, :] & (r != 0)[:, None])
    assert n_bad == 0
    # counts
    assert int((r != 0).sum()) == 85 and int(E.is_tie_k(ks).sum()) == 42
    assert Fraction(85 * 6, 128 * 15) == Fraction(17, 64)
    # the L-region (k <= 170) residuals are all ties, the odd-k H-region ones are NOT ties
    assert np.all(E.is_tie_k(ks[(ks <= 170) & (r != 0)]))
    nontie = ks[(r != 0) & ~E.is_tie_k(ks)]
    assert nontie.size == 43 and nontie.min() == 171 and np.all(nontie % 2 == 1)
    # exact relative errors, maximum and RMS
    rel = [Fraction(int(rk), 3 * int(k)) for k, rk in zip(ks, r)]
    assert max(abs(x) for x in rel) == Fraction(1, 261) and abs(rel[174 - 128]) == Fraction(1, 261)
    assert max(abs(x) for k, x in zip(ks, rel) if not E.is_tie_k(k)) == Fraction(1, 513)
    rms3 = float(sum(x * x for x in rel) / 128) ** 0.5
    assert abs(rms3 - 1.830627e-3) < 1e-8
    bias3 = float(sum(rel) / 128)
    assert abs(bias3 + 2.0225e-5) < 1e-8          # essentially unbiased under uniform k
    # scales with <= 6 significant bits never round: 3k has <= 8 significant bits
    assert np.all(r[ks % 4 == 0] == 0) and np.any(r[ks % 2 == 0] != 0)


def test_t1_block_coherence_and_exact_split():
    rng = np.random.default_rng(3)
    for kind in ("gauss", "dynrange"):
        C, Sc = E.quantize(_weights(kind, rng, M, 256))
        assert np.array_equal(ff.rn_1_8_7(C), C)                    # codes are exact engine operands
        W = E.dequant_exact(C, Sc)
        W187 = E.dequant_187(C, Sc).astype(np.float64)
        k, _ = E.scale_significand(Sc)
        kk = np.repeat(k, 16, axis=1).astype(np.float64)
        rr = np.repeat(E.rn3k_residual(k), 16, axis=1)
        # block-coherent closed form (exact in binary64): rn(s c) = s c (3k + r(k)) / (3k) on 3-type codes
        assert np.array_equal(W187, np.where(E.is_three_type(C), W / (3.0 * kk) * (3.0 * kk + rr), W))
        eps_pred = E.dequant_rel_error_closed_form(kk.astype(np.int64), C)
        assert np.allclose(W187 - W, eps_pred * W, rtol=1e-12, atol=0)
        assert np.all(np.abs(W187 - W) <= E.EPS_DEQ_MAX * np.abs(W))
        hi, lo = E.dequant_split(C, Sc)
        assert np.array_equal(ff.rn_1_8_7(hi), hi) and np.array_equal(ff.rn_1_8_7(lo), lo)
        assert np.array_equal(hi.astype(np.float64) + lo.astype(np.float64), W)       # error-free
        T, Dres = E.residual_scaled_codes(C, Sc)
        assert np.array_equal(np.repeat(Dres, 16, axis=1).astype(np.float64) * T, lo.astype(np.float64))
        assert set(np.unique(np.abs(T)).tolist()) <= {0.0, 0.5, 1.0, 2.0}
        nz = Dres != 0
        assert np.all(np.frexp(np.abs(Dres[nz]))[0] == 0.5)         # Dres is a signed power of two


# ------------------------------------------------------------------------------------------ T2
def _fwd_case(kind, d, seed, xkind="gauss"):
    rng = np.random.default_rng(seed)
    C, Sc = E.quantize(_weights(kind, rng, M, d))
    X = rng.standard_normal((N, d))
    if xkind == "dynrange":
        X = X * 10.0 ** rng.uniform(-6, 6, (N, d))
    W = E.dequant_exact(C, Sc)
    if xkind == "cancel":            # output (i, i) cancels two huge terms EXACTLY on the (1,8,7) lattice
        Cb = C[:, :16].astype(np.float64)
        for i in range(N):
            three = np.flatnonzero(E.is_three_type(Cb[i]))
            pow2 = np.flatnonzero((Cb[i] != 0) & ~E.is_three_type(Cb[i]))
            idx = three if three.size >= 2 else pow2
            if idx.size < 2:
                continue
            l1, l2 = idx[:2]                                   # code ratio is +-2^t: stays on the lattice
            big = 2.0 ** (60 if kind == "dynrange" else 27)    # dominate every other term of the row
            X[i, l1] = big * (1.0 + rng.integers(0, 128) / 128.0)
            X[i, l2] = -X[i, l1] * Cb[i, l1] / Cb[i, l2]
    return C, Sc, X.astype(np.float32), W


def test_t0_engine_products_are_exact():
    rng = np.random.default_rng(42)
    a = ff.rn_1_8_7((rng.standard_normal(200000) * 10.0 ** rng.uniform(-9, 9, 200000)).astype(np.float32))
    b = ff.rn_1_8_7((rng.standard_normal(200000) * 10.0 ** rng.uniform(-9, 9, 200000)).astype(np.float32))
    assert np.array_equal((a * b).astype(np.float64), a.astype(np.float64) * b.astype(np.float64))   # 16 bits
    assert np.array_equal(ff.rn_1_8_7(E.GRID), E.GRID)
    y = (rng.standard_normal(200000) * 10.0 ** rng.uniform(-9, 9, 200000)).astype(np.float32)
    r = ff.rn_1_8_7(y).astype(np.float64)
    assert np.all(np.abs(r - y) <= E.U8P * np.abs(y.astype(np.float64)))                              # u/(1+u)
    t = rng.standard_normal(200000) * 10.0 ** rng.uniform(-9, 9, 200000)                              # binary64 input
    assert np.all(np.abs(ff.rn_1_8_7(t).astype(np.float64) - t) <= (E.U8 + E.U32) * np.abs(t))        # double rounding
    p = rng.integers(-30, 31, 200000)
    assert np.array_equal(ff.rn_1_8_7(np.ldexp(y, p)), np.ldexp(ff.rn_1_8_7(y), p))                   # 2^p commutes


def test_t2_saa_bound_and_materialised_bound():
    ratios, conds = [], []
    for kind in ("gauss", "t3", "dynrange"):
        for d in (64, 256, 1024):
            for xkind in ("gauss", "dynrange", "cancel"):
                C, Sc, X, W = _fwd_case(kind, d, 11 * d + len(kind), xkind)
                xh = ff.rn_1_8_7(X).astype(np.float64)
                ref = xh @ W.T
                den = np.abs(xh) @ np.abs(W).T
                Zs = E.forward_saa(X, C, Sc).astype(np.float64)
                Zm = E.forward_materialised(X, C, Sc).astype(np.float64)
                # Theorem 2a: binary32-level backward-type bound, gamma_{d/16+15}
                assert np.all(np.abs(Zs - ref) <= E.c_saa(d) * den)
                # Theorem 2b: operand error on the rounding set + gamma_{d-1} accumulation
                W187 = E.dequant_187(C, Sc).astype(np.float64)
                dW = np.abs(W187 - W)
                assert np.all(np.abs(Zm - ref) <= np.abs(xh) @ dW.T + E.c_mat_acc(d) * (np.abs(xh) @ np.abs(W187).T))
                assert np.all(dW <= E.EPS_DEQ_MAX * np.abs(W))
                # first-order structure: Z_M - What x = sum_b eps(k_jb) s_jb sum_{3-type l} c_jl x_l
                k, _ = E.scale_significand(Sc)
                eps = E.rn3k_residual(k) / (3.0 * k)
                W3 = np.where(E.is_three_type(C), W, 0.0) * np.repeat(eps, 16, axis=1)
                assert np.all(np.abs((Zm - ref) - xh @ W3.T) <= E.c_mat_acc(d) * (np.abs(xh) @ np.abs(W187).T))
                if xkind == "gauss" and kind != "dynrange":
                    ratios.append(np.linalg.norm(Zm - ref) / np.linalg.norm(Zs - ref))
                if xkind == "cancel":
                    kap = np.diag(den[:, :N]) / np.maximum(np.abs(np.diag(ref[:, :N])), 1e-300)
                    conds.append(np.sort(kap)[N // 2])
    assert min(ratios) > 3e3                      # measured 1e4 .. 5e4
    assert min(conds) > 1e7                       # the bound was exercised at kappa = |What||x|/|What x| ~ 1e8


def test_t2_materialised_bound_is_attained():
    # k = 174, code 1.5: rn(s c) = 520/256 instead of 522/256, relative error exactly 1/261
    C = np.zeros((1, 16), np.float32)
    C[0, 0] = 1.5
    Sc = np.array([[174.0 / 128.0]], np.float32)
    X = np.zeros((1, 16), np.float32)
    X[0, 0] = 1.0
    zs = float(E.forward_saa(X, C, Sc)[0, 0])
    zm = float(E.forward_materialised(X, C, Sc)[0, 0])
    exact = 1.5 * 174.0 / 128.0
    assert zs == exact
    assert Fraction(zm) / Fraction(exact) - 1 == Fraction(-1, 261)


def test_t2_split_and_padding():
    C, Sc, X, W = _fwd_case("gauss", 256, 5)
    ref = X.astype(np.float64) @ W.T                        # exact (unrounded) input
    nrm = np.linalg.norm(ref)
    e_saa = np.linalg.norm(E.forward_saa(X, C, Sc) - ref) / nrm
    e_saa2 = np.linalg.norm(E.forward_saa_split2(X, C, Sc) - ref) / nrm
    e_mat = np.linalg.norm(E.forward_materialised(X, C, Sc) - ref) / nrm
    assert e_saa2 < 2e-5 < 1e-3 < e_saa < e_mat
    # exact-residual GEMM restores the frozen operator on the materialised path
    xh = ff.rn_1_8_7(X).astype(np.float64)
    e_res = np.abs(E.forward_materialised_resid(X, C, Sc) - xh @ W.T) / (np.abs(xh) @ np.abs(W).T)
    assert e_res.max() <= 2 * E.gamma(255)
    # non-divisible length: zero padding is exact
    Xp = E.pad_to_block(X[:, :70])
    assert Xp.shape[1] == 80 and np.array_equal(Xp[:, :70], X[:, :70]) and not Xp[:, 70:].any()
    Cp = np.concatenate([C[:, :64], np.zeros((M, 16), np.float32)], axis=1)
    Scp = np.concatenate([Sc[:, :4], np.ones((M, 1), np.float32)], axis=1)
    Xz = np.concatenate([X[:, :64], np.zeros((N, 16), np.float32)], axis=1)
    assert np.array_equal(E.forward_saa(Xz, Cp, Scp), E.forward_saa(X[:, :64], C[:, :64], Sc[:, :4]))


# ------------------------------------------------------------------------------------------ T3
def test_t3_sbr_and_materialised_adjoint_bounds():
    r32, r187 = [], []
    for kind in ("gauss", "t3", "dynrange"):
        for d in (64, 256, 1024):
            rng = np.random.default_rng(7 * d + len(kind))
            C, Sc = E.quantize(_weights(kind, rng, M, d))
            W = E.dequant_exact(C, Sc)
            for pre in (False, True):
                Zb = (rng.standard_normal((N, M)) * 10.0 ** rng.uniform(-3, 3, (N, M))).astype(np.float32)
                if kind != "dynrange":
                    Zb = rng.standard_normal((N, M)).astype(np.float32)
                if pre:
                    Zb = ff.rn_1_8_7(Zb)
                Z64 = Zb.astype(np.float64)
                ref = Z64 @ W
                den = np.abs(Z64) @ np.abs(W)
                xs = E.adjoint_sbr(Zb, C, Sc).astype(np.float64)
                xm = E.adjoint_materialised(Zb, C, Sc).astype(np.float64)
                assert np.all(np.abs(xs - ref) <= E.c_sbr(M, zbar_is_187=pre) * den)      # one rounding
                assert np.all(np.abs(xm - ref) <= E.c_adj_mat(M) * den)                   # two roundings
                assert E.c_adj_mat(M) <= 2 * E.U8 + E.U8 ** 2 + E.gamma(M)
                if kind == "dynrange":
                    continue
                es, em = np.linalg.norm(xs - ref), np.linalg.norm(xm - ref)
                (r187 if pre else r32).append(em / es)
                x2 = E.adjoint_sbr_split2(Zb, C, Sc).astype(np.float64)
                xr = E.adjoint_materialised_resid(Zb, C, Sc).astype(np.float64)
                if pre:   # Zbar*Sc has 16 bits = hi + lo exactly: binary32-level results with 2 GEMMs
                    assert np.all(np.abs(x2 - ref) <= 2 * E.gamma(M) * den)
                    assert np.all(np.abs(xr - ref) <= 2 * E.gamma(M) * den)
                else:     # second-order rounding only: (2^-8 + 2^-24)^2-level
                    assert np.all(np.abs(x2 - ref) <= (1.01 * E.U8 ** 2 + E.U32 + 2 * E.gamma(M)) * den)
                    assert np.linalg.norm(x2 - ref) < es / 200
    # generic binary32 cotangent: SBR wins by ~1.35x;  (1,8,7)-stored cotangent: SBR LOSES (ratio < 1)
    assert 1.2 < np.mean(r32) < 1.6
    assert 0.8 < np.mean(r187) < 1.0


def test_t3_double_rounding_example():
    # z just below a rounding midpoint, k = 174, code 1.5: materialised error ~ 1/257 + 1/261
    z = np.float32(1.0 + 2.0 ** -8 - 2.0 ** -22)
    C = np.zeros((1, 16), np.float32)
    C[0, 0] = 1.5
    Sc = np.array([[174.0 / 128.0]], np.float32)
    Zb = np.array([[z]], np.float32)
    exact = float(z) * 1.5 * 174.0 / 128.0
    em = abs(float(E.adjoint_materialised(Zb, C, Sc)[0, 0]) - exact) / exact
    es = abs(float(E.adjoint_sbr(Zb, C, Sc)[0, 0]) - exact) / exact
    assert em > 1.97 * E.U8 and es < 1.0 * E.U8 and em <= E.c_adj_mat(1)


# ------------------------------------------------------------------------------------------ T4
def test_t4_lowrank_bound_and_pow2_bit_exactness():
    for s in (4, 32):
        for d in (64, 256, 1024):
            rng = np.random.default_rng(d + s)
            A = (rng.standard_normal((s, d)) / np.sqrt(d)).astype(np.float32)
            B = rng.standard_normal((M, s)).astype(np.float32)
            X = (rng.standard_normal((N, d)) * 10.0 ** rng.uniform(-4, 4, (N, d))).astype(np.float32)
            Zb = rng.standard_normal((N, M)).astype(np.float32)
            alpha = np.float32(0.37)
            X64, A64, B64 = (v.astype(np.float64) for v in (X, A, B))
            Y = E.lowrank_forward(X, A, B, alpha)
            ref = float(alpha) * (X64 @ A64.T) @ B64.T
            den = float(alpha) * (np.abs(X64) @ np.abs(A64).T) @ np.abs(B64).T
            assert np.all(np.abs(Y - ref) <= E.c_lowrank(d, s) * den)
            xh = ff.rn_1_8_7(X).astype(np.float64)
            ref_h = float(alpha) * (xh @ A64.T) @ B64.T
            den_h = float(alpha) * (np.abs(xh) @ np.abs(A64).T) @ np.abs(B64).T
            assert np.all(np.abs(Y - ref_h) <= E.c_lowrank(d, s, include_input=False) * den_h)
            # Lemma 4a: power-of-two gauge  A -> D A, B -> B D^-1, alpha -> 2^-q alpha, 2^q anywhere
            p = rng.integers(-20, 21, size=s)
            D = np.ldexp(1.0, p).astype(np.float32)
            q = np.float32(2.0 ** int(rng.integers(-10, 11)))
            A2, B2 = D[:, None] * A, B / D[None, :]
            assert np.array_equal(Y, E.lowrank_forward(X, A2, B2, alpha))
            assert np.array_equal(Y, E.lowrank_forward(X, A, B * q, alpha / q))
            assert np.array_equal(Y, E.lowrank_forward(X, q * A2, B2, alpha / q))
            xa = E.lowrank_adjoint_x(Zb, A, B, alpha)
            assert np.array_equal(xa, E.lowrank_adjoint_x(Zb, A2, B2 * q, alpha / q))
            # cotangents transform covariantly, bit for bit:  Abar -> D^-1 Abar,  Bbar -> Bbar D
            Ab = alpha * ff.matmul_1_8_7_acc32(ff.matmul_1_8_7_acc32(Zb, B).T, X)
            Ab2 = alpha * ff.matmul_1_8_7_acc32(ff.matmul_1_8_7_acc32(Zb, B2).T, X)
            Bb = alpha * ff.matmul_1_8_7_acc32(Zb.T, ff.matmul_1_8_7_acc32(X, A.T))
            Bb2 = alpha * ff.matmul_1_8_7_acc32(Zb.T, ff.matmul_1_8_7_acc32(X, A2.T))
            assert np.array_equal(Ab2, Ab / D[:, None]) and np.array_equal(Bb2, Bb * D[None, :])
            # a non-power-of-two fold is NOT bit-identical (but obeys the same bound)
            Y3 = E.lowrank_forward(X, A, alpha * B, 1.0)
            assert not np.array_equal(Y, Y3)
            assert np.all(np.abs(Y3 - ref) <= (E.c_lowrank(d, s) + 2 * E.U32) * den)


def test_t4_rebalancing_statistics():
    s, d = 8, 256
    e_id, e_diag, e_ill, e_qr = [], [], [], []
    for seed in range(12):
        rng = np.random.default_rng(100 + seed)
        A = rng.standard_normal((s, d)) / np.sqrt(d)
        B = rng.standard_normal((M, s))
        X = rng.standard_normal((N, d)).astype(np.float32)
        xh = ff.rn_1_8_7(X).astype(np.float64)

        def err(A2, B2):
            A32, B32 = A2.astype(np.float32), B2.astype(np.float32)
            ref = (xh @ A32.astype(np.float64).T) @ B32.astype(np.float64).T
            return np.linalg.norm(E.lowrank_forward(X, A32, B32, 1.0) - ref) / np.linalg.norm(ref)

        Dg = 10.0 ** rng.uniform(-3, 3, size=s)
        U, _ = np.linalg.qr(rng.standard_normal((s, s)))
        V, _ = np.linalg.qr(rng.standard_normal((s, s)))
        sv = np.logspace(0, 4, s)
        A_ill, B_ill = (U * sv) @ V.T @ A, B @ V @ (U / sv).T        # same B A, kappa(T) = 1e4
        Q, R = np.linalg.qr(B_ill)
        e_id.append(err(A, B))
        e_diag.append(err(Dg[:, None] * A, B / Dg[None, :]))
        e_ill.append(err(A_ill, B_ill))
        e_qr.append(err(R @ A_ill, Q))
    assert abs(np.mean(e_diag) / np.mean(e_id) - 1.0) < 0.10     # diagonal (non-pow2) gauge: no change
    assert np.mean(e_ill) > 50 * np.mean(e_id)                   # ill-conditioned gauge: cancellation
    assert abs(np.mean(e_qr) / np.mean(e_id) - 1.0) < 0.10       # QR re-balancing repairs it


# ------------------------------------------------------------------------------------------ T5
def test_t5_absorption_threshold_exact():
    # (i) dyadic sweep around every cell boundary: w = s c for all 128 significands, 5 codes, 3 binades
    ks = np.arange(128, 256)
    j = np.arange(-160, 161)                                   # delta = j * ulp8(w) / 128  (exact in binary32)
    for e in (-9, 0, 5):
        for c in (1.0, 1.5, 4.0, -3.0, 6.0):
            w = (np.ldexp(ks / 128.0, e) * c)[:, None]
            ulp = np.ldexp(1.0, np.floor(np.log2(np.abs(w))).astype(int) - 7)
            delta = j[None, :] * ulp / 128.0
            actual = ff.rn_1_8_7(w + delta) == ff.rn_1_8_7(w + 0 * delta)
            assert np.array_equal(actual, E.absorbed_closed_form(w + 0 * delta, delta))
            # stated thresholds in units of U = ulp8(rn(w)); rho = w - rn(w)
            f = ff.rn_1_8_7(w).astype(np.float64)
            kf, ef = E.scale_significand(np.abs(f))
            U = np.ldexp(1.0, ef - 7)
            sgn = np.sign(w)
            rho_u = (w - f) * sgn / U                          # in {0, +-1/4, +-1/2} (magnitude direction)
            assert set(np.unique(rho_u).tolist()) <= {0.0, 0.25, -0.25, 0.5, -0.5}
            t = delta * sgn / U + rho_u                        # position of w+delta relative to f, in U
            lo = np.where(kf == 128, -0.25, -0.5)
            pred = np.where(kf % 2 == 0, (t >= lo) & (t <= 0.5), (t > lo) & (t < 0.5))
            assert np.array_equal(actual, pred)
            # sufficient condition on the lattice: |delta| <= 2^-9 |w|  =>  absorbed
            on = (rho_u == 0) & (np.abs(delta) <= 2.0 ** -9 * np.abs(w))
            assert np.all(actual[np.broadcast_to(on, actual.shape)])
            # necessary: |delta| > 2^-7 |w|  =>  never absorbed (any rho)
            assert not np.any(actual[np.abs(delta) > 2.0 ** -7 * np.abs(w)])
    # (ii) REFUTATION of "|delta| < 2^-9 |What| is rounded away": a tie flips for arbitrarily small delta
    w = 1.5 * 129.0 / 128.0                                    # 387/256, midpoint of 386/256 and 388/256
    assert float(ff.rn_1_8_7(np.float64(w))) == 388.0 / 256.0
    dl = -2.0 ** -20                                           # |delta| / |w| = 6.3e-7  <<  2^-9
    assert float(ff.rn_1_8_7(np.float64(w + dl))) == 386.0 / 256.0
    assert float(ff.rn_1_8_7(np.float64(w - dl))) == 388.0 / 256.0
    assert not E.absorbed_closed_form(w, dl) and E.absorbed_closed_form(w, -dl)
    # (iii) code 0: the delta always survives, at its own 2^-8 relative precision
    assert float(ff.rn_1_8_7(np.float64(0.0 + 1e-20))) != 0.0


def test_t5_absorption_statistics():
    rng = np.random.default_rng(0)
    d = 256
    C, Sc = E.quantize(_weights("gauss", rng, M, d))
    W = E.dequant_exact(C, Sc)
    W187 = E.dequant_187(C, Sc).astype(np.float64)
    out = {}
    for s in (4, 32):
        A = rng.standard_normal((s, d)).astype(np.float32)
        B = rng.standard_normal((M, s)).astype(np.float32)
        BA = B.astype(np.float64) @ A.astype(np.float64)
        for r in (1e-5, 2.0 ** -9, 1e-1):
            alpha = float(np.float32(r * np.linalg.norm(W) / np.linalg.norm(BA)))
            dl = alpha * BA
            Wm = E.merged_weight_187(C, Sc, A, B, alpha).astype(np.float64)
            ab = Wm == W187
            assert np.array_equal(ab, E.absorbed_closed_form(W, dl))            # exact predicate
            surv = np.sum(dl[~ab] ** 2) / np.sum(dl ** 2)
            fid = np.linalg.norm(Wm - W187 - dl) / np.linalg.norm(dl)
            assert np.all(~ab[(C == 0) & (dl != 0)])                             # code 0 never absorbs
            assert np.all(np.abs(Wm - (W + dl)) <= (E.U8P + 2 * E.U32) * np.abs(W + dl))
            out[(s, r)] = (surv, fid, np.mean(ab[C != 0]))
    for s in (4, 32):
        surv, fid, ab_nz = out[(s, 1e-5)]
        assert 0.08 < surv < 0.20 and fid > 50 and ab_nz > 0.90     # only code-0 + tie flips "survive"
        surv, fid, _ = out[(s, 2.0 ** -9)]
        assert 0.55 < surv < 0.90 and 0.7 < fid < 1.4               # ~100 % error in the merged delta
        surv, fid, _ = out[(s, 1e-1)]
        assert surv > 0.999 and 0.015 < fid < 0.035                 # ~1.7e-3 / r


# ------------------------------------------------------------------------------------------ T6
def _blk(vals):
    x = np.zeros(16, np.float32)
    x[: len(vals)] = vals
    return x


def test_t6_quantiser_facts():
    Q = ff.quantize_fp4_e2m1_block
    # (a) scale rounds DOWN at the tie amax/6 = 1 + 2^-8: amax/scale = 6 (1 + 2^-8), clip error amax/257
    amax = np.float32(771.0 / 128.0)
    q, s = Q(_blk([amax, 1.0]))
    assert s[0] == 1.0 and q[0] == 6.0 and float(amax) / float(s[0]) == 6.0 * 257.0 / 256.0
    assert Fraction(float(amax) - 6.0 * float(s[0])) / Fraction(float(amax)) == Fraction(1, 257)
    # EXHAUSTIVE over every binary32 amax with amax/6 in [1, 2): amax/scale in (6*257/258, 6*257/256]
    am = np.concatenate([np.arange(6 * 2 ** 21, 8 * 2 ** 21, dtype=np.float64) * 2.0 ** -21,
                         np.arange(8 * 2 ** 20, 12 * 2 ** 20, dtype=np.float64) * 2.0 ** -20]).astype(np.float32)
    sc = ff.rn_1_8_7(am / np.float32(6.0)).astype(np.float64)
    ratio = am.astype(np.float64) / sc
    assert ratio.max() == 6.0 * 257.0 / 256.0 and int((ratio == ratio.max()).sum()) == 1
    assert ratio.min() > 6.0 * 257.0 / 258.0
    assert np.all(np.abs((am / sc.astype(np.float32)) - np.float32(6.0)) < 0.03)        # max code is always 6
    # worst element error: an element at 5*scale with the scale rounded up: err/amax -> (1/6)(1+1/257)
    am1 = np.float32(6.0 * (1.0 + 2.0 ** -8 + 2.0 ** -22))
    s1 = ff.rn_1_8_7(am1 / np.float32(6.0))
    q, s = Q(_blk([am1, np.float32(5.0) * s1]))
    err = abs(5.0 * float(s[0]) - float(q[1]) * float(s[0])) / float(am1)
    assert q[1] == 4.0 and abs(err - (1 + 1 / 257) / 6) < 1e-6
    # (b) argmin picks the FIRST (most negative) grid point at a tie: not odd-symmetric
    x = _blk([6.0, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75, 2.5, -2.5, 3.5, -3.5, 5.0, -5.0])
    q, s = Q(x)
    assert s[0] == 1.0
    assert np.array_equal(q[1:15], [0, -.5, .5, -1, 1, -1.5, 1.5, -2, 2, -3, 3, -4, 4, -6])
    qn, _ = Q(-x)
    assert not np.array_equal(qn, -q) and qn[1] == -0.5 and q[1] == 0.0
    # ties do occur for float32 inputs that are low-precision ((1,8,7)-valued data)
    rng = np.random.default_rng(0)
    G = ff.rn_1_8_7(rng.standard_normal((500, 256)).astype(np.float32))
    C, Sc = E.quantize(G)
    normed = np.abs(G.reshape(500, 16, 16) / Sc[..., None])
    assert np.isin(normed, np.array([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.0], np.float32)).sum() > 50
    # (c) all-zero block -> scale 1.0, codes 0; same for a block whose scale underflows to 0
    q, s = Q(np.zeros(32, np.float32))
    assert np.array_equal(s, [1.0, 1.0]) and not q.any()
    q, s = Q(_blk([1e-41]))
    assert s[0] == 1.0 and not q.any()
    # (d) idempotent on its own exact dequantised output (normal range) ...
    for kind in ("gauss", "t3", "dynrange"):
        G = _weights(kind, rng, M, 256)
        C, Sc = E.quantize(G)
        assert np.all(np.abs(C).reshape(M, 16, 16).max(-1) == 6.0)       # max code of a block is +-6
        W32 = E.dequant_exact(C, Sc).astype(np.float32)
        assert np.array_equal(W32.astype(np.float64), E.dequant_exact(C, Sc))
        C2, Sc2 = E.quantize(W32)
        assert np.array_equal(C2, C) and np.array_equal(Sc2, Sc)
        # ... but NOT on the (1,8,7)-materialised weight: the scale moves iff k = 2 (mod 4), k >= 174
        C3, Sc3 = E.quantize(E.dequant_187(C, Sc))
        k, _ = E.scale_significand(Sc)
        assert np.array_equal(Sc3 != Sc, (k % 4 == 2) & (k >= 174)) and np.array_equal(C3, C)
    # ... and not in the subnormal range (explicit counterexample)
    x = _blk([np.float32(3.2 * 2.0 ** -133), np.float32(2.0 ** -133)])
    q, s = Q(x)
    q2, s2 = Q((q * np.repeat(s, 16)).astype(np.float32))
    assert q[0] == 3.0 and s2[0] == 1.0 and not q2.any()
    # (e) error per element relative to the block amax: worst case < (1/6)(1 + 1/257)
    G = rng.standard_normal((1000, 256)).astype(np.float32)
    C, Sc = E.quantize(G)
    rel = np.abs(E.dequant_exact(C, Sc) - G).reshape(1000, 16, 16) / np.abs(G).reshape(1000, 16, 16).max(-1, keepdims=True)
    assert rel.max() <= (1 + 1 / 257) / 6 + 1e-6 and 0.044 < np.sqrt(np.mean(rel ** 2)) < 0.049
    # (f) the first return value holds CODES (grid values), not dequantised weights
    assert set(np.unique(np.abs(C)).tolist()) <= {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    assert Sc.shape == (1000, 16) and C.dtype == np.float32 and Sc.dtype == np.float32
    assert np.array_equal(ff.rn_1_8_7(Sc), Sc)


# ------------------------------------------------------------------------------------------ T7
def test_t7_combined_bounds_and_ratio():
    res = {}
    for kind in ("gauss", "t3"):
        for d in (64, 256, 1024):
            for s in (4, 32):
                for r in (1e-2, 1.0):
                    rng = np.random.default_rng(13 * d + s)
                    C, Sc = E.quantize(_weights(kind, rng, M, d))
                    W = E.dequant_exact(C, Sc)
                    A = rng.standard_normal((s, d)).astype(np.float32)
                    B = rng.standard_normal((M, s)).astype(np.float32)
                    A64, B64 = A.astype(np.float64), B.astype(np.float64)
                    BA = B64 @ A64
                    alpha = float(np.float32(r * np.linalg.norm(W) / np.linalg.norm(BA)))
                    X = rng.standard_normal((N, d)).astype(np.float32)
                    X64 = X.astype(np.float64)
                    xh = ff.rn_1_8_7(X).astype(np.float64)
                    Weff = W + alpha * BA
                    z, zh = X64 @ Weff.T, xh @ Weff.T
                    zf = E.fused_forward(X, C, Sc, A, B, alpha).astype(np.float64)
                    zm = E.merged_forward(X, C, Sc, A, B, alpha).astype(np.float64)
                    T1 = np.abs(xh) @ np.abs(W).T
                    T2 = abs(alpha) * (np.abs(xh) @ np.abs(A64).T) @ np.abs(B64).T
                    T0 = E.U8P * (np.abs(X64) @ np.abs(Weff).T)                     # common input term
                    c1f = E.gamma(d // 16 + 16)
                    c2f = (1 + E.U8P) ** 3 * (1 + E.gamma(d + s)) - 1
                    um = E.U8P + 1.01 * E.U32
                    c1m = um + E.gamma(d - 1) * (1 + um)
                    assert np.all(np.abs(zf - zh) <= c1f * T1 + c2f * T2)
                    assert np.all(np.abs(zf - z) <= c1f * T1 + c2f * T2 + T0)
                    assert np.all(np.abs(zm - zh) <= c1m * (np.abs(xh) @ np.abs(Weff).T))
                    assert np.all(np.abs(zm - z) <= c1m * (T1 + T2) + T0)
                    res[(kind, d, s, r)] = (np.linalg.norm(zf - zh) / np.linalg.norm(zm - zh),
                                            np.linalg.norm(zf - z) / np.linalg.norm(zm - z))
    small = np.array([v for (k, d, s, r), v in res.items() if r == 1e-2])
    big = np.array([v for (k, d, s, r), v in res.items() if r == 1.0])
    assert small[:, 0].max() < 1 / 30          # operator error: fused ~57x smaller at r = 0.01
    assert 0.6 < small[:, 1].mean() < 0.8      # total error incl. input rounding: fused ~0.70x
    assert 1.0 < big[:, 0].mean() < 1.5        # at ||delta|| = ||What|| the merged weight is better


if __name__ == "__main__":
    import time
    t0 = time.time()
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t = time.time()
            fn()
            print(f"{name:55s} ok  {time.time() - t:6.2f}s")
    print(f"total {time.time() - t0:.2f}s")
