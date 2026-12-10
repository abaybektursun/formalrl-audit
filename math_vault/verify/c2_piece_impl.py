"""
C2 Gate-4 piece: tests of the drop-in module impl/c2_fused_e2m1_lowrank.py (imported by the C2 suite).

  * binary64 mode vs the dense oracle of the linear map AND inside the full routed layer vs
    c2_ref.forward_ref / adjoint_ref  (< 1e-11: Z, Xbar, Abar, Bbar, alpha_bar, and every layer cotangent);
  * engine mode ((1,8,7) operands, binary32 accumulators) vs the THM-C2 componentwise bounds
    (II.2a SAA, II.7 fused forward, II.3a SBR, II.4-type thin-product bounds) and rel-L2 parity with
    c2_engine; bit-identity with c2_engine.forward_saa (same order: 16-wide dot from 0, rounded scale
    multiply, blocks ascending) and with c2_engine.fused_adjoint_x when M <= BLOCK_N (one reduction chunk);
  * edge cases: non-divisible d (zero-padded weight columns, Prop 8.5), N_r % BLOCK_M != 0, M % BLOCK_N != 0,
    empty bucket, s = 0, alpha = 0, s > BLOCK_S, production width d = M = 2880; SRAM assert; dispatch.
Inputs of the engine checks are binary32 (the bound constants use u' = 1/257 for every operand rounding).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(os.path.dirname(HERE), "impl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import c2_cost_model as cm  # noqa: E402
import c2_engine as E  # noqa: E402
import c2_ref as C  # noqa: E402
import c2_fused_e2m1_lowrank as I  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402

TOL = 1e-11
SMALL_TILES = (16, 32, 32)          # forces many tiles, ragged edges and several 16-blocks per K-tile


def _prob(n, d, M, s, seed=0, f32=True):
    r = np.random.default_rng(seed)
    Q = C.quantize_rows(r.standard_normal((M, d)) / np.sqrt(d))
    X, A = r.standard_normal((n, d)), r.standard_normal((s, d)) / np.sqrt(d)
    B, Zb = r.standard_normal((M, s)), r.standard_normal((n, M))
    if f32:
        X, A, B, Zb = (a.astype(np.float32) for a in (X, A, B, Zb))
    return Q, X, A, B, Zb


def _oracle(Q, X, A, B, Zb, al):
    """Dense binary64 oracle of the linear map (forms What + alpha B A: reference only)."""
    X, A, B, Zb = (np.asarray(a, np.float64) for a in (X, A, B, Zb))
    W = Q.dense() + al * (B @ A)
    P, T = Zb @ B, X @ A.T
    return X @ W.T, Zb @ W, al * P.T @ X, al * Zb.T @ T, float(np.sum(P * T))


def _err(a, b):
    return float(np.max(np.abs(np.asarray(a, np.float64) - b), initial=0.0))


# ------------------------------------------------------------------------------------------------ binary64
@pytest.mark.parametrize("n,d,M,s,tiles", [(37, 50, 40, 5, SMALL_TILES), (150, 50, 140, 40, SMALL_TILES),
                                           (70, 48, 130, 3, (I.BLOCK_M, I.BLOCK_N, I.BLOCK_K)),
                                           (1, 7, 3, 1, SMALL_TILES)])
def test_fp64_linear_map_vs_dense_oracle(n, d, M, s, tiles):
    Q, X, A, B, Zb = _prob(n, d, M, s, seed=n + d, f32=False)
    al = 0.7
    Z, T = I.fused_forward(X, Q.codes, Q.scales, B, A, al, mode="fp64", tiles=tiles)
    got = (Z,) + I.fused_adjoint(Zb, X, Q.codes, Q.scales, B, A, al, T, mode="fp64", tiles=tiles)
    for g, ref in zip(got, _oracle(Q, X, A, B, Zb, al)):
        assert np.shape(g) == np.shape(ref) and _err(g, ref) < TOL


def _layer_with_impl(bank, prm, x, rt, ybar):
    """The full routed gated-bilinear layer, strategy F per bucket, with every contraction done by the impl."""
    al, AU = prm["alpha"], (prm["AG"] if bank.shared_A else prm["AU"])
    y = np.zeros((rt.N, prm["D"].shape[1]))
    out = {k: np.zeros(np.shape(v)) for k, v in prm.items()}
    out.update(x=np.zeros_like(x), w=np.zeros_like(rt.w), alpha=0.0)
    for r, idx in enumerate(rt.buckets()):
        rows, w, D = rt.rows[idx], rt.w[idx][:, None], prm["D"][r]
        Xr, G, U = x[rows], bank.Gq[r], bank.Uq[r]
        zg, TG = I.fused_forward(Xr, G.codes, G.scales, prm["BG"][r], prm["AG"][r], al, mode="fp64")
        zu, TU = I.fused_forward(Xr, U.codes, U.scales, prm["BU"][r], AU[r], al, mode="fp64")
        f, df = C.phi_and_dphi(zg + prm["g"][r], bank)
        zu = zu + prm["u"][r]
        h = f * zu
        np.add.at(y, rows, w * (h @ D.T))                                  # accumulating scatter (Prop 8.4)
        hb0 = ybar[rows] @ D
        out["w"][idx], out["D"][r] = np.sum(hb0 * h, axis=1), (w * ybar[rows]).T @ h
        zgb, zub = w * hb0 * df * zu, w * hb0 * f
        out["g"][r], out["u"][r] = zgb.sum(0), zub.sum(0)
        xg, aG, bG, abG = I.fused_adjoint(zgb, Xr, G.codes, G.scales, prm["BG"][r], prm["AG"][r], al, TG, mode="fp64")
        xu, aU, bU, abU = I.fused_adjoint(zub, Xr, U.codes, U.scales, prm["BU"][r], AU[r], al, None, mode="fp64")
        np.add.at(out["x"], rows, xg + xu)
        out["BG"][r], out["BU"][r], out["alpha"] = bG, bU, out["alpha"] + abG + abU
        if bank.shared_A:
            out["AG"][r] = aG + aU
        else:
            out["AG"][r], out["AU"][r] = aG, aU
    return y, out


@pytest.mark.parametrize("shared,phi,s,alpha", [(False, "silu", 3, 0.6), (True, "softcap", 2, 0.4),
                                                (False, "silu", 0, 0.5), (False, "softcap", 3, 0.0)])
def test_fp64_full_layer_vs_c2_ref_oracle(shared, phi, s, alpha):
    rng = np.random.default_rng(7 + s)
    E_, N, d, M, p = 5, 23, 40, 24, 8                                      # d % 16 != 0
    bank, prm = C.make_bank(rng, E_, d, M, p, s, phi=phi, beta=1.3, tau=1.7, shared_A=shared, alpha=alpha)
    rt = C.make_routing_topk(rng, N, E_, 3, allow_repeat=True)            # repeated routes
    rt.ops[rt.ops == 4] = 0                                                # bucket 4 empty
    rt.w[::5] = 0.0                                                        # zero routing weights
    x, ybar = rng.standard_normal((N, d)), rng.standard_normal((N, p))
    y, out = _layer_with_impl(bank, prm, x, rt, ybar)
    assert _err(y, C.forward_ref(bank, prm, x, rt)) < TOL
    ref = C.adjoint_ref(bank, prm, x, rt, ybar)
    for k, v in ref.items():
        assert _err(out[k], v) < TOL, k
    if alpha == 0.0:
        assert not np.any(out["AG"]) and not np.any(out["BG"]) and abs(out["alpha"]) > 1e-6   # S4 / Prop 8.3


# ------------------------------------------------------------------------------------------------ engine
ENGINE_SHAPES = [(37, 50, 40, 5), (70, 256, 200, 8), (130, 384, 257, 40), (1, 64, 48, 4)]


@pytest.mark.parametrize("n,d,M,s", ENGINE_SHAPES)
def test_engine_frozen_part_bit_identical_to_forward_saa_and_within_II2a(n, d, M, s):
    Q, X, A, B, Zb = _prob(n, d, M, s, seed=3)
    for tiles in ((I.BLOCK_M, I.BLOCK_N, I.BLOCK_K), SMALL_TILES):
        Z0, _ = I.fused_forward(X, Q.codes, Q.scales, B, A, 0.0, tiles=tiles)        # alpha = 0
        Zs, _ = I.fused_forward(X, Q.codes, Q.scales, B[:, :0], A[:0], 0.7, tiles=tiles)  # s = 0
        ref = E.forward_saa(X, Q.codes, Q.scales) if d % 16 == 0 else E.forward_saa(
            E.pad_to_block(X), E.pad_to_block(Q.codes), Q.scales)
        assert np.array_equal(Z0, ref) and np.array_equal(Zs, ref)
    xh, W = rn_1_8_7(X).astype(np.float64), Q.dense()
    assert np.all(np.abs(Zs - xh @ W.T) <= I.c_saa(d) * (np.abs(xh) @ np.abs(W).T))


@pytest.mark.parametrize("n,d,M,s", ENGINE_SHAPES)
def test_engine_forward_within_II7_and_parity_with_c2_engine(n, d, M, s):
    Q, X, A, B, Zb = _prob(n, d, M, s, seed=4)
    al = np.float32(0.7)
    Z, T = I.fused_forward(X, Q.codes, Q.scales, B, A, al)
    assert Z.dtype == np.float32 and T.dtype == np.float32
    xh, W = rn_1_8_7(X).astype(np.float64), Q.dense()
    c1, c2 = I.c_fwd(d, s)
    exact = xh @ (W + al * (B.astype(np.float64) @ A)).T
    bound = c1 * (np.abs(xh) @ np.abs(W).T) + c2 * al * ((np.abs(xh) @ np.abs(A).T) @ np.abs(B).T)
    assert np.all(np.abs(Z - exact) <= bound)
    if d % 16 == 0:
        ref = E.fused_forward(X, Q.codes, Q.scales, A, B, al)
        assert np.linalg.norm(Z - ref) <= 1e-6 * np.linalg.norm(ref)       # observed: bit-identical
        if d <= I.GEMM_K and s <= I.BLOCK_S:                                # same summation order everywhere
            assert np.array_equal(Z, ref)


@pytest.mark.parametrize("n,d,M,s", ENGINE_SHAPES)
def test_engine_adjoint_within_II3a_and_thin_bounds(n, d, M, s):
    Q, X, A, B, Zb = _prob(n, d, M, s, seed=5)
    al = np.float32(0.7)
    _, T = I.fused_forward(X, Q.codes, Q.scales, B, A, al)
    Xb, Ab, Bb, ab = I.fused_adjoint(Zb, X, Q.codes, Q.scales, B, A, al, T)
    Xs, *_ = I.fused_adjoint(Zb, X, Q.codes, Q.scales, B[:, :0], A[:0], al)                # frozen part only
    W, Z64 = Q.dense(), Zb.astype(np.float64)
    aZ, aW, aX, aA, aB = np.abs(Z64), np.abs(W), np.abs(X), np.abs(A), np.abs(B)
    assert np.all(np.abs(Xs - Z64 @ W) <= I.c_sbr(M) * (aZ @ aW))                     # Thm II.3a
    _, Xb_ex, Ab_ex, Bb_ex, ab_ex = _oracle(Q, X, A, B, Zb, float(al))
    one = 1 + I.U32
    bnd = ((1 + I.c_sbr(M)) * one - 1) * (aZ @ aW) + ((1 + I.c_thin(M, s)) * one - 1) * al * ((aZ @ aB) @ aA)
    assert np.all(np.abs(Xb - Xb_ex) <= bnd)
    assert np.all(np.abs(Ab - Ab_ex) <= I.c_thin(M, n) * al * ((aZ @ aB).T @ aX))
    assert np.all(np.abs(Bb - Bb_ex) <= I.c_thin(d, n) * al * (aZ.T @ (aX @ aA.T)))
    assert abs(ab - ab_ex) <= I.c_alpha_bar(M, d, n, s) * np.sum((aZ @ aB) * (aX @ aA.T))
    if d % 16 == 0:
        ref, ref_s = E.fused_adjoint_x(Zb, Q.codes, Q.scales, A, B, al), E.adjoint_sbr(Zb, Q.codes, Q.scales)
        assert np.linalg.norm(Xb - ref) <= 1e-6 * np.linalg.norm(ref)
        rel = [np.linalg.norm(v - Xb_ex) / np.linalg.norm(Xb_ex) for v in (Xb, ref)]
        assert abs(rel[0] / rel[1] - 1) < 0.02                              # (1,8,7) rel-L2 parity
        if M <= I.BLOCK_N:                                                  # one reduction chunk: same order
            assert np.array_equal(Xs, ref_s) and np.array_equal(Xb, ref)


def test_engine_production_width_2880():
    n, d, M, s = 24, 2880, 2880, 32                                         # 2880 = 22.5 BLOCK_N: ragged tiles
    Q, X, A, B, Zb = _prob(n, d, M, s, seed=11)
    al = np.float32(0.25)
    Z, T = I.fused_forward(X, Q.codes, Q.scales, B, A, al)
    Zs, _ = I.fused_forward(X, Q.codes, Q.scales, B[:, :0], A[:0], al)
    assert np.array_equal(Zs, E.forward_saa(X, Q.codes, Q.scales))
    Xb, Ab, Bb, ab = I.fused_adjoint(Zb, X, Q.codes, Q.scales, B, A, al, T)
    xh, W = rn_1_8_7(X).astype(np.float64), Q.dense()
    aW, aA, aB, aZ = np.abs(W), np.abs(A), np.abs(B), np.abs(Zb.astype(np.float64))
    c1, c2 = I.c_fwd(d, s)
    Bf = B.astype(np.float64)
    Z_ex = xh @ W.T + al * ((xh @ A.T) @ Bf.T)
    assert np.all(np.abs(Z - Z_ex) <= c1 * (np.abs(xh) @ aW.T) + c2 * al * ((np.abs(xh) @ aA.T) @ aB.T))
    Xb_ex = Zb @ W + al * ((Zb @ Bf) @ A)
    one = 1 + I.U32
    bnd = ((1 + I.c_sbr(M)) * one - 1) * (aZ @ aW) + ((1 + I.c_thin(M, s)) * one - 1) * al * ((aZ @ aB) @ aA)
    assert np.all(np.abs(Xb - Xb_ex) <= bnd)
    assert np.linalg.norm(Z - E.fused_forward(X, Q.codes, Q.scales, A, B, al)) <= 1e-6 * np.linalg.norm(Z_ex)
    assert Ab.shape == (s, d) and Bb.shape == (M, s) and np.isfinite(ab)


# ------------------------------------------------------------------------------------------------ edge cases
@pytest.mark.parametrize("mode", ["engine", "fp64"])
def test_empty_bucket(mode):
    Q, X, A, B, Zb = _prob(0, 50, 40, 5)
    Z, T = I.fused_forward(X, Q.codes, Q.scales, B, A, 0.5, mode=mode)
    Xb, Ab, Bb, ab = I.fused_adjoint(Zb, X, Q.codes, Q.scales, B, A, 0.5, T, mode=mode)
    assert Z.shape == (0, 40) and T.shape == (0, 5) and Xb.shape == (0, 50)
    assert Ab.shape == (5, 50) and Bb.shape == (40, 5) and not np.any(Ab) and not np.any(Bb) and ab == 0


@pytest.mark.parametrize("mode", ["engine", "fp64"])
def test_s_zero_alpha_zero_lean_T(mode):
    Q, X, A, B, Zb = _prob(19, 50, 40, 4, seed=2)
    Z, T = I.fused_forward(X, Q.codes, Q.scales, B[:, :0], A[:0], 0.5, mode=mode)
    Xb, Ab, Bb, ab = I.fused_adjoint(Zb, X, Q.codes, Q.scales, B[:, :0], A[:0], 0.5, T, mode=mode)
    assert T.shape == (19, 0) and Ab.shape == (0, 50) and Bb.shape == (40, 0) and ab == 0
    Z, T = I.fused_forward(X, Q.codes, Q.scales, B, A, 0.0, mode=mode)
    full = I.fused_adjoint(Zb, X, Q.codes, Q.scales, B, A, 0.0, T, mode=mode)
    lean = I.fused_adjoint(Zb, X, Q.codes, Q.scales, B, A, 0.0, None, mode=mode)       # T recomputed
    assert all(np.array_equal(a, b) for a, b in zip(full, lean))
    assert not np.any(full[1]) and not np.any(full[2]) and abs(full[3]) > 1e-3        # alpha_bar = <P,T> != 0
    ab_ex = _oracle(Q, X, A, B, Zb, 0.0)[4]
    assert abs(full[3] - ab_ex) <= (TOL if mode == "fp64" else 0.05 * abs(ab_ex))


def test_nondivisible_d_equals_zero_padded_problem():
    """Prop 8.5: d = 50 vs the embedded d' = 64 problem (zero pad codes and A columns, garbage X pad)."""
    Q, X, A, B, Zb = _prob(21, 50, 40, 3, seed=9)
    pad = lambda a, v=0.0: np.concatenate([a, np.full((a.shape[0], 14), v, a.dtype)], axis=1)  # noqa: E731
    Xp = pad(X, 3.75)
    for mode in ("engine", "fp64"):
        Z, T = I.fused_forward(X, Q.codes, Q.scales, B, A, 0.5, mode=mode)
        Zp, Tp = I.fused_forward(Xp, pad(Q.codes), Q.scales, B, pad(A), 0.5, mode=mode)
        assert np.array_equal(Z, Zp) and np.array_equal(T, Tp)
        Xb, Ab, _, _ = I.fused_adjoint(Zb, X, Q.codes, Q.scales, B, A, 0.5, T, mode=mode)
        Xbp, Abp, _, _ = I.fused_adjoint(Zb, Xp, pad(Q.codes), Q.scales, B, pad(A), 0.5, Tp, mode=mode)
        assert np.array_equal(Xbp[:, :50], Xb) and not np.any(Xbp[:, 50:]) and np.array_equal(Abp[:, :50], Ab)


# ------------------------------------------------------------------------------------------------ SRAM, dispatch
def test_tile_sram_within_192_kib():
    sb = I.sram_bytes()
    assert sb == {"fwd": 141312, "adj": 145408, "gemm": 98304}
    assert max(sb.values()) <= I.SRAM_LIMIT == 192 * 1024
    I.check_sram()
    with pytest.raises(AssertionError):
        I.check_sram(128, 256, 256)
    Q, X, A, B, Zb = _prob(128, 256, 256, 2)
    with pytest.raises(AssertionError):
        I.fused_forward(X, Q.codes, Q.scales, B, A, 0.5, tiles=(128, 256, 256))


def test_dispatch_table_formula_and_cost_model():
    for (d, s), row in I.THRESHOLDS.items():
        for mode, g in row.items():
            if g is None:
                assert all(I.dispatch(n, d, d, s, mode) == "F" for n in (1, 10 ** 4, 10 ** 9))
            else:
                assert I.dispatch(g, d, d, s, mode) == "F" and I.dispatch(g + 1, d, d, s, mode) == "M"
    assert I.THRESHOLDS[(1024, 8)]["inference"] == 192 and I.THRESHOLDS[(1024, 32)]["inference"] == 352
    assert I.dispatch(0, 1024, 1024, 8) is None
    assert all(I.dispatch(10 ** 9, 1024, 1024, s, "training") == "F" for s in range(0, 161))
    assert I.dispatch(10 ** 9, 1024, 1024, 161, "training") == "M"
    rng = np.random.default_rng(0)
    for _ in range(300):
        d, M, s = 16 * int(rng.integers(1, 300)), int(rng.integers(8, 5000)), int(rng.integers(0, 64))
        n, nu, remat = int(rng.integers(1, 3000)), int(rng.choice([1, 4])), int(rng.choice([1, 2]))
        P = cm.Params(d=d, M=M, s=s, nu=nu, remat=remat)
        for mode in ("inference", "training"):
            assert I.dispatch(n, d, M, s, mode, nu, remat) == cm.dispatch_rule_MF(P, mode, n)
        th = cm.threshold(P, "training", "MF", "F")
        assert (I.dispatch(n, d, M, s, "training_mf", nu, remat) == "M") == (n > th)
