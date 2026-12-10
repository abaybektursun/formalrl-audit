"""THM-C5 gate 2: transposed fused E2M1 adjoint kernel (impl/c5_fused_e2m1_adjoint.{cpp,py}) + calibrated dispatch regret.

Tests the drop-in impl/ module directly against (i) the scalar C++ reference of the fixed summation order (bit identity),
(ii) the numpy fallback of the same order (bit identity), (iii) a binary64 oracle Zbar @ What (THM-C2 Theorem II.3a bound),
(iv) the regret theorem on synthetic coefficient perturbations.  Runtime ~10 s.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = "/workspace/claude-work"
sys.path[:0] = [os.path.join(ROOT, "impl"), os.path.join(ROOT, "verify")]
import c2_engine as ce  # noqa: E402
import c5_fused_e2m1_adjoint as k  # noqa: E402
import float_formats as ff  # noqa: E402

U8P, U32 = 1 / 257, 2.0 ** -24
LIB = k._load()
needs_lib = pytest.mark.skipif(LIB is None, reason="g++/OpenMP unavailable (numpy path still tested)")


def make(M, d, N, seed=0, zscale=None, in_F=False):
    rng = np.random.default_rng(seed)
    C, Sc = ce.quantize(rng.standard_normal((M, -(-d // 16) * 16)).astype(np.float32))
    Z = rng.standard_normal((N, M)).astype(np.float32)
    if zscale is not None:
        Z *= zscale
    if in_F:
        Z = ff.rn_1_8_7(Z)
    codes, sc16, dp = k.pack(C[:, :d], Sc)
    What = np.repeat(Sc.astype(np.float64), 16, axis=1)[:, :d] * C[:, :d]
    return Z, codes, sc16, What


def bits(a):
    return np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)


SHAPES = [(301, 200, 37), (513, 1040, 70), (7, 16, 1), (255, 33, 65), (1, 16, 16), (256, 64, 64), (64, 1, 3)]


def test_tile_budget_and_constants():
    assert k.TILE_BYTES <= k.SRAM_BUDGET == 192 * 1024
    if LIB is not None:
        assert LIB.c5_tile_bytes() == k.TILE_BYTES
        b = (ctypes.c_int * 3)()
        LIB.c5_block_sizes(b)
        assert tuple(b) == (k.BLOCK_M, k.BLOCK_N, k.BLOCK_K)


def test_pack_roundtrip():
    Z, codes, sc16, What = make(37, 50, 3)
    C, S = k.unpack(codes, sc16, 64)
    assert np.array_equal((np.repeat(S, 16, axis=1) * C)[:, :50].astype(np.float64), What)
    assert np.all(C[:, 50:] == 0)


@needs_lib
@pytest.mark.parametrize("M,d,N", SHAPES)
def test_bit_identity_simd_scalar_numpy(M, d, N):
    """Non-divisible shapes: d % 16 != 0 (padded), N % BLOCK_M != 0, M odd, M > BLOCK_K, d > BLOCK_N."""
    Z, codes, sc16, _ = make(M, d, N, seed=M + d + N)
    a = k.adjoint(Z, codes, sc16, d)
    assert a.shape == (N, d)
    assert np.array_equal(bits(a), bits(k.adjoint(Z, codes, sc16, d, backend="scalar")))
    assert np.array_equal(bits(a), bits(k.adjoint_np(Z, codes, sc16, d)))


@needs_lib
def test_accumulate_mode_bit_identity():
    Z, codes, sc16, _ = make(300, 90, 20, seed=3)
    X0 = np.random.default_rng(4).standard_normal((20, 90)).astype(np.float32)
    a = k.adjoint(Z, codes, sc16, 90, Xinit=X0)
    assert np.array_equal(bits(a), bits(k.adjoint(Z, codes, sc16, 90, Xinit=X0, backend="scalar")))
    assert np.array_equal(bits(a), bits(k.adjoint_np(Z, codes, sc16, 90, Xinit=X0)))


@needs_lib
def test_portable_build_is_bit_identical():
    out = os.path.join(k.BUILD, "libc5_generic.so")
    if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(k.SRC):
        subprocess.run(k.CXX + ["-DC5_NO_AVX512", k.SRC, "-o", out], check=True, capture_output=True, timeout=120)
    g = ctypes.CDLL(out)
    Z, codes, sc16, _ = make(300, 100, 40, seed=5)
    zt = k._to_t(Z, 48)
    xa, xg = np.zeros((112, 48), np.float32), np.zeros((112, 48), np.float32)
    P = k._p
    LIB.c5_fused_adjoint(P(codes), P(sc16), P(zt), P(xa), 300, 112, 48, 0)
    g.c5_fused_adjoint(P(codes), P(sc16), P(zt), P(xg), ctypes.c_int(300), ctypes.c_int(112), ctypes.c_int(48), ctypes.c_int(0))
    assert np.array_equal(bits(xa), bits(xg))


@pytest.mark.parametrize("in_F", [False, True])
@pytest.mark.parametrize("M,d,N", [(301, 200, 37), (64, 48, 16), (1024, 64, 5)])
def test_oracle_within_thm_c2_II3a(M, d, N, in_F):
    """|Xbar - Zbar What| <= ((1+rho)(1+gamma_{M-1}) - 1)|Zbar||What|, rho = u + u32 (binary32 Zbar) or u' (Zbar in F)."""
    Z, codes, sc16, What = make(M, d, N, seed=7, in_F=in_F)
    X = k.adjoint(Z, codes, sc16, d)
    ref, mag = Z.astype(np.float64) @ What, np.abs(Z.astype(np.float64)) @ np.abs(What)
    assert np.all(np.abs(X - ref) <= ce.c_sbr(M, zbar_is_187=in_F) * mag)


def test_binary64_path_exact_operands():
    """Zbar in F: Zbar*Sc is exact in binary64 -> the fixed-order binary64 path equals the oracle to < 1e-11."""
    for M, d, N in [(301, 200, 37), (64, 48, 16)]:
        Z, codes, sc16, What = make(M, d, N, seed=11, in_F=True)
        assert np.max(np.abs(k.adjoint_f64(Z, codes, sc16, d) - Z.astype(np.float64) @ What)) < 1e-11


@needs_lib
def test_adversarial_inputs():
    # zero cotangent, zero code rows, kappa = 1e8 row scaling, extreme (power-of-two) scales
    Z, codes, sc16, What = make(200, 48, 19, seed=13)
    assert np.all(k.adjoint(np.zeros_like(Z), codes, sc16, 48) == 0)
    codes2 = codes.copy()
    codes2[::3] = 0
    rng = np.random.default_rng(14)
    Zk = (Z * 10.0 ** rng.uniform(-4, 4, size=(19, 1))).astype(np.float32)
    for cd in (codes, codes2):
        C, S = k.unpack(cd, sc16, 48)
        Wt = (np.repeat(S, 16, axis=1) * C).astype(np.float64)
        X = k.adjoint(Zk, cd, sc16, 48)
        assert np.array_equal(bits(X), bits(k.adjoint_np(Zk, cd, sc16, 48)))
        assert np.all(np.abs(X - Zk.astype(np.float64) @ Wt) <= ce.c_sbr(200) * (np.abs(Zk.astype(np.float64)) @ np.abs(Wt)))
    for p in (-60, 60):
        sc = ((np.float32(2.0 ** p) * np.ones((200, 3), np.float32)).view(np.uint32) >> 16).astype(np.uint16)
        C, S = k.unpack(codes, sc, 48)
        X = k.adjoint(Z, codes, sc, 48)
        ref = Z.astype(np.float64) @ (np.repeat(S, 16, axis=1) * C).astype(np.float64)
        assert np.all(np.abs(X - ref) <= ce.c_sbr(200) * (np.abs(Z.astype(np.float64)) @ np.abs(np.repeat(S, 16, axis=1) * C)))


@needs_lib
def test_production_shape_2880():
    M = d = 2880
    Z, codes, sc16, What = make(M, d, 16, seed=17)
    X = k.adjoint(Z, codes, sc16, d)
    assert np.array_equal(bits(X), bits(k.adjoint(Z, codes, sc16, d, backend="scalar")))
    ref, mag = Z.astype(np.float64) @ What, np.abs(Z.astype(np.float64)) @ np.abs(What)
    assert np.all(np.abs(X - ref) <= ce.c_sbr(M) * mag)
    assert np.linalg.norm(X - ref) / np.linalg.norm(ref) < 3e-3


@needs_lib
def test_materialised_baseline_semantics():
    """c5_materialise = rn187(Sc*C) (W187); dense mode on (W187, rn(Zbar)) obeys THM-C2 II.3b."""
    M, d, N = 300, 64, 20
    Z, codes, sc16, What = make(M, d, N, seed=19)
    C, S = k.unpack(codes, sc16, d)
    W = np.zeros((M, d), np.float32)
    LIB.c5_materialise(k._p(codes), k._p(sc16), k._p(W), M, d)
    assert np.array_equal(bits(W), bits(ff.rn_1_8_7(np.repeat(S, 16, axis=1) * C)))
    zt, xbt = k.rn187(k._to_t(Z, 32)), np.zeros((d, 32), np.float32)
    LIB.c5_dense_adjoint(k._p(W), k._p(zt), k._p(xbt), M, d, 32, 0)
    Xm = xbt[:, :N].T
    acc = np.zeros((N, d), np.float32)
    for j in range(M):
        acc += zt[j, :N, None] * W[j][None, :]
    assert np.array_equal(bits(Xm), bits(acc))
    assert np.all(np.abs(Xm - Z.astype(np.float64) @ What) <= ce.c_adj_mat(M) * (np.abs(Z.astype(np.float64)) @ np.abs(What)))


def test_lowrank_cotangents():
    rng = np.random.default_rng(23)
    N, M, d, s, alpha = 37, 301, 70, 8, 0.37
    Z, A, B = (rng.standard_normal(sh).astype(np.float32) for sh in ((N, M), (s, d), (M, s)))
    P, X = k.lowrank(Z, A, B, alpha)
    Pn, Xn = k.lowrank(Z, A, B, alpha, backend="numpy")
    if LIB is not None:
        assert np.array_equal(bits(P), bits(Pn)) and np.array_equal(bits(X), bits(Xn))
    Z64, A64, B64 = (t.astype(np.float64) for t in (Z, A, B))
    assert np.all(np.abs(P - Z64 @ B64) <= ((1 + U8P) ** 2 * (1 + ce.gamma(M - 1)) - 1) * (np.abs(Z64) @ np.abs(B64)))
    bound = ce.c_lowrank(M, s) * abs(alpha) * (np.abs(Z64) @ np.abs(B64) @ np.abs(A64))
    assert np.all(np.abs(X - alpha * (Z64 @ B64 @ A64)) <= bound)


# ---------------------------------------------------------------- regret theorem (THM-C5 Theorem 2) ---------------------
def _rules(a, b, ah, bh, n, guard=None):
    c, ch = a + b * n, ah + bh * n
    if guard is None:
        return c[np.argmin(ch)], c
    pick = 0 if ch[0] < guard * ch[1] else 1      # index 0 = materialise, 1 = fused baseline
    return c[pick], c


def test_regret_bound_synthetic():
    rng = np.random.default_rng(29)
    for e in (0.01, 0.05, 0.2, 0.5):
        R = k.regret_factor(e)
        worst = worst_g = 1.0
        for _ in range(4000):
            m = int(rng.integers(2, 5))
            a, b = rng.exponential(1, m) * rng.integers(0, 2, m), rng.exponential(1, m)
            ah, bh = a * (1 + rng.uniform(-e, e, m)), b * (1 + rng.uniform(-e, e, m))
            n = float(rng.integers(1, 4096)) / 64
            ch, c = _rules(a, b, ah, bh, n)
            worst = max(worst, ch / c.min())
            assert ch <= R * c.min() * (1 + 1e-12)
            cg, c2 = _rules(a[:2], b[:2], ah[:2], bh[:2], n, guard=(1 - e) / (1 + e))
            assert cg <= c2[1] * (1 + 1e-12) and cg <= R ** 2 * c2.min() * (1 + 1e-12)
            worst_g = max(worst_g, cg / c2.min())
        assert worst <= R and worst_g <= R ** 2
        # tightness: c_A = n, c_B = (R - eps) n, fitted b_A up by e, b_B down by e -> picks B
        eps = 1e-9
        ch, c = _rules(np.zeros(2), np.array([1.0, R - eps]), np.zeros(2), np.array([1 + e, (R - eps) * (1 - e)]), 1.0)
        assert ch / c.min() > R - 2 * eps


def test_threshold_interval_single_crossing():
    """Two strategies (Lemma III.1): misdispatch only strictly between n* and the fitted n^*, and n^*/n* lies in
    [(1 - e k_a)/(1 + e k_b), (1 + e k_a)/(1 - e k_b)], k_a = (a_A+a_B)/(a_A-a_B), k_b = (b_A+b_B)/(b_B-b_A)."""
    rng = np.random.default_rng(31)
    for _ in range(3000):
        e = rng.uniform(0, 0.3)
        bB = rng.uniform(0.5, 2)
        bA, aA, aB = bB * rng.uniform(0.05, 0.98), rng.uniform(10, 1000), rng.uniform(0, 5) * rng.integers(0, 2)
        aA += aB
        ns = (aA - aB) / (bB - bA)
        f = 1 + rng.uniform(-e, e, 4)
        ahA, ahB, bhA, bhB = aA * f[0], aB * f[1], bA * f[2], bB * f[3]
        ka, kb = (aA + aB) / (aA - aB), (bA + bB) / (bB - bA)
        nh = (ahA - ahB) / (bhB - bhA) if bhB > bhA else np.inf
        lo = ns * (1 - e * ka) / (1 + e * kb)
        hi = ns * (1 + e * ka) / (1 - e * kb) if e * kb < 1 else np.inf
        assert lo * (1 - 1e-12) <= nh <= hi * (1 + 1e-12)
        for n in rng.uniform(0.01, 3 * ns, 20):
            chose_A = ahA + bhA * n < ahB + bhB * n
            opt_A = aA + bA * n < aB + bB * n
            if chose_A != opt_A:
                assert min(ns, nh) - 1e-9 <= n <= max(ns, nh) + 1e-9
                assert abs((aA + bA * n) - (aB + bB * n)) <= (bB - bA) * abs(nh - ns) * (1 + 1e-9)


def test_shipped_dispatch_constants_and_N1024_guard():
    if not any(v[1] > 0 for c in k.CAL.values() for v in c.values()):
        pytest.skip("calibration constants not filled in")
    for d in k.CAL:
        for mode, remat in (("inference", 1), ("training", 1), ("training", 2)):
            t = k.threshold(d, mode, remat)
            for n in (1, 2, 16, 64, 255, 256, 1023, 1024, 4096, 32768):
                assert (k.dispatch(n, d, None, mode, remat) == "materialise") == (n > t)
                c = k.strategy_costs(n, d, None, mode, remat)
                assert c[k.dispatch(n, d, None, mode, remat)] <= min(c.values())
                assert c[k.dispatch(n, d, None, mode, remat, guard_e=k.CAL_REL_ERR)] <= c["fused"]
    import c2_cost_model as cm
    for E in (64, 256):
        for K in (2, 8):
            for d in k.CAL:
                sizes = cm.uniform_buckets(1024, K, E)
                tot = {s: sum(k.strategy_costs(n, d)[s] for n in sizes) for s in ("fused", "materialise")}
                hy = sum(k.strategy_costs(n, d)[k.dispatch(n, d)] for n in sizes)
                assert hy <= min(tot.values()) * (1 + 1e-12)
