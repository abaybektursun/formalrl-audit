"""THM-C7 gate 2: small-bucket register adjoint / transposed forward / single-read fused backward
(impl/c7_small_bucket_e2m1_adjoint.{cpp,py}) -- bit identity with C5 / C2, oracle bounds, dispatch on the recorded table.

Reference kernels: impl/c5_fused_e2m1_adjoint (SIMD + scalar fixed order) and the shipped C2 SIMD forward
(benchmarks/c2_fused/fused_kernel.cpp, built once into benchmarks/c7_adjoint/_build).  Runtime ~10 s after the cached build.
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

ROOT = "/workspace/claude-work"
sys.path[:0] = [os.path.join(ROOT, "impl"), os.path.join(ROOT, "verify")]
import c2_engine as ce  # noqa: E402
import c5_fused_e2m1_adjoint as c5  # noqa: E402
import c7_small_bucket_e2m1_adjoint as k  # noqa: E402

LIB = k._load()
needs = pytest.mark.skipif(LIB is None, reason="AVX-512 C7 kernel unavailable (dispatch then always returns C5)")
RESULTS = os.path.join(ROOT, "benchmarks", "c7_adjoint", "results.json")
C2SRC = os.path.join(ROOT, "benchmarks", "c2_fused", "fused_kernel.cpp")
C2LIB = os.path.join(ROOT, "benchmarks", "c7_adjoint", "_build", "libc2fused.so")


def c2lib():
    if not os.path.exists(C2LIB) or os.path.getmtime(C2LIB) < os.path.getmtime(C2SRC):
        os.makedirs(os.path.dirname(C2LIB), exist_ok=True)
        subprocess.run(["g++", "-O3", "-march=native", "-fopenmp", "-std=c++17", "-shared", "-fPIC", "-DC2_NO_MAIN",
                        C2SRC, "-o", C2LIB + f".{os.getpid()}"], check=True, capture_output=True, timeout=180)
        os.replace(C2LIB + f".{os.getpid()}", C2LIB)
    lib = ctypes.CDLL(C2LIB)
    lib.c2_fused_forward.restype = None
    return lib


def c2_forward(X, codes, sc16):
    """C2 SIMD forward in its fixed order, (N, M) = X What^T (X zero-padded to dp, samples padded to 16)."""
    M, dp, N = codes.shape[0], codes.shape[1] * 2, X.shape[0]
    npad = 16 * -(-N // 16)
    xt = np.zeros((dp, npad), np.float32)
    xt[:X.shape[1], :N] = np.asarray(X, np.float32).T
    z = np.zeros((M, npad), np.float32)
    c2lib().c2_fused_forward(c5._p(codes), c5._p(sc16), c5._p(xt), c5._p(z), M, dp, npad, 0)
    return np.ascontiguousarray(z[:, :N].T)


def make(M, d, N, seed=0, zscale=None):
    rng = np.random.default_rng(seed)
    C, Sc = ce.quantize(rng.standard_normal((M, -(-d // 16) * 16)).astype(np.float32))
    Z = rng.standard_normal((N, M)).astype(np.float32) * (1 if zscale is None else zscale)
    codes, sc16, _ = c5.pack(C[:, :d], Sc)
    What = np.repeat(Sc.astype(np.float64), 16, axis=1)[:, :d] * C[:, :d]
    return Z.astype(np.float32), codes, sc16, What


def bits(a):
    return np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)


def same(a, b):
    return a.shape == b.shape and np.array_equal(bits(a), bits(b))


# non-divisible shapes: d % 16 != 0, nb % 16 != 0 (column-tile tail), M % BLOCK_K != 0, N_r edges 1, 15, 16, 17
SHAPES = [(301, 200, 1), (301, 200, 15), (129, 208, 16), (257, 50, 17), (7, 16, 3), (1, 33, 16), (513, 4100, 9),
          (200, 1040, 33)]


def test_tile_budget_and_constants():
    assert max(k.TILE_ADJ, k.TILE_FWD) <= k.SRAM_BUDGET == 192 * 1024
    for d in (2048, 2880, 4096, 6656):
        assert k.panel_l2_bytes(d) <= 2 * 1024 * 1024 * 0.75     # one panel + X/Xbar chunks: <= 1.5 MiB of 2 MiB L2
    if LIB is not None:
        b = (ctypes.c_long * 5)()
        LIB.c7_block_sizes(b)
        assert tuple(b) == (k.BLOCK_M, k.BLOCK_N, k.BLOCK_K, k.TILE_ADJ, k.TILE_FWD)


@needs
@pytest.mark.parametrize("M,d,N", SHAPES)
def test_small_adjoint_bit_identical_to_c5(M, d, N):
    Z, codes, sc16, _ = make(M, d, N, seed=M + d + N)
    a = k.small_adjoint(Z, codes, sc16, d)
    assert same(a, c5.adjoint(Z, codes, sc16, d))
    X0 = np.random.default_rng(N).standard_normal((N, d)).astype(np.float32)
    X0c = X0.copy()
    assert same(k.small_adjoint(Z, codes, sc16, d, X0), c5.adjoint(Z, codes, sc16, d, X0)) and same(X0, X0c)
    if M * d * N < 2e6:
        assert same(a, c5.adjoint(Z, codes, sc16, d, backend="scalar"))


@needs
def test_every_row_template_and_block_tail():
    """All 16 (NR, BB) instantiations; nb = 13 exercises the power-of-two block-remainder recursion."""
    Z, codes, sc16, _ = make(150, 208, 16, seed=3)
    for n in range(1, 17):
        assert same(k.small_adjoint(Z[:n], codes, sc16, 208), c5.adjoint(Z[:n], codes, sc16, 208)), n


@needs
@settings(max_examples=25, deadline=None)
@given(M=st.integers(1, 300), d=st.integers(1, 300), N=st.integers(1, 20), seed=st.integers(0, 2 ** 31))
def test_hypothesis_bit_identity(M, d, N, seed):
    Z, codes, sc16, _ = make(M, d, N, seed=seed)
    assert same(k.small_adjoint(Z, codes, sc16, d), c5.adjoint(Z, codes, sc16, d))


@needs
@pytest.mark.parametrize("M,d,N", [(301, 208, 1), (129, 50, 15), (64, 4096, 16), (17, 272, 5), (40, 2880, 17)])
def test_small_forward_bit_identical_to_c2(M, d, N):
    rng = np.random.default_rng(M * N)
    _, codes, sc16, _ = make(M, d, N, seed=M + 1)
    X = c5.rn187(rng.standard_normal((N, d)).astype(np.float32))
    assert same(k.small_forward(X, codes, sc16), c2_forward(X, codes, sc16))
    Xr = rng.standard_normal((N, d)).astype(np.float32)                      # binary32 activations: still bit-equal
    assert same(k.small_forward(Xr, codes, sc16), c2_forward(Xr, codes, sc16))


def _gate_up(A, Mf, h=64):
    """panel-ordered (N, 2Mf) -> (gate (N, Mf), up (N, Mf)) in feature order."""
    p = k.panel_perm(Mf, h)
    full = np.empty_like(A)
    full[:, p] = A
    return full[:, :Mf], full[:, Mf:]


@needs
@pytest.mark.parametrize("Mf,d,N", [(64, 64, 1), (150, 200, 15), (70, 48, 16), (130, 272, 17), (96, 112, 33)])
def test_fused_backward_bit_identity(Mf, d, N):
    """Z == C2 forward + bias; Zbar, H == the binary32 epilogue of that Z; Xbar == C5 adjoint of that Zbar."""
    rng = np.random.default_rng(Mf + N)
    _, codes, sc16, _ = make(2 * Mf, d, 1, seed=Mf)
    bias, hb = rng.standard_normal(2 * Mf).astype(np.float32), rng.standard_normal((N, Mf)).astype(np.float32)
    X = c5.rn187(rng.standard_normal((N, d)).astype(np.float32))
    xb, zb, h, z = k.fused_backward(X, codes, sc16, bias, hb, beta=1.0, want_z=True)
    assert same(z, c2_forward(X, codes, sc16) + bias)
    zg, zu = _gate_up(z, Mf)
    dzg, dzu, hh = k.silu_epilogue(zg, zu, hb)
    g, u = _gate_up(zb, Mf)
    assert same(g, dzg) and same(u, dzu) and same(h, hh)
    assert same(xb, c5.adjoint(zb, codes, sc16, d))
    X0 = rng.standard_normal((N, d)).astype(np.float32)
    assert same(k.fused_backward(X, codes, sc16, bias, hb, Xinit=X0)[0], c5.adjoint(zb, codes, sc16, d, X0))
    v = zg.astype(np.float64)                                                 # epilogue = C1 SiLU formulas (binary64)
    sg = 1 / (1 + np.exp(-v))
    ref_g, ref_u = hb * sg * (1 + v * (1 - sg)) * zu, hb * v * sg
    assert np.allclose(dzg, ref_g, rtol=2e-6, atol=1e-6) and np.allclose(dzu, ref_u, rtol=2e-6, atol=1e-6)


@needs
def test_thread_count_invariance():
    gomp = ctypes.CDLL("libgomp.so.1")
    Z, codes, sc16, _ = make(300, 600, 13, seed=41)
    outs = []
    for t in (1, 2, 3):
        gomp.omp_set_num_threads(t)
        outs.append(k.small_adjoint(Z, codes, sc16, 600))
    gomp.omp_set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    assert all(same(o, outs[0]) for o in outs)


@needs
def test_adversarial_inputs_bit_identity():
    """Zero cotangent, zero code rows, subnormal / huge cotangents (kappa 1e8), scales 2^-60 .. 2^60."""
    Z, codes, sc16, _ = make(200, 48, 11, seed=13)
    assert np.all(k.small_adjoint(np.zeros_like(Z), codes, sc16, 48) == 0)
    codes2 = codes.copy()
    codes2[::3] = 0
    rng = np.random.default_rng(14)
    Zk = (Z * 10.0 ** rng.uniform(-4, 4, size=(11, 1))).astype(np.float32)
    Zs = (Z * np.float32(2.0 ** -140)).astype(np.float32)                    # subnormal binary32 cotangents
    for cd in (codes, codes2):
        for Zt in (Zk, Zs):
            assert same(k.small_adjoint(Zt, cd, sc16, 48), c5.adjoint(Zt, cd, sc16, 48))
    for p in (-60, 60):
        sc = ((np.float32(2.0 ** p) * np.ones((200, 3), np.float32)).view(np.uint32) >> 16).astype(np.uint16)
        assert same(k.small_adjoint(Z, codes, sc, 48), c5.adjoint(Z, codes, sc, 48))


@needs
def test_weight_views_and_word_types():
    """Kill C5-K1 class: expert-bank slices (strided), Fortran order and int32 weight words give the same bits."""
    Z, codes, sc16, _ = make(120, 96, 7, seed=21)
    bank_c, bank_s = np.stack([codes, codes ^ 0x11], axis=1), np.stack([sc16, sc16], axis=1)    # (M, E, ...) views
    ref = c5.adjoint(Z, codes, sc16, 96)
    for cd, sc in ((bank_c[:, 0], bank_s[:, 0]), (np.asfortranarray(codes), np.asfortranarray(sc16)),
                   (codes.astype(np.int32), sc16.astype(np.int32))):
        assert same(k.small_adjoint(Z, cd, sc, 96), ref)
        assert same(k.small_forward(c5.rn187(Z[:, :96]), cd, sc), k.small_forward(c5.rn187(Z[:, :96]), codes, sc16))
    with pytest.raises(AssertionError):
        k.small_adjoint(Z, (codes.astype(np.int32) + 256), sc16, 96)


@needs
@pytest.mark.parametrize("in_F", [False, True])
def test_binary64_oracle(in_F):
    """C7 == C5 bits, so the THM-C2 II.3a bound holds; the binary64 path of the same factorisation (C5 adjoint_f64,
    the fp64 reference mode) equals Zbar What to < 1e-11 for Zbar in (1,8,7) (exact products)."""
    Z, codes, sc16, What = make(301, 200, 13, seed=7)
    if in_F:
        Z = c5.rn187(Z)
    X = k.small_adjoint(Z, codes, sc16, 200)
    ref, mag = Z.astype(np.float64) @ What, np.abs(Z.astype(np.float64)) @ np.abs(What)
    assert np.all(np.abs(X - ref) <= ce.c_sbr(301, zbar_is_187=in_F) * mag)
    if in_F:
        assert np.max(np.abs(c5.adjoint_f64(Z, codes, sc16, 200) - ref)) < 1e-11
    Xf = c5.rn187(np.random.default_rng(8).standard_normal((13, 200)).astype(np.float32))   # forward: THM-C2 II.2a
    Zf = k.small_forward(Xf, codes, sc16)
    Wt = (np.repeat(c5.unpack(codes, sc16, 208)[1], 16, axis=1) * c5.unpack(codes, sc16, 208)[0]).astype(np.float64)
    assert np.all(np.abs(Zf - Xf.astype(np.float64) @ Wt[:, :200].T) <= ce.c_saa(208) * (np.abs(Xf) @ np.abs(Wt[:, :200].T)))


@needs
def test_187_parity_production_shape():
    """(1,8,7) operand parity at H = 2880, N_r = 16: same relative L2 error as C5 (identical bits), < 3e-3, and
    better than the materialised (1,8,7) path (THM-C2: SBR ~1.35x tighter)."""
    Z, codes, sc16, What = make(2880, 2880, 16, seed=17)
    X = k.small_adjoint(Z, codes, sc16, 2880)
    ref = Z.astype(np.float64) @ What
    W187 = c5.rn187(What.astype(np.float32))
    Xm = np.matmul(c5.rn187(Z), W187, dtype=np.float32)
    e7, em = np.linalg.norm(X - ref) / np.linalg.norm(ref), np.linalg.norm(Xm - ref) / np.linalg.norm(ref)
    assert same(X, c5.adjoint(Z, codes, sc16, 2880)) and e7 < 3e-3 and e7 < em


# ---------------------------------------------------------------- dispatch on the recorded table (THM-C5 Thm 2) -----------
def _results():
    if not os.path.exists(RESULTS):
        pytest.skip("benchmarks/c7_adjoint/results.json not produced yet")
    return json.load(open(RESULTS))


def test_shipped_constants_match_results():
    r = _results()
    assert abs(k.CAL_REL_ERR - r["calibration_rel_err_e"]) < 1e-3
    for d, f in r["fit"].items():
        for key, v in f.items():
            got = k.CAL[int(d)][key]
            assert np.allclose(got, v, rtol=1e-4, atol=1e-9), (d, key)


def test_dispatch_never_slower_on_recorded_table():
    """At every recorded (d, n, op) cell the path the shipped guarded rule picks was measured no slower than C5."""
    r = _results()
    assert r["dispatch_check"]
    for c in r["dispatch_check"]:
        if LIB is not None:
            assert k.dispatch(c["n"], c["d"], c["op"]) == c["chosen"]
        t = c["c7_ms"] if c["chosen"] == "c7" else c["c5_ms"]
        assert t <= c["c5_ms"], c
        assert t <= k.regret_factor(r["calibration_rel_err_e"]) ** 2 * min(c["c7_ms"], c["c5_ms"]) * (1 + 1e-12)


def test_c7_ranges_are_the_dispatch_set():
    """dispatch is a per-n inequality; c7_ranges lists its C7 set exactly (gaps from the 16-row padding sawtooth), the
    recorded ranges match, and every N_r <= 16 bucket takes C7 for the adjoint and the fused backward."""
    r = _results()
    for d in k.CAL:
        for op in k.PAIRS:
            rng = k.c7_ranges(d, op)
            got = {n for lo, hi in rng for n in range(lo, hi + 1)}
            if LIB is not None:
                assert got == {n for n in range(1, 4 * k.C7_MAX_ROWS) if k.dispatch(n, d, op) == "c7"}
                assert [list(t) for t in rng] == r["c7_ranges"][str(d)][op]
                if op != "forward":
                    assert set(range(1, 17)) <= got


def test_n_table_zero_regression_and_N1024_rows():
    r = _results()
    for tab in ("n_table_uniform", "n_table_sampled", "n_table_zipf"):
        assert all(row["c7_le_c5"] for row in r[tab])
        assert {(row["E"], row["K"]) for row in r[tab] if row["N"] == 1024} == {(E, K) for E in (32, 64, 128, 256)
                                                                              for K in (2, 4, 8)}
