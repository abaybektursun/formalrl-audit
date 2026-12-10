"""Gate tests for impl/i3_fp8_replay_and_fused_norm.py against the table oracle verify/i3_fp8_ref.py,
the independent generic rounder verify/g_storage_formats.py, binary64 and mpmath references. Runtime < 20 s."""
import ast
import inspect
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "impl"))
import i3_fp8_ref as R  # noqa: E402
import i3_fp8_replay_and_fused_norm as I  # noqa: E402
import g_storage_formats as G  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402

U32 = 2.0 ** -24


def test_lut_is_the_256_code_table():
    T = R.e4m3_decode_table()
    assert np.array_equal(np.isnan(T), np.isnan(I.E4M3_LUT)) and np.sum(np.isnan(T)) == 2
    fin = ~np.isnan(T)
    assert np.array_equal(T[fin], I.E4M3_LUT[fin].astype(np.float64))
    assert T[0x7E] == 448.0 and T[0x01] == 2.0 ** -9 and T[0x08] == 2.0 ** -6


def test_encode_roundtrip_all_finite_codes():
    codes = np.array([c for c in range(256) if c not in (0x7F, 0xFF)], dtype=np.uint8)
    back = I._encode(I.E4M3_LUT[codes], "rn", None)
    assert np.array_equal(back, codes)
    back_sr = I._encode(I.E4M3_LUT[codes], "sr", np.random.default_rng(0))   # on-grid values are fixed points of SR
    assert np.array_equal(back_sr, codes)


def test_rn_ties_boundaries_random_vs_oracles():
    pts = R.tie_and_boundary_points()
    pts = pts[np.abs(pts) <= 448].astype(np.float32)
    rng = np.random.default_rng(1)
    rnd = np.concatenate([rng.standard_normal(200000) * 60, rng.uniform(-448, 448, 200000),
                          np.ldexp(rng.uniform(-1, 1, 100000), rng.integers(-16, -5, 100000))]).astype(np.float32)
    rnd187 = rn_1_8_7(rnd)
    for v in (pts, rnd, rnd187[np.abs(rnd187) <= 448]):
        c = I._encode(v, "rn", None)
        assert np.array_equal(c, R.rn_e4m3_codes(v.astype(np.float64)))
        assert np.array_equal(I.E4M3_LUT[c].astype(np.float64), G.rn_e4m3(v.astype(np.float64)))


class _AllR:
    """Fake generator: returns every 16-bit random integer once, so averaging is the exact expectation."""
    def integers(self, lo, hi, size, dtype):
        return np.arange(hi, dtype=dtype).reshape(size)


@pytest.mark.parametrize("x", [0.3, -1.7, 3.1e-3, 447.0, 225.5, -2.0 ** -8 * 1.4375, 5.0, 2.0 ** -7 * 1.75])
def test_sr_exactly_unbiased_for_187_inputs(x):
    x = float(rn_1_8_7(np.float32(x)))
    v = np.full(1 << I.SR_BITS, x, dtype=np.float32)
    vals = I.E4M3_LUT[I._encode(v, "sr", _AllR())].astype(np.float64)
    lo, hi, p = R.sr_e4m3_bracket(x)
    assert set(np.abs(vals)) <= {float(lo), float(hi)}
    assert math.fsum(vals) / vals.size == x                              # exact expectation, exact equality
    mean, var = R.sr_e4m3_expectation(x)
    assert mean == x and abs(np.var(vals) - var) <= 1e-15 * max(var, 1.0)


@pytest.mark.parametrize("H", [2048, 2880, 130, 127, 1])
def test_block_codec_vs_binary64_oracle(H):
    rng = np.random.default_rng(H)
    N = 37
    x = rng.standard_t(3, (N, H)) * np.exp(rng.uniform(-30, 30, (N, 1)))
    x[:, ::7] *= 40.0                                                # outlier channels
    x[3] = 0.0                                                       # all-zero row
    x = rn_1_8_7(x.astype(np.float32))
    pack = I.compress(x, rounding="rn")
    xh = I.decompress(pack)
    q, s = R.quantize_ref(x.astype(np.float64))
    xr = R.dequantize_ref(q, s)
    assert np.array_equal(xh.astype(np.float64), xr)                 # bit-exact against the binary64 oracle
    assert np.array_equal(I.decompress(pack, out="187"), xh)         # exactly materialisable in (1,8,7)
    assert np.array_equal(np.ldexp(1.0, pack["scale"].astype(int)), s)
    assert pack["codes"].nbytes + pack["scale"].nbytes == I.packed_bytes(N, H)
    sfull = np.repeat(s, 128, axis=1)[:, :H]
    err = np.abs(xh - x.astype(np.float64))
    normal = np.abs(x) >= 2.0 ** -6 * sfull
    assert np.all(err[normal] <= 2.0 ** -4 * np.abs(x[normal]))
    assert np.all(err[~normal] <= 2.0 ** -10 * sfull[~normal])
    pf = I.compress(x, rounding="rn", scale="fp32")                  # comparison mode: close, not exact
    rel = np.linalg.norm(I.decompress(pf) - x) / max(np.linalg.norm(x), 1e-300)
    assert rel < 0.05


def test_sr_codec_unbiased_monte_carlo():
    rng = np.random.default_rng(5)
    x = rn_1_8_7((rng.standard_normal((64, 2880)) * 3).astype(np.float32))
    mean, var = R.sr_e4m3_expectation(x.astype(np.float64) / np.repeat(R.block_scales_ref(x), 128, axis=1)[:, :2880])
    M = 64
    acc = np.zeros(x.shape)
    for k in range(M):
        acc += I.decompress(I.compress(x, rounding="sr", seed=k))
    s = np.repeat(R.block_scales_ref(x), 128, axis=1)[:, :2880]
    z = (acc / M - x) / np.sqrt(var * s * s / M + 1e-300)
    assert np.all(mean * s == x) and abs(np.mean(z)) < 0.05 and np.std(z[var > 0]) < 1.1


def test_guard_and_raw_path_bit_identical():
    x = np.random.default_rng(2).standard_normal((1024, 2048)).astype(np.float32)
    slow = 2e-8                                                       # measured-host-like codec cost per element
    assert not I.compress_pays(1024, 2048, codec_s_per_elem=slow)
    tag, payload = I.save_for_replay(x, codec_s_per_elem=slow)
    assert tag == "raw" and np.array_equal(I.load_for_replay((tag, payload)), rn_1_8_7(x))
    assert I.compress_pays(1024, 2048) and I.compress_pays(8, 128, capacity_bound=True)
    assert not I.compress_pays(1, 1)


def _arrays_cases(rng):
    base = [rng.standard_normal((300, 77)), rng.standard_normal(1), np.zeros(0), np.zeros((5, 5)),
            rng.standard_t(2, 20000)]
    yield "plain", [a.astype(np.float32) for a in base]
    yield "huge", [(a * 1e30).astype(np.float32) for a in base]          # naive sum of squares overflows
    yield "tiny", [(a * 1e-30).astype(np.float32) for a in base]         # naive sum of squares underflows
    yield "mixed", [np.float32(3e38) * np.ones(3, np.float32), (base[0] * 1e-40).astype(np.float32),
                    rn_1_8_7(base[4].astype(np.float32))]
    yield "subnormal", [np.full(9000, 1e-45, np.float32), np.full(10, 3e-44, np.float32)]
    yield "ones_2^25", [np.ones(1 << 25, np.float32)]                    # sequential fp32 stalls at 2^24 (KILL-I3-4)


def _norm_bound(arrs):
    """Theorist bound ((1 + d_tile + d_tree)/2 + 1) u with u = 2^-24 (notes/coord-4/i3_theory.md)."""
    tiles = sum(-(-a.size // I.NORM_TILE) for a in arrs)
    d_tile, d_tree = int(math.log2(I.NORM_TILE)), max(0, (max(tiles, 1) - 1).bit_length())
    return ((1 + d_tile + d_tree) / 2 + 1) * U32, d_tree


def test_global_norm_safe_and_within_theorist_bound():
    rng = np.random.default_rng(3)
    for name, arrs in _arrays_cases(rng):
        E, Q, norm, finf = I.global_norm(arrs)
        ref = R.l2_norm_ref64(arrs)
        bound, _ = _norm_bound(arrs)
        got = math.sqrt(float(Q)) * 2.0 ** int(E) if float(Q) > 0 else 0.0
        assert not finf and abs(got - ref) <= bound * ref, (name, got, ref, bound)
        if ref < 3e38:
            assert abs(float(norm) - ref) <= (bound + U32) * ref + 1.5e-45
    small = [np.array([1e-20, 3e-21, -7e-22], np.float32), np.array([2.5e18], np.float32)]
    E, Q, _, _ = I.global_norm(small)
    mp = float(R.l2_norm_mp(small))
    assert abs(math.sqrt(float(Q)) * 2.0 ** int(E) - mp) <= _norm_bound(small)[0] * mp


def test_monoid_order_bound_and_bitwise_determinism():
    rng = np.random.default_rng(4)
    arrs = [(rng.standard_normal(rng.integers(1, 30000)) * 10.0 ** rng.integers(-20, 20)).astype(np.float32) for _ in range(9)]
    e = np.concatenate([I.ssq_leaves(a)[0] for a in arrs])
    q = np.concatenate([I.ssq_leaves(a)[1] for a in arrs])
    E0, Q0 = I.ssq_combine(e, q)
    E0b, Q0b = I.ssq_combine(e.copy(), q.copy())
    assert E0 == E0b and Q0.tobytes() == Q0b.tobytes()                  # fixed tree: bitwise reproducible
    ref2 = R.l2_norm_ref64(arrs) ** 2 / 4.0 ** int(E0)
    bound, d_tree = _norm_bound(arrs)
    for _ in range(5):
        p = rng.permutation(e.size)
        cut = int(rng.integers(1, e.size))
        Ea, Qa = I.ssq_combine(e[p[:cut]], q[p[:cut]])
        Eb, Qb = I.ssq_combine(e[p[cut:]], q[p[cut:]])
        E1, Q1 = I.ssq_combine(np.array([Ea, Eb]), np.array([Qa, Qb], np.float32))
        assert E1 == E0 and abs(float(Q1) - ref2) <= (2 * bound + 4 * U32) * ref2   # squared-norm form, extra level


def test_kill_i3_4_zero_array_overflow_underflow_inf():
    rng = np.random.default_rng(8)
    g = [rng.standard_normal(1000).astype(np.float32), np.zeros(10, np.float32), np.zeros(0, np.float32)]
    out, norm, (m, ex), finf = I.clip_grads(g, max_norm=1.0)
    assert np.isfinite(norm) and not finf and abs(float(norm) - R.l2_norm_ref64(g)) <= 1e-6 * float(norm)
    assert all(np.all(np.isfinite(o)) for o in out) and abs(R.l2_norm_ref64(out) - 1.0) < 1e-5
    out, norm, (m, ex), finf = I.clip_grads([np.full(4, 2e19, np.float32)], max_norm=1.0)   # norm 4e19: fp32 x^2 overflows
    assert abs(float(norm) - 4e19) <= 1e-6 * 4e19 and np.allclose(out[0], 0.5, rtol=1e-6)    # not zeroed
    _, _, norm, _ = I.global_norm([np.full(1000, 1e-23, np.float32)])                      # fp32 x^2 underflows
    assert abs(float(norm) - math.sqrt(1000) * 1e-23) <= 1e-6 * float(norm)
    for bad in (np.inf, -np.inf, np.nan):
        out, norm, _, finf = I.clip_grads([np.array([bad, 1.0], np.float32), np.ones(3, np.float32)], max_norm=1.0)
        assert finf and not np.isfinite(norm) and all(np.array_equal(o, np.zeros_like(o)) for o in out)  # skip, no NaN


def test_clip_exact_paths():
    rng = np.random.default_rng(6)
    arrs = [rng.standard_normal((128, 33)).astype(np.float32), rng.standard_normal(1000).astype(np.float32)]
    out, norm, (m, ex), _ = I.clip_grads(arrs, max_norm=1e6)
    assert m == 1 and ex == 0 and all(np.array_equal(a, b) for a, b in zip(out, arrs))       # unclipped: bit-identical
    out, norm, (m, ex), _ = I.clip_grads(arrs, max_norm=1.0)
    c = 1.0 / (R.l2_norm_ref64(arrs) + 1e-6)
    bc = _norm_bound(arrs)[0] + U32                                                          # theorist: ((d+1)/2 + 2) u
    assert abs(float(m) * 2.0 ** int(ex) - c) <= bc * c
    for a, b in zip(out, arrs):
        assert np.max(np.abs(a - c * b.astype(np.float64)) / np.abs(c * b.astype(np.float64))) <= bc + U32
    big = [np.full(4096, 3e38, np.float32), np.full(7, -1e38, np.float32)]                  # norm overflows binary32
    out, norm, (m, ex), finf = I.clip_grads(big, max_norm=2.0)
    assert not finf and np.isinf(norm) and np.all(np.isfinite(out[0])) and abs(R.l2_norm_ref64(out) - 2.0) < 1e-5
    out187, _, _, _ = I.clip_grads([rn_1_8_7(a) for a in arrs], max_norm=1.0, out_187=True)
    assert all(np.array_equal(o, rn_1_8_7(o)) for o in out187)
    tiny = [np.full(100, 1e-44, np.float32)]
    out, norm, (m, ex), _ = I.clip_grads(tiny, max_norm=1.0)
    assert m == 1 and ex == 0 and np.array_equal(out[0], tiny[0])


def test_kill_i3_3_sr_default_and_rn_bias_does_not_average():
    assert inspect.signature(I.compress).parameters["rounding"].default == "sr"
    assert inspect.signature(I.save_for_replay).parameters["rounding"].default == "sr"
    for N in (128, 4096):
        blk = np.zeros((N, 128), np.float32)
        blk[:, 2] = 448.0
        blk[:, 1] = np.nextafter(np.float32(1.0625), np.float32(0))      # just below the 1 | 1.125 midpoint
        rn = I.decompress(I.compress(blk, rounding="rn"))[:, 1].astype(np.float64)
        sr = I.decompress(I.compress(blk, seed=N))[:, 1].astype(np.float64)
        true = float(blk[:, 1].astype(np.float64).sum())
        assert abs(rn.sum() - true) / true > 0.058                       # RN: 5.88% at every N
        assert abs(sr.sum() - true) / true < 6 * 0.0625 / math.sqrt(N)  # SR: zero-mean, shrinks like 1/sqrt(N)
        mean, _ = R.sr_e4m3_expectation(blk[:, 1].astype(np.float64))
        assert np.all(mean == blk[:, 1])                                 # exactly unbiased in expectation


def test_kill_i3_2_ceil_pow2_no_floor_clip_and_neither_scale_dominates():
    c = np.r_[511.0, np.ones(127)].astype(np.float32)[None, :]
    xh = I.decompress(I.compress(c, rounding="rn"))
    assert abs(xh[0, 0] - 511) / 511 < 0.003                             # OCP floor rule would clip to 448 (12.3%)
    rng = np.random.default_rng(9)
    x = (rng.standard_t(2, (64, 2880)) * np.exp(rng.uniform(-20, 20, (64, 1)))).astype(np.float32)
    k = I.compress(x)["scale"].astype(np.float64)
    amax = np.abs(np.pad(x, ((0, 0), (0, 23 * 128 - 2880)))).reshape(64, 23, 128).max(2)
    assert np.all(amax <= 448 * 2.0 ** k) and np.all(amax > 224 * 2.0 ** k)
    rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
    a = (np.tile([448, 416, 384, 352, 320, 288, 256, 240], 16) / 3.0).astype(np.float32)[None, :]
    b = np.tile([1, 1.125, 1.25, 1.5], 32).astype(np.float32)[None, :]
    q = lambda v, sc: I.decompress(I.compress(v, rounding="rn", scale=sc)).astype(np.float64)
    assert rel(q(a, "fp32"), a) < 1e-6 < 1e-2 < rel(q(a, "pow2"), a)
    assert rel(q(b, "pow2"), b) == 0 < 1e-2 < rel(q(b, "fp32"), b)


def test_kill_i3_1_drift_statement_and_values():
    doc = I.__doc__
    assert "ONLY IN EXPECTATION UNDER SR" in doc and "coherent" in doc
    rng = np.random.default_rng(10)
    A = rn_1_8_7(rng.standard_normal((1024, 512)).astype(np.float32)).astype(np.float64)
    G = rng.standard_normal((1024, 128))
    g = A.T @ G
    d_rn = np.linalg.norm(I.decompress(I.compress(A, rounding="rn")).astype(np.float64).T @ G - g) / np.linalg.norm(g)
    assert 2e-2 < d_rn < 3e-2                                            # RN incoherent drift about 2.6e-2 (not < 1e-3)
    s = np.repeat(R.block_scales_ref(A), 128, axis=1)
    mean, _ = R.sr_e4m3_expectation(A / s)
    assert np.array_equal(mean * s, A)                                   # E[dW_SR] = dW exactly
    A2 = rn_1_8_7((1 + 0.3 * rng.standard_normal((2048, 1024))).astype(np.float32)).astype(np.float64)
    G2 = 1 + 0.01 * rng.standard_normal((2048, 4))
    g2 = A2.T @ G2
    d2 = np.linalg.norm(I.decompress(I.compress(A2, rounding="rn")).astype(np.float64).T @ G2 - g2) / np.linalg.norm(g2)
    assert d2 < 1.5e-3 and d2 < d_rn / 15          # coherent: RN about 1e-3 (hunter, real scale: 9.2e-4; pow2: 1.2e-3)
    A2r = I.decompress(I.compress(A2, rounding="rn", scale="fp32")).astype(np.float64)
    assert np.linalg.norm(A2r.T @ G2 - g2) / np.linalg.norm(g2) < 1e-3


def test_theorist_block_constants():
    worst_real = 127 * 256 / (448 ** 2 + 127 * 272 ** 2)                 # 0.0033878411, block (448, 272 x 127)
    worst_pow2 = (1 / 17) ** 2                                           # 0.0034602076, constant block at 272 s
    blk = np.r_[448.0, np.full(127, 272.0)].astype(np.float32)[None, :]
    e = I.decompress(I.compress(blk, rounding="rn", scale="fp32")) - blk
    assert abs(np.sum(e.astype(np.float64) ** 2) / np.sum(blk.astype(np.float64) ** 2) - worst_real) < 1e-12
    cst = np.full((1, 128), 272.0, np.float32)
    e = I.decompress(I.compress(cst, rounding="rn")) - cst
    assert abs(np.sum(e.astype(np.float64) ** 2) / np.sum(cst.astype(np.float64) ** 2) - worst_pow2) < 1e-12
    rng = np.random.default_rng(11)
    x = rng.standard_normal((2048, 512))
    for sc, kappa, worst in (("pow2", 7.03e-4, worst_pow2), ("fp32", 6.62e-4, 0.0033902)):
        xh = I.decompress(I.compress(x.astype(np.float32), rounding="rn", scale=sc)).astype(np.float64)
        x32 = x.astype(np.float32).astype(np.float64)
        blk_ratio = (np.sum(((xh - x32) ** 2).reshape(-1, 128), 1) / np.sum((x32 ** 2).reshape(-1, 128), 1))
        assert blk_ratio.max() <= worst and abs(np.sum((xh - x32) ** 2) / np.sum(x32 ** 2) / kappa - 1) < 0.03
        xs = I.decompress(I.compress(x.astype(np.float32), seed=1, scale=sc)).astype(np.float64)
        assert abs(np.sum((xs - x32) ** 2) / np.sum(x32 ** 2) / (2 * kappa) - 1) < 0.04       # SR about 2x RN


def test_no_host_sync_branches():
    """Branches may only test static configuration / sizes, never array values; no scalar extraction calls."""
    static = {"out_187"}
    for fn in (I.tree_sum, I.ssq_leaves, I.ssq_combine, I.clip_coefficient, I.global_norm, I.clip_grads):
        tree = ast.parse(inspect.getsource(fn).strip())
        for node in ast.walk(tree):
            if isinstance(node, (ast.If, ast.While, ast.IfExp)):
                names = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
                assert names <= static, (fn.__name__, names)
            if isinstance(node, ast.Call):
                name = getattr(node.func, "attr", getattr(node.func, "id", ""))
                assert name not in ("item", "float", "int", "tolist", "bool"), (fn.__name__, name)
