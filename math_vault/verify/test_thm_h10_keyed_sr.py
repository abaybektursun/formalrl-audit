"""H10: counter-based (seed, row id, depth, column, stream)-keyed SR to (1,8,7).  Philox KAT; bitwise agreement with
float_formats.sr_1_8_7 given equal noise; exact unbiasedness (enumeration) and the exact k-bit bias law; Monte Carlo
unbiasedness and variance over seeds; bitwise invariance under permutation / compaction / sharding / batch size /
tiling; hash quality; kills; THM-H3 tape bounds with keyed SR; H3 tape inside THM-H9 compaction, bitwise."""
import functools
import os
import sys

import numpy as np
import pytest
from scipy import stats

_D = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(_D, "..", "impl"), _D]
import h10_keyed_sr as ks  # noqa: E402
import h3_stochastic_soft_snell as h3  # noqa: E402
import h9_halting_compaction as h9  # noqa: E402
import h3_precision_checks as pc  # noqa: E402
import h10_stats_checks as C  # noqa: E402
from float_formats import rn_1_8_7, sr_1_8_7  # noqa: E402

MIXERS = ["philox", "splitmix1"]


def edge_values_f32():
    rng = np.random.default_rng(0)
    v = [0.0, -0.0, 1.0, -1.0, 1 + 2 ** -7, 1 + 2 ** -8, 1 + 2 ** -23, 2 - 2 ** -23, 3.1415927, -2.7182817,
         2.0 ** -126, 2.0 ** -133, 2.0 ** -149, 3 * 2.0 ** -149, -1.5 * 2.0 ** -130, 2.0 ** -126 - 2.0 ** -149,
         3.3e38, -3.3e38, 1e-30, 65504.0]
    v += list(rng.standard_normal(40) * np.exp(rng.uniform(-80, 80, 40)))
    return np.array(v, np.float32)


def gap_t(x):
    """(1,8,7) spacing at x and the dropped fraction t (binary64, exact)."""
    ax = np.abs(np.asarray(x, np.float64))
    gap = np.ldexp(1.0, np.maximum(np.frexp(ax)[1] - 1, -126) - 7)
    return gap, ax / gap - np.floor(ax / gap)


class FixedNoise:
    """Stands in for np.random.Generator inside float_formats.sr_1_8_7: hands it prescribed 16-bit noise."""
    def __init__(self, r):
        self.r = r

    def integers(self, lo, hi, size=None, dtype=None):
        return np.broadcast_to(self.r, size).astype(dtype)


# ------------------------------------------------------------------------------------- generator and rounding
def test_philox_known_answer_vectors():
    kat = [((0, 0, 0, 0, 0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
           ((2 ** 32 - 1,) * 6, (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
           ((0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344, 0xA4093822, 0x299F31D0),
            (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1))]
    for args, want in kat:                                     # Random123 kat_vectors, philox4x32_10
        assert [int(v) for v in ks.philox4x32(*args)] == list(want)


def test_philox_lane_layout():
    """Port spec: counter (column block, row id, depth, stream), key (seed lo, seed hi); k <= 16 -> 8 lanes per call,
    lane 2w + h = 16-bit half h of word w; 16 < k <= 32 -> 4 lanes, lane w = word w; noise = top k bits of the lane."""
    seed, rows, c0, W = (5 << 32) | 9, np.array([0, 3, 2 ** 32 - 1]), 13, 29
    for k, L in ((16, 8), (23, 4), (12, 8)):
        cols = c0 + np.arange(W)
        w = ks.philox4x32(cols[None] // L, rows[:, None], 7, 2, 9, 5)
        lane = cols % L
        if L == 8:
            word = np.choose(lane[None] // 2, w)
            want = np.where(lane % 2 == 0, word & 0xFFFF, word >> 16) >> (16 - k)
        else:
            want = np.choose(lane[None], w) >> (32 - k)
        assert np.array_equal(ks.keyed_bits(seed, rows, 7, c0, W, 2, k), want)
    G, cols = np.uint64(0x9E3779B97F4A7C15), c0 + np.arange(W)                 # splitmix1: 4 x 16-bit lanes
    with np.errstate(over="ignore"):
        pack = (rows[:, None].astype(np.uint64) << np.uint64(32)) | np.uint64((7 << 3 | 2) << 16) \
            | (cols[None] // 4).astype(np.uint64)
        h = ks.fmix64(pack * G + ks.fmix64(np.uint64(seed) * G + G))
    want = (h >> (np.uint64(16) * (cols[None] % 4).astype(np.uint64))) & np.uint64(0xFFFF)
    assert np.array_equal(ks.keyed_bits(seed, rows, 7, c0, W, 2, 16, "splitmix1"), want)


@pytest.mark.parametrize("mixer", MIXERS)
def test_bitwise_equal_float_formats_given_same_noise(mixer):
    """k = 16: for the same 16-bit noise the keyed kernel and float_formats.sr_1_8_7 produce identical bits, so the
    two are equal in distribution (same support, same P(up) = f/2^16) once the noise is uniform."""
    x = np.tile(edge_values_f32(), 50)
    r = ks.keyed_bits(5, np.arange(len(x)), 2, 0, 1, mixer=mixer)[:, 0]
    a = ks.round_with_noise(x, r, 16)
    b = sr_1_8_7(x, FixedNoise(r))
    assert np.array_equal(a.view(np.uint32), b.view(np.uint32))
    y = ks.keyed_sr_1_8_7(x, 5, np.arange(len(x)), 2, mixer=mixer)
    assert np.array_equal(y.view(np.uint32), b.view(np.uint32))
    r23 = ks.keyed_bits(5, np.arange(len(x)), 2, 0, 1, kbits=23, mixer=mixer)[:, 0]   # k = 23: top 16 bits decide
    assert np.array_equal(ks.round_with_noise(x, r23, 23), ks.round_with_noise(x, r23 >> 7, 16))


def test_exact_unbiased_fp32_by_enumeration():
    """Thm 1: summing over all 2^16 noise values, the mean of SR(x) equals x exactly for every finite fp32 x
    below the (1,8,7) overflow threshold, including subnormals; support is {RD(x), RU(x)}."""
    x = edge_values_f32()
    x = x[np.abs(x) < 3.38e38]
    r = np.arange(2 ** 16, dtype=np.uint32)
    y = ks.round_with_noise(x[:, None], r[None], 16).astype(np.float64)
    gap, t = gap_t(x)
    lo = np.sign(x) * (np.abs(x.astype(np.float64)) - t * gap)
    assert np.all((y == lo[:, None]) | (y == (lo + np.sign(x) * gap)[:, None]))
    n_up = np.sum(y != lo[:, None], 1)
    assert np.array_equal(n_up, np.round(t * 2 ** 16).astype(int))              # P(up) = f / 2^16 exactly
    assert np.array_equal(lo + np.sign(x) * gap * n_up / 2 ** 16, x.astype(np.float64))
    assert np.all(ks.exact_bias(x, 16) == 0) and np.all(ks.exact_bias(x, 23) == 0)


@pytest.mark.parametrize("kbits", [16, 23])
def test_exact_kbit_bias_law_fp64(kbits):
    """fp64 inputs drop d = 45 bits: P(up) = floor(2^k t)/2^k, bias = -sign(x) gap (t - floor(2^k t) 2^-k), exactly,
    |bias| < 2^-k gap, zero iff 2^k t is an integer.  Checked by enumerating all 2^k noise values."""
    x = np.array([1 + 2.0 ** -30, -(1 + 2.0 ** -9 + 2.0 ** -40), 3.0 + 2.0 ** -20 + 2.0 ** -45, 1 + 2.0 ** -12])
    x = x if kbits == 16 else x[:2]
    r = np.arange(2 ** kbits, dtype=np.float64)
    for xi in x:
        y = ks.round_with_noise(np.full(2 ** kbits, xi), r, kbits).astype(np.float64)
        gap, t = gap_t(xi)
        bias = np.sign(xi) * gap * np.sum(y != y.min() if xi > 0 else y != y.max()) / 2 ** kbits \
            - np.sign(xi) * gap * t
        assert bias == ks.exact_bias(np.float64(xi), kbits) and abs(bias) < 2.0 ** -kbits * gap
    assert ks.exact_bias(np.float64(1 + 2.0 ** -30), 16) == -2.0 ** -23 * 2.0 ** -7   # floor(2^16 t) = 0
    assert ks.exact_bias(np.float64(1 + 2.0 ** -30), 23) == 0                          # 2^23 t = 1
    x32 = edge_values_f32()                                    # fp32-representable fp64 inputs: identical bits
    for k in (16, 23):
        a = ks.keyed_sr_1_8_7(x32, 9, np.arange(len(x32)), 4, kbits=k)
        b = ks.keyed_sr_1_8_7(x32.astype(np.float64), 9, np.arange(len(x32)), 4, kbits=k)
        assert np.array_equal(a.view(np.uint32), b.view(np.uint32))


def test_nonfinite_and_overflow():
    x = np.array([np.inf, -np.inf, np.nan, 3.4e38, -3.4e38], np.float32)
    snan = np.array([0x7F800001, 0xFF80FFFF], np.uint32).view(np.float32)   # payload only in dropped bits
    assert np.all(np.isnan(ks.keyed_sr_1_8_7(snan, 1, [0, 1], 1))) and np.all(np.isnan(ks.round_with_noise(snan, 0)))
    y = ks.keyed_sr_1_8_7(np.tile(x, (4000, 1)), 1, np.arange(4000), 1)
    assert np.all(y[:, 0] == np.inf) and np.all(y[:, 1] == -np.inf) and np.all(np.isnan(y[:, 2]))
    assert set(np.unique(y[:, 3])) <= {np.float32(np.inf), u := ks.u16_to_f32(np.uint16(0x7F7F))} and u in y[:, 3]
    h = ks.keyed_sr_1_8_7(x, 1, np.arange(5), 1, out="u16")
    assert h[2] & 0x7FC0 == 0x7FC0 and np.array_equal(ks.u16_to_f32(h)[[0, 1]], x[[0, 1]])


# ------------------------------------------------------------------------------- Monte Carlo over seeds
@pytest.mark.parametrize("mixer", MIXERS)
@pytest.mark.parametrize("kbits", [16])                  # k = 23 makes identical decisions on fp32 (test above)
def test_unbiased_and_variance_over_seeds(mixer, kbits):
    """Mean over S seeds within 4 SE of x (exact Var = gap^2 t(1-t)), aggregate z within 4; empirical variance
    matches gap^2 t(1-t) and RMS <= u|x| = 2^-8|x| (normal x), the THM-H3 per-step SR bound."""
    rng = np.random.default_rng(1)
    x = (rng.standard_normal(1024) * np.exp(rng.uniform(-5, 5, 1024))).astype(np.float32)
    S = 400
    Y = np.stack([ks.keyed_sr_1_8_7(x[None], s, [17], 3, kbits=kbits, mixer=mixer)[0] for s in range(S)])
    d = Y.astype(np.float64) - x
    gap, t = gap_t(x)
    var = gap ** 2 * t * (1 - t)
    z = d.mean(0) / np.sqrt(var / S + 1e-300)
    assert np.max(np.abs(z[var > 0])) < 5 and abs(d.mean(0).sum() / np.sqrt(var.sum() / S)) < 4
    assert np.all(np.abs(d) < gap)                              # support: the two neighbours
    v = var > 0
    ratio = d[:, v].var(0, ddof=1).sum() / var[v].sum()
    assert abs(ratio - 1) < 4 * np.sqrt(2 / (S - 1) / v.sum()) + 0.02
    assert np.sqrt((d ** 2).mean()) <= 2 ** -8 * np.sqrt((x.astype(np.float64) ** 2).mean())
    assert np.all(var <= gap ** 2 / 4) and np.all(gap <= 2 ** -7 * np.abs(x))


# ------------------------------------------------------------------------------- bitwise invariance
@pytest.mark.parametrize("mixer", MIXERS)
def test_bitwise_invariance_permutation_compaction_shards_batch_tiles(mixer):
    rng = np.random.default_rng(2)
    N, H, off = 301, 77, 1000
    x = rng.standard_normal((N, H)).astype(np.float32)
    ids = rng.choice(10 ** 6, N, replace=False)
    ref = ks.keyed_sr_1_8_7(x, 42, ids, 5, off, mixer=mixer)
    p = rng.permutation(N)                                     # row permutation
    assert np.array_equal(ks.keyed_sr_1_8_7(x[p], 42, ids[p], 5, off, mixer=mixer), ref[p])
    keep = np.flatnonzero(rng.random(N) < 0.37)                # H9 stable gather of survivors
    assert np.array_equal(ks.keyed_sr_1_8_7(x[keep], 42, ids[keep], 5, off, mixer=mixer), ref[keep])
    rows = np.concatenate([ks.keyed_sr_1_8_7(x[a:b], 42, ids[a:b], 5, off, mixer=mixer)   # row shards, batch size
                           for a, b in ((0, 1), (1, 130), (130, 301))])
    cols = np.concatenate([ks.keyed_sr_1_8_7(x[:, a:b], 42, ids, 5, off + a, mixer=mixer)  # tensor-parallel shards
                           for a, b in ((0, 3), (3, 40), (40, 77))], 1)
    assert np.array_equal(rows, ref) and np.array_equal(cols, ref)
    for bm, bn in ((1, 77), (7, 13), (512, 1024)):              # tile shape does not change bits
        assert np.array_equal(ks.keyed_sr_1_8_7(x, 42, ids, 5, off, mixer=mixer, block_m=bm, block_n=bn), ref)
    assert np.array_equal(ks.u16_to_f32(ks.keyed_sr_1_8_7(x, 42, ids, 5, off, out="u16", mixer=mixer)), ref)
    other = [ks.keyed_sr_1_8_7(x, 43, ids, 5, off, mixer=mixer), ks.keyed_sr_1_8_7(x, 42, ids, 6, off, mixer=mixer),
             ks.keyed_sr_1_8_7(x, 42, ids, 5, off, stream=1, mixer=mixer), ks.keyed_sr_1_8_7(x, 42, ids + 1, 5, off,
                                                                                         mixer=mixer)]
    assert all(np.mean(o != ref) > 0.3 for o in other)         # every key field matters
    pos = sr_1_8_7(x[p], np.random.default_rng(0))[np.argsort(p)]
    assert np.mean(pos != sr_1_8_7(x, np.random.default_rng(0))) > 0.3   # position-keyed SR is not invariant


# ------------------------------------------------------------------------------- hash quality
def _u(mixer, kbits, seed, rows, depth, c0, width, stream=0):
    return ks.keyed_bits(seed, rows, depth, c0, width, stream, kbits, mixer).astype(np.float64) / 2 ** kbits


@pytest.mark.parametrize("mixer", MIXERS)
@pytest.mark.parametrize("kbits", [16, 23])
def test_hash_quality(mixer, kbits):
    """Bit balance, lag-1 correlation across columns / rows / depths / streams / seeds, 256-bin chi-square,
    16 x 16 neighbour-pair chi-square (columns and rows), avalanche on each key field."""
    R = np.arange(512)
    b = ks.keyed_bits(7, R, 3, 0, 1024, 0, kbits, mixer)       # 2^19 values
    ones = np.stack([(b >> np.uint32(j)) & 1 for j in range(kbits)]).reshape(kbits, -1).mean(1)
    assert np.max(np.abs(ones - 0.5)) < 5 * 0.5 / np.sqrt(b.size)
    u = b.astype(np.float64) / 2 ** kbits
    n = u.size
    pairs = {"col": (u[:, :-1], u[:, 1:]), "row": (u[:-1], u[1:]),
             "depth": (u, _u(mixer, kbits, 7, R, 4, 0, 1024)), "stream": (u, _u(mixer, kbits, 7, R, 3, 0, 1024, 1)),
             "seed": (u, _u(mixer, kbits, 8, R, 3, 0, 1024)), "lane8": (u[:, 7:1023:8], u[:, 8::8])}
    for name, (a, c) in pairs.items():
        r = np.corrcoef(a.ravel(), c.ravel())[0, 1]
        assert abs(r) < 5 / np.sqrt(a.size), (name, r)
        if name in ("col", "row", "depth"):
            h2 = np.histogram2d(a.ravel(), c.ravel(), bins=16, range=[[0, 1], [0, 1]])[0]
            assert stats.chisquare(h2.ravel()).pvalue > 1e-4, name
    assert stats.chisquare(np.bincount((u.ravel() * 256).astype(int), minlength=256)).pvalue > 1e-4
    assert n == 2 ** 19
    base = ks.keyed_bits(7, R, 3, 0, 64, 0, kbits, mixer)       # avalanche: flip one bit of each key field
    for flip in (lambda: ks.keyed_bits(7 ^ 1 << 33, R, 3, 0, 64, 0, kbits, mixer),
                 lambda: ks.keyed_bits(7, R ^ 1 << 20, 3, 0, 64, 0, kbits, mixer),
                 lambda: ks.keyed_bits(7, R, 3 ^ 1 << 9, 0, 64, 0, kbits, mixer),
                 lambda: ks.keyed_bits(7, R, 3, 0, 64, 1 << 2, kbits, mixer)):
        x = base ^ flip()
        frac = np.mean([(x >> np.uint32(j)) & 1 for j in range(kbits)])
        assert abs(frac - 0.5) < 5 * 0.5 / np.sqrt(x.size * kbits)


@pytest.mark.parametrize("mixer", MIXERS)
def test_h10_stats_battery(mixer):
    """verify/h10_stats_checks.py (h10-stats), the < 3 s subset it recommends: bit balance, lagged axis
    correlations, chi-square, end-to-end check_sr_fn (128 seeds; thresholds scale with n); plus the battery's power.
    The full battery (birthday, collisions, SR coherence over 2048 seeds) ran offline on this impl, both mixers:
    scratch/coord-4/h10-stats/impl_battery*.json, scratch/coord-4/h10-keyed-sr/ib_splitmix1.log."""
    nf = C.adapt_keyed_bits(ks.keyed_bits, 16, mixer)
    sr = functools.partial(ks.keyed_sr_1_8_7, block_m=4096)  # one tile per call (tile shape never changes bits)
    C.check_bit_balance(nf, 16), C.check_axis_correlation(nf, 16), C.check_chi2_bins(nf, 16)
    C.check_sr_fn(C.adapt_keyed_sr(sr, 16, mixer), n_seeds=128)
    s, r, d, c = np.arange(3)[:, None, None], np.arange(40)[None, :, None], 5, np.arange(3, 70)[None, None]
    assert np.array_equal(ks.keyed_noise(s, r, d, c, 0, 16, mixer), nf(s, r, d, c))   # pointwise == tiled
    if mixer == "philox":
        C.selftest_power()


def test_key_limits_raise():
    x = np.zeros((2, 4), np.float32)
    for kw in (dict(row_ids=[0, 2 ** 32], depth=1), dict(row_ids=[0, 1], depth=2 ** 13, mixer="splitmix1"),
               dict(row_ids=[0, 1], depth=1, stream=8, mixer="splitmix1"),
               dict(row_ids=[0, 1], depth=1, col_offset=2 ** 18 - 3, mixer="splitmix1"),
               dict(row_ids=[-1, 1], depth=1)):
        with pytest.raises(ValueError):
            ks.keyed_sr_1_8_7(x, 0, **kw)
    with pytest.raises(ValueError):                            # out-of-range streams would alias (16 | s == s)
        ks.keyed_bits(0, np.arange(4), 2, 9, 1, 16, 16, "splitmix1")
    ks.keyed_sr_1_8_7(x, 0, [0, 2 ** 32 - 1], 2 ** 13 - 1, 2 ** 18 - 4, stream=7, mixer="splitmix1")
    ks.keyed_sr_1_8_7(np.zeros((2, 6656), np.float32), 0, [0, 1], 47, mixer="splitmix1")   # production H fits


# ------------------------------------------------------------------------------- kills
def test_kill_stream_reuse_and_seed_reuse():
    """H10-K1: two tensors rounded at the same (row, depth) with one stream share noise (corr = 1).
    H10-K2: a seed reused across steps freezes the noise: a constant input never averages out.
    H10-K4: without depth in the key, the errors of P stages add coherently (variance x P, not x 1)."""
    na, nb = (ks.keyed_bits(1, np.arange(64), 2, 0, 256, s) for s in (0, 0))
    assert np.array_equal(na, nb)
    assert abs(np.corrcoef(na.ravel(), ks.keyed_bits(1, np.arange(64), 2, 0, 256, 1).ravel())[0, 1]) < 0.02
    P, n = 48, 4096                                            # H10-K4: depth dropped from the key
    up_keyed = np.stack([ks.keyed_bits(9, np.arange(n), l, 0, 1)[:, 0] >= 2 ** 15 for l in range(P)])
    up_nodep = np.stack([ks.keyed_bits(9, np.arange(n), 0, 0, 1)[:, 0] >= 2 ** 15 for l in range(P)])
    var = lambda up: np.var(up.sum(0) - P / 2) / (P / 4)       # summed error over depths, t = 1/2, unit gap
    assert abs(var(up_keyed) - 1) < 0.15 and var(up_nodep) > 0.8 * P    # coherent: variance x P
    x = np.full((1, 4096), 1 + 2 ** -8, np.float32)            # t = 1/2 everywhere
    fixed = np.mean([ks.keyed_sr_1_8_7(x, 5, [0], 1) for _ in range(64)], 0)
    folded = np.mean([ks.keyed_sr_1_8_7(x, 5 + (step << 40), [0], 1) for step in range(64)], 0)
    gap = 2.0 ** -7
    assert np.max(np.abs(fixed - x)) == gap / 2                # per element: 0 or 1 gap, never averaged
    assert np.max(np.abs(folded - x)) < 5 * gap / 2 / 8


# ------------------------------------------------------------------------------- THM-H3 tape with keyed SR
def keyed_st(monkeypatch, row_ids, P, seed, kbits=16):
    """Route h3.soft_snell's SR stores through keyed SR.  Call order there: (W_P, Z_P), then (W_l, Z_l) for
    l = P-1 .. 1, so call c has depth P - c // 2 and stream tape_W / tape_Z."""
    calls = [0]

    def st(x, gen):
        c = calls[0]
        calls[0] += 1
        s = ks.STREAMS["tape_W"] if c % 2 == 0 else ks.STREAMS["tape_Z"]
        return ks.keyed_sr_1_8_7(x, seed, row_ids, P - c // 2, 0, kbits, s)
    monkeypatch.setattr(h3, "sr_1_8_7", st)
    return calls


@pytest.mark.parametrize("P", [8, 16, 48])
def test_h3_rigorous_bounds_hold_with_keyed_sr(monkeypatch, P):
    """THM-H3 Thm 4 deterministic running bounds (bound_Z / bound_W, mode "sr") hold for keyed SR: same support."""
    ell, beta, lam0 = pc.instances(P)
    ref, okZ = pc.reference(ell, beta, lam0), pc.guard_Z(ell, beta, lam0)
    for store, (EW, Ea) in (("f187Z", pc.bound_Z(ref, "sr")[:2]), ("f187W", pc.bound_W(ref, "sr"))):
        keyed_st(monkeypatch, np.arange(len(ell)), P, 11)
        W, _, A = h3.soft_snell(ell, beta, lam0, np.float32, store, "sr")
        ok = okZ if store == "f187Z" else np.ones_like(okZ)
        ea = np.abs(A.astype(np.float64) - ref["a"])
        eW = np.abs((W.astype(np.float64) - ref["m"] - ref["w"]) / ref["b"])
        fin = 2 * h3.U32 * (np.abs(W) + np.abs(ref["m"])) / ref["b"]
        assert np.all(ea[ok] <= Ea[ok]) and np.all(eW[ok] <= EW[ok] + fin[ok])


@pytest.mark.parametrize("dtype,kbits", [(np.float32, 16), (np.float64, 23)])
def test_h3_batch_mean_unbiased_and_tape_invariant(monkeypatch, dtype, kbits):
    """8192 identical tokens (THM-H3 setting): keyed-SR Z~_1 averages to the exact Z_1 within 4 SE; batch-mean
    logit bias < 0.2 x RN; the stored tape is bitwise invariant under row permutation and sharding."""
    ell = np.tile(0.5 + 2 * 0.7 ** np.arange(1, 49) + 0.01 * np.sin(np.arange(48)), (8192, 1))
    ids = np.arange(8192)
    Z1 = np.exp(-(h3.soft_snell(ell[:1], 0.05, 0.3)[0][0, 0] - ell.min()) / 0.05)
    keyed_st(monkeypatch, ids, 48, 2026, kbits)
    W, _, A = h3.soft_snell(ell, 0.05, 0.3, dtype, "f187Z", "sr")
    z = np.exp(-(W[:, 0].astype(np.float64) - ell.min()) / 0.05)
    assert abs(z.mean() - Z1) <= 4 * z.std(ddof=1) / np.sqrt(len(z)) and z.std() > 0
    a_rn, a_ex = h3.soft_snell(ell, 0.05, 0.3, dtype, "f187Z", "rn")[2], h3.soft_snell(ell[:1], 0.05, 0.3)[2]
    bias = lambda a: np.abs(a.astype(np.float64).mean(0) - a_ex).max()     # fp64 mean (fp32 sums drift ~7e-4)
    assert bias(A) < 0.06 * bias(a_rn) and bias(A) < 2.5e-4
    p = np.random.default_rng(4).permutation(8192)[:3000]
    keyed_st(monkeypatch, ids[p], 48, 2026, kbits)
    Ap = h3.soft_snell(ell[p], 0.05, 0.3, dtype, "f187Z", "sr")[2]
    assert np.array_equal(Ap, A[p])


def test_h3_sr_rms_bound_preserved(monkeypatch):
    """THM-H3 Thm Z2 RMS bound V_1 (v = 2^-16) for the keyed tape over 48 seeds, zero mean within 4 RMS/sqrt(T)."""
    for P in (8, 48):
        ell, beta, lam0 = pc.instances(P, n_per=1, seed=3)
        ok = pc.guard_Z(ell, beta, lam0)
        ell, beta, lam0 = ell[ok], beta[ok], lam0[ok]
        ref = pc.reference(ell, beta, lam0)
        T, rho = 48, []
        for s in range(T):
            keyed_st(monkeypatch, np.arange(len(ell)), P, 1000 + s)
            W = h3.soft_snell(ell, beta, lam0, np.float32, "f187Z", "sr")[0]
            rho.append(np.exp(-(W[:, 0].astype(np.float64) - ref["m"][:, 0]) / ref["b"][:, 0] - ref["logZ"][:, 0]) - 1)
        rho, v = np.array(rho), 2.0 ** -16
        V = np.full(len(ell), v)
        for l in range(P - 2, -1, -1):
            V = v + (1 + v) * (1 - ref["lam"][:, l]) ** 2 * V
        slack = pc.bound_Z(ref, "f32")[2][:, 0] + 4 * h3.U32 * np.abs(ref["m"][:, 0]) / ref["b"][:, 0]
        rms = np.sqrt((rho ** 2).mean(0))
        assert np.all(rms <= 1.2 * np.sqrt(V) + slack)
        assert np.all(np.abs(rho.mean(0)) <= 4 * rms / np.sqrt(T) + slack + 2 * V)


# ------------------------------------------------------------------------------- integration with THM-H9
SEED, BETA, LAM0 = 77, 0.5, 0.3


def tile_keyed(xt, valid, blk, gw, mode, bn, bk, row_ids=None, slots=None, depth=0, key="row", **kw):
    """H9 tile body with every stored value keyed-SR rounded: hidden h (stream 0), residual y (stream 1) and the
    forward soft-Snell partition tape F_l = F_{l-1} + p0(l) e^{-ell_l/beta} (last state column, stream tape_F),
    ell_l = |y|^2/H by a fixed-order MMA.  key="slot" keys by buffer position instead (negative control)."""
    k = (row_ids if key == "row" else slots).astype(np.int64)
    W1, b1, W2, b2 = blk
    H = xt.shape[1] - 1
    h = ks.keyed_sr_1_8_7(np.tanh(h9.gemm_tile(xt[:, :H], W1, bn, bk) + b1), SEED, k, depth, 0, 16, 0)
    y = ks.keyed_sr_1_8_7(xt[:, :H] + (h9.gemm_tile(h, W2, bn, bk) + b2), SEED, k, depth, 0, 16, 1)
    ell = h9.gemm_tile(y * y, np.full((H, 1), 1.0 / H, np.float32), bn, bk)[:, 0]
    p0 = np.float32(LAM0 * (1 - LAM0) ** (depth - 1))
    F = ks.keyed_sr_1_8_7(xt[:, H] + p0 * np.exp(-ell / np.float32(BETA)), SEED, k, depth, H, 16,
                          ks.STREAMS["tape_F"])
    out = np.concatenate([y, F[:, None]], 1)
    return out, h9.gemm_tile(y, gw[:H, None], bn, bk)[:, 0]


def tile_keyed_slot(*a, **kw):
    return tile_keyed(*a, **kw, key="slot")


def test_h3_tape_in_h9_compacted_run_bitwise():
    rng = np.random.default_rng(5)
    N, H, F, P = 301, 48, 72, 6
    x = np.concatenate([rng.standard_normal((N, H)), np.zeros((N, 1))], 1)
    blocks = [(rng.standard_normal((H, F)) / np.sqrt(H), 0.1 * rng.standard_normal(F),
               0.5 * rng.standard_normal((F, H)) / np.sqrt(F), 0.1 * rng.standard_normal(H)) for _ in range(2)]
    gate = (np.r_[rng.standard_normal(H) / np.sqrt(H), 0.0], np.linspace(-2.0, 1.0, P), 13)
    kw = dict(bn=32, bk=16)
    for scan in ("lookback", "two_level"):
        a = h9.run_adaptive_depth(x, blocks, gate, P, 32, True, "f187", scan, tile_fn=tile_keyed, **kw)
        b = h9.run_adaptive_depth(x, blocks, gate, P, 32, False, "f187", scan, tile_fn=tile_keyed, **kw)
        assert np.array_equal(a[0].view(np.uint32), b[0].view(np.uint32)) and np.array_equal(a[1], b[1])
        assert len(np.unique(a[1])) >= 4 and a[2]["tiles"][1:].sum() < b[2]["tiles"][1:].sum()
        assert np.all(a[0][:, H] > 0) and np.array_equal(rn_1_8_7(a[0]), a[0])   # tape stored in (1,8,7)
    a = h9.run_adaptive_depth(x, blocks, gate, P, 32, True, "f187", tile_fn=tile_keyed_slot, **kw)
    b = h9.run_adaptive_depth(x, blocks, gate, P, 32, False, "f187", tile_fn=tile_keyed_slot, **kw)
    assert np.mean(np.any(a[0].view(np.uint32) != b[0].view(np.uint32), 1)) > 0.2
