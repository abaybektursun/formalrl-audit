"""Tests for impl/h5_best_of_k_fp4.py (H5 best-of-K block-E2M1) against a naive binary64 oracle built
from the H2 reference (verify/h2_hadamard_e2m1_ref.py). Run: pytest -q verify/test_thm_h5_best_of_k_fp4.py
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "impl")]

import h2_hadamard_e2m1_ref as H  # noqa: E402
import h5_best_of_k_fp4 as M  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402

POOL = tuple(f"{t}/{s}" for t in M.TRANSFORMS for s in M.SCALES)          # 20 = 4 transforms x 5 tokens
SUBSETS = [M.ALL_CANDIDATES, M.EXT8, M.FOUR_OVER_SIX, M.PLAIN_AMAX, M.IF4, M.TWO_BIT,
           ("none/a6", "rht1/a6", "rht1/a4", "rht2/a6"), ("rht2/e8", "none/a6", "rht3/a4", "rht2/i4")]


def rn_sig4(s):
    """Independent E4M3-significand oracle: RNE to 4 significant bits, unbounded exponent."""
    e = np.floor(np.log2(s))
    return np.rint(s / 2.0 ** e * 8.0) / 8.0 * 2.0 ** e


def make(dist, R, n, rng):
    if dist == "gaussian":
        x = rng.standard_normal((R, n))
    elif dist == "t3":
        x = rng.standard_t(3, (R, n))
    elif dist == "outlier":
        x = rng.standard_normal((R, n))
        x[rng.random((R, n)) < 0.01] *= 50.0
    elif dist == "sparse":
        x = np.where(rng.random((R, n)) < 0.05, rng.standard_normal((R, n)), 0.0)
    elif dist == "on_grid":
        x = rng.choice(np.concatenate([-H.GRID, H.GRID]), (R, n)) * 0.75
    else:  # wide dynamic range: per-element exponents over 2^-40 .. 2^40
        x = rng.standard_normal((R, n)) * np.ldexp(1.0, rng.integers(-40, 41, (R, n)))
    return x.astype(np.float32).astype(np.float64)


def oracle(x, b, cands, scale_fmt="fp64"):
    """Naive binary64 reference: every candidate quantized and reconstructed in full with the H2 functions,
    x-domain error on the valid (unpadded) entries, first minimum per block."""
    x = np.asarray(x, dtype=np.float64)
    R, n = x.reshape(-1, x.shape[-1]).shape
    nb = -(-n // b)
    X = np.zeros((R, nb * b))
    X[:, :n] = x.reshape(R, n)
    valid = np.arange(nb * b) < n
    d = M.sign_vectors(b)
    E, XH = [], []
    for c in cands:
        t, sc = c.split("/")
        sg = None if t == "none" else np.tile(d[int(t[3]) - 1], nb)
        Y = X if sg is None else H.rht_blockwise(X, sg, b)
        Yb = Y.reshape(R, nb, b)
        if sc in ("a4", "i4"):                           # H2 has no plain amax/4 mode
            am = np.abs(Yb).max(-1)
            s = np.where(am > 0, np.where(am > 0, am, 1.0) / 4.0, 1.0)
        else:
            s = H.block_scales(Yb, "amax_e8m0" if sc == "e8" else "amax_exact")
        if scale_fmt == "187":
            s = np.asarray(rn_1_8_7(s), dtype=np.float64)
        elif scale_fmt == "e4m3":
            s = rn_sig4(s)
        s = np.where(s > 0, s, 1.0)
        V = Yb / s[..., None]
        if sc[0] == "i":                                 # IF4 INT4 grid: {-7..7} * 6/7, RNE, saturating
            Q = np.sign(V) * np.minimum(np.rint(np.abs(V) * 7.0 / 6.0), 7.0) * (6.0 / 7.0)
        else:
            Q = H.e2m1_round(V)
        Yh = H.dequantize(Q.reshape(R, nb * b), s, b)
        Xh = Yh if sg is None else H.irht_blockwise(Yh, sg, b)
        E.append((np.where(valid, X - Xh, 0.0) ** 2).reshape(R, nb, b).sum(-1))
        XH.append(Xh)
    E, XH = np.stack(E), np.stack(XH)
    j = np.argmin(E, axis=0)
    rec = np.take_along_axis(XH.reshape(len(cands), R, nb, b), j[None, :, :, None], 0)[0].reshape(R, nb * b)
    return X[:, :n], rec[:, :n], E, j


def block_err(x, xh, b):
    R, n = x.shape
    nb = -(-n // b)
    e = np.zeros((R, nb * b))
    e[:, :n] = (x - xh) ** 2
    return e.reshape(R, nb, b).sum(-1), np.pad(x * x, ((0, 0), (0, nb * b - n))).reshape(R, nb, b).sum(-1)


def check_against_oracle(x, b, cands, scale_fmt="fp64"):
    X, rec, E, j = oracle(x, b, cands, scale_fmt)
    codes, s, sel = M.encode(x, b, cands, scale_fmt=scale_fmt)
    xh = M.decode(codes, s, sel, candidates=cands, n=X.shape[1])
    assert xh.shape == X.shape
    eb, nx = block_err(X, xh, b)
    tol = 1e-12 * nx + 1e-300
    assert np.all(eb <= E.min(0) + tol)                   # chosen error == oracle minimum (never above it)
    assert np.all(eb <= E + tol)                          # never worse than every candidate, per block
    assert np.all(eb.sum(-1) <= E.sum(-1) * (1 + 1e-12) + 1e-300)   # ... and per tensor
    same = sel.reshape(j.shape) == j                      # same pick: reconstruction must agree < 1e-11
    d = np.zeros(nx.shape + (b,))                         # per-block max |xh - rec| / ||x_B||
    d.reshape(d.shape[0], -1)[:, :X.shape[1]] = np.abs(xh - rec)
    d = d.max(-1) / (np.sqrt(nx) + 1e-300)
    # an exact RN tie on the INT grid (e.g. v = 27/7 on (1,8,7) inputs) may resolve either way in fp:
    # accepted only if the block error equals the oracle's error for the same candidate (tie-equivalent)
    tie = np.abs(eb - np.take_along_axis(E, sel.reshape((1,) + j.shape).astype(np.int64), 0)[0]) <= tol
    assert np.all(~same | (d < 1e-11) | tie) and np.mean(same & (d >= 1e-11)) < 0.01
    return float(np.mean(~same))                          # different pick only on (near-)equal errors


@pytest.mark.parametrize("b", [16, 32])
@pytest.mark.parametrize("dist", ["gaussian", "t3", "outlier", "sparse", "on_grid", "wide"])
def test_oracle_parity_and_never_worse(b, dist):
    rng = np.random.default_rng(hash((b, dist)) % 2**32)
    for n in (1024, 1000 + b // 2 + 3):                   # divisible and non-divisible (padding)
        x = make(dist, 3, n, rng)
        for cands in SUBSETS:
            assert check_against_oracle(x, b, cands) < 0.02


def test_e4m3_scales_and_int_grid():
    rng = np.random.default_rng(12)
    am = np.abs(rng.standard_normal(20000)) * np.ldexp(1.0, rng.integers(-60, 60, 20000))
    for si in (0, 1):
        s0 = am / (6.0 if si == 0 else 4.0)
        assert np.array_equal(M._scale(am, si, "e4m3"), rn_sig4(s0))
    assert np.allclose(M.GRIDS[1], np.arange(8) * 6 / 7, rtol=0, atol=1e-15) and M.GRIDS[1][-1] == 6.0
    for b in (16, 32):
        for dist in ("gaussian", "t3", "on_grid"):
            x = make(dist, 3, 1031, rng)
            for cands in (M.IF4, M.IF4_46, M.TWO_BIT, M.THREE_BIT):
                check_against_oracle(x, b, cands, scale_fmt="e4m3")


def test_187_inputs_and_scales():
    rng = np.random.default_rng(11)
    for b in (16, 32):
        x = make("gaussian", 4, 2048, rng)
        x187 = np.asarray(rn_1_8_7(x), dtype=np.float64)
        assert np.array_equal(M._rn187(x), np.asarray(rn_1_8_7(x), dtype=np.float64))
        for cands in (M.ALL_CANDIDATES, M.EXT8, M.TWO_BIT):
            check_against_oracle(x187, b, cands)                  # exactness on (1,8,7) inputs
            check_against_oracle(x187, b, cands, scale_fmt="187")  # 2-byte (1,8,7) scales
            nx = np.sum(x * x)
            r64 = np.sum((M.decode(*M.encode(x, b, cands), candidates=cands) - x) ** 2) / nx
            r_in = np.sum((M.decode(*M.encode(x187, b, cands), candidates=cands) - x) ** 2) / nx
            r_s = np.sum((M.decode(*M.encode(x187, b, cands, scale_fmt="187"), candidates=cands) - x) ** 2) / nx
            assert abs(r_in / r64 - 1) < 0.01 and abs(r_s / r64 - 1) < 0.02   # L2 parity vs binary64 path


def test_selector_accounting_and_layout():
    assert [M.selector_bits(K) for K in range(1, 10)] == [0, 1, 2, 2, 3, 3, 3, 3, 4]
    assert M.bits_per_element(16, 2) == 4 + 2.0 + 2 / 16 and M.bits_per_element(32, 3, 1) == 4 + 0.25 + 3 / 32
    side = {M.PLAIN_AMAX: 0, M.FOUR_OVER_SIX: 0, M.IF4: 1, M.IF4_46: 1, M.ROT1_46: 1, M.TWO_BIT: 2,
            M.EXT8: 2, M.ALL_CANDIDATES: 2, M.THREE_BIT: 3}
    assert all(M.side_bits(c) == v for c, v in side.items())
    rng = np.random.default_rng(3)
    x = make("t3", 2, 333, rng)
    for b in (16, 32):
        for cands in SUBSETS:
            codes, s, sel = M.encode(x, b, cands)
            nb = -(-333 // b)
            assert codes.shape == (2, nb * b) and s.shape == sel.shape == (2, nb)
            assert codes.max() < 16 and sel.max() < len(cands) and np.all(s > 0)
            assert M.costs(b, cands)["selector_bits_per_elem"] == M.side_bits(cands) / b
        assert M.choose_K(b, 0.0) == M.FOUR_OVER_SIX and M.choose_K(b, 0.5 / b) == M.FOUR_OVER_SIX
        for bud in (1 / b, 2 / b, 3 / b, 0.25):
            for rob in (True, False):
                c = M.choose_K(b, bud, robust=rob)
                assert set(M.FOUR_OVER_SIX) <= set(c) and M.side_bits(c) / b <= bud + 1e-12
    assert M.choose_K(16, 2 / 16) == M.TWO_BIT and M.choose_K(16, 0.25) == M.TWO_BIT   # 2 bits meet 20%


def test_tiles_and_zero_blocks():
    rng = np.random.default_rng(5)
    x = make("outlier", 3, 1037, rng)
    x[1, 100:400] = 0.0
    for b in (16, 32):
        e1 = M.encode(x, b, POOL, tile_blocks=7)
        e2 = M.encode(x, b, POOL)
        assert all(np.array_equal(a, c) for a, c in zip(e1, e2))
        xh = M.decode(*e1, candidates=POOL, n=1037, tile_blocks=5)
        assert np.all(xh[1, 112:384] == 0.0)
        assert np.array_equal(M.decode(*M.encode(np.zeros((2, 64)), b), n=64), np.zeros((2, 64)))


def test_walsh_related_mask_is_useless_and_designed_masks_are_incoherent():
    from scipy.linalg import hadamard
    rng = np.random.default_rng(9)
    for b in (16, 32):
        d1, d2, d3 = M.sign_vectors(b)
        Hb = hadamard(b)
        for p, q in ((d1, d2), (d1, d3), (d2, d3)):
            assert np.abs(Hb @ (p * q)).max() == (4 if b == 16 else 8)   # bent / plateaued
        w = Hb[5].astype(float)                                          # a Walsh function
        x = make("gaussian", 2, 4096, rng)
        E = M.candidate_sse(x, b, ("rht1/a6", "rht2/a6"), signs=(d1, d1 * w, d3))
        assert np.array_equal(E[0], E[1])                                 # pure permutation of H D1 x


def test_gaussian_constants_monte_carlo():
    rng = np.random.default_rng(1)
    for b, k46, ka6 in ((16, 7.40e-3, 8.863117222184e-3), (32, 9.26e-3, 1.0220448892727e-2)):
        X = rng.standard_normal((1, 1 << 15, b))
        E = M.candidate_sse(X, b, ("none/a6", "none/a4", "rht1/a6", "rht2/a6"))[:, 0] / b
        assert abs(E[0].mean() / ka6 - 1) < 0.03          # H2 quadrature kappa_G(b)
        assert abs(np.minimum(E[0], E[1]).mean() / k46 - 1) < 0.03
        for j in (2, 3):                                  # rotation of iid Gaussian is neutral
            assert abs(E[j].mean() / ka6 - 1) < 0.03


@settings(max_examples=25, deadline=None)
@given(n=st.integers(1, 200), b=st.sampled_from([16, 32]), e=st.integers(-60, 60), seed=st.integers(0, 2**31 - 1))
def test_hypothesis_never_worse(n, b, e, seed):
    rng = np.random.default_rng(seed)
    x = (rng.standard_t(2, (2, n)) * math.ldexp(1.0, e)).astype(np.float32).astype(np.float64)
    check_against_oracle(x, b, POOL[:9] if seed % 2 else M.EXT8)


def _rel(E, cands, pool):
    """Whole-tensor relMSE numerator of the per-block best over cands, from candidate_sse rows of pool."""
    return E[[pool.index(c) for c in cands]].min(0).sum()


def test_kill_h5_1_spike_block_gains_zero():
    """(1, 2^-6, 0, ...) in any position / sign / power-of-two scale: no candidate of the 20 beats four-over-six."""
    rng = np.random.default_rng(21)
    eps = 2.0 ** -6
    for b in (16, 32):
        X = np.zeros((64, b))
        for i in range(64):
            p, q = rng.choice(b, 2, replace=False)
            X[i, p], X[i, q] = rng.choice([-1.0, 1.0]), rng.choice([-1.0, 1.0]) * eps
        X *= np.ldexp(1.0, rng.integers(-30, 30, (64, 1)))
        E = M.candidate_sse(X, b, POOL)[..., 0]
        nx = (X * X).sum(1)
        f46 = E[[POOL.index(c) for c in M.FOUR_OVER_SIX]].min(0)
        assert np.array_equal(f46 / nx, np.full(64, eps ** 2) / (1 + eps ** 2))   # error = eps^2 exactly
        assert np.array_equal(E.min(0), f46)                                         # gain exactly 0 %


def test_kill_h5_3_rounded_scale_selection_never_worse_proxy_can_be():
    rng = np.random.default_rng(23)
    x = rng.standard_normal((16, 4096))
    for b in (16, 32):
        nb = 4096 // b
        base = M.decode(*M.encode(x, b, M.PLAIN_AMAX, scale_fmt="e4m3"), candidates=M.PLAIN_AMAX)
        e_base = ((x - base) ** 2).reshape(16, nb, b).sum(-1)
        for cands in (M.FOUR_OVER_SIX, M.IF4, M.TWO_BIT):                # true error at the STORED scale
            xh = M.decode(*M.encode(x, b, cands, scale_fmt="e4m3"), candidates=cands)
            assert np.all(((x - xh) ** 2).reshape(16, nb, b).sum(-1) <= e_base * (1 + 1e-12))
        Eu = M.candidate_sse(x, b, M.FOUR_OVER_SIX)                       # proxy: decide at unrounded scale,
        Eq = M.candidate_sse(x, b, M.FOUR_OVER_SIX, scale_fmt="e4m3")     # then store the E4M3 scale
        sel = np.where(Eu[1] < Eu[0], Eq[1], Eq[0])
        assert np.mean(sel > Eq[0] * (1 + 1e-12)) > 0.02 and np.max(sel / Eq[0]) > 1.5
    X = 1e-3 * rng.standard_normal((4096, 16))                            # amax proxy on spike + noise blocks
    X[:, 0] += 1.0
    E = M.candidate_sse(X, 16, ("none/a6", "rht1/a6"))[..., 0]
    Y = M._fwht(X * M.sign_vectors(16)[0])
    proxy = np.abs(Y).max(1) < np.abs(X).max(1)                           # "rotate iff amax drops"
    assert proxy.all() and np.where(proxy, E[1], E[0]).sum() > 1.5 * E[0].sum()
    assert E.min(0).sum() <= E[0].sum()


def test_kill_h5_4_scale_rule_costs_zero_side_bits():
    """The decoder ignores the scale rule: collapsing each selector to its (transform, grid) class
    representative decodes bit-identically, so only side_bits(cands) bits per block are stored."""
    rng = np.random.default_rng(24)
    x = make("t3", 4, 2048 + 5, rng)
    for b in (16, 32):
        for cands in (M.ALL_CANDIDATES, M.EXT8, M.TWO_BIT, M.THREE_BIT, POOL):
            pc = M._parse(cands)
            keys = [(t, M.GRID_OF[si]) for t, si in pc]
            reps = sorted({keys.index(k) for k in keys})                  # one representative per class
            cls = np.array([reps.index(keys.index(k)) for k in keys], dtype=np.uint8)
            codes, s, sel = M.encode(x, b, cands)
            full = M.decode(codes, s, sel, candidates=cands, n=x.shape[1])
            red = M.decode(codes, s, cls[sel], candidates=tuple(cands[r] for r in reps), n=x.shape[1])
            assert np.array_equal(full, red) and len(reps) <= 2 ** M.side_bits(cands)
    E = M.candidate_sse(rng.standard_normal((1, 1 << 15, 16)), 16, ("none/a6", "rht1/a6"))[:, 0]
    assert abs(np.mean(E[1] < E[0]) - 0.5) < 4 * math.sqrt(0.25 / (1 << 15))   # rotation bit: fair coin


def test_if4_baseline_gaussian_ratios_and_never_worse():
    """E4M3 scales, iid Gaussian blocks: IF4 ~0.81x, TWO_BIT ~0.66x four-over-six (h5_theory sec. 6:
    7.57 / 6.16 / 6.29 / 5.02 e-3); TWO_BIT is never worse than IF4 per block on any input."""
    rng = np.random.default_rng(25)
    X = rng.standard_normal((1, 1 << 15, 16)) * 2.0 ** rng.random((1, 1 << 15, 1))
    pool = M.THREE_BIT
    E = M.candidate_sse(X, 16, pool, scale_fmt="e4m3")[:, 0]
    k = {n: _rel(E, c, pool) / (X * X).sum() for n, c in
         (("46", M.FOUR_OVER_SIX), ("if4", M.IF4), ("rot", M.ROT1_46), ("two", M.TWO_BIT))}
    for n, ref in (("46", 7.57e-3), ("if4", 6.16e-3), ("rot", 6.29e-3), ("two", 5.02e-3)):
        assert abs(k[n] / ref - 1) < 0.03, (n, k[n])
    assert k["if4"] < k["rot"] and k["two"] / k["if4"] < 0.84 and k["two"] / k["46"] < 0.70
    for dist in ("t3", "outlier", "wide"):
        x = make(dist, 4, 4096, rng)
        e = M.candidate_sse(x, 16, pool, scale_fmt="e4m3")
        two = e[[pool.index(c) for c in M.TWO_BIT]].min(0)
        assert np.all(two <= e[[pool.index(c) for c in M.IF4]].min(0))


def test_verdict_two_bit_target():
    """TWO_BIT (2 side bits = 0.125 bit/elem at b = 16) is >= 20 % below four-over-six on dense laws AND on the
    8-channel x100 outlier tensor (~0.70-0.74x); the 4-rotation E2M1 set EXT8 misses there (~0.89x)."""
    rng = np.random.default_rng(26)
    pool = M.THREE_BIT
    for dist in ("gaussian", "t3", "outlier"):
        x = make(dist, 16, 4096, rng)
        E = M.candidate_sse(x, 16, pool)
        assert _rel(E, M.TWO_BIT, pool) < 0.80 * _rel(E, M.FOUR_OVER_SIX, pool)
    x = rng.standard_normal((64, 4096))
    x[:, rng.choice(4096, 8, replace=False)] *= 100.0
    for sf in ("fp64", "e4m3"):
        E = M.candidate_sse(x, 16, pool, scale_fmt=sf)
        f46 = _rel(E, M.FOUR_OVER_SIX, pool)
        assert _rel(E, M.TWO_BIT, pool) / f46 < 0.78 and _rel(E, M.EXT8, pool) / f46 > 0.85
