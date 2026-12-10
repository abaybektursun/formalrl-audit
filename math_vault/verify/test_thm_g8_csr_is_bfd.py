"""G8: zero-copy CSR IS-BFD (impl/g8_csr_is_bfd.{cpp,py}) -- parity with REF-BFD and bf16 arena bit-exactness.

Oracles: verify/g2_bfd_ref.py (bfd_naive = literal REF-BFD, bfd_tree = independent segment-tree BFD),
impl/g2_interval_sweep_bfd.py (verified IS-BFD), verify/g8_arena_ref.py (arena_ref / numpy_oracle_bits on
verify/float_formats.rn_1_8_7).  In-bin offsets are checked against an independent prefix-sum construction.
"""
import os
import sys
import warnings

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "impl"), os.path.join(ROOT, "verify"), ROOT]
import g2_bfd_ref as ref  # noqa: E402
import g2_interval_sweep_bfd as g2  # noqa: E402
import g8_csr_is_bfd as g8  # noqa: E402
import g8_arena_ref as aref  # noqa: E402

NATIVE = g8.native() is not None


def offsets_of(w, dtype=np.int64, base=0):
    return (base + np.concatenate([[0], np.cumsum(np.asarray(w, np.int64))])).astype(dtype)


def expected(w, C, mark=False):
    """REF-BFD on the valid documents, bins -1 (empty) / -2 (oversize), inbin by placement-order prefix sums."""
    w = np.asarray(w, np.int64)
    bins, inb = np.where(w == 0, -1, -2), np.full(w.size, -1)
    v = np.flatnonzero((w >= 1) & (w <= C))
    nb = 0
    if v.size:
        b, nb = ref.bfd_naive(w[v], C) if v.size <= 400 else g2.bfd(w[v], C)
        bins[v] = b
        fill = {}
        for i in sorted(v.tolist(), key=lambda i: (-w[i], i)):
            inb[i] = fill.get(bins[i], 0)
            fill[bins[i]] = inb[i] + w[i]
    return bins, inb, nb


def adv_dense(N, C, rng):
    """G2 'top half + binary chain': every chain sweep visits every interval whose residual has that bit."""
    top = int(np.log2(C // 2))
    ntop = max(1, N // (top // 2 + 1))
    w = list(rng.integers(C // 2 + 1, C + 1, ntop))
    r0 = C - np.asarray(w)
    for s in range(top - 1, 0, -1):
        w += [1 << s] * int(((r0 >> s) & 1).sum())
    w = np.asarray((w + [1] * N)[:N])
    rng.shuffle(w)
    return w


@pytest.mark.parametrize("seed", range(2))
def test_random_small_vs_naive(seed):
    """Literal REF-BFD oracle; both paths single-threaded, every 8th instance also at 3 threads (the C++ fuzz gate
    `benchmarks/g8_csr_bfd/bench fuzz` covers 200k instances x 1-3 threads x 5 machine modes)."""
    rng = np.random.default_rng(seed)
    for it in range(240):
        C = int(rng.integers(1, 50)) if it % 5 else int(rng.integers(1, 3000))
        N = int(rng.integers(0, 90))
        kind = it % 6
        w = rng.integers(1, C + 1, N)
        if kind == 1: w[:] = C
        if kind == 2: w = rng.integers(1, max(2, C // 3 + 1), N)
        if kind == 3: w = np.minimum(C, 1 << rng.integers(0, 12, N))
        if kind == 4: w = np.where(rng.random(N) < 0.3, 0, w)               # empty documents
        if kind == 5: w = np.clip(C // 2 + rng.integers(-1, 2, N), 1, C)
        eb, ei, en = expected(w, C)
        off = offsets_of(w, np.int32 if it % 2 else np.int64)
        for path, th in [(1, 1), (2, 1)] + ([(2, 3), (0, 0)] if it % 8 == 0 else []):
            b, ib, nb = g8.pack(off, C, with_offsets=True, threads=th, path=path)
            assert nb == en and np.array_equal(b, eb) and np.array_equal(ib, ei), (C, w.tolist(), path, th)


def test_midsize_vs_tree_and_auto_paths():
    rng = np.random.default_rng(11)
    for N, C in [(5000, 32768), (12000, 32768), (12000, 1024), (20000, 4097), (3000, 7)]:
        for w in (rng.integers(1, C + 1, N), rng.integers(1, C // 2 + 2, N), adv_dense(N, C, rng) if C > 64 else
                  rng.integers(1, C + 1, N), np.minimum(C, (rng.zipf(1.3, N) % C) + 1)):
            tb, tn = ref.bfd_tree(w, C)
            for path in (0, 1, 2):
                b, ib, nb = g8.pack(offsets_of(w), C, with_offsets=True, threads=4, path=path)
                assert nb == tn and np.array_equal(b, tb)
                load = np.bincount(b, weights=w, minlength=nb)                  # rows tile [0, load) exactly
                assert load.max() <= C
                order = np.lexsort((np.arange(N), -w, b))
                cs = np.cumsum(w[order]) - w[order]
                first = np.r_[0, np.flatnonzero(np.diff(b[order])) + 1]
                assert np.array_equal(ib[order], cs - np.repeat(cs[first], np.diff(np.r_[first, N])))


def test_thread_count_invariance_large():
    rng = np.random.default_rng(5)
    C = 32768
    for w in (rng.integers(1, C + 1, 200_000), adv_dense(200_000, C, rng), np.where(rng.random(200_000) < 0.1, 0,
              rng.integers(1, 9000, 200_000))):
        off = offsets_of(w)
        b0, i0, n0 = g8.pack(off, C, with_offsets=True, threads=1, path=2)
        eb, en = g2.bfd(w[w > 0], C)
        assert n0 == en and np.array_equal(b0[w > 0], eb) and np.all(b0[w == 0] == -1)
        for th in (2, 3, 7, 8, 16, 0):
            b, ib, nb = g8.pack(off, C, with_offsets=True, threads=th)
            assert nb == n0 and np.array_equal(b, b0) and np.array_equal(ib, i0), th


def test_edge_cases():
    C = 100
    w = np.array([0, 5, 0, 100, 0, 37, 63, 0])
    b, ib, nb = g8.pack(offsets_of(w), C, with_offsets=True)
    eb, ei, en = expected(w, C)
    assert nb == en == 3 and np.array_equal(b, eb) and np.array_equal(ib, ei) and np.all(b[w == 0] == -1)
    # all empty, N = 0 (offsets of length 1 and 0)
    assert g8.pack(offsets_of([0, 0, 0]), C)[1] == 0 and np.all(g8.pack(offsets_of([0, 0, 0]), C)[0] == -1)
    for off in (np.array([7], np.int64), np.array([], np.int32)):
        b, ib, nb = g8.pack(off, C, with_offsets=True)
        assert nb == 0 and b.size == 0 and ib.size == 0
    # oversize: error (outputs untouched) or marked -2 and excluded
    w = np.array([10, 101, 90, 0, 250, 10])
    out = np.full(6, 77, np.int32)
    with pytest.raises(ValueError, match="longer"):
        g8.pack(offsets_of(w), C, out=out)
    assert np.all(out == 77)
    for path in (1, 2):
        b, ib, nb = g8.pack(offsets_of(w), C, oversize="mark", with_offsets=True, path=path)
        assert b.tolist() == [0, -2, 0, -1, -2, 1] and ib.tolist() == [90, -1, 0, -1, -1, 0] and nb == 2
    # non-monotone offsets: error, nothing written (both paths, both dtypes); takes priority over oversize
    for path in (1, 2):
        for dt in (np.int32, np.int64):
            out = np.full(4, 77, np.int32)
            with pytest.raises(ValueError, match="non-decreasing"):
                g8.pack(np.array([0, 5, 3, 500, 600], dt), C, out=out, path=path)
            assert np.all(out == 77)
    with pytest.raises(ValueError):                                         # int32 wrap-around is non-monotone
        g8.pack(np.array([2**31 - 10, -2**31 + 5], np.int32), C)
    # KILL-G8-4: 65,537 rows of 32768 tokens overflow int32 offsets -> rejected (asks for int64); int64 works
    L = np.full(65537, 32768, np.int64)
    off32 = np.concatenate([np.zeros(1, np.int32), np.cumsum(L.astype(np.int32), dtype=np.int32)])
    with pytest.raises(ValueError, match="int64"):
        g8.pack(off32, 32768)
    assert g8.pack(offsets_of(L), 32768)[1] == 65537
    assert g8.pack(off32[:65536], 32768)[1] == 65535                       # total 2^31 - 32768: still valid
    # int64 offsets beyond 2^31 (and beyond 2^32), non-contiguous and Python-list inputs
    rng = np.random.default_rng(3)
    w = rng.integers(0, C + 1, 5000)
    eb, ei, en = expected(w, C)
    for base in (0, 3 * 2**31, 2**40 + 1):
        b, ib, nb = g8.pack(offsets_of(w, np.int64, base), C, with_offsets=True)
        assert nb == en and np.array_equal(b, eb) and np.array_equal(ib, ei)
    big = offsets_of(w, np.int64, 2**33)
    strided = np.empty(2 * big.size, np.int64); strided[::2] = big
    assert np.array_equal(g8.pack(strided[::2], C)[0], eb)
    assert np.array_equal(g8.pack(offsets_of(w).tolist(), C)[0], eb)
    # C = 1 and invalid C
    assert g8.pack(offsets_of([1, 1, 0, 1]), 1)[0].tolist() == [0, 1, -1, 2]
    for badC in (0, -5, 2**27):
        with pytest.raises(ValueError):
            g8.pack(offsets_of([1, 2]), badC)


def test_numpy_fallback_matches_native():
    rng = np.random.default_rng(9)
    for C in (1, 13, 1000, 32768):
        w = np.where(rng.random(3000) < 0.05, 0, rng.integers(1, C + 1, 3000))
        b, ib, nb = g8.pack(offsets_of(w), C, with_offsets=True)
        fb, fi = np.empty(3000, np.int32), np.empty(3000, np.int32)
        assert g8._pack_numpy(offsets_of(w), C, False, fb, fi) == nb
        assert np.array_equal(fb, b) and np.array_equal(fi, ib)


def _u16(a):
    return np.asarray(a).view(np.uint16)


@pytest.mark.skipif(not NATIVE, reason="no C++ compiler")
def test_arena_adversarial_bit_exact():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for tag, Bs, alphas in aref.adversarial_arena_cases(0):
            ra, ro = aref.arena_ref(Bs, alphas)
            for th in (1, 3, 16):
                a, o = g8.stage_arena(Bs, alphas, threads=th)
                assert np.array_equal(o, ro), tag
                assert np.array_equal(_u16(a), _u16(ra)), (tag, th)
                assert a.size == 0 or a.ctypes.data % 64 == 0
            rn, _ = aref.arena_ref(Bs, alphas, promote="numpy")                  # literal numpy product dtype
            assert np.array_equal(_u16(g8.stage_arena(Bs, alphas, promote="numpy")[0]), _u16(rn)), tag
        for tag, alpha, B in aref.adversarial_cases(1):                         # each scalar case on its own
            a, o = g8.stage_arena([B], [alpha])
            assert np.array_equal(a[:B.size], aref.numpy_oracle_bits(alpha, B)), tag
            assert np.all(a[B.size:] == 0)


@pytest.mark.skipif(not NATIVE, reason="no C++ compiler")
def test_arena_production_shapes_and_threads():
    rng = np.random.default_rng(2)
    shapes = [(4096, 16)] * 8 + [(2880, 7), (6656, 64), (2048, 3), (1, 1), (0, 4), (192, 513)]
    Bs = [(rng.standard_normal(s) * 10.0 ** rng.integers(-40, 30)).astype(np.float32 if i % 3 else np.float64)
          for i, s in enumerate(shapes)]
    al = [float(x) for x in rng.uniform(-3, 3, len(Bs))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ra, ro = aref.arena_ref(Bs, al)
        outs = [g8.stage_arena(Bs, al, threads=t)[0] for t in (1, 2, 5, 16)]
    for a in outs:
        assert np.array_equal(a, ra)
    lo = ro[:-1] + np.array([b.size for b in Bs])
    assert all(np.all(ra[s:e] == 0) for s, e in zip(lo, ro[1:]))            # padding is zero
    assert np.all(ro % 32 == 0)


def test_numpy_fallback_arena(monkeypatch):
    monkeypatch.setattr(g8, "native", lambda: None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for tag, Bs, alphas in aref.adversarial_arena_cases(4)[:3]:
            ra, ro = aref.arena_ref(Bs, alphas)
            a, o = g8.stage_arena(Bs, alphas)
            assert np.array_equal(o, ro) and np.array_equal(_u16(a), _u16(ra)), tag
