"""G10: pipelined CSR BFD (impl/g10_pipelined_bfd.{hpp,py}) -- bit-exact against REF-BFD and G8.

Oracles: verify/g2_bfd_ref.py (bfd_naive = literal REF-BFD), impl/g2_interval_sweep_bfd.py (verified IS-BFD) and
impl/g8_csr_is_bfd.py (G8).  The pipelined path is forced (mode="pipelined" and a guard of D >= 1) at 1..16 threads
with both machines; repeated runs on the same instance catch hand-off races (a stale record read would change bins).
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "impl"), os.path.join(ROOT, "verify"), ROOT]
import g2_bfd_ref as ref  # noqa: E402
import g2_interval_sweep_bfd as g2  # noqa: E402
import g8_csr_is_bfd as g8  # noqa: E402
import g10_pipelined_bfd as g10  # noqa: E402

pytestmark = pytest.mark.skipif(g10.native() is None, reason="no C++ compiler")


def offsets_of(w, dtype=np.int64, base=0):
    return (base + np.concatenate([[0], np.cumsum(np.asarray(w, np.int64))])).astype(dtype)


def expected(w, C):
    """REF-BFD on the valid documents (-1 empty, -2 oversize) and placement-order in-bin offsets."""
    w = np.asarray(w, np.int64)
    bins, inb = np.where(w == 0, -1, -2), np.full(w.size, -1)
    v = np.flatnonzero((w >= 1) & (w <= C))
    nb = 0
    if v.size:
        b, nb = ref.bfd_naive(w[v], C) if v.size <= 300 else g2.bfd(w[v], C)
        bins[v] = b
        fill = {}
        for i in sorted(v.tolist(), key=lambda i: (-w[i], i)):
            inb[i] = fill.get(bins[i], 0)
            fill[bins[i]] = inb[i] + w[i]
    return bins, inb, nb


def adv_dense(N, C, rng):
    """G2 'top half + binary chain' (87% of the items in the last log2(C) runs: the pipelining worst case)."""
    top = int(np.log2(C // 2))
    ntop = max(1, N // (top // 2 + 1))
    w = list(rng.integers(C // 2 + 1, C + 1, ntop))
    r0 = C - np.asarray(w)
    for s in range(top - 1, 0, -1):
        w += [1 << s] * int(((r0 >> s) & 1).sum())
    w = np.asarray((w + [1] * N)[:N])
    rng.shuffle(w)
    return w


def zipf(N, C, rng):
    p = 1.0 / np.arange(1, C + 1)
    return rng.choice(np.arange(1, C + 1), size=N, p=p / p.sum())


@pytest.fixture(autouse=True)
def _guard():
    g10.set_guard(1, 2, 4)                          # D >= 1; short spins (mode="pipelined" forces the path)
    yield
    g10.set_guard()


def test_random_vs_naive_all_modes_threads():
    rng = np.random.default_rng(10)
    for it in range(160):
        C = int(rng.integers(1, 400))
        N = int(rng.integers(1, 260))
        w = rng.integers(0 if it % 4 == 0 else 1, C + 1, N)
        eb, ei, enb = expected(w, C)
        off = offsets_of(w, np.int32 if it % 2 else np.int64)
        for mode in ("pipelined", "direct", "auto", "small"):
            P = int(rng.integers(1, 17))
            b, ib, nb = g10.pack(off, C, with_offsets=True, threads=P, mode=mode, machine=("auto", "g4", "g8")[it % 3])
            assert nb == enb and np.array_equal(b, eb) and np.array_equal(ib, ei), (it, mode, P)


@pytest.mark.parametrize("gen", ["adv_dense", "zipf", "uniform", "few"])
def test_vs_g8_threads_1_to_16_repeated(gen):
    rng = np.random.default_rng(hash(gen) % 1000)
    C, N = 4096, 120_000
    w = {"adv_dense": lambda: adv_dense(N, C, rng), "zipf": lambda: zipf(N, C, rng),
         "uniform": lambda: rng.integers(1, C + 1, N), "few": lambda: rng.choice(rng.integers(1, C, 7), N)}[gen]()
    off = offsets_of(w)
    b8, i8, n8 = g8.pack(off, C, with_offsets=True, threads=1)
    assert n8 == g2.bfd(w, C)[1]
    for P in range(1, 17):
        for rep in range(2 if P in (2, 7, 8, 16) else 1):
            st = {}
            b, ib, nb = g10.pack(off, C, with_offsets=True, threads=P, mode="pipelined",
                                 machine=("auto", "g4", "g8")[(P + rep) % 3], stats=st)
            assert st["path"] == "pipelined"
            assert nb == n8 and np.array_equal(b, b8) and np.array_equal(ib, i8), (gen, P, rep)


def test_large_auto_vs_g8_production_shape():
    rng = np.random.default_rng(3)
    C, N = 32768, 300_000
    for w in (adv_dense(N, C, rng), zipf(N, C, rng)):
        off = offsets_of(w)
        b8, n8 = g8.pack(off, C, threads=4)
        g10.set_guard()                               # production guard
        for P in (1, 2, 8, 16):
            st = {}
            b, nb = g10.pack(off, C, threads=P, stats=st)
            assert nb == n8 and np.array_equal(b, b8), P
            assert st["path"] == ("pipelined" if P >= 8 else "direct") and st["machine"] == "g4"


def test_small_path_and_n1024():
    rng = np.random.default_rng(5)
    for N in (1, 2, 1024, 4096):
        w = rng.integers(1, 32769, N)
        st = {}
        b, nb = g10.pack(offsets_of(w), 32768, stats=st)
        assert st["path"] == "small"
        eb, _, enb = expected(w, 32768)
        assert nb == enb and np.array_equal(b, eb)


def test_edge_cases():
    C = 100
    for mode in ("pipelined", "direct"):
        b, nb = g10.pack(offsets_of([0, 5, 0, 100, 101, 7] * 50), C, oversize="mark", threads=3, mode=mode)
        eb, _, enb = expected(np.array([0, 5, 0, 100, 101, 7] * 50), C)
        assert nb == enb and np.array_equal(b, eb)
        with pytest.raises(ValueError, match="longer"):
            g10.pack(offsets_of([5, 101] * 300), C, threads=4, mode=mode)
        bad = offsets_of([5, 7] * 300)
        bad[100] = bad[99] - 1
        out = np.full(600, 77, np.int32)
        with pytest.raises(ValueError, match="non-decreasing"):
            g10.pack(bad, C, threads=4, mode=mode, out=out)
        assert np.all(out == 77)                     # nothing written
        b, nb = g10.pack(offsets_of([0] * 500), C, threads=4, mode=mode)
        assert nb == 0 and np.all(b == -1)
    b, nb = g10.pack(np.zeros(1, np.int64), C)
    assert nb == 0 and b.size == 0
    w = np.random.default_rng(1).integers(1, C + 1, 5000)
    eb, _, enb = expected(w, C)
    b, nb = g10.pack(offsets_of(w, base=3 << 31), C, threads=5)    # int64 offsets beyond 2^31
    assert nb == enb and np.array_equal(b, eb)
    with pytest.raises(ValueError, match="invalid"):
        g10.pack(offsets_of([1, 2]), 0)
