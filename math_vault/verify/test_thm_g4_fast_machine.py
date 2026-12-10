"""G4: phase-split IS-BFD state machine (impl/g4_fast_machine.hpp via impl/g4_fast_bfd.py) -- bit-exact parity.

Oracles: verify/g2_bfd_ref.py (bfd_naive = literal REF-BFD, interval_sweep_records = G2 Python machine) and the G8
machine (impl/g8/machine.hpp, compiled read-only into an oracle build: adaptive, pairing-heap and segment modes),
plus impl/g8_csr_is_bfd.pack for bins.  The exact G2 C++ generators at N = 1e5..5e6 are checked record-for-record
against G8 by benchmarks/g4_machine/bench (every timed row).
"""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "impl"), os.path.join(ROOT, "verify")]
import g2_bfd_ref as ref  # noqa: E402
import g4_fast_bfd as g4  # noqa: E402
import g8_csr_is_bfd as g8  # noqa: E402

GREEDY = os.path.join(ROOT, "scratch", "coord-4", "g2-bfd-cpp", "greedy_best.json")
BENCH = os.path.join(ROOT, "benchmarks", "g4_machine")


def hist_of(w, C):
    return np.bincount(np.asarray(w, np.int64), minlength=C + 1)


def check_hist(h, C, g2=True, modes=(0, 1, 3)):
    """G4 records (with base) == G8 records in every machine mode (== G2 Python records)."""
    r4, nb4 = g4.records_from_histogram(h, C, with_base=True)
    for mode in modes:
        r8, nb8 = g4.g8_records(h, C, mode)
        assert nb4 == nb8 and np.array_equal(r4, r8), f"G8 mode {mode}"
    if g2:
        rr, nb2, _ = ref.interval_sweep_records(h, C)
        assert nb4 == nb2 and np.array_equal(r4[:, :5], np.asarray(rr, np.int64).reshape(-1, 5))
    return r4, nb4


def adv_dense(N, C, rng):                         # G2 "top half + binary chain" (as in the G8 test)
    top = int(np.log2(C // 2))
    w = list(rng.integers(C // 2 + 1, C + 1, max(1, N // (top // 2 + 1))))
    r0 = C - np.asarray(w)
    for s in range(top - 1, 0, -1):
        w += [1 << s] * int(((r0 >> s) & 1).sum())
    return np.asarray((w + [1] * N)[:N])


def adv_chain_hist(C, rng):                       # reservoir C/2+1, then a power-of-two chain with random sizes
    h = np.zeros(C + 1, np.int64)
    R = int(rng.integers(50, 400))
    h[C // 2 + 1] = R
    j = C.bit_length() - 3
    while j >= 0:
        h[1 << j] += int(rng.integers(1, 3 * R))
        j -= 1
    return h


def zipf(N, C, rng):
    p = 1.0 / np.arange(1, C + 1)
    return rng.choice(np.arange(1, C + 1), size=N, p=p / p.sum())


@pytest.mark.parametrize("seed", range(3))
def test_random_small_vs_naive(seed):
    """Literal REF-BFD bins + G2/G8 records on 150 random instances per seed (C in 1..300, N in 0..400)."""
    rng = np.random.default_rng(seed)
    for t in range(150):
        C = int(rng.integers(1, 300))
        N = int(rng.integers(0, 400))
        lo = 1 if t % 3 else max(1, C // 3)
        w = rng.integers(lo, C + 1, N) if t % 4 else rng.integers(1, max(2, C // 10) + 1, N).clip(1, C)
        b4, nb4 = g4.bfd(w, C)
        b0, nb0 = ref.bfd_naive(w, C)
        assert nb4 == nb0 and np.array_equal(b4, b0)
        check_hist(hist_of(w, C), C)


def test_adversarial_families():
    rng = np.random.default_rng(7)
    for C in (64, 1024, 4096, 32768):
        for N in (1000, 20000):
            w = adv_dense(N, C, rng)
            check_hist(hist_of(w, C), C, g2=N <= 1000)
            check_hist(adv_chain_hist(C, rng), C, g2=C <= 4096)
            check_hist(hist_of(zipf(N, C, rng), C), C, g2=N <= 1000)
    w = adv_dense(20000, 1024, rng)                 # bins: G4 == G8 library == REF via bfd_tree
    b4, nb4 = g4.bfd(w, 1024)
    off = np.concatenate([[0], np.cumsum(w)]).astype(np.int64)
    b8, nb8 = g8.pack(off, 1024, threads=1)
    bt, nbt = ref.bfd_tree(w, 1024)
    assert nb4 == nb8 == nbt and np.array_equal(b4, b8) and np.array_equal(b4, bt)


def test_greedy_instances():
    if not os.path.exists(GREEDY):
        pytest.skip("greedy instances not present")
    for inst in json.load(open(GREEDY)):
        C = int(inst["C"])
        h = np.zeros(C + 1, np.int64)
        for wv, n in inst["hist"]:
            h[int(wv)] += int(n)
        r4, nb4 = check_hist(h, C)
        assert len(r4) == inst["T"] and nb4 == inst["nbins"]


def test_large_mixed_shapes_vs_g8():
    """N = 2e5 at C = 32768: exercises every transition path (inline, 1 batch, merge, Huffman, radix)."""
    rng = np.random.default_rng(11)
    C = 32768
    for w in (rng.integers(1, C + 1, 200000), rng.integers(1, C // 2 + 1, 200000), zipf(200000, C, rng),
              adv_dense(200000, C, rng), rng.integers(C // 4, C // 2 + 1, 200000)):
        check_hist(hist_of(w, C), C, g2=False)


def test_edge_cases():
    assert g4.records_from_histogram(np.zeros(11, np.int64), 10)[1] == 0
    assert g4.records_from_histogram([], 10)[0].shape == (0, 5)
    assert g4.bfd([], 5)[1] == 0
    for C, w in ((1, [1] * 7), (10, [10] * 5), (10, [1] * 33), (7, [4, 4, 3, 3]), (5, [5, 1, 4, 2, 3])):
        b4, nb4 = g4.bfd(w, C)
        b0, nb0 = ref.bfd_naive(w, C)
        assert nb4 == nb0 and np.array_equal(b4, b0)
    h = np.zeros(1 << 20, np.int64)                  # short histogram, large C, few items
    h[[1, 3, 77, 1 << 19]] = [5, 2, 1, 3]
    check_hist(h, (1 << 20) + 5, g2=True)
    for bad in (([1, 2], 0), ([5, 1], 3), ([0, -1], 3), (np.zeros(12), 10)):
        with pytest.raises(ValueError):
            g4.records_from_histogram(*bad)
    with pytest.raises(ValueError):
        g4.bfd([0, 1], 3)


def test_fuzz_vs_g8_modes():
    """1,500 random histograms (sparse/dense, tiny/large multiplicities) vs all three G8 machine modes."""
    rng = np.random.default_rng(2026)
    for t in range(1500):
        C = int(rng.choice([2, 3, 7, 16, 100, 1000, 4096, 32768]))
        D = int(rng.integers(1, min(C, 300) + 1))
        h = np.zeros(C + 1, np.int64)
        h[rng.choice(np.arange(1, C + 1), D, replace=False)] = rng.integers(1, [3, 50, 2000][t % 3], D)
        check_hist(h, C, g2=False)


@pytest.mark.parametrize("C, ws, item, want", [
    # KILL-G4-1: in the run of weight 2, bucket 1 receives lo = 2 THEN lo = 1 (two source buckets 3 and 5);
    # the weight-1 item (index 8) must go to bin 1.  G4: separate lo-sorted batches per source group + merge.
    (27, [23, 22, 18, 6, 4, 2, 2, 2, 1], 8, 1),
    (10, [8, 8, 5, 4, 1, 1, 1], None, None),        # KILL-G4-1 arrival inversion into the dead bucket 0
    # KILL-G4-2: bucket 2 pops lo = 1, then receives the split piece lo = 0 (bin 0, 4 -> 2); run 1 must pop lo = 0.
    # G4: the piece is pushed on top of the readable stack (key (2, 0) < every unread key); no monotone cursor.
    (22, [18, 15, 5, 2, 2, 1], 5, 0),
])
def test_registered_kills(C, ws, item, want):
    b4, nb4 = g4.bfd(ws, C)
    b0, nb0 = ref.bfd_naive(ws, C)
    assert nb4 == nb0 and np.array_equal(b4, b0)
    if item is not None:
        assert b4[item] == want
    if C == 22:
        assert list(b4) == [0, 1, 1, 1, 0, 0] and nb4 == 2
    check_hist(hist_of(ws, C), C)


def test_kill_families_fuzz():
    """Delta-debugging regime of the kills: 3,000 tiny instances (C <= 30, N <= 12) vs literal REF-BFD."""
    rng = np.random.default_rng(42)
    for _ in range(3000):
        C = int(rng.integers(2, 31))
        w = rng.integers(1, C + 1, int(rng.integers(1, 13)))
        b4, nb4 = g4.bfd(w, C)
        b0, nb0 = ref.bfd_naive(w, C)
        assert nb4 == nb0 and np.array_equal(b4, b0)


def test_auto_machine_exact_and_choice():
    """machine='auto' | 'g4' | 'g8' give identical records and bins; the guard picks G8 on uniform 1..C only."""
    rng = np.random.default_rng(5)
    C = 32768
    cases = [(rng.integers(1, C + 1, 300000), "g8"), (zipf(200000, C, rng), "g4"), (adv_dense(200000, C, rng), "g4"),
             (rng.integers(1, C // 2 + 1, 200000), "g4"), (rng.integers(1, 50, 5000) * 2, "g8")]   # last: 256 D < C
    for w, want in cases:
        h = hist_of(w, C)
        ra, nba = g4.records_from_histogram(h, C, with_base=True)
        assert g4.last_machine() == want
        for m in ("g4", "g8"):
            r, nb = g4.records_from_histogram(h, C, with_base=True, machine=m)
            assert g4.last_machine() == m and nb == nba and np.array_equal(r, ra)
    w = rng.integers(1, 1001, 20000)
    outs = [g4.bfd(w, 1000, machine=m) for m in ("auto", "g4", "g8")]
    assert all(o[1] == outs[0][1] and np.array_equal(o[0], outs[0][0]) for o in outs)
    with pytest.raises(ValueError):
        g4.bfd(w, 1000, machine="heap")


def _guard_rows(fn):
    import re
    rows = []
    for line in open(os.path.join(BENCH, fn)):
        d = dict(re.findall(r"(\w+)=([\w.]+)", line))
        rows.append((next(t for t in line.split() if "=" not in t), float(d["g8"]), float(d["g4"]), float(d["auto_over_best"])))
    return rows


def test_auto_guard_within_5pct_on_measured_rows():
    """Recorded measurements (benchmarks/g4_machine): the guarded choice is <= 1.05x the faster machine on every
    row whose faster machine takes >= 10 us.  Documented deviations: unif_1_3C4 in the fitting scan (a coin flip,
    <= 1.08x); rows under 10 us differ by <= 1 us.  Timing itself is not re-measured here (shared, noisy box)."""
    rows = [json.loads(x) for x in open(os.path.join(BENCH, "results.jsonl")) if x.strip()]
    assert rows and all(r["identical"] for r in rows)
    for r in rows:
        ch = r["g4_ms"] if r["auto_choice"] == "g4" else r["g8_adaptive_ms"]
        best = min(r["g4_ms"], r["g8_adaptive_ms"])
        assert ch <= 1.05 * best or best < 0.010, (r["N"], r["dist"])
        assert ch - best <= 0.001 + 0.05 * best
    for fn, allowed in (("guard_holdout.txt", ()), ("guard_fit.txt", ("unif_1_3C4",))):
        for name, t8, t4, over in _guard_rows(fn):
            if min(t8, t4) >= 0.010 and over > 1.05:
                assert name in allowed and over <= 1.08, (fn, name, over)
            assert (over - 1) * min(t8, t4) <= 0.001 + 0.08 * min(t8, t4)
