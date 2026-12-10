"""Machine verification of THM-G2 (theorems/THM-G2-interval-sweep-bfd.md).

Claims covered (numbering of the theorem document):
  1  run-sweep lemma                 : bfd_l1_sweep == literal REF-BFD
  2  interval invariant              : bfd_interval_sweep == literal REF-BFD (bit-identical bin[])
  3  record bound                    : T <= min(N, D(D+1), D(2L+1), 2D(log2((C+1)/w_min)+2)), L = log2(C+1);
                                       Lemma 3 (halving) exhaustively; tightness families
  4  algorithm IS-BFD                : records tile the sorted order; expansion is a pure scatter
  5  high-multiplicity form          : an independent (weight, multiplicity) implementation written here,
                                       arbitrary C, N up to 10^15
  6  sharded one-round form          : P shards, histograms up, records + rank offsets down
  7  (1,8,7) weights in binary32     : exact iff representable-residual condition; kill G2-K5 otherwise
plus the compiled C++17/OpenMP variants (if the benchmark binary can be built) and the kill files.

Run:  pytest -q verify/test_thm_g2_interval_sweep_bfd.py      (a few seconds)
"""
from __future__ import annotations

import bisect
import heapq
import json
import math
import os
import re
import shutil
import subprocess
import sys
from itertools import product

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import g2_bfd_ref as g2  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402


# ----------------------------------------------------------------------------------------------
# Coordinator's own implementation of claim 5: (weight, multiplicity) pairs -> records.
# Written independently of verify/g2_bfd_ref.py; arbitrary integer C; no per-item work.
# ----------------------------------------------------------------------------------------------
def records_from_pairs(pairs, C):
    """pairs: iterable of (w, n) with distinct w in 1..C, n >= 1.  Returns (records, nbins, full_visits)
    with records = [(w, off, lo, hi, q)]."""
    buckets = {}                 # residual -> heap of (lo, hi)
    keys = []                    # sorted residuals with a non-empty heap
    recs = []
    off = nbins = full = 0

    def push(r, lo, hi):
        h = buckets.get(r)
        if h is None:
            buckets[r] = h = []
            bisect.insort(keys, r)
        heapq.heappush(h, (lo, hi))

    for w, n in sorted(pairs, reverse=True):
        moved = []               # intervals leaving their bucket in this run (re-inserted afterwards)
        while n > 0:
            i = bisect.bisect_left(keys, w)
            if i == len(keys):
                break
            r = keys[i]
            h = buckets[r]
            q = r // w
            while h and n > 0:
                lo, hi = heapq.heappop(h)
                ln = hi - lo
                if n >= ln * q:                                   # full visit
                    recs.append((w, off, lo, hi, q)); off += ln * q; n -= ln * q; full += 1
                    moved.append((r % w, lo, hi))
                else:                                             # the run ends inside this interval
                    f, k = divmod(n, q)
                    if f:
                        recs.append((w, off, lo, lo + f, q)); off += f * q
                        moved.append((r % w, lo, lo + f))
                    if k:
                        recs.append((w, off, lo + f, lo + f + 1, k)); off += k
                        moved.append((r - k * w, lo + f, lo + f + 1))
                    rest = lo + f + (1 if k else 0)
                    if rest < hi:
                        heapq.heappush(h, (rest, hi))
                    n = 0
            if not h:
                del buckets[r]
                keys.pop(i)
        if n > 0:                                                 # new bins
            q = C // w
            f, k = divmod(n, q)
            if f:
                recs.append((w, off, nbins, nbins + f, q)); off += f * q
                moved.append((C % w, nbins, nbins + f)); nbins += f
            if k:
                recs.append((w, off, nbins, nbins + 1, k)); off += k
                moved.append((C - k * w, nbins, nbins + 1)); nbins += 1
        for r, lo, hi in moved:
            push(r, lo, hi)
    return recs, nbins, full


def pairs_of(weights):
    vals, cnt = np.unique(np.asarray(weights), return_counts=True)
    return [(int(v), int(c)) for v, c in zip(vals, cnt)]


def bound_T(N, D, C, wmin):
    L = math.log2(C + 1)
    return min(N, D * (D + 1), D * (2 * L + 1), 2 * D * (math.log2((C + 1) / wmin) + 2))


def rand_weights(rng, Nmax=60, Cmax=40):
    C = int(rng.integers(1, Cmax + 1))
    N = int(rng.integers(1, Nmax + 1))
    kind = int(rng.integers(0, 6))
    if kind == 0:
        w = rng.integers(1, C + 1, size=N)
    elif kind == 1:
        w = rng.integers(max(1, C // 2), C + 1, size=N)
    elif kind == 2:
        w = np.full(N, int(rng.integers(1, C + 1)))
    elif kind == 3:
        w = rng.choice(rng.integers(1, C + 1, size=3), size=N)
    elif kind == 4:
        w = rng.integers(1, max(2, C // 3 + 1), size=N)
    else:
        w = np.where(rng.random(N) < 0.3, C, rng.integers(1, C + 1, size=N))
    return w.astype(np.int64), C


# ----------------------------------------------------------------------------------------------
# Claims 1, 2, 4
# ----------------------------------------------------------------------------------------------
def test_claims_1_2_bit_identical_to_reference_semantics():
    rng = np.random.default_rng(1)
    for _ in range(1500):
        w, C = rand_weights(rng)
        ref, nref = g2.bfd_naive(w, C)
        l1, n1 = g2.bfd_l1_sweep(w, C)
        bins, nb, recs, ctr = g2.bfd_interval_sweep(w, C, return_records=True)
        assert n1 == nref and np.array_equal(l1, ref)                 # claim 1
        assert nb == nref and np.array_equal(bins, ref)               # claim 2
        assert ctr["new_intervals"] <= 2 * ctr["D"] and ctr["splits"] <= ctr["D"]
        # claim 4: records tile the sorted positions
        pos = 0
        for (_, off, lo, hi, q) in recs:
            assert off == pos and hi > lo and q >= 1
            pos += (hi - lo) * q
        assert pos == len(w)


def test_claims_1_2_exhaustive_tiny():
    n = 0
    for C in range(1, 5):
        for N in range(1, 6):
            for w in product(range(1, C + 1), repeat=N):
                ref, nref = g2.bfd_naive(w, C)
                bins, nb = g2.bfd_interval_sweep(w, C)
                assert nb == nref and np.array_equal(bins, ref)
                n += 1
    assert n == 1794


def test_claim2_mid_size_against_tree():
    rng = np.random.default_rng(2)
    for N, C in ((20000, 32768), (20000, 1000), (5000, 7), (30000, 4097)):
        w = rng.integers(1, C + 1, size=N)
        a, na = g2.bfd_tree(w, C)
        b, nb = g2.bfd_interval_sweep(w, C)
        assert na == nb and np.array_equal(a, b)


# ----------------------------------------------------------------------------------------------
# Claim 3
# ----------------------------------------------------------------------------------------------
def test_lemma3_halving_exhaustive():
    for r in range(1, 2001):
        ws = np.arange(1, r + 1)
        assert np.all(2 * (r % ws) + 1 <= r)


def test_claim3_record_bounds_all_four_terms():
    rng = np.random.default_rng(3)
    for _ in range(1200):
        w, C = rand_weights(rng, Nmax=200, Cmax=300)
        _, _, recs, ctr = g2.bfd_interval_sweep(w, C, return_records=True)
        D, T, N = ctr["D"], len(recs), len(w)
        assert T <= bound_T(N, D, C, int(w.min())) + 1e-9
        # per-run refinement behind the D(D+1) term: run j emits at most 2j records
        per_run = {}
        for rec in recs:
            per_run[rec[0]] = per_run.get(rec[0], 0) + 1
        for j, wt in enumerate(sorted(per_run, reverse=True), start=1):
            assert per_run[wt] <= 2 * j


def test_claim3_power_of_two_chain_meets_one_visit_per_halving():
    # C = 2^k - 1, weights 2^(k-1), ..., 1: with one item each, the single bin is visited k times.
    for k in (5, 10, 15):
        C = 2 ** k - 1
        recs, nbins, full = records_from_pairs([(2 ** j, 1) for j in range(k)], C)
        assert nbins == 1 and len(recs) == k and full == k - 1


def _family2(C, J):
    """Lower-bound family (audit report, item b): creation runs leave 2J-1 singleton intervals in a
    narrow residual band; a halving chain of L weights then visits every one of them each time."""
    W = C // 3
    assert 2 * (W + J) <= C and W >= 4 * J
    pairs = [(W + J, 3)] + [(W + j, 4) for j in range(J - 1, 0, -1)]
    lo, hi = C - 2 * W - 2 * J, C - 2 * W - 2
    last, L = W + 1, 0
    while True:
        h = hi // 2 + 1
        if h > lo or h >= last or h < 1:
            break
        pairs.append((h, 2 * J - 1)); last = h; L += 1
        lo, hi = lo - h, hi - h
    return pairs, L


def test_claim3_lower_bound_family_is_theta_D_log_C():
    # T = 3J-1 + (2J-1)L records for D = J+L distinct weights, L = Theta(log(C/J)) chain weights.
    ratios = {}
    for e, J in ((10, 16), (15, 32), (20, 128), (30, 256), (40, 512), (60, 1024)):
        C = 2 ** e
        pairs, L = _family2(C, J)
        recs, _, _ = records_from_pairs(pairs, C)
        D, T = len(pairs), len(recs)
        N = sum(n for _, n in pairs)
        assert D == J + L
        assert T == 3 * J - 1 + (2 * J - 1) * L                      # exact count
        assert T <= bound_T(N, D, C, pairs[-1][0]) + 1e-9            # claim 3 still holds
        ratios[e] = T / (D * math.log2(C + 1))
    # "T = O(D)" and "T <= D*log2(C+1)" are both false; the constant 2 of claim 3 is within 25% at C = 2^60
    assert all(ratios[e] > 1.0 for e in (20, 30, 40, 60))
    assert ratios[60] > 1.5
    assert ratios[10] < ratios[20] < ratios[30] < ratios[40] < ratios[60]


# ----------------------------------------------------------------------------------------------
# Claim 5 -- high-multiplicity form
# ----------------------------------------------------------------------------------------------
def test_claim5_pairs_implementation_matches_reference_records():
    rng = np.random.default_rng(5)
    for _ in range(600):
        w, C = rand_weights(rng, Nmax=120, Cmax=90)
        bins, nb, recs, _ = g2.bfd_interval_sweep(w, C, return_records=True)
        mine, nb2, _ = records_from_pairs(pairs_of(w), C)
        assert nb2 == nb and [tuple(map(int, r)) for r in recs] == mine
        hist = np.bincount(w, minlength=C + 1)
        assert g2.bfd_bin_count_from_histogram(hist, C) == nb


def test_claim5_astronomical_multiplicities_cost_nothing():
    rng = np.random.default_rng(55)
    C = 2 ** 40
    ws = sorted({int(x) for x in rng.integers(1, C, size=300)}, reverse=True)
    pairs = [(w, int(rng.integers(1, 10 ** 13))) for w in ws]
    N = sum(n for _, n in pairs)
    assert N > 10 ** 14
    recs, nbins, _ = records_from_pairs(pairs, C)
    D = len(pairs)
    assert len(recs) <= bound_T(N, D, C, ws[-1])
    assert sum((hi - lo) * q for (_, _, lo, hi, q) in recs) == N     # every item is assigned
    load = sum((hi - lo) * q * w for (w, _, lo, hi, q) in recs)
    assert nbins * C >= load > (nbins - 1) * C // 2                  # sane packing density


# ----------------------------------------------------------------------------------------------
# Claim 6 -- one-round sharded form
# ----------------------------------------------------------------------------------------------
def test_claim6_sharded_single_round_is_bit_identical():
    rng = np.random.default_rng(6)
    for _ in range(40):
        C = int(rng.integers(8, 200))
        N = int(rng.integers(50, 3000))
        P = int(rng.integers(2, 9))
        w = rng.integers(1, C + 1, size=N)
        ref, nref = g2.bfd_interval_sweep(w, C)
        cuts = np.sort(rng.integers(0, N + 1, size=P - 1))
        bounds = [0, *cuts.tolist(), N]
        # round 1 (up): P*C histogram scalars
        hists = [np.bincount(w[bounds[s]:bounds[s + 1]], minlength=C + 1) for s in range(P)]
        total = np.sum(hists, axis=0)
        records, nbins, _ = g2.interval_sweep_records(total, C)
        rec = np.asarray(records, dtype=np.int64).reshape(-1, 5)
        base = np.zeros(C + 2, dtype=np.int64)                       # sorted position of the first item of weight v
        base[1:C + 1] = (np.cumsum(total[::-1])[::-1] - total)[1:C + 1]
        out = np.empty(N, dtype=np.int64)
        seen = np.zeros(C + 1, dtype=np.int64)                       # rank offsets: sum of earlier shards' histograms
        ends = rec[:, 1] + (rec[:, 3] - rec[:, 2]) * rec[:, 4]
        for s in range(P):                                           # round 1 (down): 4T + C scalars per shard
            ws = w[bounds[s]:bounds[s + 1]]
            local = np.zeros(C + 1, dtype=np.int64)
            for i, v in enumerate(ws.tolist()):
                p = base[v] + seen[v] + local[v]
                local[v] += 1
                rid = int(np.searchsorted(ends, p, side="right"))
                out[bounds[s] + i] = rec[rid, 2] + (p - rec[rid, 1]) // rec[rid, 4]
            seen += hists[s]
        assert nbins == nref and np.array_equal(out, ref)
        wire = P * C + P * (4 * len(rec) + C)
        assert wire == P * (2 * C + 4 * len(rec))


# ----------------------------------------------------------------------------------------------
# Claim 7 -- (1,8,7) weights, binary32 residuals
# ----------------------------------------------------------------------------------------------
def _bfd_float32(weights32, C32):
    order = sorted(range(len(weights32)), key=lambda i: (-float(weights32[i]), i))
    res, out = [], [0] * len(weights32)
    for i in order:
        wv = np.float32(weights32[i])
        best = -1
        for b, r in enumerate(res):
            if r >= wv and (best < 0 or r < res[best]):
                best = b
        if best < 0:
            res.append(np.float32(C32)); best = len(res) - 1
        res[best] = np.float32(res[best] - wv)
        out[i] = best
    return out, len(res)


def test_claim7_binary32_bfd_on_187_weights_is_exact_within_the_horizon():
    rng = np.random.default_rng(7)
    for _ in range(120):
        emin = int(rng.integers(-3, 4))
        span = int(rng.integers(0, 4))
        N = int(rng.integers(1, 120))
        raw = np.exp2(rng.uniform(emin, emin + span + 1, size=N)).astype(np.float32)
        w = rn_1_8_7(raw)
        e_small = int(np.floor(np.log2(float(w.min()))))
        g = 2.0 ** (e_small - 7)                                    # all weights are multiples of g
        scaled = np.rint(w.astype(np.float64) / g).astype(np.int64)
        assert np.array_equal(scaled * g, w.astype(np.float64))
        Cint = int(scaled.max()) * int(rng.integers(1, 6)) + int(rng.integers(0, 50))
        assert Cint <= 2 ** 24                                       # the exactness condition C/g <= 2^24
        C32 = np.float32(Cint * g)
        assert float(C32) == Cint * g
        a, na = _bfd_float32(w, C32)
        b, nb = g2.bfd_interval_sweep(scaled, Cint)
        assert na == nb and a == b.tolist()
        assert len(np.unique(scaled)) <= 128 * (span + 2)            # D <= 128 per binade


def _toy_fl(x, p):
    """Round the non-negative integer x to p significant bits, round-to-nearest ties-to-even."""
    if x < (1 << p):
        return x
    sh = x.bit_length() - p
    q, rem = x >> sh, x & ((1 << sh) - 1)
    half = 1 << (sh - 1)
    if rem > half or (rem == half and (q & 1)):
        q += 1
    return q << sh


def _toy_bfd(ws, C, p=None):
    """Literal BFD on a descending weight list; residual updates rounded to p bits (p=None: exact)."""
    res, out = [], []
    for wv in ws:
        best = -1
        for b, r in enumerate(res):
            if r >= wv and (best < 0 or r < res[best]):
                best = b
        if best < 0:
            res.append(C); best = len(res) - 1
        d = res[best] - wv
        res[best] = d if p is None else _toy_fl(d, p)
        out.append(best)
    return out


@pytest.mark.parametrize("p,sig,binades", [(4, 2, 3), (5, 3, 2)])
def test_claim7_horizon_exhaustive_in_toy_formats(p, sig, binades):
    """Claim 7(b): sig-bit weights, p-bit accumulator: rounded BFD == exact BFD for every instance with
    N <= floor(2^p/(2^sig-1)) + 1, and the horizon is sharp."""
    from itertools import combinations_with_replacement
    H = (1 << p) // ((1 << sig) - 1) + 1
    weights = sorted({m << e for m in range(1 << (sig - 1), 1 << sig) for e in range(binades)}, reverse=True)
    caps = sorted({M << E for M in range(1 << (p - 1), 1 << p) for E in range(0, 4)})
    checked = 0
    for n in range(1, H + 1):
        for ws in combinations_with_replacement(weights, n):       # already descending
            for C in caps:
                if C < ws[0]:
                    continue
                assert _toy_bfd(ws, C, p) == _toy_bfd(ws, C), (ws, C)
                checked += 1
    assert checked > 20000
    # sharpness: one more item and the two can differ (the first residual 2^p + 1 is not representable)
    top = (1 << sig) - 1
    found = None
    for ws in combinations_with_replacement(weights, H + 1):
        for C in caps:
            if C >= ws[0] and _toy_bfd(ws, C, p) != _toy_bfd(ws, C):
                found = (ws, C)
                break
        if found:
            break
    assert found is not None and len(found[0]) == H + 1
    if (p, sig) == (4, 2):
        ws, C = (3,) * 6 + (2,), 20                                  # scaled-down image of kill G2-K5
        assert sum(ws) == C and _toy_bfd(ws, C) == [0] * 7 and _toy_bfd(ws, C, p) == [0] * 6 + [1]
    assert top * (H - 1) <= (1 << p) < top * H                       # the count used in the proof


def test_claim7_binary32_at_the_horizon():
    """N = 65794 = floor(2^24/255) + 1 items on the kill G2-K5 capacity: still exact (65795 is not)."""
    H = (1 << 24) // 255 + 1
    assert H == 65794
    C = 2 ** 24 + 256
    for tail in ([129], [128], [1]):
        ws = [255] * (H - 1) + tail
        r_exact, r32, nb_exact, nb32 = C, np.float32(C), 1, 1
        for wv in ws:                                                # one bin suffices in exact arithmetic
            assert r_exact >= wv
            r_exact -= wv
            if r32 >= np.float32(wv):
                r32 = np.float32(r32 - np.float32(wv))
            else:
                nb32 += 1
        assert nb32 == nb_exact == 1
        assert float(r32) != r_exact                                 # the residual IS wrong, the packing is not


# ----------------------------------------------------------------------------------------------
# Kill files of this track reproduce
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(f for f in os.listdir(os.path.join(ROOT, "kills"))
                                        if f.startswith("KILL-G2-")))
def test_g2_kill_files_reproduce(name):
    text = open(os.path.join(ROOT, "kills", name), encoding="utf-8").read()
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
    assert blocks, "kill file without an executable snippet"
    for code in blocks:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                           timeout=60)
        assert r.returncode == 0, r.stderr[-400:]


# ----------------------------------------------------------------------------------------------
# Compiled C++17/OpenMP variants: bit-identical to the Python reference
# ----------------------------------------------------------------------------------------------
def test_cpp_variants_bit_identical(tmp_path):
    src = os.path.join(ROOT, "benchmarks", "g2_bfd", "bfd.cpp")
    if shutil.which("g++") is None or not os.path.exists(src):
        pytest.skip("g++ or benchmarks/g2_bfd/bfd.cpp not available")
    exe = str(tmp_path / "bfd")
    r = subprocess.run(["g++", "-O1", "-std=c++17", "-fopenmp", src, "-o", exe], capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-400:]
    env = dict(os.environ, OMP_NUM_THREADS="2")
    r = subprocess.run([exe, "fuzz", "3000", "12345"], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, (r.stdout + r.stderr)[-400:]
    rng = np.random.default_rng(8)
    for N, C in ((5000, 32768), (4000, 37)):
        w = rng.integers(1, C + 1, size=N).astype(np.int32)
        wf, bf = str(tmp_path / "w.i32"), str(tmp_path / "b.i32")
        w.tofile(wf)
        r = subprocess.run([exe, "file", wf, str(C), bf], capture_output=True, text=True, env=env,
                           timeout=120)
        assert r.returncode == 0, (r.stdout + r.stderr)[-400:]
        cpp = np.fromfile(bf, dtype=np.int32)
        ref, _ = g2.bfd_interval_sweep(w, C)
        assert np.array_equal(cpp.astype(np.int64), ref)


# ----------------------------------------------------------------------------------------------
# Gate 3 -- operation / byte / wire model
# ----------------------------------------------------------------------------------------------
def test_gate3_operation_byte_wire_table_json(capsys):
    """Operation / workspace / wire model of IS-BFD for N = 1024..32768, with both crossover guards:
    time guard  (4N < C  -> small-N path without per-call O(C) work), and
    wire guard  (histogram protocol only if it sends fewer scalars than shipping the items, 2N)."""
    rng = np.random.default_rng(9)
    P = 8
    rows = []
    for C in (32768, 32):
        for N in (1024, 2048, 4096, 8192, 16384, 32768):
            w = rng.integers(1, C + 1, size=N)
            ref, nref = g2.bfd_tree(w, C)
            bins, nb, recs, ctr = g2.bfd_interval_sweep(w, C, return_records=True)
            assert nb == nref and np.array_equal(bins, ref)
            T, D = len(recs), ctr["D"]
            assert T <= bound_T(N, D, C, int(w.min())) + 1e-9
            wire_hist = P * (2 * C + 4 * T)          # P*C up; P*(4T + C) down
            wire_central = 2 * N                     # ship every weight up and every bin index down
            dense = 4 * N >= C
            rows.append(dict(
                C=C, N=N, D=D, T=T,
                path="is_seq" if dense else "is_small",
                item_visits=5 * N if dense else 6 * N,           # dense: 2 reads of w, order w+r, bin w
                table_steps=3 * (C + 1) if dense else 0,         # memset, prefix sum, distinct scan
                machine_steps=T + D,
                succ_queries=ctr["succ_queries"],
                baseline_tree_steps=int(N * math.ceil(math.log2(C + 1))),
                workspace_bytes=(4 * N + 12 * (C + 2) if dense else 16 * N) + 16 * (2 * D + 2) + 20 * T,
                wire_hist_P8=wire_hist, wire_central=wire_central,
                wire_guarded=min(wire_hist, wire_central),
                wire_protocol="histogram" if wire_hist < wire_central else "central",
            ))
            assert rows[-1]["wire_guarded"] <= wire_central              # zero wire regression by construction
    big = [r for r in rows if r["C"] == 32768]
    small = [r for r in rows if r["C"] == 32]
    assert [r["path"] for r in big] == ["is_small"] * 3 + ["is_seq"] * 3
    assert all(r["path"] == "is_seq" for r in small)
    # C = 32768: the N-independent part dominates below the guard; the histogram protocol never pays here
    assert all(r["wire_protocol"] == "central" for r in big)
    # C = 32 (GPUTreeShap regime): T is bounded independently of N and the histogram protocol wins from 4096 on
    assert max(r["T"] for r in small) <= 32 * 33
    assert [r["wire_protocol"] for r in small][-4:] == ["histogram"] * 4
    assert all(r["machine_steps"] + r["table_steps"] + r["item_visits"] < r["baseline_tree_steps"]
               for r in small)
    with capsys.disabled():
        print("\nTHM-G2 operation/byte/wire table (uniform weights, P=8): " + json.dumps(rows))


# ----------------------------------------------------------------------------------------------
# Gate 4 -- the drop-in implementation impl/g2_interval_sweep_bfd.py, tested directly
# ----------------------------------------------------------------------------------------------
sys.path.insert(0, os.path.join(ROOT, "impl"))
import g2_interval_sweep_bfd as impl  # noqa: E402


def test_impl_bit_identical_to_literal_reference_both_paths():
    rng = np.random.default_rng(41)
    paths = set()
    for _ in range(2500):
        w, C = rand_weights(rng, Nmax=90, Cmax=400)
        a, na = impl.bfd(w, C)
        b, nb = g2.bfd_naive(w, C)
        assert na == nb and np.array_equal(a, b)
        paths.add(impl.SMALL_N_FACTOR * len(w) < C)
    assert paths == {True, False}                                    # both guard branches exercised
    for N, C in ((1024, 32768), (8192, 32768), (60000, 1000), (3000, 1)):
        w = rng.integers(1, C + 1, size=N)
        a, na = impl.bfd(w, C)
        b, nb = g2.bfd_tree(w, C)
        assert na == nb and np.array_equal(a, b)


def test_impl_high_multiplicity_and_float_guard():
    rng = np.random.default_rng(42)
    for _ in range(300):
        w, C = rand_weights(rng, Nmax=120, Cmax=90)
        _, nb, recs, _ = g2.bfd_interval_sweep(w, C, return_records=True)
        mine, n2 = impl.bfd_records(pairs_of(w), C)
        assert n2 == nb == impl.bfd_bin_count(pairs_of(w), C)
        assert [tuple(map(int, r)) for r in recs] == mine
    assert impl.FLOAT32_N_HORIZON == 65794
    assert impl.float32_residuals_exact([255.0] * 65794, 2 ** 24 + 256)
    assert not impl.float32_residuals_exact([255.0] * 65795, 2 ** 24 + 256)      # kill G2-K5 is flagged
    assert impl.float32_residuals_exact([255.0] * 70000, 2 ** 24)                # claim 7(a)
    assert not impl.float32_residuals_exact([1.0, 2.0], 2 ** 25 + 1)             # C not representable
    assert impl.bfd([], 5)[1] == 0
    with pytest.raises(ValueError):
        impl.bfd([0, 1], 3)
