"""Fast, pytest-callable checks for notes/coord-4/g1_precision_budget.md (Parts A, B, C).

Every function raises AssertionError on failure and returns a dict of measured numbers.
`run_all()` runs everything (about 3 s on one core).  Nothing here edits other files.

Part A  check_unit_roundoffs, check_storage_formats      (wraps g_storage_formats.selfcheck)
Part B  check_precision_budget                           (wraps g1_precision_ref.selfcheck)
Part C  check_bfd_horizon_toy, check_bfd_sharp_instances, check_bfd_binary32_horizon
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g_storage_formats as sf  # noqa: E402
import g1_precision_ref as pr  # noqa: E402


# ----------------------------------------------------------------------------------------- Part A
def check_unit_roundoffs():
    """A0/A4: unit roundoff u = 2^-(t+1) (RN) and the SR bound 2u for the two stored formats of G1."""
    res = {}
    for fmt, t in ((sf.F187, 7), (sf.E4M3, 3)):
        u = 2.0 ** -(t + 1)
        assert fmt.t == t and abs(fmt.u - u) == 0.0, (fmt.name, fmt.t, fmt.u)
        assert sf.worst_rel_err(t, "rn") == u / (1.0 + u)
        assert sf.worst_rel_err(t, "sr") == 2.0 * u
        x = np.float64(1.0 + u)                                   # first midpoint of a binade
        assert abs(abs(sf.rn_grid(x, fmt) - x) / x - u / (1.0 + u)) < 1e-15
        res[fmt.name] = dict(t=t, u=u, rn_sup=u / (1 + u), sr_sup=2 * u)
    return res


def check_storage_formats(n_mc: int = 100_000, seed: int = 0):
    """A0-A5 (E4M3 grid, exact unbiasedness of float_formats.sr_1_8_7 on binary32 inputs, MSRE)."""
    return sf.selfcheck(n_mc=n_mc, seed=seed)


# ----------------------------------------------------------------------------------------- Part B
def check_precision_budget(M: int = 2000, seed: int = 0):
    """B1 (quadratic remainder), B2 (multi-affine exactness), B3 (additive SR variance), B4 (RN coherence)."""
    return pr.selfcheck(M=M, seed=seed)


# ----------------------------------------------------------------------------------------- Part C
def fl_p(x: int, p: int) -> int:
    """Round the non-negative integer x to p significant bits, round-to-nearest ties-to-even."""
    if x < (1 << p):
        return x
    sh = x.bit_length() - p
    q, rem = x >> sh, x & ((1 << sh) - 1)
    half = 1 << (sh - 1)
    if rem > half or (rem == half and (q & 1)):
        q += 1
    return q << sh


def bfd(ws, C, p=None):
    """Literal REF-BFD on a non-increasing weight list; residual updates rounded to p bits (None: exact)."""
    res, out = [], []
    for w in ws:
        best = -1
        for b, r in enumerate(res):
            if r >= w and (best < 0 or r < res[best]):
                best = b
        if best < 0:
            res.append(C)
            best = len(res) - 1
        d = res[best] - w
        res[best] = d if p is None else fl_p(d, p)
        out.append(best)
    return out


def horizon(p: int, s: int) -> int:
    return (1 << p) // ((1 << s) - 1) + 1


def check_bfd_horizon_toy(p: int = 4, s: int = 2, B: int = 6, Ehi: int = 8):
    """Exhaustive, memoised: every non-increasing sequence of s-bit weights m 2^e (0 <= e < B), every
    p-bit capacity M 2^E (0 <= E <= Ehi), N <= H+1. Asserts: no decision mismatch for N <= H, the
    invariants (I) equal fitting sets and (II) equal lexicographic (residual, index) orders of the proof
    of C3 hold at every reachable state with depth <= H, and a mismatch exists at N = H+1.
    Also counts states with >= 2 bins whose two residuals differ (multi-bin coverage)."""
    H = horizon(p, s)
    W = sorted({m << e for m in range(1 << (s - 1), 1 << s) for e in range(B)}, reverse=True)
    wmin = W[-1]
    caps = sorted({M << E for M in range(1 << (p - 1), 1 << p) for E in range(Ehi + 1)})
    stats = dict(states=0, two_diverged=0, inv_viol=0)
    min_fail = None
    for C in caps:
        memo = {}

        def dfs(depth, j0, bins):
            # bins: tuple of (exact residual, rounded residual) in index order, dead bins removed.
            # returns the smallest absolute depth of a first decision mismatch below (or None)
            key = (depth, j0, bins)
            if key in memo:
                return memo[key]
            stats["states"] += 1
            if depth <= H:
                if sum(1 for a, b in bins if a != b) >= 2:
                    stats["two_diverged"] += 1
                for i in range(len(bins)):
                    for k in range(i + 1, len(bins)):
                        if (bins[i][0] <= bins[k][0]) != (bins[i][1] <= bins[k][1]):
                            stats["inv_viol"] += 1
            best = None
            if depth < H + 1:
                for j in range(j0, len(W)):
                    w = W[j]
                    if depth == 0 and w > C:
                        continue
                    be = bf = -1
                    for b, (re, rf) in enumerate(bins):
                        if re >= w and (be < 0 or re < bins[be][0]):
                            be = b
                        if rf >= w and (bf < 0 or rf < bins[bf][1]):
                            bf = b
                        if depth < H and (re >= w) != (rf >= w):
                            stats["inv_viol"] += 1
                    if be != bf:
                        r = depth + 1
                    else:
                        nb = list(bins)
                        if be < 0:
                            nb.append((C, C))
                            be = len(nb) - 1
                        re, rf = nb[be]
                        nb[be] = (re - w, fl_p(rf - w, p))
                        nb = tuple(x for x in nb if x[0] >= wmin or x[1] >= wmin)
                        r = dfs(depth + 1, j, nb)
                    if r is not None and (best is None or r < best):
                        best = r
            memo[key] = best
            return best

        r = dfs(0, 0, ())
        if r is not None and (min_fail is None or r < min_fail):
            min_fail = r
    assert stats["inv_viol"] == 0, stats
    assert min_fail == H + 1, (min_fail, H)
    return dict(p=p, s=s, B=B, Ehi=Ehi, H=H, min_failing_N=min_fail, **stats)


def sharp_instance(p: int, s: int):
    """Explicit failing instance with N = H+1 (general form of kill G2-K5): capacity 2^p + 2^s, then
    H-1 items of weight 2^s - 1 and two items a >= b with a + b = R + 1, R = (2^p mod (2^s-1)) + 2^s - 1.
    Exact BFD: one bin, perfectly full. p-bit RN: the first residual 2^p + 1 is a tie and rounds to 2^p."""
    H = horizon(p, s)
    top = (1 << s) - 1
    R = (1 << p) % top + top
    a, b = (R + 2) // 2, (R + 1) // 2
    ws = [top] * (H - 1) + [a, b]
    return (1 << p) + (1 << s), ws


def check_bfd_sharp_instances(pmax: int = 12):
    """For all 1 <= s < p <= pmax (p >= 2): the sharp instance has N = H+1, exact BFD uses 1 bin, p-bit BFD 2."""
    n = 0
    for p in range(2, pmax + 1):
        for s in range(1, p):
            C, ws = sharp_instance(p, s)
            assert len(ws) == horizon(p, s) + 1 and sum(ws) == C and fl_p(C, p) == C
            assert all(fl_p(w, s) == w for w in ws) and ws == sorted(ws, reverse=True) and ws[0] <= C
            assert bfd(ws, C) == [0] * len(ws)
            assert bfd(ws, C, p) == [0] * (len(ws) - 1) + [1], (p, s)
            n += 1
    assert sharp_instance(24, 8) == (2 ** 24 + 256, [255] * 65793 + [129, 128])   # = kill G2-K5
    return dict(pairs_checked=n)


def check_bfd_binary32_horizon():
    """binary32 / (1,8,7): H = 65794. The kill instance (N = 65795) fails in real float32 arithmetic;
    every prefix of it of length <= 65794 and the H-item variants of the test file do not."""
    H = horizon(24, 8)
    assert H == 65794
    C, ws = sharp_instance(24, 8)
    r_ex, r32 = C, np.float32(C)
    nb32 = 1
    first_diff = None
    for k, w in enumerate(ws, start=1):
        assert r_ex >= w
        r_ex -= w
        if r32 >= np.float32(w):
            r32 = np.float32(r32 - np.float32(w))
        else:
            nb32 += 1
            first_diff = k
            break
    assert first_diff == H + 1 and nb32 == 2
    return dict(H=H, first_divergent_item=first_diff)


def run_all(verbose: bool = False):
    out = {}
    for f in (check_unit_roundoffs, check_storage_formats, check_precision_budget,
              check_bfd_sharp_instances, check_bfd_binary32_horizon):
        out[f.__name__] = f()
    out["check_bfd_horizon_toy(4,2,6,8)"] = check_bfd_horizon_toy(4, 2, 6, 8)
    out["check_bfd_horizon_toy(5,3,3,4)"] = check_bfd_horizon_toy(5, 3, 3, 4)
    if verbose:
        for k, v in out.items():
            print(k, v)
    return out


if __name__ == "__main__":
    import time
    t0 = time.time()
    run_all(verbose=True)
    print(f"all checks passed in {time.time() - t0:.2f} s")
