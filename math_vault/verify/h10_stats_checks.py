"""H10 statistical checks for counter-based keyed SR noise (notes/coord-4/h10_stats.md).

Noise API checked here: noise_fn(seed, row, depth, col) -> int array in [0, 2^k), numpy-broadcasting over all four
keys (seed may be an array, e.g. shape (S, 1)).  Optional sr_fn(x_f32, seed, row, depth, col) -> float32 (1,8,7) values.
Reference mixer = the recommendation (one splitmix64 finalizer round on an injective packed key plus a per-step seed key):
    key = row << 32 | depth << 16 | col                    (row < 2^32, depth < 2^16, col < 2^16)
    h   = fmix64(key + fmix64(seed * G + G)),   noise_k = h >> (64 - k)
Impl adapters: adapt_keyed_bits(keyed_bits, kbits, mixer) / adapt_keyed_sr(keyed_sr_1_8_7, kbits, mixer) wrap
impl/h10_keyed_sr.py's scalar-seed API into noise_fn / sr_fn.  Every check raises AssertionError on failure and returns its measured statistics.  Thresholds are Bonferroni-corrected
normal / Wilson-Hilferty tails at family error 1e-4 per check.  selftest_power() shows that the same checks reject two
mixers that are too weak (a bare Weyl sequence, and a single xorshift-multiply round).  run_all() takes < 3 s.
"""
from __future__ import annotations

import math

import numpy as np

U = np.uint64
G64 = U(0x9E3779B97F4A7C15)
ALPHA = 1e-4


def fmix64(z):
    """splitmix64 finalizer (Stafford Mix13); a bijection of Z/2^64."""
    z = (z ^ (z >> U(30))) * U(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> U(27))) * U(0x94D049BB133111EB)
    return z ^ (z >> U(31))


def _pack(seed, row, depth, col):
    with np.errstate(over="ignore"):
        sk = fmix64(np.asarray(seed).astype(U) * G64 + G64)
        return ((np.asarray(row).astype(U) << U(32)) | (np.asarray(depth).astype(U) << U(16))
                | np.asarray(col).astype(U)) + sk


def ref_noise(k=16):
    def f(seed, row, depth, col):
        with np.errstate(over="ignore"):
            return (fmix64(_pack(seed, row, depth, col)) >> U(64 - k)).astype(np.int64)
    return f


def weyl_noise(k=16):                 # power control 1: no mixing
    def f(seed, row, depth, col):
        with np.errstate(over="ignore"):
            return ((_pack(seed, row, depth, col) * G64) >> U(64 - k)).astype(np.int64)
    return f


def xm1_noise(k=16):                  # power control 2: a single xorshift-multiply round (1 multiply)
    def f(seed, row, depth, col):
        with np.errstate(over="ignore"):
            z = _pack(seed, row, depth, col)
            z = (z ^ (z >> U(32))) * U(0xD6E8FEB86659FD93)
            return ((z ^ (z >> U(32))) >> U(64 - k)).astype(np.int64)
    return f


def _zcrit(n_tests):
    """Two-sided normal critical value with Bonferroni over n_tests at family error ALPHA."""
    lo, hi = 0.0, 40.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if math.erfc(mid / math.sqrt(2)) > ALPHA / n_tests else (lo, mid)
    return hi


def _chi2_z(x, dof):                  # Wilson-Hilferty: chi2_dof -> approx N(0,1)
    return ((x / dof) ** (1 / 3) - (1 - 2 / (9 * dof))) / math.sqrt(2 / (9 * dof))


def _grids(seed):
    yield "row", (seed, np.arange(1 << 18)[None, :], 3, 5)
    yield "col", (seed, np.arange(16)[:, None], 7, np.arange(16384)[None, :])
    yield "depth", (seed, np.arange(4096)[:, None], np.arange(64)[None, :], 11)


def check_bit_balance(noise_fn=None, k=16, seeds=(0, 1, 2)):
    noise_fn = noise_fn or ref_noise(k)
    zs = []
    for s in seeds:
        for _, key in _grids(s):
            n = np.asarray(noise_fn(*key))
            ones = np.array([((n >> b) & 1).sum() for b in range(k)], float)
            zs += list((ones - n.size / 2) / math.sqrt(n.size / 4))
    zmax, zc = float(np.max(np.abs(zs))), _zcrit(len(zs))
    assert zmax < zc, f"bit balance |z|={zmax:.2f} >= {zc:.2f}"
    return dict(bit_balance_zmax=zmax, zcrit=zc)


def check_axis_correlation(noise_fn=None, k=16, seeds=(0, 1, 2), lags=(1, 2, 3, 64)):
    """Lagged correlation of the uniform noise along row / col / depth, lag-1 correlation of each noise bit,
    and correlation between consecutive seeds (step counters) on identical keys."""
    noise_fn = noise_fn or ref_noise(k)
    zs, var = [], (1 - 4.0 ** -k) / 12
    prev = {}
    for s in seeds:
        for g, key in _grids(s):
            n = np.asarray(noise_fn(*key))
            v = n / 2.0 ** k - (1 - 2.0 ** -k) / 2
            for lag in lags:
                if lag < v.shape[-1] // 4:
                    zs.append((v[..., :-lag] * v[..., lag:]).mean() / var * math.sqrt(v[..., lag:].size))
            for b in range(k):
                bb = 2.0 * ((n >> b) & 1) - 1
                zs.append((bb[..., :-1] * bb[..., 1:]).sum() / math.sqrt(bb[..., 1:].size))
            if g in prev:
                zs.append((prev[g] * v).mean() / var * math.sqrt(v.size))
            prev[g] = v
    zmax, zc = float(np.max(np.abs(zs))), _zcrit(len(zs))
    assert zmax < zc, f"axis correlation |z|={zmax:.2f} >= {zc:.2f}"
    return dict(corr_zmax=zmax, zcrit=zc, n_tests=len(zs))


def check_chi2_bins(noise_fn=None, k=16, seeds=(0, 1, 2)):
    """256-bin chi-square on the top 8 and the lowest 8 noise bits, and a 16x16 neighbour-pair chi-square."""
    noise_fn = noise_fn or ref_noise(k)
    zs = []
    for s in seeds:
        for _, key in _grids(s):
            n = np.asarray(noise_fn(*key))
            t4 = n >> (k - 4)
            for x in (n >> (k - 8), n & 255, t4[..., :-1] * 16 + t4[..., 1:]):
                c = np.bincount(x.ravel(), minlength=256).astype(float)
                e = c.sum() / 256
                zs.append(_chi2_z(((c - e) ** 2 / e).sum(), 255))
    zmax, zc = float(np.max(np.abs(zs))), _zcrit(len(zs))
    assert zmax < zc, f"chi2 |z|={zmax:.2f} >= {zc:.2f}"
    return dict(chi2_zmax=zmax, zcrit=zc)


def check_birthday_collisions(noise_fn=None, k=16, seed=0, m=4096):
    """2^20 32-bit words, each built from the top 16 noise bits of two adjacent keys.  Birthday spacings:
    256 samples of m = 4096 birthdays in 2^32 days, duplicate-spacing total ~ Poisson(1024).  Collisions of the top 23
    bits of the 2^20 words: exact occupancy mean and variance."""
    noise_fn = noise_fn or ref_noise(k)
    out = {}
    for g, (row, col) in (("row", (np.arange(1 << 20)[:, None], np.arange(2)[None, :])),
                          ("col", (np.arange(32)[:, None], np.arange(1 << 16)[None, :]))):
        n = np.asarray(noise_fn(seed, row, 1, col)) >> (k - 16)
        w = (n.reshape(-1, 2) * np.array([1 << 16, 1])).sum(1)
        s = np.sort(w.reshape(-1, m), axis=1)
        sp = np.sort(np.diff(s, axis=1), axis=1)
        dup, lam = float((np.diff(sp, axis=1) == 0).sum()), m ** 3 / 4.0 / 2 ** 32 * (w.size // m)
        zb = (dup - lam) / math.sqrt(lam)
        nn, mm = w.size, 2.0 ** 23
        c = nn - np.unique(w >> 9).size
        e0 = mm * (1 - 1 / mm) ** nn
        v0 = mm * (mm - 1) * (1 - 2 / mm) ** nn + e0 - e0 ** 2
        zc_ = (c - (nn - mm + e0)) / math.sqrt(v0)
        out[g] = dict(bday=dup, bday_expect=lam, z_bday=zb, coll23=c, z_coll=zc_)
    zmax, zc = max(max(abs(d["z_bday"]), abs(d["z_coll"])) for d in out.values()), _zcrit(4)
    assert zmax < zc, f"birthday/collision |z|={zmax:.2f} >= {zc:.2f}: {out}"
    return out


def _coh_cases():
    r, c = np.arange(4096), np.arange(4096)
    rr, dd = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    yield "rows_g1", (r, 4, 9), np.ones(4096)
    yield "rows_alt", (r, 4, 9), (-1.0) ** r
    yield "cols_alt", (17, 4, c), (-1.0) ** c
    yield "depth_geom", (rr.ravel(), dd.ravel(), 3), 0.9 ** dd.ravel()


def check_sr_coherence(noise_fn=None, k=16, n_seeds=1024, frac=0.3):
    """S(seed) = sum_i g_i (SR(x_i) - x_i), x constant along the axis (H3 near-identical tokens), in ulp units.
    Ideal independent SR: E S = 0, Var S = sum g^2 f(1-f).  Asserts |z| of the seed-mean and of Var_keyed/Var_ideal - 1."""
    noise_fn = noise_fn or ref_noise(k)
    f16 = int(frac * 65536)
    out, zs = {}, []
    seeds = np.arange(n_seeds)[:, None]
    for name, key, g in _coh_cases():
        up = np.asarray(noise_fn(seeds, *key)) < (f16 << (k - 16))
        S = ((up * 65536.0 - f16) / 65536.0) @ g
        V = float((g ** 2).sum()) * frac * (1 - frac)
        zm, R = S.mean() / math.sqrt(V / n_seeds), S.var(ddof=1) / V
        zr = (R - 1) / math.sqrt(2 / (n_seeds - 1))
        out[name] = dict(z_mean=float(zm), var_ratio=float(R))
        zs += [zm, zr]
    zmax, zc = float(np.max(np.abs(zs))), _zcrit(len(zs))
    assert zmax < zc, f"SR coherence |z|={zmax:.2f} >= {zc:.2f}: {out}"
    return out


def check_sr_fn(sr_fn, n_seeds=256, n_rows=2048):
    """End-to-end on the implementation's SR: values constant across rows, several fractions/exponents/signs.
    Output must be one of the two (1,8,7) neighbours, unbiased (seed-mean within z-crit) and with ideal variance."""
    xs = np.array([1.0 + 0.3 * 2 ** -7, -3.0 - 0.71 * 2 ** -6, 1e-30 * (1 + 0.5 * 2 ** -7), 7.0e5 * (1 + 2 ** -15)],
                  np.float32)
    rows = np.arange(n_rows)
    seeds = np.arange(n_seeds)[:, None]
    zs, out = [], {}
    for j, x in enumerate(xs):
        b = np.array([x], np.float32).view(np.uint32)[0]
        lo = np.array([b & 0xFFFF0000], np.uint32).view(np.float32)[0].astype(np.float64)
        hi = np.array([(b & 0xFFFF0000) + 0x10000], np.uint32).view(np.float32)[0].astype(np.float64)
        y = np.asarray(sr_fn(np.full(n_rows, x, np.float32), seeds, rows, j, 5), np.float64)
        assert np.all((y == lo) | (y == hi)), f"SR output not a (1,8,7) neighbour of {x}"
        f = (float(x) - lo) / (hi - lo)
        e = (y - float(x)) / (hi - lo)
        S = e.sum(1)
        V = n_rows * f * (1 - f)
        zm, R = S.mean() / math.sqrt(V / n_seeds), S.var(ddof=1) / V
        zs += [zm, (R - 1) / math.sqrt(2 / (n_seeds - 1))]
        out[float(x)] = dict(z_mean=float(zm), var_ratio=float(R))
    zmax, zc = float(np.max(np.abs(zs))), _zcrit(len(zs))
    assert zmax < zc, f"sr_fn unbiasedness/coherence |z|={zmax:.2f} >= {zc:.2f}: {out}"
    return out


def selftest_power():
    """The battery must reject the bare Weyl sequence and the single xorshift-multiply round."""
    rejected = {}
    for name, fn in (("weyl", weyl_noise()), ("xm1", xm1_noise())):
        for chk in (check_axis_correlation, check_chi2_bins, check_sr_coherence):
            try:
                chk(fn)
            except AssertionError:
                rejected[name] = chk.__name__
                break
        assert name in rejected, f"battery failed to reject {name}"
    return rejected


def adapt_keyed_bits(keyed_bits, kbits=16, mixer="philox", stream=0):
    """Wrap impl-style keyed_bits(seed:int, row_ids(m,), depth(m,), c0, width, stream, kbits, mixer) -> (m, width)
    into the broadcasting noise_fn(seed, row, depth, col) used by the checks (groups by seed, then by (row, depth))."""
    def f(seed, row, depth, col):
        s, r, d, c = (a.ravel() for a in np.broadcast_arrays(seed, row, depth, col))
        shape = np.broadcast(seed, row, depth, col).shape
        out = np.empty(s.size, np.int64)
        order = np.argsort(s, kind="stable")
        cuts = np.flatnonzero(np.diff(s[order])) + 1
        for idx in np.split(order, cuts):
            rr, dd, cc = r[idx], d[idx], c[idx]
            uk, inv = np.unique(rr.astype(np.int64) << 20 | dd.astype(np.int64), return_inverse=True)  # depth < 2^20
            c0 = int(cc.min())
            bits = keyed_bits(int(s[idx[0]]), uk >> 20, uk & 0xFFFFF, c0, int(cc.max()) - c0 + 1, stream, kbits, mixer)
            out[idx] = np.asarray(bits, np.int64)[inv.ravel(), cc - c0]
        return out.reshape(shape)
    return f


def adapt_keyed_sr(keyed_sr, kbits=16, mixer="philox", stream=0):
    """Wrap impl-style keyed_sr(x(n,), seed:int, row_ids(n,), depth, col_offset, kbits, stream, out, mixer) into
    sr_fn(x, seeds(S,1), rows, depth, col) -> (S, n) float32 for check_sr_fn."""
    def f(x, seeds, rows, depth, col):
        return np.stack([keyed_sr(x, int(sv), rows, depth, col, kbits, stream, "f32", mixer)
                         for sv in np.ravel(seeds)])
    return f


def run_all(noise_fn=None, k=16, sr_fn=None):
    res = dict(bits=check_bit_balance(noise_fn, k), corr=check_axis_correlation(noise_fn, k),
               chi2=check_chi2_bins(noise_fn, k), bday=check_birthday_collisions(noise_fn, k),
               coherence=check_sr_coherence(noise_fn, k))
    if sr_fn is not None:
        res["sr_fn"] = check_sr_fn(sr_fn)
    return res


if __name__ == "__main__":
    import time
    t = time.time()
    r = run_all()
    print(r)
    print(selftest_power(), f"{time.time() - t:.2f}s")
