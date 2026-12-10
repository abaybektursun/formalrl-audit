"""Executable counterexamples for kills/KILL-D1-onepass-jsd-and-canonical-basis.md (runs in a few seconds).

    python kills/kill_d1_counterexamples.py

D1-K1  exact one-pass finite monoid for skew-JSD  (colliding prefixes; translate-kernel rank grows with n)
D1-K2  canonical one-pass KL statistics are accurate on the (1,8,7) engine as p -> q
D1-K3  the non-negative pilot form is accurate for any pilot (c = 0 under a logit shift)
"""
import math
import pathlib
import sys

import mpmath as mp
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "verify"))
from test_thm_d1_streaming_divergence_monoids import (KL, U8, f32, jsd_dense, kl_canonical_187, kl_pilot_187,  # noqa: E402
                                                      kl_pilot_onepass_187)


def k1_colliding_prefixes():
    lam = 0.5
    d = np.array([-1.5, -0.5, 0.0, 0.7, 1.6])
    w0 = np.array([0.9, 1.1, 1.0, 0.8, 1.2])
    C = np.stack([np.ones(5), np.exp(d), np.exp(d) * d, d])
    null = np.linalg.svd(C)[2][-1]
    out = []
    for w in (w0, w0 + 0.05 * null):
        x = np.log(w); y = x + d
        stats = (np.exp(x).sum(), np.exp(y).sum(), (np.exp(x) * (x - y)).sum(), (np.exp(y) * (y - x)).sum())
        xs, ys = np.append(x, 0.3), np.append(y, -0.4)
        out.append((stats, KL().dense(xs[None], ys[None], None)[0], jsd_dense(xs[None], ys[None], lam)[0]))
    (s0, kl0, j0), (s1, kl1, j1) = out
    print("D1-K1(a) two 5-coordinate prefixes, common suffix (0.3, -0.4):")
    print("   max |difference of (Zp, Zq, sum e^x(x-y), sum e^y(y-x))| = %.1e" % max(abs(a - b) for a, b in zip(s0, s1)))
    print("   |KL difference| = %.1e    |JSD_1/2 difference| = %.2e" % (abs(kl0 - kl1), abs(j0 - j1)))
    assert abs(kl0 - kl1) < 1e-13 and abs(j0 - j1) > 1e-6


def k1_translate_rank():
    mp.mp.dps = 120
    lam = mp.mpf("0.5")
    ell = lambda v: mp.log(lam + (1 - lam) * mp.e ** v)
    print("D1-K1(b) rank of [h(d_a + s_b)]_{a,b<=n} at 120 digits (KL kernel h(v)=v has rank 2):")
    for n in (4, 8, 12):
        ds = [mp.mpf(-1) + mp.mpf(2) * a / (n - 1) for a in range(n)]
        ss = [mp.mpf("-0.7") + mp.mpf("1.4") * b / (n - 1) for b in range(n)]
        Mj = mp.matrix([[ell(da + sb) for sb in ss] for da in ds])
        Mk = mp.matrix([[da + sb for sb in ss] for da in ds])
        sj = mp.svd_r(Mj, compute_uv=False); sk = mp.svd_r(Mk, compute_uv=False)
        rj = sum(1 for v in sj if v > mp.mpf(10) ** -100 * sj[0]); rk = sum(1 for v in sk if v > mp.mpf(10) ** -100 * sk[0])
        print("   n = %2d: JSD kernel rank %2d (sigma_min/sigma_max = %s), KL kernel rank %d" % (n, rj, mp.nstr(sj[n - 1] / sj[0], 3), rk))
        assert rj == n and rk == 2


def close_pair(tau, M, eps, seed, shift=0.25):
    rng = np.random.default_rng(seed)
    u = rng.normal(0, tau / 2, M)
    x = (tau * np.tanh(u / tau)).astype(f32)
    y = (tau * np.tanh((u + shift + eps * rng.normal(0, 1, M)) / tau)).astype(f32)
    x64, y64 = x.astype(np.float64), y.astype(np.float64)
    return x, y, KL().dense(x64[None], y64[None], None)[0]


def k2_canonical():
    print("D1-K2 canonical (S1, S2, S3) on the (1,8,7) engine, tau = 15, M = 4096, q close to p:")
    worst_can, worst_two = 0.0, 0.0
    for seed in range(3):
        x, y, ref = close_pair(15.0, 4096, 0.01, seed)
        e_can = abs(kl_canonical_187(x, y) - ref) / ref
        e_two = abs(kl_pilot_187(x, y)[0] - ref) / ref
        worst_can, worst_two = max(worst_can, e_can), max(worst_two, e_two)
        print("   seed %d: KL = %.2e  canonical rel.err %.2e   two-pass non-negative form %.2e" % (seed, ref, e_can, e_two))
    assert worst_can > 0.3 and worst_two < 2 * U8


def shifted_pair(tau, M, shift, eps, seed):
    """y = x + shift + eps * noise inside the box (-tau, tau): p and q are close, the logits are not."""
    rng = np.random.default_rng(seed)
    x = (tau * np.tanh(rng.normal(0, tau / 6, M) / tau)).astype(f32)
    y = np.clip(x + shift + eps * rng.normal(0, 1, M), -tau + 1e-3, tau - 1e-3).astype(f32)
    x64, y64 = x.astype(np.float64), y.astype(np.float64)
    return x, y, KL().dense(x64[None], y64[None], None)[0]


def k3_pilot_zero():
    print("D1-K3 one-pass pilot monoid with pilot c = 0 under a logit shift y = x + 4 + 0.01 noise (tau = 15, M = 4096):")
    worst0, worst_good = 0.0, 0.0
    for seed in range(3):
        x, y, ref = shifted_pair(15.0, 4096, 4.0, 0.01, seed)
        e0 = abs(kl_pilot_onepass_187(x, y, 0.0)[0] - ref) / ref
        sub = slice(0, 64)
        c_good = math.log(np.exp(x[sub].astype(np.float64)).sum() / np.exp(y[sub].astype(np.float64)).sum())
        eg = abs(kl_pilot_onepass_187(x, y, c_good)[0] - ref) / ref
        worst0, worst_good = max(worst0, e0), max(worst_good, eg)
        print("   seed %d: KL = %.2e  pilot c=0 rel.err %.2e   pilot from first 64 coordinates %.2e" % (seed, ref, e0, eg))
    assert worst0 > 10 * worst_good and worst_good < 2 * U8


if __name__ == "__main__":
    k1_colliding_prefixes()
    k1_translate_rank()
    k2_canonical()
    k3_pilot_zero()
    print("all counterexamples reproduced")
