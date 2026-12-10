#!/usr/bin/env python3
"""ATTACK J3: 'est = (x^T A^k x / x^T x)^(1/k) eps^(-1/k), x Gaussian, satisfies est >= lambda_1 with probability
>= 1 - sqrt(2 eps m/pi)'.   Exit 0 == broken IN THE ENGINE (reproduced); exact arithmetic SURVIVES.
(1) Exact arithmetic: P(fail) <= P(Z < eps), Z = (q_1^T x)^2/||x||^2 ~ Beta(1/2,(m-1)/2), and
    I_eps(1/2,(m-1)/2) <= 2 sqrt(eps)/B(1/2,(m-1)/2) <= sqrt(2 eps m/pi) by Gautschi (Gamma(m/2)/Gamma((m-1)/2) < sqrt(m/2)).
    Worst spectrum = ONE dominant eigenvalue, rest 0 (equality in the first step); a flat top cluster of size c gives
    Beta(c/2,(m-c)/2), far smaller.  Ratio P/bound -> 1 (slack ~ 3/(4m) + (m-3) eps/6): the constant is TIGHT.
(2) Engine (mm = matmul_1_8_7_acc32 for every A y product): because the constant has only O(1/m + m eps) slack, a
    systematic O(u) under-estimate of lambda_1 breaks it.  A = (a/m) J, a = 1 + 0.999*2^-8, m = 512: every entry sits
    just below a rounding midpoint, rn(A) = J/m, so the engine sees lambda_1/a.  Failure iff Z < eps a^k (up to
    symmetric rounding noise), i.e. P_engine ~ a^(k/2) * P_exact.  k = 4: P/bound = 1.0062 (eps = 1e-6, analytic);
    k = 16, eps = 1e-8: measured by importance sampling on the actual engine: 1.088 x bound (15 sigma).  The measured
    excess exceeds the a^(k/2) = 1.03 bias because of a SECOND engine mechanism: x^T fl(A^k x) is not a PSD quadratic
    form -- the cancellation noise of sum_i rn(x_i) (~2^-9 ||x||/sqrt 3, comparable to the threshold sqrt(eps m))
    makes the numerator s (s + eta) negative or tiny for |s| up to several noise widths, adding failures."""
import os, sys, time
import numpy as np
from scipy.special import betainc, gammaln
sys.path.insert(0, "/workspace/claude-work/verify")
from float_formats import rn_1_8_7, matmul_1_8_7_acc32 as mm


def bound(eps, m):
    return np.sqrt(2 * eps * m / np.pi)


def main():
    t0 = time.time()
    # ---------------- (1) exact arithmetic: one dominant eigenvalue (worst case) and flat clusters
    worst = 0.0
    for m in (2, 3, 8, 64, 512, 4096, 32768):
        for eps in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10):
            if bound(eps, m) >= 1:
                continue
            p1 = betainc(0.5, (m - 1) / 2, eps)
            worst = max(worst, p1 / bound(eps, m))
    print(f"(1) exact arithmetic, one dominant eigenvalue: max P_fail/bound over grid = {worst:.6f} (< 1: survives, -> 1: tight)")
    for c in (2, 8, 32):
        m, eps = 512, 1e-4
        print(f"    flat top cluster c={c}, m={m}, eps={eps}: P_fail/bound <= {betainc(c / 2, (m - c) / 2, eps) / bound(eps, m):.3e}")
    rng = np.random.default_rng(1)
    m, eps, T = 64, 1e-3, 400000
    g = rng.standard_normal((T, 2)); r2 = rng.chisquare(m - 1, T)
    Z = g[:, 0] ** 2 / (g[:, 0] ** 2 + r2)
    print(f"    MC sanity (m={m}, eps={eps}): P(Z<eps) = {np.mean(Z < eps):.5f} vs betainc {betainc(0.5, (m - 1) / 2, eps):.5f} vs bound {bound(eps, m):.5f}")
    # ---------------- (2) engine, coherent rounding of A
    m = 512
    a = 1 + 0.999 * 2.0 ** -8
    A = np.full((m, m), a / m)
    assert np.all(rn_1_8_7(A) == np.float32(1.0 / m))
    lam1 = a                                                          # exact lambda_1(A) = a
    for k, eps in ((4, 1e-6),):
        pe = betainc(0.5, (m - 1) / 2, eps * a ** k)
        print(f"(2a) k={k}, eps={eps}, m={m}: analytic engine P_fail ~ I(eps a^k) = {pe:.6e}, bound = {bound(eps, m):.6e},"
              f" ratio = {pe / bound(eps, m):.5f}; exact-arithmetic ratio = {betainc(0.5, (m - 1) / 2, eps) / bound(eps, m):.5f}")
    k, eps, T = 16, 1e-8, 48000
    s_tau = np.sqrt(eps * a ** k * (m + 10 * np.sqrt(2 * m)))
    sig_eta = 2.0 ** -9 * np.sqrt(m / 3.0) / np.sqrt(m)                  # rounding noise of sum(rn(x_i)), in s units
    s_hi = 1.2 * s_tau + 8 * sig_eta
    s = rng.uniform(-s_hi, s_hi, T)
    V = rng.standard_normal((m, T)); V -= V.mean(0, keepdims=True); V /= np.linalg.norm(V, axis=0, keepdims=True)
    r = np.sqrt(rng.chisquare(m - 1, T))
    X = (s / np.sqrt(m))[None, :] * np.ones((m, 1)) + r[None, :] * V   # x = s 1/sqrt(m) + r v,  v ⟂ 1 uniform
    Y = X.astype(np.float32)
    for _ in range(k):
        Y = mm(A, Y)
    num = np.einsum("ij,ij->j", X, Y.astype(np.float64)); den = np.einsum("ij,ij->j", X, X)
    with np.errstate(invalid="ignore"):
        est = np.where(num > 0, (num / den) ** (1.0 / k), 0.0) * eps ** (-1.0 / k)
    fail_eng = est < lam1
    fail_ex = (s ** 2 / den) < eps                                     # exact: x^T A^k x = a^k s^2
    print(f"     s_hi = {s_hi:.3e}, max |s| among engine failures = {np.abs(s[fail_eng]).max():.3e}")
    w = np.exp(-0.5 * s ** 2) / np.sqrt(2 * np.pi) * 2 * s_hi          # importance weight phi(s)/q(s)
    assert np.abs(s[fail_eng]).max() < 0.85 * s_hi                      # proposal covers the whole failure region
    P_eng = np.mean(w * fail_eng); se_eng = np.std(w * fail_eng) / np.sqrt(T)
    P_ex = np.mean(w * fail_ex)
    d = w * (fail_eng.astype(float) - fail_ex); P_diff, se_diff = d.mean(), d.std() / np.sqrt(T)
    B = bound(eps, m); P_an = betainc(0.5, (m - 1) / 2, eps)
    P_eng_paired = P_an + P_diff                                       # exact P_exact + paired engine-minus-exact estimate
    print(f"(2b) k={k}, eps={eps}, m={m}, T={T} importance samples on the ENGINE estimator ({time.time() - t0:.1f}s):")
    print(f"     bound = {B:.5e};  P_exact analytic = {P_an:.5e} (ratio {P_an / B:.4f}); IS P_exact = {P_ex:.5e}")
    print(f"     IS P_engine = {P_eng:.5e} +- {se_eng:.1e} (ratio {P_eng / B:.4f});  paired: P_engine = {P_eng_paired:.5e}"
          f" +- {se_diff:.1e} (ratio {P_eng_paired / B:.4f}, {(P_eng_paired - B) / se_diff:.1f} sigma above the bound)")
    broken = (P_eng_paired - B) > 4 * se_diff
    print(f"J3 broken in the engine: {broken}; exact arithmetic survives: {worst < 1}  ({time.time() - t0:.1f}s)")
    return 0 if (broken and worst < 1) else 1


if __name__ == "__main__":
    sys.exit(main())
