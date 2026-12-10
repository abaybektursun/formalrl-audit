"""Monte-Carlo checks of every probability statement in the B5 algebra piece.
Run large: OMP_NUM_THREADS=1 python3 mc.py   (the pytest file calls the same functions with small S)."""
import math, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b5_algebra as B


def _c2_and_moment(lam, k, S, rng, chunk=50000):
    """Eigen-coordinates (rotation invariance): returns c1^2 and theta_k for S Gaussian probes."""
    m = len(lam)
    c2 = np.empty(S); th = np.empty(S)
    for a in range(0, S, chunk):
        b = min(S, a + chunk)
        X2 = rng.standard_normal((b - a, m)) ** 2
        nx = X2.sum(1)
        c2[a:b] = X2[:, 0] / nx
        th[a:b] = ((X2 @ lam ** k) / nx) ** (1.0 / k)
    return c2, th


def mc_moment(lam, k, delta, S, rng):
    """S1: P(lambda_1 > theta_k eps^(-1/k)) <= delta;  S0: P(c^2 < eps) = delta exactly.
    Returns (freq_fail, freq_c2, delta, sd, min_slack_of_lower_bound)."""
    m = len(lam)
    eps = B.eps_for(delta, m)
    c2, th = _c2_and_moment(lam, k, S, rng)
    fail = lam[0] > th * eps ** (-1.0 / k)
    low_ok = np.min(lam[0] - th) / lam[0]          # theta_k <= lambda_1 always
    return fail.mean(), (c2 < eps).mean(), delta, math.sqrt(delta * (1 - delta) / S), low_ok


def mc_lanczos(lam, k, delta, S, rng, chunk=20000):
    """S2: per-sample implication c^2 >= eps  =>  xi_k >= g_k(eps) lambda_1, and frequency of failure.
    Also the full-s family: xi_k >= lambda_1 [1 - s - (1-c^2)/(c^2 T_{k-1}((1+s)/(1-s))^2)] for every sample, s grid."""
    m = len(lam)
    eps = B.eps_for(delta, m)
    g, _ = B.lanczos_g(k, eps)
    viol = 0; fails = 0; worst = np.inf
    sgrid = np.array([1e-3, 1e-2, 0.05, 0.1, 0.3, 0.6])
    for a in range(0, S, chunk):
        b = min(S, a + chunk)
        X = rng.standard_normal((m, b - a))
        c2 = X[0] ** 2 / np.sum(X ** 2, 0)
        xi = B.lanczos_ritz_batched(lam, X, k)
        if g > 0:
            fails += np.sum(lam[0] > xi / g)
            viol += np.sum((c2 >= eps) & (xi < g * lam[0] * (1 - 1e-12)))
        for s in sgrid:
            T2 = np.exp(2 * B._log_cheb(k - 1, (1 + s) / (1 - s)))
            rhs = lam[0] * (1 - s - (1 - c2) / (c2 * T2))
            worst = min(worst, float(np.min((xi - rhs) / lam[0])))
    return fails / S, viol, worst, g


def mc_bracket(lam, J, delta, S, rng):
    """S3: deterministic bracket l0 <= sigma_1 <= u0 every sample; P(u0/l0 > F_p eps^(-1/(2p))) <= delta."""
    m = len(lam)
    p = 2 ** (J + 1)
    eps = B.eps_for(delta, m)
    sig = np.sqrt(lam)
    u0 = np.sum(lam ** p) ** (1.0 / (2 * p))
    c2, th = _c2_and_moment(lam, p, S, rng)
    lprobe = np.sqrt(th)
    l0 = np.maximum(lprobe, u0 * m ** (-1.0 / (2 * p)))
    Fp = u0 / sig[0]
    det_ok = bool(np.all(l0 <= sig[0] * (1 + 1e-14)) and u0 >= sig[0])
    freq = np.mean(u0 / l0 > Fp * eps ** (-1.0 / (2 * p)))
    return det_ok, freq


def mc_kw(lam, k, s, S, rng, chunk=20000):
    """Literature consistency: power Rayleigh quotient xi_k = RQ(A^(k-1) x); KW: P(xi < (1-s) l1) <= 0.824 sqrt(m)(1-s)^(k-1/2);
    Lanczos: P(xi_k < (1-s) l1) <= 1.648 sqrt(m) exp(-sqrt(s)(2k-1))."""
    m = len(lam)
    fp = 0; fl = 0
    for a in range(0, S, chunk):
        b = min(S, a + chunk)
        X2 = rng.standard_normal((b - a, m)) ** 2
        xi_p = (X2 @ lam ** (2 * k - 1)) / (X2 @ lam ** (2 * k - 2))
        fp += np.sum(xi_p < (1 - s) * lam[0])
        X = rng.standard_normal((m, b - a))
        xi_l = B.lanczos_ritz_batched(lam, X, k)
        fl += np.sum(xi_l < (1 - s) * lam[0])
    bp = 0.824 * math.sqrt(m) * (1 - s) ** (k - 0.5)
    bl = 1.648 * math.sqrt(m) * math.exp(-math.sqrt(s) * (2 * k - 1))
    return fp / S, bp, fl / S, bl


def mc_direct_matrix(G, k, S, rng):
    """Actual probes on G (no eigen-coordinates): theta_k from moment_probe equals the eigen formula."""
    U, s, Vt = np.linalg.svd(G, full_matrices=False)
    lam = s ** 2
    errs = []
    for _ in range(S):
        x = rng.standard_normal(G.shape[0])
        th = B.moment_probe(G, x, k)
        y = U.T @ x
        th_ref = (np.sum(lam ** k * y ** 2) / np.dot(x, x)) ** (1.0 / k)
        errs.append(abs(th - th_ref) / th_ref)
    return max(errs)


if __name__ == "__main__":
    rng = np.random.default_rng(12345)
    S = 4_000_000
    print("== S0/S1 moment probe (exact Beta tail) ==")
    for m, spec in [(2, "rank1"), (16, "rank1"), (64, "rank1"), (64, "flat"), (64, "geom"), (256, "rank1")]:
        lam = np.zeros(m); lam[0] = 1.0
        if spec == "flat":
            lam[:] = 0.999; lam[0] = 1
        if spec == "geom":
            lam = 0.9 ** np.arange(m)
        for k in [3, 8]:
            for delta in [1e-2, 1e-3]:
                ff, fc, d, sd, lo = mc_moment(lam, k, delta, S if m <= 64 else S // 4, rng)
                print(f"m={m:4d} {spec:5s} k={k} delta={delta:.0e}: P(fail)={ff:.3e} P(c2<eps)={fc:.3e} "
                      f"(z={(fc-d)/sd:+.2f}) theta<=lam1 slack min={lo:.2e}")
    print("== S2 Lanczos Chebyshev certificate ==")
    for m, spec in [(32, "two"), (32, "unif"), (64, "geom")]:
        if spec == "two":
            lam = np.full(m, 0.8); lam[0] = 1
        elif spec == "unif":
            lam = np.sort(np.random.default_rng(1).uniform(0, 1, m))[::-1]; lam[0] = 1
        else:
            lam = 0.95 ** np.arange(m)
        for k in [4, 8]:
            fr, viol, worst, g = mc_lanczos(lam, k, 1e-3, 400_000, rng)
            print(f"m={m} {spec} k={k}: g={g:.4f} P(fail)={fr:.2e} (<=1e-3) implication violations={viol} min slack (s-family)={worst:.3e}")
    print("== S3 deterministic bracket ==")
    for m, J in [(64, 0), (64, 2), (256, 1)]:
        for spec in ["flat", "geom", "rank1"]:
            lam = np.zeros(m); lam[0] = 1
            if spec == "flat":
                lam[:] = 1.0
            if spec == "geom":
                lam = 0.9 ** np.arange(m)
            ok, fr = mc_bracket(lam, J, 1e-3, 1_000_000, rng)
            print(f"m={m} J={J} {spec}: deterministic ok={ok}  P(ratio > F_p eps^(-1/2p))={fr:.2e} (<=1e-3)")
    print("== KW consistency ==")
    for m, k, s in [(64, 4, 0.3), (64, 8, 0.1), (256, 6, 0.3)]:
        lam = np.concatenate(([1.0], np.full(m - 1, 1 - 1.05 * s)))
        print(f"m={m} k={k} s={s}:", mc_kw(lam, k, s, 200_000, rng))
    G = np.random.default_rng(3).standard_normal((40, 90))
    print("direct-matrix vs eigen formula max rel err:", mc_direct_matrix(G, 7, 200, rng))
