"""Generate B5 algebra tables + large Monte-Carlo checks.  Run: OMP_NUM_THREADS=1 python3 tables.py"""
import math, sys, os, json, time
import numpy as np
import mpmath as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../verify")))
import b5_algebra as B
import b1_chainlib as C

out = {}
NS = [1024, 2048, 4096, 8192, 16384, 32768]

# ---------------------------------------------------------------- Beta tail vs bound
print("== Beta tail: exact I_eps vs sqrt(2 eps m/pi) ==")
mp.mp.dps = 50
rows = []
for m in [2, 3, 8, 64, 256, 1024, 8192]:
    for delta in [1e-3, 1e-6, 1e-12]:
        eps = B.eps_for(delta, m)
        ex = mp.betainc(mp.mpf(1) / 2, mp.mpf(m - 1) / 2, 0, eps, regularized=True)
        bd = B.beta_tail_bound(eps, m)
        rows.append((m, delta, eps, float(ex), bd, bd / float(ex)))
        print(f"m={m:5d} delta={delta:.0e} eps={eps:.4e} exact(mp)={float(ex):.6e} bound={bd:.6e} ratio={bd/float(ex):.4f}")
out["beta"] = rows

# ---------------------------------------------------------------- overshoot per k: moment vs Dixon vs Lanczos vs KW
print("\n== sigma-overshoot certified with prob 1-delta, m=1024 (N=4096) ==")
m = 1024
for delta in [1e-6, 1e-12]:
    eps = B.eps_for(delta, m)
    print(f"delta={delta:g} eps={eps:.3e}")
    print(" k | moment eps^(-1/2k) | Dixon (0.8sqrt m/d)^(1/k) | KW-power | Lanczos(Cheb, ours) | KW-Lanczos")
    for k in [4, 8, 16, 24, 32, 64, 128]:
        fm = eps ** (-1 / (2 * k)); fd = B.dixon_f(k, delta, m)
        g = B.lanczos_g(k, eps)[0]; fl = g ** -0.5 if g > 0 else math.inf
        print(f"{k:4d} | {fm:9.5f} | {fd:9.5f} | {B.kw_power_f(k, delta, m):9.5f} | {fl:9.5f} | {B.kw_lanczos_f(k, delta, m):9.5f}")

# ---------------------------------------------------------------- optimal k and FLOP crossover
print("\n== minimal k / J and FLOPs, m=N/4, n=N ==")
FS = [4.0, 2.0, 1.5, 2 ** 0.25, 1.1, 1.05, 1.02, 1.01]
cost_rows = []
for delta in [1e-6, 1e-12]:
    print(f"--- delta = {delta:g}")
    print("   N    f     | J  ladder GF | k_mom  mom GF | k_Lz  Lz GF | ladder/mom  ladder/Lz")
    for N in NS:
        m, n = N // 4, N
        for f in FS:
            J = B.J_ladder(f, m); km = B.k_moment(f, delta, m); kl = B.k_lanczos(f, delta, m)
            fl = B.flops_ladder(m, n, J); fm = B.flops_moment(m, n, km); fz = B.flops_lanczos(m, n, kl)
            cost_rows.append(dict(N=N, delta=delta, f=f, J=J, k_mom=km, k_lz=kl, F_ladder=fl, F_mom=fm, F_lz=fz))
            print(f"{N:6d} {f:7.4f} | {J:2d} {fl/1e9:9.3f} | {km:5d} {fm/1e9:8.4f} | {kl:4d} {fz/1e9:7.4f} | {fl/fm:8.2f} {fl/fz:8.2f}")
out["costs"] = cost_rows

print("\n== crossover f*: probe cheaper than ladder for every f >= f* (scan) ==")
cross = []
for delta in [1e-6, 1e-12]:
    for N in NS:
        m, n = N // 4, N
        fgrid = np.exp(np.linspace(np.log(1.0005), np.log(4), 1500))
        fm_star = fl_star = None
        for f in fgrid[::-1]:
            J = B.J_ladder(f, m)
            if B.flops_moment(m, n, B.k_moment(f, delta, m)) <= B.flops_ladder(m, n, J):
                fm_star = f
            else:
                break
        for f in fgrid[::-1]:
            J = B.J_ladder(f, m)
            kl = B.k_lanczos(f, delta, m)
            if kl is not None and B.flops_lanczos(m, n, kl) <= B.flops_ladder(m, n, J):
                fl_star = f
            else:
                break
        cross.append((delta, N, fm_star, fl_star))
        print(f"delta={delta:g} N={N:6d}: moment wins for f >= {fm_star:.5f}; Lanczos wins for f >= {fl_star:.5f}")
out["cross"] = cross

# ---------------------------------------------------------------- B1 depths
print("\n== THM-B1 noise-free quintic greedy depth T(rho0 = 1/(kappa F)) ==")


def depth(rho0, target, Tmax=30):
    r = C.greedy_recursion(rho0, 5, Tmax, eta=0, dps=30)
    for t, e in enumerate(r["eps"]):
        if e is not None and e <= target:
            return t
    return None


FD = [1.0, 1.01, 1.05, 1.1, 2 ** 0.25, 1.5, 2.0, 3.0, 4.0, 4.257, 8.0, 16.0, 64.0]
dep = {}
for target, tname in [(1e-3, "1e-3"), (2.0 ** -8, "2^-8")]:
    print(f"target {tname}:  F = " + " ".join(f"{F:6.3f}" for F in FD))
    for kap in [1e2, 1e3, 1e4]:
        Ts = [depth(1.0 / (kap * F), target) for F in FD]
        dep[(tname, kap)] = Ts
        print(f"  kappa={kap:7.0e}:      " + " ".join(f"{T:6d}" for T in Ts))
out["depth"] = {f"{k[0]}|{k[1]:g}": v for k, v in dep.items()}

# overshoot thresholds: largest F with no extra stage
print("\n== largest F with zero extra stages (bisection on F), and with +1 stage ==")
for target, tname in [(1e-3, "1e-3"), (2.0 ** -8, "2^-8")]:
    for kap in [1e2, 1e3, 1e4]:
        T0 = depth(1.0 / kap, target)
        res = []
        for extra in [0, 1]:
            lo, hi = 1.0, 64.0
            for _ in range(40):
                mid = math.sqrt(lo * hi)
                if depth(1.0 / (kap * mid), target) <= T0 + extra:
                    lo = mid
                else:
                    hi = mid
            res.append(lo)
        print(f"  {tname} kappa={kap:g}: T(F=1)={T0}; F_max(+0)={res[0]:.4f}  F_max(+1)={res[1]:.4f}")

json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "algebra_tables.json"), "w"), default=str, indent=1)
