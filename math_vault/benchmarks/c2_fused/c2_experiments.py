"""
Reproduces every measured table of the C2 precision piece.   ~6 s single-threaded.

    OMP_NUM_THREADS=1 python3 c2_experiments.py > c2_experiments_out.txt
"""
from __future__ import annotations

import os as _os, sys as _sys
VERIFY_DIR = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))), "verify")
_sys.path.insert(0, VERIFY_DIR)
import math
import os
import sys
from fractions import Fraction as Fr

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import c2_engine as E

ff = E.ff
M, N = 64, 32
nrm = np.linalg.norm


def weights(kind, rng, m, d):
    g = rng.standard_normal((m, d)) if kind == "gauss" else rng.standard_t(3, (m, d))
    return g.astype(np.float32)


# ------------------------------------------------------------------------------------------ T1
def table_t1():
    print("== T1  dequantisation rounding set  rn_1_8_7(s*c) != s*c,  s = k/128 * 2^e")
    ks = list(range(128, 256))
    r = {k: int(E.rn3k_residual(k)) for k in ks}
    bad = 0
    tot = 0
    for e in range(-110, 111):
        s = np.ldexp(np.array(ks) / 128.0, e).astype(np.float32)
        p = (s[:, None] * E.GRID[None, :])
        got = ff.rn_1_8_7(p).astype(np.float64)
        p64 = p.astype(np.float64)
        kk = np.array(ks, dtype=np.float64)[:, None]
        rr = np.array([r[k] for k in ks], dtype=np.float64)[:, None]
        pred = np.where(E.is_three_type(E.GRID)[None, :], p64 / (3 * kk) * (3 * kk + rr), p64)
        bad += int((got != pred).sum())
        tot += got.size
    print(f"exhaustive: {tot} (k, code, exponent) triples, e in [-110, 110]; closed-form mismatches = {bad}")
    inex = [k for k in ks if r[k] != 0]
    ties = [k for k in ks if E.is_tie_k(k)]
    print(f"inexact significands: {len(inex)}/128   exact ties: {len(ties)}   non-ties: {len(inex) - len(ties)}")
    print(f"affected (k,c) pairs: {len(inex) * 6}/1920 = {Fr(len(inex) * 6, 1920)} = {len(inex) * 6 / 1920:.6f}"
          f"   (of the 14 nonzero codes: {len(inex) * 6 / 1792:.6f};  of 3-type codes: {len(inex) / 128:.6f})")
    rel = {k: Fr(r[k], 3 * k) for k in ks}
    mx = max(abs(v) for v in rel.values())
    print(f"max |rel err| = {mx} = {float(mx):.6e} = {float(mx) * 256:.5f} u  at k = {[k for k in ks if abs(rel[k]) == mx]}")
    print(f"max over ties = {max(abs(rel[k]) for k in ties)},  max over non-ties = {max(abs(rel[k]) for k in inex if k not in ties)}")
    ms3 = sum(v * v for v in rel.values()) / 128
    print(f"RMS rel err: 3-type codes {math.sqrt(ms3):.6e} ({math.sqrt(ms3) * 256:.4f} u);"
          f" all 15 codes {math.sqrt(ms3 * 6 / 15):.6e}; 14 nonzero codes {math.sqrt(ms3 * 6 / 14):.6e}")
    b3 = sum(rel.values()) / 128
    print(f"mean signed rel err (magnitude bias), uniform k: 3-type {float(b3):+.4e} ({float(b3) * 256:+.5f} u);"
          f" all codes {float(b3 * 6 / 15):+.4e};  mean |rel err| 3-type {float(sum(abs(v) for v in rel.values()) / 128):.4e}")
    rng = np.random.default_rng(0)
    for kind in ("gauss", "t3"):
        C, Sc = E.quantize(weights(kind, rng, 4000, 256))
        W = E.dequant_exact(C, Sc)
        W187 = E.dequant_187(C, Sc).astype(np.float64)
        k, _ = E.scale_significand(Sc)
        R = W187 != W
        t3 = E.is_three_type(C)
        print(f"data ({kind}): P(k inexact) {np.mean(E.rn3k_residual(k) != 0):.4f}  P(k tie) {np.mean(E.is_tie_k(k)):.4f}"
              f"  entries on rounding set {R.mean():.4f}  3-type entries {t3.mean():.4f}  3-type mass {np.sum(W[t3] ** 2) / np.sum(W ** 2):.4f}"
              f"  mass on rounding set {np.sum(W[R] ** 2) / np.sum(W ** 2):.4f}"
              f"  ||W187-What||_F/||What||_F {nrm(W187 - W) / nrm(W):.4e}  code-0 entries {np.mean(C == 0):.4f}")


# ------------------------------------------------------------------------------------------ T2
def table_t2():
    print("\n== T2  forward:  SAA (fused) vs materialised W187;  M=64, N=32, 8 seeds;  reference What*rn(X) in binary64")
    print("kind   d    | SAA cw-max  cw-rms   bound g_{d/16+15} | MAT cw-max  cw-rms  | Frobenius SAA   MAT   | MAT/SAA | total err vs exact X: SAA  MAT  MAT/SAA | exact block sums")
    for kind in ("gauss", "t3"):
        for d in (64, 256, 1024):
            acc = []
            for seed in range(8):
                rng = np.random.default_rng(1000 * d + seed)
                C, Sc = E.quantize(weights(kind, rng, M, d))
                X = rng.standard_normal((N, d)).astype(np.float32)
                W = E.dequant_exact(C, Sc)
                xh = ff.rn_1_8_7(X).astype(np.float64)
                ref = xh @ W.T
                den = np.abs(xh) @ np.abs(W).T
                Zs = E.forward_saa(X, C, Sc).astype(np.float64)
                Zm = E.forward_materialised(X, C, Sc).astype(np.float64)
                es, em = np.abs(Zs - ref) / den, np.abs(Zm - ref) / den
                Zt = X.astype(np.float64) @ W.T
                T = E._block_products_fwd(X, C, 16).astype(np.float64)
                Tex = np.einsum("nbl,mbl->bnm", xh.reshape(N, -1, 16), C.astype(np.float64).reshape(M, -1, 16))
                acc.append([es.max(), np.sqrt(np.mean(es ** 2)), em.max(), np.sqrt(np.mean(em ** 2)),
                            nrm(Zs - ref) / nrm(ref), nrm(Zm - ref) / nrm(ref),
                            nrm(Zs - Zt) / nrm(Zt), nrm(Zm - Zt) / nrm(Zt), np.mean(T == Tex)])
            a = np.array(acc)
            mx, mn = a.max(0), a.mean(0)
            print(f"{kind:5s} {d:5d} | {mx[0]:.2e}  {mn[1]:.2e}  {E.c_saa(d):.2e}        | {mx[2]:.2e}  {mn[3]:.2e} |"
                  f" {mn[4]:.2e}  {mn[5]:.2e} | {mn[5] / mn[4]:8.0f} | {mn[6]:.3e} {mn[7]:.3e} {mn[7] / mn[6]:.3f} | {mn[8]:.4f}")
    print(f"worst-case bound ratio (1/261)/gamma_(d/16+15): " + ", ".join(f"d={d}: {E.EPS_DEQ_MAX / E.c_saa(d):.0f}" for d in (64, 256, 1024)))


# ------------------------------------------------------------------------------------------ T3
def table_t3():
    print("\n== T3  adjoint Xbar = Zbar What:  relative Frobenius error vs exact Zbar*What;  M=64, N=32, 8 seeds")
    print("Zbar      kind   d    |  SBR       MAT      MAT/SBR | SBR-split2 (2 GEMM)  MAT-split2 (2 GEMM)  MAT+resid (2 GEMM) | cw-max SBR  MAT")
    fns = [E.adjoint_sbr, E.adjoint_materialised, E.adjoint_sbr_split2, E.adjoint_materialised_split2,
           E.adjoint_materialised_resid]
    for zkind in ("binary32", "(1,8,7)"):
        for kind in ("gauss", "t3"):
            for d in (64, 256, 1024):
                acc = []
                for seed in range(8):
                    rng = np.random.default_rng(77 * d + seed)
                    C, Sc = E.quantize(weights(kind, rng, M, d))
                    Zb = rng.standard_normal((N, M)).astype(np.float32)
                    if zkind != "binary32":
                        Zb = ff.rn_1_8_7(Zb)
                    W = E.dequant_exact(C, Sc)
                    Z64 = Zb.astype(np.float64)
                    ref = Z64 @ W
                    den = np.abs(Z64) @ np.abs(W)
                    row = []
                    for f in fns:
                        o = f(Zb, C, Sc).astype(np.float64)
                        row += [nrm(o - ref) / nrm(ref), np.max(np.abs(o - ref) / den)]
                    acc.append(row)
                a = np.array(acc)
                mn, mx = a.mean(0), a.max(0)
                print(f"{zkind:9s} {kind:5s} {d:5d} | {mn[0]:.3e} {mn[2]:.3e} {mn[2] / mn[0]:.3f}   | {mn[4]:.3e}"
                      f"            {mn[6]:.3e}            {mn[8]:.3e}          | {mx[1]:.2e} {mx[3]:.2e}")
    print(f"proven constants: c_sbr(binary32 Zbar) = {E.c_sbr(M):.6e}, c_sbr((1,8,7) Zbar) = {E.c_sbr(M, True):.6e},"
          f" c_mat = {E.c_adj_mat(M):.6e}, 2u+u^2 = {2 * E.U8 + E.U8 ** 2:.6e}")


# ------------------------------------------------------------------------------------------ T4
def table_t4():
    print("\n== T4  low-rank path  Y = alpha (X A^T) B^T  through the engine;  M=64, N=32")
    print(" s    d   | cw-max err/(|a||X||A^T||B^T|)  cw-rms    bound c_lr | Frobenius rel err vs exact x   vs rn(x)")
    for s in (4, 32):
        for d in (64, 256, 1024):
            acc = []
            for seed in range(8):
                rng = np.random.default_rng(5 * d + s + seed)
                A = (rng.standard_normal((s, d)) / np.sqrt(d)).astype(np.float32)
                B = rng.standard_normal((M, s)).astype(np.float32)
                X = rng.standard_normal((N, d)).astype(np.float32)
                a = float(np.float32(0.37))
                X64, A64, B64 = (v.astype(np.float64) for v in (X, A, B))
                Y = E.lowrank_forward(X, A, B, a).astype(np.float64)
                ref = a * (X64 @ A64.T) @ B64.T
                den = a * (np.abs(X64) @ np.abs(A64).T) @ np.abs(B64).T
                refh = a * (ff.rn_1_8_7(X).astype(np.float64) @ A64.T) @ B64.T
                e = np.abs(Y - ref) / den
                acc.append([e.max(), np.sqrt(np.mean(e ** 2)), nrm(Y - ref) / nrm(ref), nrm(Y - refh) / nrm(refh)])
            a_ = np.array(acc)
            print(f"{s:2d} {d:5d}  | {a_[:, 0].max():.3e}                     {a_[:, 1].mean():.3e} {E.c_lowrank(d, s):.4e} |"
                  f" {a_[:, 2].mean():.4e}                    {a_[:, 3].mean():.4e}")

    print(" gauge / re-balancing statistics (d=256, 400 paired trials; rel Frobenius error vs exact operator on rn(x))")

    def variants(A, B, rng):
        s = A.shape[0]
        Dg = 10.0 ** rng.uniform(-3, 3, size=s)
        Dp = np.ldexp(1.0, rng.integers(-20, 21, size=s))
        Q, R = np.linalg.qr(B)
        U, S, Vt = np.linalg.svd(B @ A, full_matrices=False)
        out = {"identity": (A, B), "pow2 diag": (Dp[:, None] * A, B / Dp[None, :]),
               "non-pow2 diag": (Dg[:, None] * A, B / Dg[None, :]), "QR (B=Q)": (R @ A, Q),
               "SVD-balanced": (np.sqrt(S[:s])[:, None] * Vt[:s], U[:, :s] * np.sqrt(S[:s])[None, :])}
        U1, _ = np.linalg.qr(rng.standard_normal((s, s)))
        V1, _ = np.linalg.qr(rng.standard_normal((s, s)))
        for kap in (1e2, 1e4, 1e8):
            sv = np.logspace(0, np.log10(kap), s)
            Ai, Bi = (U1 * sv) @ V1.T @ A, B @ V1 @ (U1 / sv).T
            out[f"T kappa={kap:.0e}"] = (Ai, Bi)
            if kap == 1e4:
                Q2, R2 = np.linalg.qr(Bi)
                out["T 1e4 -> QR"] = (R2 @ Ai, Q2)
        return out

    for s in (4, 32):
        res = {}
        for seed in range(400):
            rng = np.random.default_rng(900 + seed)
            A = rng.standard_normal((s, 256)) / 16.0
            B = rng.standard_normal((M, s))
            X = rng.standard_normal((N, 256)).astype(np.float32)
            xh = ff.rn_1_8_7(X).astype(np.float64)
            for name, (A2, B2) in variants(A, B, rng).items():
                A32, B32 = A2.astype(np.float32), B2.astype(np.float32)
                ref = (xh @ A32.astype(np.float64).T) @ B32.astype(np.float64).T
                Y = E.lowrank_forward(X, A32, B32, 1.0)
                cond = nrm((np.abs(xh) @ np.abs(A32.astype(np.float64)).T) @ np.abs(B32.astype(np.float64)).T) / nrm(ref)
                res.setdefault(name, []).append([nrm(Y - ref) / nrm(ref), cond])
        base = np.array(res["identity"])[:, 0]
        for name, v in res.items():
            v = np.array(v)
            lr = np.log(v[:, 0] / base)
            print(f"  s={s:2d} {name:15s} rel err {v[:, 0].mean():.4e}   paired log-ratio vs identity {lr.mean():+.4f} +- {lr.std() / np.sqrt(len(lr)):.4f}"
                  f"   cond || |x||A^T||B^T| ||/||xA^TB^T|| = {v[:, 1].mean():.3e}")


# ------------------------------------------------------------------------------------------ T5
def table_t5():
    print("\n== T5  absorption of delta = alpha B A into W187' = rn(Sc*C + delta);  M=64, d=256, 4 seeds")
    print("kind  s   r=||d||/||What|| | absorbed entries (nonzero codes) | surviving mass  of which on code 0 | tie flips | cos(d_eff, d) | ||d_eff - d||/||d|| | ||W187'-(What+d)||/||d|| | fused operand err/||d||")
    for kind in ("gauss", "t3"):
        for s in (4, 32):
            for r in (1e-6, 1e-4, 1e-3, 2.0 ** -9, 2.0 ** -8, 1e-2, 3e-2, 1e-1, 3e-1, 1.0):
                acc = []
                for seed in range(4):
                    rng = np.random.default_rng(seed * 7 + s)
                    C, Sc = E.quantize(weights(kind, rng, M, 256))
                    W = E.dequant_exact(C, Sc)
                    A = rng.standard_normal((s, 256)).astype(np.float32)
                    B = rng.standard_normal((M, s)).astype(np.float32)
                    BA = B.astype(np.float64) @ A.astype(np.float64)
                    alpha = float(np.float32(r * nrm(W) / nrm(BA)))
                    dl = alpha * BA
                    W187 = E.dequant_187(C, Sc).astype(np.float64)
                    Wm = E.merged_weight_187(C, Sc, A, B, alpha).astype(np.float64)
                    ab = Wm == W187
                    assert np.array_equal(ab, E.absorbed_closed_form(W, dl))
                    zero = C == 0
                    mass = dl ** 2
                    k, _ = E.scale_significand(Sc)
                    tie = np.repeat(E.is_tie_k(k), 16, axis=1) & E.is_three_type(C)
                    deff = Wm - W187
                    fd = alpha * (ff.rn_1_8_7(B).astype(np.float64) @ ff.rn_1_8_7(A).astype(np.float64))
                    acc.append([np.mean(ab[~zero]), mass[~ab].sum() / mass.sum(), mass[zero].sum() / mass.sum(),
                                np.mean(~ab & tie), np.sum(deff * dl) / (nrm(deff) * nrm(dl)), nrm(deff - dl) / nrm(dl),
                                nrm(Wm - (W + dl)) / nrm(dl), nrm(fd - dl) / nrm(dl)])
                a = np.mean(acc, 0)
                print(f"{kind:5s} {s:2d}  {r:9.3e}        | {a[0]:.4f}                           | {a[1]:.4f}          {a[2]:.4f}"
                      f"             | {a[3]:.4f}    | {a[4]:.3f}         | {a[5]:.3e}           | {a[6]:.3e}                | {a[7]:.3e}")


# ------------------------------------------------------------------------------------------ T6
def table_t6():
    print("\n== T6  quantiser statistics (2000 x 256 samples per distribution)")
    rng = np.random.default_rng(1)
    for kind in ("uniform", "gauss", "t3"):
        G = {"uniform": rng.uniform(-1, 1, (2000, 256)), "gauss": rng.standard_normal((2000, 256)),
             "t3": rng.standard_t(3, (2000, 256))}[kind].astype(np.float32)
        C, Sc = E.quantize(G)
        W = E.dequant_exact(C, Sc)
        am = np.abs(G).reshape(2000, 16, 16).max(-1, keepdims=True).astype(np.float64)
        rel = np.abs(W - G).reshape(2000, 16, 16) / am
        print(f"{kind:8s} max err/amax {rel.max():.5f}  rms err/amax {np.sqrt(np.mean(rel ** 2)):.5f}"
              f"  ||What-G||_F/||G||_F {nrm(W - G) / nrm(G):.4f}  code-0 frac {np.mean(C == 0):.4f}")
    print(f"worst-case err/amax bound (1/6)(1+1/257) = {(1 + 1 / 257) / 6:.6f};  max amax/scale = 6*257/256 = {6 * 257 / 256}")

    def rn_bits(x, drop):
        b = np.asarray(x, np.float32).view(np.uint32)
        lsb = (b >> np.uint32(drop)) & np.uint32(1)
        return ((b + np.uint32((1 << (drop - 1)) - 1) + lsb) & np.uint32((0xFFFFFFFF >> drop) << drop)).view(np.float32)

    print("scale significand width vs quantisation error and materialisation error (gauss / t3):")
    for kind in ("gauss", "t3"):
        G = weights(kind, rng, 2000, 256)
        blocks = G.reshape(2000, 16, 16)
        amax = np.abs(blocks).max(-1, keepdims=True)
        line = []
        for bits in (8, 7, 6, 5, 4):
            sc = rn_bits(amax / np.float32(6.0), 24 - bits)
            idx = np.argmin(np.abs((blocks / sc)[..., None] - E.GRID), -1)
            C, Sc = E.GRID[idx].reshape(G.shape), sc.squeeze(-1)
            W = E.dequant_exact(C, Sc)
            W187 = E.dequant_187(C, Sc).astype(np.float64)
            line.append(f"{bits}b: qerr {nrm(W - G) / nrm(G):.5f} inexact {np.mean(W187 != W):.4f} ||W187-What||/||What|| {nrm(W187 - W) / nrm(W):.2e}")
        print(f"  {kind:5s} " + " | ".join(line))


# ------------------------------------------------------------------------------------------ T7
def table_t7():
    print("\n== T7  z = (What + alpha B A) x:  fused (SAA + engine low-rank) vs merged W187';  M=64, N=32, 6 seeds")
    print("kind   d    s  r     | operator err vs exact op on rn(x): fused   merged   F/M    | total err vs exact x: fused   merged   F/M   | max err/bound fused  merged")
    for kind in ("gauss", "t3"):
        for d in (64, 256, 1024):
            for s in (4, 32):
                for r in (1e-3, 1e-2, 1e-1, 1.0):
                    acc = []
                    for seed in range(6):
                        rng = np.random.default_rng(seed * 13 + d + s)
                        C, Sc = E.quantize(weights(kind, rng, M, d))
                        W = E.dequant_exact(C, Sc)
                        A = rng.standard_normal((s, d)).astype(np.float32)
                        B = rng.standard_normal((M, s)).astype(np.float32)
                        A64, B64 = A.astype(np.float64), B.astype(np.float64)
                        BA = B64 @ A64
                        alpha = float(np.float32(r * nrm(W) / nrm(BA)))
                        X = rng.standard_normal((N, d)).astype(np.float32)
                        xh = ff.rn_1_8_7(X).astype(np.float64)
                        Weff = W + alpha * BA
                        z, zh = X.astype(np.float64) @ Weff.T, xh @ Weff.T
                        zf = E.fused_forward(X, C, Sc, A, B, alpha).astype(np.float64)
                        zm = E.merged_forward(X, C, Sc, A, B, alpha).astype(np.float64)
                        T1 = np.abs(xh) @ np.abs(W).T
                        T2 = abs(alpha) * (np.abs(xh) @ np.abs(A64).T) @ np.abs(B64).T
                        c1f, c2f = E.gamma(d // 16 + 16), (1 + E.U8P) ** 3 * (1 + E.gamma(d + s)) - 1
                        um = E.U8P + 1.01 * E.U32
                        c1m = um + E.gamma(d - 1) * (1 + um)
                        bf = np.max(np.abs(zf - zh) / (c1f * T1 + c2f * T2))
                        bm = np.max(np.abs(zm - zh) / (c1m * (np.abs(xh) @ np.abs(Weff).T)))
                        acc.append([nrm(zf - zh) / nrm(zh), nrm(zm - zh) / nrm(zh), nrm(zf - z) / nrm(z), nrm(zm - z) / nrm(z), bf, bm])
                    a = np.array(acc)
                    m = a.mean(0)
                    print(f"{kind:5s} {d:5d} {s:2d}  {r:.0e} |                                    {m[0]:.3e} {m[1]:.3e} {m[0] / m[1]:.4f} |"
                          f"                       {m[2]:.3e} {m[3]:.3e} {m[2] / m[3]:.3f} | {a[:, 4].max():.3f} {a[:, 5].max():.3f}")


def table_ripple():
    print("\n== T4c  one (1,8,7) rounding of sigma*N(0,1): mass-weighted relative error ||rn(w)-w||/||w|| vs sigma (2e6 samples)")
    g = np.random.default_rng(0).standard_normal(2_000_000)
    out = []
    for sig in 2.0 ** np.linspace(0, 1, 9):
        w = (sig * g).astype(np.float32)
        out.append(nrm(ff.rn_1_8_7(w).astype(np.float64) - w) / nrm(w.astype(np.float64)))
    print("sigma = 2^(j/8), j=0..8: " + " ".join(f"{v:.4e}" for v in out))
    print(f"min {min(out):.4e} max {max(out):.4e} (ripple {max(out) / min(out) - 1:.2%});"
          f" log-uniform significand model 2^-8/sqrt(3)*sqrt(0.375/ln 2) = {2 ** -8 / np.sqrt(3) * np.sqrt(0.375 / np.log(2)):.4e}")


def table_t7_adjoint():
    print("\n== T7b  xbar = zbar (What + alpha B A):  fused (SBR + engine low-rank) vs merged;  d=256, s=32, 6 seeds; rel Frobenius error")
    print("Zbar      kind  r     | fused      merged     F/M")
    for zkind in ("binary32", "(1,8,7)"):
        for kind in ("gauss", "t3"):
            for r in (1e-2, 1e-1, 1.0):
                acc = []
                for seed in range(6):
                    rng = np.random.default_rng(seed * 17 + 3)
                    C, Sc = E.quantize(weights(kind, rng, M, 256))
                    W = E.dequant_exact(C, Sc)
                    A = rng.standard_normal((32, 256)).astype(np.float32)
                    B = rng.standard_normal((M, 32)).astype(np.float32)
                    BA = B.astype(np.float64) @ A.astype(np.float64)
                    alpha = float(np.float32(r * nrm(W) / nrm(BA)))
                    Zb = rng.standard_normal((N, M)).astype(np.float32)
                    if zkind != "binary32":
                        Zb = ff.rn_1_8_7(Zb)
                    ref = Zb.astype(np.float64) @ (W + alpha * BA)
                    xf = E.fused_adjoint_x(Zb, C, Sc, A, B, alpha)
                    xm = E.merged_adjoint_x(Zb, C, Sc, A, B, alpha)
                    acc.append([nrm(xf - ref) / nrm(ref), nrm(xm - ref) / nrm(ref)])
                m = np.mean(acc, 0)
                print(f"{zkind:9s} {kind:5s} {r:.0e} | {m[0]:.3e}  {m[1]:.3e}  {m[0] / m[1]:.3f}")


def table_t2_stored():
    print("\n== T2b  forward with X already stored in (1,8,7) (rn(X) = X): TOTAL relative Frobenius error;  8 seeds")
    for kind in ("gauss", "t3"):
        for d in (64, 256, 1024):
            acc = []
            for seed in range(8):
                rng = np.random.default_rng(1000 * d + seed)
                C, Sc = E.quantize(weights(kind, rng, M, d))
                X = ff.rn_1_8_7(rng.standard_normal((N, d)).astype(np.float32))
                ref = X.astype(np.float64) @ E.dequant_exact(C, Sc).T
                acc.append([nrm(E.forward_saa(X, C, Sc) - ref) / nrm(ref), nrm(E.forward_materialised(X, C, Sc) - ref) / nrm(ref),
                            nrm(E.forward_materialised_resid(X, C, Sc) - ref) / nrm(ref)])
            m = np.mean(acc, 0)
            print(f"{kind:5s} {d:5d} | SAA {m[0]:.3e}  MAT {m[1]:.3e}  MAT/SAA {m[1] / m[0]:8.0f} | MAT + exact residual GEMM {m[2]:.3e}")


if __name__ == "__main__":
    table_t1()
    table_t2()
    table_t3()
    table_t4()
    table_t5()
    table_t6()
    table_t7()
    table_t7_adjoint()
    table_t2_stored()
    table_ripple()
