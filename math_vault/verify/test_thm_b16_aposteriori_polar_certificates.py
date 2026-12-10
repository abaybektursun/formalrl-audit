"""
Gate-2 verification for THM-B16 (a-posteriori rigorous orthogonality certificates for the impl/b1 polar chain).

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q verify/test_thm_b16_aposteriori_polar_certificates.py

Tests impl/b16_aposteriori_polar_certificates.py directly against binary64 oracles (SVD / eigvalsh, float64 stage maps).
 P1 (parity)   polar_187_certified == impl/b1.polar_187 bit for bit (non-divisible, tall, safe=False; fp8 in T2); certify_stage ==
               impl/b1.stage_sr bit for bit; the certificate never changes impl/b1 state.
 T1 (PROVEN)   deterministic eps_rigorous >= measured max|sigma_i(Q) - 1| on tie-coherent Hadamard / Hadamard rows / graded /
               block-coherent / 257x1031 / tall / unsafe inputs under ACC_MODEL tc_A100_chain (default), rn (the simulated engine), tc_H100.
 T2 (PROVEN)   every per-stage enclosure holds: sigma(X~_t) in [L, U] (direct and premise-conditional), sigma(X_{t+1}) in
               [lo, hi]; ||F|| <= phi_F, ||X~X~^T - c0 I|| <= r_direct, ||X+ - p(X~)|| <= post (binary64 stage map).
 T3 (PROVEN)   Collatz-Wielandt bounds >= true rho(|A||A|^T) (dense, reducible, rank-1, zero rows, Hadamard); signed-matrix
               spectral bounds >= ||D||_2; polynomial ranges contain the true range, within 1e-11 for widths <= 0.02 (1e-7 wide).
 T4 (PROVEN, randomized) eps_randomized >= measured; the HMT bound >= ||E|| over 200 draws on structured E.
 K1 (refusal)  rank-deficient input and an under-estimated kappa: impl/b1's calibrated eps_model is violated by 4-5 orders;
               eps_rigorous is None / uncertified, eps_randomized still >= measured. Never falls back to eps_model.
 G1 (gain)     a-priori worst case (omega = sqrt(m), alpha = m; THM-B11 Lemma R8) is uncertified for every production N;
               a-posteriori certifies <= 2^-8 at 256 x 1024 (rn, tc_H100) and is tighter than the semi-calibrated a-priori.
 C1 (cost)     side-computation FLOPs <= 5 % of the chain at every production N (model); measured side cost of the default
               (Theorem 1) part <= 5 % of a chain at 512 x 2048 (interleaved, same input).
 S1 (kill K2)  scales 1e-30 .. 1e30 run and certify (impl/b1.polar_187 crashes there); power-of-two scalings give identical bits.
 R2 (kill K1)  hunter-w5's seed-aware input defeats a FIXED probe seed; the default fresh-entropy probes certify it.
"""
from __future__ import annotations

import math
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p_ in (HERE, os.path.join(ROOT, "impl")):
    if p_ not in sys.path:
        sys.path.insert(0, p_)

import b11_fp8 as F  # noqa: E402
import b16_aposteriori_polar_certificates as C  # noqa: E402
import b1_noise_penalised_minimax_chains as B1  # noqa: E402
import b5_certified_spectral_brackets as B5  # noqa: E402

F32 = np.float32
IMPL = os.path.join(ROOT, "impl", "b16_aposteriori_polar_certificates.py")


def logu(m, n, kappa, seed=0):
    r = np.random.default_rng(seed)
    U, _ = np.linalg.qr(r.standard_normal((m, m)))
    V, _ = np.linalg.qr(r.standard_normal((n, m)))
    return (U * np.geomspace(1.0, 1.0 / kappa, m)) @ V.T


def hadamard(k):
    H = np.ones((1, 1))
    while H.shape[0] < k:
        H = np.block([[H, H], [H, -H]])
    return H


def orth(Q):
    return float(np.max(np.abs(np.linalg.svd(np.asarray(Q, np.float64), compute_uv=False) - 1.0)))


def svals(X):
    return np.linalg.svd(np.asarray(X, np.float64), compute_uv=False)


def adversarial():
    rng = np.random.default_rng(5)
    H = hadamard(256) / 16.0
    tie = np.hstack([H] * 4)[:64] + 2.0 ** -9 * (1 - 2.0 ** -12) * rng.standard_normal((1, 1024))   # B2-K3 style ties
    return {
        "hadamard_tie": (tie, dict(kappa=100.0)),
        "hadamard_rows": (np.hstack([H] * 4) * np.geomspace(1, 1e-2, 256)[:, None], dict(kappa=100.0)),
        "graded": (np.diag(np.geomspace(1, 1e-3, 128)) @ rng.standard_normal((128, 512)), dict(kappa=1e4)),
        "coherent_blocks": (np.kron(np.eye(32), np.ones((4, 16))) + 1e-3 * rng.standard_normal((128, 512)), dict(kappa=1e4)),
        "257x1031": (logu(257, 1031, 100.0, 1), dict(kappa=100.0)),
        "tall_1031x257": (logu(257, 1031, 100.0, 2).T, dict(kappa=100.0)),
        "unsafe_k1000": (logu(200, 700, 1000.0, 3), dict(kappa=1000.0, safe=False)),
    }


CASES = adversarial()


# ------------------------------------------------------------------------------------------- P1: parity
@pytest.mark.parametrize("name", ["257x1031", "tall_1031x257", "unsafe_k1000", "hadamard_tie"])
def test_P1_bit_identical_to_polar_187(name):
    G, kw = CASES[name]
    Q0, i0 = B1.polar_187(G, **kw)
    Q, info = C.polar_187_certified(G, **kw)
    assert np.array_equal(Q, Q0) and Q.dtype == F32
    assert info["eps_model"] == i0["eps_model"] and info["engine_stages"] == i0["engine_stages"]


def test_P1_certify_stage_matches_stage_sr_and_leaves_b1_untouched():
    rng = np.random.default_rng(2)
    X = (logu(96, 4096, 3.0, 4) * 0.9 + 1e-3 * rng.standard_normal((96, 4096))).astype(F32)
    state = (B1.ACC_MODEL, B1.OPERAND_FMT, B1.FP8_ACC, id(B1.SR_TABLE))
    for key in (1 / 8, 1 / 64):
        for s in B1.SR_TABLE[key][1][:3]:
            for fp8 in (False, True):
                Xp, sb = C.certify_stage(X, s, fp8=fp8)
                assert np.array_equal(Xp, B1.stage_sr(X, *s, fp8=fp8)) and sb["lattice_ok"]
    assert state == (B1.ACC_MODEL, B1.OPERAND_FMT, B1.FP8_ACC, id(B1.SR_TABLE))
    assert sum(1 for _ in open(IMPL)) < 250


# ------------------------------------------------------------------------------------------- T1 / T4 / K1
@pytest.mark.parametrize("name", sorted(CASES))
def test_T1_T4_certificates_dominate_measured_error(name):
    G, kw = CASES[name]
    Q, info = C.polar_187_certified(G, randomized=True, seed=0, **kw)
    e = orth(Q)
    assert info["eps_randomized"] >= e and info["delta"] == 1e-12
    for acc in (None, "rn", "tc_H100"):
        er = info["eps_rigorous"] if acc is None else C.polar_187_certified(G, acc=acc, **kw)[1]["eps_rigorous"]
        assert er is not None and er >= e                 # certified on every full-rank case
        assert er > info["eps_randomized"] or acc == "tc_H100"


def test_K1_premise_violations_are_refused_not_calibrated():
    rng = np.random.default_rng(8)
    G = rng.standard_normal((96, 20)) @ rng.standard_normal((20, 384))             # rank 20 < m = 96
    Q, info = C.polar_187_certified(G, kappa=100.0, randomized=True, seed=0)
    e = orth(Q)
    assert e > 0.9 > 1e3 * info["eps_model"]                                       # calibrated value is violated
    assert info["eps_rigorous"] is None and not info["certified"] and info["eps_randomized"] >= e
    G = logu(128, 512, 1e6, 9)                                                      # true kappa 1e6, caller says 100
    Q, info = C.polar_187_certified(G, kappa=100.0, randomized=True, seed=0)
    e = orth(Q)
    assert e > 1e3 * info["eps_model"]
    assert (info["eps_rigorous"] is None or info["eps_rigorous"] >= e) and not info["certified"]
    assert info["eps_randomized"] >= e and not info["certified_randomized"]


def test_T4_hmt_bound_dominates_norm_over_draws():
    rng = np.random.default_rng(11)
    m, n = 48, 160
    U, _ = np.linalg.qr(rng.standard_normal((m, m)))
    V, _ = np.linalg.qr(rng.standard_normal((n, m)))
    for spec in (np.r_[1 + 3e-5, np.ones(m - 1)], 1 + 2e-5 * rng.standard_normal(m), np.linspace(1 - 1e-4, 1 + 1e-4, m)):
        Q = ((U * spec) @ V.T)
        Q32 = Q.astype(F32)
        E = np.linalg.norm(Q32.astype(np.float64) @ Q32.astype(np.float64).T - np.eye(m), 2)
        worst = min(C.randomized_residual(Q32, seed=s)["E_norm_ub"] / E for s in range(200))
        assert worst >= 1.0                                                          # never below ||E|| in 200 draws
    assert C.randomized_residual(Q32)["E_norm_ub"] / E < 6.0                        # and tight (q = 1)


# ------------------------------------------------------------------------------------------- T2: per-stage enclosures
def _p64(Xt, g0, g1, g2, c0):
    X = Xt.astype(np.float64)
    R = X @ X.T - c0 * np.eye(X.shape[0])
    return g0 * X + (g1 * R + g2 * R @ R) @ X, R


@pytest.mark.parametrize("name,acc", [("257x1031", None), ("257x1031", "rn"), ("graded", "tc_H100")])
def test_T2_stage_enclosures_contain_true_values(name, acc):
    G, kw = CASES[name]
    m = min(G.shape)
    G = G if G.shape[0] <= G.shape[1] else G.T
    nu = B1.frobenius_upper(G)
    rho0 = B1.power_lower(G) / (nu * kw["kappa"])
    pre, stages, _ = B1.select_chain(rho0, m, kw.get("safe", True))
    X = (np.asarray(G, np.float64) / nu).astype(F32)
    for c in pre:
        X = B1.stage_b32(X, *c)
    key = next(k for k, v in B1.SR_TABLE.items() if v[1] is stages)
    iv = (key, 1.0)
    for s in stages:
        Xt = B1.rn_1_8_7(X)
        Xp, sb = C.certify_stage(X, s, acc=acc, interval=iv)
        P, R = _p64(Xt, *(float(F32(v)) for v in s))                   # binary32 parameters (as the engine)
        sx, sp = svals(Xt), svals(Xp)
        assert sb["L"] <= sx.min() and sx.max() <= sb["U"]
        assert np.linalg.norm(R, 2) <= sb["r_direct"]
        Fm = (B1.mm(Xt, Xt.T).astype(np.float64) - Xt.astype(np.float64) @ Xt.astype(np.float64).T)
        assert np.linalg.norm(Fm, 2) <= sb["phi_F"]
        assert np.linalg.norm(Xp.astype(np.float64) - P, 2) <= sb["post"]
        if sb["certified"]:
            assert sb["lo"] <= sp.min() and sp.max() <= sb["hi"]
        if sb["certified_cond"]:                                       # premise-conditional (design interval)
            assert sb["L_cond"] <= sx.min() and sx.max() <= sb["U_cond"]
            assert sb["lo_cond"] <= sp.min() and sp.max() <= sb["hi_cond"]
        iv = (sb["lo_cond"], sb["hi_cond"]) if sb["certified_cond"] else (0.0, sb["hi_cond"])
        X = Xp
    assert sb["certified"]                                             # the last stage always certifies here


def test_T2_fp8_middle_stages(monkeypatch):
    monkeypatch.setattr(B1, "OPERAND_FMT", "fp8")
    G = logu(64, 4096, 100.0, 7)
    Q0, i0 = B1.polar_187(G, kappa=100.0)
    Q, info = C.polar_187_certified(G, kappa=100.0, all_stages=True, randomized=True, seed=0)
    e = orth(Q)
    assert info["fp8_stages"] == i0["fp8_stages"] and len(info["fp8_stages"]) > 0 and np.array_equal(Q, Q0)
    assert info["eps_rigorous"] >= e and info["eps_rigorous_cond"] >= e and info["eps_randomized"] >= e
    assert all(sb["lattice_ok"] for sb in info["stage_bounds"])
    assert any(sb["fp8"] and sb["gam_A"] == B5.gam(B5.h_acc(4096, B1.FP8_ACC)) for sb in info["stage_bounds"])


# ------------------------------------------------------------------------------------------- T3: building blocks
def test_T3_cw_and_signed_bounds_dominate_true_values():
    rng = np.random.default_rng(3)
    mats = [rng.standard_normal((40, 130)), np.kron(np.eye(5), np.ones((8, 26))), np.outer(rng.random(40), rng.random(130)),
            np.vstack([np.zeros((3, 130)), rng.standard_normal((37, 130))]), hadamard(64)[:40] / 8.0,
            np.diag(np.geomspace(1, 1e-6, 40)) @ rng.standard_normal((40, 130))]
    for A in mats:
        A = A.astype(F32)                                              # the helper certifies the engine's binary32 data
        a = np.abs(A).astype(np.float64)
        assert C._absnorm2(A) >= np.linalg.eigvalsh(a @ a.T)[-1]
        assert C._specub(A) >= np.linalg.norm(A, 2)
        Ar = B1.rn_1_8_7(A.astype(F32))
        D = Ar.astype(np.float64) - A.astype(F32).astype(np.float64)
        assert C._specub(D) >= np.linalg.norm(D, 2)
    assert C._absnorm2(np.zeros((4, 5), F32)) == 0.0 and C._specub(np.zeros((4, 5))) < 1e-150
    tiny = np.full((8, 16), 2.0 ** -140, F32)                         # product underflow: covered by the absolute slack
    assert C._absnorm2(tiny) >= np.linalg.eigvalsh(tiny.astype(np.float64) @ tiny.T.astype(np.float64))[-1]


def test_T3_polynomial_range_is_rigorous_and_tight():
    for key in (1 / 160, 1 / 16, 1 / 4):
        for (g0, g1, g2, c0) in B1.SR_TABLE[key][1]:
            for (L, U) in ((0.2, 1.05), (0.99, 1.01), (math.sqrt(c0) - 1e-3, math.sqrt(c0) + 1e-3)):
                lo, hi = C._prange(g0, g1, g2, c0, L, U)
                x = np.linspace(L, U, 400001)
                c = [g0 - g1 * c0 + g2 * c0 * c0, g1 - 2 * g2 * c0, g2]
                t = np.roots([5 * c[2], 3 * c[1], c[0]] if c[2] else [3 * c[1], c[0]])
                x = np.r_[x, [math.sqrt(r.real) for r in t if abs(r.imag) < 1e-12 and L * L < r.real < U * U]]
                p = x * (g0 + (x * x - c0) * (g1 + g2 * (x * x - c0)))
                assert lo <= p.min() and p.max() <= hi
                tol = 1e-11 if U - L <= 0.02 else 1e-7                # binary64 parity where the final certificate lives
                assert p.min() - lo < tol and hi - p.max() < tol


# ------------------------------------------------------------------------------------------- G1: gain vs a priori
def _levels(m, n, omega, acc, alpha=None):
    ga, gr = B5.gam(B5.h_acc(n, acc)), B5.gam(B5.h_acc(m, acc))
    return dict(ups_x=omega * F.U187, ups_r=omega * F.U187, ups_m=omega * F.U187, gam_a=ga, gam_r=gr, gam_c=gr,
                alpha_a2=alpha, alpha_c=alpha, alpha_r2=alpha)


def test_G1_apriori_worst_case_never_certifies_aposteriori_does():
    for N in (1024, 2048, 4096, 8192, 16384, 32768):
        m, n = N // 4, N
        for key, (_, st) in B1.SR_TABLE.items():
            for acc in ("tc_A100_chain", "rn"):
                assert F.certify_chain(st, key, m, [_levels(m, n, math.sqrt(m), acc)] * len(st))[0] is None
    G = logu(256, 1024, 100.0, 0)
    Q, info = C.polar_187_certified(G, kappa=100.0, randomized=False)
    st = B1.select_chain(info["rho0"], 256)[1]
    key = next(k for k, v in B1.SR_TABLE.items() if v[1] is st)
    for acc in ("rn", "tc_H100"):
        e = C.polar_187_certified(G, kappa=100.0, acc=acc, randomized=False)[1]
        assert e["certified"] and e["eps_rigorous"] <= 2.0 ** -8 and e["eps_rigorous"] >= orth(Q)
        semi = F.certify_chain(st, key, 256, [_levels(256, 1024, 0.5, acc)] * len(st))[0]    # omega calibrated, alpha = m
        assert semi is None or e["eps_rigorous"] < semi
    semi = F.certify_chain(st, key, 256, [_levels(256, 1024, 0.5, B1.ACC_MODEL)] * len(st))[0]
    assert semi is None or info["eps_rigorous"] < semi / 5                                       # default model: >5x


# ------------------------------------------------------------------------------------------- C1: cost
def side_flops(m, n):
    return 4 * C.CW_ITERS * m * n + 4 * (2 * C.POWER + 1) * C.PROBES * m * n + 60 * C.CW_ITERS * m * m


def test_C1_cost_overhead_model_and_measured():
    prev = 1.0
    for N in (1024, 2048, 4096, 8192, 16384, 32768):
        m, n = N // 4, N
        T = len(B1.select_chain(1e-3, m)[0]) + len(B1.select_chain(1e-3, m)[1])
        r = side_flops(m, n) / (T * (4 * m * m * n + 2 * m ** 3))
        assert r < 0.05 and r < prev
        prev = r
    G = logu(512, 2048, 100.0, 0)
    nu = B1.frobenius_upper(G)
    pre, st, _ = B1.select_chain(B1.power_lower(G) / (nu * 100.0), 512)
    X = (G / nu).astype(F32)
    for c in pre:
        X = B1.stage_b32(X, *c)
    ts, tc = [], []
    for _ in range(5):                                                 # interleaved, same input: side cost of the det. part
        t0 = time.perf_counter(); B1.stage_sr(X, *st[-1]); t1 = time.perf_counter()
        C.certify_stage(X, st[-1]); t2 = time.perf_counter()
        ts.append(t1 - t0); tc.append(t2 - t1)
    T = len(pre) + len(st)                                             # side <= 5 % of a T-stage chain (measured ~1.3 %)
    assert np.median(tc) - np.median(ts) < 0.05 * T * np.median(ts)


# ------------------------------------------------------------------------------------------- S1 / R2: hunter fixes
def test_S1_scale_robustness_1e30():
    G = np.random.default_rng(0).standard_normal((64, 128))
    Q0, i0 = C.polar_187_certified(G, kappa=100.0)
    for sc in (1e-30, 1e-19, 1e-10, 1.0, 1e18, 1e30):                  # impl/b1.polar_187 crashes at >= 1e18 / <= 1e-19
        Q, info = C.polar_187_certified(G * sc, kappa=100.0)
        assert info["certified"] and orth(Q) <= info["eps_rigorous"] < 2.0 ** -8
        assert abs(info["nu"] / (sc * i0["nu"]) - 1.0) < 1e-6                     # nu refers to the caller's G
        # fl(sc G) is not 2^j G, so the (1,8,7) rounding pattern differs: same certificate, Q within ~u kappa (6.7e-3)
        assert np.linalg.norm(Q.astype(np.float64) - Q0, 2) < 2e-2
    for j in (-100, -63, -62, -40, 40, 59, 60, 100):                   # exact power-of-two scalings (incl. the old crash
        for nu in (None, math.ldexp(i0["nu"], j)):                     # points 2^-63 ~ 1e-19, 2^60 ~ 1e18): identical bits
            Q, info = C.polar_187_certified(np.ldexp(G, j), kappa=100.0, nu=nu)
            assert np.array_equal(Q, Q0) and info["eps_rigorous"] == i0["eps_rigorous"]
    with pytest.raises(ValueError):
        C.polar_187_certified(np.zeros((4, 8)), kappa=10.0)


def test_R2_fresh_probes_defeat_the_seed_aware_input():
    m, n = 128, 256                                                     # hunter-w5 construction, bad direction orthogonal
    rng = np.random.default_rng(1)                                      # to the seed-0 probes
    U = np.linalg.qr(rng.standard_normal((m, m)))[0]
    Qy = np.linalg.qr(np.random.default_rng(0).standard_normal((m, C.PROBES)))[0]
    w = U[:, -1] - Qy @ (Qy.T @ U[:, -1])
    U = np.roll(np.linalg.qr(np.column_stack([w / np.linalg.norm(w), rng.standard_normal((m, m - 1))]))[0], -1, 1)
    s = np.geomspace(1, 0.05, m)
    s[-1] = 1e-6
    G = (U * s) @ np.linalg.qr(rng.standard_normal((n, m)))[0].T
    Q, _ = C.polar_187_certified(G, kappa=100.0)
    e = orth(Q)
    assert e > 0.5                                                      # the kappa lie breaks the chain
    assert C.randomized_residual(Q, seed=0)["eps_randomized"] < e      # fixed known probes: defeated (the kill)
    r1, r2 = C.randomized_residual(Q), C.randomized_residual(Q)        # default: fresh OS entropy per call
    assert r1["eps_randomized"] >= e and r2["eps_randomized"] >= e and r1["E_norm_ub"] != r2["E_norm_ub"]
