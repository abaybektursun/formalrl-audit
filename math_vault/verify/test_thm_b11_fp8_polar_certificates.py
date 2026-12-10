"""
Gate-2 verification for THM-B11 (e4m3 operands in the B1 / B2 / B5 polar pipeline).

    OMP_NUM_THREADS=1 python -m pytest -q verify/test_thm_b11_fp8_polar_certificates.py

Arithmetic: verify/b11_fp8.py -- e4m3 RNE with power-of-two block scales (128 x 128), exact products, truncating
block FMA (N = 32 products, F = 13 Hopper / 25 Blackwell alignment bits; tc_formats.bfma), promotion per 128-long
K-tile with one RN binary32 add.
 T1 (PROVEN)   fp8 Lemma T: |fl - a.b| <= gam(h_acc_fp8(K)) |a|.|b|; Delta = (N+1) 2^-F at F = 13, 17.5 u32 at F = 25
               (hunter K4: N 2^-F fails when a binary32 c is the block maximum; Hopper E8M13 accumulator simulated);
               the H100 bound is attained (tile adversary >= 0.95); B200 fp8 promoted <= RN tree height (K >= 128).
 K1 (kill)     bf16-derived B5 certificate (acc = tc_H100) UNDERSHOOTS sigma_1 by 0.7 % on Hopper fp8; corrected holds.
 C1 (PROVEN)   corrected certified_nu(operand="fp8", acc="tc_*fp8") >= sigma_1 on fp8 engines (random, tall, scaled).
 R1 (model)    FP8_STAGES certify eps <= FP8_EPS (<= 1.26e-3 < 2^-8) in the CALIBRATED Lemma R8 (omega = 0.5 operands,
               alpha = 1 accumulators -- measured alpha_eff <= 0.014; SR_TABLE's convention drops accumulation entirely)
               for all m <= n in [4096, 32768]; worst-case alpha = m certifies neither fp8 nor bf16 chains at production
               m (bf16 key 1/160, m = 1024: 5.3e-2; hunter K4d). Measured orthogonality unchanged.
 K2 (kill)     bf16 calibrated eps (SR_TABLE) is violated when the LAST stage runs e4m3; Lemma R8's eps holds.
 K3 (kill)     axpy on the contraction's re-quantised lattice (not the Gram's X~) floors at ~u8.
 H1 (refusal)  Hopper fp8 Gram: Lemma R8 floor >= |g1| gam_A = 7.9e-3 > 2^-8; drop-in falls back to (1,8,7).
 G1 (gain)     roofline model N = 1024..32768: guard keeps N < 4096 on (1,8,7) (zero regression), fp8 0.57-0.93x per GEMM.
 B2 / B5       fp8 shift cap G* = 13.3 and cost refusal; impl defaults unchanged ("bf16").
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p_ in (HERE, os.path.join(ROOT, "impl")):
    if p_ not in sys.path:
        sys.path.insert(0, p_)

import b11_fp8 as F  # noqa: E402
import b1_noise_penalised_minimax_chains as B1  # noqa: E402
import b2_gram_segmented_polar as B2  # noqa: E402
import b5_certified_spectral_brackets as B5  # noqa: E402

F32 = np.float32
W = 0.5                                       # calibrated omega (measured 0.43 for e4m3, 128 x 128 blocks)
G16 = F.gam_units(83)                         # bf16 promoted H100 index at K = 1024 (THM-B9)
GB8 = F.gam_units(F.h_acc_fp8(1024, "B200fp8"))
GH8 = F.gam_units(F.h_acc_fp8(1024, "H100fp8"))
A_TILE = 1.375 * 2.0 ** -7                    # e4m3-exact, A_TILE^2 < 2^-13: swamped by a unit product on F = 13


def lev(fp8, gam8=GB8):
    return dict(ups_x=W * (F.U8 if fp8 else F.U187), ups_r=W * F.U187, ups_m=W * (F.U8 if fp8 else F.U187),
                gam_a=gam8 if fp8 else G16, gam_r=G16, gam_c=gam8 if fp8 else G16, alpha_a2=1.0, alpha_c=1.0,
                alpha_r2=1.0)


def polar_input(m, n, kappa, seed=0):
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((m, m)))
    V, _ = np.linalg.qr(rng.standard_normal((n, m)))
    return (U * np.geomspace(1.0, 1.0 / kappa, m)) @ V.T, U @ V.T


def orth(X):
    s = np.linalg.svd(np.asarray(X, np.float64), compute_uv=False)
    return float(np.max(np.abs(s - 1.0)))


def tile_rows(m, T):
    row = np.tile(np.r_[1.0, np.full(127, A_TILE)], T)
    return np.tile(row, (m, 1))


# ------------------------------------------------------------------------------------------- T1: fp8 Lemma T
def test_T1_delta_constants():
    assert F.delta_fp8("H100fp8") == 33 * 2.0 ** 11               # (N + 1) 2^-F = 33 * 2^-13
    assert F.delta_fp8("B200fp8") == 17.5
    assert B5.TC_ARCH_FP8["H100fp8"][2] == F.delta_fp8("H100fp8")
    assert B5.TC_ARCH_FP8["B200fp8"][2] == F.delta_fp8("B200fp8")
    for K in (1, 100, 128, 1000, 4096, 32768):
        for a in F.FP8_ARCH:
            assert B5.h_acc(K, "tc_" + a) == F.h_acc_fp8(K, a)
            assert B5.h_acc(K, "tc_" + a + "_chain") == F.h_acc_fp8(K, a, None)
    for K in (128, 129, 1024, 8192, 32768):                         # B200 fp8 promoted never looser than RN
        assert F.h_acc_fp8(K, "B200fp8") <= B5.tree_height(K)


@pytest.mark.parametrize("arch", list(F.FP8_ARCH))
@pytest.mark.parametrize("promote", [128, None])
def test_T1_lemma_T_holds(arch, promote):
    rng = np.random.default_rng(1)
    for K, scale in ((37, 1.0), (300, 1e-3), (520, 1e4)):
        A = F.q8(rng.standard_normal((9, K)) * np.exp(rng.uniform(-3, 3, (9, K))) * scale)
        B = F.q8(rng.standard_normal((K, 7)))
        C = F.mm_fp8(A, B, arch, promote, quant=False)
        bound = F.gam_units(F.h_acc_fp8(K, arch, promote)) * (np.abs(A) @ np.abs(B)) + K * 2.0 ** -126
        assert np.all(np.abs(C - A @ B) <= bound)
    X = tile_rows(2, 3)                                             # adversary (all addends >= 0)
    C = F.mm_fp8(X, X.T, arch, promote, quant=False)
    assert np.all(C <= X @ X.T)                                     # truncation only undershoots
    assert np.all(X @ X.T - C <= F.gam_units(F.h_acc_fp8(X.shape[1], arch, promote)) * (X @ X.T))


def test_T1_hunter_K4_binary32_c_block_maximum():
    import tc_formats as TC
    N, Fb, _ = F.FP8_ARCH["H100fp8"]
    c = np.float32(1 + 2.0 ** -13 - 2.0 ** -23)                     # binary32 C loaded into one fp8 block
    a, b = np.full(N, 1.125 * 2.0 ** -7), np.full(N, 1.75 * 2.0 ** -7)
    P = (a * b)[None, :]
    d = float(TC.bfma(P, (TC._exps(a, -1000) + TC._exps(b, -1000))[None, :], np.array([c]), Fb - 23, -100000)[0])
    X, A = math.fsum(list(P[0]) + [float(c)]), math.fsum(list(P[0]) + [float(c)])
    r = abs(X - d) / A
    assert N * 2.0 ** -Fb < r <= F.delta_fp8("H100fp8") * 2.0 ** -24   # old constant fails, corrected holds


@pytest.mark.parametrize("arch", list(F.FP8_ARCH))
def test_T1_engine_zero_safe(arch):
    A = np.zeros((3, 96))
    A[1, 40] = 0.5
    C = F.mm_fp8(A, A.T, arch, 128, quant=False)
    assert np.all(np.isfinite(C)) and np.array_equal(C, (A @ A.T).astype(np.float32))


def test_T1_hopper_tile_bound_is_attained():
    X = tile_rows(1, 1)
    loss = float((X @ X.T - F.mm_fp8(X, X.T, "H100fp8", 128, quant=False))[0, 0] / (X @ X.T)[0, 0])
    assert loss >= 0.9 * 127 * A_TILE ** 2 / (1 + 127 * A_TILE ** 2) and loss > 0.014   # 1.44 % of sum|p| lost
    assert F.gam_units(F.h_acc_fp8(128, "H100fp8")) < 1.1 * loss / 0.9
    lossB = float((X @ X.T - F.mm_fp8(X, X.T, "B200fp8", 128, quant=False))[0, 0])
    assert lossB == 0.0                                             # F = 25 keeps every product


# ------------------------------------------------------------------------------------------- K1 / C1: B5 ladder
def test_K1_bf16_certificate_undershoots_on_hopper_fp8_and_corrected_holds():
    G = tile_rows(4, 8)                                             # 4 x 1024, entries e4m3-exact
    s1 = float(np.linalg.norm(G, 2))
    eng = lambda a, b: F.mm_fp8(a, b, "H100fp8", 128)              # noqa: E731  (what Hopper fp8 really computes)
    nu_bf16 = B5.certified_nu(G, acc="tc_H100", engine=eng)        # THM-B9 constants, bf16 operand model
    nu_fp8 = B5.certified_nu(G, acc="tc_H100fp8", engine=eng, operand="fp8")
    assert nu_bf16 < s1 * (1 - 5e-3)                                # undershoot ~0.7 %
    assert nu_fp8 >= s1


@pytest.mark.parametrize("arch", list(F.FP8_ARCH))
def test_C1_corrected_certificate_holds(arch):
    rng = np.random.default_rng(2)
    eng = lambda a, b: F.mm_fp8(a, b, arch, 128)                   # noqa: E731
    cases = [rng.standard_normal((12, 300)), rng.standard_normal((200, 9)) * 1e-20,
             np.outer(rng.standard_normal(10), rng.standard_normal(257)) * 1e15, tile_rows(3, 2)]
    Z = rng.standard_normal((8, 320)) * 1e-6                       # hunter K4b: outliers flush blocks to 0 (zero-safe)
    Z[:, :64] = 0.0
    Z[0, 300] = 1e3
    cases.append(Z)
    for G in cases:
        nu = B5.certified_nu(G, J=2, acc="tc_" + arch, engine=eng, operand="fp8")
        assert nu >= float(np.linalg.norm(G.astype(np.float64), 2))


def test_B5_fp8_is_looser_than_bf16():
    rng = np.random.default_rng(3)
    G = rng.standard_normal((48, 192))
    s1 = float(np.linalg.norm(G, 2))
    eng8 = lambda a, b: F.mm_fp8(a, b, "B200fp8", 128)             # noqa: E731
    r16 = B5.certified_nu(G, acc="rn") / s1
    r8 = B5.certified_nu(G, acc="tc_B200fp8", engine=eng8, operand="fp8") / s1
    assert 1.0 <= r16 < r8                                          # valid but looser (Prop N): refused by default


# ------------------------------------------------------------------------------------------- R1 / K2 / K3 / H1: B1 S_R
def test_R1_fp8_stage_table_certifies_1e3():
    for key, (_, st) in B1.SR_TABLE.items():
        T = len(st)
        S = B1.FP8_STAGES[key]
        assert S and T - 1 not in S                                 # never the last stage
        eps8, _ = F.certify_chain(st, key, 256, [lev(t in S) for t in range(T)])
        assert eps8 is not None and eps8 <= 1e-3
        assert F.certify_chain(st, key, 256, [lev(True)] * T)[0] is None or key >= 1 / 8   # naive all-fp8: no cert


def test_R1_fp8_stage_table_under_blackwell_chain_and_promoted():
    for n in (1024, 4096, 32768):
        for m in (8, 64, n // 4, n):                                 # K4d: every short side m <= n
            for promote in (128, None):                             # promoted / MXFP8 whole-K chain (no promotion)
                ga = F.gam_units(F.h_acc_fp8(n, "B200fp8", promote))
                gc = F.gam_units(F.h_acc_fp8(m, "B200fp8", promote))
                for key, (_, st) in B1.SR_TABLE.items():
                    S = B1.FP8_STAGES[key]
                    L = [dict(lev(True), gam_a=ga, gam_c=gc) if t in S else lev(False) for t in range(len(st))]
                    e = F.certify_chain(st, key, m, L)[0]
                    assert e is not None and e <= 2.0 ** -8
                    assert n < B1.FP8_MIN_N or e <= B1.FP8_EPS[key]  # drop-in reports >= the R8 value (K4c, K4d)


def test_R1_calibrated_alpha_is_conservative():
    rng = np.random.default_rng(9)
    m, n = 64, 4096
    U, _ = np.linalg.qr(rng.standard_normal((m, m)))
    V, _ = np.linalg.qr(rng.standard_normal((n, m)))
    Xt = F.q8((U * np.linspace(0.4, 1.0, m)) @ V.T)
    A = F.mm_fp8(Xt, Xt.T, "B200fp8", None, quant=False)          # MXFP8 whole-K chain Gram
    M = B1.q8(-0.5 * (Xt @ Xt.T - 0.6 * np.eye(m))).astype(np.float64)
    C = F.mm_fp8(M, Xt, "B200fp8", None, quant=False)
    a_a2 = np.linalg.norm(A - Xt @ Xt.T, 2) / (F.gam_units(F.h_acc_fp8(n, "B200fp8", None)) * np.linalg.norm(Xt, 2) ** 2)
    a_c = np.linalg.norm(C - M @ Xt, 2) / (F.gam_units(F.h_acc_fp8(m, "B200fp8", None)) * np.linalg.norm(M, 2)
                                           * np.linalg.norm(Xt, 2))
    assert a_a2 < 0.1 and a_c < 0.1                                  # measured 0.012 / 0.003 << alpha = 1


def test_R1_dropin_fp8_orthogonality_and_fallbacks(monkeypatch):
    G, Q = polar_input(64, 256, 100.0, 4)
    X16, i16 = B1.polar_187(G, kappa=100.0)
    monkeypatch.setattr(B1, "OPERAND_FMT", "fp8")
    X8s, i8s = B1.polar_187(G, kappa=100.0)                         # n = 256 < FP8_MIN_N: guard keeps (1,8,7)
    assert i8s["fp8_stages"] == () and np.array_equal(X8s, X16)
    monkeypatch.setattr(B1, "FP8_MIN_N", 0)
    X8, i8 = B1.polar_187(G, kappa=100.0)
    key = next(k for k, v in B1.FP8_STAGES.items() if v == i8["fp8_stages"])
    assert len(i8["fp8_stages"]) >= 1 and i8["eps_model"] >= max(i16["eps_model"], B1.FP8_EPS[key])   # K4c
    assert orth(X8) <= 1e-3 and orth(X8) <= 10 * max(orth(X16), 1e-6)
    assert np.linalg.norm(X8 - Q, 2) <= np.linalg.norm(X16 - Q, 2) + 0.15     # polar drift cost ~u8
    monkeypatch.setattr(B1, "FP8_ACC", "tc_H100fp8")                # Hopper: refused
    Xh, ih = B1.polar_187(G, kappa=100.0)
    assert ih["fp8_stages"] == () and np.array_equal(Xh, X16)


def q8_fp32scale(X, bm, bn):
    """DeepSeek-V3-style e4m3 with fp32 scales amax/448 per bm x bn block (lattices NOT nested across block shapes)."""
    X = np.asarray(X, np.float64)
    out = np.empty_like(X)
    for i in range(0, X.shape[0], bm):
        for j in range(0, X.shape[1], bn):
            b = X[i:i + bm, j:j + bn]
            s = float(np.float32(np.max(np.abs(b)) / 448.0)) or 1.0
            out[i:i + bm, j:j + bn] = F.rn_e4m3(b / s) * s
    return out


def _run_chain(G, key, fp8_stages, contr_lattice=False, axpy_wrong=False):
    st = B1.SR_TABLE[key][1]
    X = (G / np.linalg.norm(G, 2)).astype(F32)
    for t, (g0, g1, g2, c0) in enumerate(st):
        if t in fp8_stages and (contr_lattice or axpy_wrong):
            Xt = q8_fp32scale(X, 1, 128).astype(F32)               # Gram lattice: 1 x 128 row tiles along K = n
            R = B1.mm(Xt, Xt.T)
            R[np.diag_indices_from(R)] -= F32(c0)
            M = F32(g1) * R + F32(g2) * B1.mm(R, R)
            Xc = q8_fp32scale(X, 128, 1).astype(F32)               # contraction lattice: 128 x 1 along K = m
            X = (F32(g0) * (X if axpy_wrong else Xt) + B1.mm(B1.q8(M), Xc)).astype(F32)   # wrong: textbook g0 X
        else:
            X = B1.stage_sr(X, g0, g1, g2, c0, fp8=t in fp8_stages)
    return X


def test_K2_bf16_calibrated_eps_fails_when_last_stage_is_fp8_and_R8_holds():
    key = 1 / 4
    eps16, st = B1.SR_TABLE[key]
    T = len(st)
    G, _ = polar_input(64, 512, 1 / key, 5)
    e_last = orth(_run_chain(G, key, (T - 1,)))
    eps_r8, _ = F.certify_chain(st, key, 64, [lev(t == T - 1) for t in range(T)])
    assert e_last > 3 * eps16                                        # bf16-derived (calibrated) eps violated
    assert e_last <= eps_r8                                          # corrected (Lemma R8) model holds
    assert orth(_run_chain(G, key, ())) <= eps16 * 2


def test_K3_axpy_must_use_gram_lattice():
    key = 1 / 4
    T = len(B1.SR_TABLE[key][1])
    G, _ = polar_input(64, 512, 1 / key, 6)
    nested = orth(_run_chain(G, key, (T - 1,)))                      # power-of-two scales: one lattice (3.6e-4)
    good = orth(_run_chain(G, key, (T - 1,), contr_lattice=True))   # fp32 scales, contraction lattice differs: ~||M|| u8
    bad = orth(_run_chain(G, key, (T - 1,), axpy_wrong=True))       # textbook axpy g0 X: error ~ u8 (1.3e-2)
    assert nested < good <= 2e-3 and bad > 2.0 ** -8 and bad >= 8 * good


def test_H1_hopper_fp8_gram_floor_exceeds_target():
    st = B1.SR_TABLE[1 / 4][1]
    g0, g1, g2, c0 = st[-1]
    _, post, first = F.sr8_bound((g0, g1, g2), c0, 0.999, 256, **lev(True, GH8))
    assert first >= abs(g1) * GH8 >= 7.5e-3 > 2.0 ** -8               # first-order floor term |g1| gam_A alpha^2
    _, postB, _ = F.sr8_bound((g0, g1, g2), c0, 0.999, 256, **lev(True, GB8))
    assert post > 2.0 ** -8 and post > 5 * postB


# ------------------------------------------------------------------------------------------- G1: gain model, B2
def chain_time(N, key, hw, fp8_ok):
    m, n = N // 4, N
    st = B1.SR_TABLE[key][1]
    sq = 2.0 * m ** 3 / F.HW[hw][0]
    use = fp8_ok and n >= B1.FP8_MIN_N and hw == "B200"
    return sum(2 * F.rect_gemm_time(m, n, hw, use and t in B1.FP8_STAGES[key]) + sq for t in range(len(st)))


def test_G1_gain_model_zero_regression():
    rows = []
    for N in (1024, 2048, 4096, 8192, 16384, 32768):
        r = F.rect_gemm_time(N // 4, N, "B200", True) / F.rect_gemm_time(N // 4, N, "B200", False)
        assert (r > 1.0) == (N < B1.FP8_MIN_N)                     # guard sits exactly at the crossover
        for key in (1 / 160, 1 / 16):
            for hw in ("B200", "H100"):
                ratio = chain_time(N, key, hw, True) / chain_time(N, key, hw, False)
                assert ratio <= 1.0
                if N == 1024 or hw == "H100":
                    assert ratio == 1.0                             # zero regression / Hopper refusal
                rows.append((N, key, hw, ratio))
    best = min(r for N, k, h, r in rows if N == 32768 and k == 1 / 16 and h == "B200")
    assert best < 0.8                                               # 3 of 5 stages fp8 at N = 32768


def test_B2_fp8_shift_cap_and_cost_refusal():
    assert B2.OPERAND_FMT == "bf16" and abs(B2.G_STAR_FP8 - 0.83 / F.U8) < 1e-9
    shrink = (2 - math.sqrt(2)) / math.sqrt(2)                      # (1 - phi*)/(1 + phi*), phi* = sqrt(2) - 1
    gain16, gain8 = B2.G_STAR * shrink, B2.G_STAR_FP8 * shrink      # net kappa gain per segment: 88 / 5.5
    assert 5.0 < gain8 < 6.5 and 85 < gain16 < 92
    ratio = 0.5 * math.log(gain16) / math.log(gain8)                # fp8 segments at 2x throughput vs bf16
    assert ratio > 1.25


def test_defaults_unchanged_and_fp64_oracle():
    assert B1.OPERAND_FMT == "bf16" and B2.OPERAND_FMT == "bf16"
    G, Q = polar_input(37, 129, 50.0, 7)
    assert np.linalg.norm(B1.polar_fp64(G, 1 / (50.0 * np.linalg.norm(G) / np.linalg.norm(G, 2))) - Q) < 1e-11
    X = np.random.default_rng(8).standard_normal((130, 300))      # q8 == reference, lattice exact in (1,8,7)
    assert np.array_equal(B1.q8(X).astype(np.float64), F.q8(X))
    assert np.array_equal(B1.rn_1_8_7(B1.q8(X)), B1.q8(X))
    s = np.ldexp(1.0, np.ceil(np.log2(np.abs(X[:128, :128]).max() / 448.0)).astype(int))
    assert np.all(np.abs(F.q8(X)[:128, :128] - X[:128, :128]) <= F.U8 * np.abs(X[:128, :128]) + 2.0 ** -10 * s)
