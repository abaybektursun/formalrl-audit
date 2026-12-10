"""
Gate-2 verification for THM-B9 (truncating-accumulator certificates for the polar pipeline, B1/B2/B5 drop-ins).

    OMP_NUM_THREADS=1 python -m pytest -q verify/test_thm_b9_truncating_accumulator_certificates.py

Arithmetic: a bit-level fused block-FMA model of NVIDIA tensor cores (Khattak-Mikaitis, arXiv:2512.07004): every
block d = T_norm(T_align(c) + sum_i T_align(p_i)) of N_FMA exact products, alignment to the block max exponent with
23 + neab fractional bits, truncation toward zero at alignment and after normalisation; blocks chained along K
("chain") or per BLOCK_K tile from 0 with one round-to-nearest binary32 tile add ("promote", the impl/b1 mm nest).
If verify/tc_formats.py (the bit-accurate per-architecture simulator) is present, its engine is cross-checked and
used too.

 L1 (PROVEN, Lemma T)  |tc(a.b) - a.b| <= gam(h_acc(K)) |a|.|b| + K eta_tc, every arch / mode / K (incl. K < N_FMA).
 L2 (PROVEN)           nonnegative sums only undershoot (fused models): (1 - gam(h)) s <= tc(s) <= s.
 C1 (PROVEN, Thm L')   corrected certified_nu(acc="tc_*") >= sigma_1 on tc arithmetic: B5 adversaries, Gaussian,
                       rank-one, tie-coherent, 1e+-20 scalings, non-divisible and tall shapes.
 K1 (MEASURED kill)    the RN-derived certificate (acc="rn") UNDERSHOOTS on tc arithmetic: A100/H100 chain
                       -2.3e-4, V100 promote -3.8e-6, A100 promote -4.7e-7 (inside / at B1's divergence window).
 O1 (oracle)           tc model == binary64 when nothing is truncated (< 1e-11); default ACC_MODEL = "rn" is
                       bit-identical to the THM-B5 certificate (zero regression).
 G3 (cost)             corrected constant costs <= 0.002 quintic stage at N = 1024..8192 with promotion.
"""
from __future__ import annotations

import importlib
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

import b1_noise_penalised_minimax_chains as B1  # noqa: E402
import b2_gram_segmented_polar as B2  # noqa: E402
import b5_certified_spectral_brackets as B5  # noqa: E402

rn = B1.rn_1_8_7
ARCHS = list(B5.TC_ARCH)
U = 2.0 ** -24


# ---------------- reference fused block-FMA truncation model (working model of Khattak-Mikaitis) ----------------
def _efloor(x):
    return np.where(x != 0, np.frexp(x)[1] - 1, -100000)


def _block(c, P, neab):
    e = np.maximum(_efloor(np.abs(c)), _efloor(np.abs(P)).max(axis=1))
    q = np.ldexp(1.0, np.maximum(e - 23 - neab, -160))         # all-zero block: any grid (no NaN)
    S = np.trunc(c / q) * q + (np.trunc(P / q[:, None, :]) * q[:, None, :]).sum(axis=1)   # exact in binary64
    qn = np.ldexp(1.0, np.maximum(_efloor(np.abs(S)) - 23, -149))
    return np.trunc(S / qn) * qn


def tc_ref(A, B, arch="A100", promote=128):
    """C = A B, (1,8,7)-exact operands, fused truncating blocks; promote = BK (fresh tile + RN add) or None (chain)."""
    N, neab, _ = B5.TC_ARCH[arch]
    A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
    K = A.shape[1]
    BK = K if promote is None else promote
    acc = None
    for t0 in range(0, K, BK):
        c = np.zeros((A.shape[0], B.shape[1]))
        for k0 in range(t0, min(t0 + BK, K), N):
            k1 = min(k0 + N, t0 + BK, K)
            c = _block(c, A[:, k0:k1, None] * B[None, k0:k1, :], neab)
        c = c.astype(np.float32)
        acc = c if acc is None else (acc + c).astype(np.float32)
    return acc


def _tcf():
    try:
        return importlib.import_module("tc_formats")
    except Exception:
        return None


TF = _tcf()


def tc_promote(A, B, arch, BK=128):
    """impl/b1 mm loop nest on tensor cores: each K-tile chained from 0 in a fresh fragment, one RN binary32 add."""
    acc = None
    for k0 in range(0, A.shape[1], BK):
        c = TF.matmul_tc(A[:, k0:k0 + BK], B[k0:k0 + BK], arch)
        acc = c if acc is None else (acc + c).astype(np.float32)
    return acc


def engine(arch, chain):
    """Bit-accurate verify/tc_formats.py engine (whole-K chain, or promoted 128-tiles)."""
    if chain:
        return lambda A, B: TF.matmul_tc(A, B, arch)
    return lambda A, B: tc_promote(A, B, arch)


def model(arch, chain):
    return f"tc_{arch}" + ("_chain" if chain else "")


def s1_of(G):
    return float(np.linalg.svd(np.asarray(G, np.float64), compute_uv=False)[0])


def _bf16_sq_below(x):
    """Largest (1,8,7) v > 0 with v^2 < x."""
    v = np.array([math.sqrt(x)], np.float32)
    v = rn(v)
    while float(v[0]) ** 2 >= x:
        v = (v.view(np.uint32) - np.uint32(0x10000)).view(np.float32)
    return float(v[0])


def tile_adversary(arch, m=1, tiles=1):
    """Rank-one G = 1_m g^T: per tile [1, then blocks of (N-1) products just below 2q and one just below q], q = 2^(-23-neab):
    each truncates by ~q at alignment and the odd count costs a normalisation bit (max loss per block)."""
    N, neab, _ = B5.TC_ARCH[arch]
    q = 2.0 ** (-23 - neab)
    a, b = _bf16_sq_below(2 * q), _bf16_sq_below(q)
    tile = [1.0] + ([a] * (N - 1) + [b]) * (B5.BLOCK_K // N)
    g = np.array(tile[:B5.BLOCK_K] * tiles, np.float32)
    return np.tile(g, (m, 1))


def rank1_trunc(m=8, n=32768):
    G = np.full((m, n), 2.0 ** -13, np.float32)     # x^2 = 2^-26 < 2^(-23-neab) * |c|: lost at alignment in a chain
    G[:, 0] = 1.0
    return G


def adversarial_set():
    rng = np.random.default_rng(9)
    acc_only = np.full((8, 4096), 2.0 ** -12, np.float32)
    acc_only[:, 0] = 1.0
    return {
        "ones": np.ones((129, 257), np.float32),                         # B5-K1 tie-coherent (Gram entries 257 -> 256)
        "neartie": np.float32(1 + 2 ** -8 - 2 ** -16) * np.ones((130, 257), np.float32),   # B5-K2
        "acc_only": acc_only,                                                            # B5-K3 shape
        "gauss": rng.standard_normal((70, 333)).astype(np.float32),
        "rank1": rn(np.outer(rng.standard_normal(33), rng.standard_normal(130)).astype(np.float32)),
        "big": (rng.standard_normal((20, 141)) * 1e20).astype(np.float32),
        "tiny": (rng.standard_normal((20, 141)) * 1e-20).astype(np.float32),
        "tall": rng.standard_normal((150, 29)).astype(np.float32),
    }


# ---------------- L1 / L2: Lemma T (per-entry accumulation bound) ----------------
@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("chain", [False, True])
def test_L1_lemma_T_entrywise_bound(arch, chain):
    rng = np.random.default_rng(1)
    for K in (1, 3, 7, 16, 129, 300, 1000):
        for kind in ("gauss", "wide", "adv"):
            if kind == "gauss":
                A, B = rng.standard_normal((5, K)), rng.standard_normal((K, 4))
            elif kind == "wide":
                A = rng.standard_normal((5, K)) * 2.0 ** rng.integers(-30, 30, (5, K))
                B = rng.standard_normal((K, 4)) * 2.0 ** rng.integers(-30, 30, (K, 4))
            else:
                A = np.full((5, K), 2.0 ** -12) * (1 + rng.random((5, K)))
                A[:, 0] = 1.0
                B = A.T.copy()
            A, B = rn(A.astype(np.float32)), rn(B.astype(np.float32))
            C = engine(arch, chain)(A, B).astype(np.float64)
            A64, B64 = A.astype(np.float64), B.astype(np.float64)
            exact = A64 @ B64                                    # 16-bit products, < 53-bit sums at these K
            bound = B5.gam(B5.h_acc(K, model(arch, chain))) * (np.abs(A64) @ np.abs(B64)) + K * B5.ETA_TC
            assert np.all(np.abs(C - exact) <= bound), (K, kind, np.max(np.abs(C - exact) / bound))


@pytest.mark.parametrize("arch", ARCHS)
def test_L2_nonnegative_sums_only_undershoot(arch):
    rng = np.random.default_rng(2)
    for chain in (False, True):
        for K in (5, 128, 777):
            X = rn((rng.random((6, K)) * 2.0 ** rng.integers(-20, 2, (6, K))).astype(np.float32))
            d = np.diag(engine(arch, chain)(X, X.T)).astype(np.float64)
            ex = np.sum(X.astype(np.float64) ** 2, axis=1)
            g = B5.gam(B5.h_acc(K, model(arch, chain)))
            assert np.all(d <= ex) and np.all(d >= (1 - g) * ex)


# ---------------- C1: corrected certificate holds on tc arithmetic ----------------
@pytest.mark.parametrize("arch", ARCHS)
def test_C1_corrected_certificate_holds(arch):
    for name, G in adversarial_set().items():
        s1 = s1_of(G)
        for chain in (False, True):
            nu = B5.certified_nu(G, acc=model(arch, chain), engine=engine(arch, chain))
            assert nu >= s1, (arch, chain, name, nu / s1 - 1)
            assert nu <= s1 * (1.2 if name in ("gauss", "tall", "big", "tiny") else 1.01)


@pytest.mark.parametrize("arch", ARCHS)
def test_C1_corrected_certificate_long_K_and_tile_adversary(arch):
    for chain in (False, True):
        for G in (rank1_trunc(), tile_adversary(arch, 1, 1), tile_adversary(arch, 2, 3)):
            nu = B5.certified_nu(G, acc=model(arch, chain), engine=engine(arch, chain))
            assert nu >= s1_of(G)


# ---------------- K1: the RN-derived certificate fails on truncating hardware ----------------
@pytest.mark.parametrize("arch,lo", [("V100", 2.0e-4), ("A100", 2.0e-4), ("H100", 2.0e-4), ("B200", 2.0e-4)])
def test_K1_rn_certificate_undershoots_on_tc_chain(arch, lo):
    G = rank1_trunc()                    # 8 x 32768; each 2^-26 product is truncated away once |c| ~ 1
    s1 = s1_of(G)
    nu_rn = B5.certified_nu(G, acc="rn", engine=engine(arch, True))
    nu_tc = B5.certified_nu(G, acc=model(arch, True), engine=engine(arch, True))
    assert nu_rn < s1 * (1 - lo)         # undershoot 2.3e-4 > B1-K3 divergence threshold 1e-6
    assert s1 <= nu_tc <= s1 * (1 + 3e-3)


def test_K1_old_ACC_U_advice_also_fails_on_chain():
    """THM-B5's interim advice 'ACC_U = 2^-22 with the tile-tree height' is 4 x 382 = 1528 units << 36864 (A100 chain)."""
    G = rank1_trunc()
    old = B5.ACC_U
    B5.ACC_U = 2.0 ** -22
    try:
        nu = B5.certified_nu(G, acc="rn", engine=engine("A100", True))
    finally:
        B5.ACC_U = old
    assert nu < s1_of(G) * (1 - 1e-4)


@pytest.mark.parametrize("arch,lo", [("V100", 3.0e-6), ("A100", 3.5e-7)])
def test_K1_rn_certificate_undershoots_on_tc_promote(arch, lo):
    """Even with promoted 128-tiles the in-tile truncation exceeds gam_127: 254u (V100), 142u (A100) per tile."""
    G = tile_adversary(arch)
    s1 = s1_of(G)
    nu_rn = B5.certified_nu(G, acc="rn", engine=engine(arch, False))
    nu_tc = B5.certified_nu(G, acc=model(arch, False), engine=engine(arch, False))
    assert nu_rn < s1 * (1 - lo)
    assert s1 <= nu_tc <= s1 * (1 + 1e-5)


def test_K1_H100_promote_rn_constant_dominates_for_K_ge_20():
    """Proof-by-table: H100/B200 promoted h_acc(K) <= tree_height(K) for every K >= 20 (so there the RN certificate cannot
    fail: each RN inflation term dominates the tc one); it exceeds it exactly for K in {1..10, 17, 18, 19} (tiny m)."""
    for arch in ("H100", "B200"):
        bad = [K for K in range(1, 2000) if B5.h_acc(K, f"tc_{arch}") > B5.tree_height(K)]
        assert bad == list(range(1, 11)) + [17, 18, 19]
        assert all(B5.h_acc(K, f"tc_{arch}") <= B5.tree_height(K) for K in (4096, 8192, 32768, 10 ** 6))
        assert B5.h_acc(2, f"tc_{arch}") > B5.tree_height(2)
    assert B5.h_acc(128, "tc_A100") > B5.tree_height(128) and B5.h_acc(128, "tc_V100") > B5.tree_height(128)


# ---------------- O1: oracle and zero regression ----------------
@pytest.mark.parametrize("arch", ARCHS)
def test_O1_tc_model_exact_when_nothing_truncated(arch):
    rng = np.random.default_rng(4)
    A = rng.integers(-8, 9, (9, 301)).astype(np.float32)
    B = rng.integers(-8, 9, (301, 7)).astype(np.float32)
    exact = A.astype(np.float64) @ B.astype(np.float64)
    for chain in (False, True):
        C = engine(arch, chain)(A, B).astype(np.float64)
        assert np.max(np.abs(C - exact)) <= 1e-11 * np.max(np.abs(exact))


def test_O1_rn_model_is_THM_B5_certificate_and_default_dominates():
    """acc="rn" is THM-B5's certificate (bounded tile tree, never looser than the any-tree reference); whatever the
    module default, its index dominates rn and every promoted model, so the default never certifies less."""
    import b5_cert as REF
    rng = np.random.default_rng(5)
    G = rng.standard_normal((37, 129)).astype(np.float32)
    s1 = s1_of(G)
    assert B5.ACC_MODEL == B2.ACC_MODEL == B1.ACC_MODEL == "tc_A100_chain"      # coordinator's safe defaults
    assert B5.eta_acc("rn") == B5.ETA32 and B5.ACC_U == U                      # acc="rn" is THM-B5's formula verbatim
    assert s1 <= B5.certified_nu(G, acc="rn") <= REF.certified_ladder(G, 3)[0] * (1 + 1e-6)
    assert B5.certified_nu(G, acc="rn") == B5.certified_nu(G, acc="rn", engine=B1.mm)
    assert all(B5.h_acc(K, "rn") == B5.tree_height(K) for K in (1, 2, 127, 128, 129, 1000, 32768))
    assert B5.certified_nu(G) >= B5.certified_nu(G, acc="rn")
    if B5.ACC_MODEL == "tc_A100_chain":      # documented safe default: covers rn and every bf16 model (not V100/fp16)
        models = ["rn"] + [f"tc_{a}{c}" for a in ("A100", "H100", "B200") for c in ("", "_chain")]
        bad = sorted({K for K in range(1, 3000) for mo in models if B5.h_acc(K) < B5.h_acc(K, mo)})
        assert bad == list(range(1, 9))      # K <= 8: 9 < 9.5 (H100 single block); dominance holds for every K >= 9


def test_O1_impl_constants_match_tc_formats():
    """impl/b5 TC_ARCH (copy-paste constants) == verify/tc_formats.py (N_FMA, neab, DELTA); B200 aliases H100."""
    for arch, (N, neab, delta) in B5.TC_ARCH.items():
        name, n_, neab_, _ = TF.arch_params(arch)
        assert (N, neab, delta) == (n_, neab_, TF.DELTA_UNITS[name])
        for K in (1, 16, 300, 32768):           # chain index reproduces tc_formats.gamma_tc to first order
            h = B5.h_acc(K, f"tc_{arch}_chain")
            assert TF.gamma_tc(K, arch) <= B5.gam(h) <= TF.gamma_tc(K, arch) * (1 + 2 * h * U)


# ---------------- G3: cost of the corrected constant ----------------
def test_G3_cost_note_zero_regression():
    rng = np.random.default_rng(7)
    G = rng.standard_normal((256, 1024)).astype(np.float32)      # N = 1024 (m = N/4)
    cache = {}

    def eng(A, B):
        k = (A.shape, B.shape, float(A.flat[0]), float(B.flat[-1]))
        if k not in cache:
            cache[k] = B1.mm(A, B)
        return cache[k]
    nu_rn = B5.certified_nu(G, acc="rn", engine=eng)
    for acc, max_st in (("tc_V100", 2e-3), ("tc_A100", 5e-4), ("tc_H100", 5e-4), ("tc_A100_chain", 4e-3)):
        st = math.log(B5.certified_nu(G, acc=acc, engine=eng) / nu_rn) / math.log(4.257)
        assert st <= max_st, (acc, st)
    # gamma table at production K (copy-paste constants of THM-B9)
    assert B5.h_acc(32768, "tc_A100") == 399 and B5.h_acc(32768, "tc_H100") == 331
    assert B5.h_acc(32768, "tc_A100_chain") == 36864 and B5.h_acc(128, "tc_V100") == 256


# ---------------- B1 / B2: accumulator-dependent guards ----------------
def test_B2_gram_bias_model_and_chain_horizons():
    """Promoted tc: ||F_A|| <= 0.5 sqrt(n) u32 ||A|| (HORIZON_LOG2 model holds); chain: <= (0.5 sqrt(n) + 0.22 n) u32."""
    rng = np.random.default_rng(8)
    n = 1024
    X = rn((np.linalg.qr(rng.standard_normal((n, 32)))[0].T).astype(np.float32))
    A = X.astype(np.float64) @ X.T.astype(np.float64)
    nA = np.linalg.norm(A, 2)
    for arch in ARCHS:
        for chain, coef in ((False, 0.0), (True, 0.22)):
            F = engine(arch, chain)(X, X.T).astype(np.float64) - A
            assert np.linalg.norm(F, 2) <= (0.5 * math.sqrt(n) + coef * n) * U * nA, (arch, chain)
    # the chain budget guard uses exactly this f (model), the promoted / rn path keeps HORIZON_LOG2
    for n_, kap in ((1024, 37.0), (32768, 6.7)):          # kappa_max of the chain budget: 37 / 6.7
        assert kap ** 2 * (0.5 * math.sqrt(n_) + 0.22 * n_) * U <= B2.CHAIN_GRAM_BUDGET


@pytest.mark.parametrize("arch,chain", [("A100", False), ("V100", True)])
def test_B1_polar_chain_on_tc_arithmetic(arch, chain):
    """B1 guards (safe floor, RHO_ENGINE_MIN, SR_TABLE) depend on the operand conversion only: unchanged on tc."""
    rng = np.random.default_rng(10)
    m, n, kappa = 48, 200, 100.0
    U_, _ = np.linalg.qr(rng.standard_normal((m, m)))
    V_, _ = np.linalg.qr(rng.standard_normal((n, m)))
    G = ((U_ * kappa ** (-np.arange(m) / (m - 1))) @ V_.T).astype(np.float32)
    eng = engine(arch, chain)
    old = B1.mm
    B1.mm = lambda A, B, engine=True: eng(rn(A), rn(B))
    try:
        nu = B5.certified_nu(G, acc=model(arch, chain), engine=eng)
        Q, _ = B1.polar_187(G, kappa=kappa, nu=nu)
    finally:
        B1.mm = old
    assert nu >= s1_of(G)
    sv = np.linalg.svd(Q.astype(np.float64), compute_uv=False)
    assert np.max(np.abs(sv - 1)) < 2e-5


# ---------------- K2 (hunter-w3): chained Gram drops rank -> B2 guard; B1 chain floor ----------------
def _k2_input(n=32768):
    s = math.sqrt(0.45 * 2.0 ** -24)       # every product ~0.9 alignment quantum against the O(1) accumulator
    X = np.zeros((2, n))
    X[:, 0] = 1.0
    X[0, 1:], X[1, 1:] = s, -s
    return rn(X.astype(np.float32))


def test_K2_B2_chained_gram_loses_rank_and_guard_routes_to_rect():
    X = _k2_input()
    sv = np.linalg.svd(X.astype(np.float64), compute_uv=False)
    kappa = 1.01 * sv[0] / sv[-1]
    assert 2 * math.sqrt(2) * kappa / 257 <= 1                  # THM-B2 operand precondition holds (kappa ~ 34)
    Xt = rn((X / B1.frobenius_upper(X)).astype(np.float32))
    lam_chain = np.linalg.eigvalsh(engine("A100", True)(Xt, Xt.T).astype(np.float64))
    lam_prom = np.linalg.eigvalsh(engine("A100", False)(Xt, Xt.T).astype(np.float64))
    assert lam_chain[0] <= 1e-12 * lam_chain[1] and lam_prom[0] > 0.5 * (sv[-1] / sv[0]) ** 2 * lam_prom[1]
    n, m = X.shape[1], 2
    assert B5.gam(B5.h_acc(n, "tc_A100_chain")) * m * kappa ** 2 > 0.125       # chain guard fires
    assert B5.gam(B5.h_acc(n, "tc_A100")) * m * kappa ** 2 <= 0.125            # promoted: rank provably kept
    old = B2.ACC_MODEL
    try:
        for arch in ARCHS:                   # every chained engine routes the K2 input to the rect chain (safe or not)
            B2.ACC_MODEL = model(arch, True)
            for safe in (True, False):
                assert B2.polar_dispatch(X, kappa, eps=1e-2, safe=safe)[1]["dispatch"] == "rect"
        for acc in ("rn", "tc_A100", "tc_H100"):     # RN engine / promoted tiles: the Gram scheme is kept
            B2.ACC_MODEL = acc
            assert B2.polar_dispatch(X, kappa, eps=1e-2)[1]["dispatch"] != "rect"
    finally:
        B2.ACC_MODEL = old


def test_K2_B1_chain_eps_floor_reported():
    rng = np.random.default_rng(11)
    G = rng.standard_normal((8, 4096)).astype(np.float32)
    old = B1.ACC_MODEL
    try:
        B1.ACC_MODEL = "rn"
        _, i_rn = B1.polar_187(G, kappa=10.0)
        B1.ACC_MODEL = "tc_A100_chain"
        _, i_ch = B1.polar_187(G, kappa=10.0)
    finally:
        B1.ACC_MODEL = old
    assert i_ch["eps_model"] == max(i_rn["eps_model"], 0.5 * B5.gam(B5.h_acc(4096, "tc_A100_chain")))
    assert i_ch["eps_model"] > 20 * i_rn["eps_model"]
    assert B1.polar_187(G, kappa=10.0)[1]["eps_model"] == i_ch["eps_model"]     # default = tc_A100_chain
