"""B2 precision piece: final Gram-space contraction law, commutant lower bound, Ozaki/centred/shifted-segment
remedies, crossover model.   Run:  OMP_NUM_THREADS=1 pytest -q test_b2_precision_piece.py   (< 10 s)."""
import json
import math
import os
import sys
import warnings
from fractions import Fraction as Fr

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import b2_prec as B  # noqa: E402

GG = np.geomspace(1.5, 1e6, 25)          # coarse G grid for the shifted-segment design (speed)


def _X(m, n, sp, kappa, seed):
    rng = np.random.default_rng(seed)
    X0 = B.spec_matrix(rng, m, n, B.SPECTRA[sp](m, kappa)) / (1 + 2 * B.U)
    Xt = B.rn_1_8_7(X0.astype(np.float32))
    s = np.linalg.svd(Xt.astype(np.float64), compute_uv=False)
    return Xt, 0.98 * s[-1] / max(s[0], 1.0), s


# ------------------------------------------------------------------------------------------ Theorem P1 (upper)
def test_P1_upper_bound_and_first_order_constant():
    """||Qhat Qhat^T - I|| <= 2 eta + eta^2 (rigorous, measured omega), and the first-order law err <= 2 omega_W u kappa
    (+ binary32), with err/(u kappa) in the measured band [0.15, 1.2]; independent of m."""
    ratios = []
    for m, n in ((32, 128), (64, 256)):
        for sp in B.SPECTRA:
            for lk in (3, 6, 9):
                Xt, _, s = _X(m, n, sp, 2.0 ** lk, 7 * lk + m)
                kap = s[0] / s[-1]
                W = B.exact_W(Xt)                                  # W Xt has orthonormal rows (binary64)
                e = B.orth_err(B.mmE(W.astype(np.float32), Xt))
                oW = B.omega(W)
                eta, bd = B.final_contraction_bound(kap, oW, 0.0, m, n)
                assert e <= bd
                assert e <= 2 * oW * B.U * kap * (1 + 2 * oW * B.U * kap) + 2 * m * B.gamma(n) * kap * 1.01
                ratios.append(e / (B.U * kap))
    assert 0.15 <= min(ratios) and max(ratios) <= 1.2


# ------------------------------------------------------------------------------------------ Theorem P1-LB
def test_P1_LB_instances_exact():
    """commutant lower bound: exhaustive candidate enumeration reproduces the stored minimum, the minimiser's error is
    verified in exact rational arithmetic, and L* exceeds the target for the smallest-kappa instances."""
    best = json.load(open(os.path.join(HERE, "..", "benchmarks", "b2_gram", "prec_lb_min_kappa.json")))
    targets = {"0.05": Fr(1, 20), "0.01": Fr(1, 100), "2^-8": Fr(1, 256)}
    for name, r in best.items():
        again = B.lb_instance(r["a"], r["b"])
        assert abs(again["L_star"] - r["L_star"]) < 1e-15
        ex = B.lb_exact_fraction(r["a"], r["b"], *again["argmin"])
        assert abs(float(ex) - again["L_star"]) < 1e-12
        # every candidate's error >= L*, and L* > target (exactly, with a float-safety margin of 1e-12)
        assert again["L_star"] > float(targets[name]) + 1e-12 or ex > targets[name]
    assert best["0.05"]["kappa"] < 15.01 and best["0.01"]["kappa"] < 3.68
    octs = json.load(open(os.path.join(HERE, "..", "benchmarks", "b2_gram", "prec_lb_instances.json")))
    assert all(v["ratio"] >= 0.84 for k, v in octs["L"].items() if int(k) <= 5)    # L* >= 0.84 u kappa, kappa < 2^6
    assert max(v["ratio"] for v in octs["rn"].values()) > 1.8                       # rn(W*) reaches 1.85 u kappa


def test_P1_LB_engine_and_commutant_closure():
    """the block instance in the real engine: (i) mm(rn(W*), X0) reproduces err_rn exactly; (ii) an arbitrary binary32
    Gram-space chain started from the engine Gram stays in the circulant algebra bit-for-bit, so its error is >= L*."""
    r = json.load(open(os.path.join(HERE, "..", "benchmarks", "b2_gram", "prec_lb_min_kappa.json")))["0.05"]
    a, b = r["a"], r["b"]
    m, n = 8, 32
    X0, Wst = B.lb_block_matrix(a, b, m, n)
    X0 = X0.astype(np.float32)
    assert np.array_equal(B.rn_1_8_7(X0), X0)
    Q = B.mmE(Wst.astype(np.float32), X0)
    assert abs(B.orth_err(Q) - B.lb_instance(a, b)["err_rn"]) < 1e-6
    A = B.mmE(X0, X0.T)
    kappa = (a + b) / (a - b)
    stages, _ = B.full_chain(1.0 / kappa / 1.05)
    for mode in ("F", "E"):
        top = float(np.linalg.eigvalsh(A.astype(np.float64)).max())
        W = B.gram_chain((A / np.float32(top * 1.001)).astype(np.float32), stages, mode)
        W = (W / np.float32(math.sqrt(top * 1.001))).astype(np.float32)
        for i in range(0, m, 2):     # circulant blocks, identical across blocks, zeros elsewhere
            blk = W[i:i + 2, i:i + 2]
            assert blk[0, 0] == blk[1, 1] and blk[0, 1] == blk[1, 0]
            assert np.array_equal(blk, W[0:2, 0:2])
        off = W.copy()
        for i in range(0, m, 2):
            off[i:i + 2, i:i + 2] = 0
        assert not np.any(off)
        for how in ("plain",):
            e = B.orth_err(B.contract(W, X0, how))
            assert e >= r["L_star"] - 1e-6


# ------------------------------------------------------------------------------------------ Proposition T / Lemma S'
def test_PropT_shifted_gram_error_bound():
    """||(H(Ahat) - H(Atil)) H(Atil)^{-1}|| <= (2/pi)(1 + ln3/2) ||F_A|| = 0.986 ||F_A|| / (lambda_min(Atil) + mu),  H = (. + mu)^{-1/2};
    the unshifted (mu = 0) amplification is kappa^2, the shifted one G^2 = 1/mu."""
    m, n = 64, 256
    for sp in ("logspaced", "half/half"):
        for lk in (6, 9, 11):
            Xt, _, _ = _X(m, n, sp, 2.0 ** lk, lk)
            Xd = Xt.astype(np.float64)
            At = Xd @ Xd.T
            Ah = B.mmE(Xt, Xt.T).astype(np.float64)
            F = np.linalg.norm(Ah - At, 2)
            lmin = np.linalg.eigvalsh(At).min()
            for mu in (0.0, 1e-4, 1e-2):
                if F > (lmin + mu) / 2:
                    continue
                def H(M):
                    lam, V = np.linalg.eigh(M + mu * np.eye(m))
                    return (V / np.sqrt(lam)) @ V.T
                lam, V = np.linalg.eigh(At + mu * np.eye(m))
                Hinv = (V * np.sqrt(lam)) @ V.T
                gam = np.linalg.norm((H(Ah) - H(At)) @ Hinv, 2)
                assert gam <= (2 / math.pi) * (1 + math.log(3) / 2) * F / (lmin + mu)


def test_LemmaS_certificate_contains_spectrum():
    """shifted segment in the engine (binary64 m x m work): every singular value of X+ lies in the Lemma S' interval
    g_mu(sigma(Xt)) * [(1-e)(1-gam)-phi, (1+e)(1+gam)+phi] with measured omega_W, ||F_A||, eps_W = chain residual."""
    m, n = 64, 256
    for lk, G in ((10, 64.0), (12, 200.0)):
        Xt, rho0, s = _X(m, n, "logspaced", 2.0 ** lk, 3 + lk)
        mu = 1.0 / G ** 2
        A = B.mmE(Xt, Xt.T)
        As = ((A + np.float32(mu) * np.eye(m, dtype=np.float32)) / np.float32(1 + mu)).astype(np.float32)
        stages, rc = B.full_chain(math.sqrt((0.9 ** 2 * rho0 ** 2 + mu) / (1 + mu)))
        W = B.gram_chain(As, stages, "D").astype(np.float32)
        Geff = math.sqrt((1 + mu) / ((0.9 * rho0) ** 2 + mu))
        w0 = 0.5 * (1 + Geff)
        Xp = B.contract(W, Xt, "centred", w0).astype(np.float64)
        sp = np.sort(np.linalg.svd(Xp, compute_uv=False))
        g = np.sort(math.sqrt(1 + mu) * s / np.sqrt(s ** 2 + mu))
        Xd = Xt.astype(np.float64)
        F = np.linalg.norm(A.astype(np.float64) - Xd @ Xd.T, 2)
        gam = 0.9863 * F / (s[-1] ** 2 + mu) * (1 + mu)                    # As normalisation rescales F and mu alike
        e = (1 - rc) / (1 + rc) * 1.5 + 1e-6
        M = W.astype(np.float64) - w0 * np.eye(m)
        oW = np.linalg.norm(B.rn_1_8_7((W - np.float32(w0) * np.eye(m, dtype=np.float32))).astype(np.float64) - M, 2) / B.U / np.linalg.norm(M, 2)
        Hmin = 1.0 / math.sqrt(1 + 1e-30)
        phi = (oW * B.U * np.linalg.norm(M, 2)) / (Hmin * (1 - e) * (1 - gam)) + 1e-5
        lo = (1 - e) * (1 - gam) - phi
        hi = (1 + e) * (1 + gam) + phi
        assert np.all(sp >= g * lo - 1e-12) and np.all(sp <= g * hi + 1e-12)


# ------------------------------------------------------------------------------------------ Ozaki single segment
def test_ozaki_single_segment_is_gram_limited():
    """T1 with the 2-slice Ozaki contraction: error tracks eta_A = ||A^-1/2 F_A A^-1/2|| (the kappa^2 u32 sqrt(n) Gram
    term) and grows ~kappa^2; exact Gram removes it (floor ~ u^2 kappa)."""
    m, n = 64, 256
    errs, etas = [], []
    for lk in (6, 8):
        Xt, _, _ = _X(m, n, "half/half", 2.0 ** lk, 100 * lk + 9)
        Xd = Xt.astype(np.float64)
        Aex = Xd @ Xd.T
        A32 = B.mmE(Xt, Xt.T).astype(np.float64)
        lam, V = np.linalg.eigh(Aex)
        Ais = (V / np.sqrt(lam)) @ V.T
        eta = np.linalg.norm(Ais @ (A32 - Aex) @ Ais, 2)
        lam2, V2 = np.linalg.eigh(A32)
        W = ((V2 / np.sqrt(lam2)) @ V2.T).astype(np.float32)
        e = B.orth_err(B.contract(W, Xt, "ozaki"))
        WE = ((V / np.sqrt(lam)) @ V.T).astype(np.float32)
        e_ex = B.orth_err(B.contract(WE, Xt, "ozaki"))
        assert 0.5 * eta <= e <= 1.5 * eta + 4 * B.U ** 2 * 2.0 ** lk
        assert e_ex <= 2 * B.U ** 2 * 2.0 ** lk
        errs.append(e); etas.append(eta)
    assert errs[1] / errs[0] > 8                                   # ~ 16 for kappa^2


# ------------------------------------------------------------------------------------------ segmented schemes
def test_segmented_schemes_horizon():
    """measured (64 x 256): G1-plain fails 0.05 at kappa = 2^5; T1-ozaki fails 2^-8 at 2^8; T2 (shifted segment +
    Ozaki-centred final) and T3 (three shifted/centred segments) meet 2^-8 at kappa = 2^12."""
    m, n = 64, 256
    f = 0.5 * B.U32 * math.sqrt(n)
    Xt, rho0, _ = _X(m, n, "half/half", 2.0 ** 5, 11)
    segs, _ = B.design_schedule(rho0, 1, how="plain", c_W=0.75, f_gram=f, om_X=2 / 16, calibrated=True)
    assert B.orth_err(B.run_schedule(Xt, segs, how="plain")) > 0.05
    Xt, rho0, _ = _X(m, n, "half/half", 2.0 ** 8, 12)
    segs, _ = B.design_tikhonov(rho0, 1, om_W=1.0, f_gram=f, how_last="ozaki_centred", Ggrid=GG)
    assert B.orth_err(B.run_tikhonov(Xt, segs, how_last="ozaki_centred")) > 2 ** -8
    for sp in ("logspaced", "half/half"):
        Xt, rho0, _ = _X(m, n, sp, 2.0 ** 12, 13)
        segs, _ = B.design_tikhonov(rho0, 2, om_W=1.0, f_gram=f, how_last="ozaki_centred", Ggrid=GG)
        assert B.orth_err(B.run_tikhonov(Xt, segs, how_last="ozaki_centred")) < 2 ** -8
        segs, _ = B.design_tikhonov(rho0, 3, om_W=1.0, f_gram=f, how_last="centred", Ggrid=GG)
        assert B.orth_err(B.run_tikhonov(Xt, segs, how_last="centred")) < 2 ** -8


def test_minimax_partial_segment_is_ill_conditioned():
    """REFUTES the premise kappa(W_s) ~ rho_b/rho_a for minimax (equioscillating) segments: one greedy quintic stage
    on [rho, 1] has H = p(x)/x dipping to ~rho'/x_2, so kappa(W) >= 0.8/rho although the gain is only ~4.25."""
    for rho in (1e-3, 4e-3, 1e-2):
        c, r1 = B.stage_for(rho)
        xs = np.geomspace(rho, 1, 20001)
        H = B.pval(c, xs) / xs
        assert H.max() / H.min() >= 0.8 / rho
        assert r1 / rho < 4.3


def test_shifted_model_monotone_and_greedy_premise():
    """the shifted-segment certified map r -> ratio(r, G) is nondecreasing in r for every G (greedy optimality premise)."""
    f = 0.5 * B.U32 * 16
    rs = np.geomspace(1e-4, 0.9, 40)
    for G in (4.0, 32.0, 200.0, float("inf")):
        v = [B.tik_segment_model(r, G, False, 1.0, f)["ratio"] for r in rs]
        assert all(v[i + 1] >= v[i] - 1e-12 for i in range(len(v) - 1))


# ------------------------------------------------------------------------------------------ cost model / guard
def test_cost_model_and_zero_regression_guard():
    """N = 1024 (m = 256, n = 1024): at kappa = 2^10 the T2-ozaki scheme (5 rect) is cheaper than the 8-stage
    rectangular chain (16 rect) and moves 4x fewer wire scalars; at kappa = 2^6 a 3-segment schedule would regress
    (6 + 31 r > 6 (2 + r) needs n/m < 4.17) so the guard must pick T2 or RC."""
    m, n = 256, 1024
    rc = 8 * B.rect_stage_cost(m, n)[1]
    t2 = B.segment_cost(m, n, 6, "centred")[1] + B.segment_cost(m, n, 4, "ozaki_centred")[1]
    assert t2 < rc and abs(t2 / rc - 0.75) < 0.03
    assert B.wire_scalars(m, 2) * 4 == 8 * 2 * 3 * m * (m + 1) // 2
    rc6 = 6 * B.rect_stage_cost(m, n)[1]
    t3 = sum(B.segment_cost(m, n, k, "centred")[1] for k in (6, 2, 2))
    t2c = sum(B.segment_cost(m, n, k, "centred")[1] for k in (6, 2))
    assert t3 > rc6 > t2c


# ------------------------------------------------------------------------------------------ steering follow-up
def test_PropC_certifiability_threshold():
    """one Gram segment X+ = W' Xt, W' = W + E, ||E|| <= omega u ||W - w0 I||:  certifiable iff
    beta = omega u ||W - w0 I|| / Hmin < 1.  Sufficiency: sigma_min(W' Xt) >= (1 - beta) sigma_min(W Xt) (checked on
    random admissible E); necessity: the rank-one E = -Hmin v v^T (v the Hmin eigenvector) is admissible once beta >= 1
    and makes the output singular."""
    rng = np.random.default_rng(0)
    m, n = 16, 64
    Xt, _, s = _X(m, n, "logspaced", 64.0, 1)
    Xd = Xt.astype(np.float64)
    lam, V = np.linalg.eigh(Xd @ Xd.T)
    W = (V / np.sqrt(lam)) @ V.T                       # full-convergence segment: kappa(W) = kappa(Xt)
    Hmin, Hmax = 1 / math.sqrt(lam.max()), 1 / math.sqrt(lam.min())
    for w0 in (0.0, 0.5 * (Hmin + Hmax)):
        R = np.linalg.norm(W - w0 * np.eye(m), 2)
        for om in (0.5, 1.0, 2.0, 4.0):
            beta = om * B.U * R / Hmin
            base = np.linalg.svd(W @ Xd, compute_uv=False).min()
            for _ in range(5):
                E = rng.standard_normal((m, m)); E *= om * B.U * R / np.linalg.norm(E, 2)
                smin = np.linalg.svd((W + E) @ Xd, compute_uv=False).min()
                if beta < 1:
                    assert smin >= (1 - beta) * base - 1e-12
            if beta >= 1:
                v = V[:, -1]                           # eigenvector of W with eigenvalue Hmin
                E = -Hmin * np.outer(v, v)
                assert np.linalg.norm(E, 2) <= om * B.U * R + 1e-15
                assert np.linalg.svd((W + E) @ Xd, compute_uv=False).min() < 1e-10


def test_steer_self_correction_and_certificates():
    """kappa = 16, 64 (m = 32, n = 8m): plain segment, then centred segments: delta_2 <= u delta_1, delta_3 <= 1e-5;
    the a-posteriori Lemma S' certificate contains the output spectrum and is within 3x of the measured error.
    kappa = 1024: an unshifted first segment cannot be certified (omega u kappa > 1), the shifted (G = 64) plan can."""
    import b2_steer as St
    INF = float("inf")
    m, n = 32, 256
    for kappa in (16.0, 64.0):
        Xt, _, s = _X(m, n, "half/half", kappa, int(kappa))
        Q, infos, eps, d = St.run_scheme(Xt, s[-1] * (1 - 1e-6), s[0] * (1 + 1e-6),
                                         [(INF, "plain"), (INF, "centred"), (INF, "centred")])
        assert d[1] <= B.U * d[0] and d[2] <= 1e-5 and d[0] > 0.2 * B.U * kappa
        assert d[2] <= eps <= 3 * d[2] + 2e-6
        for inf_, dd in zip(infos, d):
            assert dd <= max(inf_["hi_best"] ** 2 - 1, 1 - inf_["lo_best"] ** 2) + 1e-12
    Xt, _, s = _X(m, n, "logspaced", 1024.0, 5)
    _, _, eps_u, _ = St.run_scheme(Xt, s[-1] * (1 - 1e-6), s[0] * (1 + 1e-6), [(INF, "plain"), (INF, "centred")])
    assert not np.isfinite(eps_u)
    Q, _, eps_s, d = St.run_scheme(Xt, s[-1] * (1 - 1e-6), s[0] * (1 + 1e-6),
                                   [(64.0, "centred"), (INF, "centred"), (INF, "centred")])
    assert d[-1] <= eps_s <= 2e-4
