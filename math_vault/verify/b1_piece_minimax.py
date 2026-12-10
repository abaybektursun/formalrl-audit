"""
pytest piece for theorem B1 (minimax odd-polynomial chains).  Runs in a few seconds.

Checks: certified brackets of E_d, structure claims S1-S4 (fresh optima and every stored stage),
the d=3 closed form (30 digits), limits s_d / C_d, the proven Bernstein two-sided bound, the monotone
gain lemma, the noisy greedy recursion, noise floor / horizons, greedy optimality spot checks, the
exact-rational re-certification of benchmarks/b1_minimax/chains.json, and the fixed-quintic baseline.
"""
import math
import os
import random
import sys
from fractions import Fraction

import mpmath as mp
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b1_chainlib as L  # noqa: E402

DS = (3, 5, 7)
RHOS = ["1e-8", "1e-3", "0.07", "0.4", "0.9", "0.999"]


@pytest.fixture(scope="module")
def chains():
    return L.load_chains()


@pytest.fixture(autouse=True)
def _mp_precision():
    """The library sets its own working precision internally; the comparisons below are done at 60 digits
    (and the ambient precision is restored afterwards so other test modules are unaffected)."""
    with mp.workdps(60):
        yield


# ------------------------------------------------------------------------------- task 1
@pytest.mark.parametrize("d", DS)
def test_remez_bracket_mp_and_exact(d):
    q = (d - 1) // 2
    for rs in RHOS:
        rho = mp.mpf(rs)
        r = L.remez_odd(rho, d, dps=40)
        assert r["alternates"] and len(r["alt"]) == q + 2
        # de la Vallee-Poussin lower bound <= levelled error <= exact sup-norm, all within 1e-36 relative
        assert r["E_lo"] <= r["E"] * (1 + mp.mpf(10) ** -38)
        assert r["E"] <= r["E_hi"] * (1 + mp.mpf(10) ** -38)
        assert (r["E_hi"] - r["E_lo"]) <= mp.mpf(10) ** -36 * r["E"]
        # the same statement in exact rational arithmetic (Sturm-isolated critical points, no sampling)
        c = L.certify_bracket(r["coeffs"], r["rho"], 1)
        assert c["alternation"] and c["pattern_ok"] and c["n_crit"] == q
        assert Fraction(0) < c["E_lo"] <= c["E_hi"] < 1
        assert c["E_hi"] - c["E_lo"] <= c["E_hi"] * Fraction(1, 10 ** 36)
        assert c["E_lo"] <= L.to_frac(r["E"]) * (1 + Fraction(1, 10 ** 38))
        assert L.to_frac(r["E"]) <= c["E_hi"] * (1 + Fraction(1, 10 ** 38))
        # exact sup|p-1| equals E_hi up to the enclosure width
        assert c["sup_err_lo"] <= c["sup_err_hi"] and c["sup_err_hi"] - c["E_hi"] <= Fraction(1, 10 ** 36)


def test_float64_path_matches_mp():
    for d in DS:
        for rho in (1e-6, 1e-3, 0.05, 0.3, 0.8, 0.97):
            cf, E, alt = L.remez_odd_f64(rho, d)
            r = L.remez_odd(rho, d, dps=30)
            cert = L.certify_bracket(list(cf), rho, 1)
            # near-optimal in sup norm (exact evaluation), E accurate to ~1e-13 absolute
            assert float(cert["sup_err_hi"]) - float(r["E"]) < 5e-14
            assert abs(E - float(r["E"])) < 5e-14
            assert len(alt) == (d - 1) // 2 + 2


# ------------------------------------------------------------------------------- d = 3 closed form
def test_cubic_closed_form_30_digits():
    for rs in ["1e-8", "1e-4", "0.02", "0.25", "0.6", "0.95", "0.9999"]:
        rho = mp.mpf(rs)
        r = L.remez_odd(rho, 3, dps=45)
        cf = L.cubic_closed_form(rho, dps=45)
        with mp.workdps(45):
            assert abs(r["E"] - cf["E"]) < mp.mpf(10) ** -32
            assert max(abs(a - b) for a, b in zip(r["coeffs"], cf["coeffs"])) < mp.mpf(10) ** -31 * abs(cf["coeffs"][0])
            assert abs(r["alt"][1] - cf["x1"]) < mp.mpf(10) ** -32
            # R_3 = 3 sqrt3 rho (1+rho) / (2 (1+rho+rho^2)^(3/2))
            R3 = 3 * mp.sqrt(3) * rho * (1 + rho) / (2 * (1 + rho + rho ** 2) ** mp.mpf(1.5))
            assert abs(r["R"] - R3) < mp.mpf(10) ** -32


# ------------------------------------------------------------------------------- S1 - S4
def _count_roots(g, A, B):
    iso = L._isolate_roots(g, Fraction(A), Fraction(B))
    return len(iso[0]) if iso else 0


def _check_structure(c, lo, hi, q):
    """S1-S3 for a stage polynomial (any gauge) on [lo,hi], exact arithmetic."""
    c = [L.to_frac(v) for v in c]
    lo, hi = L.to_frac(lo), L.to_frac(hi)
    cert = L.certify_bracket(c, lo, hi, bits=120)
    assert cert["alternation"] and cert["n_crit"] == q            # S1: q+2 points incl. both endpoints
    assert cert["pattern_ok"]                                     # S3: p(lo) low; p(hi) high iff q even
    g = L.pderiv_y(c)
    # S2: all q positive roots of p' lie in (lo,hi)  (none in (0,lo^2] or [hi^2, inf))
    big = 1 + max(abs(v / g[-1]) for v in g[:-1])                 # Cauchy root bound
    assert _count_roots(g, 0, lo * lo) == 0 and _count_roots(g, hi * hi, max(big, hi * hi + 1)) == 0
    assert L._horner(g, lo * lo) != 0 and L._horner(g, hi * hi) != 0 and g[0] > 0   # p'(0) = c1 > 0
    # hence p is strictly increasing on [0, x_1] and sup_[0,hi] p = max_[lo,hi] p
    r0 = L.poly_range_exact(c, 0, hi, bits=120)
    assert r0["n_crit"] == q and r0["min_lo"] == 0 and L.peval(c, lo) > 0
    assert abs(r0["max_hi"] - cert["b_hi"]) < Fraction(1, 10 ** 30)
    # coefficient signs alternate (+,-,+,-)
    assert all((v > 0) == (k % 2 == 0) for k, v in enumerate(c))
    # S3 beyond hi: q even -> increasing and unbounded; q odd -> decreasing, eventually negative
    far = 4 * max(hi, 1)
    if q % 2 == 0:
        assert L._horner(g, hi * hi) > 0 and c[-1] > 0 and L.peval(c, far) > L.peval(c, hi)
    else:
        assert L._horner(g, hi * hi) < 0 and c[-1] < 0 and L.peval(c, far) < 0


@pytest.mark.parametrize("d", DS)
def test_structure_S1_S2_S3_fresh(d):
    for rs in ["1e-6", "0.01", "0.2", "0.7", "0.99"]:
        r = L.remez_odd(mp.mpf(rs), d, dps=40)
        _check_structure(r["coeffs"], r["rho"], 1, (d - 1) // 2)
        # p(rho) = 1-E, p(1) = 1 +/- E by parity
        E = r["E"]
        assert abs(r["errs"][0] + E) < mp.mpf(10) ** -35
        sign = 1 if ((d - 1) // 2) % 2 == 0 else -1
        assert abs(r["errs"][-1] - sign * E) < mp.mpf(10) ** -35


def test_structure_S2_S3_on_stored_chains(chains):
    n = 0
    for ch in chains["chains"]:
        if ch["tag"] != "requested":
            continue
        q = (ch["d"] - 1) // 2
        for st in ch["stages"]:
            c = [float.fromhex(h) for h in st["coeffs_hex"]]
            if float(st["stored_poly_E_bracket_dec"][1]) < 1e-9:
                continue      # float64 rounding of the coefficients dominates the equi-oscillation
            _check_structure(c, float.fromhex(st["l_hex"]), float.fromhex(st["u_hex"]), q)
            n += 1
    assert n >= 40


@pytest.mark.parametrize("d", DS)
def test_S4_monotone_and_gain_lemma(d):
    rs = [mp.mpf(10) ** (-mp.mpf(j) / 3) for j in range(24, -1, -1)][:-1] + [mp.mpf("0.9"), mp.mpf("0.99")]
    rs = sorted(rs)
    E = [L.E_d(r, d, 30) for r in rs]
    assert all(E[i] > E[i + 1] for i in range(len(E) - 1))                    # S4 strictly decreasing
    gain = [(1 - e) / (1 + e) / r for e, r in zip(E, rs)]
    assert all(gain[i] >= gain[i + 1] for i in range(len(gain) - 1))          # R_d(rho)/rho non-increasing
    assert gain[0] <= L.s_d(d) / 2 and gain[0] > L.s_d(d) / 2 * (1 - mp.mpf("1e-6"))
    # continuity modulus spot check: |E(rho(1+h)) - E(rho)| -> 0
    for r in (mp.mpf("0.01"), mp.mpf("0.5")):
        assert abs(L.E_d(r * (1 + mp.mpf("1e-9")), d, 30) - L.E_d(r, d, 30)) < mp.mpf("1e-7")


# ------------------------------------------------------------------------------- task 3
def test_limits_s_d_and_C_d():
    with mp.workdps(40):
        s5 = L.s_d(5)
        assert abs(64 * s5 ** 3 + 400 * s5 ** 2 - 4375 * s5 - 31250) < mp.mpf(10) ** -30
        s7 = L.s_d(7)
        assert abs(3 ** 9 * s7 ** 4 - 2 * 3 ** 6 * 7 ** 4 * s7 ** 2 + 5 ** 3 * 7 ** 7) < mp.mpf(10) ** -25
        assert abs(L.s_d(3) - 3 * mp.sqrt(3)) < mp.mpf(10) ** -35
        for d in DS:
            vals = [(1 - L.remez_odd(mp.mpf(10) ** (-k), d, dps=40)["E"]) * mp.mpf(10) ** k for k in (9, 11)]
            s_num = vals[1] + (vals[1] - vals[0]) / 99          # Richardson (error model s + c*rho)
            assert abs(s_num / L.s_d(d) - 1) < mp.mpf(10) ** -15
            q = (d - 1) // 2
            Cd = mp.mpf(L.C_d(d).numerator) / L.C_d(d).denominator
            dl = mp.mpf(10) ** -7
            E = L.remez_odd(d=d, delta=dl, dps=40)["E"]
            assert abs(E / dl ** (q + 1) / Cd - 1) < 5 * dl
    assert (L.C_d(3), L.C_d(5), L.C_d(7)) == (Fraction(3, 16), Fraction(5, 64), Fraction(35, 1024))


def test_bernstein_two_sided_bound():
    for d in DS:
        for rs in ["1e-6", "0.01", "0.2", "0.5", "0.8", "0.99", "0.99999"]:
            lo, hi = L.E_bounds_bernstein(mp.mpf(rs), d)
            E = L.remez_odd(mp.mpf(rs), d, dps=30)["E"]
            assert lo <= E <= hi
        lo, hi = L.E_bounds_bernstein(None, d, delta=mp.mpf("1e-40"))
        assert 0 < lo < hi and hi / lo - 1 < mp.mpf("1e-38")


# ------------------------------------------------------------------------------- task 4
def test_recursion_and_single_stage_formula():
    for d in DS:
        for eta in (0.0, 2.0 ** -12, 2.0 ** -7):
            rho0 = mp.mpf("0.05")
            rec = L.greedy_recursion(rho0, d, 4, eta, dps=40)
            rho = rho0
            for t in range(4):
                E = L.E_d(rho, d, 40)
                assert abs(E - rec["E"][t]) <= mp.mpf(10) ** -30 * E
                rho = ((1 - E) / (1 + E) - eta) / (1 + eta)
                assert abs(rho - rec["rho"][t + 1]) < mp.mpf(10) ** -30
                # eps_{t+1} = E + eta (1 + E)
                assert abs(rec["eps"][t + 1] - (E + eta * (1 + E))) < mp.mpf(10) ** -30
            assert all(rec["eps"][t + 1] < rec["eps"][t] for t in range(4))
    # known values (noise-free quintic, kappa0 = 100)
    rec = L.greedy_recursion(mp.mpf("0.01"), 5, 5, 0)
    ref = ["0.91908993356", "0.70720349130", "0.26943597025", "0.012528291804", "1.2290738157e-6"]
    for e, r in zip(rec["eps"][1:], ref):
        assert abs(e / mp.mpf(r) - 1) < mp.mpf("1e-6")
    # collapse: eta = 2^-8, d = 5, kappa0 = 1e3 -> certificate lost at stage 2
    assert L.greedy_recursion(mp.mpf("1e-3"), 5, 4, 2.0 ** -8)["collapsed_at"] == 2
    # per-stage (mixed precision) eta lists
    rec = L.greedy_recursion(mp.mpf("1e-3"), 5, 7, [2.0 ** -24] * 2 + [2.0 ** -7] * 5)
    assert rec["collapsed_at"] is None and abs(rec["eps"][-1] - mp.mpf("0.0078131994")) < mp.mpf("1e-9")


def test_noise_floor_and_horizons():
    for d in DS:
        q = (d - 1) // 2
        Cd = mp.mpf(L.C_d(d).numerator) / L.C_d(d).denominator
        sd = L.s_d(d)
        for eta in (mp.mpf(2) ** -12, mp.mpf(2) ** -7):
            fl = L.noise_floor(eta, d, dps=30)
            # fixed point property and eps* = eta + C_d (2 eta)^(q+1) (1 + O(eta))
            assert abs(L._phi_gap(fl["rho_star"], d, eta, 30)) < mp.mpf(10) ** -25
            excess = fl["eps_star"] - eta
            assert excess > 0 and abs(excess / (Cd * (2 * eta) ** (q + 1)) - 1) < 4 * eta
            rmin = L.rho_min_cert(eta, d, dps=25)
            assert abs(L.R_d(rmin, d, 30) - eta) < mp.mpf(10) ** -18
            kc = 1 / rmin
            assert kc < sd / (2 * eta) and kc > 0.995 * sd / (2 * eta)       # proven upper bound, tight
            ru = L.rho_unstable(eta, d, dps=25)
            kv = 1 / ru
            bound = (sd / 2 - 1 - eta) / eta
            assert kv < bound and kv > 0.985 * bound
            assert rmin < ru < fl["rho_star"]
            # below the unstable point the certified ratio decreases, above it increases
            assert L._phi_gap(ru * mp.mpf("0.9"), d, eta, 30) < 0 < L._phi_gap(ru * mp.mpf("1.1"), d, eta, 30)
    fl = L.noise_floor(mp.mpf(2) ** -7, 5, dps=30)
    assert abs(fl["eps_star"] - mp.mpf("0.00781280039219392")) < mp.mpf("1e-15")
    assert abs(1 / L.rho_unstable(mp.mpf(2) ** -7, 5, dps=25) - mp.mpf("414.67876312")) < mp.mpf("1e-6")


# ------------------------------------------------------------------------------- task 5 (spot check)
def test_no_random_polynomial_beats_remez_ratio():
    """max over odd p of min/max on [rho,1] is R_d(rho): random + local perturbation search never exceeds it."""
    rnd = random.Random(12345)
    for d in (3, 5, 7):
        for rho in (0.02, 0.3):
            R = float(L.R_d(rho, d, 30))
            cg = [float(v) for v in L.remez_odd(rho, d, dps=30)["coeffs"]]
            best = -1.0
            for i in range(300):
                if i % 2 == 0:
                    c = [rnd.uniform(-1, 1) * 10 ** rnd.uniform(-1, 1.5) for _ in cg]
                else:
                    c = [v * (1 + 10 ** rnd.uniform(-8, -1) * rnd.uniform(-1, 1)) for v in cg]
                a, b, _, _ = L.poly_range_f64(c, rho, 1.0)
                if b <= 0:
                    a, b = -b, -a
                if b > 0:
                    best = max(best, a / b)
            assert best <= R * (1 + 1e-12)
            a, b, _, _ = L.poly_range_f64(cg, rho, 1.0)
            assert abs(a / b - R) < 1e-12


def test_two_stage_objective_greedy_vs_perturbations():
    """T = 2 certified-interval objective: greedy value reproduced, perturbed chains are never better."""
    rnd = random.Random(7)
    for d, rho0, eta in [(3, 0.1, 2.0 ** -7), (5, 0.1, 0.0), (5, 0.02, 2.0 ** -7)]:
        g = float(L.greedy_recursion(rho0, d, 2, eta, dps=30)["eps"][-1])
        r0 = L.remez_odd(rho0, d, dps=30)
        rho1 = (float(r0["R"]) - eta) / (1 + eta)
        r1 = L.remez_odd(rho1, d, dps=30)
        c0 = [float(v) for v in L.to_gauge(r0["coeffs"], r0["E"], eta, "upper")]
        c1 = [float(v) for v in r1["coeffs"]]

        def obj(ca, cb):
            iv = L.propagate_interval_f64([ca, cb], rho0, 1.0, eta)
            lo, hi = iv[-1]
            return (hi - lo) / (hi + lo) if (len(iv) == 3 and lo > 0) else 2.0

        assert abs(obj(c0, c1) - g) < 1e-12
        for _ in range(200):
            s = 10 ** rnd.uniform(-7, -0.5)
            ca = [v * (1 + s * rnd.uniform(-1, 1)) for v in c0]
            cb = [v * (1 + s * rnd.uniform(-1, 1)) for v in c1]
            assert obj(ca, cb) >= g - 1e-13


# ------------------------------------------------------------------------------- task 6
def test_stored_chains_recertify_exact(chains):
    n_ok = 0
    for ch in chains["chains"]:
        if ch["status"] != "certified":
            assert ch["eps_certified_f64"] is None
            continue
        res = L.certify_stored_chain(ch, bits=100)
        assert res["ok"]
        assert float(res["eps"]) <= ch["eps_certified_f64"] * (1 + 1e-13)
        ideal = float(ch["eps_ideal_recursion_dec"])
        assert abs(ch["eps_certified_f64"] / ideal - 1) < 1e-9          # float64 rounding costs < 1e-9 relative
        for st, cert in zip(ch["stages"], res["stage_certs"]):
            eta_t = Fraction(float.fromhex(st["eta_hex"]))
            if not st["final"]:
                assert (1 + eta_t) * cert["b_hi"] <= 1                 # upper-anchored gauge, exact
                assert cert["a_lo"] - eta_t * cert["b_hi"] > 0         # perturbed spectrum stays in (0,1]
            lo_s, hi_s = (Fraction(s) for s in st["E_bracket_dec"])
            assert 0 <= lo_s <= hi_s
        n_ok += 1
    assert n_ok >= 20
    # collapsed requested chains are exactly those predicted by the recursion
    n_collapsed = 0
    for ch in chains["chains"]:
        if ch["tag"] != "requested":
            continue
        rec = L.greedy_recursion(float.fromhex(ch["rho0_hex"]), ch["d"], ch["T"], ch["eta"], dps=30)
        assert (rec["collapsed_at"] is None) == (ch["status"] == "certified")
        n_collapsed += ch["status"] != "certified"
    assert n_collapsed == 7      # d=5: kappa0 in {1e3,1e4} x T in {3,4,5} at eta=2^-8, and d=3 kappa0=1e3 at eta=2^-8


def test_stored_chain_scalar_and_matrix_action(chains):
    ch = L.find_chain(chains, 5, 5, 100.0, 0.0)
    cs = L.chain_coeffs(ch)
    x = np.concatenate([np.geomspace(0.01, 1.0, 4001), np.linspace(0.01, 1.0, 4001)])
    y = L.apply_chain_scalar(cs, x)
    assert np.max(np.abs(y - 1)) <= ch["eps_certified_f64"] * (1 + 1e-9) + 1e-15
    rng = np.random.default_rng(0)
    m, n = 12, 20
    U, _ = np.linalg.qr(rng.standard_normal((m, m)))
    V, _ = np.linalg.qr(rng.standard_normal((n, m)))
    sv = np.geomspace(0.01, 1.0, m)
    Q = L.apply_chain_matrix(cs, (U * sv) @ V.T)
    assert np.linalg.norm(Q - U @ V.T, 2) <= ch["eps_certified_f64"] + 1e-11


# ------------------------------------------------------------------------------- task 7
def test_fixed_quintic_baseline():
    F = [mp.mpf("3.4445"), mp.mpf("-4.7750"), mp.mpf("2.0315")]
    with mp.workdps(30):
        for kap, ref in [(10, "0.318168537822815"), (100, "0.318168537822815"), (1000, "0.52945605"), (10000, "0.95152691")]:
            a, b = L.propagate_interval_mp([F] * 5, 1 / mp.mpf(kap), 1, 0)[-1]
            res = max(1 - a, b - 1)
            assert abs(res - mp.mpf(ref)) < mp.mpf("1e-7")
            # cross-check the exact interval image against dense sampling of the 5-fold composition
            xs = np.geomspace(1.0 / kap, 1.0, 200001)
            ys = L.apply_chain_scalar([[float(v) for v in F]] * 5, xs)
            assert float(a) - 1e-12 <= ys.min() and ys.max() <= float(b) + 1e-12
            assert ys.min() - float(a) < 2e-3 and float(b) - ys.max() < 2e-3
        # greedy at equal stage count
        assert L.greedy_recursion(mp.mpf("0.01"), 5, 5, 0)["eps"][-1] < mp.mpf("1.3e-6")


# ------------------------------------------------------------------------------- task 8
def test_overshoot_direction_by_parity(chains):
    for d, T, k in [(5, 4, 100.0), (3, 4, 1000.0), (7, 4, 1000.0)]:
        ch = L.find_chain(chains, d, T, k, 0.0)
        cs = [[mp.mpf(float.fromhex(h)) for h in st["coeffs_hex"]] for st in ch["stages"]]
        rho0 = mp.mpf(float.fromhex(ch["rho0_hex"]))
        A0 = ch["stages"][0]["endpoint_logderiv_upper"]
        with mp.workdps(30):
            p_top = L.peval(cs[0], mp.mpf(1))
            p_over = L.peval(cs[0], mp.mpf(1) + mp.mpf("1e-5"))
            if ((d - 1) // 2) % 2 == 0:
                assert A0 > 1 and p_over > p_top                      # q even: overshoot pushes upward
            else:
                assert A0 < -1 and p_over < p_top                     # q odd: pushed below the minimum
                z = min(r for r in ch["stages"][0]["factored_form"]["real_roots_y"] if r > 1)
                assert L.peval(cs[0], mp.sqrt(mp.mpf(z)) * (1 + mp.mpf("1e-6"))) < 0   # sign flip beyond sqrt(z)
            # first-order law: relative change of p_0 at the top is A0 * tau
            assert abs((p_over / p_top - 1) / mp.mpf("1e-5") / A0 - 1) < 0.05
            # designing for [rho0/(1+tau), 1] is safe and cheap
            tau = mp.mpf("0.1")
            guard = L.greedy_recursion(rho0 / (1 + tau), d, T, 0)["eps"][-1]
            iv = L.propagate_interval_mp(cs, rho0, 1 + tau, 0)
            unguarded = mp.inf if (len(iv) < T + 1 or iv[-1][0] <= 0) else max(1 - iv[-1][0], iv[-1][1] - 1)
            assert guard < unguarded and guard < 1.5 * mp.mpf(ch["eps_certified_dec"])
