"""Certified complement probe for warm-started subspace updates -- drop-in helper (THM-B4/B10/B12/B14 update paths).

    mu, tau, Y, flops = complement_probe(G, V_block, theta_k, theta_l, sigma=s_block)  # pass iff mu <= tau
    U, V, s, info = probed_update(update_fn, cold_fn, G, U_prev, V_prev, k, **kw)
    U, V, s, info = update_subspace_probed(G_new, U_prev, V_prev, k, ...)  # documented B4 warm entry point

Why: a warm start only sees span(V_prev); est uses the in-block gap theta_k - theta_l, P = I - V V^T (kills B4-K4:
hidden new top direction; B4-K5: hidden direction + flat complement cluster just below tau; B4-K6: fixed public seed).
If ||G P|| <= t, the out-of-block part of est grows by <= (theta_k - theta_l)/(theta_k - t) ((s - theta_l)/(s - t) falls
in s >= theta_k), so a certified est stays <= tol for t <= t_max = theta_k - (theta_k - theta_l) est/tol.  Observed-mu
threshold tau = max((theta_k + theta_l)/2, t_max) (certified runs; the midpoint = factor-2 allowance when est > tol/2;
uncertified runs: the midpoint).  The probe decides between "||G P|| >= theta_k" (wrong top-k) and "mu <= tau", with
three outcomes; only 'pass' lets a certificate stand:
 (F) RIGOROUS, 0 products: G^T U = V S on the block => ||G P||_2^2 <= ||G P||_F^2 <= ||G||_F^2 - sum S^2 =: t_F.
     t_F + 2^-18 ||G||_F^2 <= tau^2 -> pass (low-rank-plus-noise G).  After j Krylov degrees the interlacing form
     t_F - sum_{i>=2} mu_i^2 (Krylov Ritz values mu_i <= lambda_i) is tested too.
 (K) PROBABILISTIC: block Krylov K_j = span{Y0, B Y0, .., B^j Y0}, B = P G^T G P, Y0 = orth(P Omega), Omega n x r
     Gaussian from FRESH OS entropy per call (seed=None; an int seed only for reproducible tests), mu = top Ritz value
     of G on K_j (one G + one G^T product of width r per degree, products 2j + 1).
     fail iff mu - eta > tau (a complement direction above tau exists; eta = product-error allowance).
     pass iff mu + eta <= tau and eps(c^2, j) <= eps*, c = (mu + eta)/(theta_k - eta).
     PROVEN (exact arithmetic, gap-free, any spectrum): if lambda_1(B) >= theta_k^2 and the top Ritz value of K_j is
     <= mu, then for y = T_j(2B/mu^2 - 1) P Omega x: cos^2(v_1, range P Omega) <= eps(c^2, j) = c^2/((1 - c^2) T_j(2/c^2
     - 1)^2).  cos^2 ~ Beta(r/2, (N - r)/2), N = n - l, for G, V independent of Omega, and P(Beta <= eps*) <=
     (N eps*/2)^(r/2)/Gamma(r/2 + 1) = delta.  The stopping rule only passes with eps <= eps* (a FIXED threshold), so
     adaptivity in j is free: P(pass | ||G P|| >= theta_k) <= delta = DELTA/(MAX_RETRY + 1) per probe, <= DELTA = 1e-6
     per update (fresh Omega per attempt).  N <= r(j+1): K_j = range(P), the verdict is deterministic.
     Floating point (first order): products differ from G by <= 2^-16 |G||Y| (2-slice coarse) or the B4 fine floor;
     eta = 2^-14 sqrt(r(j+1)) ||G||_F (coarse) covers mu and theta_k; coarse is used iff eta <= 0.05 theta_k at Q_MAX,
     else S = 3..6 exact-tile products.  Rounding of the Krylov iterates is not part of the proof.
 undecided (j = Q_MAX, neither) -> treated as fail: never certify when the probe cannot decide.
On fail/undecided the top-r Ritz vectors replace the trailing r block columns and the update reruns (<= MAX_RETRY,
fresh Omega each time), then a cold start.  An uncertified stop with est <= EST_PROBE tol is probed too and takes the
same recovery when it does not pass (a small est never stands next to an unverified complement).
Cost (B4 units, coarse): (2j + 1) 6 m n r FLOPs.  MEASURED (300 x 700, ||dG|| = 1e-5..1e-1 s_k): j = 3 (7 products),
+1.9-4.4 % (k = 16), +3.0-9.0 % (k = 4); rotated-tail gray zone ||G P|| in (theta_l, theta_k): j = 6, no rerun.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b4_svdfree_subspace_tracking as B4  # noqa: E402
from b4_engine import Engine  # noqa: E402
from b4_svdfree_subspace_tracking import _mm32, f32, rn_1_8_7  # noqa: E402

R_PROBE, Q_MAX, MAX_RETRY = 6, 16, 2   # r = 6 probe columns, <= 16 Krylov degrees, <= 2 reruns before a cold start
DELTA = 1e-6             # P(certified with ||G P|| >= theta_k) per update, over the probe's internal randomness
EST_PROBE = 100.0        # uncertified stops with est <= 100 tol are probed too: not passing -> rerun, then cold
ETA_COARSE = 0.05        # coarse 2-slice probe products iff their allowance eta <= 0.05 theta_k (else exact tiles)
F_SLACK = 2.0 ** -18     # rounding slack of t_F = ||G||_F^2 - sum S^2 (binary32 sums, block orthogonality), x ||G||_F^2


def eps_star(N, r=R_PROBE, delta=DELTA / (MAX_RETRY + 1)):
    """Fixed threshold: P(Beta(r/2, (N - r)/2) <= eps*) <= (N eps*/2)^(r/2)/Gamma(r/2 + 1) = delta."""
    return 2.0 / N * (delta * math.gamma(r / 2 + 1)) ** (2.0 / r)


def miss_eps(c2, j):
    """Largest cos^2(v_1, range P Omega) compatible with a passing degree-j probe at c^2 = (mu/theta_k)^2 (THM-B4)."""
    if not 0.0 < c2 < 1.0 or j < 1:
        return 0.0 if c2 <= 0.0 and j >= 1 else math.inf
    phi = math.acosh(2.0 / c2 - 1.0)                    # log T_j(x) = j phi + log((1 + e^{-2 j phi})/2)
    log_t = j * phi + math.log1p(math.exp(-2 * j * phi)) - math.log(2.0)
    return c2 / (1.0 - c2) * math.exp(-2.0 * log_t)


def _coarse(E, left, Q):                                # hi*hi + hi*lo + lo*hi, 3 GEMMs, |err| <= 2^-16 |G||Q| + acc
    a, b = E.co[0 if left else 1]
    qh = rn_1_8_7(Q)
    E.gemm += 6.0 * E.m * E.n * Q.shape[1]
    return a @ qh + (a @ rn_1_8_7(Q - qh) + b @ qh)


def complement_probe(G, V, theta_k, theta_l, r=R_PROBE, q=Q_MAX, seed=None, sigma=None, delta=None, detail=None,
                     t_pass=None):
    """(mu, tau, Y, flops), theta in G's units; tau = max((theta_k + theta_l)/2, t_pass) is the observed-mu threshold.
    pass iff mu <= tau (verdicts F/K pass); fail: mu > tau observed; undecided: mu = inf.  Y = top-r Ritz vectors of
    the probe (rerun directions).  seed: None (fresh OS entropy, production), int or np.random.Generator (tests).
    sigma: the block's singular values (enables test F).  detail (dict, optional) receives verdict, degree j, eps,
    eps*, products, mode, mu_obs."""
    E = Engine(G, 3, False)
    V = np.asarray(V, f32)
    n, l = V.shape
    sc, d = float(E.sc), detail if detail is not None else {}
    tk, tl = float(theta_k) * sc, float(theta_l) * sc
    tau, fro2 = max(0.5 * (tk + tl), float(t_pass or 0.0) * sc), E.fro ** 2
    t_f = fro2 - float(np.sum((np.asarray(sigma, np.float64) * sc) ** 2)) if sigma is not None else math.inf
    if t_f + F_SLACK * fro2 <= tau * tau:               # (F) rigorous: no product needed
        d.update(verdict="pass-F", j=0, eps=0.0, products=0, mode="frobenius")
        return math.sqrt(max(t_f, 0.0)) / sc, tau / sc, np.zeros((n, 0), f32), 0.0
    N, eta1 = n - l, 2.0 ** -14 * E.fro                 # coarse allowance per sqrt(column)
    if eta1 * math.sqrt(r * (q + 1)) > ETA_COARSE * tk:  # coarse products too noisy for theta_k: exact tiles
        S = next((s for s in range(3, 7) if (s + 1) * 2.0 ** (1 - 9 * s) * 64 * E.fro * math.sqrt(r * (q + 1))
                  <= ETA_COARSE * tk), 6)
        E.fine, E.ns, eta1 = True, S, (S + 1) * 2.0 ** (1 - 9 * S) * 64 * E.fro
    mm = (lambda left, Q: E.mm(left, Q)[0]) if E.fine else (lambda left, Q: _coarse(E, left, Q))
    eps_s = eps_star(max(N, r + 1), r, delta or DELTA / (MAX_RETRY + 1))
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

    def perp(W, K, passes=2):                           # CGS2 against V and the Krylov basis, then binary32 QR
        for _ in range(passes):
            W = W - _mm32(V, _mm32(V.T, W))
            if K is not None:
                W = W - _mm32(K, _mm32(K.T, W))
        Q, R = np.linalg.qr(W.astype(f32))
        dg = np.abs(np.diag(R))                         # rank-deficient block (complement exhausted): normalised noise
        if passes == 2 and dg.min() <= 2.0 ** -10 * dg.max():   # is re-projected (K only grows: bound unchanged)
            return perp(Q, K, 1)
        return Q.astype(f32)

    Y = perp(rng.standard_normal((n, r)).astype(f32), None)
    K, Zs, verdict = Y, [], "undecided"
    for j in range(q + 1):
        Zs.append(mm(True, Y))                          # G Y_j; [Z_0 .. Z_j] = G K_j
        Z = np.concatenate(Zs, axis=1)
        ev, X = np.linalg.eigh(_mm32(Z.T, Z).astype(np.float64))   # squared Ritz values of G on K_j (ascending)
        mu, eta = math.sqrt(max(ev[-1], 0.0)), eta1 * math.sqrt(K.shape[1])
        c2 = ((mu + eta) / (tk - eta)) ** 2 if tk > eta else math.inf
        e = miss_eps(c2, j)
        if mu - eta > tau:
            verdict = "fail"
        elif mu + eta <= tau and (e <= eps_s or K.shape[1] >= N):
            verdict = "pass-K"
        elif t_f - float(np.sum(np.maximum(ev[:-1], 0.0))) + F_SLACK * fro2 <= tau * tau:
            verdict = "pass-F"                          # interlacing: lambda_1 <= tr B - sum_{i>=2} mu_i^2
        if verdict != "undecided" or j == q:
            break
        Y = perp(mm(False, Zs[-1]), K)                  # P G^T G Y_j, orthogonalised against K_j
        K = np.concatenate([K, Y], axis=1)
    Yr = (K @ X[:, ::-1][:, :r].astype(f32)).astype(f32)
    d.update(verdict=verdict, j=j, eps=e, eps_star=eps_s, products=2 * j + 1, mode="fine" if E.fine else "coarse",
             mu_obs=mu / sc)
    mu_r = math.inf if verdict == "undecided" else min(mu, tau) if verdict.startswith("pass") else mu
    return mu_r / sc, tau / sc, Yr, E.gemm


def probed_update(update_fn, cold_fn, G, U_prev, V_prev, k=None, seed=None, **kw):
    """Run update_fn; if it certifies, probe the complement; on fail/undecided rerun with the probe directions in the
    block (<= MAX_RETRY, fresh Omega per attempt), then cold_fn.  An uncertified stop with est <= EST_PROBE tol is
    probed as well and takes the same recovery (rerun, then cold).  info['probe_failed'] (est = inf) is kept for API
    compatibility; it stays False because every non-passing chain ends in the cold start.  info['probe'] = list of
    (mu, tau, passed), info['probe_detail'] = per-probe dicts; gemm_flops_187 includes every run and probe.
    seed=None: fresh OS entropy (production); an int makes update columns, probes and cold sketch reproducible."""
    k, tol = k or V_prev.shape[1], kw.get("tol", 1e-6)
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(MAX_RETRY + 2)]
    flops, log, det, V0 = 0.0, [], [], V_prev

    def probe(info, a):
        sig, dd = info["sigma"], {}
        t_max = sig[k - 1] - (sig[k - 1] - sig[-1]) * info["est"] / tol if info["certified"] else None
        mu, tau, Y, pf = complement_probe(G, info["V_block"], sig[k - 1], sig[-1], seed=rngs[a], sigma=sig,
                                          detail=dd, t_pass=t_max)
        log.append((mu, tau, mu <= tau))
        det.append(dd)
        return Y, pf

    for attempt in range(MAX_RETRY + 2):
        if attempt <= MAX_RETRY and V0 is not None:
            U, V, s, info = update_fn(G, U_prev, V0, k, seed=seed, **kw)
        else:
            U, V, s, info = cold_fn(G, k, seed=seed, **kw)
            attempt = MAX_RETRY + 1
        flops += info["gemm_flops_187"]
        if attempt > MAX_RETRY:
            break
        if not info["certified"] and log:               # a rerun after a failed probe that cannot certify -> cold
            V0 = None
            continue
        if not info["certified"] and info["est"] > EST_PROBE * tol:
            break
        Y, pf = probe(info, attempt)                    # certified, or uncertified with a small est (keep est honest)
        flops += pf
        if log[-1][2]:
            break                                       # pass; else (either branch) rerun with the probe directions
        Vb = np.asarray(info["V_block"], f32)
        V0 = np.concatenate([Vb[:, :Vb.shape[1] - Y.shape[1]], Y], axis=1)
    failed = bool(log) and not log[-1][2] and attempt <= MAX_RETRY       # the returned triplet did not pass its probe
    info.update(gemm_flops_187=flops, probe=log, probe_detail=det, probe_failed=failed,
                cold_restart=attempt > MAX_RETRY, certified=bool(info["certified"]) and not failed,
                est=float("inf") if failed else info["est"])
    return U, V, s, info


def update_subspace_probed(G_new, U_prev, V_prev, k=None, p=None, tol=1e-6, max_iter=B4.MAX_ITER, seed=None,
                           slices=None):
    """B4.update_subspace + certified complement probe (documented B4 warm entry point; B4.update_subspace alone can
    certify a wrong subspace when the new top direction is absent from the warm block)."""
    return probed_update(B4.update_subspace, B4.topk_subspace, G_new, U_prev, V_prev, k, seed=seed, p=p, tol=tol,
                         max_iter=max_iter, slices=slices)
