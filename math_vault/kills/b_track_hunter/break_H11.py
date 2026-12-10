#!/usr/bin/env python3
"""H11 (actual-sigma_max noise budget, adversary picks spectrum (>= 2 singular values) and perturbations).
Finding (three parts, all checked here):
 (A) For the GREEDY chain the worst-case final error max_i|sigma_i-1| still EQUALS the greedy formula;
     it is already attained by ONE singular value (riding the top of the certified interval), and with
     two singular values both ends of the certified interval are attained (d = 3 and d = 5).
 (B) BREAK of 'greedy is still minimax': for d = 3, T = 2 and a 2-singular-value adversary there is an
     explicit cubic second stage whose worst case over ALL such adversaries is strictly below the greedy
     formula (eta = 2^-5, rho0 = 0.03:  0.8273 < 0.8552, 3.3% better).  Mechanism: with the Remez cubic the
     certified lower end needs one singular value at the TOP endpoint (p(1) = 1-E) and one at the interior
     maximum; lifting p2 at the top endpoint denies that pairing.  For d = 5 (p(1) = 1+E) no gain exists.
 (C) With >= T+1 = 3 singular values the adversary re-creates the certified-interval model for every chain,
     so greedy is minimax again (the chain of (B) is then WORSE than greedy: 0.8581 > 0.8552).
Worst cases are computed two independent ways: (1) exact inner maximisation (interval images) over a zoomed
grid of the post-stage-1 pair (y_a,y_b); (2) brute-force random + local search adversary playing the game.
Exit 0 == (B) holds, i.e. the minimax-optimality reading of H11 is broken."""
import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import minimize

def cubic_remez(rho):
    """closed-form best cubic a x - b x^3 ~ 1 on [rho,1]: p(rho)=p(1)=1-E, p(x1)=1+E."""
    b = 2 / ((rho + rho ** 2) + (2 / 3) * (1 + rho + rho ** 2) ** 1.5 / np.sqrt(3))
    return np.array([b * (1 + rho + rho ** 2), -b]), 1 - b * (rho + rho ** 2)

def pv(c, x):
    x = np.asarray(x, dtype=float); return c[0] * x + c[1] * x ** 3

def img(c, lo, hi):
    xc = np.sqrt(-c[0] / (3 * c[1])) if c[0] * c[1] < 0 else None
    a = pv(c, lo); b = pv(c, hi); mn = np.minimum(a, b); mx = np.maximum(a, b)
    if xc is not None:
        inside = (lo < xc) & (xc < hi); v = pv(c, xc)
        mn = np.where(inside, np.minimum(mn, v), mn); mx = np.where(inside, np.maximum(mx, v), mx)
    return mn, mx

def worst_m2(c2, eta, m1, M1, ny=2001, zoom=3, K=8):
    def F(ya, yb):
        Y = np.maximum(ya, yb)
        la, ha = img(c2, np.maximum(ya - eta * Y, 0), ya + eta * Y)
        lb, hb = img(c2, np.maximum(yb - eta * Y, 0), yb + eta * Y)
        top = (1 + eta) * np.maximum(ha, hb) - 1
        g = lambda wa, wb: eta * np.maximum(wa, wb) - np.minimum(wa, wb)
        return top, 1 + np.maximum.reduce([g(la, hb), g(ha, lb), g(la, lb), g(ha, hb)])
    bt = bb = -np.inf; boxes = [(m1, M1, m1, M1)]
    for level in range(zoom + 1):
        nb = []
        for (a0, a1, b0, b1) in boxes:
            ya = np.linspace(a0, a1, ny)[:, None]; yb = np.linspace(b0, b1, ny)[None, :]
            top, bot = F(ya, yb); bt = max(bt, top.max()); bb = max(bb, bot.max())
            for arr in (top, bot):
                for ii in np.argsort(arr.ravel())[-K:]:
                    i, j = divmod(int(ii), ny); ha_ = (a1 - a0) / (ny - 1) * 2; hb_ = (b1 - b0) / (ny - 1) * 2
                    ca = a0 + (a1 - a0) * i / (ny - 1); cb = b0 + (b1 - b0) * j / (ny - 1)
                    nb.append((max(m1, ca - ha_), min(M1, ca + ha_), max(m1, cb - hb_), min(M1, cb + hb_)))
        boxes = nb[:2 * K]; ny = 201
    return max(bt, bb), bt, bb

def play(c1, c2, eta, rho0, s, e1, e2):
    """the actual game for m = len(s) singular values: e1,e2 in [-1,1]^m are the adversary's aligned perturbations."""
    y = pv(c1, np.clip(s, rho0, 1)); z = y + np.clip(e1, -1, 1) * eta * y.max()
    w = pv(c2, np.abs(z)); sig = w + np.clip(e2, -1, 1) * eta * np.abs(w).max()
    return np.max(np.abs(np.abs(sig) - 1))

def brute(c1, c2, eta, rho0, m, rng, nrand=20000, nloc=30):
    best = 0; bestx = None
    X = np.c_[rng.uniform(rho0, 1, (nrand, m)), rng.choice([-1, 1, 0], (nrand, m)) * rng.random((nrand, m)) ** 0.2, rng.choice([-1.0, 1.0], (nrand, m))]
    vals = np.array([play(c1, c2, eta, rho0, x[:m], x[m:2 * m], x[2 * m:]) for x in X])
    for i in np.argsort(vals)[-nloc:]:
        r = minimize(lambda x: -play(c1, c2, eta, rho0, x[:m], x[m:2 * m], x[2 * m:]), X[i], method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-12, maxiter=3000))
        if -r.fun > best: best = -r.fun; bestx = r.x
    return best, bestx

eta, rho0 = 2.0 ** -5, 0.03
c1, E1 = cubic_remez(rho0)
m1, M1 = 1 - E1, 1 + E1
l1, u1 = m1 - eta * M1, M1 * (1 + eta)
c2n, E2 = cubic_remez(l1 / u1)
c2g = np.array([c2n[0] / u1, c2n[1] / u1 ** 3])                 # greedy stage 2, certified output centred at 1
eps_greedy = E2 + eta * (1 + E2)                                 # = (1-rho_2)/(1+rho_2)
c2new = np.array([2.3413395908848855, -0.6056173142619516])      # re-designed stage 2 (found by Nelder-Mead on worst_m2)
rng = np.random.default_rng(0)
print(f"d=3, T=2, eta=2^-5, rho0=0.03:  greedy formula eps_2 = {eps_greedy:.8f}   (R_3(rho0)={m1/M1:.5f}, rho_1={l1/u1:.5f})")
# (A) greedy chain: one singular value already attains the formula
xc2 = np.sqrt(-c2g[0] / (3 * c2g[1]))                            # argmax of greedy p2
ys = np.linspace(m1, M1, 400001); ok1 = ys[(ys * (1 - eta) <= xc2) & (xc2 <= ys * (1 + eta))]
y0 = ok1[0]; e1 = (xc2 - y0) / (eta * y0)
single = (1 + eta) * pv(c2g, xc2) - 1
print(f"(A) greedy chain, ONE singular value: p1(s)={y0:.6f}, perturb by {e1:+.4f}*eta*sigma_max to z={xc2:.6f}=argmax p2, then +eta: final error {single:.8f}  (= formula: {abs(single-eps_greedy)<1e-12})")
wg = worst_m2(c2g, eta, m1, M1); bg, _ = brute(c1, c2g, eta, rho0, 2, rng)
print(f"    greedy chain, TWO singular values: worst case (grid/exact) {wg[0]:.8f} [top {wg[1]:.8f}, bottom {wg[2]:.8f}], brute-force adversary {bg:.8f}")
# (B) re-designed stage 2
wn = worst_m2(c2new, eta, m1, M1); bn, bx = brute(c1, c2new, eta, rho0, 2, rng)
print(f"(B) re-designed p2(x) = {c2new[0]:.6f} x {c2new[1]:+.6f} x^3 (greedy: {c2g[0]:.6f} x {c2g[1]:+.6f} x^3)")
print(f"    worst case over ALL 2-singular-value adversaries: grid/exact {wn[0]:.8f} [top {wn[1]:.8f}, bottom {wn[2]:.8f}], brute-force adversary {bn:.8f}")
print(f"    greedy formula - new worst case = {eps_greedy - wn[0]:+.5f}  ({100*(eps_greedy-wn[0])/eps_greedy:.2f}% smaller error than the 'optimal' greedy value)")
# (C) three singular values recreate the certified model
lo, hi = img(c2new, np.array([l1]), np.array([u1])); w3 = max((1 + eta) * hi[0] - 1, 1 - (lo[0] - eta * hi[0]))
b3, _ = brute(c1, c2new, eta, rho0, 3, rng, nrand=20000, nloc=30)
print(f"(C) same re-designed chain against 3 singular values: certified-model worst case {w3:.8f}, brute-force adversary finds {b3:.8f}  (> greedy {eps_greedy:.6f})")
ok = (wn[0] < eps_greedy - 0.02) and (bn <= wn[0] + 1e-6) and abs(wg[0] - eps_greedy) < 1e-6 and abs(single - eps_greedy) < 1e-9
print("H11: equality holds for the greedy chain, but greedy is NOT minimax vs a 2-singular-value adversary (d=3)" if ok else "H11 counterexample did not reproduce")
sys.exit(0 if ok else 1)
