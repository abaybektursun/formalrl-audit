#!/usr/bin/env python3
"""BREAK H13: 'in the engine a quintic chain designed for kappa = 1e3 still drives ||X_T X_T^T - I||_2 below 0.05
for m x n Gaussian-like inputs with kappa up to 1e3, m in {32..256}, n = 8m, T <= 6'.
The chain is not pinned down by the statement, so every natural design is attacked:
 design family : greedy Remez quintic chain from rho0 = 1e-3, T = 6, with relative safety margins eta
                 (eta = 0: textbook chain; two-sided / top-only margins 2^-7, 2^-6, 2^-5), final scale centred;
 evaluation    : form B (B = c1 I + c3 A + c5 A^2, X+ = B X; 1 rectangular product) and form H (Horner on X).
Findings:
 (a) eta = 0: the chain is unstable at the upper endpoint (p'(1) ~ 13 for the early stages): engine noise pushes
     sigma_max above 1 and the iteration DIVERGES on a plain Gaussian (both forms).
 (b) form B fails on plain Gaussian / +-1 inputs for EVERY margin (0.2 .. 0.9): c3*A + c5*rn(A)^2 uses inconsistent
     operands and rn(B) cannot resolve the interior minimum p(x_2)/x_2 ~ 0.005 of the first stages.
 (c) form H with margins survives dense inputs, but a block-diagonal sparse matrix (32 blocks of size 1 x 8,
     kappa = 4.3) makes every margin design fail in both forms (inf or ~0.7), and so does diag(logspace(0,-3)) (kappa=1e3).
 In exact arithmetic all of these inputs give <= 0.036.   Exit 0 == statement broken."""

import os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, "/workspace/claude-work/verify")
from float_formats import rn_1_8_7, matmul_1_8_7_acc32

def remez_odd(rho, d, iters=60, ngrid=20001):
    """best odd polynomial of degree d (coefficients of x, x^3, ..) approximating 1 on [rho,1] -> (c, E, alternant)."""
    q = (d - 1) // 2; powers = np.arange(1, d + 1, 2)
    if rho > 0.999:   # converged regime: recentred Newton-Schulz polynomial (E < 1e-6)
        ns = {1: [1.5, -0.5], 2: [1.875, -1.25, 0.375], 3: [2.1875, -2.1875, 1.3125, -0.3125]}[q]
        mid = 0.5 * (1 + rho); c = np.array([ns[j] / mid ** (2 * j + 1) for j in range(q + 1)])
        xs = np.linspace(rho, 1, 2001); pv = (xs[:, None] ** powers[None, :]) @ c
        cen = 0.5 * (pv.max() + pv.min()); c = c / cen; pv = pv / cen
        return c, float(np.max(np.abs(pv - 1))), np.linspace(rho, 1, q + 2)
    k = np.arange(q + 2)
    ref = np.exp(np.log(rho) * (1 - 0.5 * (1 - np.cos(np.pi * k / (q + 1)))))
    grid = np.unique(np.concatenate([np.exp(np.linspace(np.log(rho), 0.0, ngrid)), np.linspace(rho, 1.0, ngrid)]))
    for it in range(iters):
        M = np.zeros((q + 2, q + 2)); M[:, :q + 1] = ref[:, None] ** powers[None, :]; M[:, q + 1] = (-1.0) ** k
        sol = np.linalg.solve(M, np.ones(q + 2)); c, h = sol[:q + 1], sol[q + 1]
        err = (grid[:, None] ** powers[None, :]) @ c - 1.0
        runs = np.split(np.arange(len(grid)), np.nonzero(np.diff(np.sign(err)) != 0)[0] + 1)
        cand = np.array([r[np.argmax(np.abs(err[r]))] for r in runs if len(r)])
        if len(cand) < q + 2: break
        best = max(((np.min(np.abs(err[cand[s:s + q + 2]])), s) for s in range(len(cand) - q - 1)))[1]
        sel = cand[best:best + q + 2]; newref = grid[sel].copy()
        e = lambda x: (np.asarray(x)[..., None] ** powers) @ c - 1.0
        for j in range(q + 2):
            if rho < newref[j] < 1.0:
                lo = grid[max(sel[j] - 1, 0)]; hi = grid[min(sel[j] + 1, len(grid) - 1)]
                for _ in range(60):
                    m1 = lo + (hi - lo) * 0.381966; m2 = lo + (hi - lo) * 0.618034
                    if abs(e(m1)) < abs(e(m2)): lo = m1
                    else: hi = m2
                newref[j] = 0.5 * (lo + hi)
        done = np.max(np.abs(newref - ref)) < 1e-15; ref = newref
        if done: break
    return c, abs(h), ref

def stage_engine(X, c, form):
    """X+ = c1 X + c3 A X + c5 A^2 X, A = X X^T, every matmul in the (1,8,7)/binary32 engine.
    form 'B': B = c1 I + c3 A + c5 mm(A,A);  X+ = mm(B, X)                 (1 rectangular product / stage)
    form 'H': Y = mm(A, X); X+ = c1 X + c3 Y + c5 mm(A, Y)  (c1 X never rounded; 2 rectangular products / stage)"""
    X = np.asarray(X, dtype=np.float32); c = [np.float32(v) for v in c]
    A = matmul_1_8_7_acc32(X, X.T)
    if form == "B":
        B = c[0] * np.eye(A.shape[0], dtype=np.float32) + c[1] * A; Ak = A
        for cj in c[2:]:
            Ak = matmul_1_8_7_acc32(Ak, A); B = B + cj * Ak
        return matmul_1_8_7_acc32(B.astype(np.float32), X)
    out = c[0] * X; Y = X
    for cj in c[1:]:
        Y = matmul_1_8_7_acc32(A, Y); out = out + cj * Y
    return out.astype(np.float32)

def stage_exact(X, c):
    A = X @ X.T; out = c[0] * X; Y = X
    for cj in c[1:]:
        Y = A @ Y; out = out + cj * Y
    return out

def orth(rng, n, k):
    return np.linalg.qr(rng.standard_normal((n, k)))[0] if k else np.zeros((n, 0))

def spec_matrix(rng, m, n, s):
    return (orth(rng, m, m) * np.asarray(s)) @ orth(rng, n, m).T

def chain_margin(rho0, T, eta_top, eta_low, d=5):
    """greedy Remez chain with relative safety margins: stage output assumed in [min p (1-eta_low), max p (1+eta_top)],
    each stage normalised so the certified upper end is exactly 1.  eta = 0 gives the textbook greedy chain."""
    out = []; rho = rho0
    for t in range(T):
        c, E, ref = remez_odd(rho, d)
        out.append(c / ((1 + E) * (1 + eta_top)))
        rho = (1 - E) * (1 - eta_low) / ((1 + E) * (1 + eta_top))
    return out, rho

ROWS = np.array([
    [0.35355339059327373, 0.35355339059327373, 0.35355339059327373, 0.35355339059327373, 0.35355339059327373, 0.35355339059327373, 0.35355339059327373, 0.35355339059327373],
    [-0.038952159139277596, -0.2290484848105455, -0.2942099028771258, -0.11894003700546457, 0.5957496816921622, -0.22140046520063345, -0.1792352760917963, 0.639641547460205],
    [-0.03770668063366399, 0.5219179760058258, -0.689843660509382, 0.2532779306326427, 0.18594768404179968, 0.3427778408815488, 0.0518076513357601, 0.1757831772174784],
    [-0.8815683049598113, -0.056976132952395356, -0.12288621474285262, -0.0863627990930452, -0.19383410006380283, 0.3551854761863003, 0.02560445809260093, 0.0644566773479237],
    [0.06450589056246632, -0.056680464715561416, -0.03625566684868726, 0.11863536969839616, 0.06434825534726331, -0.5975397342538211, 0.2787931496365593, -0.44669258045003596],
    [0.01162478049629339, -0.048870496948806255, -0.4297756574119285, -0.3995708926320398, -0.38043261644076865, 0.3985337479729393, -0.18421422695512416, -0.053095115542711194],
    [0.9266356178420806, -0.10734861663972821, 0.07284961307103735, -0.13358914796161495, 0.06468413654257822, 0.08422784275373092, -0.2137616300904258, 0.1401798215899256],
    [-0.07823507960085832, -0.06402315186520831, 0.20234457368113307, 0.1523128320644398, 0.10264967120938467, -0.1375180350282911, -0.9261041301869264, -0.13086622690650485],
    [-0.20455775631696066, 0.031050109400670423, 0.1893544738253641, -0.7063092194127005, -0.04221726340002565, -0.0025060012076953833, 0.38830249128914257, -0.4963865937432247],
    [-0.02124602286262857, -0.014149451798184425, -0.14680454023301426, -0.08239669018742192, -0.14351433590436619, -0.005213610764969149, 0.009073435243024529, 0.05980756465604655],
    [0.6336391805745066, -0.1978071883949048, -0.24503043928871046, 0.15082895577622923, -0.2276349482628471, 0.04769153388159485, 0.232518201329415, 0.5870914798737884],
    [-0.32849131830095146, 0.37187755202412676, -0.06016823084167838, 0.17639668028088928, -0.16389369502819973, 0.3199277204862285, -0.19896174022972488, 0.28555573038809096],
    [0.38565400563728486, -0.3294739267821494, 0.23567943429187252, -0.2251454982244674, 0.37429861474299897, 0.24759091922386298, -0.19094869773537262, 0.04440886712181567],
    [0.07293254363267852, -0.3391880949917574, 0.48719558554772585, -0.017965175708467437, 0.21573144214236356, 0.3416167325372868, -0.2737922716685719, -0.32136164341269613],
    [-0.4154444721289077, 0.26630844719971347, -0.06807985230466657, 0.35822429747692897, 0.33887758943410495, -0.0102354372444962, 0.5523433508937271, 0.13257705261451505],
    [-0.3947333961868552, 0.430840389007299, -0.20357702503766376, 0.2956769179093983, -0.28700532337077617, 0.4778903254527398, 0.0004993321507295712, -0.024771546203029536],
    [-0.09803655426886912, 0.43419205935030775, -0.004552954050768405, 0.3589983253857094, -0.6462944403145974, 0.028945607046899073, -0.03684774559643635, 0.0950084106082398],
    [0.24852508678109456, -0.269679968700922, 0.6246048432821429, 0.28510154399104537, 0.09459916052610032, 0.012266150064592137, 0.08089103272490647, -0.23162759400562022],
    [-0.11789936172740093, -0.14029252015662713, -0.229751542579307, 0.35696270574066646, -0.13876857827933484, 0.2102712251895017, 0.4692564977271637, 0.3404194758696154],
    [0.5508933339361588, -0.05416131194853877, 0.19651817765613191, -0.24954522499873955, -0.393183794011858, 0.1233771905999636, 0.12177940145527442, -0.08922438715994262],
    [0.2146748348517014, -0.1982245273321404, -0.4358282367453518, -0.38989823823090186, -0.0010109643251158683, 0.17675938963332066, 0.38935460271793604, 0.15298268403829923],
    [-0.1733317060502395, -0.25162424823242047, -0.6101816775838486, -0.06263965764099697, 0.5077251052425995, -0.0507705066683157, 0.2288476875635017, 0.1794673443159514],
    [0.23102765839000888, 0.33475891744912767, 0.3928008751516352, 0.008247506646194218, -0.5852198432016189, 0.31859924068584455, 0.0951407778118398, 0.08530130399425345],
    [0.11625606858234412, -0.13160102792905193, -0.4677213048344156, -0.16061994963299076, 0.45550357805549874, 0.03137085711969895, 0.08678020044567575, -0.008830177944458208],
    [0.3518047813428386, -0.2428788733741743, 0.13268070447082095, -0.10434563497951375, 0.3515398556074696, -0.27507100906324544, 0.6289358018280768, 0.22431724536665887],
    [0.3822177271358776, 0.1990361000602011, -0.3176286967427148, 0.11523881904289253, 0.1930372922232755, 0.23866478305241012, 0.03860507352219281, 0.375973220831729],
    [-0.14511042500801866, -0.00470173373963606, 0.27625037791585794, -0.13555893316921303, -0.35827382010371817, 0.6508222745365401, 0.20352492254002408, -0.3774447506838531],
    [0.3857680117553542, 0.050038921684678474, -0.09007154450175218, -0.1372177858717473, 0.12902788382383804, 0.522874074472003, -0.07279204827148077, 0.16569921308767274],
    [0.2367021296211733, 0.23961495856274537, -0.2323973522007996, -0.2886001301739942, -0.09459273901430286, -0.3093436520631416, -0.5290516634908448, 0.12162363259624173],
    [0.20358239326558758, 0.05347958433720764, -0.1651935276099438, -0.5201899012177564, 0.015072380020784131, 0.019727915953141325, -0.2837304837107304, 0.27079556986223047],
    [0.20143054514535308, 0.06017658902840972, 0.3164440705993393, -0.11465585852141756, 0.13941668328500018, -0.004586838583364669, 0.03714441912259807, 0.6205512588644029],
    [0.24327821401300367, -0.4010853455473265, -0.09973045225460628, 0.2791766322752068, -0.4310240788164403, -0.2952604678902158, -0.267048738255658, -0.07589528397041558]
])

def run_chain(X0, chain, rhoT, form):
    X = X0 / np.linalg.norm(X0, 2)
    X = X if form == "exact" else X.astype(np.float32)
    for c in chain:
        X = stage_exact(X, c) if form == "exact" else stage_engine(X, c, form)
        if not np.all(np.isfinite(X)): return np.inf
    Xf = np.asarray(X, dtype=np.float64) * 2 / (1 + rhoT)
    return np.linalg.norm(Xf @ Xf.T - np.eye(X.shape[0]), 2)

designs = {"eta=0 (textbook)": chain_margin(1e-3, 6, 0.0, 0.0)}
for e in (7, 6, 5):
    designs[f"two-sided 2^-{e}"] = chain_margin(1e-3, 6, 2.0 ** -e, 2.0 ** -e)
    designs[f"top-only 2^-{e}"] = chain_margin(1e-3, 6, 2.0 ** -e, 0.0)
rng = np.random.default_rng(64)
m, n = 64, 512
inputs = {
    "Gaussian 64x512 (kappa~2)": rng.standard_normal((m, n)),
    "random +-1 signs 64x512": np.sign(rng.standard_normal((m, n))),
    "logspaced kappa=1e3, random vectors": spec_matrix(rng, m, n, np.logspace(0, -3, m)),
    "planted near interior min x2 (kappa=1e3)": spec_matrix(rng, m, n, np.r_[1.0, 0.8208 * np.ones(m // 2 - 1), 1e-3 * np.ones(m - m // 2)]),
    "sparse diag [D 0], D=logspace(0,-3) 32x256": np.hstack([np.diag(np.logspace(0, -3, 32)), np.zeros((32, 224))]),
}
Gb = np.zeros((32, 256))
for r in range(32): Gb[r, 8 * r:8 * r + 8] = ROWS[r]
inputs["sparse block-diagonal 32 x (1x8) 32x256"] = Gb
res = {}
print("||X_T X_T^T - I||_2 :  exact arithmetic | engine form B | engine form H        (claim: < 0.05)")
for iname, G in inputs.items():
    s = np.linalg.svd(G, compute_uv=False)
    print(f"\n{iname}   kappa = {s[0]/s[-1]:.3g}")
    for dname, (ch, rhoT) in designs.items():
        ex = run_chain(G, ch, rhoT, "exact"); eB = run_chain(G, ch, rhoT, "B"); eH = run_chain(G, ch, rhoT, "H")
        res[(iname, dname)] = (ex, eB, eH)
        f = lambda v: "   inf  " if not np.isfinite(v) else (f"{v:8.1e}" if v > 99 else f"{v:8.4f}")
        print(f"    {dname:18s} {f(ex)} | {f(eB)} {'FAIL' if not eB < 0.05 else 'ok  '} | {f(eH)} {'FAIL' if not eH < 0.05 else 'ok'}")
g = "Gaussian 64x512 (kappa~2)"; b = "sparse block-diagonal 32 x (1x8) 32x256"
margin_designs = [d for d in designs if d != "eta=0 (textbook)"]
checks = [not res[(g, "eta=0 (textbook)")][1] < 0.05 and not res[(g, "eta=0 (textbook)")][2] < 0.05,        # (a)
          all(not res[(g, d)][1] < 0.05 for d in margin_designs),                                            # (b)
          all((not res[(b, d)][1] < 0.05) and (not res[(b, d)][2] < 0.05) for d in margin_designs),          # (c)
          all(res[(b, d)][0] < 0.05 for d in margin_designs)]                                                # exact arithmetic is fine
print("\nasserted: (a) textbook chain fails on Gaussian in both forms; (b) form B fails on Gaussian for all margins;")
print("          (c) block-sparse input fails for all margins in both forms; exact arithmetic passes ->", checks)
ok = all(checks)
print("H13 BROKEN" if ok else "H13 counterexamples did not reproduce")
sys.exit(0 if ok else 1)
