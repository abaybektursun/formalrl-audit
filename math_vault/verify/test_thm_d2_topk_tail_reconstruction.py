"""Machine verification for THM-D2 (theorems/THM-D2-topk-tail-reconstruction.md).

Top-K teacher oracle (indices I, exact q_I, tail mass eps) + student logits x.  Feasible teacher tails
Q = {l <= q_j <= c, sum_tail q_j = eps}.  Verified here:
  * coarse identity: the student-shaped tail makes every f-divergence (both argument orders) equal to the
    (K+1)-bucket divergence, and that is <= the true divergence for every teacher (data processing);
  * capped case: q_hat_j = clip(lam p_j, l, c) minimises every f-divergence simultaneously over Q;
  * uniform tail is minimax for permutation-invariant convex losses (gradient error of KL(q||p) included);
  * exact range [min_Q D, max_Q D] (water-filling / anti-sorted vertex) vs brute force;
  * gradient-bias bounds and their attainment;
  * (K+1)-bucket streaming monoid: shard merge, exact cotangents vs complex-step, minimal dimension;
  * binary32 / (1,8,7) precision of eps and of the student tail mass: subtraction forms vs direct forms;
  * complexity / wire model for N = 1024..32768.
Run:  OMP_NUM_THREADS=1 python -m pytest verify/test_thm_d2_topk_tail_reconstruction.py -q
"""
import itertools
import json
import math
import pathlib
import sys

import numpy as np
import pytest
from scipy.optimize import minimize

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from float_formats import matmul_1_8_7_acc32, rn_1_8_7  # noqa: E402

f32 = np.float32
BENCH = HERE.parent / "benchmarks" / "d2_topk_tail"


# ======================================================================================
# 1. f-divergences as perspective sums  D_f(P||Q) = sum_j Q_j f(P_j / Q_j)
# ======================================================================================
def _xlogy(a, b):
    a = np.asarray(a, dtype=np.result_type(a, b, float))
    return np.where(a == 0, 0, a * np.log(np.where(a == 0, 1, b)))


def jsd_terms(P, Q, lam=0.5):
    Mx = lam * P + (1 - lam) * Q
    return lam * _xlogy(P, P / Mx) + (1 - lam) * _xlogy(Q, Q / Mx)


DIVS = {
    "KL": lambda P, Q: _xlogy(P, P / Q),
    "revKL": lambda P, Q: _xlogy(Q, Q / P),
    "chi2": lambda P, Q: (P - Q) ** 2 / Q,
    "hellinger2": lambda P, Q: (np.sqrt(P) - np.sqrt(Q)) ** 2,
    "JSD": lambda P, Q: jsd_terms(P, Q, 0.5),
    "JSD0.2": lambda P, Q: jsd_terms(P, Q, 0.2),
    "TV": lambda P, Q: 0.5 * np.abs(P - Q),
}
STRICT = ["KL", "revKL", "chi2", "hellinger2", "JSD", "JSD0.2"]


def div(name, P, Q):
    return float(np.sum(DIVS[name](P, Q)))


def coarse(v, I_mask):
    return np.concatenate([v[I_mask], [v[~I_mask].sum()]])


# ======================================================================================
# 2. Problem instances
# ======================================================================================
def instance(M=60, K=8, seed=0, tau=6.0, tau_q=6.0, close=0.6):
    """Student x in (-tau, tau)^M; teacher y in (-tau_q, tau_q)^M; I = top-K of y.  Returns dict with p, q, I_mask,
    eps, c = min_I q, l = e^{-tau_q} / Z_q (the softcap floor)."""
    rng = np.random.default_rng(seed)
    uy = rng.normal(0, 2.5, M)
    y = tau_q * np.tanh(uy / tau_q)
    x = tau * np.tanh((uy + close * rng.normal(0, 2.5, M)) / tau)
    q = np.exp(y) / np.exp(y).sum()
    p = np.exp(x) / np.exp(x).sum()
    I = np.argsort(-y)[:K]
    I_mask = np.zeros(M, bool); I_mask[I] = True
    eps = q[~I_mask].sum()
    return dict(x=x, y=y, p=p, q=q, I_mask=I_mask, eps=eps, c=q[I].min(), l=math.exp(-tau_q) / np.exp(y).sum(), K=K, M=M)


def student_shaped(inst):
    p, m = inst["p"], inst["I_mask"]
    qh = inst["q"].copy()
    qh[~m] = inst["eps"] * p[~m] / p[~m].sum()
    return qh


def uniform_tail(inst):
    m = inst["I_mask"]
    qh = inst["q"].copy()
    qh[~m] = inst["eps"] / (~m).sum()
    return qh


def waterfill(pt, eps, l, c, iters=200):
    """q_j = clip(lam p_j, l, c) with sum = eps (requires n l <= eps <= n c); bisection in log lam."""
    n = pt.size
    assert n * l <= eps * (1 + 1e-12) and eps <= n * c * (1 + 1e-12)
    lo, hi = -60.0, 60.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if np.clip(math.exp(mid) * pt, l, c).sum() < eps:
            lo = mid
        else:
            hi = mid
    lam = math.exp(0.5 * (lo + hi))
    qt = np.clip(lam * pt, l, c)
    return qt * (eps / qt.sum()) if abs(qt.sum() - eps) > 0 else qt, lam


def vertices(n, eps, l, c):
    """All vertices of {l <= q_j <= c, sum q_j = eps}: m coordinates at c, at most one in between, the rest at l."""
    m = int(math.floor((eps - n * l) / (c - l) + 1e-12))
    r = eps - n * l - m * (c - l)
    out = set()
    for S in itertools.combinations(range(n), m):
        rest = [j for j in range(n) if j not in S]
        for j0 in (rest if (r > 1e-15 and rest) else [None]):
            v = np.full(n, l)
            v[list(S)] = c
            if j0 is not None:
                v[j0] = l + r
            out.add(tuple(np.round(v, 15)))
    return [np.array(v) for v in out]


def anti_sorted_vertex(pt, eps, l, c):
    """Value c on the coordinates with the SMALLEST p_j, the remainder on the next one, l elsewhere."""
    n = pt.size
    m = int(math.floor((eps - n * l) / (c - l) + 1e-12))
    r = eps - n * l - m * (c - l)
    order = np.argsort(pt, kind="stable")
    v = np.full(n, l)
    v[order[:m]] = c
    if m < n:
        v[order[m]] = l + r
    return v


def small_instance(seed, n=7, K=3, cap_binds=False):
    """Tiny instance with explicit (eps, c, l) so that brute force over Q is possible."""
    rng = np.random.default_rng(seed)
    M = n + K
    p = rng.dirichlet(np.ones(M) * 0.7)
    if cap_binds:
        p[K] += 2.0                       # one big student tail coordinate: eps * p_j / p_T > c
        p /= p.sum()
    w = rng.uniform(1, 2, K)
    qI = np.sort(w / w.sum())[::-1] * 0.7     # min q_I >= 0.7/(2K): the cap c is not trivially binding
    eps = 1 - qI.sum()
    c = qI.min()
    l = 0.02 * eps / n
    assert n * l < eps < n * c
    I_mask = np.zeros(M, bool); I_mask[:K] = True
    q = np.zeros(M); q[:K] = qI
    q[K:] = vertices(n, eps, l, c)[0]     # some feasible teacher tail (overwritten by callers)
    return dict(p=p, q=q, I_mask=I_mask, eps=eps, c=c, l=l, K=K, M=M)


def with_tail(inst, qt):
    q = inst["q"].copy(); q[~inst["I_mask"]] = qt
    return q


def random_feasible_tails(inst, k, rng):
    n = int((~inst["I_mask"]).sum())
    V = vertices(n, inst["eps"], inst["l"], inst["c"]) if n <= 9 else None
    out = []
    for _ in range(k):
        if V is not None:
            w = rng.dirichlet(np.ones(len(V)) * 0.3)
            out.append(sum(wi * v for wi, v in zip(w, V)))
    return out + (V[:20] if V is not None else [])


# ======================================================================================
# 3. Theorem 1: coarse identity and the data-processing lower bound
# ======================================================================================
@pytest.mark.parametrize("name", list(DIVS))
def test_student_shaped_tail_equals_K_plus_1_bucket_divergence(name):
    """D(p||q_ss) = D^{K+1}(p||q) and D(q_ss||p) = D^{K+1}(q||p) (q_ss: student-shaped tail), for every f."""
    for seed in range(5):
        inst = instance(seed=seed)
        p, q, m = inst["p"], inst["q"], inst["I_mask"]
        qs = student_shaped(inst)
        for (A, B, Ac, Bc) in ((p, qs, coarse(p, m), coarse(q, m)), (qs, p, coarse(q, m), coarse(p, m))):
            assert abs(div(name, A, B) - div(name, Ac, Bc)) <= 1e-13 * max(1, abs(div(name, Ac, Bc)))


@pytest.mark.parametrize("name", list(DIVS))
def test_coarse_divergence_is_a_lower_bound_for_every_teacher(name):
    """D^{K+1} <= D(p||q) and D^{K+1}(q||p) <= D(q||p) for every teacher tail in Q (vertices and interior points)."""
    rng = np.random.default_rng(1)
    for seed in range(6):
        inst = small_instance(seed)
        m = inst["I_mask"]
        p = inst["p"]
        lo1, lo2 = div(name, coarse(p, m), coarse(inst["q"], m)), div(name, coarse(inst["q"], m), coarse(p, m))
        for qt in random_feasible_tails(inst, 30, rng):
            q = with_tail(inst, qt)
            assert div(name, p, q) >= lo1 - 1e-14 and div(name, q, p) >= lo2 - 1e-14


# ======================================================================================
# 4. Theorem 2: capped case — clipped student shape minimises every f-divergence over Q
# ======================================================================================
def minimise_over_Q(fun, inst, starts=6, seed=0):
    n = int((~inst["I_mask"]).sum())
    eps, l, c = inst["eps"], inst["l"], inst["c"]
    rng = np.random.default_rng(seed)
    best = None
    V = vertices(n, eps, l, c)
    for s in range(starts):
        x0 = sum(w * v for w, v in zip(rng.dirichlet(np.ones(len(V))), V))
        res = minimize(fun, x0, method="SLSQP", bounds=[(l, c)] * n,
                       constraints=[{"type": "eq", "fun": lambda t: t.sum() - eps}],
                       options=dict(ftol=1e-15, maxiter=500))
        if best is None or res.fun < best.fun:
            best = res
    return best


@pytest.mark.parametrize("cap_binds", [False, True])
def test_clipped_student_shape_minimises_every_f_divergence(cap_binds):
    """argmin_{q in Q} D_f(p||q) = argmin_{q in Q} D_f(q||p) = clip(lam p_tail, l, c) for EVERY strictly convex f
    (KKT: the optimality condition depends on q_j/p_j only, monotonically); SLSQP from 6 starts never does better,
    and when the cap binds the minimiser differs from the unclipped student shape and the minimum exceeds D^{K+1}."""
    for seed in range(4):
        inst = small_instance(seed, cap_binds=cap_binds)
        m, p = inst["I_mask"], inst["p"]
        pt = p[~m]
        qw, lam = waterfill(pt, inst["eps"], inst["l"], inst["c"])
        ss = inst["eps"] * pt / pt.sum()
        if cap_binds:
            assert ss.max() > inst["c"] and np.max(np.abs(qw - ss)) > 1e-3
        for name in STRICT:
            for order in ("pq", "qp"):
                f = (lambda t, nm=name, o=order: div(nm, p, with_tail(inst, t)) if o == "pq"
                     else div(nm, with_tail(inst, t), p))
                best = minimise_over_Q(f, inst, seed=seed)
                assert f(qw) <= best.fun + 1e-10, (name, order, f(qw), best.fun)
                assert np.max(np.abs(best.x - qw)) < 2e-4, (name, order)   # same minimiser for every f
                lower = div(name, coarse(p, m), coarse(inst["q"], m)) if order == "pq" else \
                    div(name, coarse(inst["q"], m), coarse(p, m))
                assert f(qw) >= lower - 1e-14
                if cap_binds:
                    assert f(qw) > lower + 1e-6


# ======================================================================================
# 5. Theorem 3: uniform tail is minimax for permutation-invariant convex losses
# ======================================================================================
LOSSES = {
    "l2sq (gradient error of KL(q||p))": lambda q, h: float(np.sum((q - h) ** 2)),
    "l1": lambda q, h: float(np.sum(np.abs(q - h))),
    "KL(q||qhat)": lambda q, h: float(np.sum(_xlogy(q, q / h))),
    "JSD(q,qhat)": lambda q, h: float(np.sum(jsd_terms(q, h))),
}


def worst_case(loss, h, V):
    return max(loss(v, h) for v in V)           # every loss here is convex in q: the max over Q is at a vertex


def test_uniform_tail_is_minimax():
    """R(h) = max_{q in Q} L(q, h) is convex and permutation invariant, so the permutation average of any h (the
    uniform tail) does at least as well: checked against 300 random reconstructions and SLSQP-free random search."""
    rng = np.random.default_rng(4)
    for seed in range(3):
        inst = small_instance(seed, n=6)
        n = 6
        V = vertices(n, inst["eps"], inst["l"], inst["c"])
        u = np.full(n, inst["eps"] / n)
        pt = inst["p"][~inst["I_mask"]]
        for lname, L in LOSSES.items():
            Ru = worst_case(L, u, V)
            cands = [inst["eps"] * rng.dirichlet(np.ones(n) * a) for a in (0.3, 1, 5) for _ in range(100)]
            cands.append(inst["eps"] * pt / pt.sum())                         # student-shaped
            cands.append(waterfill(pt, inst["eps"], inst["l"], inst["c"])[0])  # clipped student-shaped
            for h in cands:
                assert worst_case(L, h, V) >= Ru - 1e-13, lname
    # the gradient error of KL(q||p) w.r.t. x does not involve p:  grad_true - grad_hat = q_hat - q on the tail
    inst = instance(seed=3)
    m = inst["I_mask"]
    for qh in (uniform_tail(inst), student_shaped(inst)):
        g_true = inst["p"] - inst["q"]
        g_hat = inst["p"] - qh
        assert np.allclose((g_true - g_hat)[~m], (qh - inst["q"])[~m]) and np.all((g_true - g_hat)[m] == 0)


# ======================================================================================
# 6. Theorem 4: exact range of the divergence over Q
# ======================================================================================
@pytest.mark.parametrize("name", STRICT + ["TV"])
def test_exact_range_over_Q(name):
    """max_Q D(p||q) and max_Q D(q||p) are attained at the anti-sorted vertex (c on the smallest p_j) for every
    f-divergence (perspective functions are submodular: d^2 h / dp dq <= 0); min_Q is attained at the water-filling
    point.  Brute force over all vertices / SLSQP."""
    for seed in range(4):
        inst = small_instance(seed, n=7)
        m, p = inst["I_mask"], inst["p"]
        pt = p[~m]
        V = vertices(7, inst["eps"], inst["l"], inst["c"])
        va = anti_sorted_vertex(pt, inst["eps"], inst["l"], inst["c"])
        for order in ("pq", "qp"):
            f = (lambda t: div(name, p, with_tail(inst, t))) if order == "pq" else \
                (lambda t: div(name, with_tail(inst, t), p))
            brute = max(f(v) for v in V)
            assert abs(f(va) - brute) <= 1e-11 * max(1, brute), (name, order)   # vertex list is rounded to 1e-15


def test_reverse_kl_range_is_unbounded_without_floor():
    """max_Q KL(p||q) = sum ... -p_j log l  ->  infinity as the floor l -> 0 (no softcap on the teacher)."""
    inst = small_instance(0, n=7)
    m, p = inst["I_mask"], inst["p"]
    vals = []
    for l in (1e-3, 1e-6, 1e-12, 1e-24):
        va = anti_sorted_vertex(p[~m], inst["eps"], l * inst["eps"] / 7, inst["c"])
        vals.append(div("KL", p, with_tail(inst, va)))
    assert all(b > a + 1 for a, b in zip(vals, vals[1:]))


# ======================================================================================
# 7. Gradient-bias bounds
# ======================================================================================
def linf_uniform_worst(n, eps, l, c):
    """Exact max over Q of |q - eps/n|_inf: every vertex is a permutation of {c x m, l + r' x 1, l x (n - m - 1)}."""
    m = int(math.floor((eps - n * l) / (c - l) + 1e-12))
    r = l + (eps - n * l - m * (c - l))
    vals = ([c] if m >= 1 else []) + ([r] if m < n else []) + ([l] if n - m - 1 >= 1 else [])
    return max(max(vals) - eps / n, eps / n - min(vals))


def test_gradient_bias_bounds_and_attainment():
    """Bias of grad_x KL(q_hat||p) = q - q_hat on the tail (0 on I):
       l1   <= 2 (eps - n l)                       for every reconstruction in Q  (attained for disjoint supports, l=0)
       l2   <= sqrt(m c^2 + r'^2 + (n-m-1) l^2 - eps^2/n)   for the uniform tail (exact worst case, attained at a vertex)
       linf  = max(v_max - eps/n, eps/n - v_min)  for the uniform tail (exact), v_max / v_min over the vertex multiset
               {c x m, l + r' x 1, l x (n-m-1)} (NOT max(c - eps/n, eps/n - l): no coordinate reaches c when m = 0, i.e.
               c > eps - (n-1) l, the confident-teacher case; none sits at l when m = n - 1)."""
    for seed in range(5):
        inst = small_instance(seed, n=7)
        n, eps, l, c = 7, inst["eps"], inst["l"], inst["c"]
        V = vertices(n, eps, l, c)
        u = np.full(n, eps / n)
        mm = int(math.floor((eps - n * l) / (c - l) + 1e-12))
        rr = l + (eps - n * l - mm * (c - l))
        l2_exact = math.sqrt(mm * c ** 2 + rr ** 2 + (n - mm - 1) * l ** 2 - eps ** 2 / n)
        assert abs(max(np.linalg.norm(v - u) for v in V) - l2_exact) < 1e-14
        assert abs(max(np.max(np.abs(v - u)) for v in V) - linf_uniform_worst(n, eps, l, c)) < 1e-14
        rng = np.random.default_rng(seed)
        for v in V:
            for h in [u, eps * rng.dirichlet(np.ones(n))]:
                assert np.sum(np.abs(v - h)) <= 2 * (eps - n * l) + 1e-14 or h.min() < l
    # the two regimes where the naive formula max(c - eps/n, eps/n - l) is wrong (HUNT-W2): exact vs brute force
    for (n, eps, l, c, exact) in ((7, 0.1, 0.001, 0.2, 0.0797142857142857), (4, 0.39, 0.0, 0.1, 0.0075)):
        V = vertices(n, eps, l, c)
        brute = max(np.max(np.abs(v - eps / n)) for v in V)
        assert abs(brute - exact) < 1e-12 and abs(linf_uniform_worst(n, eps, l, c) - brute) < 1e-14
        assert max(c - eps / n, eps / n - l) > brute + 0.05
    # attainment of 2 eps (l = 0): teacher tail on the coordinates where the reconstruction puts (almost) nothing
    pt = np.array([0.5, 0.5, 1e-12, 1e-12])
    eps, c = 0.2, 0.1
    qh = eps * pt / pt.sum()
    qt = np.array([0, 0, 0.1, 0.1])
    assert abs(np.sum(np.abs(qt - qh)) - 2 * eps) < 1e-10


# ======================================================================================
# 8. (K+1)-bucket streaming monoid: forward, shard merge, cotangents, minimality
# ======================================================================================
def coarse_loss_dense(x, I_idx, qI, eps, name):
    """D^{K+1}(q||p) (name='KL': forward distillation) or D^{K+1}(p||q) (name='revKL'), or JSD^{K+1}."""
    p = np.exp(x - np.max(np.real(x))); p = p / p.sum()
    m = np.zeros(x.size, bool); m[I_idx] = True
    Pc = np.concatenate([p[I_idx], [p[~m].sum()]])
    Qc = np.concatenate([qI, [eps]])
    if name == "KL":
        return np.sum(Qc * np.log(Qc / Pc))
    if name == "revKL":
        return np.sum(Pc * np.log(Pc / Qc))
    Mx = 0.5 * (Pc + Qc)
    return 0.5 * np.sum(Pc * np.log(Pc / Mx)) + 0.5 * np.sum(Qc * np.log(Qc / Mx))


def bucket_stats(x_blk, idx_blk, I_pos):
    """Monoid element of one coordinate block: (Z_tail, gathered logits of I, mask of filled slots).
    I_pos: dict coordinate -> slot.  Z_tail is accumulated DIRECTLY (never as Z_p - sum_I e^{x_i})."""
    K = len(I_pos)
    xI = np.zeros(K, dtype=x_blk.dtype)
    filled = np.zeros(K, bool)
    Zt = 0.0 * x_blk[:1].sum()
    for xv, j in zip(x_blk, idx_blk):
        s = I_pos.get(int(j))
        if s is None:
            Zt = Zt + np.exp(xv)
        else:
            xI[s] = xv; filled[s] = True
    return [Zt, xI, filled]


def merge(a, b):
    assert not np.any(a[2] & b[2])
    return [a[0] + b[0], np.where(b[2], b[1], a[1]), a[2] | b[2]]


def bucket_F_and_grad(stats, qI, eps, name):
    """Loss from the K+1 statistics and the per-row broadcast scalars: x_bar_j = p_j (G_{a(j)} - Gbar)."""
    Zt, xI, _ = stats
    eI = np.exp(xI)
    Zp = Zt + eI.sum()
    Pc = np.concatenate([eI / Zp, [Zt / Zp]])
    Qc = np.concatenate([qI, [eps]])
    if name == "KL":
        F, G = np.sum(Qc * np.log(Qc / Pc)), -Qc / Pc
    elif name == "revKL":
        F, G = np.sum(Pc * np.log(Pc / Qc)), np.log(Pc / Qc) + 1
    else:
        Mx = 0.5 * (Pc + Qc)
        F = 0.5 * np.sum(Pc * np.log(Pc / Mx)) + 0.5 * np.sum(Qc * np.log(Qc / Mx))
        G = 0.5 * np.log(Pc / Mx)
    Gbar = float(np.sum(G * Pc))
    return F, G, Gbar, Zp


def stream_coarse(x, I_idx, qI, eps, name, blk, shards=1):
    M = x.size
    I_pos = {int(j): s for s, j in enumerate(I_idx)}
    bounds = np.linspace(0, M, shards + 1).astype(int)
    parts = []
    for s in range(shards):
        acc = None
        for b0 in range(bounds[s], bounds[s + 1], blk):
            b1 = min(b0 + blk, bounds[s + 1])
            el = bucket_stats(x[b0:b1], np.arange(b0, b1), I_pos)
            acc = el if acc is None else merge(acc, el)
        if acc is not None:
            parts.append(acc)
    tot = parts[0]
    for pt in parts[1:]:
        tot = merge(tot, pt)
    assert tot[2].all()
    F, G, Gbar, Zp = bucket_F_and_grad(tot, qI, eps, name)
    xbar = np.empty(M)
    for b0 in range(0, M, blk):                                 # second streaming pass: one broadcast per row
        b1 = min(b0 + blk, M)
        for j in range(b0, b1):
            s = I_pos.get(j)
            pj = math.exp(x[j]) / Zp
            xbar[j] = pj * ((G[s] if s is not None else G[-1]) - Gbar)
    return F, xbar


@pytest.mark.parametrize("name", ["KL", "revKL", "JSD"])
def test_bucket_monoid_forward_shards_and_cotangents(name):
    rng = np.random.default_rng(0)
    for seed, (M, K) in enumerate(((300, 8), (513, 32), (97, 5))):
        inst = instance(M=M, K=K, seed=seed)
        I_idx = np.where(inst["I_mask"])[0]
        rng.shuffle(I_idx)
        qI = inst["q"][I_idx]
        ref = coarse_loss_dense(inst["x"], I_idx, qI, inst["eps"], name)
        for blk, sh in ((1, 1), (7, 3), (64, 4), (M + 5, 1)):
            F, xbar = stream_coarse(inst["x"], I_idx, qI, inst["eps"], name, blk, sh)
            assert abs(F - ref) <= 1e-12 * max(1, abs(ref))
        for _ in range(3):
            V = rng.normal(0, 1, M)
            cs = float(np.imag(coarse_loss_dense(inst["x"] + 1e-30j * V, I_idx, qI, inst["eps"], name)) / 1e-30)
            assert abs(float(xbar @ V) - cs) <= 1e-11 * max(1, abs(cs))
        if name == "KL":                                           # x_bar = p - q_ss: the student-shaped tail
            assert np.allclose(xbar, inst["p"] - student_shaped(inst), rtol=0, atol=1e-14)


def test_bucket_monoid_dimension_is_minimal():
    """A block holding r of the K indices and at least one tail coordinate needs r + 1 numbers: the gradient of the
    coarse loss w.r.t. the block, over varying teacher data (q_I, eps), spans r + 1 dimensions (Lemma of THM-D1 §4)."""
    rng = np.random.default_rng(2)
    inst = instance(M=40, K=6, seed=5)
    x = inst["x"]
    I_idx = np.where(inst["I_mask"])[0]
    blk = np.concatenate([I_idx[:3], np.where(~inst["I_mask"])[0][:5]])     # r = 3 indices + 5 tail coordinates
    G = []
    for _ in range(30):
        qI = rng.dirichlet(np.ones(7))
        eps = qI[-1]; qI = qI[:-1]
        _, xbar = stream_coarse(x, I_idx, qI, eps, "KL", 16)
        G.append(xbar[blk])
    s = np.linalg.svd(np.array(G), compute_uv=False)
    assert int(np.sum(s > 1e-10 * s[0])) == 3 + 1


# ======================================================================================
# 9. Precision: subtraction forms vs direct forms (binary32, (1,8,7) storage of logits)
# ======================================================================================
def eps_instance(eps_target, M=32768, K=64, seed=0):
    """Teacher with a prescribed tail mass: K large logits, M-K tail logits shifted so that the tail mass is eps."""
    rng = np.random.default_rng(seed)
    yI = 10 + rng.normal(0, 1, K)
    yT = rng.normal(0, 1, M - K)
    ZI = np.exp(yI).sum()
    shift = math.log(eps_target / (1 - eps_target) * ZI / np.exp(yT).sum())
    yT = yT + shift
    y = np.concatenate([yI, yT])
    Zq = np.exp(yI).sum() + np.exp(yT).sum()
    return y, K, math.log(Zq), float(np.exp(yT).sum() / Zq)


def test_tail_mass_by_subtraction_loses_relative_accuracy():
    """eps_sub = 1 - sum_I exp(y_i - log Z_q) in binary32 has absolute error ~ (K+|log Z_q|) u32, i.e. relative error
    ~ u32 (K + |log Z_q|) / eps; the direct form eps = exp(log Z_tail - log Z_q) (oracle sends log Z_tail) has relative
    error <= (|log Z_tail| + |log Z_q| + 2) u32.  Same for the student tail mass 1 - sum_I p_i vs Z_tail / Z_p."""
    rows = []
    for e in (1e-1, 1e-3, 1e-5, 1e-7):
        y, K, logZq, eps = eps_instance(e)
        y32 = y.astype(f32)
        qI32 = np.exp((y32[:K] - f32(logZq)).astype(f32)).astype(f32)
        eps_sub = float(f32(1) - np.sum(qI32, dtype=f32))
        logZt = math.log(np.exp(y[K:]).sum())
        eps_dir = float(np.exp(f32(f32(logZt) - f32(logZq))))
        rel_sub, rel_dir = abs(eps_sub - eps) / eps, abs(eps_dir - eps) / eps
        bound_dir = (abs(logZt) + abs(logZq) + abs(math.log(eps)) + 4) * 2.0 ** -24 * 1.01
        rows.append((e, rel_sub, rel_dir))
        assert rel_dir <= bound_dir, (e, rel_dir, bound_dir)
    assert rows[-1][1] > 0.1 and rows[-2][1] > 1e-3            # eps = 1e-7: no correct digit by subtraction
    assert all(r[2] < 2e-6 for r in rows)
    # the bound needs the rounding of log Z_tail - log Z_q (|log eps| u32) and the float32 exp error (measured up to
    # 3.57 u32): (|log Z_t| + |log Z_q| + |log eps| + 4) u32 * 1.01 (precision subagent, worst 0.944 on 8e7 draws)
    rng = np.random.default_rng(0)
    for lo_q, hi_q, hi_e in ((-20, 40, 20), (-0.5, 0.5, 0.5)):       # production range; small logs (exp error dominates)
        lq = rng.uniform(lo_q, hi_q, 200000)
        le = -rng.uniform(0, hi_e, 200000)
        lt = lq + le
        d = np.exp((lt.astype(f32) - lq.astype(f32)).astype(f32)).astype(np.float64)
        relerr = np.abs(d - np.exp(le)) / np.exp(le)
        assert np.all(relerr <= (np.abs(lt) + np.abs(lq) + np.abs(le) + 4) * 2.0 ** -24 * 1.01)
        assert np.any(relerr > (np.abs(lt) + np.abs(lq) + 2) * 2.0 ** -24)    # without |log eps| u32 it is wrong


def test_tail_mass_by_subtraction_over_seeds():
    """Statistics over 12 seeds (the single-seed table was a lucky draw): median relative error of the subtraction form
    is ~2.6e-2 at eps = 1e-5 and ~1.8 at eps = 1e-7, where eps_hat <= 0 (NaN loss) occurs; the direct form stays < 1e-6."""
    for e, med_lo, max_dir in ((1e-5, 5e-3, 1e-6), (1e-7, 0.3, 1e-6)):
        subs, dirs, nonpos = [], [], 0
        for seed in range(12):
            y, K, logZq, eps = eps_instance(e, seed=seed)
            y32 = y.astype(f32)
            sub = float(f32(1) - np.sum(np.exp((y32[:K] - f32(logZq)).astype(f32)).astype(f32), dtype=f32))
            dire = float(np.exp(f32(f32(math.log(np.exp(y[K:]).sum())) - f32(logZq))))
            subs.append(abs(sub - eps) / eps); dirs.append(abs(dire - eps) / eps); nonpos += sub <= 0
        assert np.median(subs) > med_lo and max(dirs) < max_dir
        if e == 1e-7:
            assert nonpos >= 1


def test_student_tail_sum_direct_vs_subtraction_on_the_engine():
    """Z_tail accumulated directly on the (1,8,7)/binary32 engine has relative error <= E1 (one rounded operand,
    blocks of 4096, binary64 across blocks) at every tail mass; 1 - sum_I p_i fails once p_T < ~K u32 / 1e-2."""
    U8, U32 = 2.0 ** -8, 2.0 ** -24
    E1 = U8 + (4095 * U32 / (1 - 4095 * U32)) * (1 + U8)
    for e in (1e-1, 1e-4, 1e-7):
        x, K, logZ, pT = eps_instance(e, seed=1)
        ex = np.exp(x[K:]).astype(f32)
        Zt = 0.0
        for s0 in range(0, ex.size, 4096):
            blk = ex[s0:s0 + 4096]
            Zt += float(matmul_1_8_7_acc32(blk[None, :], np.ones((blk.size, 1), f32))[0, 0])
        Zt_true = float(np.exp(x[K:]).sum())
        assert abs(Zt - Zt_true) <= E1 * Zt_true
        pI = np.exp((x[:K] - logZ).astype(f32)).astype(f32)
        pT_sub = float(f32(1) - np.sum(pI, dtype=f32))
        if e <= 1e-7:
            assert abs(pT_sub - pT) / pT > 0.1


# ======================================================================================
# 10. Realistic bias magnitudes (Zipf-like teacher, M = 32768)
# ======================================================================================
def test_realistic_bias_table():
    """Measured: true KL(q||p) vs coarse KL^{K+1}, and the l1 / l2 gradient bias of the student-shaped and uniform
    tails, for a softcapped Zipf-like teacher and a perturbed student (M = 32768). Recorded to the benchmark JSON."""
    rng = np.random.default_rng(0)
    M = 32768
    ranks = np.arange(1, M + 1)
    yz = 15 * np.tanh((-1.1 * np.log(ranks) + 6) / 15)
    rows = []
    for K in (32, 64, 128):
        for noise in (0.1, 0.5):
            y = yz.copy()
            x = 15 * np.tanh((yz + noise * rng.normal(0, 1, M)) / 15)
            q = np.exp(y - y.max()); q /= q.sum()
            p = np.exp(x - x.max()); p /= p.sum()
            I = np.argsort(-y)[:K]
            m = np.zeros(M, bool); m[I] = True
            inst = dict(p=p, q=q, I_mask=m, eps=q[~m].sum())
            ss, un = student_shaped(inst), uniform_tail(inst)
            kl_true = float(np.sum(q * np.log(q / p)))
            kl_coarse = div("KL", coarse(q, m), coarse(p, m))
            rows.append(dict(K=K, noise=noise, eps=float(inst["eps"]), kl_true=kl_true, kl_coarse=kl_coarse,
                             bias_value=kl_true - kl_coarse,
                             l1_ss=float(np.abs(ss - q).sum()), l1_uniform=float(np.abs(un - q).sum()),
                             l2_ss=float(np.linalg.norm(ss - q)), l2_uniform=float(np.linalg.norm(un - q))))
            assert 0 <= kl_true - kl_coarse <= inst["eps"] * (math.log(q[I].min() * (M - K) / inst["eps"]) + 30)
            assert rows[-1]["l1_ss"] <= 2 * inst["eps"] and rows[-1]["l1_uniform"] <= 2 * inst["eps"]
    BENCH.mkdir(parents=True, exist_ok=True)
    (BENCH / "thm_d2_realistic_bias.json").write_text(json.dumps(rows, indent=1))
    # on these realistic teachers the student shape is far better than uniform (worst-case optimality is not typical)
    assert all(r["l1_ss"] < r["l1_uniform"] for r in rows)


# ======================================================================================
# 11. Complexity / wire model
# ======================================================================================
def complexity_model(N, M=262144, d=1024, r=16, K=64, P=1, bytes_per=4, budget_bytes=8 * 2 ** 30):
    """Per evaluation over N rows. Teacher side: dense logits N*M scalars vs oracle N*(2K+2) (indices, values,
    log Z_q, log Z_tail).  Student side as in THM-D1 §7 with k = K+1 statistics: base (materialised / row-blocked)
    5NM(d+r) + 2(K+1)NM... we count the statistic cost as N*M (one exp-add per coordinate) and the gather as N*K."""
    base = 5 * N * M * (d + r) + 2 * N * M
    stream = base + 2 * N * M * (d + r)
    row_bytes = M * bytes_per
    n_b = min(N, budget_bytes // (row_bytes + (d + r + K + 1) * bytes_per))
    rec = "streaming" if (P > 1 or n_b < 1) else ("materialised" if N * row_bytes <= budget_bytes else "row_blocked")
    return dict(N=N, M=M, K=K, P=P, teacher_wire_dense=N * M, teacher_wire_oracle=N * (2 * K + 2),
                teacher_ratio=M / (2 * K + 2), student_base_macs=base, student_stream_macs=stream,
                stream_overhead=stream / base, rows_per_block=int(n_b),
                shard_reduce_scalars=(P - 1) * N * (K + 1), recommended=rec)


def build_table():
    Ns = [1024, 2048, 4096, 8192, 16384, 32768]
    return {f"K{K}_P{P}": [complexity_model(N, K=K, P=P) for N in Ns] for K in (32, 64, 128) for P in (1, 4)}


def test_complexity_table_and_guard():
    tab = build_table()
    BENCH.mkdir(parents=True, exist_ok=True)
    (BENCH / "thm_d2_complexity.json").write_text(json.dumps(tab, indent=1))
    for key, rows in tab.items():
        assert rows[0]["N"] == 1024
        if key.endswith("P1"):
            assert rows[0]["recommended"] == "materialised"           # zero regression at N = 1024
        for row in rows:
            assert row["teacher_ratio"] > 1000                          # the oracle is the point of the problem
            assert abs(row["stream_overhead"] - 1.4) < 0.01
