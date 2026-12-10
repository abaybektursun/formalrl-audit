"""D3 rank reference (coord-4, d3-theorist): mixed-Hessian rank certificates for shard protocols.

Model (notes/coord-4/d3_lower_bounds.md): logits x, y in R^M, p = softmax(x), q = softmax(y). Coordinates are split
into shards; shard s holds u_s = (x_i, y_i)_{i in I_s}. For two shards s != t:

  * pointwise mixed Hessian   H_st(u)            = d^2 L / du_s du_t                (2n_s x 2n_t)
  * stacked (Nerode) matrix   S_s(u_s; w_1..w_J) = [H_st(u_s, w_1) | ... | H_st(u_s, w_J)]

Rank lemma (notes, Thm A): a one-round protocol with C^1 messages of k reals and a C^2 decoder forces
rank H_st <= k AND rank S_s <= k (all columns lie in range DA_s(u_s)^T). An R-round protocol with message sizes
m_1..m_R and C^1 cotangent maps forces rank H_st <= m_1 + ... + m_R (Thm C).

Everything is computed in mpmath at mp.dps = 60 with exact forward-mode (dual numbers) applied to closed-form
gradients; the closed-form gradients are checked against forward-mode differentiation of the loss VALUE. A rank r is
certified when sigma_r / sigma_1 > 1e-40 and sigma_{r+1} / sigma_r < 1e-20 (gap > 1e20), or r = full.

Run:  python verify/d3_rank_ref.py            (about 1 minute; prints tables, exits nonzero on a failed assertion)
"""
import sys
import time

import mpmath as mp

mp.mp.dps = 60
REL_TOL_RANK = mp.mpf('1e-40')  # sigma_r / sigma_1 above this counts as nonzero
GAP = mp.mpf('1e20')            # required ratio sigma_r / sigma_{r+1}


# ---------------------------------------------------------------- forward-mode dual numbers (nestable)
class Dual:
    __slots__ = ('v', 'd')

    def __init__(self, v, d=0):
        self.v, self.d = v, d

    def __add__(self, o):
        return Dual(self.v + o.v, self.d + o.d) if isinstance(o, Dual) else Dual(self.v + o, self.d)

    __radd__ = __add__

    def __neg__(self):
        return Dual(-self.v, -self.d)

    def __sub__(self, o):
        return Dual(self.v - o.v, self.d - o.d) if isinstance(o, Dual) else Dual(self.v - o, self.d)

    def __rsub__(self, o):
        return Dual(o - self.v, -self.d)

    def __mul__(self, o):
        if isinstance(o, Dual):
            return Dual(self.v * o.v, self.d * o.v + self.v * o.d)
        return Dual(self.v * o, self.d * o)

    __rmul__ = __mul__

    def __truediv__(self, o):
        if isinstance(o, Dual):
            return Dual(self.v / o.v, (self.d * o.v - self.v * o.d) / (o.v * o.v))
        return Dual(self.v / o, self.d / o)

    def __rtruediv__(self, o):
        return Dual(o / self.v, -o * self.d / (self.v * self.v))

    def __pow__(self, c):  # real constant exponent
        return Dual(self.v ** c, c * self.v ** (c - 1) * self.d)


def exp(a):
    if isinstance(a, Dual):
        e = exp(a.v)
        return Dual(e, e * a.d)
    return mp.exp(a)


def log(a):
    if isinstance(a, Dual):
        return Dual(log(a.v), a.d / a.v)
    return mp.log(a)


def sqrt(a):
    if isinstance(a, Dual):
        r = sqrt(a.v)
        return Dual(r, a.d / (2 * r))
    return mp.sqrt(a)


def val(a):
    while isinstance(a, Dual):
        a = a.v
    return a


def der(a):
    return a.d if isinstance(a, Dual) else mp.mpf(0)


def fsum(xs):
    s = xs[0]
    for t in xs[1:]:
        s = s + t
    return s


def softmax(x):
    e = [exp(xi) for xi in x]
    Z = fsum(e)
    return [ei / Z for ei in e]


# ---------------------------------------------------------------- losses: value(p,q) and partials (Lp, Lq)
def fdiv(f):
    """f-divergence D_f = sum q f(p/q): value and partials."""
    def value(p, q):
        return fsum([qi * f(pi / qi) for pi, qi in zip(p, q)])

    def partials(p, q):
        r = [pi / qi for pi, qi in zip(p, q)]
        fp = [_fp(f, ri) for ri in r]
        return fp, [f(ri) - ri * fpi for ri, fpi in zip(r, fp)]
    return value, partials


def _fp(f, t):
    """f'(t) by forward mode; t may itself be a Dual of the outer differentiation (nesting is exact here because
    f only combines its argument with constants)."""
    return f(Dual(t, 1)).d


def make_renyi(alpha):
    a = mp.mpf(alpha)

    def value(p, q):
        rho = fsum([pi ** a * qi ** (1 - a) for pi, qi in zip(p, q)])
        return log(rho) / (a - 1)

    def partials(p, q):
        rho = fsum([pi ** a * qi ** (1 - a) for pi, qi in zip(p, q)])
        Lp = [a * pi ** (a - 1) * qi ** (1 - a) / (rho * (a - 1)) for pi, qi in zip(p, q)]
        Lq = [(1 - a) * pi ** a * qi ** (-a) / (rho * (a - 1)) for pi, qi in zip(p, q)]
        return Lp, Lq
    return value, partials


def make_geomjs(aa):
    a = mp.mpf(aa)

    def value(p, q):
        C = fsum([pi ** (1 - a) * qi ** a for pi, qi in zip(p, q)])
        J = fsum([pi * log(pi / qi) + qi * log(qi / pi) for pi, qi in zip(p, q)])
        return a * (1 - a) * J + log(C)

    def partials(p, q):
        C = fsum([pi ** (1 - a) * qi ** a for pi, qi in zip(p, q)])
        Lp = [a * (1 - a) * (log(pi / qi) + 1 - qi / pi) + (1 - a) * pi ** (-a) * qi ** a / C for pi, qi in zip(p, q)]
        Lq = [a * (1 - a) * (log(qi / pi) + 1 - pi / qi) + a * pi ** (1 - a) * qi ** (a - 1) / C for pi, qi in zip(p, q)]
        return Lp, Lq
    return value, partials


def make_entkl(kappa):
    k = mp.mpf(kappa)

    def parts(p, q):
        H = -fsum([pi * log(pi) for pi in p])
        KL = fsum([pi * log(pi / qi) for pi, qi in zip(p, q)])
        return H, KL

    def value(p, q):
        H, KL = parts(p, q)
        return exp(-k * H) * KL

    def partials(p, q):
        H, KL = parts(p, q)
        w = exp(-k * H)
        Lp = [w * (-k * (-log(pi) - 1) * KL + log(pi / qi) + 1) for pi, qi in zip(p, q)]
        Lq = [w * (-pi / qi) for pi, qi in zip(p, q)]
        return Lp, Lq
    return value, partials


def grad_from_partials(partials, x, y):
    """Exact chain rule through softmax: xbar_j = p_j (Lp_j - sum_i p_i Lp_i), same for y."""
    p, q = softmax(x), softmax(y)
    Lp, Lq = partials(p, q)
    mp_ = fsum([pi * a for pi, a in zip(p, Lp)])
    mq_ = fsum([qi * b for qi, b in zip(q, Lq)])
    return [pi * (a - mp_) for pi, a in zip(p, Lp)], [qi * (b - mq_) for qi, b in zip(q, Lq)]


LAM = mp.mpf('0.3')
EPS_TV = mp.mpf('0.05')


def f_jsd(t, lam=LAM):
    m = lam * t + (1 - lam)
    return lam * t * log(t / m) - (1 - lam) * log(m)


LOSSES = {
    # name: (value, partials, expected minimal one-round k or None if not one-round, family)
    'KL':            (*fdiv(lambda t: t * log(t)), 3),
    'revKL':         (*fdiv(lambda t: -log(t)), 3),
    'Jeffreys':      (*fdiv(lambda t: (t - 1) * log(t)), 4),
    'chi2':          (*fdiv(lambda t: (t - 1) * (t - 1)), 3),
    'Hellinger2':    (*fdiv(lambda t: (sqrt(t) - 1) * (sqrt(t) - 1)), 3),
    'Tsallis_0.7':   (*fdiv(lambda t: (t ** mp.mpf('0.7') - 1) / (mp.mpf('0.7') - 1)), 3),
    'Renyi_0.7':     (*make_renyi('0.7'), 3),
    'tlog2t':        (*fdiv(lambda t: t * log(t) * log(t)), 4),
    't2logt-3sqrt':  (*fdiv(lambda t: t * t * log(t) - 3 * sqrt(t)), 5),
    'geomJS_0.3':    (*make_geomjs('0.3'), 5),
    'entKL_0.7':     (*make_entkl('0.7'), 4),
    'JSD_0.3':       (*fdiv(f_jsd), None),
    'JSD_0.5':       (*fdiv(lambda t: f_jsd(t, mp.mpf('0.5'))), None),
    'triangular':    (*fdiv(lambda t: (t - 1) * (t - 1) / (t + 1)), None),
    'TV_smooth':     (*fdiv(lambda t: (sqrt((t - 1) * (t - 1) + EPS_TV * EPS_TV) - EPS_TV) / 2), None),
}


def loss_value(name, x, y):
    value = LOSSES[name][0]
    return value(softmax(x), softmax(y))


def loss_grad(name, x, y):
    return grad_from_partials(LOSSES[name][1], x, y)


# ---------------------------------------------------------------- mixed Hessian blocks
def mixed_hessian(gradf, x, y, I_s, I_t):
    """H[a, b] = d/d(u_t)_b of (grad L)_(u_s)_a with u = (x_I, y_I); exact forward mode on the closed-form gradient."""
    cols = []
    for which in ('x', 'y'):
        for j in I_t:
            xd = [Dual(v, 0) for v in x]
            yd = [Dual(v, 0) for v in y]
            (xd if which == 'x' else yd)[j] = Dual(x[j] if which == 'x' else y[j], 1)
            gx, gy = gradf(xd, yd)
            cols.append([der(gx[i]) for i in I_s] + [der(gy[i]) for i in I_s])
    # cols[b][a] -> H[a][b]
    return mp.matrix([[cols[b][a] for b in range(len(cols))] for a in range(len(cols[0]))])


def singular_values(A):
    m, n = A.rows, A.cols
    if n > m:  # QR of A^T, singular values of R
        Q, R = mp.qr(A.T)
        R = R[:m, :m]
        A = R
    sv = mp.svd_r(A, compute_uv=False)
    return sorted([sv[i] for i in range(sv.rows)], reverse=True)


def certified_rank(A):
    """Returns (rank, sigma_r/sigma_1, sigma_{r+1}/sigma_r or None if full, certified flag)."""
    sv = singular_values(A)
    s1 = sv[0]
    if s1 == 0:
        return 0, None, None, True
    r = sum(1 for s in sv if s > REL_TOL_RANK * s1)
    lead = sv[r - 1] / s1
    if r == len(sv):
        return r, lead, None, True
    gap = sv[r] / sv[r - 1]
    return r, lead, gap, gap < 1 / GAP


# ---------------------------------------------------------------- random instances
def instance(n_s, n_t, n_rest=0, spread=2.0, shift=0):
    import random
    M = n_s + n_t + n_rest
    x = [mp.mpf(random.uniform(-spread, spread)) for _ in range(M)]
    y = [mp.mpf(random.uniform(-spread, spread)) for _ in range(M)]
    for j in range(n_s, n_s + n_t):
        y[j] += shift
    I_s = list(range(n_s))
    I_t = list(range(n_s, n_s + n_t))
    return x, y, I_s, I_t


def stacked(name, n_s, n_t, J, seed):
    import random
    random.seed(seed)
    gradf = lambda xx, yy: loss_grad(name, xx, yy)
    x, y, I_s, I_t = instance(n_s, n_t)
    blocks = []
    for j in range(J):
        # fresh shard-t data with a wide range of shifts so that s = log(Zp/Zq) sweeps an interval
        sh = mp.mpf(-3) + 6 * mp.mpf(j) / max(J - 1, 1)
        for i in I_t:
            x[i] = mp.mpf(random.uniform(-1.5, 1.5))
            y[i] = mp.mpf(random.uniform(-1.5, 1.5)) + sh
        blocks.append(mixed_hessian(gradf, x, y, I_s, I_t))
    S = mp.matrix(2 * n_s, 2 * n_t * J)
    for j, B in enumerate(blocks):
        for a in range(B.rows):
            for b in range(B.cols):
                S[a, j * 2 * n_t + b] = B[a, b]
    return S, blocks


def fmt(v):
    return 'full' if v is None else mp.nstr(v, 3)


# ---------------------------------------------------------------- checks
FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print('  FAIL:', msg)


def check_gradients():
    """Closed-form gradients vs forward-mode on the loss value, 60-digit arithmetic."""
    import random
    random.seed(1)
    x = [mp.mpf(random.uniform(-2, 2)) for _ in range(7)]
    y = [mp.mpf(random.uniform(-2, 2)) for _ in range(7)]
    worst = mp.mpf(0)
    for name in LOSSES:
        gx, gy = loss_grad(name, x, y)
        for which, g in (('x', gx), ('y', gy)):
            for j in range(len(x)):
                xd = [Dual(v, 0) for v in x]
                yd = [Dual(v, 0) for v in y]
                (xd if which == 'x' else yd)[j] = Dual(x[j] if which == 'x' else y[j], 1)
                fd = der(loss_value(name, xd, yd))
                worst = max(worst, abs(fd - g[j]))
    print(f'[grad] closed-form gradient vs forward-mode of the value, 15 losses: max |diff| = {mp.nstr(worst, 3)}')
    check(worst < mp.mpf('1e-50'), 'gradient formulas')


def check_symmetry():
    import random
    random.seed(2)
    x = [mp.mpf(random.uniform(-2, 2)) for _ in range(6)]
    y = [mp.mpf(random.uniform(-2, 2)) for _ in range(6)]
    worst = mp.mpf(0)
    for name in ('JSD_0.3', 'entKL_0.7', 'geomJS_0.3', 'TV_smooth'):
        g = lambda xx, yy: loss_grad(name, xx, yy)
        H1 = mixed_hessian(g, x, y, [0, 1, 2], [3, 4, 5])
        H2 = mixed_hessian(g, x, y, [3, 4, 5], [0, 1, 2])
        worst = max(worst, mp.mnorm(H1 - H2.T, mp.inf))
    print(f'[sym]  H_st = H_ts^T (4 losses): max |diff| = {mp.nstr(worst, 3)}')
    check(worst < mp.mpf('1e-50'), 'Hessian symmetry')


def pointwise_table(sizes=(2, 4, 8, 12)):
    """Pointwise mixed-Hessian rank between two shards of n coordinates each (plus 2 outside coordinates)."""
    print('\n[pointwise] rank of H_st (two shards of n coords each, 2 outside coords); certified gap in ()')
    print(f'  {"loss":14s} ' + ' '.join(f'n={n:<14d}' for n in sizes))
    out = {}
    for name in LOSSES:
        row = []
        for n in sizes:
            import random
            random.seed(100 + n)
            x = [mp.mpf(random.uniform(-2, 2)) for _ in range(2 * n + 2)]
            y = [mp.mpf(random.uniform(-2, 2)) for _ in range(2 * n + 2)]
            H = mixed_hessian(lambda xx, yy: loss_grad(name, xx, yy), x, y, list(range(n)), list(range(n, 2 * n)))
            r, lead, gap, ok = certified_rank(H)
            check(ok, f'pointwise gap {name} n={n}')
            row.append((r, gap))
        out[name] = row
        print(f'  {name:14s} ' + ' '.join(f'{r:2d} ({fmt(g):>9s})  ' for r, g in row))
    return out


def stacked_table(sizes_one=(2, 4, 8), sizes_two=(2, 4, 6, 8, 10), n_t=4):
    print(f'\n[stacked] rank of S_s = [H_st(u_s, w_1) | ... | H_st(u_s, w_J)], shard t of {n_t} coords re-drawn J times')
    print('  entries: rank (sigma_{r+1}/sigma_r, or sigma_min/sigma_1 when full)')
    out = {}
    for name, (_, _, kexp) in LOSSES.items():
        row = []
        sizes = sizes_one if kexp else sizes_two
        for n in sizes:
            J = n + 2  # each block adds <= 2 new directions (notes, Prop. 2), so J >= n - 1 is needed for full rank
            S, _ = stacked(name, n, n_t, J, seed=1000 + n)
            r, lead, gap, ok = certified_rank(S)
            check(ok, f'stacked gap {name} n_s={n}')
            row.append((r, lead, gap))
        out[name] = row
        exp_s = f'= {kexp}' if kexp else '= 2 n_s (grows)'
        print(f'  {name:14s} ' + ' '.join(f'n_s={n:2d}: {r:2d} ({fmt(g if g is not None else ld):>8s})'
                                           for (r, ld, g), n in zip(row, sizes)) + f'  {exp_s}')
        for (r, ld, g), n in zip(row, sizes):
            if kexp is not None:
                check(r == min(kexp, 2 * n), f'stacked rank {name} n_s={n}: {r} != {min(kexp, 2 * n)}')
            else:
                check(r == 2 * n, f'stacked rank {name} n_s={n}: {r} != {2 * n}')
    return out


def softcap_invariance():
    """Rank of the mixed Hessian w.r.t. pre-softcap logits equals the rank w.r.t. logits (diagonal Jacobians)."""
    import random
    random.seed(7)
    tau = mp.mpf(5)
    n = 5
    u = [mp.mpf(random.uniform(-6, 6)) for _ in range(2 * n + 2)]
    v = [mp.mpf(random.uniform(-6, 6)) for _ in range(2 * n + 2)]
    cap = lambda a: [tau * (exp(2 * ai / tau) - 1) / (exp(2 * ai / tau) + 1) for ai in a]  # tau tanh(a/tau)
    res = []
    for name in ('KL', 'JSD_0.3'):
        def g_pre(uu, vv, name=name):
            x, y = cap(uu), cap(vv)
            gx, gy = loss_grad(name, x, y)
            cx = [1 - (xi / tau) * (xi / tau) for xi in x]
            cy = [1 - (yi / tau) * (yi / tau) for yi in y]
            return [a * b for a, b in zip(gx, cx)], [a * b for a, b in zip(gy, cy)]
        Hu = mixed_hessian(g_pre, u, v, list(range(n)), list(range(n, 2 * n)))
        x, y = [val(t) for t in cap(u)], [val(t) for t in cap(v)]
        Hz = mixed_hessian(lambda xx, yy: loss_grad(name, xx, yy), x, y, list(range(n)), list(range(n, 2 * n)))
        cs = [1 - (x[i] / tau) ** 2 for i in range(n)] + [1 - (y[i] / tau) ** 2 for i in range(n)]
        ct = [1 - (x[i] / tau) ** 2 for i in range(n, 2 * n)] + [1 - (y[i] / tau) ** 2 for i in range(n, 2 * n)]
        D = mp.matrix([[cs[a] * Hz[a, b] * ct[b] for b in range(2 * n)] for a in range(2 * n)])
        err = mp.mnorm(Hu - D, mp.inf)
        res.append((name, certified_rank(Hu)[0], certified_rank(Hz)[0], err))
        check(err < mp.mpf('1e-50'), f'softcap chain rule {name}')
    print('\n[softcap] H^u_st = C_s H^z_st C_t:  ' + ', '.join(f'{n}: rank {a} = {b}, err {mp.nstr(e, 2)}' for n, a, b, e in res))


def coordinate_function_rank():
    """Rank of the 4 per-coordinate row functions of the factorisation H_st = U_s^T V_t for f-divergences:
    r1 = (e^sig, 0), r2 = (0, 1), r3 = (-g'', g''-g'), r4 = (g''-g', 2g'-g-g''), g = f o exp (notes, Prop. 2)."""
    print('\n[coord-fn] rank of {r1..r4} sampled at 12 values of sigma in [-3, 3] (pointwise-rank formula min(.,4))')
    fams = ['KL', 'revKL', 'chi2', 'Hellinger2', 'Tsallis_0.7', 'Jeffreys', 'tlog2t', 't2logt-3sqrt',
            'JSD_0.3', 'triangular', 'TV_smooth']
    fmap = {'KL': lambda t: t * log(t), 'revKL': lambda t: -log(t), 'chi2': lambda t: (t - 1) * (t - 1),
            'Hellinger2': lambda t: (sqrt(t) - 1) * (sqrt(t) - 1),
            'Tsallis_0.7': lambda t: (t ** mp.mpf('0.7') - 1) / (mp.mpf('0.7') - 1),
            'Jeffreys': lambda t: (t - 1) * log(t), 'tlog2t': lambda t: t * log(t) * log(t),
            't2logt-3sqrt': lambda t: t * t * log(t) - 3 * sqrt(t), 'JSD_0.3': f_jsd,
            'triangular': lambda t: (t - 1) * (t - 1) / (t + 1),
            'TV_smooth': lambda t: (sqrt((t - 1) * (t - 1) + EPS_TV * EPS_TV) - EPS_TV) / 2}
    out = {}
    for name in fams:
        f = fmap[name]
        g = lambda s: f(exp(s))
        rows = []
        for k in range(12):
            s = mp.mpf(-3) + 6 * mp.mpf(k) / 11
            d0 = g(Dual(Dual(s, 1), 1))  # second-order forward mode
            g0, g1, g2 = d0.v.v, d0.v.d, d0.d.d
            rows.append([mp.exp(s), 0, -g2, g2 - g1])
            rows.append([0, 1, g2 - g1, 2 * g1 - g0 - g2])
        r, lead, gap, ok = certified_rank(mp.matrix(rows))
        out[name] = r
        check(ok, f'coordinate-function gap {name}')
        print(f'  {name:14s} rank {r}  (gap {fmt(gap)})')
    return out


def one_round_hessian_det():
    """Symbolic: det of the Hessian of the decoder F for the one-round table (pointwise rank = k when nonzero)."""
    import sympy as sp
    S1, S2, S3, S4, S5, a, k = sp.symbols('S1 S2 S3 S4 S5 a kappa', positive=True)
    al = sp.Rational(7, 10)
    Fs = {
        'KL': (S3 / S1 - sp.log(S1) + sp.log(S2), [S1, S2, S3]),
        'revKL': (S3 / S2 - sp.log(S2) + sp.log(S1), [S1, S2, S3]),
        'Jeffreys': (S3 / S1 - S4 / S2, [S1, S2, S3, S4]),
        'Renyi_a': ((sp.log(S3) - a * sp.log(S1) + (a - 1) * sp.log(S2)) / (a - 1), [S1, S2, S3]),
        'Tsallis_a': ((S3 * S1 ** (-a) * S2 ** (a - 1) - 1) / (a - 1), [S1, S2, S3]),
        'geomJS_a': (a * (1 - a) * (S4 / S1 - S5 / S2) - (1 - a) * sp.log(S1) - a * sp.log(S2) + sp.log(S3),
                     [S1, S2, S3, S4, S5]),
        'entKL': (sp.exp(-k * (sp.log(S1) - S3 / S1)) * ((S3 - S4) / S1 - sp.log(S1) + sp.log(S2)),
                  [S1, S2, S3, S4]),
    }
    print('\n[sympy] det Hess F (decoder of the one-round table); nonzero => pointwise rank k at generic points')
    res = {}
    for name, (F, v) in Fs.items():
        H = sp.hessian(F, v)
        d = sp.factor(sp.simplify(H.det()))
        res[name] = d
        nz = d != 0
        check(nz, f'det Hess F {name} vanishes identically')
        print(f'  {name:10s} k={len(v)}  det = {sp.sstr(d)[:110]}')
    # the K = 5 f-divergence t^2 log t - 3 sqrt t: its decoder Hessian must be singular (pointwise rank <= 4 < 5)
    return res


def jsd_two_round_protocol():
    """Universal two-round protocol for every f-divergence: round 1 (Zp, Zq); round 2 (A_p, A_q) with
    A_p = sum p f'(r), A_q = sum q (f(r) - r f'(r)); then D_f = A_p + A_q and xbar_j = p_j (f'(r_j) - A_p),
    ybar_j = q_j (f(r_j) - r_j f'(r_j) - A_q) locally.  Checked against the dense value/gradient, 3 shards."""
    import random
    random.seed(11)
    M, P = 13, 3
    x = [mp.mpf(random.uniform(-3, 3)) for _ in range(M)]
    y = [mp.mpf(random.uniform(-3, 3)) for _ in range(M)]
    shards = [list(range(0, 4)), list(range(4, 9)), list(range(9, 13))]
    worst = mp.mpf(0)
    for name, f in (('JSD_0.3', f_jsd), ('triangular', lambda t: (t - 1) ** 2 / (t + 1)),
                    ('TV_smooth', lambda t: (sqrt((t - 1) ** 2 + EPS_TV ** 2) - EPS_TV) / 2)):
        # round 1: per-shard (Zp_s, Zq_s), all-reduce
        Zp = fsum([fsum([mp.exp(x[i]) for i in sh]) for sh in shards])
        Zq = fsum([fsum([mp.exp(y[i]) for i in sh]) for sh in shards])
        # round 2: per-shard (A_p, A_q) partial sums, all-reduce
        Ap, Aq = mp.mpf(0), mp.mpf(0)
        loc = {}
        for sh in shards:
            for i in sh:
                pi, qi = mp.exp(x[i]) / Zp, mp.exp(y[i]) / Zq
                r = pi / qi
                fp = _fp(f, r)
                loc[i] = (pi, qi, fp, f(r) - r * fp)
                Ap += pi * fp
                Aq += qi * (f(r) - r * fp)
        D = Ap + Aq
        gx = [loc[i][0] * (loc[i][2] - Ap) for i in range(M)]
        gy = [loc[i][1] * (loc[i][3] - Aq) for i in range(M)]
        Dd = loss_value(name, x, y)
        ex, ey = loss_grad(name, x, y)
        worst = max(worst, abs(D - Dd), max(abs(a - b) for a, b in zip(gx, ex)),
                    max(abs(a - b) for a, b in zip(gy, ey)))
    print(f'\n[2-round] universal f-divergence protocol (2 + 2 scalars) vs dense, 3 shards: max err {mp.nstr(worst, 3)}')
    check(worst < mp.mpf('1e-50'), 'two-round protocol')


def round_sum_bound_jsd():
    """Thm C on the standard JSD protocol: restricted to the fiber {Zp_t, Zq_t fixed} the rank of H_st drops to 2 = m_2."""
    import random
    random.seed(5)
    n = 6
    x = [mp.mpf(random.uniform(-2, 2)) for _ in range(2 * n + 1)]
    y = [mp.mpf(random.uniform(-2, 2)) for _ in range(2 * n + 1)]
    I_s, I_t = list(range(n)), list(range(n, 2 * n))
    H = mixed_hessian(lambda xx, yy: loss_grad('JSD_0.3', xx, yy), x, y, I_s, I_t)
    # tangent space of the fiber of shard t's round-1 message (Zp_t, Zq_t): kernel of the 2 x 2n_t Jacobian
    Jt = mp.matrix(2, 2 * n)
    for b, i in enumerate(I_t):
        Jt[0, b] = mp.exp(x[i])
        Jt[1, n + b] = mp.exp(y[i])
    # orthonormal basis of ker Jt via QR of Jt^T
    Q, R = mp.qr(Jt.T, mode='full')
    K = Q[:, 2:]
    r_full = certified_rank(H)
    r_fib = certified_rank(H * K)
    print(f'\n[rounds] JSD, n=6: rank H_st = {r_full[0]} (gap {fmt(r_full[2])}); restricted to the round-1 fiber: '
          f'{r_fib[0]} (gap {fmt(r_fib[2])})  => m1 + m2 >= 4, m2 >= 2 once round 1 is (Zp, Zq)')
    check(r_full[0] == 4 and r_fib[0] == 2, 'JSD round-sum ranks')


def ce_and_mean_penalty():
    """Softcapped CE (target c) and coordinate-mean penalty phi(mean z): pointwise/stacked ranks."""
    import random
    random.seed(3)
    n, c = 5, 1  # target owned by shard s
    x = [mp.mpf(random.uniform(-2, 2)) for _ in range(2 * n + 1)]

    def g_ce(xx, yy):
        p = softmax(xx)
        gx = [pi - (1 if i == c else 0) for i, pi in enumerate(p)]
        return gx, [0 * v for v in yy]

    def g_mean(xx, yy):
        m = fsum(xx) / len(xx)
        return [2 * m / len(xx) for _ in xx], [0 * v for v in yy]

    def g_ce_zloss(xx, yy):
        e = [exp(v) for v in xx]
        Z = fsum(e)
        lZ = log(Z)
        gx = [(1 + 2 * mp.mpf('1e-4') * lZ) * ei / Z - (1 if i == c else 0) for i, ei in enumerate(e)]
        return gx, [0 * v for v in yy]
    out = []
    for name, g in (('CE', g_ce), ('mean^2', g_mean), ('CE+zloss', g_ce_zloss)):
        H = mixed_hessian(g, x, x, list(range(n)), list(range(n, 2 * n)))
        # only x-blocks matter (y unused): restrict
        Hx = H[:n, :n]
        r = certified_rank(Hx)
        # stacked over 6 outside configurations
        cols = []
        for j in range(6):
            xx = list(x)
            for i in range(n, 2 * n + 1):
                xx[i] = mp.mpf(random.uniform(-2, 2)) + j - 3
            Hj = mixed_hessian(g, xx, xx, list(range(n)), list(range(n, 2 * n)))[:n, :n]
            cols.append(Hj)
        S = mp.matrix(n, n * 6)
        for j, B in enumerate(cols):
            for a in range(n):
                for b in range(n):
                    S[a, j * n + b] = B[a, b]
        rs = certified_rank(S)
        # gradient span (Nerode rank) of the owner shard s: dim span_w grad_{x_s} L(x_s, w)
        G = mp.matrix(n, 6)
        for j in range(6):
            xx = list(x)
            for i in range(n, 2 * n + 1):
                xx[i] = mp.mpf(random.uniform(-2, 2)) + j - 3
            gx, _ = g(xx, xx)
            for a in range(n):
                G[a, j] = gx[a]
        rg = certified_rank(G)
        out.append((name, r[0], rs[0], rg[0]))
        check(r[3] and rs[3] and rg[3], f'gap {name}')
    print('\n[CE/mean] pointwise / stacked-Hessian / gradient-span rank at the target-owning shard: '
          + ', '.join(f'{a}: {b} / {c_} / {d_}' for a, b, c_, d_ in out))
    check(out[0][1:] == (1, 1, 2) and out[1][1:] == (1, 1, 1) and out[2][1:] == (1, 1, 2), 'CE / mean ranks')


def entkl_degenerate():
    """det Hess F for exp(-kappa H) KL contains the factor kappa^2 (kappa + 1) K: at kappa = -1 the pointwise rank
    drops to 3 while the stacked rank stays 4 = k (pointwise Abelson bound not tight)."""
    LOSSES['entKL_-1'] = (*make_entkl('-1'), 4)
    import random
    random.seed(9)
    n = 4
    x = [mp.mpf(random.uniform(-2, 2)) for _ in range(2 * n + 2)]
    y = [mp.mpf(random.uniform(-2, 2)) for _ in range(2 * n + 2)]
    H = mixed_hessian(lambda xx, yy: loss_grad('entKL_-1', xx, yy), x, y, list(range(n)), list(range(n, 2 * n)))
    rp = certified_rank(H)
    S, _ = stacked('entKL_-1', 4, 4, 6, seed=77)
    rs = certified_rank(S)
    del LOSSES['entKL_-1']
    print(f'\n[entKL kappa=-1] pointwise rank {rp[0]} (gap {fmt(rp[2])}), stacked rank {rs[0]} (gap {fmt(rs[2])})')
    check(rp[0] == 3 and rs[0] == 4 and rp[3] and rs[3], 'entKL kappa = -1 degeneracy')


def maxshift_monoid():
    """(max, sum) folding in binary64: element (m_x, m_y, S~) with S~_a = sum e^{-(al_a m_x + be_a m_y)} T_a; merge
    rescales each slot by e^{al_a (m_x - M_x) + be_a (m_y - M_y)}. Checked for the KL statistics (e^x, e^y, e^x (x-y))
    with logits up to 900 (naive sums overflow), random merge trees, against an 80-digit reference."""
    import math
    import random
    random.seed(4)
    al, be = (1, 0, 1), (0, 1, 0)

    def leaf(x, y):
        return (x, y, [1.0, 1.0, x - y])

    def merge(A, B):
        Mx, My = max(A[0], B[0]), max(A[1], B[1])
        out = []
        for a in range(3):
            fa = math.exp(al[a] * (A[0] - Mx) + be[a] * (A[1] - My))
            fb = math.exp(al[a] * (B[0] - Mx) + be[a] * (B[1] - My))
            out.append(A[2][a] * fa + B[2][a] * fb)
        return (Mx, My, out)

    worst = 0.0
    for trial in range(20):
        M = random.randint(5, 60)
        x = [random.uniform(-900, 900) for _ in range(M)]
        y = [random.uniform(-900, 900) for _ in range(M)]
        elems = [leaf(a, b) for a, b in zip(x, y)]
        while len(elems) > 1:  # random merge tree = arbitrary shard layout and reduction order
            i = random.randrange(len(elems) - 1)
            elems[i:i + 2] = [merge(elems[i], elems[i + 1])]
        mx, my, S = elems[0]
        kl = S[2] / S[0] - (math.log(S[0]) + mx) + (math.log(S[1]) + my)
        X = [mp.mpf(v) for v in x]
        Y = [mp.mpf(v) for v in y]
        with mp.workdps(80):
            Zp = mp.fsum(mp.exp(v) for v in X)
            Zq = mp.fsum(mp.exp(v) for v in Y)
            ref = mp.fsum(mp.exp(a) * (a - b) for a, b in zip(X, Y)) / Zp - mp.log(Zp) + mp.log(Zq)
        worst = max(worst, float(abs(kl - ref) / max(1, abs(ref))))
    print(f'\n[max-shift] (max,sum)-folded KL statistics, binary64, logits in [-900, 900], random merge trees: '
          f'max rel err {worst:.2e}')
    check(worst < 1e-12, 'max-shift monoid')


def main():
    t0 = time.time()
    check_gradients()
    check_symmetry()
    pointwise_table()
    coordinate_function_rank()
    stacked_table()
    softcap_invariance()
    round_sum_bound_jsd()
    jsd_two_round_protocol()
    ce_and_mean_penalty()
    entkl_degenerate()
    maxshift_monoid()
    one_round_hessian_det()
    print(f'\n{len(FAILS)} failures; {time.time() - t0:.1f} s')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
