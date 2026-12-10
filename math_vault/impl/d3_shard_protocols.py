"""D3 drop-in: shard-parallel exact value + shard-local cotangents for softmax losses/divergences (numpy only).
Outcomes i < M are split over P contiguous shards; shard s holds raw logits x_s, y_s (N, n_s) from global column lo;
softcap z = tau*tanh(u/tau) is local.  Per round each shard emits k additive scalars per row (shard_stats), ONE
all-reduce merges them (combine), then every shard forms the row value and the cotangent of its own raw logits
(local_cotangents) with no further round.  Wire element = log form of the folded (max, sum-exp) monoid: per family
e = a z_x + b z_y one l = log sum e^e; moments carried normalised mu = E_family[t]; plain sums c.  Merge:
l = logsumexp_s l_s, mu = sum_s e^(l_s - l) mu_s, c = sum_s c_s; identity (-inf, 0, 0).  The same monoid folds
BLK-column blocks inside a shard (O(N*BLK) temporaries).  static=True (softcap, (|a|+|b|) tau <= STATIC_MAX): the
fixed shift (|a|+|b|) tau replaces the max, so the collective is ONE native SUM all-reduce of the same k scalars.
plan(): P = 1 -> 'local'; else 'protocol' iff M >= M*(loss, P, N) (alpha-beta model), else ONE all-gather round.
M* is non-increasing in N, so M_STAR (N = 1024) guards every N >= 1024 (zero regression).
"""
import math

import numpy as np

BLK = 4096                           # columns per streamed block
ALPHA_S, BETA_S = 5e-6, 4e-10        # guard model: seconds per collective step / per received scalar
STATIC_MAX = 43.0                    # static shift needs (|a|+|b|) tau <= 43 (2*43 < 87: fp32/bf16 normal range)
TABLE = {"ce": (1, [1]),             # (rounds, k per round); butterfly sends k*log2(P) per shard per row. l_x
         "ce_valall": (1, [2]),      # l_x, owner's z_t: value on every shard (ce: value at the target owner)
         "kl": (1, [3]), "rkl": (1, [3]),            # l_x, l_y, E_p[x - y] | E_q[y - x]
         "chi2": (1, [3]), "tsallis": (1, [3]),      # l_x, l_y, l_{a x + (1-a) y}
         "meanpen": (1, [1]),                        # sum z
         "jsd": (2, [2, 2])}                         # any smooth f-divergence: (l_x, l_y), (A_p, A_q)
M_STAR = {"ce": (3, 3, 4), "ce_valall": (5, 6, 7), "kl": (3, 5, 5), "rkl": (3, 5, 5), "chi2": (3, 5, 5),
          "tsallis": (3, 5, 5), "meanpen": (3, 3, 4), "jsd": (17, 22, 28)}   # P = 2, 4, 8 at N = 1024

def softcap(u, tau):
    return u if tau is None else tau * np.tanh(u / tau)

class Stats:
    """a (N, F+J+K) = [l per family | mu_j of family mf[j] | c].  shift set: static form [s | A = s*mu | c]."""
    def __init__(self, a, F, mf, shift=None): self.a, self.F, self.mf, self.shift = a, F, tuple(mf), shift
    l = property(lambda s: s.a[:, :s.F])
    mu = property(lambda s: s.a[:, s.F:s.F + len(s.mf)])
    c = property(lambda s: s.a[:, s.F + len(s.mf):])
    k = property(lambda s: s.a.shape[1])

def combine(stats_list):
    """Associative, commutative merge (same rank order on every shard -> bit-identical replicas)."""
    s0 = stats_list[0]
    F, J, mf = s0.F, len(s0.mf), list(s0.mf)
    A = np.stack([s.a for s in stats_list])
    out = A.sum(0)                                     # plain sums; the whole static form
    if F and s0.shift is None:
        L = A[:, :, :F]
        ms = np.nan_to_num(L.max(0), neginf=0.0)          # identity side: l = -inf -> weight 0
        tot = (w := np.exp(L - ms)).sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, :F] = ms + np.log(tot)
            wn = np.where(tot > 0, w / tot, 0.0)
        out[:, F:F + J] = (wn[:, :, mf] * A[:, :, F:F + J]).sum(0)
    return Stats(out, F, mf, s0.shift)

def finalize(st):
    """Static (SUM) form -> lse form after the all-reduce; identity on lse-form Stats."""
    if st.shift is None:
        return st
    a, F, mf = st.a.copy(), st.F, list(st.mf)        # mu = A / s, l = shift + log s
    with np.errstate(divide="ignore", invalid="ignore"):
        a[:, F:F + len(mf)] = np.where(st.a[:, mf] > 0, st.mu / st.a[:, mf], 0.0)
        a[:, :F] = np.asarray(st.shift, a.dtype) + np.log(st.a[:, :F])
    return Stats(a, F, mf)

def _block(loss, zx, zy, gb, prev, shift):
    fams, mf, K = loss.layout(prev)
    mom, sums = loss.terms(zx, zy, gb, prev)
    F, J = len(fams), len(mf)
    a = np.zeros((zx.shape[0], F + J + K), zx.dtype)
    with np.errstate(divide="ignore", invalid="ignore"):
        for f, (p, q) in enumerate(fams):
            e = p * zx if q == 0 else (q * zy if p == 0 else p * zx + q * zy)
            ms = np.nan_to_num(e.max(1, keepdims=True), neginf=0.0) if shift is None else e.dtype.type(shift[f])
            s = (w := np.exp(e - ms)).sum(1)
            a[:, f] = s if shift is not None else ms[:, 0] + np.log(s)
            for j in [j for j in range(J) if mf[j] == f]:         # static layout loop, no data branch
                A = (w * mom[j]).sum(1)
                a[:, F + j] = A if shift is not None else np.where(s > 0, A / s, 0.0)
    for i, t in enumerate(sums):
        a[:, F + J + i] = t.sum(1)
    return a

def shard_stats(loss, x_s, y_s=None, tau=None, lo=0, prev=(), static=False, blk=BLK):
    """Additive statistics of round len(prev) for one shard (prev: all-reduced Stats of the earlier rounds)."""
    (N, n), y_s, (fams, mf, K) = x_s.shape, (None if loss.V == 1 else y_s), loss.layout(prev)
    shift = [(abs(a) + abs(b)) * tau for a, b in fams] if (static and tau is not None and fams) else None
    assert shift is None or max(shift) <= STATIC_MAX, "static shift leaves fp32/bf16 range: use the lse form"
    acc = Stats(np.zeros((N, len(fams) + len(mf) + K), x_s.dtype), len(fams), mf, shift)
    acc.a[:, :len(fams)] = -np.inf if shift is None else 0.0
    for b in range(0, n, blk):
        zx, zy = softcap(x_s[:, b:b + blk], tau), (None if y_s is None else softcap(y_s[:, b:b + blk], tau))
        a = _block(loss, zx, zy, np.arange(lo + b, lo + b + zx.shape[1]), prev, shift)
        acc = combine([acc, Stats(a, len(fams), mf, shift)])
    return acc

def local_cotangents(loss, x_s, y_s, reduced, tau=None, lo=0, M=None, blk=BLK):
    """reduced: all-reduced Stats (one per round).  -> (value (N,) known on this shard (NaN: CE target lives
    elsewhere), dL/dx_s, dL/dy_s or None).  No communication."""
    G = [finalize(g) for g in (reduced if isinstance(reduced, (list, tuple)) else [reduced])]
    gx, gy = np.zeros_like(x_s), (None if (loss.V == 1 or y_s is None) else np.zeros_like(y_s))
    for b in range(0, x_s.shape[1], blk):
        sl = slice(b, b + blk)
        zx, zy = softcap(x_s[:, sl], tau), (None if gy is None else softcap(y_s[:, sl], tau))
        cx, cy = loss.cot(G, zx, zy, np.arange(lo + b, lo + b + zx.shape[1]), M)
        gx[:, sl] = cx if tau is None else cx * (1.0 - (zx / tau) ** 2)
        if gy is not None:
            gy[:, sl] = cy if tau is None else cy * (1.0 - (zy / tau) ** 2)
    return loss.local_value(G, x_s, tau, lo, M), gx, gy

class Loss:
    V, rounds, fams, mf, nsum = 2, 1, ((1, 0), (0, 1)), (), 0
    def layout(self, prev): return self.fams, self.mf, self.nsum
    def terms(self, zx, zy, gb, prev): return [], []
    def local_value(self, G, x_s, tau, lo, M): return self.value(G, M)
    def pq(self, G, zx, zy): return np.exp(zx - G[0].l[:, 0:1]), np.exp(zy - G[0].l[:, 1:2])

class CE(Loss):
    """logsumexp(z) - z_t, target t (N,) on any shard; t = -1: inactive row (value 0, cotangent 0)."""
    V, fams = 1, ((1, 0),)
    def __init__(self, target, value_everywhere=False):
        self.t, self.ve, self.nsum = np.asarray(target, np.int64), bool(value_everywhere), int(value_everywhere)
        self.name = "ce_valall" if self.ve else "ce"
    def terms(self, zx, zy, gb, prev):
        return [], ([np.where(gb[None, :] == self.t[:, None], zx, 0.0)] if self.ve else [])
    def local_value(self, G, x_s, tau, lo, M):         # ce: owner-only point access (shape guard, not data)
        l, n, j = G[0].l[:, 0], x_s.shape[1], np.clip(self.t - lo, 0, max(x_s.shape[1] - 1, 0))
        zt = softcap(x_s[np.arange(len(j)), j], tau) if n else np.zeros_like(l)
        v = l - G[0].c[:, 0] if self.ve else np.where((self.t >= lo) & (self.t < lo + n), l - zt, np.nan)
        return np.where(self.t >= 0, v, 0.0)
    def cot(self, G, zx, zy, gb, M):
        act = (self.t >= 0)[:, None]
        return np.where(act, np.exp(zx - G[0].l[:, 0:1]), 0.0) - (gb[None, :] == self.t[:, None]), None

class KL(Loss):
    """KL(p||q) (stats l_x, l_y, E_p[x-y]) or, reverse=True, KL(q||p) (l_x, l_y, E_q[y-x])."""
    def __init__(self, reverse=False):
        self.rev, self.mf, self.name = reverse, ((1,) if reverse else (0,)), "rkl" if reverse else "kl"
    def terms(self, zx, zy, gb, prev): return [zy - zx if self.rev else zx - zy], []
    def value(self, G, M): return G[0].mu[:, 0] + (1.0 if self.rev else -1.0) * (G[0].l[:, 0] - G[0].l[:, 1])
    def cot(self, G, zx, zy, gb, M):
        (p, q), mu = self.pq(G, zx, zy), G[0].mu[:, 0:1]
        return (p - q, q * ((zy - zx) - mu)) if self.rev else (p * ((zx - zy) - mu), q - p)

class Tsallis(Loss):
    """(rho_a - 1)/(a - 1), rho_a = sum p^a q^(1-a) = exp(l_r - a l_x - (1-a) l_y); a = 2: chi^2(p||q)."""
    def __init__(self, a=2.0):
        self.a, self.fams, self.name = float(a), ((1, 0), (0, 1), (a, 1.0 - a)), "chi2" if a == 2 else f"tsallis_a{a:g}"
    def _L(self, G): return G[0].l[:, 2] - self.a * G[0].l[:, 0] - (1.0 - self.a) * G[0].l[:, 1]
    def value(self, G, M): return np.expm1(self._L(G)) / (self.a - 1.0)
    def cot(self, G, zx, zy, gb, M):
        a, d = self.a, (np.exp(self._L(G)) / (self.a - 1.0))[:, None]
        p, q = self.pq(G, zx, zy)
        r = np.exp(a * zx + (1.0 - a) * zy - G[0].l[:, 2:3])
        return (a * d) * (r - p), ((1.0 - a) * d) * (r - q)

class MeanPen(Loss):
    """phi(m), m = (1/M) sum_i z_i (default phi = m^2): one plain-sum scalar."""
    V, fams, nsum, name = 1, (), 1, "meanpen"
    def __init__(self, phi=lambda m: m * m, dphi=lambda m: 2.0 * m): self.phi, self.dphi = phi, dphi
    def terms(self, zx, zy, gb, prev): return [], [zx]
    def value(self, G, M): return self.phi(G[0].c[:, 0] / M)
    def cot(self, G, zx, zy, gb, M): return np.broadcast_to((self.dphi(G[0].c[:, 0] / M) / M)[:, None], zx.shape), None

class FDiv(Loss):
    """D_f(p||q) = sum q f(r), r = p/q, 2 rounds (d3_lower_bounds.md §6): (l_x, l_y); A_p = sum p f'(r), A_q =
    sum q (f - r f')(r).  D = A_p + A_q, gx = p (f' - A_p), gy = q (f - r f' - A_q).  fp, g: of (log p, log q)."""
    rounds = 2
    def __init__(self, fp, g, name="fdiv", st=None):
        self.fp, self.g, self.name, self.st = fp, g, name, st
    def layout(self, prev): return (((1, 0), (0, 1)), (), 0) if len(prev) == 0 else ((), (), 2)
    def _lpq(self, G, zx, zy): return zx - G[0].l[:, 0:1], zy - G[0].l[:, 1:2]
    def value(self, G, M): return G[1].c[:, 0] + G[1].c[:, 1]
    def terms(self, zx, zy, gb, prev):
        lp, lq = self._lpq([finalize(prev[0])], zx, zy) if prev else (None, None)
        return [], ([] if not prev else list(self.st(lp, lq) if self.st else (np.exp(lp) * self.fp(lp, lq),
                                                                                np.exp(lq) * self.g(lp, lq))))
    def cot(self, G, zx, zy, gb, M):
        lp, lq = self._lpq(G, zx, zy)
        return np.exp(lp) * (self.fp(lp, lq) - G[1].c[:, 0:1]), np.exp(lq) * (self.g(lp, lq) - G[1].c[:, 1:2])

def jsd(lam=0.5):
    """JSD_lam = lam KL(p||m) + (1-lam) KL(q||m), m = lam p + (1-lam) q: f'(r) = lam log(p/m), f - r f' =
    (1-lam) log(q/m).  Round-2 summands lam p phi(log(m/p)), phi(t) = e^t - 1 - t >= 0 (no cancellation)."""
    ll, l1 = math.log(lam), math.log1p(-lam)
    lm = lambda lp, lq: np.logaddexp(ll + lp, l1 + lq)
    def pphi(lp, L):                                  # p phi(L - lp) = (m - p) - p t; m from L, never lp + t
        with np.errstate(over="ignore", invalid="ignore"):
            p, t = np.exp(lp), L - lp
            return np.where(t > 1.0, (np.exp(L) - p) - p * t, p * (np.expm1(t) - t))
    st = lambda lp, lq: (lam * pphi(lp, lm(lp, lq)), (1.0 - lam) * pphi(lq, lm(lp, lq)))
    return FDiv(lambda lp, lq: lam * (lp - lm(lp, lq)), lambda lp, lq: (1.0 - lam) * (lq - lm(lp, lq)),
                f"jsd_l{lam:g}", st)

LOSSES = {"ce": CE, "kl": KL, "rkl": lambda: KL(True), "chi2": Tsallis, "tsallis": lambda alpha=0.7: Tsallis(alpha),
          "meanpen": MeanPen, "jsd": jsd}
make = lambda name, **kw: LOSSES[name](**kw)                  # noqa: E731

def plan(loss, M, P, N=1024, alpha_s=ALPHA_S, beta_s=BETA_S):
    """Rounds, k per round, scalars sent per shard per row, naive-gather wire, M* and the path."""
    ks = [len(f) + len(mf) + K for f, mf, K in (loss.layout([None] * r) for r in range(loss.rounds))]
    out = {"rounds_logical": loss.rounds, "k": ks, "naive_gather_per_row": 2 * loss.V * (M - M // P)}
    if P == 1:
        return dict(out, path="local", rounds=0, sent_per_shard_row=0, total_wire_per_row=0, M_star=0)
    L = int(math.log2(P)) if P & (P - 1) == 0 else 0
    sent, steps = sum(ks) * (L or P - 1), len(ks) * (L or 1)
    X = ((steps - math.ceil(math.log2(P))) * alpha_s / beta_s + N * sent) / (N * loss.V)
    m_star = max(1, (math.floor(X) * P) // (P - 1) + 1)   # protocol iff M - M//P > X (tie -> all-gather)
    return dict(out, path="protocol" if M >= m_star else "allgather", rounds=len(ks), sent_per_shard_row=sent,
                total_wire_per_row=P * sent, M_star=m_star)

def _allreduce(vals, log):
    """Butterfly for P = 2^j (log2 P steps of k scalars each way, lower rank first), else direct exchange."""
    P, k, d = len(vals), vals[0].k, 1
    log["rounds"], log["k"] = log["rounds"] + (P > 1), log["k"] + [k]
    while d < P and P & (P - 1) == 0:
        vals, d = [combine([vals[min(r, r ^ d)], vals[max(r, r ^ d)]]) for r in range(P)], 2 * d
        log["sent"] += k
    if P & (P - 1):
        vals, log["sent"] = [combine(vals)] * P, log["sent"] + k * (P - 1)
    return vals

def run(loss, xs, ys=None, tau=None, path=None, static=False, blk=BLK):
    """In-process driver over P = len(xs) shards.  -> (value (N,), [gx_s], [gy_s] | None, log {path, rounds, k,
    sent (scalars per shard per row), values (P, N) as known per shard, reduced (per round, per shard)})."""
    P, N, ys = len(xs), xs[0].shape[0], (None if loss.V == 1 or ys is None else ys)
    w = [x.shape[1] for x in xs]
    M, los, cut = sum(w), np.cumsum([0] + w[:-1]).tolist(), np.cumsum(w)[:-1]
    log = {"path": path or plan(loss, M, P, N)["path"], "rounds": 0, "k": [], "sent": np.zeros(P, np.int64)}
    if log["path"] != "protocol":                      # 'local' / 'allgather': every shard holds the full row
        v, gx, gy, _ = run(loss, [np.concatenate(xs, 1)], ys and [np.concatenate(ys, 1)], tau, "protocol", False, blk)
        log.update(rounds=int(P > 1), k=[loss.V * M] * (P > 1), values=np.tile(v, (P, 1)))
        log["sent"] += np.array(w) * loss.V * (P - 1)  # all-gather: own slice to P - 1 peers
        return v, np.split(gx[0], cut, 1), (None if gy is None else np.split(gy[0], cut, 1)), log
    sh, G = list(zip(xs, [None] * P if ys is None else ys, los)), []
    for r in range(loss.rounds):                       # one all-reduce per round; shard s uses its own replica
        G.append(_allreduce([shard_stats(loss, x, y, tau, lo, [g[s] for g in G], static, blk)
                             for s, (x, y, lo) in enumerate(sh)], log))
    out = [local_cotangents(loss, x, y, [g[s] for g in G], tau, lo, M, blk) for s, (x, y, lo) in enumerate(sh)]
    vals = log["values"] = np.stack([o[0] for o in out])
    log["reduced"] = G
    value = vals[np.argmax(~np.isnan(vals), 0), np.arange(N)]     # CE: the owner's value
    return value, [o[1] for o in out], (None if ys is None else [o[2] for o in out]), log

def jsd_two_round(xs, ys, tau=None, lam=0.5, fdiv=None, static=False, blk=BLK):
    """Generic 2-round f-divergence protocol (default JSD_lam), always the protocol path: round 1 (Z_p, Z_q) in
    log form, round 2 (A_p, A_q).  -> (value (N,), [gx_s], [gy_s], log)."""
    return run(fdiv or jsd(lam), xs, ys, tau, "protocol", static, blk)
