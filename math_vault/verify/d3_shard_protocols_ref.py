"""D3 reference: shard-parallel forward + exact adjoint protocols for coupled divergences.

Coordinator math-swarm-4-combinatorial-unification (problem D3). Reuses the additive statistics of
THM-D1 (theorems/THM-D1-streaming-divergence-monoids.md, Thm 1/2/5), re-expressed in the
numerically stable *log form* of the (max, sum-exp) monoid.

Setting
-------
Rows n = 1..N, coordinates i = 1..M, raw logits ux, uy in R^{N x M}; optional softcap
z = tau*tanh(u/tau) (tau=None: identity).  The coordinate axis is split into P contiguous shards
given by bounds 0 = b_0 <= b_1 <= ... <= b_P = M (empty shards allowed).  Shard s holds only
ux[:, b_s:b_{s+1}] (and uy[...]) and must output the exact cotangent of the per-row loss w.r.t. its
own raw logits.  Softcap is elementwise, so it is local (no communication).

Wire element (per row, per round), mode 'lse' (default):
  * one scalar l_f = log sum_i exp(e_f(i)) per exponential family e_f = a*x + b*y,
    merged with logaddexp (this IS the (max, sum-exp) monoid (m, s) -> m + log s);
  * mixed-sign moments carried normalised, mu_j = E_{family f(j)}[t_j], merged with weights
    exp(l_f^(a) - l_f) (exact rewrite of sum_i e^{e_f(i)} t_j(i));
  * plain sums.
Other modes: 'maxsum' (explicit (m, s) pairs: one extra scalar per family, one round with a custom
op), 'std' (only the standard MAX and SUM all-reduces: a MAX round, then a SUM round), 'static'
(softcap only: shift each family by its a-priori bound (|a|+|b|)*tau, SUM round of k scalars).

Collective: butterfly (recursive doubling) all-reduce for P a power of two (log2 P steps, k scalars
each way per step per shard), every shard combining in canonical (lower rank first) order, so all
shards hold bit-identical globals; 'direct' (all-to-all, rank-ordered fold) otherwise.

Public API
----------
LOSSES : dict name -> factory(**params) -> Loss
run_protocol(loss, ux, uy, P, tau=None, mode='lse', bounds=None, algo='butterfly', blk=4096,
             dtype=np.float64) -> ProtocolResult(value (N,), gux (N,M), guy (N,M) or None,
             wire: Wire, values_by_shard (P,N), globals_by_shard)
reference(loss, ux, uy, tau) -> (value (N,), gux, guy)    single-node dense binary64 + closed-form grad
reference_value(loss, ux, uy, tau, xp=NP|MP)              complex-step / mpmath-capable forward
wire_model(loss, P, mode, algo) -> dict                    analytic rounds / scalars (verified vs Wire)
even_bounds(M, P), CountArr / count_ops(...)               instrumentation helpers
No side effects at import.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ["LOSSES", "make_loss", "run_protocol", "reference", "reference_value", "wire_model",
           "even_bounds", "softcap", "NP", "MP", "CountArr", "count_ops", "Wire", "ProtocolResult"]

NEG_INF = -np.inf


# ----------------------------------------------------------------------------------------------
# dense backends (numpy real/complex for complex-step, mpmath object arrays for 50-digit FD)
# ----------------------------------------------------------------------------------------------
class NP:
    exp = staticmethod(np.exp)
    log = staticmethod(np.log)
    tanh = staticmethod(np.tanh)
    expm1 = staticmethod(np.expm1)

    @staticmethod
    def rowmax(a):
        return np.max(np.real(a), axis=-1, keepdims=True)

    @staticmethod
    def rsum(a):
        return np.sum(a, axis=-1)

    @staticmethod
    def logmix(lp, lq, lam):
        """log(lam*e^lp + (1-lam)*e^lq)."""
        if np.iscomplexobj(lp) or np.iscomplexobj(lq):
            return lp + np.log(lam + (1.0 - lam) * np.exp(lq - lp))
        return np.logaddexp(math.log(lam) + lp, math.log1p(-lam) + lq)


class MP:
    """mpmath backend over numpy object arrays (use mpmath.mp.dps to set precision)."""
    import mpmath as _mp
    exp = staticmethod(np.frompyfunc(_mp.exp, 1, 1))
    log = staticmethod(np.frompyfunc(_mp.log, 1, 1))
    tanh = staticmethod(np.frompyfunc(_mp.tanh, 1, 1))
    expm1 = staticmethod(np.frompyfunc(_mp.expm1, 1, 1))

    @staticmethod
    def rowmax(a):
        return np.array([[max(r)] for r in a], dtype=object)

    @staticmethod
    def rsum(a):
        return np.array([sum(r) for r in a], dtype=object)

    @staticmethod
    def logmix(lp, lq, lam):
        return lp + MP.log(lam + (1 - lam) * MP.exp(lq - lp))


def softcap(u, tau, xp=NP):
    return u if tau is None else tau * xp.tanh(u / tau)


def _logsoftmax(z, xp):
    m = xp.rowmax(z)
    lse = m[:, 0] + xp.log(xp.rsum(xp.exp(z - m)))
    return z - lse[:, None], lse


# ----------------------------------------------------------------------------------------------
# round specification and losses
# ----------------------------------------------------------------------------------------------
@dataclass
class RoundSpec:
    fams: list                    # [(a, b)] exponent a*x + b*y
    mom_fam: list = field(default_factory=list)   # family index of each moment
    emom: object = None           # f(xb, yb, gb, G) -> list of (N, nb) moment integrands t_j
    nsum: int = 0
    esum: object = None           # f(xb, yb, gb, G) -> list of (N, nb) summands (or None)
    psum: object = None           # f(x, y, ctx, G) -> list of (N,) point contributions (or None)

    @property
    def F(self):
        return len(self.fams)

    @property
    def J(self):
        return len(self.mom_fam)


def _lin(a, xb, b, yb):
    if b == 0:
        return xb if a == 1 else a * xb
    if a == 0:
        return yb if b == 1 else b * yb
    return a * xb + b * yb


class Loss:
    name = "loss"
    V = 2                    # number of logit vectors (x only: 1; x and y: 2)
    rounds = 1

    def spec(self, r, G):            # RoundSpec of round r given the globals G[0..r-1]
        raise NotImplementedError

    def value(self, G, x, y, ctx):   # (N,) from globals (+ local data); NaN where not known
        raise NotImplementedError

    def cot_block(self, G, xb, yb, gb, ctx):   # cotangent w.r.t. softcapped logits of a block
        raise NotImplementedError

    def ref_value(self, zx, zy, xp):           # dense forward on softcapped logits
        raise NotImplementedError

    def ref_grad(self, zx, zy):                # dense closed-form gradient (complex-safe)
        raise NotImplementedError

    def __repr__(self):
        return self.name


class CrossEntropy(Loss):
    """L = logsumexp(z) - z_t, target index t (N,) on any shard. V = 1."""
    V = 1

    def __init__(self, target, value_everywhere=False):
        self.t = np.asarray(target, dtype=np.int64)
        self.ve = bool(value_everywhere)
        self.name = "ce" + ("_valall" if self.ve else "")

    def spec(self, r, G):
        t = self.t

        def psum(x, y, ctx, G):
            lo, hi = ctx["lo"], ctx["hi"]
            own = (t >= lo) & (t < hi)
            c = np.zeros(x.shape[0], dtype=x.dtype)
            rows = np.nonzero(own)[0]
            c[rows] = _cap_block(x[rows, t[rows] - lo], ctx.get("tau"))   # point access, raw -> capped
            return [c]
        if self.ve:
            return RoundSpec(fams=[(1, 0)], nsum=1, psum=psum)
        return RoundSpec(fams=[(1, 0)])

    def value(self, G, x, y, ctx):
        lz = G[0]["l"][:, 0]
        if self.ve:
            return lz - G[0]["c"][:, 0]
        lo, hi = ctx["lo"], ctx["hi"]
        out = np.full(lz.shape, np.nan, dtype=lz.dtype)
        rows = np.nonzero((self.t >= lo) & (self.t < hi))[0]
        out[rows] = lz[rows] - _cap_block(x[rows, self.t[rows] - lo], ctx.get("tau"))
        return out

    def cot_block(self, G, xb, yb, gb, ctx):
        g = np.exp(xb - G[0]["l"][:, 0:1])
        hit = gb[None, :] == self.t[:, None]
        g = np.where(hit, g - 1.0, g)
        return g, None

    def ref_value(self, zx, zy, xp):
        lp, lse = _logsoftmax(zx, xp)
        return lse - np.array([zx[n, self.t[n]] for n in range(zx.shape[0])])

    def ref_grad(self, zx, zy):
        lp, _ = _logsoftmax(zx, NP)
        g = np.exp(lp)
        g[np.arange(zx.shape[0]), self.t] -= 1.0
        return g, None


class KL(Loss):
    """KL(p||q), p = softmax(x), q = softmax(y).  Stats (l_x, l_y, E_p[x-y])."""
    name = "kl"

    def spec(self, r, G):
        return RoundSpec(fams=[(1, 0), (0, 1)], mom_fam=[0], emom=lambda xb, yb, gb, G: [xb - yb])

    def value(self, G, x, y, ctx):
        g = G[0]
        return g["mu"][:, 0] - g["l"][:, 0] + g["l"][:, 1]

    def cot_block(self, G, xb, yb, gb, ctx):
        g = G[0]
        p = np.exp(xb - g["l"][:, 0:1])
        q = np.exp(yb - g["l"][:, 1:2])
        return p * ((xb - yb) - g["mu"][:, 0:1]), q - p

    def ref_value(self, zx, zy, xp):
        lp, _ = _logsoftmax(zx, xp)
        lq, _ = _logsoftmax(zy, xp)
        return xp.rsum(xp.exp(lp) * (lp - lq))

    def ref_grad(self, zx, zy):
        lp, _ = _logsoftmax(zx, NP)
        lq, _ = _logsoftmax(zy, NP)
        p, q = np.exp(lp), np.exp(lq)
        K = np.sum(p * (lp - lq), axis=-1, keepdims=True)
        return p * (lp - lq - K), q - p


class RevKL(Loss):
    """KL(q||p).  Stats (l_x, l_y, E_q[y-x])."""
    name = "rkl"

    def spec(self, r, G):
        return RoundSpec(fams=[(1, 0), (0, 1)], mom_fam=[1], emom=lambda xb, yb, gb, G: [yb - xb])

    def value(self, G, x, y, ctx):
        g = G[0]
        return g["mu"][:, 0] - g["l"][:, 1] + g["l"][:, 0]

    def cot_block(self, G, xb, yb, gb, ctx):
        g = G[0]
        p = np.exp(xb - g["l"][:, 0:1])
        q = np.exp(yb - g["l"][:, 1:2])
        return p - q, q * ((yb - xb) - g["mu"][:, 0:1])

    def ref_value(self, zx, zy, xp):
        lp, _ = _logsoftmax(zx, xp)
        lq, _ = _logsoftmax(zy, xp)
        return xp.rsum(xp.exp(lq) * (lq - lp))

    def ref_grad(self, zx, zy):
        lp, _ = _logsoftmax(zx, NP)
        lq, _ = _logsoftmax(zy, NP)
        p, q = np.exp(lp), np.exp(lq)
        K = np.sum(q * (lq - lp), axis=-1, keepdims=True)
        return p - q, q * (lq - lp - K)


class AlphaFamily(Loss):
    """phi(log rho_a), rho_a = sum p^a q^(1-a).  kind in {renyi, tsallis, amari, chi2, hellinger}.
    Stats (l_x, l_y, l_r), r = a*x + (1-a)*y."""

    def __init__(self, kind, alpha=None):
        fixed = {"chi2": 2.0, "hellinger": 0.5}
        self.kind = kind
        self.a = float(fixed.get(kind, alpha))
        if self.a in (0.0, 1.0):
            raise ValueError("alpha must not be 0 or 1")
        self.name = kind if kind in fixed else f"{kind}_a{self.a:g}"

    def _phi(self, lr, xp=NP):
        a = self.a
        if self.kind == "renyi":
            return lr / (a - 1.0)
        if self.kind == "tsallis":
            return xp.expm1(lr) / (a - 1.0)
        if self.kind == "amari":
            return -xp.expm1(lr) / (a * (1.0 - a))
        if self.kind == "chi2":
            return xp.expm1(lr)
        if self.kind == "hellinger":
            return -xp.expm1(lr)
        raise ValueError(self.kind)

    def _dphi(self, lr):
        a = self.a
        if self.kind == "renyi":
            return np.full_like(lr, 1.0 / (a - 1.0))
        rho = np.exp(lr)
        return {"tsallis": rho / (a - 1.0), "amari": -rho / (a * (1.0 - a)),
                "chi2": rho, "hellinger": -rho}[self.kind]

    def spec(self, r, G):
        return RoundSpec(fams=[(1, 0), (0, 1), (self.a, 1.0 - self.a)])

    def _logrho(self, g):
        a = self.a
        return g["l"][:, 2] - a * g["l"][:, 0] - (1.0 - a) * g["l"][:, 1]

    def value(self, G, x, y, ctx):
        return self._phi(self._logrho(G[0]))

    def cot_block(self, G, xb, yb, gb, ctx):
        g, a = G[0], self.a
        d = self._dphi(self._logrho(g))[:, None]
        p = np.exp(xb - g["l"][:, 0:1])
        q = np.exp(yb - g["l"][:, 1:2])
        rr = np.exp(_lin(a, xb, 1.0 - a, yb) - g["l"][:, 2:3])
        return (a * d) * (rr - p), ((1.0 - a) * d) * (rr - q)

    def ref_value(self, zx, zy, xp):
        a = self.a
        lp, _ = _logsoftmax(zx, xp)
        lq, _ = _logsoftmax(zy, xp)
        e = a * lp + (1 - a) * lq
        m = xp.rowmax(e)
        lr = m[:, 0] + xp.log(xp.rsum(xp.exp(e - m)))
        return self._phi(lr, xp)

    def ref_grad(self, zx, zy):
        a = self.a
        lp, _ = _logsoftmax(zx, NP)
        lq, _ = _logsoftmax(zy, NP)
        lr_i, lr = _logsoftmax(a * lp + (1 - a) * lq, NP)
        rr, p, q = np.exp(lr_i), np.exp(lp), np.exp(lq)
        d = self._dphi(lr)[:, None]
        return a * d * (rr - p), (1 - a) * d * (rr - q)


class EntropyWeightedKL(Loss):
    """L = exp(-kappa*H(p)) * KL(p||q) (exact gradient through H).  Stats (l_x, l_y, E_p x, E_p y)."""

    def __init__(self, kappa=0.5):
        self.k = float(kappa)
        self.name = f"ewkl_k{self.k:g}"

    def spec(self, r, G):
        return RoundSpec(fams=[(1, 0), (0, 1)], mom_fam=[0, 0], emom=lambda xb, yb, gb, G: [xb, yb])

    def _HKw(self, g):
        lx, ly, m1, m2 = g["l"][:, 0], g["l"][:, 1], g["mu"][:, 0], g["mu"][:, 1]
        H = lx - m1
        K = (m1 - m2) - lx + ly
        return H, K, np.exp(-self.k * H)

    def value(self, G, x, y, ctx):
        H, K, w = self._HKw(G[0])
        return w * K

    def cot_block(self, G, xb, yb, gb, ctx):
        g = G[0]
        H, K, w = self._HKw(g)
        m1, m2 = g["mu"][:, 0:1], g["mu"][:, 1:2]
        p = np.exp(xb - g["l"][:, 0:1])
        q = np.exp(yb - g["l"][:, 1:2])
        gx = (w[:, None] * p) * (((xb - yb) - (m1 - m2)) + (self.k * K)[:, None] * (xb - m1))
        return gx, w[:, None] * (q - p)

    def ref_value(self, zx, zy, xp):
        lp, _ = _logsoftmax(zx, xp)
        lq, _ = _logsoftmax(zy, xp)
        p = xp.exp(lp)
        H = -xp.rsum(p * lp)
        K = xp.rsum(p * (lp - lq))
        return xp.exp(-self.k * H) * K

    def ref_grad(self, zx, zy):
        lp, _ = _logsoftmax(zx, NP)
        lq, _ = _logsoftmax(zy, NP)
        p, q = np.exp(lp), np.exp(lq)
        H = -np.sum(p * lp, axis=-1, keepdims=True)
        K = np.sum(p * (lp - lq), axis=-1, keepdims=True)
        w = np.exp(-self.k * H)
        return w * p * ((lp - lq - K) + self.k * K * (lp + H)), w * (q - p)


class MeanPenalty(Loss):
    """L = (mean_i z_i)^2 (rank-1 coordinate-mean penalty).  Stats: sum z (plain SUM).  V = 1."""
    name = "meanpen"
    V = 1

    def spec(self, r, G):
        return RoundSpec(fams=[], nsum=1, esum=lambda xb, yb, gb, G: [xb])

    def value(self, G, x, y, ctx):
        s = G[0]["c"][:, 0] / ctx["M"]
        return s * s

    def cot_block(self, G, xb, yb, gb, ctx):
        M = ctx["M"]
        g = (2.0 / (M * M)) * G[0]["c"][:, 0:1]
        return np.broadcast_to(g, xb.shape), None

    def ref_value(self, zx, zy, xp):
        s = xp.rsum(zx) / zx.shape[1]
        return s * s

    def ref_grad(self, zx, zy):
        M = zx.shape[1]
        s = np.sum(zx, axis=-1, keepdims=True)
        return np.broadcast_to(2.0 * s / M**2, zx.shape).copy(), None


class SkewJSD(Loss):
    """JSD_lam = lam*KL(p||m) + (1-lam)*KL(q||m), m = lam*p + (1-lam)*q.  Two rounds:
    round 1 (l_x, l_y); round 2 SUM of (K_p, K_q) partials in the non-negative form
    K_p = sum p*phi(log(m/p)), phi(t) = e^t - 1 - t (THM-D1 Thm 5(a)).
    xbar_only=True: q treated as a frozen teacher, round 2 carries K_p only (1 scalar) and the
    value is NOT available (only xbar)."""
    rounds = 2

    def __init__(self, lam=0.5, xbar_only=False):
        self.lam = float(lam)
        self.xo = bool(xbar_only)
        self.name = f"jsd_l{self.lam:g}" + ("_xonly" if self.xo else "")

    def _terms(self, xb, yb, g):
        lam = self.lam
        lp = xb - g["l"][:, 0:1]
        lq = yb - g["l"][:, 1:2]
        lm = np.logaddexp(math.log(lam) + lp, math.log1p(-lam) + lq)
        p, q, m = np.exp(lp), np.exp(lq), np.exp(lm)
        tp, tq = lm - lp, lm - lq
        return p, q, m, tp, tq

    @staticmethod
    def _pphi(p, m, t):
        with np.errstate(over="ignore", invalid="ignore"):
            return np.where(t > 1.0, (m - p) - p * t, p * (np.expm1(t) - t))

    def spec(self, r, G):
        if r == 0:
            return RoundSpec(fams=[(1, 0), (0, 1)])

        def esum(xb, yb, gb, G):
            p, q, m, tp, tq = self._terms(xb, yb, G[0])
            if self.xo:
                return [self._pphi(p, m, tp)]
            return [self._pphi(p, m, tp), self._pphi(q, m, tq)]
        return RoundSpec(fams=[], nsum=1 if self.xo else 2, esum=esum)

    def value(self, G, x, y, ctx):
        c = G[1]["c"]
        if self.xo:
            return np.full(c.shape[0], np.nan, dtype=c.dtype)
        return self.lam * c[:, 0] + (1.0 - self.lam) * c[:, 1]

    def cot_block(self, G, xb, yb, gb, ctx):
        lam = self.lam
        p, q, m, tp, tq = self._terms(xb, yb, G[0])
        c = G[1]["c"]
        gx = (lam * p) * (-tp - c[:, 0:1])
        if self.xo:
            return gx, None
        return gx, ((1.0 - lam) * q) * (-tq - c[:, 1:2])

    def ref_value(self, zx, zy, xp):
        lam = self.lam
        lp, _ = _logsoftmax(zx, xp)
        lq, _ = _logsoftmax(zy, xp)
        lm = xp.logmix(lp, lq, lam)
        return xp.rsum(lam * xp.exp(lp) * (lp - lm) + (1 - lam) * xp.exp(lq) * (lq - lm))

    def ref_grad(self, zx, zy):
        lam = self.lam
        lp, _ = _logsoftmax(zx, NP)
        lq, _ = _logsoftmax(zy, NP)
        lm = NP.logmix(lp, lq, lam)
        p, q = np.exp(lp), np.exp(lq)
        Kp = np.sum(p * (lp - lm), axis=-1, keepdims=True)
        Kq = np.sum(q * (lq - lm), axis=-1, keepdims=True)
        gy = (1 - lam) * q * (lq - lm - Kq)
        return lam * p * (lp - lm - Kp), (None if self.xo else gy)


LOSSES = {
    "ce": lambda target, **kw: CrossEntropy(target, **kw),
    "kl": lambda **kw: KL(),
    "rkl": lambda **kw: RevKL(),
    "chi2": lambda **kw: AlphaFamily("chi2"),
    "hellinger": lambda **kw: AlphaFamily("hellinger"),
    "tsallis": lambda alpha=0.7, **kw: AlphaFamily("tsallis", alpha),
    "amari": lambda alpha=0.3, **kw: AlphaFamily("amari", alpha),
    "renyi": lambda alpha=1.5, **kw: AlphaFamily("renyi", alpha),
    "ewkl": lambda kappa=0.5, **kw: EntropyWeightedKL(kappa),
    "meanpen": lambda **kw: MeanPenalty(),
    "jsd": lambda lam=0.5, xbar_only=False, **kw: SkewJSD(lam, xbar_only),
}


def make_loss(name, **params):
    return LOSSES[name](**params)


# ----------------------------------------------------------------------------------------------
# instrumented collectives
# ----------------------------------------------------------------------------------------------
@dataclass
class Msg:
    rnd: int
    step: int
    src: int
    dst: int
    tag: str
    k: int          # scalars per row


class Wire:
    def __init__(self, P):
        self.P = P
        self.msgs: list[Msg] = []
        self.rounds = 0
        self.collectives = []      # (round, tag, op_name, k)

    def allreduce(self, vals, op, tag, algo="butterfly"):
        P = len(vals)
        k = vals[0].shape[1]
        self.rounds += 1
        rnd = self.rounds
        self.collectives.append((rnd, tag, getattr(op, "__name__", "op"), k))
        cur = list(vals)
        if P == 1:
            return [v.copy() for v in cur]
        if algo == "butterfly" and (P & (P - 1)) == 0:
            d, step = 1, 0
            while d < P:
                for r in range(P):
                    self.msgs.append(Msg(rnd, step, r, r ^ d, tag, k))
                new = []
                for r in range(P):
                    lo, hi = min(r, r ^ d), max(r, r ^ d)
                    new.append(op(cur[lo], cur[hi]))
                cur, d, step = new, d << 1, step + 1
            return cur
        if algo in ("direct", "butterfly"):
            for r in range(P):
                for t in range(P):
                    if t != r:
                        self.msgs.append(Msg(rnd, 0, r, t, tag, k))
            outs = []
            for r in range(P):
                acc = cur[0]
                for t in range(1, P):
                    acc = op(acc, cur[t])
                outs.append(acc)
            return outs
        if algo == "star":                 # reduce to rank 0, broadcast
            for r in range(1, P):
                self.msgs.append(Msg(rnd, 0, r, 0, tag, k))
            acc = cur[0]
            for t in range(1, P):
                acc = op(acc, cur[t])
            for r in range(1, P):
                self.msgs.append(Msg(rnd, 1, 0, r, tag, k))
            return [acc.copy() for _ in range(P)]
        raise ValueError(algo)

    # per-row accounting
    def sent_per_shard(self):
        out = np.zeros(self.P, dtype=np.int64)
        for m in self.msgs:
            out[m.src] += m.k
        return out

    def recv_per_shard(self):
        out = np.zeros(self.P, dtype=np.int64)
        for m in self.msgs:
            out[m.dst] += m.k
        return out

    def total_scalars(self):
        return int(sum(m.k for m in self.msgs))

    def logical_k(self):
        """sum over collectives of the per-shard contribution k (= received result size)."""
        return int(sum(c[3] for c in self.collectives))


# ----------------------------------------------------------------------------------------------
# monoid ops (all act on (N, k) arrays; columns laid out by a RoundSpec)
# ----------------------------------------------------------------------------------------------
def _op_sum(a, b):
    return a + b


def _op_max(a, b):
    return np.maximum(a, b)


def _make_op_lse(spec):
    F, J = spec.F, spec.J
    mf = np.asarray(spec.mom_fam, dtype=np.int64)

    def op_lse(a, b):
        out = a + b                                  # correct for the plain-sum slots
        la, lb = a[:, :F], b[:, :F]
        l = np.logaddexp(la, lb)
        out[:, :F] = l
        if J:
            fin = np.isfinite(l)
            ls = np.where(fin, l, 0.0)
            wa = np.where(fin, np.exp(la - ls), 0.0)[:, mf]
            wb = np.where(fin, np.exp(lb - ls), 0.0)[:, mf]
            out[:, F:F + J] = wa * a[:, F:F + J] + wb * b[:, F:F + J]
        return out
    return op_lse


def _make_op_maxsum(spec):
    F, J = spec.F, spec.J
    mf = np.asarray(spec.mom_fam, dtype=np.int64)

    def op_maxsum(a, b):
        out = a + b
        ma, mb = a[:, :F], b[:, :F]
        m = np.maximum(ma, mb)
        fin = np.isfinite(m)
        ms = np.where(fin, m, 0.0)
        sa = np.where(fin, np.exp(ma - ms), 0.0)
        sb = np.where(fin, np.exp(mb - ms), 0.0)
        out[:, :F] = m
        out[:, F:2 * F] = sa * a[:, F:2 * F] + sb * b[:, F:2 * F]
        if J:
            out[:, 2 * F:2 * F + J] = sa[:, mf] * a[:, 2 * F:2 * F + J] + sb[:, mf] * b[:, 2 * F:2 * F + J]
        return out
    return op_maxsum


# ----------------------------------------------------------------------------------------------
# shard-local streaming kernels (O(blk) temporaries per row, never an (N, M/P) temporary)
# ----------------------------------------------------------------------------------------------
def _blocks(n, blk):
    for lo in range(0, n, blk):
        yield lo, min(n, lo + blk)


def _cap_block(u, tau):
    return u if tau is None else tau * np.tanh(u / tau)


def local_stats(spec, ux, uy, gidx, G, tau, blk, static_shift=None, dtype=np.float64):
    """Unnormalised (m, s, A, c) of one shard: s_f = sum exp(e_f - m_f), A_j = sum exp(e_f - m_f) t_j."""
    N, n = ux.shape
    F, J, K = spec.F, spec.J, spec.nsum
    dyn = static_shift is None
    m = np.full((N, F), NEG_INF, dtype=dtype) if dyn else np.tile(np.asarray(static_shift, dtype), (N, 1))
    s = np.zeros((N, F), dtype=dtype)
    A = np.zeros((N, J), dtype=dtype)
    c = np.zeros((N, K), dtype=dtype)
    mf = list(spec.mom_fam)
    for lo, hi in _blocks(n, blk):
        xb = _cap_block(ux[:, lo:hi], tau)
        yb = None if uy is None else _cap_block(uy[:, lo:hi], tau)
        gb = gidx[lo:hi]
        T = spec.emom(xb, yb, gb, G) if J else []
        for f, (a, b) in enumerate(spec.fams):
            e = _lin(a, xb, b, yb)
            if dyn:
                mn = np.maximum(m[:, f], np.max(e, axis=1))
                fin_old = np.isfinite(m[:, f])
                sc = np.where(fin_old, np.exp(np.where(fin_old, m[:, f], 0.0) - np.where(np.isfinite(mn), mn, 0.0)), 0.0)
                s[:, f] *= sc
                for j in range(J):
                    if mf[j] == f:
                        A[:, j] *= sc
                m[:, f] = mn
            ms = np.where(np.isfinite(m[:, f]), m[:, f], 0.0)
            w = np.exp(e - ms[:, None])
            s[:, f] += np.sum(w, axis=1)
            for j in range(J):
                if mf[j] == f:
                    A[:, j] += np.sum(w * T[j], axis=1)
        if K and spec.esum is not None:
            for kk, v in enumerate(spec.esum(xb, yb, gb, G)):
                c[:, kk] += np.sum(v, axis=1)
    if K and spec.psum is not None:      # O(1)-per-row point contributions on raw logits
        ctx = {"lo": int(gidx[0]) if n else 0, "hi": int(gidx[-1]) + 1 if n else 0, "tau": tau}
        for kk, v in enumerate(spec.psum(ux, None, ctx, G)):
            c[:, kk] += v
    return m, s, A, c


def _to_globals(spec, l, mu, c):
    return {"l": l, "mu": mu, "c": c}


def _lse_from(m, s, A, mf):
    pos = s > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        l = np.where(pos, np.where(np.isfinite(m), m, 0.0) + np.log(np.where(pos, s, 1.0)), NEG_INF)
        sm = s[:, mf] if len(mf) else s[:, :0]
        mu = np.where(sm > 0, A / np.where(sm > 0, sm, 1.0), 0.0) if len(mf) else A
    return l, mu


def even_bounds(M, P):
    return [(s * M) // P for s in range(P + 1)]


@dataclass
class ProtocolResult:
    value: np.ndarray
    gux: np.ndarray
    guy: np.ndarray
    wire: Wire
    values_by_shard: np.ndarray
    globals_by_shard: list


def run_protocol(loss, ux, uy=None, P=2, tau=None, mode="lse", bounds=None, algo="butterfly",
                 blk=4096, dtype=np.float64):
    ux = np.asarray(ux, dtype=dtype)
    uy = None if (uy is None or loss.V == 1) else np.asarray(uy, dtype=dtype)
    N, M = ux.shape
    bounds = even_bounds(M, P) if bounds is None else list(bounds)
    assert len(bounds) == P + 1 and bounds[0] == 0 and bounds[-1] == M
    assert all(bounds[i] <= bounds[i + 1] for i in range(P))
    if mode == "static" and tau is None:
        raise ValueError("static shift requires a softcap")
    wire = Wire(P)
    sl = [slice(bounds[s], bounds[s + 1]) for s in range(P)]
    gid = [np.arange(bounds[s], bounds[s + 1]) for s in range(P)]
    UX = [ux[:, q] for q in sl]
    UY = [None if uy is None else uy[:, q] for q in sl]
    G = [[] for _ in range(P)]
    for r in range(loss.rounds):
        specs = [loss.spec(r, G[s]) for s in range(P)]
        sp = specs[0]
        F, J, K = sp.F, sp.J, sp.nsum
        mf = list(sp.mom_fam)
        shift = None
        if mode == "static" and F:
            shift = [(abs(a) + abs(b)) * tau for (a, b) in sp.fams]
            lim = 600.0 if dtype == np.float64 else 80.0
            if max(shift) * 2 > lim:
                raise ValueError("static shift would underflow; use mode='lse'")
        loc = [local_stats(specs[s], UX[s], UY[s], gid[s], G[s], tau, blk, shift, dtype) for s in range(P)]
        tag = f"{loss.name}/r{r}"
        if F == 0 or mode == "static":
            vals = [np.concatenate([st[1], st[2], st[3]], axis=1) for st in loc]
            red = wire.allreduce(vals, _op_sum, tag + "/sum", algo)
            outs = []
            for s in range(P):
                v = red[s]
                m = np.tile(np.asarray(shift, dtype), (N, 1)) if F else v[:, :0]
                l, mu = _lse_from(m, v[:, :F], v[:, F:F + J], mf)
                outs.append(_to_globals(sp, l, mu, v[:, F + J:]))
        elif mode == "lse":
            vals = []
            for (m, s_, A, c) in loc:
                l, mu = _lse_from(m, s_, A, mf)
                vals.append(np.concatenate([l, mu, c], axis=1))
            red = wire.allreduce(vals, _make_op_lse(sp), tag + "/lse", algo)
            outs = [_to_globals(sp, v[:, :F], v[:, F:F + J], v[:, F + J:]) for v in red]
        elif mode == "maxsum":
            vals = [np.concatenate(st, axis=1) for st in loc]
            red = wire.allreduce(vals, _make_op_maxsum(sp), tag + "/maxsum", algo)
            outs = []
            for v in red:
                l, mu = _lse_from(v[:, :F], v[:, F:2 * F], v[:, 2 * F:2 * F + J], mf)
                outs.append(_to_globals(sp, l, mu, v[:, 2 * F + J:]))
        elif mode == "std":
            redm = wire.allreduce([st[0] for st in loc], _op_max, tag + "/max", algo)
            vals = []
            for s, (m, s_, A, c) in enumerate(loc):
                Mg = redm[s]
                fin = np.isfinite(m)
                sc = np.where(fin, np.exp(np.where(fin, m, 0.0) - np.where(np.isfinite(Mg), Mg, 0.0)), 0.0)
                vals.append(np.concatenate([s_ * sc, A * sc[:, mf] if J else A, c], axis=1))
            red = wire.allreduce(vals, _op_sum, tag + "/sum", algo)
            outs = []
            for s in range(P):
                v = red[s]
                l, mu = _lse_from(redm[s], v[:, :F], v[:, F:F + J], mf)
                outs.append(_to_globals(sp, l, mu, v[:, F + J:]))
        else:
            raise ValueError(mode)
        for s in range(P):
            G[s].append(outs[s])
    # local finalisation: value (where known) and cotangent of the shard's own raw logits
    vals = np.full((P, N), np.nan, dtype=dtype)
    gux = np.zeros((N, M), dtype=dtype)
    guy = None if uy is None else np.zeros((N, M), dtype=dtype)
    for s in range(P):
        lo, hi = bounds[s], bounds[s + 1]
        ctx = {"lo": lo, "hi": hi, "M": M, "tau": tau}
        vals[s] = loss.value(G[s], UX[s], None, ctx)      # (raw local logits: point access only)
        local_cotangent(loss, G[s], UX[s], UY[s], gid[s], tau, blk, ctx, gux[:, sl[s]],
                        None if guy is None else guy[:, sl[s]])
    known = ~np.isnan(vals)
    value = np.full(N, np.nan, dtype=dtype)
    for n in range(N):
        v = vals[known[:, n], n]
        if v.size:
            assert np.all(v == v[0]), "shards disagree on the value"
            value[n] = v[0]
    return ProtocolResult(value, gux, guy, wire, vals, G)


def local_cotangent(loss, G, ux, uy, gidx, tau, blk, ctx, out_x, out_y):
    n = ux.shape[1]
    for lo, hi in _blocks(n, blk):
        xb = _cap_block(ux[:, lo:hi], tau)
        yb = None if uy is None else _cap_block(uy[:, lo:hi], tau)
        gx, gy = loss.cot_block(G, xb, yb, gidx[lo:hi], ctx)
        if tau is not None:
            gx = gx * (1.0 - (xb / tau) ** 2)
            if gy is not None:
                gy = gy * (1.0 - (yb / tau) ** 2)
        out_x[:, lo:hi] = gx
        if out_y is not None and gy is not None:
            out_y[:, lo:hi] = gy


# ----------------------------------------------------------------------------------------------
# single-node reference
# ----------------------------------------------------------------------------------------------
def reference_value(loss, ux, uy, tau, xp=NP):
    zx = softcap(ux, tau, xp)
    zy = None if (uy is None or loss.V == 1) else softcap(uy, tau, xp)
    return loss.ref_value(zx, zy, xp)


def reference(loss, ux, uy, tau):
    """binary64 dense value and closed-form gradient w.r.t. the raw logits."""
    ux = np.asarray(ux, dtype=np.float64)
    zx = softcap(ux, tau)
    zy = None if (uy is None or loss.V == 1) else softcap(np.asarray(uy, dtype=np.float64), tau)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        val = loss.ref_value(zx, zy, NP)
    gx, gy = loss.ref_grad(zx, zy)
    if tau is not None:
        gx = gx * (1.0 - (zx / tau) ** 2)
        if gy is not None:
            gy = gy * (1.0 - (zy / tau) ** 2)
    return val, gx, gy


# ----------------------------------------------------------------------------------------------
# analytic communication model (verified against Wire in the tests / bench)
# ----------------------------------------------------------------------------------------------
def round_shapes(loss):
    """[(F, J, K)] per round, from the spec (the spec's shape never depends on data)."""
    out, G = [], []
    for r in range(loss.rounds):
        sp = loss.spec(r, G)
        out.append((sp.F, sp.J, sp.nsum))
        G.append(None)
    return out


def wire_model(loss, P, mode="lse", algo="butterfly"):
    coll = []                              # list of k per collective
    for (F, J, K) in round_shapes(loss):
        if F == 0 or mode in ("lse", "static"):
            coll.append(F + J + K)
        elif mode == "maxsum":
            coll.append(2 * F + J + K)
        elif mode == "std":
            coll += [F, F + J + K]
        else:
            raise ValueError(mode)
    rounds = len(coll)
    ksum = int(sum(coll))
    pow2 = P > 1 and (P & (P - 1)) == 0
    if P == 1:
        per_shard = total = 0
        steps = 0
    elif algo == "butterfly" and pow2:
        L = int(round(math.log2(P)))
        per_shard, total, steps = ksum * L, P * ksum * L, rounds * L
    elif algo in ("direct", "butterfly"):
        per_shard, total, steps = ksum * (P - 1), P * ksum * (P - 1), rounds
    elif algo == "star":
        per_shard, total, steps = None, 2 * ksum * (P - 1), 2 * rounds
    else:
        raise ValueError(algo)
    return {"loss": loss.name, "mode": mode, "algo": algo, "P": P,
            "rounds": rounds if P > 1 else 0, "rounds_logical": rounds,
            "k_per_collective": coll, "k_logical": ksum,
            "sent_per_shard": per_shard, "recv_per_shard": per_shard,
            "total_wire_per_row": total, "latency_steps": steps}


def naive_gather_model(loss, P, M):
    """Gather-to-root: root receives V*(P-1)*M/P (even split) logits per row, computes, scatters
    the V*(P-1)*M/P cotangent entries back.  All-gather variant: every shard receives V*(P-1)*M/P."""
    V = loss.V
    up = V * (M - M // P) if P > 1 else 0
    return {"rounds": 2 if P > 1 else 0, "root_recv_per_row": up, "root_send_per_row": up,
            "total_wire_per_row": 2 * up, "allgather_recv_per_shard": up,
            "allgather_total_per_row": V * (P - 1) * M if P > 1 else 0}


# ----------------------------------------------------------------------------------------------
# op counting (ndarray subclass hooking every ufunc call)
# ----------------------------------------------------------------------------------------------
_TRANS = {"exp", "log", "expm1", "log1p", "tanh", "logaddexp"}


class CountArr(np.ndarray):
    counter = {"flop": 0, "trans": 0}

    def __array_ufunc__(self, ufunc, method, *inputs, out=None, **kw):
        args = [i.view(np.ndarray) if isinstance(i, CountArr) else i for i in inputs]
        if out is not None:
            kw["out"] = tuple(o.view(np.ndarray) if isinstance(o, CountArr) else o for o in out)
        res = getattr(ufunc, method)(*args, **kw)
        n = int(np.size(res)) if method == "__call__" else int(np.size(args[0]))
        if method == "reduce" or method == "__call__":
            CountArr.counter["trans" if ufunc.__name__ in _TRANS else "flop"] += n
        if out is not None:
            return out[0] if len(out) == 1 else out
        return res.view(CountArr) if isinstance(res, np.ndarray) else res


def count_ops(fn):
    CountArr.counter = {"flop": 0, "trans": 0}
    fn()
    return dict(CountArr.counter)


# ----------------------------------------------------------------------------------------------
# crossover guard: P = 1 -> local dense path; tiny M -> all-gather; else the statistic protocol
# ----------------------------------------------------------------------------------------------
def cost_model(loss, P, M, N, alpha_s=5e-6, beta_s=4e-10, mode="lse"):
    """alpha-beta time model of the collectives only (per call, N rows).  Returns per-path dicts."""
    if P == 1:
        return {"local": {"time": 0.0, "rounds": 0, "recv_per_shard_row": 0, "passes": 1}}
    L = math.ceil(math.log2(P))
    wm = wire_model(loss, P, mode)
    recv_ag = loss.V * (M - M // P)                 # largest shard (even split), recursive doubling
    prot = {"time": wm["latency_steps"] * alpha_s + beta_s * N * wm["recv_per_shard"],
            "rounds": wm["rounds"], "recv_per_shard_row": wm["recv_per_shard"],
            "passes": loss.rounds + 1}
    ag = {"time": L * alpha_s + beta_s * N * recv_ag, "rounds": 1,
          "recv_per_shard_row": recv_ag, "passes": 1}
    return {"protocol": prot, "allgather": ag}


def plan(loss, P, M, N, **kw):
    c = cost_model(loss, P, M, N, **kw)
    best = min(c, key=lambda k: (c[k]["time"], c[k]["passes"]))
    return best, c


def run_auto(loss, ux, uy=None, P=2, tau=None, bounds=None, blk=4096, **kw):
    """Guarded entry point: never slower (in the model) than the cheaper of all-gather / protocol,
    and for P = 1 exactly the single-node path (no communication, one sweep)."""
    N, M = np.shape(ux)
    choice, _ = plan(loss, P, M, N, **kw)
    if choice == "protocol":
        return choice, run_protocol(loss, ux, uy, P=P, tau=tau, bounds=bounds, blk=blk)
    bounds = even_bounds(M, P) if bounds is None else list(bounds)
    wire = Wire(P)
    if P > 1:                                       # one all-gather round of the raw logit slices
        wire.rounds = 1
        for s in range(P):
            k = loss.V * (bounds[s + 1] - bounds[s])
            for t in range(P):
                if t != s and k:
                    wire.msgs.append(Msg(1, 0, s, t, "allgather", k))
    v, gx, gy = reference(loss, ux, uy, tau)
    return choice, ProtocolResult(v, gx, gy, wire, np.tile(v, (P, 1)), [])
