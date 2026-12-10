"""
Gate-2 machine verification for THM-D1 (theorems/THM-D1-streaming-divergence-monoids.md).

Streaming (O(1) workspace in the coordinate dimension M) evaluation of divergences between two
softcapped-softmax laws from additive statistics  Sigma = sum_i T(x_i, y_i),  loss = F(Sigma),
and their exact cotangents by "k broadcast scalars + one more streaming pass".

Run:  python -m pytest verify/test_thm_d1_streaming_divergence_monoids.py -q
      python verify/test_thm_d1_streaming_divergence_monoids.py     # regenerates the complexity JSON
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from float_formats import matmul_1_8_7_acc32, rn_1_8_7  # noqa: E402

JSON_PATH = ROOT / "benchmarks" / "d1_streaming" / "thm_d1_complexity.json"
SIZES = (1024, 2048, 4096, 8192, 16384, 32768)
f32 = np.float32


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def phi(v):
    """phi(v) = e^v - 1 - v >= 0, evaluated without cancellation for small |v|."""
    v = np.asarray(v)
    small = np.abs(v) < 1e-2
    series = v * v * (0.5 + v * (1.0 / 6 + v * (1.0 / 24 + v * (1.0 / 120 + v / 720))))
    return np.where(small, series, np.expm1(np.where(small, 0.0, v)) - v)


# ======================================================================================
# One-pass targets:  T (N, blk, k),  dT/dx, dT/dy,  F (N,),  grad F (N, k)
# ======================================================================================
class KL:
    """KL(p||q).  T = (e^x, e^y, (x-y) e^x),  F = S3/S1 - log S1 + log S2."""
    name, k = "KL(p||q)", 3

    def T(self, x, y, idx):
        ex = np.exp(x)
        return np.stack([ex, np.exp(y), (x - y) * ex], -1)

    def dT(self, x, y, idx):
        ex, ey, z = np.exp(x), np.exp(y), np.zeros_like(x)
        return np.stack([ex, z, (1 + x - y) * ex], -1), np.stack([z, ey, -ex], -1)

    def F(self, S):
        return S[..., 2] / S[..., 0] - np.log(S[..., 0]) + np.log(S[..., 1])

    def gradF(self, S):
        return np.stack([-S[..., 2] / S[..., 0] ** 2 - 1 / S[..., 0], 1 / S[..., 1], 1 / S[..., 0]], -1)

    def dense(self, x, y, idx):
        lp = x - np.log(np.sum(np.exp(x), -1, keepdims=True))
        lq = y - np.log(np.sum(np.exp(y), -1, keepdims=True))
        return np.sum(np.exp(lp) * (lp - lq), -1)


class ReverseKL(KL):
    """KL(q||p).  T = (e^x, e^y, (y-x) e^y)."""
    name = "KL(q||p)"

    def T(self, x, y, idx):
        ey = np.exp(y)
        return np.stack([np.exp(x), ey, (y - x) * ey], -1)

    def dT(self, x, y, idx):
        ex, ey, z = np.exp(x), np.exp(y), np.zeros_like(x)
        return np.stack([ex, z, -ey], -1), np.stack([z, ey, (1 + y - x) * ey], -1)

    def F(self, S):
        return S[..., 2] / S[..., 1] - np.log(S[..., 1]) + np.log(S[..., 0])

    def gradF(self, S):
        return np.stack([1 / S[..., 0], -S[..., 2] / S[..., 1] ** 2 - 1 / S[..., 1], 1 / S[..., 1]], -1)

    def dense(self, x, y, idx):
        return KL.dense(self, y, x, idx)


class Jeffreys:
    """KL(p||q) + KL(q||p) = E_p[x-y] - E_q[x-y].  T = (e^x, e^y, (x-y) e^x, (x-y) e^y): the log-partition terms cancel."""
    name, k = "Jeffreys", 4

    def T(self, x, y, idx):
        ex, ey = np.exp(x), np.exp(y)
        return np.stack([ex, ey, (x - y) * ex, (x - y) * ey], -1)

    def dT(self, x, y, idx):
        ex, ey, z = np.exp(x), np.exp(y), np.zeros_like(x)
        return np.stack([ex, z, (1 + x - y) * ex, ey], -1), np.stack([z, ey, -ex, (x - y - 1) * ey], -1)

    def F(self, S):
        return S[..., 2] / S[..., 0] - S[..., 3] / S[..., 1]

    def gradF(self, S):
        return np.stack([-S[..., 2] / S[..., 0] ** 2, S[..., 3] / S[..., 1] ** 2, 1 / S[..., 0], -1 / S[..., 1]], -1)

    def dense(self, x, y, idx):
        return KL().dense(x, y, idx) + KL().dense(y, x, idx)


class GeometricJS:
    """Geometric-mean Jensen-Shannon (Nielsen 2019): (1-a) KL(p||G) + a KL(q||G),  G ~ p^(1-a) q^a.
    = a (1-a) Jeffreys(p, q) + log sum_i p_i^(1-a) q_i^a:  ONE pass, k = 5 -- unlike the arithmetic-mean JSD."""
    k = 5

    def __init__(self, a):
        self.a = a
        self.name = f"geometric-JS(a={a})"

    def T(self, x, y, idx):
        a, ex, ey = self.a, np.exp(x), np.exp(y)
        return np.stack([ex, ey, np.exp((1 - a) * x + a * y), (x - y) * ex, (x - y) * ey], -1)

    def dT(self, x, y, idx):
        a, ex, ey, z = self.a, np.exp(x), np.exp(y), np.zeros_like(x)
        e3 = np.exp((1 - a) * x + a * y)
        return (np.stack([ex, z, (1 - a) * e3, (1 + x - y) * ex, ey], -1),
                np.stack([z, ey, a * e3, -ex, (x - y - 1) * ey], -1))

    def F(self, S):
        a = self.a
        S1, S2, S3, S4, S5 = (S[..., j] for j in range(5))
        return a * (1 - a) * (S4 / S1 - S5 / S2) - (1 - a) * np.log(S1) - a * np.log(S2) + np.log(S3)

    def gradF(self, S):
        a = self.a
        S1, S2, S3, S4, S5 = (S[..., j] for j in range(5))
        c = a * (1 - a)
        return np.stack([-c * S4 / S1 ** 2 - (1 - a) / S1, c * S5 / S2 ** 2 - a / S2, 1 / S3, c / S1, -c / S2], -1)

    def dense(self, x, y, idx):
        a = self.a
        lp = x - np.log(np.sum(np.exp(x), -1, keepdims=True))
        lq = y - np.log(np.sum(np.exp(y), -1, keepdims=True))
        lg = (1 - a) * lp + a * lq
        lg = lg - np.log(np.sum(np.exp(lg), -1, keepdims=True))
        return (1 - a) * np.sum(np.exp(lp) * (lp - lg), -1) + a * np.sum(np.exp(lq) * (lq - lg), -1)


class Alpha:
    """alpha-family through A = sum p^alpha q^(1-alpha) = S3 S1^-alpha S2^(alpha-1),  T3 = exp(alpha x + (1-alpha) y)."""
    k = 3

    def __init__(self, alpha, kind):
        self.alpha, self.kind = alpha, kind
        self.name = f"{kind}(alpha={alpha})"

    def T(self, x, y, idx):
        a = self.alpha
        return np.stack([np.exp(x), np.exp(y), np.exp(a * x + (1 - a) * y)], -1)

    def dT(self, x, y, idx):
        a = self.alpha
        ex, ey, e3, z = np.exp(x), np.exp(y), np.exp(a * x + (1 - a) * y), np.zeros_like(x)
        return np.stack([ex, z, a * e3], -1), np.stack([z, ey, (1 - a) * e3], -1)

    def _A(self, S):
        a = self.alpha
        return S[..., 2] * S[..., 0] ** (-a) * S[..., 1] ** (a - 1)

    def _outer(self, A):
        a = self.alpha
        return {"renyi": (np.log(A) / (a - 1), 1 / (A * (a - 1))),
                "tsallis": ((A - 1) / (a - 1), 1 / (a - 1) + 0 * A),
                "amari": ((1 - A) / (a * (1 - a)), -1 / (a * (1 - a)) + 0 * A),
                "hellinger2": (1 - A, -1 + 0 * A),
                "chi2": (A - 1, 1 + 0 * A)}[self.kind]

    def F(self, S):
        return self._outer(self._A(S))[0]

    def gradF(self, S):
        a, A = self.alpha, self._A(S)
        dA = A[..., None] * np.stack([-a / S[..., 0], (a - 1) / S[..., 1], 1 / S[..., 2]], -1)
        return self._outer(A)[1][..., None] * dA

    def dense(self, x, y, idx):
        a = self.alpha
        p = np.exp(x) / np.sum(np.exp(x), -1, keepdims=True)
        q = np.exp(y) / np.sum(np.exp(y), -1, keepdims=True)
        return self._outer(np.sum(p ** a * q ** (1 - a), -1))[0]


class EntropyWeightedKL:
    """L = exp(-kappa H(p)) KL(p||q).  T = (e^x, e^y, x e^x, y e^x): the coupling of H(p) to all M coordinates
    is carried by the 4 broadcast scalars grad F."""
    k = 4

    def __init__(self, kappa):
        self.kappa = kappa
        self.name = f"exp(-{kappa} H(p)) KL(p||q)"

    def T(self, x, y, idx):
        ex = np.exp(x)
        return np.stack([ex, np.exp(y), x * ex, y * ex], -1)

    def dT(self, x, y, idx):
        ex, ey, z = np.exp(x), np.exp(y), np.zeros_like(x)
        return np.stack([ex, z, (1 + x) * ex, y * ex], -1), np.stack([z, ey, z, ex], -1)

    def _HK(self, S):
        S1, S2, S3, S4 = (S[..., j] for j in range(4))
        return np.log(S1) - S3 / S1, (S3 - S4) / S1 - np.log(S1) + np.log(S2)

    def F(self, S):
        H, K = self._HK(S)
        return np.exp(-self.kappa * H) * K

    def gradF(self, S):
        S1, S2, S3, S4 = (S[..., j] for j in range(4))
        H, K = self._HK(S)
        z = np.zeros_like(S1)
        dH = np.stack([1 / S1 + S3 / S1 ** 2, z, -1 / S1, z], -1)
        dK = np.stack([-(S3 - S4) / S1 ** 2 - 1 / S1, 1 / S2, 1 / S1, -1 / S1], -1)
        return np.exp(-self.kappa * H)[..., None] * (dK - self.kappa * K[..., None] * dH)

    def dense(self, x, y, idx):
        lp = x - np.log(np.sum(np.exp(x), -1, keepdims=True))
        lq = y - np.log(np.sum(np.exp(y), -1, keepdims=True))
        p = np.exp(lp)
        return np.exp(self.kappa * np.sum(p * lp, -1)) * np.sum(p * (lp - lq), -1)


class EntropyWeightedRenyi:
    """L = exp(-kappa H(p)) Renyi_alpha(p||q).  T = (e^x, e^y, exp(alpha x + (1-alpha) y), x e^x)."""
    k = 4

    def __init__(self, kappa, alpha):
        self.kappa, self.alpha = kappa, alpha
        self.name = f"exp(-{kappa} H(p)) Renyi_{alpha}"

    def T(self, x, y, idx):
        a, ex = self.alpha, np.exp(x)
        return np.stack([ex, np.exp(y), np.exp(a * x + (1 - a) * y), x * ex], -1)

    def dT(self, x, y, idx):
        a = self.alpha
        ex, ey, e3, z = np.exp(x), np.exp(y), np.exp(a * x + (1 - a) * y), np.zeros_like(x)
        return np.stack([ex, z, a * e3, (1 + x) * ex], -1), np.stack([z, ey, (1 - a) * e3, z], -1)

    def _parts(self, S):
        a = self.alpha
        S1, S2, S3, S4 = (S[..., j] for j in range(4))
        H = np.log(S1) - S4 / S1
        R = (np.log(S3) - a * np.log(S1) + (a - 1) * np.log(S2)) / (a - 1)
        return H, R

    def F(self, S):
        H, R = self._parts(S)
        return np.exp(-self.kappa * H) * R

    def gradF(self, S):
        a = self.alpha
        S1, S2, S3, S4 = (S[..., j] for j in range(4))
        H, R = self._parts(S)
        z = np.zeros_like(S1)
        dH = np.stack([1 / S1 + S4 / S1 ** 2, z, z, -1 / S1], -1)
        dR = np.stack([-a / S1, (a - 1) / S2, 1 / S3, z], -1) / (a - 1)
        return np.exp(-self.kappa * H)[..., None] * (dR - self.kappa * R[..., None] * dH)

    def dense(self, x, y, idx):
        a = self.alpha
        lp = x - np.log(np.sum(np.exp(x), -1, keepdims=True))
        lq = y - np.log(np.sum(np.exp(y), -1, keepdims=True))
        p = np.exp(lp)
        return np.exp(self.kappa * np.sum(p * lp, -1)) * np.log(np.sum(np.exp(a * lp + (1 - a) * lq), -1)) / (a - 1)


class AnchorKL:
    """Decoupled-anchor law: P(m0) = sigmoid(x_m0); the other coordinates carry (1 - pi) softmax(x restricted to i != m0).
    Monoid element = (masked sums S1, S2, S3 over i != m0, masked sums x_m0, y_m0): valid for any block, with or without m0."""
    k = 5

    def __init__(self, m0):
        self.m0 = m0
        self.name = f"anchor-KL(m0={m0})"

    def T(self, x, y, idx):
        anc = (idx == self.m0)
        ex = np.where(anc, 0.0, np.exp(x))
        ey = np.where(anc, 0.0, np.exp(y))
        return np.stack([ex, ey, (x - y) * ex, np.where(anc, x, 0.0), np.where(anc, y, 0.0)], -1)

    def dT(self, x, y, idx):
        anc = (idx == self.m0) & np.ones(x.shape, bool)
        ex = np.where(anc, 0.0, np.exp(x))
        ey = np.where(anc, 0.0, np.exp(y))
        z, one = np.zeros_like(x), anc.astype(x.dtype)
        return (np.stack([ex, z, (1 + x - y) * ex, one, z], -1), np.stack([z, ey, -ex, z, one], -1))

    def F(self, S):
        S1, S2, S3, a, b = (S[..., j] for j in range(5))
        pp, pq = sigmoid(a), sigmoid(b)
        bern = pp * (np.log(pp) - np.log(pq)) + (1 - pp) * (np.log(1 - pp) - np.log(1 - pq))
        return bern + (1 - pp) * (S3 / S1 - np.log(S1) + np.log(S2))

    def gradF(self, S):
        S1, S2, S3, a, b = (S[..., j] for j in range(5))
        pp, pq = sigmoid(a), sigmoid(b)
        Kc = S3 / S1 - np.log(S1) + np.log(S2)
        return np.stack([(1 - pp) * (-S3 / S1 ** 2 - 1 / S1), (1 - pp) / S2, (1 - pp) / S1,
                         pp * (1 - pp) * (a - b) - pp * (1 - pp) * Kc, pq - pp], -1)

    def dense(self, x, y, idx):
        anc = (idx == self.m0)
        pp, pq = sigmoid(x[..., self.m0]), sigmoid(y[..., self.m0])
        ex, ey = np.where(anc, 0.0, np.exp(x)), np.where(anc, 0.0, np.exp(y))
        p = np.where(anc, pp[..., None], (1 - pp)[..., None] * ex / np.sum(ex, -1, keepdims=True))
        q = np.where(anc, pq[..., None], (1 - pq)[..., None] * ey / np.sum(ey, -1, keepdims=True))
        return np.sum(p * (np.log(p) - np.log(q)), -1)


class AnchorRenyi:
    """Renyi_alpha between two decoupled-anchor laws.  A = pi_p^a pi_q^(1-a) + (1-pi_p)^a (1-pi_q)^(1-a) A'."""
    k = 5

    def __init__(self, m0, alpha):
        self.m0, self.alpha = m0, alpha
        self.name = f"anchor-Renyi_{alpha}(m0={m0})"

    def T(self, x, y, idx):
        a, anc = self.alpha, (idx == self.m0)
        return np.stack([np.where(anc, 0.0, np.exp(x)), np.where(anc, 0.0, np.exp(y)),
                         np.where(anc, 0.0, np.exp(a * x + (1 - a) * y)), np.where(anc, x, 0.0), np.where(anc, y, 0.0)], -1)

    def dT(self, x, y, idx):
        a = self.alpha
        anc = (idx == self.m0) & np.ones(x.shape, bool)
        ex, ey = np.where(anc, 0.0, np.exp(x)), np.where(anc, 0.0, np.exp(y))
        e3 = np.where(anc, 0.0, np.exp(a * x + (1 - a) * y))
        z, one = np.zeros_like(x), anc.astype(x.dtype)
        return np.stack([ex, z, a * e3, one, z], -1), np.stack([z, ey, (1 - a) * e3, z, one], -1)

    def _A(self, S):
        a = self.alpha
        S1, S2, S3, xa, ya = (S[..., j] for j in range(5))
        pp, pq = sigmoid(xa), sigmoid(ya)
        Ar = S3 * S1 ** (-a) * S2 ** (a - 1)
        return pp ** a * pq ** (1 - a) + (1 - pp) ** a * (1 - pq) ** (1 - a) * Ar

    def F(self, S):
        return np.log(self._A(S)) / (self.alpha - 1)

    def gradF(self, S):
        # closed form via the chain rule; checked against complex-step in test_closed_form_gradients
        a = self.alpha
        S1, S2, S3, xa, ya = (S[..., j] for j in range(5))
        pp, pq = sigmoid(xa), sigmoid(ya)
        Ar = S3 * S1 ** (-a) * S2 ** (a - 1)
        c = (1 - pp) ** a * (1 - pq) ** (1 - a)
        A = pp ** a * pq ** (1 - a) + c * Ar
        dA = np.stack([c * Ar * (-a / S1), c * Ar * (a - 1) / S2, c * Ar / S3,
                       a * pp ** a * pq ** (1 - a) * (1 - pp) - a * c * Ar * pp,
                       (1 - a) * pp ** a * pq ** (1 - a) * (1 - pq) - (1 - a) * c * Ar * pq], -1)
        return dA / (A * (a - 1))[..., None]

    def dense(self, x, y, idx):
        a, anc = self.alpha, (idx == self.m0)
        pp, pq = sigmoid(x[..., self.m0]), sigmoid(y[..., self.m0])
        ex, ey = np.where(anc, 0.0, np.exp(x)), np.where(anc, 0.0, np.exp(y))
        p = np.where(anc, pp[..., None], (1 - pp)[..., None] * ex / np.sum(ex, -1, keepdims=True))
        q = np.where(anc, pq[..., None], (1 - pq)[..., None] * ey / np.sum(ey, -1, keepdims=True))
        return np.log(np.sum(p ** a * q ** (1 - a), -1)) / (a - 1)


ONE_PASS_TARGETS = [
    KL(), ReverseKL(), Jeffreys(), GeometricJS(0.3), Alpha(0.5, "renyi"), Alpha(2.0, "renyi"), Alpha(0.3, "tsallis"), Alpha(0.7, "amari"),
    Alpha(0.5, "hellinger2"), Alpha(2.0, "chi2"), EntropyWeightedKL(0.7), EntropyWeightedRenyi(0.4, 0.6),
    AnchorKL(m0=37), AnchorRenyi(m0=37, alpha=0.5),
]


def jsd_dense(x, y, lam):
    p = np.exp(x) / np.sum(np.exp(x), -1, keepdims=True)
    q = np.exp(y) / np.sum(np.exp(y), -1, keepdims=True)
    m = lam * p + (1 - lam) * q
    return lam * np.sum(p * (np.log(p) - np.log(m)), -1) + (1 - lam) * np.sum(q * (np.log(q) - np.log(m)), -1)


# ======================================================================================
# Model:  u^p = (W0 + alpha B A) h^p + b^p,  x = tau tanh(u^p/tau);   u^q = Wq h^q + b^q,  y = tau tanh(u^q/tau)
# ======================================================================================
def make_problem(seed=0, N=5, M=1000, d=12, r=3, tau=5.0, alpha=0.5, close=1.0):
    rng = np.random.default_rng(seed)
    P = dict(hp=rng.standard_normal((N, d)), W0=rng.standard_normal((M, d)) * 0.6, B=rng.standard_normal((M, r)) * 0.5,
             A=rng.standard_normal((r, d)) * 0.5, bp=rng.standard_normal(M) * 0.3, alpha=alpha, tau=tau)
    P["hq"] = P["hp"] + close * 0.5 * rng.standard_normal((N, d))
    P["Wq"] = P["W0"] + close * 0.2 * rng.standard_normal((M, d))
    P["bq"] = P["bp"] + close * 0.3 * rng.standard_normal(M)
    return P


class Meter:
    """Tracks the largest number of logits alive at once (workspace in M) and the number of logit evaluations."""

    def __init__(self):
        self.peak = 0
        self.logit_evals = 0

    def note(self, arr):
        self.peak = max(self.peak, arr.size)
        self.logit_evals += arr.size


def block_logits(P, sl, hpA=None):
    """x, y for the coordinate block sl: never more than N x |block| numbers."""
    tau = P["tau"]
    if hpA is None:
        hpA = P["hp"] @ P["A"].T
    up = P["hp"] @ P["W0"][sl].T + P["alpha"] * (hpA @ P["B"][sl].T) + P["bp"][sl]
    uq = P["hq"] @ P["Wq"][sl].T + P["bq"][sl]
    return tau * np.tanh(up / tau), tau * np.tanh(uq / tau)


def dense_xy(P):
    return block_logits(P, slice(None))


def blocks(M, blk, lo=0, hi=None):
    hi = M if hi is None else hi
    for s in range(lo, hi, blk):
        yield slice(s, min(s + blk, hi))


def stream_forward(target, P, blk, lo=0, hi=None, meter=None):
    """One streaming pass: Sigma (N, k). Coordinates lo..hi (a shard) in blocks of blk."""
    M = P["W0"].shape[0]
    hpA = P["hp"] @ P["A"].T
    S = np.zeros((P["hp"].shape[0], target.k))
    for sl in blocks(M, blk, lo, hi):
        x, y = block_logits(P, sl, hpA)
        if meter:
            meter.note(x)
        S += target.T(x, y, np.arange(sl.start, sl.stop)).sum(axis=1)
    return S


def stream_backward(target, P, blk, S, meter=None):
    """Second streaming pass with the k broadcast scalars g = grad F(Sigma).  Total loss = sum over rows of F."""
    M, d = P["W0"].shape
    N, r = P["hp"].shape[0], P["B"].shape[1]
    tau, al = P["tau"], P["alpha"]
    g = target.gradF(S)                                    # (N, k)
    hpA = P["hp"] @ P["A"].T                               # (N, r)
    out = dict(W0=np.zeros((M, d)), B=np.zeros((M, r)), bp=np.zeros(M), hp=np.zeros((N, d)), hq=np.zeros((N, d)))
    R = np.zeros((N, r))                                   # sum_i ubar_i B_i  (accumulator behind Abar and hbar)
    for sl in blocks(M, blk):
        x, y = block_logits(P, sl, hpA)
        if meter:
            meter.note(x)
        dTx, dTy = target.dT(x, y, np.arange(sl.start, sl.stop))
        ubar = np.einsum("nk,nik->ni", g, dTx) * (1 - (x / tau) ** 2)
        vbar = np.einsum("nk,nik->ni", g, dTy) * (1 - (y / tau) ** 2)
        out["bp"][sl] = ubar.sum(0)
        out["W0"][sl] = ubar.T @ P["hp"]
        out["B"][sl] = al * (ubar.T @ hpA)
        out["hp"] += ubar @ P["W0"][sl]
        R += ubar @ P["B"][sl]
        out["hq"] += vbar @ P["Wq"][sl]
    out["hp"] += al * (R @ P["A"])
    out["A"] = al * (R.T @ P["hp"])
    return out


def total_loss_dense(target, P):
    x, y = dense_xy(P)
    return np.sum(target.dense(x, y, np.arange(x.shape[-1])))


def complex_step_dir(lossfun, P, key, V, h=1e-30):
    Pc = dict(P)
    Pc[key] = P[key].astype(np.complex128) + 1j * h * V
    return float(np.imag(lossfun(Pc)) / h)


GRAD_KEYS = ("hp", "W0", "B", "A", "bp", "hq")


def check_gradients(lossfun, grads, P, rng, n_dir=3):
    worst = 0.0
    for key in GRAD_KEYS:
        scale = max(1.0, float(np.linalg.norm(grads[key])))
        for _ in range(n_dir):
            V = rng.standard_normal(P[key].shape)
            V /= np.linalg.norm(V)
            worst = max(worst, abs(complex_step_dir(lossfun, P, key, V) - float(np.sum(grads[key] * V))) / scale)
        flat = rng.integers(0, P[key].size, size=3)        # a few single entries as well
        for f in flat:
            V = np.zeros(P[key].size)
            V[f] = 1.0
            V = V.reshape(P[key].shape)
            worst = max(worst, abs(complex_step_dir(lossfun, P, key, V) - float(grads[key].flat[f])) / scale)
    return worst


# ======================================================================================
# 1. Forward: streaming == dense (binary64), any block size, non-divisible M
# ======================================================================================
@pytest.mark.parametrize("target", ONE_PASS_TARGETS, ids=lambda t: t.name)
def test_streaming_forward_matches_dense(target):
    P = make_problem(seed=1, M=1000)
    x, y = dense_xy(P)
    ref = target.dense(x, y, np.arange(1000))
    for blk in (1, 7, 128, 999, 1000, 4096):
        meter = Meter()
        got = target.F(stream_forward(target, P, blk, meter=meter))
        assert np.max(np.abs(got - ref)) < 1e-11, (target.name, blk)
        assert meter.peak <= P["hp"].shape[0] * min(blk, 1000)          # never more than N x blk logits alive
        assert meter.logit_evals == P["hp"].shape[0] * 1000             # exactly one pass


# ======================================================================================
# 2. Backward: k broadcast scalars + one streaming pass == exact gradient (complex-step)
# ======================================================================================
@pytest.mark.parametrize("target", ONE_PASS_TARGETS, ids=lambda t: t.name)
def test_streaming_backward_matches_complex_step(target):
    P = make_problem(seed=2, M=331, N=4, d=9, r=3)
    rng = np.random.default_rng(3)
    S = stream_forward(target, P, 64)
    meter = Meter()
    grads = stream_backward(target, P, 64, S, meter=meter)
    assert meter.peak <= 4 * 64 and meter.logit_evals == 4 * 331       # second pass, O(N blk) logits alive
    worst = check_gradients(lambda Q: total_loss_dense(target, Q), grads, P, rng)
    assert worst < 1e-11, (target.name, worst)
    # softmax shift invariance: the per-row sum of xbar vanishes, i.e. <g, sum_i dT/dx> = 0 for the non-anchor targets
    if not isinstance(target, (AnchorKL, AnchorRenyi)):
        x, y = dense_xy(P)
        dTx, dTy = target.dT(x, y, np.arange(331))
        g = target.gradF(S)
        assert np.max(np.abs(np.einsum("nk,nik->n", g, dTx))) < 1e-12
        assert np.max(np.abs(np.einsum("nk,nik->n", g, dTy))) < 1e-12


@pytest.mark.parametrize("target", ONE_PASS_TARGETS, ids=lambda t: t.name)
def test_closed_form_gradients(target):
    """grad F and dT against complex-step differentiation of F and T themselves."""
    rng = np.random.default_rng(4)
    x = rng.uniform(-3, 3, (3, 50))
    y = rng.uniform(-3, 3, (3, 50))
    idx = np.arange(50)
    S = target.T(x, y, idx).sum(1)
    g = target.gradF(S)
    h = 1e-30
    for j in range(target.k):
        Sc = S.astype(complex)
        Sc[:, j] += 1j * h
        assert np.max(np.abs(np.imag(target.F(Sc)) / h - g[:, j])) < 1e-12 * max(1.0, np.max(np.abs(g)))
    dTx, dTy = target.dT(x, y, idx)
    assert np.max(np.abs(np.imag(target.T(x + 1j * h, y.astype(complex), idx)) / h - dTx)) < 1e-12 * np.max(np.abs(dTx))
    assert np.max(np.abs(np.imag(target.T(x.astype(complex), y + 1j * h, idx)) / h - dTy)) < 1e-12 * np.max(np.abs(dTy))


# ======================================================================================
# 3. Monoid laws and shard merging (inter-shard wire = k scalars per row and shard)
# ======================================================================================
@pytest.mark.parametrize("target", [KL(), EntropyWeightedKL(0.7), AnchorKL(m0=37)], ids=lambda t: t.name)
def test_monoid_laws_and_shard_merge(target):
    P = make_problem(seed=5, M=1000)
    rng = np.random.default_rng(6)
    full = stream_forward(target, P, 128)
    for nshard in (2, 4, 8):
        cuts = np.sort(rng.choice(np.arange(1, 1000), nshard - 1, replace=False))
        edges = [0, *cuts.tolist(), 1000]
        parts = [stream_forward(target, P, 61, lo=edges[i], hi=edges[i + 1]) for i in range(nshard)]
        assert all(p.shape == (5, target.k) for p in parts)             # wire: k scalars per row per shard
        order = rng.permutation(nshard)
        merged = np.zeros_like(full)
        for i in order:                                                # commutative, any order
            merged = merged + parts[i]
        assert np.max(np.abs(merged - full) / np.abs(full).max()) < 1e-13
        left = (parts[0] + parts[1]) + sum(parts[2:], np.zeros_like(full))
        right = parts[0] + (parts[1] + sum(parts[2:], np.zeros_like(full)))
        assert np.max(np.abs(left - right) / np.abs(full).max()) < 1e-13   # associative up to rounding
        assert np.max(np.abs(target.F(merged) - target.F(full))) < 1e-11
    empty = stream_forward(target, P, 128, lo=10, hi=10)
    assert np.all(empty == 0)                                          # identity element


def test_single_round_shard_protocol_deferred_linear_hbar():
    """hbar and the accumulator behind Abar are linear in g = grad F(Sigma): each shard can accumulate the k streams
    sum_i c_i dT_k/dx(x_i,y_i) W_i during the FORWARD pass, so one all-reduce delivers loss and hbar, Abar."""
    target = EntropyWeightedKL(0.7)
    P = make_problem(seed=14, M=500, N=4, d=9, r=3)
    N, d, r, k = 4, 9, 3, target.k
    edges = [0, 130, 131, 377, 500]                                     # 4 shards, one of them a single coordinate
    S = np.zeros((N, k))
    Hs = np.zeros((N, k, d))
    Rs = np.zeros((N, k, r))
    hpA = P["hp"] @ P["A"].T
    for lo, hi in zip(edges[:-1], edges[1:]):                           # each shard: ONE local pass, no g needed
        for sl in blocks(500, 64, lo, hi):
            x, y = block_logits(P, sl, hpA)
            S += target.T(x, y, np.arange(sl.start, sl.stop)).sum(1)
            dTx, _ = target.dT(x, y, np.arange(sl.start, sl.stop))
            w = dTx * (1 - (x / P["tau"]) ** 2)[..., None]              # (N, blk, k)
            Hs += np.einsum("nik,id->nkd", w, P["W0"][sl])
            Rs += np.einsum("nik,ir->nkr", w, P["B"][sl])
    g = target.gradF(S)                                                 # after the single all-reduce
    R = np.einsum("nk,nkr->nr", g, Rs)
    hbar = np.einsum("nk,nkd->nd", g, Hs) + P["alpha"] * (R @ P["A"])
    Abar = P["alpha"] * (R.T @ P["hp"])
    ref = stream_backward(target, P, 64, stream_forward(target, P, 64))
    assert np.max(np.abs(hbar - ref["hp"])) < 1e-11 * max(1.0, np.abs(ref["hp"]).max())
    assert np.max(np.abs(Abar - ref["A"])) < 1e-11 * max(1.0, np.abs(ref["A"]).max())


# ======================================================================================
# 4. Minimality (Nerode dimension): hypotheses of the lower-bound theorem, checked numerically
# ======================================================================================
@pytest.mark.parametrize("target", [KL(), ReverseKL(), Jeffreys(), GeometricJS(0.3), Alpha(0.5, "renyi"), Alpha(2.0, "chi2"), EntropyWeightedKL(0.7),
                                    EntropyWeightedRenyi(0.4, 0.6), AnchorKL(m0=0)], ids=lambda t: t.name)
def test_nerode_dimension_equals_k(target):
    """(i) prefixes realise an open set of statistics in R^k (Jacobian of Sigma w.r.t. prefix coordinates has rank k);
    (ii) the map alpha -> (suffix -> F(alpha + beta)) is locally injective (the k x k matrix [grad F(alpha + beta_b)]
    is nonsingular for suitable suffixes).  Together: a k-parameter family of pairwise non-interchangeable prefixes,
    so no continuous one-pass state of dimension < k exists (invariance of domain)."""
    rng = np.random.default_rng(7)
    k = target.k
    n = 6
    x, y = rng.uniform(-2, 2, n), rng.uniform(-2, 2, n)
    idx = np.arange(n)
    dTx, dTy = target.dT(x[None], y[None], idx)
    J = np.concatenate([dTx[0].T, dTy[0].T], axis=1)                    # k x 2n
    sv = np.linalg.svd(J, compute_uv=False)
    assert sv[k - 1] / sv[0] > 1e-4
    alpha = target.T(x[None], y[None], idx).sum(1)[0]
    rows = []
    for _ in range(4 * k):
        xb, yb = rng.uniform(-2, 2, 5), rng.uniform(-2, 2, 5)
        beta = target.T(xb[None], yb[None], np.arange(100, 105)).sum(1)[0]   # suffix never contains the anchor
        rows.append(target.gradF((alpha + beta)[None])[0])
    sv = np.linalg.svd(np.array(rows), compute_uv=False)
    assert sv[k - 1] / sv[0] > 1e-5, (target.name, sv)


def test_each_statistic_is_necessary_explicit_pairs():
    """Explicit pairs of prefixes that agree in all statistics but one and give different KL for a common suffix."""
    target = KL()
    rng = np.random.default_rng(8)
    x, y = rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3)
    xb, yb = rng.uniform(-1, 1, 4), rng.uniform(-1, 1, 4)
    idx = np.arange(3)

    def stats(z):
        return target.T(z[None, :3], z[None, 3:], idx).sum(1)[0]

    z0 = np.concatenate([x, y])
    S0 = stats(z0)
    for j in range(3):
        goal = S0.copy()
        goal[j] += 1e-2 * abs(S0[j]) + 1e-2
        z = z0.copy()
        for _ in range(50):                                             # Gauss-Newton on the 3 x 6 system
            dTx, dTy = target.dT(z[None, :3], z[None, 3:], idx)
            Jm = np.concatenate([dTx[0].T, dTy[0].T], axis=1)
            z = z + np.linalg.lstsq(Jm, goal - stats(z), rcond=None)[0]
        S1 = stats(z)
        assert np.max(np.abs(S1 - goal)) < 1e-12
        full0 = target.dense(np.concatenate([z0[:3], xb])[None], np.concatenate([z0[3:], yb])[None], None)[0]
        full1 = target.dense(np.concatenate([z[:3], xb])[None], np.concatenate([z[3:], yb])[None], None)[0]
        assert abs(full0 - full1) > 1e-5, (j, full0, full1)


# ======================================================================================
# 5. Jensen-Shannon: no finite one-pass scheme; exact value in 2 passes; cotangents in 3 (2 for per-row outputs)
# ======================================================================================
def ell(v, lam):
    return np.log(lam + (1 - lam) * np.exp(v))


def jsd_pass1(P, blk, meter=None):
    return stream_forward(_Partition(), P, blk, meter=meter)


class _Partition:
    k = 2

    def T(self, x, y, idx):
        return np.stack([np.exp(x), np.exp(y)], -1)


def jsd_pass2(P, blk, Z, lam, meter=None, deferred=False):
    """Given Z = (Z_p, Z_q): the two KL-to-mixture terms as sums of NON-NEGATIVE summands
    KL(p||m) = sum_i p_i phi(log(m_i/p_i)),  KL(q||m) = sum_i q_i phi(log(m_i/q_i)).
    With deferred=True also accumulates the two linear streams from which the per-row cotangent hbar^p is assembled."""
    M, d = P["W0"].shape
    N = P["hp"].shape[0]
    hpA = P["hp"] @ P["A"].T
    s = np.log(Z[:, 0] / Z[:, 1])[:, None]
    Kp, Kq = np.zeros(N), np.zeros(N)
    ha, hb = np.zeros((N, d)), np.zeros((N, d))
    Ra, Rb = np.zeros((N, P["B"].shape[1])), np.zeros((N, P["B"].shape[1]))
    tau = P["tau"]
    for sl in blocks(M, blk):
        x, y = block_logits(P, sl, hpA)
        if meter:
            meter.note(x)
        v = y - x + s
        lmp = ell(v, lam)                                              # log(m_i/p_i)
        p = np.exp(x) / Z[:, :1]
        q = np.exp(y) / Z[:, 1:]
        Kp += np.sum(p * phi(lmp), 1)
        Kq += np.sum(q * phi(lmp - v), 1)
        if deferred:
            c = lam * p * (1 - (x / tau) ** 2)
            a_stream, b_stream = c * (-lmp), c
            ha += a_stream @ P["W0"][sl]
            hb += b_stream @ P["W0"][sl]
            Ra += a_stream @ P["B"][sl]
            Rb += b_stream @ P["B"][sl]
    if deferred:
        return Kp, Kq, (ha, hb, Ra, Rb)
    return Kp, Kq


def jsd_pass3(P, blk, Z, Kp, Kq, lam, meter=None):
    """xbar_i = lam p_i [log(p_i/m_i) - KL(p||m)],  ybar_i = (1-lam) q_i [log(q_i/m_i) - KL(q||m)]."""
    M, d = P["W0"].shape
    N, r = P["hp"].shape[0], P["B"].shape[1]
    tau, al = P["tau"], P["alpha"]
    hpA = P["hp"] @ P["A"].T
    s = np.log(Z[:, 0] / Z[:, 1])[:, None]
    out = dict(W0=np.zeros((M, d)), B=np.zeros((M, r)), bp=np.zeros(M), hp=np.zeros((N, d)), hq=np.zeros((N, d)))
    R = np.zeros((N, r))
    for sl in blocks(M, blk):
        x, y = block_logits(P, sl, hpA)
        if meter:
            meter.note(x)
        v = y - x + s
        lmp = ell(v, lam)
        p = np.exp(x) / Z[:, :1]
        q = np.exp(y) / Z[:, 1:]
        ubar = lam * p * (-lmp - Kp[:, None]) * (1 - (x / tau) ** 2)
        vbar = (1 - lam) * q * (v - lmp - Kq[:, None]) * (1 - (y / tau) ** 2)
        out["bp"][sl] = ubar.sum(0)
        out["W0"][sl] = ubar.T @ P["hp"]
        out["B"][sl] = al * (ubar.T @ hpA)
        out["hp"] += ubar @ P["W0"][sl]
        R += ubar @ P["B"][sl]
        out["hq"] += vbar @ P["Wq"][sl]
    out["hp"] += al * (R @ P["A"])
    out["A"] = al * (R.T @ P["hp"])
    return out


@pytest.mark.parametrize("lam", [0.5, 0.1, 0.9])
def test_jsd_two_pass_value_three_pass_cotangents(lam):
    P = make_problem(seed=9, M=331, N=4, d=9, r=3)
    rng = np.random.default_rng(10)
    m1, m2, m3 = Meter(), Meter(), Meter()
    Z = jsd_pass1(P, 64, meter=m1)
    Kp, Kq, (ha, hb, Ra, Rb) = jsd_pass2(P, 64, Z, lam, meter=m2, deferred=True)
    x, y = dense_xy(P)
    assert np.max(np.abs(lam * Kp + (1 - lam) * Kq - jsd_dense(x, y, lam))) < 1e-11
    grads = jsd_pass3(P, 64, Z, Kp, Kq, lam, meter=m3)
    for m in (m1, m2, m3):
        assert m.peak <= 4 * 64 and m.logit_evals == 4 * 331
    worst = check_gradients(lambda Q: np.sum(jsd_dense(*dense_xy(Q), lam)), grads, P, rng)
    assert worst < 1e-11, worst
    # per-row outputs are available after TWO passes by deferred linear accumulation
    hbar_deferred = (ha - Kp[:, None] * hb) + P["alpha"] * ((Ra - Kp[:, None] * Rb) @ P["A"])
    assert np.max(np.abs(hbar_deferred - grads["hp"])) < 1e-12 * max(1.0, np.abs(grads["hp"]).max())
    Abar_deferred = P["alpha"] * ((Ra - Kp[:, None] * Rb).T @ P["hp"])
    assert np.max(np.abs(Abar_deferred - grads["A"])) < 1e-12 * max(1.0, np.abs(grads["A"]).max())


def test_jsd_shift_stationarity_and_quadratic_pilot_bound():
    """J(s') := lam sum p_i (-ell(d_i+s')) + (1-lam) sum q_i (d_i+s' - ell(d_i+s')) with the true p, q and a free shift s':
    J(s) = JSD at s = log(Z_p/Z_q), J'(s) = 0, -1/4 <= J'' <= 0, hence 0 <= JSD - J(s') <= (s'-s)^2 / 8:
    the value is second-order insensitive to the partition ratio and backprop may treat s as a constant."""
    rng = np.random.default_rng(15)
    for lam in (0.5, 0.1, 0.9):
        x, y = rng.uniform(-5, 5, 3000), rng.uniform(-5, 5, 3000)
        p, q = np.exp(x) / np.exp(x).sum(), np.exp(y) / np.exp(y).sum()
        s = math.log(np.exp(x).sum() / np.exp(y).sum())
        ref = jsd_dense(x[None], y[None], lam)[0]

        def J(sp):
            v = y - x + sp
            return lam * np.sum(p * (-ell(v, lam))) + (1 - lam) * np.sum(q * (v - ell(v, lam)))

        assert abs(J(s) - ref) < 1e-12
        assert abs((J(s + 1e-5) - J(s - 1e-5)) / 2e-5) < 1e-9
        for delta in (-3.0, -0.5, -1e-2, 1e-3, 0.1, 1.0, 3.0):
            gap = ref - J(s + delta)
            assert -1e-13 <= gap <= delta ** 2 / 8 + 1e-13, (lam, delta, gap)


def test_jsd_translates_are_linearly_independent_no_finite_one_pass_scheme():
    """Hypothesis of the impossibility theorem: for distinct d_1..d_n the functions s -> h(d_j + s),
    h(v) = (lam + (1-lam) e^v) log(lam + (1-lam) e^v), are linearly independent on an interval for every n,
    whereas for KL the analogous translates (d + s) span a space of dimension 2 for every n."""
    import mpmath as mp
    mp.mp.dps = 120
    for lam in (mp.mpf("0.5"), mp.mpf("0.1")):
        for n in (4, 8, 12):
            ds = [mp.mpf(j) / n * 4 - 2 for j in range(n)]
            ss = [mp.mpf(b) / n * 3 - mp.mpf("1.4") for b in range(n)]
            h = lambda v: (lam + (1 - lam) * mp.e ** v) * mp.log(lam + (1 - lam) * mp.e ** v)
            Mh = mp.matrix(n, n)
            Mk = mp.matrix(n, n)
            for a in range(n):
                for b in range(n):
                    Mh[a, b] = h(ds[a] + ss[b])
                    Mk[a, b] = ds[a] + ss[b]
            det_h = mp.det(Mh)
            scale = mp.mpf(1)
            for a in range(n):
                scale *= mp.norm(Mh[a, :])
            assert abs(det_h) > mp.mpf(10) ** (-100) and abs(det_h) / scale > mp.mpf(10) ** (-90), (lam, n)
            assert abs(mp.det(Mk)) < mp.mpf(10) ** (-100) * max(1, n) if n > 2 else True


def test_jsd_non_interchangeable_prefixes_with_identical_partition_statistics():
    """Two prefixes with the same (sum e^x, sum e^y, sum e^y (y-x)) and the same KL statistics, yet different JSD
    after a common one-coordinate suffix: no function of those statistics can be an exact one-pass JSD."""
    lam = 0.5
    d = np.array([-1.5, -0.5, 0.0, 0.7, 1.6])
    w0 = np.array([0.9, 1.1, 1.0, 0.8, 1.2])                           # w_j = e^{x_j}
    Cmat = np.stack([np.ones(5), np.exp(d), np.exp(d) * d, d])          # constraints: Zp, Zq, Delta_q, sum e^x (x-y)
    null = np.linalg.svd(Cmat)[2][-1]
    assert np.max(np.abs(Cmat @ null)) < 1e-12
    w1 = w0 + 0.05 * null
    assert np.all(w1 > 0)
    vals = []
    for w in (w0, w1):
        x = np.log(w)
        y = x + d
        xs, ys = np.append(x, 0.3), np.append(y, -0.4)                  # common suffix coordinate
        vals.append((KL().dense(xs[None], ys[None], None)[0], jsd_dense(xs[None], ys[None], lam)[0]))
    assert abs(vals[0][0] - vals[1][0]) < 1e-13                        # KL cannot tell them apart ...
    assert abs(vals[0][1] - vals[1][1]) > 1e-6                         # ... JSD can


# ======================================================================================
# 6. Low-mantissa (1,8,7) stability: canonical basis vs non-negative (pilot / two-pass) basis
# ======================================================================================
U8 = 2.0 ** -8
U32 = 2.0 ** -24
BLK187 = 4096


def gamma32(k):
    return k * U32 / (1 - k * U32)


E1 = U8 + gamma32(BLK187 - 1) * (1 + U8)                 # <rn(a), 1>: one rounded operand, the ones are exact
E2 = 2 * U8 + U8 ** 2 + gamma32(BLK187 - 1) * (1 + U8) ** 2   # <rn(a), rn(b)>: THM-A1 Theorem 3(a)


def dot187(a, b):
    """Engine dot product: (1,8,7) operands, binary32 accumulation inside blocks of 4096, binary64 across blocks
    (the N x k accumulator of the monoid)."""
    a, b = np.asarray(a, f32), np.asarray(b, f32)
    tot = 0.0
    for s0 in range(0, a.size, BLK187):
        tot += float(matmul_1_8_7_acc32(a[None, s0:s0 + BLK187], b[s0:s0 + BLK187, None])[0, 0])
    return tot


def kl_canonical_187(x, y):
    """S1, S2, S3 = sum e^x, sum e^y, sum e^x (x-y) on the engine;  KL = S3/S1 - log S1 + log S2."""
    one = np.ones(x.size, f32)
    S1, S2 = dot187(np.exp(x), one), dot187(np.exp(y), one)
    S3 = dot187(np.exp(x), x - y)
    return S3 / S1 - math.log(S1) + math.log(S2)


def kl_pilot_187(x, y, c=None):
    """KL = Phi_c / Z_p - phi(c - s),  Phi_c = sum e^x phi(y - x + c): all summands non-negative.
    c=None: two-pass form, c := s_hat from the first pass.  The computed correction phi(c - s_hat) is then 0, but the
    true one, phi(s_hat - s), is not: it is the second-order residual term of THM-D1 bound (6.d)."""
    one = np.ones(x.size, f32)
    S1, S2 = dot187(np.exp(x), one), dot187(np.exp(y), one)
    s_hat = math.log(S1 / S2)
    cc = s_hat if c is None else c
    Phi = dot187(np.exp(x), phi((y - x + cc).astype(f32)))
    return Phi / S1 - float(phi(np.float64(cc - s_hat))), s_hat


def kl_pilot_onepass_187(x, y, c):
    """ONE-pass pilot monoid T^c = (e^x, e^x phi(w), e^x expm1(w)), w = y - x + c (k = 3; S2 = e^-c (S1 + SA) is implied):
        KL = S_phi / S1 - phi(dc),   dc = log1p(SA / S1) = c - s.
    The partition ratio enters only through the small mixed-sign sum SA, i.e. through phi(dc) ~ dc^2 / 2."""
    w = (y - x + c).astype(f32)
    one = np.ones(x.size, f32)
    S1 = dot187(np.exp(x), one)
    Sphi = dot187(np.exp(x), phi(w))
    SA = dot187(np.exp(x), np.expm1(w))
    dc = math.log1p(SA / S1)
    return Sphi / S1 - float(phi(np.float64(dc))), dc


def test_pilot_identity_exact_in_binary64():
    rng = np.random.default_rng(11)
    x, y = rng.uniform(-5, 5, 4000), rng.uniform(-5, 5, 4000)
    ref = KL().dense(x[None], y[None], None)[0]
    s = math.log(np.exp(x).sum() / np.exp(y).sum())
    for c in (s, 0.0, s + 0.3, -2.0, 3.0):
        Phi = np.sum(np.exp(x) * phi(y - x + c)) / np.exp(x).sum()
        corr = float(phi(np.float64(c - s)))
        assert abs(Phi - corr - ref) < 1e-11 * max(1.0, ref + corr)     # KL = Phi_c/Z_p - phi(c - s) for EVERY pilot c
        assert Phi >= ref - 1e-12                                       # variational form: KL = min_c Phi_c/Z_p at c = s


@pytest.mark.parametrize("tau,M", [(5.0, 4096), (15.0, 4096), (5.0, 65536), (15.0, 65536)])
def test_low_mantissa_conditioning_canonical_vs_nonnegative(tau, M):
    worst = dict(can=0.0, two=0.0, pil=0.0)
    ratio_near = []
    for seed in (12, 13, 14):
        rng = np.random.default_rng(seed)
        for eps in (1.0, 1e-1, 1e-2):
            x = tau * np.tanh(rng.standard_normal(M) * 2.0 / tau)
            y = tau * np.tanh((np.arctanh(x / tau) * tau + eps * rng.standard_normal(M) + 0.25) / tau)   # common shift
            ref = KL().dense(x[None], y[None], None)[0]
            p = np.exp(x) / np.exp(x).sum()
            s = math.log(np.exp(x).sum() / np.exp(y).sum())
            ds_max = 2 * E1 / (1 - E1)                                  # |s_hat - s|
            amp = (E1 + E2) / (1 - E1)
            # (a) canonical one-pass basis: absolute error <= u-level x (E_p|x-y| + 1): unbounded relative error as p -> q
            err_can = abs(kl_canonical_187(x, y) - ref)
            bound_can = amp * np.sum(p * np.abs(x - y)) + ds_max
            assert err_can <= bound_can
            # (c) two-pass non-negative basis (c = s_hat): relative error O(u) + phi(ds)/KL, phi(ds) <= ds^2
            est_two, s_hat = kl_pilot_187(x, y, None)
            assert abs(s_hat - s) <= ds_max
            phi_ds = float(phi(np.float64(s_hat - s)))
            err_two = abs(est_two - ref)
            assert err_two <= amp * (ref + phi_ds) + phi_ds + 1e-9 * ref
            assert err_two <= 3.2 * U8 * ref + 1.01 * ds_max ** 2
            # (b) one-pass pilot basis, pilot = partition ratio of the first 1/64 of the coordinates
            m0 = M // 64
            c = math.log(np.exp(x[:m0]).sum() / np.exp(y[:m0]).sum())
            est_pil, _ = kl_pilot_187(x, y, c)
            err_pil = abs(est_pil - ref)
            dcs = abs(c - s)
            assert err_pil <= amp * (ref + float(phi(np.float64(c - s)))) + math.expm1(dcs + ds_max) * ds_max + 1e-9 * ref
            # (d) one-pass pilot monoid T^c (same pilot): the correction uses log1p of a small sum, not log(S1/S2)
            est_tc, dc = kl_pilot_onepass_187(x, y, c)
            assert abs(dc - (c - s)) <= 2.2 * E2 * float(np.sum(p * np.abs(np.expm1(y - x + c)))) + 1e-6
            worst["tc"] = max(worst.get("tc", 0.0), abs(est_tc - ref) / ref)
            worst["can"] = max(worst["can"], err_can / ref)
            worst["two"] = max(worst["two"], err_two / ref)
            worst["pil"] = max(worst["pil"], err_pil / ref)
            if eps == 1e-2:
                ratio_near.append(err_can / max(err_two, 1e-300))
    assert worst["two"] < 2 * U8                                        # two-pass: sub-percent in an 8-bit engine
    assert worst["tc"] < 2 * U8                                         # one-pass pilot monoid: the same level
    assert worst["can"] > 10 * worst["two"]                              # canonical: an order of magnitude worse
    assert np.median(ratio_near) > 10
    if tau == 15.0 and M == 4096:
        assert worst["can"] > 0.3                                       # no correct digit when p is close to q


# ======================================================================================
# 7. Complexity / crossover model (Gate 3)
# ======================================================================================
def complexity_model(N, M=262144, d=1024, r=16, blk=4096, k=3, P=1, budget_bytes=8 * 2 ** 30, bytes_per=4,
                     passes=2):
    """Multiply-adds (MACs), workspace bytes and inter-shard scalars for one loss + gradient evaluation.

    Paths:  'materialised'  all N x M logits of both laws held at once (1 logit evaluation);
            'row_blocked'   the same, N_b rows at a time: holds 2 N_b M logits, exact for ANY divergence, 1 logit evaluation;
            'streaming'     coordinate blocks of width blk, no M-vector ever held, `passes` logit evaluations
                            (2 for the one-pass monoids of Theorem 1, 3 for exact Jensen-Shannon cotangents).
    Guard: streaming is selected only if the coordinate axis is sharded over P > 1 workers, or if not even one row of
    logits (2 M scalars) fits the budget; otherwise the cheapest path in MACs that fits is kept."""
    logits = N * M * (d + r) * 2                 # p-side: W0 h + B (A h); q-side: Wq h   (A h itself: N r d, negligible)
    stats = N * M * 2 * k                        # T and <g, dT> per coordinate
    grad_out = N * M * (d + r)                   # W0bar, Bbar rows (output-sized, unavoidable)
    grad_h = N * M * (d + r) * 2                 # hbar^p, hbar^q accumulators
    base = logits + stats + grad_out + grad_h
    row_bytes = 2 * M * bytes_per
    n_b = min(N, budget_bytes // (row_bytes + (d + r + k) * bytes_per))
    materialised = dict(macs=base, workspace_bytes=N * row_bytes + N * (d + r + k) * bytes_per, logit_passes=1)
    row_blocked = dict(macs=base, rows_per_block=int(n_b), logit_passes=1,
                       workspace_bytes=(n_b * row_bytes + n_b * (d + r + k) * bytes_per) if n_b >= 1 else None)
    streaming = dict(macs=base + (passes - 1) * logits + (passes - 2) * stats,
                     workspace_bytes=2 * N * blk * bytes_per + N * (2 * d + 2 * r + 2 * k) * bytes_per,
                     logit_passes=passes)
    wire = dict(
        # two collectives: all-reduce Sigma (every shard then forms g locally); all-reduce the hbar/R partials
        two_round=dict(rounds=2, scalars=max(P, 1) * N * (k + 2 * d + r)),
        # one collective: ship the k linear streams of hbar/R together with Sigma (hbar is linear in g)
        one_round=dict(rounds=1, scalars=max(P, 1) * N * k * (1 + 2 * d + r)),
        scalars_if_logits_were_gathered=N * M * 2)
    if P > 1 or n_b < 1:
        recommended = "streaming"
    elif materialised["workspace_bytes"] <= budget_bytes:
        recommended = "materialised"
    else:
        recommended = "row_blocked"
    return dict(N=N, M=M, d=d, r=r, blk=blk, k=k, P=P, budget_bytes=budget_bytes, passes=passes,
                materialised=materialised, row_blocked=row_blocked, streaming=streaming, wire=wire,
                recommended=recommended,
                streaming_mac_overhead=streaming["macs"] / base,
                workspace_ratio=materialised["workspace_bytes"] / streaming["workspace_bytes"])


def build_table():
    return {"model": "THM-D1 section 8",
            "single_worker_8GiB": [complexity_model(N) for N in SIZES],
            "single_worker_1MiB": [complexity_model(N, budget_bytes=2 ** 20, blk=64) for N in SIZES],
            "sharded_P4": [complexity_model(N, P=4) for N in SIZES],
            "sharded_P8_k4": [complexity_model(N, k=4, P=8) for N in SIZES],
            "sharded_P4_jsd_three_pass": [complexity_model(N, k=2, P=4, passes=3) for N in SIZES]}


def test_complexity_table_and_crossover_guard():
    table = build_table()
    for key, rows in table.items():
        if key == "model":
            continue
        for row in rows:
            mat, st, rb = row["materialised"], row["streaming"], row["row_blocked"]
            assert st["workspace_bytes"] < mat["workspace_bytes"]
            lo, hi = (1.39, 1.41) if row["passes"] == 2 else (1.79, 1.81)   # one / two extra logit GEMM pairs out of five
            assert lo < row["streaming_mac_overhead"] < hi
            chosen = row[row["recommended"]]
            if row["recommended"] != "streaming":
                # zero regression: whenever a logit-holding path fits and the coordinates are local, its MAC count is kept
                assert chosen["macs"] == mat["macs"] and chosen["workspace_bytes"] <= row["budget_bytes"]
            else:
                assert row["P"] > 1 or rb["rows_per_block"] < 1
            w = row["wire"]
            assert w["two_round"]["scalars"] < w["one_round"]["scalars"] < w["scalars_if_logits_were_gathered"]
            if row["P"] > 1:
                assert w["scalars_if_logits_were_gathered"] / w["two_round"]["scalars"] > 15
    one = {r_["N"]: r_["recommended"] for r_ in table["single_worker_8GiB"]}
    assert one[1024] == "materialised" and one[4096] == "row_blocked" and one[32768] == "row_blocked"
    assert all(r_["recommended"] == "streaming" for r_ in table["single_worker_1MiB"])
    assert all(r_["recommended"] == "streaming" for r_ in table["sharded_P4"])
    # the model's pass counts agree with the instrumented reference implementation
    P = make_problem(seed=13, M=200, N=3, d=6, r=2)
    m = Meter()
    S = stream_forward(KL(), P, 32, meter=m)
    stream_backward(KL(), P, 32, S, meter=m)
    assert m.logit_evals == 2 * 3 * 200 and m.peak <= 3 * 32
    if JSON_PATH.exists():
        assert json.loads(JSON_PATH.read_text()) == json.loads(json.dumps(table))


if __name__ == "__main__":
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(build_table(), indent=1) + "\n")
    print("wrote", JSON_PATH)
