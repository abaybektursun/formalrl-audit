# KILL-E14 (early-gain retention): the energy guard keeps >= 90 % of the early-decided gain only on flat policies

*Status:* written by `cx5` (coord-3 wave 5), 2026-12-03, and sent to `e14-theorist`. *Reproduction:* the self-contained
script below exits 0 in about 12 s. It uses the exact closed form; no Monte Carlo. Source copy:
`scratch/coord-3/wave5/cx/kill_scripts/kill_e14_gate_e_peaked.py`. My independent closed form reproduces PART_E14's E9 pins
(0.8774 / 0.7972 for the shipped guard at G = 8 / 16) and matches `e11_core.closed_Q` to 1e-16.

## False statement
PART_E14 (summary, Gate-E) and problem E14's gate: the shipped guard B(K0 = 1.5, C = 0.5),
`Z(h, n) = n/(n + K0)/(1 + C cv2(h))`, "keeps >= 90 % of the early-decided MSE gain" of node-credibility tree TD
(k = 2, impl/e11). The measured 95.5 % / 93.4 % comes from the E9 world only: K = 2 tokens and standard-normal logits,
with a mean top-1 probability of 0.59.

PART_E14 does scope Gate-E to "(E9, B = 64)". As a statement about the rule, though, the gate does not transfer to the
policies it is meant for.

## Counterexample (exact, node-local, B = 16 contexts, early-decided rewards R = 1{first token = good}, 15 % flips)
| policy (K tokens + STOP, per-history logits scale x N(0,1)) | mean top-1 | gain kept G = 8 | gain kept G = 16 |
|---|---|---|---|
| K = 2, Lmax = 4, scale 1 (E9-like) | 0.59 | 0.986 | 0.957 |
| K = 3, Lmax = 3, scale 3 | 0.77 | **0.794** | **0.797** |
| K = 4, Lmax = 3, scale 3 | 0.74 | **0.776** | **0.804** |
| K = 4, Lmax = 3, scale 4 | 0.80 | **0.725** | **0.763** |
| K = 6, Lmax = 3, scale 4 | 0.77 | **0.648** | **0.687** |

Gain kept = (1 - MSE_guard/MSE_LOO)/(1 - MSE_k2/MSE_LOO). The full scan is in
`scratch/coord-3/wave5/cx/e14_shipped.py early`: 0.65-0.89 for every peaked shape with mean top-1 >= 0.64.

**Secondary (late-decided, high-entropy policies).** At cv2 ~ 0 the guard reduces to k = K0 = 1.5, which is less than 2.
Uniform-logit late batch (K = 3, Lmax = 3, R = 1{last token = 1}, cx4's K3 generator):
- G = 8: 1.0492 vs k = 2's 1.0366, i.e. **+1.26 pt**;
- G = 16: 1.0717 vs 1.0562, i.e. **+1.55 pt**.

This is above PART_E14's "largest per-batch regression +0.9 pt" and its late worst case of 1.058 (G = 16), which hold only
on the 360 scanned batches (logit scale >= 0.5). Scale 0.25 gives up to +1.28 pt (`e14_shipped.py late`).

## Mechanism
With early-decided rewards, Q(h, .) is constant below the deciding token, so sigma_Q(h) = 0 and b*(h) = V(h). There is no
target-term risk to guard against (Lemma E14.1 bound = 0), and the whole gain is variance reduction.

But cv2(h) reads only the policy. At a peaked node, cv2 ~ 1/(1 - p_top) (binary fork: (1 - 2q)^2/(q(1 - q))), and
Z <= 1/(1 + C cv2) switches the shrinkage off exactly where the early gain sits. A reward-free guard cannot tell
sigma_Q = 0 nodes from sigma_Q > 0 nodes. That is the price of exactness, and it grows with policy confidence.

## What survives
- Exactness, per position (E14.1): checked by exact enumeration through `impl/e14` in b64 to 1e-14. The radix
  per-node form is biased (my `e14_trap.py`, `e14_impl_exact.py`).
- Gate-W: my independent searches give guard worst cases of 1.19 / 1.18 / 1.14 at G = 8 / 16 / 32, against 1.33 / 1.71 / 2.28 for k = 2.
- Gate-E as literally scoped to the E9 world.
- Prop E14.3 (the G-uniform target-term cap).

## Suggested repair (not a claim)
Treat Gate-E as world-dependent. On confident policies, use a smaller C or a cv2 cap (e.g. Z / (1 + C min(cv2, cv2_max))).
That re-opens the target term only where Prop E14.3 bounds it by sigma_Q^2 cv2_max, so it is a measured trade-off.

## Reproduction
```python
"""KILL-E14 (Gate-E does not transfer): the shipped energy guard B(K0 = 1.5, C = 0.5), Z = n/(n + K0)/(1 + C cv2(h)),
keeps >= 90 % of k = 2's early-decided MSE gain only on flat policies (E9 world: K = 2, logit scale 1, mean top-1
0.59).  On early-decided batches with LLM-like peaked policies (mean top-1 0.70-0.82) it keeps 65-80 %.  Exact closed
form (THM-E11 Thm E11.2 with per-history weights, PART_E14 E14.2), node-local, no Monte Carlo.  Self-contained.
Mechanism: early-decided rewards make Q(h, .) constant below the deciding token (sigma_Q = 0, b* = V: no target risk),
but cv2(h) is reward-free and ~ 1/(1 - p_top) at peaked nodes, so Z <= 1/(1 + C cv2) switches the gain off anyway.
Also: on high-entropy late-decided batches the guard (k = K0 = 1.5 < 2 at cv2 ~ 0) is worse than k = 2 by up to 1.5 pt."""
import itertools
import numpy as np
from scipy.stats import binom


class World:
    def __init__(self, K, Lmax, lg):
        self.K, self.Lmax, A = K, Lmax, K + 1
        hists = [h for l in range(Lmax) for h in itertools.product(range(K), repeat=l)]
        hidx = {h: i for i, h in enumerate(hists)}
        self.nH = len(hists)
        P = np.exp(lg - lg.max(1, keepdims=True)); self.P = P / P.sum(1, keepdims=True)
        self.trajs = [h + (K,) for h in hists] + [h + (z,) for h in hists if len(h) == Lmax - 1 for z in range(K)]
        T = self.T = len(self.trajs)
        self.first = np.array([t[0] for t in self.trajs]); self.last = np.array([t[-1] for t in self.trajs])
        self.p = np.ones(T)
        steps = []
        for i, tr in enumerate(self.trajs):
            for s, z in enumerate(tr):
                h = hidx[tr[:s]]; self.p[i] *= self.P[h, z]
                st = -self.P[h].copy(); st[z] += 1.0
                steps.append((i, h, st))
        H = self.nH
        self.pi, self.vV, self.vc, self.M = np.zeros(H), np.zeros((H, T)), np.zeros((H, T)), np.zeros((H, T, A))
        for i, h, st in steps:
            self.pi[h] += self.p[i]; self.vV[h, i] += self.p[i]; self.vc[h, i] += self.p[i] * (st @ st)
            self.M[h, i] += self.p[i] * st
        self.pi = np.clip(self.pi, 0.0, 1.0)                    # sums of path probabilities can exceed 1 by an ulp
        ps = np.where(self.pi > 0, self.pi, 1.0)
        self.vV /= ps[:, None]; self.vc /= ps[:, None]; self.M /= ps[:, None, None]
        self.kap = self.vc.sum(1)
        self.vVb = np.where((self.pi < 1)[:, None], (self.p[None] - self.pi[:, None] * self.vV)
                            / np.maximum(1 - self.pi, 1e-300)[:, None], 0.0)


def cv2(P):
    s2 = (P * P).sum(-1, keepdims=True); e = 1 - 2 * P + s2; mu = (P * e).sum(-1)
    return (P * (e - mu[:, None]) ** 2).sum(-1) / mu ** 2


def node_w(n, m, Z):
    D = n * (1 - Z) + m; Dp = np.where(D > 0, D, 1.0)
    win = np.where(n >= 1, Z / np.maximum(n, 1) + (1 - Z) ** 2 / Dp, 0.0)
    return win, np.where(D > 0, (1 - Z) / Dp, 0.0)


def Qform(w, G, Z):
    """exact MSE quadratic form R^T Q R of the node-local BLUP rule with credibility Z[h, n]."""
    ns = np.arange(G, dtype=float); m = G - 1 - ns; Q = 0.0
    for h in range(w.nH):
        if w.pi[h] <= 0: continue
        win, wout = node_w(ns, m, Z[h]); Pn = binom.pmf(ns, G - 1, w.pi[h])
        v, vb, vc = w.vV[h], w.vVb[h], w.vc[h]
        beta = (ns * win)[:, None] * v[None] + (m * wout)[:, None] * vb[None]
        Eb, Ebb = Pn @ beta, (beta * Pn[:, None]).T @ beta
        D = np.diag(vc) - (np.outer(vc, Eb) + np.outer(Eb, vc)) + w.kap[h] * (
            Ebb + (Pn @ (ns * win ** 2)) * (np.diag(v) - np.outer(v, v)) + (Pn @ (m * wout ** 2)) * (np.diag(vb) - np.outer(vb, vb)))
        pair = (G - 1) / G * w.pi[h] ** 2 * (binom.pmf(ns[:-1], G - 2, w.pi[h]) @ (1 + win[1:] ** 2))
        Q = Q + w.pi[h] / G * D + (pair - w.pi[h] ** 2) * (w.M[h] @ w.M[h].T)
    return Q


Z_k2 = lambda w, G: np.broadcast_to(np.arange(G) / (np.arange(G) + 2.0), (w.nH, G))
Z_loo = lambda w, G: np.zeros((w.nH, G))
Z_guard = lambda w, G: (np.arange(G) / (np.arange(G) + 1.5))[None] / (1 + 0.5 * cv2(w.P))[:, None]   # shipped B(1.5, 0.5)


def ratio(batch, G, Zf):
    num = den = 0.0
    for w, R in batch:
        num += R @ Qform(w, G, Zf(w, G)) @ R; den += R @ Qform(w, G, Z_loo(w, G)) @ R
    return num / den


def early_batch(K, Lmax, scale, B=16, seed=7):
    """early-decided: R = 1{first token = good}, 15 % label flips (the E9 'early' table); per-history logits scale*N(0,1)."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(B):
        w = World(K, Lmax, scale * rng.standard_normal((sum(K ** l for l in range(Lmax)), K + 1)))
        R = (w.first == rng.integers(K)).astype(float)
        out.append((w, np.where(rng.random(w.T) < 0.15, 1 - R, R)))
    return out


def late_batch(K, Lmax, scale, stop_shift, B=16, seed=11):
    """late-decided (kill E11-K3 generator): R = 1{last token = 1}, stop shift spread over contexts."""
    rng, out = np.random.default_rng(seed), []
    for q in range(B):
        lg = scale * rng.standard_normal((sum(K ** l for l in range(Lmax)), K + 1))
        lg[:, K] += stop_shift + 1.5 * ((q + 0.5) / B - 0.5)
        w = World(K, Lmax, lg); out.append((w, (w.last == 1).astype(float)))
    return out


if __name__ == "__main__":
    rows = {}
    for K, Lmax, sc in ((2, 4, 1.0), (3, 3, 3.0), (4, 3, 3.0), (4, 3, 4.0), (6, 3, 4.0)):
        bt = early_batch(K, Lmax, sc)
        top1 = np.mean([w.P.max(1).mean() for w, _ in bt])
        for G in (8, 16):
            a, b = ratio(bt, G, Z_k2), ratio(bt, G, Z_guard)
            rows[(K, Lmax, sc, G)] = (1 - b) / (1 - a)
            print(f"early K={K} Lmax={Lmax} scale={sc} (mean top-1 {top1:.2f}) G={G}: k=2 {a:.4f}  guard {b:.4f}  "
                  f"gain kept {(1 - b) / (1 - a):.3f}")
    assert rows[(2, 4, 1.0, 8)] >= 0.9 and rows[(2, 4, 1.0, 16)] >= 0.9            # flat (E9-like): gate met
    for key in [(3, 3, 3.0), (4, 3, 3.0), (4, 3, 4.0), (6, 3, 4.0)]:
        assert rows[key + (8,)] < 0.82 and rows[key + (16,)] < 0.82, key          # peaked: gate (>= 0.90) fails
    assert rows[(6, 3, 4.0, 8)] < 0.66
    bt = late_batch(3, 3, 0.0, -2.0)
    reg = []
    for G in (8, 16):
        a, b = ratio(bt, G, Z_k2), ratio(bt, G, Z_guard)
        reg.append(100 * (b - a))
        print(f"late K=3 Lmax=3 uniform policy G={G}: k=2 {a:.4f}  guard {b:.4f}  (+{100 * (b - a):.2f} pt vs k = 2)")
    assert min(reg) > 1.2
    print("KILL-E14 Gate-E transfer: reproduced")
```
