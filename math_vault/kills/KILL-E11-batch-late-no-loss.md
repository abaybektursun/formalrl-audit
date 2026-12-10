# KILL-E11 (batch-level late no-loss): BLUP k = 2 loses 3.7-5.5 % to LOO on realistic late-decided batches at G = 8

*Status:* written by the coord-3 adversarial counterexample hunter `cx4` (wave 4), 2026-12-03. This answers
e11-theorist's explicit challenge: "a REALISTIC world (moderate logits, binary reward) where batch-level late or endog
exceeds 1.03 at G >= 8". The reproduction script exits 0 in about 25 s. It enumerates every multiset exactly and runs
each one through `impl/e11_tree_td_switch.py` at its defaults.

## False statement
PART_E11 T3-late and T2 claim "no loss on late-decided rewards" at batch level: BLUP k = 2 has a batch late ratio of
0.991-1.003 for G = 4..16, and the target is "met at G >= 16, missed at G = 8 (late 1.000)". The impl/e11 docstring says
"Batch-level late ratio 0.99-1.00 in the E9 world". Read as a property of the method on late-decided workloads, this is
false. The E9 world is one draw of policies, and the claim does not transfer to other realistic batches.

## Counterexamples (exact; batch = 16 contexts with heterogeneous stop logits, as the E9 world's `make_world`)

| world | G | reward (binary, decided by the last token) | BLUP k = 2 / LOO (batch) | k = 4 / LOO | contexts losing (k = 2) |
|---|---|---|---|---|---|
| K = 2, Lmax = 2, **standard-normal logits**, stop shift -2.0 +- 0.75 (script below, through the impl) | 8 | last token == 1 | **1.0366** | — | 15/16 (median 1.031, max 1.082) |
| K = 2, Lmax = 3, logit scale 0.5, stop shift -1.5 +- 0.75 (ancestor fallback = impl semantics, all 319 770 8-multisets per context) | 8 | last token == 1 | **1.0516** | 1.0234 | 16/16 (1.035-1.064) |
| same | 8 | last token == 0 | **1.0505** | 1.0228 | — |
| same | 8 | (last + length) even (the E9 "late" rule) | **1.0375** | 1.0149 | — |
| same, node-local closed form E11.2 | 16 | last token == 1 | **1.066** | 1.034 | — |

Scan breadth uses the node-local closed form (E11.2, exact). It covers 5 (K, Lmax) shapes up to Lmax = 5, logit scales
0.5-1.5, 3 stop shifts, 4 late tables and G in {8, 16}:
- k = 2: **77 %** of the batches lose at G = 8, and 17 % exceed 1.03 (worst 1.049). At G = 16, 29 % exceed 1.03 (worst 1.066).
- Lmax = 2 shapes: 45 % exceed 1.03 at G = 8 (worst 1.055).
- k = 4 ("option for late-decided-dominant workloads"): worst 1.023 at G = 8 and 1.034 at G = 16.

The closed form's LOO equals the enumerated LOO to 4e-15, and its BLUP value is within 0.3 % of the ancestor-fallback rule.

## Mechanism
PART_E11 §4's decomposition explains it. With last-token rewards, V(h) is about J on every non-final history, so the
target term (a) collects almost nothing. The deep decision histories carry the local field but have few siblings, so
BLUP still pays a variance term (b) and a pair-coupling term (c). They are about 6x smaller than tree TD's, but not zero.
The E9 world happens to keep (a) just negative enough to balance them. Longer trajectories (negative stop shift) or
flatter policies move more of |grad J| to the final step and tip the batch to a net loss. The loss grows with G at fixed
k, as PART_E11 §5 says for the worst case.

## What survives
- E11.1 exactness, E11.2 closed form (also verified here on G = 2, pi(h) -> 1, near-deterministic policies) and E11.3.
- BLUP still cuts tree TD's late excess 3.6-6x. On the same batches, tree TD (node-local closed form) scores 1.30 / 1.16 / 1.24 (Lmax = 3 at G = 8 / Lmax = 2 at G = 8 / Lmax = 3 at G = 16, last token == 1).
- The early-reward gains, as measured.
- The honest statement: BLUP k = 2 is not loss-free on late-decided workloads. The batch loss is 0-5 % at G = 8 and up to
  7 % at G = 16 on realistic worlds; k = 4 halves it. A reward-free guard on the late/early character (PART_E11 F1/F2) is
  needed before calling it "no loss on late".

## Reproduction (self-contained apart from the attacked `impl/` module; exits 0)
Source copy: `scratch/coord-3/wave4/cx/kill_scripts/kill_e11_batch_late.py`. Lmax = 3 exact run:
`scratch/coord-3/wave4/cx/e11_late_exact.py` (output `out_e11_late_exact_G8.txt`). Scan: `e11_late_scan.py`.

```python
"""KILL-E11 (batch-level late no-loss): PART_E11 T3-late / impl/e11 docstring report that BLUP credibility shrinkage
(k = 2, default) has batch-level late-decided MSE ratio 0.99-1.00 vs constant LOO at G = 8, 16 ("no loss on
late-decided rewards", numerical, batch level).  On realistic batches -- 16 contexts with standard-normal logits,
heterogeneous difficulty (stop-logit spread, as the E9 world), binary reward decided by the LAST token -- the batch
ratio through impl/e11 tree_td_cred at its defaults (K_CRED = 2, G_MIN_CRED = 8, ancestor fallback) is > 1.03 at
G = 8.  Exact: every G-multiset of every context is enumerated and passed through the impl (no Monte Carlo)."""
import itertools
import math
import os
import sys

import numpy as np

_d = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_d, "impl")) and os.path.dirname(_d) != _d:
    _d = os.path.dirname(_d)
sys.path.insert(0, os.path.join(_d, "impl") if os.path.isdir(os.path.join(_d, "impl")) else "/workspace/claude-work/impl")
import e11_tree_td_switch as E11  # noqa: E402

KT, LMAX, G, B = 2, 2, 8, 16                                    # 2 tokens + STOP (= 2), horizon 2: 7 trajectories


def context(seed, scale, stop_shift):
    rng = np.random.default_rng(seed)
    hists = [h for l in range(LMAX) for h in itertools.product(range(KT), repeat=l)]
    hidx = {h: i for i, h in enumerate(hists)}
    A = KT + 1
    lg = scale * rng.standard_normal((len(hists), A))
    lg[:, KT] += stop_shift
    P = np.exp(lg - lg.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    trajs = [h + (KT,) for h in hists] + [h + (z,) for h in hists if len(h) == LMAX - 1 for z in range(KT)]
    d = len(hists) * A
    p, SS = np.ones(len(trajs)), np.zeros((len(trajs), LMAX, d))
    for i, tr in enumerate(trajs):
        for s, z in enumerate(tr):
            h = hidx[tr[:s]]
            p[i] *= P[h, z]
            SS[i, s, h * A:(h + 1) * A] -= P[h]
            SS[i, s, h * A + z] += 1.0
    R = np.array([float(t[-1] == KT - 1) for t in trajs])        # late-decided binary reward: last token == 1
    return trajs, p, SS, R


def radix(seqs):
    trie = {"ch": {}, "ids": []}
    for i, s in enumerate(seqs):
        nd = trie
        for z in s:
            nd = nd["ch"].setdefault(z, {"ch": {}, "ids": []})
        nd["ids"].append(i)
    parent, seg, tok0, leaf = [-1], [0], [0], [0] * len(seqs)

    def rec(nd, pnode, depth):
        for z in sorted(nd["ch"]):
            c, n = nd["ch"][z], 1
            while len(c["ch"]) == 1 and not c["ids"]:
                (_, c), = c["ch"].items()
                n += 1
            v = len(parent)
            parent.append(pnode), seg.append(n), tok0.append(depth)
            for i in c["ids"]:
                leaf[i] = v
            rec(c, v, depth + n)
    rec(trie, 0, 0)
    return np.array(parent), np.array(seg), np.array(tok0), np.array(leaf)


def mse(trajs, p, SS, R, k):
    """Exact E|ghat - grad J|^2 of impl tree_td_cred (defaults except k) over all G-multisets."""
    gJ = (p * R) @ SS.sum(1)
    tot, wsum = 0.0, 0.0
    for ms in itertools.combinations_with_replacement(range(len(trajs)), G):
        _, cnt = np.unique(ms, return_counts=True)
        w = math.factorial(G) / np.prod([math.factorial(c) for c in cnt]) * np.prod(p[list(ms)])
        parent, seg, tok0, leaf = radix([list(trajs[i]) for i in ms])
        cf, cr, (pg, pv, Af, Ar) = E11.tree_td_cred(parent, leaf, R[list(ms)], k=k)
        gh = np.zeros(SS.shape[2])
        for g, v, f, r in zip(pg, pv, Af, Ar):
            gh += f * SS[ms[g], tok0[v]]
            for t in range(tok0[v] + 1, tok0[v] + seg[v]):
                gh += r * SS[ms[g], t]
        tot += w * np.sum((gh / G - gJ) ** 2)
        wsum += w
    assert abs(wsum - 1) < 1e-9
    return tot


if __name__ == "__main__":
    assert E11.K_CRED == 2.0 and E11.G_MIN_CRED <= G
    scale, ss_center = 1.0, -2.0
    num = den = 0.0
    per = []
    for q in range(B):
        f = (q + 0.5) / B
        trajs, p, SS, R = context(9000 + q, scale, ss_center + 1.5 * (f - 0.5))
        m_blup, m_loo = mse(trajs, p, SS, R, E11.K_CRED), mse(trajs, p, SS, R, math.inf)
        num, den = num + m_blup, den + m_loo
        per.append(m_blup / m_loo)
    ratio = num / den
    print(f"G = {G}, B = {B} contexts, standard-normal logits, binary reward = [last token == 1]")
    print(f"per-context BLUP(k=2)/LOO: min {min(per):.3f}, median {np.median(per):.3f}, max {max(per):.3f}; "
          f"{sum(r > 1 for r in per)}/{B} contexts lose")
    print(f"batch-level MSE ratio BLUP(k = 2, impl defaults) / LOO = {ratio:.4f}")
    assert ratio > 1.03
    print("KILL-E11 batch-level late no-loss: reproduced")
```
