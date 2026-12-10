# KILL-E11 (F2 cross-fitted batch k): one loud prompt among quiet ones makes F2 worse than every fixed k of its grid

*Status:* written by the coord-3 adversarial counterexample hunter `cx4` (wave 4), 2026-12-03, against e11-theorist's
repair candidate F2 (PART_E11 §6d). The reproduction script exits 0 in about 10 s. It computes exact per-k MSEs by
running every multiset through `impl/e11_tree_td_switch.py`, and the law of k_hat by a fixed-seed simulation of exact
multiset draws. e11's own evaluator (`f2_select.evaluate`: closed form plus simulated law) gives the same numbers
(1.1446 / 1.1178).

## False statement
PART_E11 row F2 / §6d: the cross-fitted batch rule `k_hat_q = argmin_{k in {1,2,4,8,16,inf}} sum_{q' != q} |ghat_{q'}(k)|^2`
"tracks the best fixed k of the batch" and "removes the batch-level late loss" (recommended as the opt-in auto-k for
B >= 32). Exactness (k_hat_q reads other prompts only) is **not** attacked; it holds.

## Counterexample
B - 1 nearly solved, early-decided prompts (J = 0.999), plus **one** late-decided prompt with standard-normal logits
(J = 0.52, reward = [last token == 1]). K = 2 + STOP, Lmax = 2, G = 8, impl default rule (ancestor fallback, G_MIN = 8).

| | k = 1 | 2 | 4 | 8 | 16 | LOO | **F2** |
|---|---|---|---|---|---|---|---|
| quiet prompt, MSE / LOO | 0.984 | 0.989 | 0.993 | 0.996 | 0.998 | 1 | — |
| loud prompt, MSE / LOO | 1.185 | 1.117 | 1.066 | 1.035 | 1.018 | 1 | — |
| batch, B = 32 | 1.142 | 1.090 | 1.051 | 1.027 | 1.014 | **1.000** | **1.1446** |
| batch, B = 64 | 1.114 | 1.072 | 1.040 | 1.021 | 1.011 | **1.000** | **1.1179** |

P(k_hat) for the loud prompt is **1.0 on k = 1**. For a quiet prompt it is 0.28 on k = 1 and 0.66 on LOO.

Variants (e11's evaluator): one late prompt with Lmax 3-6 among 31 nearly solved Lmax = 2 prompts gives 1.021-1.076 at
B = 32 and 1.028 at B = 64 (`scratch/coord-3/wave4/cx/e11_f2_loud3.py`). Every time it is worse than every fixed k; the best fixed k is at or
near LOO (0.998-1.000).

## Mechanism
Cross-fitting never lets a prompt influence its own k.
- **The loud prompt.** When one prompt dominates the batch MSE (the hard, high-variance prompt late in training, when the
  rest are nearly solved), its k_hat is decided by the quiet majority. The quiet prompts' small, consistent preference for
  k = 1 wins with probability 1, so the dominant prompt runs at its worst k.
- **The quiet prompts.** Their k_hat sees the loud prompt's large paired differences and mostly selects LOO, so they also
  lose their own small gain.
- **Net effect.** The batch pays the loud prompt's k = 1 loss and gets none of the quiet gain: F2 is worse than every
  member of its grid. More quiet prompts (larger B) do not help, because the loud prompt's selection only becomes more
  certain.

This is the same structure as KILL-E5-K1 (cx3: cross-fitted plug-ins with one atypical context).

## What survives
- F2's exactness (strict exclusivity).
- F2 on homogeneous or balanced batches. With the correct sampling law it picks LOO on e11's G = 8 adversary at
  B >= 16 (1.0002, checked here). e11's reported late, early and intermediate numbers are not contested.
- Fix directions:
  - **Self-inclusive with a correction.** Use a stratified or self-inclusive criterion with a bias correction. The
    inclusive version is biased (4.6e-4, as e11 pins), but only at O(1/B).
  - **Weighting.** Weight the criterion by a per-prompt leave-one-out loudness estimate.
  - **Per-prompt fallback.** Fall back to LOO for a prompt whose own forward-computable energy or variance proxy (from
    other samples or logits only) exceeds the batch median by a factor.

  Each needs its own exactness check.

## Side finding (tooling, not a kill)
`scratch/coord-3/wave4/e11/adv_search.py` `ctx_logits` rebuilds `p` / `S` for new logits but keeps the **old policy's
`cdf`**, so `c.sample()` draws from the original policy:
- F2 on the adversary with the stale cdf gives 1.465 (k = 1 always); with the correct cdf it gives 1.0002.
- MC of the adversary ratio gives 0.978 with the stale cdf and **1.3017** with the correct cdf (exact 1.2985).

PART_E11 §5's explanation of its MC under-report ("1.09 ... because the table loads on trajectories of probability about
1e-4") is therefore wrong: the worst-case table loads on trajectories with p = 0.43 and 0.40. The likely cause is the
stale cdf.

## Reproduction (self-contained apart from the attacked `impl/` module; exits 0)
Source copy: `scratch/coord-3/wave4/cx/kill_scripts/kill_e11_f2_loud_context.py`.

```python
"""KILL-E11 (F2 cross-fitted batch k): PART_E11 Sec. 6d / row F2 claims that the cross-fitted batch-k rule
    k_hat_q = argmin_{k in {1, 2, 4, 8, 16, inf}} sum_{q' != q} |ghat_{q'}(k)|^2
"tracks the best fixed k of the batch" and "removes the batch-level late loss" (recommended opt-in auto-k for B >= 32).
Counterexample: ONE loud late-decided prompt (standard-normal logits, J = 0.52) among B - 1 nearly solved early-decided
prompts (J = 0.999).  The quiet majority prefers k = 1; the loud prompt dominates the batch MSE and prefers LOO.  Cross-
fitting hands the loud prompt the quiet majority's k = 1 (it never sees itself) and hands the quiet prompts the loud
prompt's LOO.  F2 is WORSE than every fixed k of its own grid and 14 % worse than LOO at B = 32 (11 % at B = 64).
Exact per-k MSEs: every 8-multiset of each prompt is passed through impl/e11 tree_td_cred (the deployed rule, ancestor
fallback).  The law of k_hat: fixed-seed simulation of independent multiset draws (exact multinomial weights) of the
OTHER prompts, using the exact per-multiset |ghat(k)|^2 (k_hat_q never reads prompt q: exactness holds, the risk of
prompt q is sum_k P(k_hat_q = k) MSE_q(k))."""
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

KT, LMAX, G = 2, 2, 8                                           # 2 tokens + STOP (= 2), horizon 2: 7 trajectories
KGRID = [1.0, 2.0, 4.0, 8.0, 16.0, math.inf]


def prompt(seed, scale, stop_shift, kind):
    rng = np.random.default_rng(seed)
    hists = [h for l in range(LMAX) for h in itertools.product(range(KT), repeat=l)]
    hidx = {h: i for i, h in enumerate(hists)}
    A = KT + 1
    lg = scale * rng.standard_normal((len(hists), A))
    lg[:, KT] += stop_shift
    if kind == "quiet":                                         # nearly solved, decided by the first token
        P0 = np.exp(lg[0] - lg[0].max())
        good = int(np.argmax(P0[:KT]))
        lg[0, good] += 6.0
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
    R = np.array([float(t[0] == good) for t in trajs]) if kind == "quiet" else \
        np.array([float(t[-1] == 1) for t in trajs])            # loud: late-decided, last token == 1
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


def tables(trajs, p, SS, R):
    """Exact multiset weights w (M,), |ghat_m(k)|^2 (M, K) and MSE(k) (K,) through impl tree_td_cred."""
    gJ = (p * R) @ SS.sum(1)
    ms = list(itertools.combinations_with_replacement(range(len(trajs)), G))
    w, S2, E2 = np.empty(len(ms)), np.empty((len(ms), len(KGRID))), np.empty((len(ms), len(KGRID)))
    for r, m in enumerate(ms):
        _, cnt = np.unique(m, return_counts=True)
        w[r] = math.factorial(G) / np.prod([math.factorial(c) for c in cnt]) * np.prod(p[list(m)])
        parent, seg, tok0, leaf = radix([list(trajs[i]) for i in m])
        for j, k in enumerate(KGRID):
            cf, cr, (pg, pv, Af, Ar) = E11.tree_td_cred(parent, leaf, R[list(m)], k=k)
            gh = np.zeros(SS.shape[2])
            for g, v, f, a in zip(pg, pv, Af, Ar):
                gh += f * SS[m[g], tok0[v]]
                for t in range(tok0[v] + 1, tok0[v] + seg[v]):
                    gh += a * SS[m[g], t]
            gh /= G
            S2[r, j], E2[r, j] = gh @ gh, (gh - gJ) @ (gh - gJ)
    assert abs(w.sum() - 1) < 1e-9
    return w, S2, w @ E2


def f2_batch(B, wq, Sq, mq, wl, Sl, ml, nsim=20000, seed=0):
    rng = np.random.default_rng(seed)
    Q = rng.choice(len(wq), size=(nsim, B - 1), p=wq)          # independent multisets of the quiet prompts
    L = rng.choice(len(wl), size=nsim, p=wl)                    # and of the loud prompt
    crit_quiet = Sq[Q].sum(1)                                   # (nsim, K)
    p_loud = np.bincount(np.argmin(crit_quiet, 1), minlength=len(KGRID)) / nsim      # loud prompt: the B-1 others
    crit_q = crit_quiet - Sq[Q[:, -1]] + Sl[L]                  # a quiet prompt: B-2 quiet others + the loud one
    p_quiet = np.bincount(np.argmin(crit_q, 1), minlength=len(KGRID)) / nsim
    loo = ml[-1] + (B - 1) * mq[-1]
    f2 = (p_loud @ ml + (B - 1) * p_quiet @ mq) / loo
    fixed = (ml + (B - 1) * mq) / loo
    return f2, fixed, p_loud, p_quiet


if __name__ == "__main__":
    assert E11.G_MIN_CRED <= G
    wq, Sq, mq = tables(*prompt(500, 1.0, -1.0, "quiet"))
    wl, Sl, ml = tables(*prompt(9014, 1.0, -3.0, "loud"))
    print("quiet prompt MSE(k)/MSE(LOO):", np.round(mq / mq[-1], 4), " loud prompt:", np.round(ml / ml[-1], 4))
    for B in (32, 64):
        f2, fixed, pl, pq = f2_batch(B, wq, Sq, mq, wl, Sl, ml, seed=B)
        print(f"B = {B}: F2 batch MSE / LOO = {f2:.4f};  fixed k = {KGRID}: {np.round(fixed, 4).tolist()}")
        print(f"        P(k_hat) loud prompt {np.round(pl, 3).tolist()}, quiet prompt {np.round(pq, 3).tolist()}")
        assert f2 > fixed.max() + 1e-3 and f2 > 1.10 - (B == 64) * 0.03   # worse than EVERY fixed k (incl. LOO = best)
    print("KILL-E11 F2 loud-context: reproduced")
```
