# KILL-E11 (structural per-node k): a reward-free k[v] built from the current tree breaks exact unbiasedness

*Status:* written by the coord-3 adversarial counterexample hunter `cx4` (wave 4), 2026-12-03.
*Resolution:* after this report, `builder` restricted the impl docstring to count-only k (an array k[v] = f(cnt[v]) or a callable k(cnt)) and cites this kill. The impl still accepts any array, so the script below still reproduces the bias for a structural array. The regression test is `test_e11_count_only_k_regression` in `scratch/coord-3/wave4/cx/test_cx4_fuzz.py`. PART_E11 §7 should be updated to match.
The reproduction script exits 0 in about 12 s (exact enumeration through `impl/e11_tree_td_switch.py` itself).

## False statement
`impl/e11_tree_td_switch.py` (docstring) and PART_E11 §7, "Invariant for k":
"k may be a scalar or a per-node array k[v] (shape (V,)) that depends on tree structure (depth, counts), on other
contexts or on earlier iterations; it MUST NOT be computed from this group's rewards", with every such rule claimed
exactly unbiased (E11.1).

## Counterexample
This is exact enumeration of all G-multisets of a tabular world (2 tokens + STOP, per-history logits, 1 random draw
per seed), passed through `tree_td_cred` with the impl defaults (`G_MIN_CRED = 8`). The table gives the relative
bias `|E ghat - grad J| / |grad J|`.

| k used by `tree_td_cred` | early, G = 8, Lmax = 2 | late, G = 8, Lmax = 2 | late, G = 3, Lmax = 3 (`g_min = 1`) |
|---|---|---|---|
| scalar k = 2 | 5.4e-15 | 5.5e-15 | 2.2e-15 |
| k[v] = 0.5 cnt[v] (counts) | 5.4e-15 | 1.0e-14 | 2.1e-15 |
| **k[v] = 1 + token depth of v** | **2.4e-3** | **2.2e-4** | **2.6e-3** |
| **k[v] = 1 + #children(v)** | **8.2e-3** | **1.4e-3** | **1.0e-2** |
| **k[v] = 8 at leaves, 1 inside** | **1.1e-2** | **1.0e-3** | **1.4e-2** |

The same holds in the flat per-step model (`scratch/coord-3/wave4/cx/e11_structk.py`): a node-local BLUP with
k = 0 if the history branches, else infinity, has bias 8e-3 against |grad J| = 0.19.

## Mechanism
Lemma 0 of THM-E2 needs every baseline of sample g at step t to be a function of `(z_(g,<t), tau_(-g))`. The pair
layout reads `k[u]` for the first token of the edge u -> v and `k[v]` (the **lower** node) for every further token.
The following all depend on g's **own** next or future tokens:
- whether a history is a radix node at all;
- how many children a node has;
- whether it is a leaf;
- the token depth of the lower node v, which is where the next branch occurs.

So these k are not measurable and Cor 0(iii) applies: the baseline reads the sample's own current token.
`cnt[w]` of the node that is read is `1 + #others through the history`, so it is measurable.

## What survives
- Theorem E11.1 **as stated in PART_E11 §2**: measurability with respect to `sigma(z_(g,<t), tau_(-g), other contexts)`.
  Only the paraphrase "tree structure (depth, counts)" is too broad.
- Scalar k, k[w] = f(cnt[w], G_q), and k built from other contexts, earlier iterations, or the policy at the history
  (for example PART_E11 F1's CV_e(h)) are exact. Both the impl and the flat model agree to 1e-14.
- Suggested invariant: k[w] may read only cnt[w], G, the policy at the history and data outside this group. It must not
  read depth, children or leaf features of the current tree.

## Reproduction (self-contained apart from the attacked `impl/` module; exits 0)
Source copy: `scratch/coord-3/wave4/cx/kill_scripts/kill_e11_structural_k.py`.

```python
"""KILL-E11 (structural per-node k): impl/e11_tree_td_switch.py tree_td_cred documents that "k may be a scalar or a
per-node array k[v] (shape (V,)) that depends on tree structure (depth, counts) ... it MUST NOT be computed from this
group's rewards", and PART_E11 Sec. 7 ("Invariant for k") says the same.  A reward-free k[v] built from the current
group's tree structure is NOT exactly unbiased: exact enumeration of all G-multisets of a tabular world, through the
impl itself, gives a bias of 0.1 - 1.4 % of |grad J| for k[v] = 1 + token depth of v, 1 + #children(v), or a
leaf / internal switch, while scalar k and k[v] = f(cnt[v]) are exact to 1e-15.

Mechanism: the first token of edge u -> v reads k[u] and every further token reads k[v] (the lower node).  Whether a
history is a radix node, how many children it has, and the depth of the lower node v all depend on sample g's OWN
next / future tokens, so k is not a function of (z_{g,<t}, tau_{-g}) and THM-E2 Lemma 0 fails (Cor 0(iii)).  cnt[w]
of the node that is read is 1 + #others through the history, which is measurable: count-based k survives."""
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

KT = 2                                                           # 2 tokens + STOP


def world(seed, reward, LMAX):
    rng = np.random.default_rng(seed)
    hists = [h for l in range(LMAX) for h in itertools.product(range(KT), repeat=l)]
    hidx = {h: i for i, h in enumerate(hists)}
    A = KT + 1
    lg = rng.standard_normal((len(hists), A))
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
    last = np.array([t[-1] for t in trajs]); L = np.array([len(t) for t in trajs])
    R = ((last + L) % 2 == 0).astype(float) if reward == "late" else (np.array([t[0] for t in trajs]) == 0) * 1.0
    return trajs, p, SS, R


def radix(seqs):
    """Radix tree of one group in pre-order: parent, seg (tokens on the edge), tok0 (index of its first token), leaf."""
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


def exact_bias(seed, reward, G, kfun, LMAX, **kw):
    trajs, p, SS, R = world(seed, reward, LMAX)
    T = len(trajs)
    Eg = np.zeros(SS.shape[2])
    for ms in itertools.combinations_with_replacement(range(T), G):
        _, cnt = np.unique(ms, return_counts=True)
        w = math.factorial(G) / np.prod([math.factorial(c) for c in cnt]) * np.prod(p[list(ms)])
        parent, seg, tok0, leaf = radix([list(trajs[i]) for i in ms])
        cf, cr, (pg, pv, Af, Ar) = E11.tree_td_cred(parent, leaf, R[list(ms)], k=kfun(parent, seg, tok0, leaf), **kw)
        for g, v, f, r in zip(pg, pv, Af, Ar):
            Eg += w / G * f * SS[ms[g], tok0[v]]
            for t in range(tok0[v] + 1, tok0[v] + seg[v]):
                Eg += w / G * r * SS[ms[g], t]
    gJ = (p * R) @ SS.sum(1)
    return np.linalg.norm(Eg - gJ) / np.linalg.norm(gJ)


def subtree_cnt(parent, leaf):
    c = np.bincount(leaf, minlength=len(parent)).astype(float)
    for v in range(len(parent) - 1, 0, -1):
        c[parent[v]] += c[v]
    return c


RULES = {
    "scalar k = 2": lambda par, seg, t0, leaf: 2.0,
    "k[v] = 0.5 cnt[v] (counts)": lambda par, seg, t0, leaf: 0.5 * subtree_cnt(par, leaf),
    "k[v] = 1 + token depth of v": lambda par, seg, t0, leaf: 1.0 + (t0 + seg),
    "k[v] = 1 + #children(v)": lambda par, seg, t0, leaf: 1.0 + np.bincount(par[par >= 0], minlength=len(par)),
    "k[v] = 8 at leaves, 1 inside": lambda par, seg, t0, leaf: np.where(np.bincount(par[par >= 0], minlength=len(par))
                                                                        == 0, 8.0, 1.0),
}

if __name__ == "__main__":
    print(f"impl default guard G_MIN_CRED = {E11.G_MIN_CRED}, K_CRED = {E11.K_CRED}")
    for seed, reward, G, LMAX, kw in ((3, "late", 8, 2, {}), (0, "early", 8, 2, {}), (1, "late", 3, 3, dict(g_min=1))):
        res = {name: exact_bias(seed, reward, G, f, LMAX, **kw) for name, f in RULES.items()}
        for name, rel in res.items():
            print(f"seed {seed} {reward:5s} G={G} Lmax={LMAX} {kw}  {name:30s} |E ghat - grad J| / |grad J| = {rel:.3e}")
        assert res["scalar k = 2"] < 1e-12 and res["k[v] = 0.5 cnt[v] (counts)"] < 1e-12      # exact (rounding)
        for name in ("k[v] = 1 + token depth of v", "k[v] = 1 + #children(v)", "k[v] = 8 at leaves, 1 inside"):
            assert res[name] > 1e-4, (name, res[name])                                         # >= 1e8 x rounding
    print("KILL-E11 structural per-node k: reproduced")
```
