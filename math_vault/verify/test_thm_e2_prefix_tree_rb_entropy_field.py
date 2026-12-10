"""Gate-2 machine verification for THM-E2 — E2 (prefix-tree estimators, entropy-modulated fields).

Merged by coordinator math-swarm-3-stochastic-dynamical from self-contained part files (sources listed in the
PART banners below; colliding top-level helper names are prefixed with the part tag). Each part is exact enumeration,
exact rational/SymPy arithmetic, 50-80 digit mpmath, or binary64/binary32/(1,8,7) rounding experiments with asserted
bounds; no Monte Carlo tolerance is used for any identity. Run: pytest -q verify/test_thm_e2_prefix_tree_rb_entropy_field.py
"""
from __future__ import annotations


# ====================================================================================================
# PART [e2a]  (merged from scratch/coord-3/e2-tree/test_e2_tree.py)
# ====================================================================================================
"""E2 Part A -- prefix-tree score estimators: exact machine verification (self-contained).

Everything is exact enumeration (no Monte Carlo) on small softmax sequence policies with a stop action.
Model I = G i.i.d. trajectories (coincidental sharing); Model F = designed forking with rule nu(h).
Targets A0-A7 as stated in PART_A.md (same directory).  Runtime budget: <= 6 s.
"""

import itertools
import math
from fractions import Fraction

import numpy as np

_e2a_TOL = 1e-12


# =============================================================================== model
class _e2a_Model:
    """Tokens 0..K-1 plus stop (=K); a trajectory ends at stop or at length Lmax.
    logits[h, z] = <F[h, z, :], theta>; feat_dim=None is the tabular parametrisation."""

    def __init__(self, K=2, Lmax=3, seed=0, scale=1.0, feat_dim=None, reward=None):
        rng = np.random.default_rng(seed)
        self.K, self.Lmax, self.A = K, Lmax, K + 1
        self.hists = [h for l in range(Lmax) for h in itertools.product(range(K), repeat=l)]
        self.hidx = {h: i for i, h in enumerate(self.hists)}
        H, A = len(self.hists), K + 1
        if feat_dim is None:
            pdim = H * A
            F = np.eye(pdim).reshape(H, A, pdim)
        else:
            pdim = feat_dim
            F = rng.normal(size=(H, A, pdim))
        theta = rng.normal(size=pdim) * scale
        logits = F @ theta
        P = np.exp(logits - logits.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        self.F, self.P, self.pdim, self.H = F, P, pdim, H
        self.step_score = F - np.einsum("hz,hzp->hp", P, F)[:, None, :]
        trajs = []
        for h in self.hists:
            trajs.append(h + (K,))
            if len(h) == Lmax - 1:
                trajs.extend(h + (z,) for z in range(K))
        self.trajs = trajs
        self.tidx = {t: i for i, t in enumerate(trajs)}
        T = self.T = len(trajs)
        self.len = np.array([len(t) for t in trajs])
        self.pid = -np.ones((T, Lmax), dtype=np.int64)
        self.tok = -np.ones((T, Lmax), dtype=np.int64)
        self.p = np.ones(T)
        self.SS = np.zeros((T, Lmax, pdim))
        for i, t in enumerate(trajs):
            for s in range(len(t)):
                h, z = self.hidx[t[:s]], t[s]
                self.pid[i, s], self.tok[i, s] = h, z
                self.p[i] *= P[h, z]
                self.SS[i, s] = self.step_score[h, z]
        self.S = self.SS.sum(1)
        self.R = rng.uniform(size=T) if reward is None else np.asarray(reward, float)
        self.refresh()

    def refresh(self):
        H, A = self.H, self.A
        self.pi = np.zeros(H)
        num, den = np.zeros((H, A)), np.zeros((H, A))
        for i in range(self.T):
            for s in range(self.len[i]):
                h, z = self.pid[i, s], self.tok[i, s]
                self.pi[h] += self.p[i]
                num[h, z] += self.p[i] * self.R[i]
                den[h, z] += self.p[i]
        self.Q = num / den
        self.V = (self.P * self.Q).sum(1)
        self.J = float(self.p @ self.R)
        self.local = np.einsum("hz,hzp,hz->hp", self.P, self.step_score, self.Q)  # sum_z grad p(z|h) Q(h,z)
        self.gradJ = (self.p * self.R) @ self.S

    def field(self, w):
        """sum_h pi(h) w(h) sum_z grad p(z|h) Q(h,z)."""
        return (self.pi * np.asarray(w, float)) @ self.local


# =============================================================================== Model I enumeration
def _e2a_multisets(m, G):
    """All multisets of size G of trajectories with their exact probabilities (multinomial * prod p)."""
    arr = np.array(list(itertools.combinations_with_replacement(range(m.T), G)), dtype=np.int64)
    run = np.ones(arr.shape, dtype=np.int64)
    for g in range(1, G):
        run[:, g] = np.where(arr[:, g] == arr[:, g - 1], run[:, g - 1] + 1, 1)
    w = math.factorial(G) / run.prod(1) * m.p[arr].prod(1)
    return arr, w


def _e2a_node_stats(m, arr):
    """R[g], N(h_{g,t}), reward sum through h_{g,t}, alive mask; plus the same for the child edge."""
    M, G = arr.shape
    R = m.R[arr]
    N, SR = np.zeros((M, G, m.Lmax)), np.zeros((M, G, m.Lmax))
    NE, SE = np.zeros((M, G, m.Lmax)), np.zeros((M, G, m.Lmax))
    alive = np.zeros((M, G, m.Lmax), dtype=bool)
    for t in range(m.Lmax):
        pt, zt = m.pid[arr, t], m.tok[arr, t]
        ok = pt >= 0
        same = (pt[:, :, None] == pt[:, None, :]) & ok[:, :, None]
        N[:, :, t], SR[:, :, t] = same.sum(2), (same * R[:, None, :]).sum(2)
        samee = same & (zt[:, :, None] == zt[:, None, :])
        NE[:, :, t], SE[:, :, t] = samee.sum(2), (samee * R[:, None, :]).sum(2)
        alive[:, :, t] = ok
    return R, N, SR, NE, SE, alive


def _e2a_w_incl(G, pi, rd=None):
    """w_G(pi) = 1 - (1 - (1-pi)^G) / (G pi), evaluated in the cancellation-free form
    w_G(pi) = (pi/G) * sum_{i=0}^{G-2} (G-1-i) (1-pi)^i   (all terms nonnegative; Horner in x = 1-pi).
    rd: optional rounding hook after every operation (low-precision emulation, scalar pi only)."""
    if rd is None:
        pi = np.asarray(pi, float)
        x, acc = 1.0 - pi, 0.0 * pi
        for i in range(G - 2, -1, -1):
            acc = acc * x + (G - 1 - i)
        return pi * acc / G
    x, acc = rd(1.0 - pi), 0.0
    for i in range(G - 2, -1, -1):
        acc = rd(rd(acc * x) + (G - 1 - i))
    return rd(rd(pi * acc) / G)


def _e2a_w_incl_naive(G, pi):
    """Textbook form of w_G; catastrophic cancellation as pi -> 0 (kept only to demonstrate the failure)."""
    return 1.0 - (1.0 - (1.0 - pi) ** G) / (G * pi)


def _e2a_coefs(m, arr):
    """Per-(row, g, t) advantage coefficients of the Model I estimators (estimator = (1/G) sum coef * s)."""
    R, N, SR, NE, SE, alive = _e2a_node_stats(m, arr)
    M, G = arr.shape
    out = {}
    out["plain"] = alive * R[:, :, None]
    out["loo_group"] = alive * (R - (R.sum(1, keepdims=True) - R) / max(G - 1, 1))[:, :, None]
    Nn = np.where(alive, N, 1)
    out["incl"] = alive * (R[:, :, None] - SR / Nn)
    out["edge_td"] = alive * (SE / np.where(alive, NE, 1) - SR / Nn)  # Vhat(child) - Vhat(parent)
    for fb in ("zero", "parent"):
        c = np.zeros((M, G, m.Lmax))
        b_prev = np.zeros((M, G))
        for t in range(m.Lmax):
            shared = N[:, :, t] >= 2
            loo = (SR[:, :, t] - R) / np.where(shared, N[:, :, t] - 1, 1)
            b = np.where(shared, loo, 0.0 if fb == "zero" else b_prev)
            c[:, :, t] = np.where(alive[:, :, t], R - b, 0.0)
            b_prev = b
        out["sib_" + fb] = c
    ht = np.zeros((M, G, m.Lmax))
    for t in range(m.Lmax):
        pt = m.pid[arr, t]
        ok = pt >= 0
        ht[:, :, t] = np.where(ok, out["incl"][:, :, t] / _e2a_w_incl(G, m.pi[np.where(ok, pt, 0)]), 0.0)
    out["incl_ht"] = ht
    out["_stats"] = (R, N, SR, NE, SE, alive)
    return out


def _e2a_est(m, arr, coef):
    return np.einsum("mgt,mgtp->mp", coef, m.SS[arr]) / arr.shape[1]


def _e2a_moments(w, est):
    mean = w @ est
    return mean, float(w @ (est**2).sum(1) - mean @ mean)


# =============================================================================== A5: exact RB weights
def _e2a_rb_moments(p, G, R=None, rd=None, normalize=True):
    """Conditional moments of the multiplicities given the distinct set D (|D| = k = len(p)).

    Returns EN[j] = E[N_j | D] and, if R is given, C[j] = E[N_j * sum_l N_l R_l | D].
    Truncated power series with NONNEGATIVE terms only (prefix/suffix products, dual numbers for C):
      E[N_j | D] = q_j [x^{G-k}] e^{q_j x} prod_{i != j} f_i(x) / [x^{G-k}] prod_i f_i(x),  f_i = (e^{q_i x}-1)/x.
    rd: optional rounding hook applied after every arithmetic operation (low-precision emulation)."""
    rd = rd or (lambda x: x)
    k = len(p)
    assert 1 <= k <= G
    q = [float(x) for x in p]
    if normalize:
        tot = sum(q)
        q = [x / tot for x in q]
    deg = G - k

    def series(qi, shift):  # shift=1: f_i ; shift=0: e_i
        c = [qi if shift else 1.0]
        for n in range(1, deg + 1):
            c.append(rd(rd(c[-1] * qi) / (n + shift)))
        return c

    def conv(a, b):
        out = []
        for n in range(deg + 1):
            s = 0.0
            for i in range(n + 1):
                if a[i] != 0.0 and b[n - i] != 0.0:
                    s = rd(s + rd(a[i] * b[n - i]))
            out.append(s)
        return out

    def axpy(a, c, b):  # a + c*b
        return [rd(x + rd(c * y)) for x, y in zip(a, b)]

    f = [series(qi, 1) for qi in q]
    e = [series(qi, 0) for qi in q]
    one = [1.0] + [0.0] * deg
    zero = [0.0] * (deg + 1)
    dual = R is not None
    pre0, preb = [one], [zero]
    for i in range(k):
        pre0.append(conv(pre0[-1], f[i]))
        if dual:
            preb.append(axpy(conv(preb[-1], f[i]), R[i] * q[i], conv(pre0[-2], e[i])))
    suf0, sufb = [one], [zero]
    for i in range(k - 1, -1, -1):
        suf0.append(conv(suf0[-1], f[i]))
        if dual:
            sufb.append(axpy(conv(sufb[-1], f[i]), R[i] * q[i], conv(suf0[-2], e[i])))
    suf0, sufb = suf0[::-1], sufb[::-1]
    denom = pre0[k][deg]
    EN, C = [], []
    for j in range(k):
        loo0 = conv(pre0[j], suf0[j + 1])
        a = 0.0
        for n in range(deg + 1):
            a = rd(a + rd(e[j][n] * loo0[deg - n]))
        EN.append(rd(rd(q[j] * a) / denom))
        if dual:
            loob = [x + y for x, y in zip(conv(pre0[j], sufb[j + 1]), conv(preb[j], suf0[j + 1]))]
            cross = q[j] * sum(e[j][n] * loob[deg - n] for n in range(deg + 1)) / denom
            a2 = sum(e[j][n] * loo0[deg - 1 - n] for n in range(deg)) if deg >= 1 else 0.0
            C.append(cross + R[j] * (EN[j] + q[j] ** 2 * a2 / denom))
    return (np.array(EN), np.array(C)) if dual else np.array(EN)


def _e2a_rb_bound_ops(k, G):
    """Number M of rounding factors in the nonnegative-series evaluation of E[N_j|D]: rel.err <= gamma_M."""
    return 2 * k * (3 * (G - k) + 1) + 2


def _e2a_rn(x, bits=8):
    """Round to `bits` significant bits, nearest-even ((1,8,7) has 8 significant bits)."""
    if x == 0.0:
        return 0.0
    mant, ex = math.frexp(x)
    return math.ldexp(round(mant * 2.0**bits) / 2.0**bits, ex)


def _e2a_incl_excl(q, G, j, rd=None):
    """Inclusion-exclusion formula for E[N_j | D] (signed sum; numerically unstable)."""
    rd = rd or (lambda x: x)
    k = len(q)
    W = num = 0.0
    for mask in range(1 << k):
        S = [i for i in range(k) if mask >> i & 1]
        sig = 0.0
        for i in S:
            sig = rd(sig + q[i])
        sgn = -1.0 if (k - len(S)) % 2 else 1.0
        term = 1.0
        for _ in range(G):
            term = rd(term * sig)
        W = rd(W + sgn * term)
        if j not in S:
            base = rd(sig + q[j])
            term = 1.0
            for _ in range(G - 1):
                term = rd(term * base)
            num = rd(num - sgn * term)  # sign (-1)^(k-1-|S|)
    return G * q[j] * num / W if W != 0 else float("nan")


def _e2a_support_groups(arr):
    keys, sets = {}, []
    ids = np.zeros(len(arr), dtype=np.int64)
    for r, row in enumerate(arr.tolist()):
        key = tuple(sorted(set(row)))
        if key not in keys:
            keys[key] = len(sets)
            sets.append(key)
        ids[r] = keys[key]
    return ids, sets


def _e2a_cond_mean(w, est, ids, nsets):
    wsum = np.bincount(ids, weights=w, minlength=nsets)
    out = np.stack([np.bincount(ids, weights=w * est[:, c], minlength=nsets) for c in range(est.shape[1])], 1)
    return wsum, out / wsum[:, None]


# =============================================================================== Model F enumeration
def _e2a_enum_trees(m, nu):
    """All trees of the forking design nu (dict history -> #children) with probabilities.
    tree = ('L', traj_idx) | ('N', hidx, ((token, subtree), ...))."""
    memo = {}

    def rec(h):
        if h in memo:
            return memo[h]
        hi = m.hidx[h]
        one = []
        for z in range(m.A):
            hz = h + (z,)
            if z == m.K or len(hz) == m.Lmax:
                one.append((m.P[hi, z], (z, ("L", m.tidx[hz]))))
            else:
                one.extend((m.P[hi, z] * ps, (z, sub)) for ps, sub in rec(hz))
        out = []
        for combo in itertools.product(one, repeat=nu[h]):
            pr = 1.0
            for c in combo:
                pr *= c[0]
            out.append((pr, ("N", hi, tuple(c[1] for c in combo))))
        memo[h] = out
        return out

    return rec(())


def _e2a_leaves(tree, w=1.0, acc=None):
    acc = [] if acc is None else acc
    if tree[0] == "L":
        acc.append((w, tree[1]))
    else:
        for _, sub in tree[2]:
            _e2a_leaves(sub, w / len(tree[2]), acc)
    return acc


def _e2a_rbar(m, tree):
    if tree[0] == "L":
        return m.R[tree[1]]
    return sum(_e2a_rbar(m, sub) for _, sub in tree[2]) / len(tree[2])


def _e2a_est_tree(m, tree, mode):
    """Tree-uniform estimators: 'plain', 'loo' (LOO-sibling, nearest-fork fallback, 0 above), 'incl'."""
    g = np.zeros(m.pdim)

    def rec(node, w, b_inh):
        if node[0] == "L":
            return
        hi, ch = node[1], node[2]
        n = len(ch)
        rb = [_e2a_rbar(m, sub) for _, sub in ch]
        tot = sum(rb)
        for i, (z, sub) in enumerate(ch):
            b = 0.0
            if mode == "plain":
                adv = rb[i]
            elif mode == "loo":
                b = (tot - rb[i]) / (n - 1) if n >= 2 else b_inh
                adv = rb[i] - b
            else:
                adv = rb[i] - tot / n
            g[:] += (w / n) * adv * m.step_score[hi, z]
            rec(sub, w / n, b)

    rec(tree, 1.0, 0.0)
    return g


def _e2a_tilt_lambda(m, nu):
    """lambda(tau) = prod_t nu(h_t) * E[1/#leaves | spine = tau], computed without enumerating trees
    (leaf-count distributions by convolution)."""
    memo = {}

    def conv(a, b):
        o = {}
        for x, px in a.items():
            for y, py in b.items():
                o[x + y] = o.get(x + y, 0.0) + px * py
        return o

    def child_dist(h):
        hi, d = m.hidx[h], {}
        for z in range(m.A):
            hz = h + (z,)
            if z == m.K or len(hz) == m.Lmax:
                d[1] = d.get(1, 0.0) + m.P[hi, z]
            else:
                for c, pr in sub_dist(hz).items():
                    d[c] = d.get(c, 0.0) + m.P[hi, z] * pr
        return d

    def sub_dist(h):
        if h not in memo:
            d = {0: 1.0}
            for _ in range(nu[h]):
                d = conv(d, child_dist(h))
            memo[h] = d
        return memo[h]

    lam = np.zeros(m.T)
    for ti, tau in enumerate(m.trajs):
        prod, d = 1, {1: 1.0}
        for s in range(len(tau)):
            h = tau[:s]
            prod *= nu[h]
            for _ in range(nu[h] - 1):
                d = conv(d, child_dist(h))
        lam[ti] = prod * sum(pr / c for c, pr in d.items())
    return lam


# =============================================================================== two-level design
def _e2a_two_level_components(m, d, b0):
    """Exact prefix-level / continuation-level variance components (traces) and token costs."""
    groups = {}
    for i, t in enumerate(m.trajs):
        groups.setdefault(t[:d], []).append(i)
    X = m.R[:, None] * m.S
    Spre = m.SS[:, :d].sum(1)
    Sc = m.S - Spre
    c = dict(sigB=0.0, sigW=0.0, A=0.0, B=0.0, B1=0.0, K=0.0, cp=0.0, cc=0.0)
    mus = []
    for h, idx in groups.items():
        idx = np.array(idx)
        ph = m.p[idx].sum()
        q = m.p[idx] / ph
        V = q @ m.R[idx]
        EX = q @ X[idx]
        c["sigB"] += ph * (V - m.J) ** 2
        c["sigW"] += ph * (q @ (m.R[idx] - V) ** 2)
        c["A"] += ph * ((EX - m.gradJ) ** 2).sum()
        c["B"] += ph * (q @ ((X[idx] - EX) ** 2).sum(1))
        sp = Spre[idx[0]]
        mus.append((ph, (V - b0) * sp + q @ (m.R[idx, None] * Sc[idx])))
        Z = sp[None, :] * m.R[idx, None] + (m.R[idx, None] - V) * Sc[idx]
        four_z1 = q @ ((Z - q @ Z) ** 2).sum(1)
        psi = 0.5 * sp[None, None, :] * (m.R[idx, None, None] + m.R[None, idx, None]) + 0.5 * (
            m.R[idx, None, None] - m.R[None, idx, None]) * (Sc[idx][:, None, :] - Sc[idx][None, :, :])
        qq = q[:, None] * q[None, :]
        z2 = np.einsum("ij,ijp->", qq, (psi - np.einsum("ij,ijp->p", qq, psi)) ** 2)
        c["B1"] += ph * four_z1
        c["K"] += ph * (2 * z2 - four_z1)
        c["cp"] += ph * min(len(m.trajs[idx[0]]), d)
        c["cc"] += ph * (q @ np.maximum(m.len[idx] - d, 0))
    mean_b = sum(ph * mu for ph, mu in mus)
    c["A_b"] = sum(ph * ((mu - mean_b) ** 2).sum() for ph, mu in mus)
    return c, groups


def _e2a_enum_group(m, groups, d, n, b0):
    """One prefix group with n continuations: prob, Jhat, plain Y, fork-LOO Y, S_pre, Rbar."""
    Spre_all = m.SS[:, :d].sum(1)
    Sc_all = m.S - Spre_all
    P, Jh, Ypl, Ylo, SP = [], [], [], [], []
    for h, idx in groups.items():
        ph = m.p[idx].sum()
        q = m.p[idx] / ph
        for combo in itertools.product(range(len(idx)), repeat=n):
            ti = [idx[c] for c in combo]
            R = m.R[ti]
            sp = Spre_all[ti[0]]
            P.append(ph * np.prod(q[list(combo)]))
            Jh.append(R.mean())
            Ypl.append((R[:, None] * m.S[ti]).mean(0))
            if n >= 2:
                loo = (R.sum() - R) / (n - 1)
                Ylo.append(sp * (R.mean() - b0) + ((R - loo)[:, None] * Sc_all[ti]).mean(0))
            else:
                Ylo.append(Ypl[-1])
            SP.append(sp)
    return np.array(P), np.array(Jh), np.array(Ypl), np.array(Ylo), np.array(SP)


# =============================================================================== A7 algorithms
def _e2a_build_radix(seqs, rewards):
    """Radix (path-compressed) trie in pre-order: parent, seg (#tokens on edge), leaf multiplicity,
    leaf reward sum, and the list of (history, token) pairs on each edge."""
    root = {"ch": {}, "mult": 0, "R": 0.0}
    for s, r in zip(seqs, rewards):
        node = root
        for z in s:
            node = node["ch"].setdefault(z, {"ch": {}, "mult": 0, "R": 0.0})
        node["mult"] += 1
        node["R"] = r
    parent, seg, cnt0, sum0, edges = [-1], [0], [0], [0.0], [[]]

    def rec(node, hist, pidx):
        for z in sorted(node["ch"]):
            child, chain, h = node["ch"][z], [(hist, z)], hist + (z,)
            while len(child["ch"]) == 1 and child["mult"] == 0:
                (z2, c2), = child["ch"].items()
                chain.append((h, z2))
                h, child = h + (z2,), c2
            v = len(parent)
            parent.append(pidx); seg.append(len(chain)); edges.append(chain)
            cnt0.append(child["mult"]); sum0.append(child["mult"] * child["R"])
            rec(child, h, v)

    rec(root, (), 0)
    return np.array(parent), np.array(seg), np.array(cnt0, float), np.array(sum0), edges


def _e2a_two_pass_model_i(parent, cnt0, sum0, G):
    """Model I LOO-sibling TD (nearest-shared-ancestor fallback) on a radix tree, O(#nodes).
    coef[v] multiplies the score of the first token of edge v, and also the remaining seg[v]-1 tokens
    iff tail[v] (singleton leaf); shared unary tails have coefficient exactly 0.
    flops = 6*E_r + 3*I exactly (E_r radix edges, I internal nodes)."""
    V = len(parent)
    cnt, sm = cnt0.copy(), sum0.copy()
    flops = 0
    for v in range(V - 1, 0, -1):  # post-order
        u = parent[v]
        cnt[u] += cnt[v]; sm[u] += sm[v]
        flops += 2
    internal = np.zeros(V, dtype=bool)
    internal[parent[1:]] = True
    inv = np.zeros(V)
    for u in np.nonzero(internal)[0]:
        inv[u] = 1.0 / ((cnt[u] - 1.0) * G)
        flops += 3
    coef = np.zeros(V)
    for v in range(1, V):  # pre-order
        u = parent[v]
        coef[v] = (sm[v] * cnt[u] - cnt[v] * sm[u]) * inv[u]
        flops += 4
    return coef, cnt == 1, cnt, sm, flops, int(internal.sum())


def _e2a_flat_model_i(seqs, rewards, G):
    """Flat per-(sample, step) computation with a hash table of prefix statistics: 7 flops per cell."""
    stat, flops = {}, 0
    for s, r in zip(seqs, rewards):
        for t in range(len(s)):
            c = stat.setdefault(s[:t], [0, 0.0])
            c[0] += 1; c[1] += r
            flops += 2
    out = []
    for s, r in zip(seqs, rewards):
        row, b = [], 0.0
        for t in range(len(s)):
            n, sr = stat[s[:t]]
            if n >= 2:
                b = (sr - r) / (n - 1)
            row.append((r - b) / G)
            flops += 5  # counted uniformly (the fallback branch is charged the same)
        out.append(row)
    return out, flops


def _e2a_two_pass_model_f(parent, nchild, leaf_reward):
    """Model F tree-uniform LOO-sibling estimator on a tree given in pre-order (parent[v] < v).
    Unary nodes inherit the coefficient of their parent edge (nearest-fork fallback; 0 above the first fork).
    Arrays: parent/nchild/seg (i32) + mean, omega, fac, coef (f64) = 44 bytes per node.
    Returns coef (per edge), leaf weights, means, flops = 3*E + 4*I_fork (unary copies are free)."""
    V = len(parent)
    mean = np.array(leaf_reward, float)          # leaves: reward; internal: accumulator, then mean
    flops = 0
    for v in range(V - 1, -1, -1):               # post-order: finalise v, push to parent
        if nchild[v] > 1:
            mean[v] /= nchild[v]
            flops += 1
        if v > 0:
            mean[parent[v]] += mean[v]
            flops += 1
    omega, fac, coef = np.ones(V), np.zeros(V), np.zeros(V)
    for v in range(V):                           # pre-order
        wv = 1.0
        if v > 0:
            u = parent[v]
            wv = omega[u]                        # omega[u] holds the weight of each child of u
            if nchild[u] >= 2:
                coef[v] = fac[u] * (mean[v] - mean[u])
                flops += 2
            else:
                coef[v] = coef[u] if u > 0 else wv * mean[v]
        if nchild[v] >= 2:
            fac[v] = wv / (nchild[v] - 1)
            omega[v] = wv / nchild[v]
            flops += 3
        else:
            omega[v] = wv
    return coef, omega, mean, flops


def _e2a_two_level_arrays(m_groups, n):
    """Radix tree of the balanced two-level design: root -> m prefix edges -> n leaf edges each."""
    parent, nchild = [-1], [m_groups]
    for i in range(m_groups):
        parent.append(0); nchild.append(n)
        pv = len(parent) - 1
        parent.extend([pv] * n); nchild.extend([0] * n)
    return np.array(parent), np.array(nchild)


def _e2a_flat_two_level(R, logp, d):
    """Flat per-(leaf, token) evaluation of the same surrogate loss for the two-level design.
    R: (m, n) leaf rewards; logp: (m, n, L) per-token log-probs as seen by each leaf (prefix repeated)."""
    m_groups, n = R.shape
    L = logp.shape[2]
    flops = 0
    s = R.sum(1); flops += m_groups * n
    rbar = s / n; flops += m_groups
    total = rbar.sum(); flops += m_groups
    mm1, nm1, inv = m_groups - 1, n - 1, 1.0 / (m_groups * n); flops += 4
    cp = (rbar - (total - rbar) / mm1) * inv; flops += 4 * m_groups
    cc = (R - (s[:, None] - R) / nm1) * inv; flops += 4 * m_groups * n
    cell = np.empty((m_groups, n, L))
    cell[:, :, :d] = cp[:, None, None]
    cell[:, :, d:] = cc[:, :, None]
    loss = float((cell * logp).sum()); flops += 2 * m_groups * n * L
    return loss, flops, cell.nbytes + cp.nbytes + cc.nbytes + s.nbytes + rbar.nbytes


def _e2a_two_level_counts(N, n, L, d):
    """Closed-form exact counts for the balanced two-level design with N = m*n leaves."""
    mg = N // n
    Er, I, V = mg + N, 1 + mg, 1 + mg + N
    etok = mg * d + N * (L - d)
    return dict(
        m=mg, radix_edges=Er, forks=I,
        tokens_flat=N * L, tokens_tree=etok, tokens_saved=N * L - etok,
        coef_flops_tree=3 * Er + 4 * I, assembly_flops_tree=etok + Er,
        flops_tree=etok + 4 * Er + 4 * I,
        flops_flat=2 * N * L + 5 * N + 6 * mg + 4,
        bytes_tree=44 * V,            # parent, nchild, seg (i32) + mean, omega, fac, coef (f64)
        bytes_flat=8 * N * L + 8 * N + 24 * mg,   # per-cell f64 coefficients + per-leaf + 3 per-group scalars
        score_terms_flat=N * L, score_terms_tree=Er,
    )


def _e2a_complexity_table(n=8, L=64, d=32, shards=(2, 4, 8)):
    """Complexity / crossover model of A7 as a dict (also printed in PART_A.md).

    'two_level' : Model F balanced design (m = N/n prefixes of d tokens, n continuations of L-d tokens).
    'model_i_worst' : Model I with NO sharing beyond the root (one context, N distinct leaves, mean length L):
                      tree flops 8*E_r + 3*I + T_tail vs flat 9*cells.
    'use_tree' is the crossover guard (tree chosen iff its exact count does not exceed the flat count)."""
    out = {"params": dict(n=n, L=L, d=d), "two_level": {}, "model_i_worst": {}, "rb_weights": {}}
    for N in (1024, 2048, 4096, 8192, 16384, 32768):
        c = _e2a_two_level_counts(N, n, L, d)
        c["flops_ratio"] = c["flops_tree"] / c["flops_flat"]
        c["bytes_ratio"] = c["bytes_tree"] / c["bytes_flat"]
        c["token_ratio"] = c["tokens_tree"] / c["tokens_flat"]
        c["use_tree"] = c["flops_tree"] <= c["flops_flat"] and c["bytes_tree"] <= c["bytes_flat"]
        c["wire_scalars"] = {P: 4 * P for P in shards}  # root-level LOO: (sum, count) up, (total, m) down
        out["two_level"][N] = c
        cells, Er, I, tail = N * L, N, 1, N * (L - 1)
        tree, flat = 8 * Er + 3 * I + tail, 9 * cells
        out["model_i_worst"][N] = dict(flops_tree=tree, flops_flat=flat, bytes_tree=37 * (N + 1),
                                       bytes_flat=8 * cells, use_tree=tree <= flat)
    for G in (4, 8, 16):
        # instrumented flops (every +, *, / of the first-moment recursion) maximised over k = |D|
        out["rb_weights"][G] = max(_e2a_rb_flops(k, G) for k in range(1, G + 1))
    return out


def _e2a_rb_flops(k, G):
    """Exact number of arithmetic operations used by _e2a_rb_moments (first moments) for generic inputs."""
    cnt = [0]

    def rd(x):
        cnt[0] += 1
        return x

    _e2a_rb_moments([1.0 / (i + 2) for i in range(k)], G, rd=rd, normalize=False)
    return cnt[0]


def _e2a_rb_flops_bound(k, G):
    """Closed-form bound: 3k triangular convolutions + k dot products + 2k series + 2k final ops."""
    deg = G - k
    return 3 * k * (deg + 1) * (deg + 2) + 2 * k * (deg + 1) + 4 * k * deg + 2 * k


# =============================================================================== tests
def test_e2a_a0_reweighting_lemma():
    m = _e2a_Model(2, 3, seed=3)
    G = 3
    arr, w = _e2a_multisets(m, G)
    assert abs(w.sum() - 1) < _e2a_TOL
    R, N, SR, NE, SE, alive = _e2a_node_stats(m, arr)
    rng = np.random.default_rng(0)
    tabc = rng.uniform(0.2, 2.0, size=(m.H, G + 1, 8))  # arbitrary function of (h, N(h), others' reward sum)
    tabb = rng.uniform(-1, 1, size=(m.H, G + 1, 8))
    coef = np.zeros_like(N)
    wexp = np.zeros(m.H)
    for t in range(m.Lmax):
        pt = m.pid[arr, t]
        ok = pt >= 0
        bucket = np.minimum(((SR[:, :, t] - R) * 2.5).astype(int), 7)
        hh, nn = np.where(ok, pt, 0), N[:, :, t].astype(int)
        c, b = tabc[hh, nn, bucket], tabb[hh, nn, bucket]
        coef[:, :, t] = np.where(ok, c * (R - b), 0.0)
        for h in range(m.H):
            wexp[h] += (w[:, None] * (c * (ok & (pt == h)))).sum() / G
    mean, _ = _e2a_moments(w, _e2a_est(m, arr, coef))
    assert np.abs(mean - m.field(wexp / m.pi)).max() < _e2a_TOL
    # field identity: grad J = sum_h pi(h) sum_z grad p(z|h) Q(h,z)
    assert np.abs(m.field(np.ones(m.H)) - m.gradJ).max() < _e2a_TOL
    # negative control: a baseline that peeks at the sample's own current token is biased
    bad = np.zeros_like(N)
    for t in range(m.Lmax):
        bad[:, :, t] = np.where(alive[:, :, t], R - 0.3 * (m.tok[arr, t] == 0), 0.0)
    mean_bad, _ = _e2a_moments(w, _e2a_est(m, arr, bad))
    assert np.abs(mean_bad - m.gradJ).max() > 1e-2


def test_e2a_a1_regrouping_identity_and_observed_children_bias():
    m = _e2a_Model(2, 3, seed=1)
    G = 3
    arr, w = _e2a_multisets(m, G)
    c = _e2a_coefs(m, arr)
    R, N, SR, NE, SE, alive = c["_stats"]
    e_plain = _e2a_est(m, arr, c["plain"])
    # edge form: every (g,t) carries the subtree mean of its child edge -> identical random variable
    e_edge = _e2a_est(m, arr, alive * (SE / np.where(alive, NE, 1)))
    assert np.abs(e_edge - e_plain).max() < 1e-13
    # explicit sum over distinct edges: s(e) * N(e) * Rbar(e) / G
    for r in range(0, len(arr), 7):
        acc = {}
        for g in range(G):
            ti = arr[r, g]
            for s in range(m.len[ti]):
                acc.setdefault((m.pid[ti, s], m.tok[ti, s]), []).append(m.R[ti])
        v = sum(m.step_score[h, z] * len(rs) * np.mean(rs) for (h, z), rs in acc.items()) / G
        assert np.abs(v - e_plain[r]).max() < 1e-13
    # (C4) replacing empirical child frequencies by policy probabilities on OBSERVED children is biased,
    # with action-dependent weight u(h,z) = 1 - (1-p(z|h)) (1 - pi(h) p(z|h))^(G-1); dividing by u fixes it
    co, cu = np.zeros_like(N), np.zeros_like(N)
    for t in range(m.Lmax):
        pt, zt = m.pid[arr, t], m.tok[arr, t]
        ok = pt >= 0
        hh, zz = np.where(ok, pt, 0), np.where(ok, zt, 0)
        pz, pih = m.P[hh, zz], m.pi[hh]
        base = np.where(ok, N[:, :, t] * pz * SE[:, :, t] / np.where(ok, NE[:, :, t], 1) ** 2, 0.0)
        co[:, :, t] = base
        cu[:, :, t] = base / (1 - (1 - pz) * (1 - pih * pz) ** (G - 1))
    U = 1 - (1 - m.P) * (1 - m.pi[:, None] * m.P) ** (G - 1)
    law = np.einsum("h,hz,hz,hzp,hz->p", m.pi, U, m.P, m.step_score, m.Q)
    mean_o, _ = _e2a_moments(w, _e2a_est(m, arr, co))
    mean_u, _ = _e2a_moments(w, _e2a_est(m, arr, cu))
    assert np.abs(mean_o - law).max() < _e2a_TOL
    assert np.abs(mean_o - m.gradJ).max() > 1e-2
    assert np.abs(mean_u - m.gradJ).max() < _e2a_TOL


def test_e2a_a2_inclusive_td_weight_law():
    for (K, Lmax, G, fd) in [(2, 3, 2, None), (2, 3, 3, None), (2, 3, 4, None), (3, 3, 3, None), (2, 3, 3, 4)]:
        m = _e2a_Model(K, Lmax, seed=1, feat_dim=fd)
        arr, w = _e2a_multisets(m, G)
        c = _e2a_coefs(m, arr)
        e_inc = _e2a_est(m, arr, c["incl"])
        mean, _ = _e2a_moments(w, e_inc)
        assert np.abs(mean - m.field(_e2a_w_incl(G, m.pi))).max() < _e2a_TOL      # exact law
        assert np.abs(mean - m.gradJ).max() > 1e-2                                # biased
        cos = mean @ m.gradJ / np.linalg.norm(mean) / np.linalg.norm(m.gradJ)
        assert cos < 0.99                                                          # in direction, too
        # edge-level form Vhat(child) - Vhat(parent) is the SAME random variable
        assert np.abs(_e2a_est(m, arr, c["edge_td"]) - e_inc).max() < 1e-13
        # Bessel identity: on shared nodes LOO-sibling = inclusive * N/(N-1); singleton nodes get 0 inclusive
        R, N, SR, NE, SE, alive = c["_stats"]
        shared = alive & (N >= 2)
        assert np.abs(np.where(shared, c["sib_zero"] - c["incl"] * N / np.maximum(N - 1, 1), 0)).max() < 1e-13
        assert np.abs(np.where(alive & (N == 1), c["incl"], 0)).max() == 0.0
        # root weight 1-1/G, weight -> 0 on rare histories
        assert abs(_e2a_w_incl(G, 1.0) - (1 - 1 / G)) < 1e-15 and _e2a_w_incl(G, 1e-9) < 1e-8
        assert np.abs(_e2a_w_incl(G, m.pi) - _e2a_w_incl_naive(G, m.pi)).max() < 1e-14
        # Horvitz-Thompson corrected inclusive TD is unbiased
        mean_ht, _ = _e2a_moments(w, _e2a_est(m, arr, c["incl_ht"]))
        assert np.abs(mean_ht - m.gradJ).max() < _e2a_TOL
    # w_G law in exact rationals: E[1 - 1/(1+Bin(G-1,pi))]
    for G in (2, 3, 4, 8, 16):
        pi = Fraction(3, 11)
        lhs = sum(math.comb(G - 1, b) * pi**b * (1 - pi) ** (G - 1 - b) * (1 - Fraction(1, b + 1)) for b in range(G))
        assert lhs == 1 - (1 - (1 - pi) ** G) / (G * pi)
    # floating point: the textbook form of w_G cancels catastrophically for rare histories, the
    # nonnegative Horner form does not (binary64 and 8-significant-bit arithmetic, u = 2^-8)
    for G in (2, 4, 8, 16):
        for pi_f in (Fraction(1, 10**9), Fraction(1, 2**20), Fraction(3, 1024), Fraction(1, 4), Fraction(1)):
            exact = float(1 - (1 - (1 - pi_f) ** G) / (G * pi_f))
            assert abs(_e2a_w_incl(G, float(pi_f)) - exact) <= 4 * G * 2.0**-53 * exact
            if pi_f.denominator in (2**20, 1024, 4, 1):          # exactly representable with 8 bits
                low = _e2a_w_incl(G, float(pi_f), rd=_e2a_rn)
                assert abs(low - exact) <= (2 * G + 1) * 2.0**-8 * exact
    assert abs(_e2a_w_incl_naive(2, 1e-9) - 5e-10) / 5e-10 > 10      # > 1000 % relative error
    assert abs(_e2a_w_incl(2, 1e-9) - 5e-10) / 5e-10 < 1e-15
    # anti-ascent instance: with a shared scalar parameter, E[inclusive TD] points AGAINST grad J
    m = _e2a_Model(2, 3, seed=14, scale=1.5, feat_dim=1)
    arr, w = _e2a_multisets(m, 2)
    mean, _ = _e2a_moments(w, _e2a_est(m, arr, _e2a_coefs(m, arr)["incl"]))
    assert mean[0] * m.gradJ[0] < -1e-3 and abs(mean[0] + 0.03779) < 1e-4 and abs(m.gradJ[0] - 0.03637) < 1e-4


def test_e2a_a3_loo_sibling_unbiased_and_exact_variances():
    var = {}
    for (K, Lmax, G, fd) in [(2, 3, 2, None), (2, 3, 3, None), (2, 3, 4, None), (2, 4, 3, None), (2, 3, 3, 4)]:
        m = _e2a_Model(K, Lmax, seed=7, scale=1.0, feat_dim=fd)
        arr, w = _e2a_multisets(m, G)
        c = _e2a_coefs(m, arr)
        for nm in ("plain", "loo_group", "sib_zero", "sib_parent"):
            mean, v = _e2a_moments(w, _e2a_est(m, arr, c[nm]))
            assert np.abs(mean - m.gradJ).max() < _e2a_TOL, nm
            var[(K, Lmax, G, fd, nm)] = v
        if G == 2:  # G = 2: sibling-LOO with parent fallback IS the group LOO
            assert np.abs(c["sib_parent"] - c["loo_group"]).max() < 1e-14
    # worked instances (K=2, Lmax=3, G=4)
    m = _e2a_Model(2, 3, seed=7, scale=1.0)
    arr, w = _e2a_multisets(m, 4)
    rng = np.random.default_rng(11)
    res = {}
    f1, f2 = rng.uniform(size=m.A), rng.uniform(size=m.A)
    for lab, Rt in dict(rand=m.R.copy(), first=np.array([f1[t[0]] for t in m.trajs]),
                        last=np.array([f2[t[-1]] for t in m.trajs]), const=np.full(m.T, 0.7)).items():
        m.R = Rt
        m.refresh()
        c = _e2a_coefs(m, arr)
        res[lab] = {nm: _e2a_moments(w, _e2a_est(m, arr, c[nm]))[1] for nm in ("loo_group", "sib_zero", "sib_parent")}
        if lab == "first":  # reward fixed by the first token: shared nodes at t >= 2 contribute exactly 0
            R, N, SR, NE, SE, alive = c["_stats"]
            assert np.abs(np.where((N >= 2)[:, :, 1:], c["sib_parent"][:, :, 1:], 0)).max() < 1e-14
    assert res["first"]["sib_parent"] < 0.8 * res["first"]["loo_group"]      # helps (prefix-determined reward)
    assert res["last"]["sib_parent"] > 1.1 * res["last"]["loo_group"]        # hurts (reward decided late)
    assert res["rand"]["sib_parent"] > res["rand"]["loo_group"]
    assert res["const"]["sib_parent"] < 1e-28 and res["const"]["loo_group"] < 1e-28
    assert res["const"]["sib_zero"] > 1e-2                                   # zero fallback loses shift invariance
    for lab, ref in dict(rand=(0.03095, 0.03346), first=(0.01715, 0.01244), last=(0.08168, 0.09624)).items():
        assert abs(res[lab]["loo_group"] - ref[0]) < 6e-6 and abs(res[lab]["sib_parent"] - ref[1]) < 6e-6  # quoted in PART_A.md


def test_e2a_a4_model_f_tree_uniform_inclusive_and_leaf_uniform():
    def run(m, nu):
        trees = _e2a_enum_trees(m, nu)
        pr = np.array([t[0] for t in trees])
        assert abs(pr.sum() - 1) < _e2a_TOL
        out = {}
        for mode in ("plain", "loo", "incl"):
            E = np.array([_e2a_est_tree(m, t[1], mode) for t in trees])
            out[mode] = _e2a_moments(pr, E)
        lv = [_e2a_leaves(t[1]) for t in trees]
        out["leaf_unif"] = pr @ np.array([sum(m.R[i] * m.S[i] for _, i in l) / len(l) for l in lv])
        out["J_tree"] = pr @ np.array([sum(wt * m.R[i] for wt, i in l) for l in lv])
        out["J_leaf"] = pr @ np.array([np.mean([m.R[i] for _, i in l]) for l in lv])
        lam = _e2a_tilt_lambda(m, nu)
        assert abs(m.p @ lam - 1) < _e2a_TOL
        out["leaf_law"], out["J_leaf_law"] = (m.p * lam * m.R) @ m.S, (m.p * lam) @ m.R
        out["incl_law"] = m.field(1 - 1 / np.array([nu[h] for h in m.hists], float))
        return out

    def cos(a, b):
        return a @ b / np.linalg.norm(a) / np.linalg.norm(b)

    # (a) constant nu = 2 at every history (variable length because of stop)
    m = _e2a_Model(2, 2, seed=2)
    o = run(m, {h: 2 for h in m.hists})
    assert np.abs(o["plain"][0] - m.gradJ).max() < _e2a_TOL and np.abs(o["loo"][0] - m.gradJ).max() < _e2a_TOL
    assert np.abs(o["incl"][0] - 0.5 * m.gradJ).max() < _e2a_TOL            # pure rescaling by 1 - 1/nu
    assert o["loo"][1] < o["plain"][1]
    assert abs(o["J_tree"] - m.J) < _e2a_TOL
    assert abs(o["J_leaf"] - o["J_leaf_law"]) < _e2a_TOL and abs(o["J_leaf"] - m.J) > 5e-3   # biased although nu const
    assert np.abs(o["leaf_unif"] - o["leaf_law"]).max() < _e2a_TOL
    # (b) history-dependent rule, tabular and shared-parameter models
    for fd in (None, 3):
        m = _e2a_Model(2, 2, seed=5, feat_dim=fd)
        nu = {(): 2, (0,): 3, (1,): 1}
        o = run(m, nu)
        assert np.abs(o["plain"][0] - m.gradJ).max() < _e2a_TOL             # (i) tree-uniform unbiased
        assert np.abs(o["loo"][0] - m.gradJ).max() < _e2a_TOL               # (i) with LOO-sibling baselines
        assert np.abs(o["incl"][0] - o["incl_law"]).max() < _e2a_TOL        # (ii) factor 1 - 1/nu(h), 0 at nu=1
        assert np.abs(o["incl"][0] - m.gradJ).max() > 1e-3
        assert np.abs(o["leaf_unif"] - o["leaf_law"]).max() < _e2a_TOL      # (iii) exact tilt law
        assert abs(o["J_leaf"] - o["J_leaf_law"]) < _e2a_TOL and abs(o["J_leaf"] - m.J) > 1e-3
        assert abs(o["J_tree"] - m.J) < _e2a_TOL
    # (c) nu constant over ALL FORKS (single fork level, nu=3 at depth 1) is NOT a pure rescaling
    m = _e2a_Model(2, 3, seed=2)
    o = run(m, {h: (3 if len(h) == 1 else 1) for h in m.hists})
    assert np.abs(o["incl"][0] - o["incl_law"]).max() < _e2a_TOL
    assert cos(o["incl"][0], m.gradJ) < 0.9
    assert np.abs(o["leaf_unif"] - m.gradJ).max() < _e2a_TOL                # single fork level: leaf == tree uniform
    assert np.abs(o["loo"][0] - m.gradJ).max() < _e2a_TOL
    # minimal explicit example for (iii) in exact rationals: bias = p_a p_b (V_a - V_b) / 3 = 1/12
    pa = pb = Fraction(1, 2)
    Va, Vb = Fraction(1), Fraction(0)
    E_leaf = pa * pa * Va + 2 * pa * pb * (2 * Va + Vb) / 3 + pb * pb * Vb
    assert E_leaf == Fraction(7, 12) and E_leaf - (pa * Va + pb * Vb) == pa * pb * (Va - Vb) / 3 == Fraction(1, 12)
    # non-adapted (anticipating) rule: fork again only if the first child's reward is 0 -> biased
    q = Fraction(1, 3)  # P(R=1)
    assert q + (1 - q) * q / 2 != q


def test_e2a_a4_two_level_variance_decomposition_and_nstar():
    m = _e2a_Model(2, 3, seed=3)
    d = 1
    c, groups = _e2a_two_level_components(m, d, b0=m.J)
    for n in (1, 2, 3):
        P, Jh, Ypl, Ylo, SP = _e2a_enum_group(m, groups, d, n, b0=m.J)
        assert abs(P.sum() - 1) < _e2a_TOL
        assert abs(P @ Jh**2 - (P @ Jh) ** 2 - (c["sigB"] + c["sigW"] / n)) < _e2a_TOL
        mean, v = _e2a_moments(P, Ypl)
        assert np.abs(mean - m.gradJ).max() < _e2a_TOL and abs(v - (c["A"] + c["B"] / n)) < _e2a_TOL
        if n >= 2:
            mean, v = _e2a_moments(P, Ylo)
            assert np.abs(mean - m.gradJ).max() < _e2a_TOL
            assert abs(v - (c["A_b"] + c["B1"] / n + c["K"] / (n * (n - 1)))) < _e2a_TOL
    assert c["K"] > 1e-3  # the U-statistic correction is genuinely present
    # cost-optimal n: classical form is exact for J-hat and the baseline-free gradient estimator ...
    cp, cc = c["cp"], c["cc"]
    ns = np.arange(1, 400)
    for (A, B) in [(c["sigB"], c["sigW"]), (c["A"], c["B"]), (0.01, 3.0), (0.2, 7.0)]:
        f = (A + B / ns) * (cp + ns * cc)
        rho = B * cp / (A * cc)
        assert ns[np.argmin(f)] == max(1, math.ceil((-1 + math.sqrt(1 + 4 * rho)) / 2))
    # ... but with fork-LOO baselines the optimum is the root of a quartic and exceeds the classical value
    A, B, Kc = c["A_b"], c["B1"], c["K"]
    n_cl = math.sqrt(B * cp / (A * cc))
    g = lambda x: A * cc * x**2 * (x - 1) ** 2 - B * cp * (x - 1) ** 2 - Kc * (x**2 * cc + (2 * x - 1) * cp)
    lo, hi = 1.0 + 1e-9, 1e6
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if g(mid) < 0 else (lo, mid)
    n2 = np.arange(2, 400)
    f = (A + B / n2 + Kc / (n2 * (n2 - 1.0))) * (cp + n2 * cc)
    assert lo > n_cl + 1.0 and abs(n2[np.argmin(f)] - lo) <= 1.0
    fx = lambda x: (A + B / x + Kc / (x * (x - 1))) * (cp + x * cc)
    assert fx(lo) <= min(fx(lo * 0.99), fx(lo * 1.01))
    # history-dependent fork width n(h) (allowed by A4(i)): Var = A + sum_h pi_h B_h / n_h, and the relaxed
    # cost-optimal rule is the Neyman allocation n*(h) = sqrt(B_h c_p / (A c_h))  (Cauchy-Schwarz bound)
    X = m.R[:, None] * m.S
    per = {}
    for h, idx in groups.items():
        idx = np.array(idx)
        ph = m.p[idx].sum()
        q = m.p[idx] / ph
        EX = q @ X[idx]
        per[h] = (ph, q @ ((X[idx] - EX) ** 2).sum(1), q @ np.maximum(m.len[idx] - d, 0), idx, q)
    for nh in ({(0,): 3, (1,): 1, (2,): 1}, {(0,): 2, (1,): 3, (2,): 1}):
        tot2, mean = 0.0, np.zeros(m.pdim)
        for h, (ph, Bh, ch, idx, q) in per.items():
            for combo in itertools.product(range(len(idx)), repeat=nh[h]):
                pr = ph * np.prod(q[list(combo)])
                y = X[idx[list(combo)]].mean(0)
                mean += pr * y
                tot2 += pr * (y @ y)
        assert np.abs(mean - m.gradJ).max() < _e2a_TOL
        assert abs(tot2 - mean @ mean - (c["A"] + sum(ph * Bh / nh[h] for h, (ph, Bh, ch, _, _) in per.items()))) < _e2a_TOL
    lb = (math.sqrt(c["A"] * cp) + sum(ph * math.sqrt(Bh * ch) for (ph, Bh, ch, _, _) in per.values())) ** 2
    rng = np.random.default_rng(1)
    for _ in range(200):
        nr = {h: rng.uniform(0.05, 6.0) for h in per}
        val = (c["A"] + sum(ph * Bh / nr[h] for h, (ph, Bh, ch, _, _) in per.items())) * (
            cp + sum(ph * nr[h] * ch for h, (ph, Bh, ch, _, _) in per.items()))
        assert val >= lb - 1e-12
    nstar = {h: math.sqrt(Bh * cp / (c["A"] * ch)) if ch > 0 else 1.0 for h, (ph, Bh, ch, _, _) in per.items()}
    val = (c["A"] + sum(ph * Bh / nstar[h] for h, (ph, Bh, ch, _, _) in per.items())) * (
        cp + sum(ph * nstar[h] * ch for h, (ph, Bh, ch, _, _) in per.items()))
    assert abs(val - lb) < 1e-12 and lb <= (math.sqrt(c["A"] * cp) + math.sqrt(c["B"] * cc)) ** 2 + 1e-15
    # double LOO (root fork over m prefix groups + fork LOO): Hoeffding U-statistic variance, exact
    m = _e2a_Model(2, 2, seed=3)
    c, groups = _e2a_two_level_components(m, 1, b0=m.J)
    n = 2
    P, Jh, Ypl, Y0, SP = _e2a_enum_group(m, groups, 1, n, b0=0.0)
    four_z1 = c["A_b"] + c["B1"] / n + c["K"] / (n * (n - 1))
    Phi = 0.5 * (Y0[:, None, :] + Y0[None, :, :] - SP[:, None, :] * Jh[None, :, None] - SP[None, :, :] * Jh[:, None, None])
    PP = P[:, None] * P[None, :]
    EPhi = np.einsum("ij,ijp->p", PP, Phi)
    z2 = np.einsum("ij,ijp->", PP, (Phi - EPhi) ** 2)
    assert np.abs(EPhi - m.gradJ).max() < _e2a_TOL
    for mm in (2, 3):
        idx = np.array(list(itertools.product(range(len(P)), repeat=mm)))
        pr = P[idx].prod(1)
        tot = Jh[idx].sum(1, keepdims=True)
        g_hat = (Y0[idx] - SP[idx] * ((tot - Jh[idx]) / (mm - 1))[:, :, None]).mean(1)
        mean, v = _e2a_moments(pr, g_hat)
        assert np.abs(mean - m.gradJ).max() < _e2a_TOL
        assert abs(v - (four_z1 / mm + (2 * z2 - four_z1) / (mm * (mm - 1)))) < _e2a_TOL


def test_e2a_a5_rb_closed_form_exact_rationals():
    def series(qv, minus_one, G):
        c = [Fraction(qv) ** n / math.factorial(n) for n in range(G + 1)]
        if minus_one:
            c[0] = Fraction(0)
        return c

    def mul(a, b, G):
        out = [Fraction(0)] * (G + 1)
        for i, ai in enumerate(a):
            if ai:
                for j in range(G + 1 - i):
                    out[i + j] += ai * b[j]
        return out

    def prod(p, G, skip):
        s = [Fraction(1)] + [Fraction(0)] * G
        for i in range(len(p)):
            s = mul(s, series(p[i], i not in skip, G), G)
        return s

    rng = np.random.default_rng(0)
    for G in (2, 3, 4, 5):
        for k in range(1, min(G, 3) + 1):
            p = [Fraction(int(rng.integers(1, 30)), 997) for _ in range(k)]
            W = prod(p, G, ())[G]
            EN = [p[j] * prod(p, G, (j,))[G - 1] / W for j in range(k)]                    # corrected A5 formula
            ENN = [[(p[j] * p[l] * prod(p, G, (j, l))[G - 2] / W) if j != l else
                    (p[j] ** 2 * prod(p, G, (j,))[G - 2] / W + EN[j]) for l in range(k)] for j in range(k)]
            # brute force over all ordered G-tuples with support exactly D
            bW, bEN, bENN = Fraction(0), [Fraction(0)] * k, [[Fraction(0)] * k for _ in range(k)]
            for tup in itertools.product(range(k), repeat=G):
                if len(set(tup)) != k:
                    continue
                pr = Fraction(1)
                for t in tup:
                    pr *= p[t]
                cnt = [tup.count(j) for j in range(k)]
                bW += pr
                for j in range(k):
                    bEN[j] += pr * cnt[j]
                    for l in range(k):
                        bENN[j][l] += pr * cnt[j] * cnt[l]
            assert W * math.factorial(G) == bW                    # P(support = D) = G! [x^G] prod (e^{p x} - 1)
            assert EN == [x / bW for x in bEN] and sum(EN) == G
            assert ENN == [[x / bW for x in row] for row in bENN]
            # the lead's normalisation  G p [x^{G-1}](..) / (G! [x^G](..))  is off by 1/(G-1)!
            lead = [G * p[j] * prod(p, G, (j,))[G - 1] / (math.factorial(G) * W) for j in range(k)]
            assert lead == [x / math.factorial(G - 1) for x in EN]
            # float algorithm (nonnegative series, prefix/suffix, dual numbers), scale invariance
            Rr = rng.uniform(size=k)
            pf = np.array([float(x) for x in p])
            fEN, fC = _e2a_rb_moments(pf, G, Rr)
            assert np.abs(fEN - np.array([float(x) for x in EN])).max() < 1e-13
            Cref = np.array([sum(float(ENN[j][l]) * Rr[l] for l in range(k)) for j in range(k)])
            assert np.abs(fC - Cref).max() < 1e-12
            assert np.abs(_e2a_rb_moments(1e-30 * pf, G) - fEN).max() < 1e-13
            assert np.abs(_e2a_rb_moments(7.0 * pf, G, normalize=False) - fEN).max() < 1e-13
    assert np.abs(_e2a_rb_moments([0.3], 5) - 5).max() < 1e-14                 # k = 1  -> N = G
    assert np.abs(_e2a_rb_moments([0.1, 0.2, 0.3], 3) - 1).max() < 1e-14      # k = G  -> all multiplicities 1


def test_e2a_a5_rb_variance_dominance_and_loo_extension():
    for (K, Lmax, G, scale) in [(2, 3, 2, 1.0), (2, 3, 3, 1.0), (2, 3, 4, 1.0), (2, 2, 5, 2.0)]:
        m = _e2a_Model(K, Lmax, seed=21, scale=scale)
        arr, w = _e2a_multisets(m, G)
        ids, sets = _e2a_support_groups(arr)
        c = _e2a_coefs(m, arr)
        e_plain, e_loo = _e2a_est(m, arr, c["plain"]), _e2a_est(m, arr, c["loo_group"])
        wD, bf_plain = _e2a_cond_mean(w, e_plain, ids, len(sets))
        _, bf_loo = _e2a_cond_mean(w, e_loo, ids, len(sets))
        rb_plain, rb_loo, ht = np.zeros_like(bf_plain), np.zeros_like(bf_plain), np.zeros_like(bf_plain)
        for i, D in enumerate(sets):
            D = list(D)
            EN, C = _e2a_rb_moments(m.p[D], G, m.R[D])
            assert abs(EN.sum() - G) < 1e-12
            rb_plain[i] = (EN * m.R[D] / G) @ m.S[D]
            rb_loo[i] = (EN * m.R[D] / (G - 1) - C / (G * (G - 1))) @ m.S[D]
            ht[i] = (m.p[D] * m.R[D] / (1 - (1 - m.p[D]) ** G)) @ m.S[D]
        assert np.abs(rb_plain - bf_plain).max() < _e2a_TOL        # closed form == brute-force E[. | D]
        assert np.abs(rb_loo - bf_loo).max() < _e2a_TOL
        v = {}
        for nm, (ww, ee) in dict(plain=(w, e_plain), rb=(wD, rb_plain), loo=(w, e_loo), rbloo=(wD, rb_loo),
                                 ht=(wD, ht)).items():
            mean, v[nm] = _e2a_moments(ww, ee)
            assert np.abs(mean - m.gradJ).max() < _e2a_TOL          # all unbiased
        gap = w @ ((e_plain - rb_plain[ids]) ** 2).sum(1)           # E Var(naive | D)
        assert abs(v["plain"] - v["rb"] - gap) < _e2a_TOL
        if G == 2:      # equality case: nothing to Rao-Blackwellise
            assert np.abs(e_plain - rb_plain[ids]).max() < 1e-14 and gap < 1e-28
        else:
            assert v["rb"] < v["plain"] - 1e-4
        assert v["rbloo"] <= v["loo"] + 1e-14
        if G == 3:      # at G = 3 the LOO-group estimator is already a function of D
            assert np.abs(e_loo - rb_loo[ids]).max() < 1e-13
        if G >= 4:
            assert v["rbloo"] < v["loo"] - 1e-5
        # all-distinct samples: RB weights are 1 -> prefix sharing alone gives no RB gain
        full = np.array([len(D) == G for D in sets])[ids]
        assert np.abs((e_plain - rb_plain[ids])[full]).max() < 1e-13
    # equality when R(tau) S(tau) is constant on the support (here: zero reward)
    m = _e2a_Model(2, 2, seed=4, reward=np.zeros(7))
    arr, w = _e2a_multisets(m, 4)
    assert _e2a_moments(w, _e2a_est(m, arr, _e2a_coefs(m, arr)["plain"]))[1] == 0.0


def test_e2a_a5_low_precision_nonnegative_series_vs_inclusion_exclusion():
    # (1,8,7)-type arithmetic (8 significant bits, u = 2^-8): forward error <= gamma_M, M = 2k(3(G-k)+1)+2
    u = 2.0**-8
    worst_ratio = 0.0
    for (q, G) in [([0.5, 0.25], 4), ([0.75, 0.125, 0.0625], 5), ([0.5, 0.375], 6), ([0.625, 0.25, 0.125], 6),
                   ([0.875, 0.0625], 8)]:
        k = len(q)
        exact = _e2a_rb_moments(q, G, normalize=False)
        low = _e2a_rb_moments(q, G, rd=_e2a_rn, normalize=False)
        M = _e2a_rb_bound_ops(k, G)
        rel = np.abs(low - exact) / exact
        assert M * u < 1 and rel.max() <= M * u / (1 - M * u)
        assert abs(low.sum() - G) / G <= M * u / (1 - M * u)
        worst_ratio = max(worst_ratio, rel.max() / u)
    assert worst_ratio < 16          # observed error is a few ulp; the bound is conservative
    # the signed inclusion-exclusion formula loses everything at 8 bits on a skewed instance ...
    q, G = [31 / 32, 1 / 64, 1 / 64], 4          # P(support = D) ~ 2.7e-3 << 1: signed terms of size 1 cancel
    exact = _e2a_rb_moments(q, G, normalize=False)
    ie_low = np.array([_e2a_incl_excl(q, G, j, rd=_e2a_rn) for j in range(3)])
    ie_64 = np.array([_e2a_incl_excl(q, G, j) for j in range(3)])
    low = _e2a_rb_moments(q, G, rd=_e2a_rn, normalize=False)
    assert np.abs(ie_64 - exact).max() < 1e-9
    assert np.abs(low - exact).max() / exact.max() < 0.05
    assert not np.all(np.isfinite(ie_low)) or np.abs(ie_low - exact).max() / exact.max() > 0.5
    # ... and in binary64 for k = 12 distinct trajectories with one dominant, G = 16
    q = [1.0] + [1e-3] * 11
    exact = _e2a_rb_moments(q, 16)
    assert abs(exact.sum() - 16) < 1e-12
    # independent exact reference: E[N_1 | D] = sum_n n C(G,n) eps^(G-n) Surj(G-n, 11) / sum_n (same without n)
    eps, surj = Fraction(1, 1000), lambda a, b: sum((-1) ** (b - i) * math.comb(b, i) * i**a for i in range(b + 1))
    num = sum(n * math.comb(16, n) * eps ** (16 - n) * surj(16 - n, 11) for n in range(1, 6))
    den = sum(math.comb(16, n) * eps ** (16 - n) * surj(16 - n, 11) for n in range(1, 6))
    assert abs(exact[0] - float(num / den)) < 1e-13 * float(num / den)
    assert _e2a_rb_bound_ops(12, 16) * 2.0**-53 < 1e-13
    ie = _e2a_incl_excl([x / sum(q) for x in q], 16, 0)
    assert not math.isfinite(ie) or abs(ie - exact[0]) / exact[0] > 1e-3
    # optional cross-check of the rounding emulation against the shared (1,8,7) simulator, if present
    import importlib.util
    import os
    ff = "/workspace/claude-work/verify/float_formats.py"
    if os.path.exists(ff):
        spec = importlib.util.spec_from_file_location("_e2a_float_formats", ff)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        xs = np.random.default_rng(0).uniform(0.01, 100, size=200)
        assert np.array_equal(mod.rn_1_8_7(xs.astype(np.float32)).astype(float),
                              np.array([_e2a_rn(float(np.float32(x))) for x in xs]))


def test_e2a_a6_no_umvue_ht_admissible_rb_inadmissible():
    m = _e2a_Model(2, 3, seed=21)
    G = 3
    arr, w = _e2a_multisets(m, G)
    ids, sets = _e2a_support_groups(arr)
    wD = np.bincount(ids, weights=w, minlength=len(sets))

    def variances(Rt):
        m.R = np.asarray(Rt, float)
        m.refresh()
        R, N, SR, NE, SE, alive = _e2a_node_stats(m, arr)
        out = {}
        for b in (0.0, 1.0):
            e = _e2a_est(m, arr, alive * (R[:, :, None] - b))
            _, rb = _e2a_cond_mean(w, e, ids, len(sets))
            mean, out[b] = _e2a_moments(wD, rb)
            assert np.abs(mean - m.gradJ).max() < _e2a_TOL
        return out

    v0, v1 = variances(np.zeros(m.T)), variances(np.ones(m.T))
    assert v0[0.0] < 1e-28 < 1e-2 < v0[1.0] and v1[1.0] < 1e-28 < 1e-2 < v1[0.0]   # degenerate tables
    rng = np.random.default_rng(5)
    va, vb = variances(rng.uniform(0.0, 0.2, m.T)), variances(rng.uniform(0.8, 1.0, m.T))
    assert va[0.0] < 0.1 * va[1.0] and vb[1.0] < 0.1 * vb[0.0]                      # non-degenerate tables
    # Basu-type zero-variance estimator at an arbitrary reference table R0:
    #   delta_R0 = grad J(R0) + (1/G) sum_g (R_g - R0(tau_g)) S_g   (unbiased for every R, variance 0 at R = R0)
    R0 = rng.uniform(size=m.T)
    g0 = (m.p * R0) @ m.S
    for Rt in (R0, rng.uniform(size=m.T)):
        m.R = Rt
        m.refresh()
        e = g0 + ((Rt - R0)[arr][:, :, None] * m.S[arr]).mean(1)
        mean, v = _e2a_moments(w, e)
        assert np.abs(mean - m.gradJ).max() < _e2a_TOL
        if Rt is R0:
            assert np.abs(e - g0).max() == 0.0            # the estimator is constant: variance exactly 0
        else:
            assert v > 1e-3
    # Horvitz-Thompson distinct-set estimator with baseline b: unbiased, zero variance at R == b
    for b in (0.0, 0.5):
        ht = np.array([(m.p[list(D)] * (m.R[list(D)] - b) / (1 - (1 - m.p[list(D)]) ** G)) @ m.S[list(D)] for D in sets])
        assert np.abs(wD @ ht - m.gradJ).max() < _e2a_TOL
    # pairwise Horvitz-Thompson (Sen-Yates-Grundy type) estimator: D-measurable, unbiased, shift-invariant
    def syg(D):
        D, g = list(D), np.zeros(m.pdim)
        for a in range(len(D)):
            for b2 in range(a + 1, len(D)):
                i, j = D[a], D[b2]
                Pij = 1 - (1 - m.p[i]) ** G - (1 - m.p[j]) ** G + (1 - m.p[i] - m.p[j]) ** G
                g += m.p[i] * m.p[j] * (m.R[i] - m.R[j]) * (m.S[i] - m.S[j]) / Pij
        return g

    e_syg = np.array([syg(D) for D in sets])
    assert np.abs(wD @ e_syg - m.gradJ).max() < _e2a_TOL
    m.R = m.R + 0.25                      # shift invariance (estimator depends on reward differences only)
    assert np.abs(np.array([syg(D) for D in sets]) - e_syg).max() < 1e-14
    m.R = m.R - 0.25
    m.refresh()
    # exact-rational certificate: uniform 3-armed softmax bandit, G = 3.
    # Var_R(RB(naive)) - Var_R(HT) = R^T (A_RB - A_HT) R with A_RB - A_HT POSITIVE DEFINITE:
    # HT is strictly better for every nonzero reward table, i.e. RB(naive) is inadmissible there.
    T, p = 3, [Fraction(1, 3)] * 3
    S = [[Fraction(int(i == j)) - p[j] for j in range(T)] for i in range(T)]
    WD, ENs = {}, {}
    for tup in itertools.product(range(T), repeat=G):
        D = tuple(sorted(set(tup)))
        pr = Fraction(1, 27)
        WD[D] = WD.get(D, 0) + pr
        ENs.setdefault(D, [Fraction(0)] * T)
        for j in range(T):
            ENs[D][j] += pr * tup.count(j)

    def gram(cf):
        A = [[Fraction(0)] * T for _ in range(T)]
        for D, wd in WD.items():
            for a in D:
                for b2 in D:
                    A[a][b2] += wd * cf(D, a) * cf(D, b2) * sum(x * y for x, y in zip(S[a], S[b2]))
        return A

    A_rb = gram(lambda D, j: ENs[D][j] / WD[D] / G)
    A_ht = gram(lambda D, j: p[j] / (1 - (1 - p[j]) ** G))
    Dm = [[A_rb[i][j] - A_ht[i][j] for j in range(T)] for i in range(T)]
    m1 = Dm[0][0]
    m2 = Dm[0][0] * Dm[1][1] - Dm[0][1] * Dm[1][0]
    m3 = (Dm[0][0] * (Dm[1][1] * Dm[2][2] - Dm[1][2] * Dm[2][1]) - Dm[0][1] * (Dm[1][0] * Dm[2][2] - Dm[1][2] * Dm[2][0])
          + Dm[0][2] * (Dm[1][0] * Dm[2][1] - Dm[1][1] * Dm[2][0]))
    assert m1 == Fraction(46, 4617) and m1 > 0 and m2 > 0 and m3 > 0      # Sylvester: positive definite
    # ... while for a non-uniform bandit neither dominates (indefinite difference)
    p2 = [Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)]
    S2 = [[Fraction(int(i == j)) - p2[j] for j in range(T)] for i in range(T)]
    WD2, EN2 = {}, {}
    for tup in itertools.product(range(T), repeat=G):
        D = tuple(sorted(set(tup)))
        pr = p2[tup[0]] * p2[tup[1]] * p2[tup[2]]
        WD2[D] = WD2.get(D, 0) + pr
        EN2.setdefault(D, [Fraction(0)] * T)
        for j in range(T):
            EN2[D][j] += pr * tup.count(j)

    def gram2(cf):
        A = [[Fraction(0)] * T for _ in range(T)]
        for D, wd in WD2.items():
            for a in D:
                for b2 in D:
                    A[a][b2] += wd * cf(D, a) * cf(D, b2) * sum(x * y for x, y in zip(S2[a], S2[b2]))
        return A

    B_rb = gram2(lambda D, j: EN2[D][j] / WD2[D] / G)
    B_ht = gram2(lambda D, j: p2[j] / (1 - (1 - p2[j]) ** G))
    Em = [[B_rb[i][j] - B_ht[i][j] for j in range(T)] for i in range(T)]
    assert Em[0][0] > 0 and Em[0][0] * Em[1][1] - Em[0][1] * Em[1][0] < 0   # indefinite
    # Bayes statement (Cauchy-Schwarz): diag(A_RB) >= diag(A_HT) always -> HT wins on every one-hot table
    assert all(Em[i][i] > 0 for i in range(T)) and all(Dm[i][i] > 0 for i in range(T))


def test_e2a_a7_two_pass_tree_algorithms_counts_and_table():
    rng = np.random.default_rng(0)
    # ---- Model I: radix two-pass == flat per-(sample, step) == enumeration-code reference
    for trial in range(60):
        K, Lmax = [(2, 3), (3, 3), (2, 4)][trial % 3]
        m = _e2a_Model(K, Lmax, seed=trial, scale=float(rng.choice([0.5, 1.5, 3.0])))
        G = int(rng.integers(2, 9))
        idx = rng.choice(m.T, size=G, p=m.p)
        arr = np.sort(idx)[None, :]
        cf = _e2a_coefs(m, arr)
        ref, ref_inc = _e2a_est(m, arr, cf["sib_parent"])[0], _e2a_est(m, arr, cf["incl"])[0]
        seqs = [m.trajs[i] for i in idx]
        parent, seg, cnt0, sum0, edges = _e2a_build_radix(seqs, m.R[idx])
        coef, tail, cnt, sm, flops, I = _e2a_two_pass_model_i(parent, cnt0, sum0, G)
        g, gi, t_tail = np.zeros(m.pdim), np.zeros(m.pdim), 0
        for v in range(1, len(parent)):
            h, z = edges[v][0]
            u = parent[v]
            g += coef[v] * m.step_score[m.hidx[h], z]
            gi += coef[v] * (cnt[u] - 1) / cnt[u] * m.step_score[m.hidx[h], z]   # inclusive = Bessel-uncorrected
            if tail[v]:
                t_tail += seg[v] - 1
                for h, z in edges[v][1:]:
                    g += coef[v] * m.step_score[m.hidx[h], z]
        fc, fflops = _e2a_flat_model_i(seqs, m.R[idx], G)
        gf = np.zeros(m.pdim)
        for s, row in zip(seqs, fc):
            for t, cc in enumerate(row):
                gf += cc * m.step_score[m.hidx[s[:t]], s[t]]
        assert max(np.abs(g - ref).max(), np.abs(gf - ref).max(), np.abs(gi - ref_inc).max()) < 1e-13
        Er, D, cells = len(parent) - 1, int((cnt0 > 0).sum()), sum(len(s) for s in seqs)
        assert flops == 6 * Er + 3 * I and fflops == 7 * cells
        assert Er <= 2 * D - 1 and I <= D and D <= G                 # radix size bound (root may be unary)
        assert cells == int((cnt[1:] * seg[1:]).sum()) and cells >= Er + t_tail
    # ---- Model F: general two-pass == recursive reference on enumerated trees (unary nodes allowed)
    m = _e2a_Model(2, 3, seed=2)
    nu = {h: 1 for h in m.hists}
    nu[()] = 2
    nu[(0,)] = 2
    trees = _e2a_enum_trees(m, nu)
    for pr, tree in trees[:: max(1, len(trees) // 150)]:
        parent, nchild, leafR, edge = [-1], [0], [0.0], [None]

        def rec(node, v):
            nchild[v] = len(node[2])
            for z, sub in node[2]:
                parent.append(v); nchild.append(0); leafR.append(0.0); edge.append((node[1], z))
                c = len(parent) - 1
                if sub[0] == "L":
                    leafR[c] = m.R[sub[1]]
                else:
                    rec(sub, c)

        rec(tree, 0)
        coef, omega, mean, _ = _e2a_two_pass_model_f(np.array(parent), np.array(nchild), leafR)
        g = sum(coef[v] * m.step_score[edge[v][0], edge[v][1]] for v in range(1, len(parent)))
        assert np.abs(g - _e2a_est_tree(m, tree, "loo")).max() < 1e-13
    # ---- balanced two-level design at N = 1024: instrumented counts == closed forms, tree loss == flat loss
    n, L, d, N = 8, 64, 32, 1024
    mg = N // n
    R = rng.uniform(size=(mg, n))
    lp_pre, lp_cont = rng.normal(size=(mg, d)), rng.normal(size=(mg, n, L - d))
    parent, nchild = _e2a_two_level_arrays(mg, n)
    leafR = np.zeros(len(parent))
    seglp = np.zeros(len(parent))
    for i in range(mg):
        pv = 1 + i * (n + 1)
        seglp[pv] = lp_pre[i].sum()
        leafR[pv + 1 : pv + 1 + n] = R[i]
        seglp[pv + 1 : pv + 1 + n] = lp_cont[i].sum(1)
    coef, omega, mean, coef_flops = _e2a_two_pass_model_f(parent, nchild, leafR)
    cnts = _e2a_two_level_counts(N, n, L, d)
    Er = cnts["radix_edges"]
    assert coef_flops == cnts["coef_flops_tree"] == 3 * Er + 4 * cnts["forks"]
    loss_tree = float(coef[1:] @ seglp[1:])
    logp = np.concatenate([np.broadcast_to(lp_pre[:, None, :], (mg, n, d)), lp_cont], axis=2)
    loss_flat, flat_flops, flat_bytes = _e2a_flat_two_level(R, logp, d)
    assert abs(loss_tree - loss_flat) < 1e-10 * max(1.0, abs(loss_flat))
    assert flat_flops == cnts["flops_flat"] and flat_bytes == cnts["bytes_flat"]
    assert cnts["flops_tree"] == cnts["tokens_tree"] + 4 * Er + 4 * cnts["forks"]
    assert np.abs(omega[nchild == 0] - 1 / N).max() < 1e-18 and abs(omega[nchild == 0].sum() - 1) < 1e-12
    # ---- complexity table: exact linear scaling in N, zero regression at N = 1024 (and everywhere)
    tab = _e2a_complexity_table()
    assert sorted(tab["two_level"]) == [1024, 2048, 4096, 8192, 16384, 32768]
    for N, c in tab["two_level"].items():
        assert c["use_tree"] and c["flops_tree"] < 0.32 * c["flops_flat"] and c["bytes_tree"] < 0.1 * c["bytes_flat"]
        assert c["tokens_saved"] == (N // 8) * 7 * 32 and abs(c["token_ratio"] - 0.5625) < 1e-12
        assert tab["model_i_worst"][N]["use_tree"]
    c1 = tab["two_level"][1024]
    assert (c1["tokens_flat"], c1["tokens_tree"], c1["flops_flat"], c1["flops_tree"]) == (65536, 36864, 136964, 41988)
    assert (c1["bytes_flat"], c1["bytes_tree"]) == (535552, 44 * 1153)
    # guard actually bites in a degenerate case (G = 2 distinct length-1 trajectories): flat is chosen there
    assert 8 * 2 + 3 * 1 + 0 > 9 * 2
    for G in (4, 8, 16):
        assert all(_e2a_rb_flops(k, G) <= _e2a_rb_flops_bound(k, G) <= 4 * k * (G + 1) ** 2 for k in range(1, G + 1))
        assert tab["rb_weights"][G] <= 4 * G**3 / 6 + 40 * G     # max over k of O(k (G-k)^2) is O(G^3)


def test_e2a_exact_rational_end_to_end():
    """Tiny model in exact rational arithmetic (K=2, Lmax=2, G=3): errors are exactly zero."""
    Fr = Fraction
    hists = [(), (0,), (1,)]
    P = {(): [Fr(1, 2), Fr(1, 3), Fr(1, 6)], (0,): [Fr(2, 7), Fr(4, 7), Fr(1, 7)], (1,): [Fr(3, 5), Fr(1, 10), Fr(3, 10)]}
    trajs = [(2,), (0, 2), (0, 0), (0, 1), (1, 2), (1, 0), (1, 1)]
    R = [Fr(1, 3), Fr(1, 2), Fr(1), Fr(0), Fr(3, 4), Fr(1, 5), Fr(2, 3)]
    G, dim = 3, 9

    def score(h, z):
        v = [Fr(0)] * dim
        o = 3 * hists.index(h)
        for a in range(3):
            v[o + a] = Fr(int(a == z)) - P[h][a]
        return v

    def add(a, b, c=1):
        return [x + c * y for x, y in zip(a, b)]

    prob = []
    for t in trajs:
        pr = Fr(1)
        for s in range(len(t)):
            pr *= P[t[:s]][t[s]]
        prob.append(pr)
    assert sum(prob) == 1
    S = []
    for t in trajs:
        v = [Fr(0)] * dim
        for s in range(len(t)):
            v = add(v, score(t[:s], t[s]))
        S.append(v)
    gradJ = [Fr(0)] * dim
    for i in range(7):
        gradJ = add(gradJ, S[i], prob[i] * R[i])
    pi = {h: sum(prob[i] for i, t in enumerate(trajs) if t[: len(h)] == h and len(t) > len(h)) for h in hists}
    # reweighted field with w_G(pi(h))
    law = [Fr(0)] * dim
    for h in hists:
        wgt = 1 - (1 - (1 - pi[h]) ** G) / (G * pi[h])
        for z in range(3):
            num = sum(prob[i] * R[i] for i, t in enumerate(trajs) if len(t) > len(h) and t[: len(h) + 1] == h + (z,))
            law = add(law, score(h, z), wgt * num)        # pi(h) p(z|h) Q(h,z) = sum of p*R through (h,z)
    E = {k: [Fr(0)] * dim for k in ("plain", "incl", "sib", "rb")}
    byD = {}
    for tup in itertools.product(range(7), repeat=G):
        pr = prob[tup[0]] * prob[tup[1]] * prob[tup[2]]
        est = {k: [Fr(0)] * dim for k in ("plain", "incl", "sib")}
        for g in range(G):
            t = trajs[tup[g]]
            b_prev = Fr(0)
            for s in range(len(t)):
                grp = [g2 for g2 in range(G) if len(trajs[tup[g2]]) > s and trajs[tup[g2]][:s] == t[:s]]
                tot = sum(R[tup[g2]] for g2 in grp)
                sc = score(t[:s], t[s])
                est["plain"] = add(est["plain"], sc, R[tup[g]] / G)
                est["incl"] = add(est["incl"], sc, (R[tup[g]] - tot / len(grp)) / G)
                b = (tot - R[tup[g]]) / (len(grp) - 1) if len(grp) >= 2 else b_prev
                est["sib"] = add(est["sib"], sc, (R[tup[g]] - b) / G)
                b_prev = b
        for k in est:
            E[k] = add(E[k], est[k], pr)
        D = tuple(sorted(set(tup)))
        rec = byD.setdefault(D, [Fr(0), [Fr(0)] * 7])
        rec[0] += pr
        for j in D:
            rec[1][j] += pr * tup.count(j)
    assert E["plain"] == gradJ and E["sib"] == gradJ          # exactly unbiased
    assert E["incl"] == law and E["incl"] != gradJ            # exact weight law, biased
    # RB estimator from the exact conditional multiplicities; closed form for |D| = 2
    for D, (wd, en) in byD.items():
        est = [Fr(0)] * dim
        for j in D:
            est = add(est, S[j], en[j] / wd / G * R[j])
        E["rb"] = add(E["rb"], est, wd)
        if len(D) == 2:
            a, b = prob[D[0]], prob[D[1]]
            assert en[D[0]] / wd == G * a * ((a + b) ** (G - 1) - a ** (G - 1)) / ((a + b) ** G - a**G - b**G)
        if len(D) == G:
            assert all(en[j] / wd == 1 for j in D)
    assert E["rb"] == gradJ


# ====================================================================================================
# PART [e2b]  (merged from scratch/coord-3/e2-entropy/test_e2_entropy.py)
# ====================================================================================================
"""Machine verification for E2 Part B: entropy-modulated score fields.

Modulated advantage  Atilde_{g,t} = A_g + alpha * sign(A_g) * H_{g,t},  A_g = R_g - b_g,
field  F_alpha(theta) = E[(1/G) sum_g sum_t Atilde_{g,t} grad log p(z_{g,t} | z_{g,<t})].
  Variant P: H_{g,t} = Shannon entropy of p(. | z_{g,<t})      (function of the history)
  Variant S: H_{g,t} = -log p(z_{g,t} | z_{g,<t})              (surprisal of the sampled token)

All expectations are Monte-Carlo free (exhaustive enumeration over G-tuples of trajectories).
Self-contained: numpy, scipy, sympy, mpmath only.  Deterministic.  Target runtime <= 6 s.
"""
import itertools
import math

import mpmath as mp
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

_e2b_LN2 = math.log(2.0)


# =========================================================================================
# helpers
# =========================================================================================
def _e2b_kappa(G, J):
    """kappa_G(J) = c(1) - c(0) = 2 - J^(G-1) - (1-J)^(G-1)  (leave-one-out baseline, binary R)."""
    return 2 - J ** (G - 1) - (1 - J) ** (G - 1)


def _e2b_cbar(G, J):
    """E[sign(A_g)] = 2J - 1 - J^G + (1-J)^G."""
    return 2 * J - 1 - J ** G + (1 - J) ** G


def _e2b_sig(t):
    return 1.0 / (1.0 + math.exp(-t))


def _e2b_softplus(t):
    return max(t, 0.0) + math.log1p(math.exp(-abs(t)))


def _e2b_Hb(p):
    """Binary entropy in nats."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log(p) - (1 - p) * math.log1p(-p)


def _e2b_softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def _e2b_random_tree(rng, K, Lmax, kind, p_stop=0.35):
    """Random tabular tree. child[h][a] = internal child index or -1 (sequence stops: 'stop is
    an action', variable length). rew[h][a] = [(value, prob), ...] reward law at a stopping (h,a)."""
    child, rew = [], []

    def new_node(d):
        idx = len(child)
        child.append([-1] * K)
        rew.append([None] * K)
        for a in range(K):
            if d + 1 < Lmax and rng.random() > p_stop:
                child[idx][a] = new_node(d + 1)
            elif kind == "binary_det":
                rew[idx][a] = [(float(rng.integers(0, 2)), 1.0)]
            elif kind == "bernoulli":
                q = float(rng.integers(1, 8)) / 8.0
                rew[idx][a] = [(1.0, q), (0.0, 1.0 - q)]
            else:  # "dyadic": general R in [0,1], exact ties possible
                rew[idx][a] = [(float(rng.integers(0, 5)) / 4.0, 0.5), (float(rng.integers(0, 5)) / 4.0, 0.5)]
        return idx

    new_node(0)
    return child, rew


def _e2b_outcomes(child, rew, p):
    out = []

    def rec(h, prob, path):
        for a in range(p.shape[1]):
            if child[h][a] >= 0:
                rec(child[h][a], prob * p[h, a], path + [(h, a)])
            else:
                for (v, q) in rew[h][a]:
                    out.append((prob * p[h, a] * q, v, path + [(h, a)]))

    rec(0, 1.0, [])
    return out


def _e2b_node_quantities(child, rew, p, f=lambda r: r):
    """pi(h), Q_f(h,a) = E[f(R) | h, a], V_f(h) = E[f(R) | h]."""
    n, K = p.shape
    pi, Q, V = np.zeros(n), np.zeros((n, K)), np.zeros(n)

    def down(h, prob):
        pi[h] = prob
        for a in range(K):
            if child[h][a] >= 0:
                down(child[h][a], prob * p[h, a])

    def up(h):
        for a in range(K):
            Q[h, a] = up(child[h][a]) if child[h][a] >= 0 else sum(q * f(v) for v, q in rew[h][a])
        V[h] = float(p[h] @ Q[h])
        return V[h]

    down(0, 1.0)
    up(0)
    return pi, Q, V


def _e2b_brute_force_field(child, rew, p, G, alpha, variant, baseline="loo"):
    """Exact E[(1/G) sum_g sum_t (A_g + alpha sign(A_g) H_{g,t}) s_{g,t}] by enumerating ALL
    G-tuples of trajectories and ALL g (no exchangeability shortcut).  Logit coordinates:
    s_t = e_{(h_t,z_t)} - p(.|h_t).  baseline: 'loo' (mean of the other G-1 rewards) or a float."""
    n, K = p.shape
    outs = _e2b_outcomes(child, rew, p)
    T = len(outs)
    P = np.array([o[0] for o in outs])
    R = np.array([o[1] for o in outs])
    logp = np.log(p)
    Hnode = -(p * logp).sum(axis=1)
    S = np.zeros((T, n, K))
    SH = np.zeros((T, n, K))
    for i, (_, _, path) in enumerate(outs):
        for (h, a) in path:
            s = -p[h].copy()
            s[a] += 1.0
            S[i, h] += s
            SH[i, h] += (Hnode[h] if variant == "P" else -logp[h, a]) * s
    W = P
    for _ in range(G - 1):
        W = np.multiply.outer(W, P)
    F = np.zeros((n, K))
    for g in range(G):
        shp = [1] * G
        shp[g] = T
        Rg = R.reshape(shp)
        if baseline == "loo":
            oth = 0.0
            for j in range(G):
                if j != g:
                    shj = [1] * G
                    shj[j] = T
                    oth = oth + R.reshape(shj)
            D = (G - 1) * Rg - oth            # (G-1) A_g : division-free, exact for dyadic rewards
            A = D / (G - 1)
        else:
            D = Rg - float(baseline) + 0.0 * W
            A = D
        axes = tuple(j for j in range(G) if j != g)
        mA = (W * A).sum(axis=axes)
        mS = (W * np.sign(D)).sum(axis=axes)
        F += np.tensordot(mA, S, axes=1) + alpha * np.tensordot(mS, SH, axes=1)
    return F / G


def _e2b_c_table(child, rew, p, G, baseline="loo"):
    """c(r) = E[sign(r - b)] using only the reward marginal; also returns J = E[R]."""
    marg = {}
    for pr, v, _ in _e2b_outcomes(child, rew, p):
        marg[v] = marg.get(v, 0.0) + pr
    J = sum(v * q for v, q in marg.items())
    tab = {}
    for r in marg:
        if baseline == "loo":
            tot = 0.0
            for combo in itertools.product(sorted(marg), repeat=G - 1):
                w = 1.0
                for v in combo:
                    w *= marg[v]
                d = (G - 1) * r - sum(combo)
                tot += w * ((d > 0) - (d < 0))
            tab[r] = tot
        else:
            d = r - float(baseline)
            tab[r] = float((d > 0) - (d < 0))
    return tab, J


def _e2b_closed_form(child, rew, p, G, alpha, baseline="loo"):
    ctab, J = _e2b_c_table(child, rew, p, G, baseline)
    pi, Q, V = _e2b_node_quantities(child, rew, p)
    _, Qc, Vc = _e2b_node_quantities(child, rew, p, f=lambda r: ctab[r])
    ell = -np.log(p)
    H = (p * ell).sum(axis=1)
    gradJ = pi[:, None] * p * (Q - V[:, None])
    FP = gradJ + alpha * (pi * H)[:, None] * p * (Qc - Vc[:, None])
    FS = gradJ + alpha * pi[:, None] * p * (ell * Qc - (p * ell * Qc).sum(axis=1, keepdims=True))
    return dict(J=J, gradJ=gradJ, FP=FP, FS=FS, pi=pi, Q=Q, V=V, H=H, ell=ell, Qc=Qc, ctab=ctab)


def _e2b_A_m(m, p, log=mp.log):
    """A_m(p) = int_0^p x^m H(x) dx (H = binary entropy, nats), closed form."""
    return (-(m + 1) * p ** (m + 2) * log(p)
            + (1 - (m + 2) * p ** (m + 1) + (m + 1) * p ** (m + 2)) * log(1 - p)
            + sum(p ** k / k for k in range(1, m + 2))) / ((m + 1) * (m + 2))


def _e2b_binom(n, m):
    return math.comb(n, m)


def _e2b_potential(G, p, r0, D, alpha, log=mp.log):
    """K=2 one-step potential  Jtilde_alpha = J + alpha*Delta*int_0^p kappa_G(r0 + Delta x) H(x) dx."""
    n = G - 1
    tot = 0
    for m in range(n + 1):
        km = (2 if m == 0 else 0) - _e2b_binom(n, m) * D ** m * (r0 ** (n - m) + (-1) ** m * (1 - r0) ** (n - m))
        tot = tot + km * _e2b_A_m(m, p, log)
    return r0 + D * p + alpha * D * tot


def _e2b_rn187(x):
    """Round-to-nearest-even to the (1,8,7) format (8 significant bits), normal range."""
    x = np.asarray(x, dtype=np.float64)
    m, e = np.frexp(x)
    return np.ldexp(np.rint(m * 256.0) / 256.0, e)


def _e2b_entropy_from_logits(x, rnd=lambda v: v):
    """Entropy of softmax(x) as a sum of NON-NEGATIVE terms:
       d_k = x_max - x_k >= 0,  E = sum_{k != k*} e^{-d_k},  S = sum_{k != k*} e^{-d_k} d_k,
       H = log1p(E) + S / (1 + E).   Every elementary result is passed through `rnd`.
       Returns (H_hat, [d_hat_k])."""
    x = np.asarray(x, dtype=np.float64)
    kstar = int(np.argmax(x))
    E, S, ds = 0.0, 0.0, []
    for k in range(len(x)):
        if k == kstar:
            continue
        d = float(rnd(x[kstar] - x[k]))
        ds.append(d)
        e = float(rnd(math.exp(-d)))
        E = float(rnd(E + e))
        S = float(rnd(S + float(rnd(e * d))))
    return float(rnd(float(rnd(math.log1p(E))) + float(rnd(S / float(rnd(1.0 + E)))))), ds


def _e2b_entropy_ref(ds):
    """40-digit entropy of the distribution with logit gaps ds (plus the arg-max token with gap 0)."""
    dm = [mp.mpf(float(v)) for v in ds]
    E = mp.fsum(mp.exp(-v) for v in dm)
    S = mp.fsum(mp.exp(-v) * v for v in dm)
    return mp.log1p(E) + S / (1 + E)


def _e2b_complexity(N, Lbar, K, bytes_per_scalar=8):
    """Leading-constant FLOP / byte model (per step = one row of K logits; exp/log/compare = 1)."""
    base_step = 6 * K + 2                 # fwd log-softmax 4K, bwd score A*(onehot - p) 2K+2
    extra_P_step = 2 * K + 3              # K mul + (K-1) add + 1 mul + 1 add (entropy) + 1 mul + 1 add (Atilde)
    extra_S_step = 2                      # surprisal is already available: 1 mul + 1 add
    per_sample = 2                        # sign(A_g), alpha*sign(A_g)
    steps = N * Lbar
    return dict(base_flops=steps * base_step,
                extra_flops_P=steps * extra_P_step + N * per_sample,
                extra_flops_S=steps * extra_S_step + N * per_sample,
                extra_bytes_P=steps * bytes_per_scalar + N,      # stored H_{g,t} + 1 sign byte / sample
                extra_bytes_S=N,                                 # surprisal already stored by the base
                extra_wire_scalars=0)


def _e2b_brute_force_published(child, rew, p, G, alpha, kclip, baseline="loo"):
    """Published shaping (Cheng et al., arXiv 2506.14758, eqs. (5)-(6) as quoted in the literature notes):
           A_shaped_{g,t} = A_g + min(alpha * H_{g,t}, |A_g| / kclip),   H_{g,t} = entropy of p(.|z_{g,<t}).
    kclip=None means "no clip" (bonus alpha * H_{g,t}).  Exhaustive enumeration over all G-tuples and all g.
    Returns (F, U, C): the full field, and the bonus contributions of the samples on the un-clipped branch
    (alpha H <= |A|/kclip) and on the clipped branch (alpha H > |A|/kclip) separately; F = gradJ-part + U + C."""
    n, K = p.shape
    outs = _e2b_outcomes(child, rew, p)
    T = len(outs)
    P = np.array([o[0] for o in outs])
    R = np.array([o[1] for o in outs])
    Hnode = -(p * np.log(p)).sum(axis=1)
    S = np.zeros((T, n, K))
    for i, (_, _, path) in enumerate(outs):
        for (h, a) in path:
            S[i, h] -= p[h]
            S[i, h, a] += 1.0
    W = P
    for _ in range(G - 1):
        W = np.multiply.outer(W, P)
    F, U, C = np.zeros((n, K)), np.zeros((n, K)), np.zeros((n, K))
    for g in range(G):
        shp = [1] * G
        shp[g] = T
        Rg = R.reshape(shp)
        if baseline == "loo":
            oth = 0.0
            for j in range(G):
                if j != g:
                    shj = [1] * G
                    shj[j] = T
                    oth = oth + R.reshape(shj)
            A = ((G - 1) * Rg - oth) / (G - 1)
        else:
            A = Rg - float(baseline) + 0.0 * W
        axes = tuple(j for j in range(G) if j != g)
        F += np.tensordot((W * A).sum(axis=axes), S, axes=1)
        for h in range(n):
            a = alpha * Hnode[h]
            if kclip is None:
                un, cl = np.full(A.shape, a), np.zeros(A.shape)
            else:
                lim = np.abs(A) / kclip
                un, cl = np.where(a <= lim, a, 0.0), np.where(a > lim, lim, 0.0)
            U[h] += (W * un).sum(axis=axes) @ S[:, h, :]
            C[h] += (W * cl).sum(axis=axes) @ S[:, h, :]
    return (F + U + C) / G, U / G, C / G


def _e2b_published_closed_form(child, rew, p, G, alpha, kclip, baseline="loo"):
    """F_pub = grad J + sum_h pi(h) sum_z grad p(z|h) E[phi_{alpha H(h)}(R) | h,z],
       phi_a(r) = E_b[min(a, |r - b| / kclip)]  (b = baseline, independent of the sample)."""
    n, K = p.shape
    marg = {}
    for pr, v, _ in _e2b_outcomes(child, rew, p):
        marg[v] = marg.get(v, 0.0) + pr
    pi, Q, V = _e2b_node_quantities(child, rew, p)
    H = -(p * np.log(p)).sum(axis=1)
    F = pi[:, None] * p * (Q - V[:, None])
    for h in range(n):
        a = alpha * H[h]
        tab = {}
        for r in marg:
            if baseline == "loo":
                tot = 0.0
                for combo in itertools.product(sorted(marg), repeat=G - 1):
                    w = 1.0
                    for v in combo:
                        w *= marg[v]
                    tot += w * min(a, abs((G - 1) * r - sum(combo)) / ((G - 1) * kclip))
                tab[r] = tot
            else:
                tab[r] = min(a, abs(r - float(baseline)) / kclip)
        _, Qf, Vf = _e2b_node_quantities(child, rew, p, f=lambda r: tab[r])
        F[h] += pi[h] * p[h] * (Qf[h] - Vf[h])
    return F


def _e2b_pub_D(a, J, G, kclip):
    """Binary rewards, LOO baseline:  D(a; J) = E_m[min(a, (n-m)/(n kclip)) - min(a, m/(n kclip))],
       n = G-1, m ~ Binomial(n, J).  Weight of history h in the published field: 1 + D(alpha H(h); J)."""
    n = G - 1
    return sum(math.comb(n, m) * J ** m * (1 - J) ** (n - m)
               * (min(a, (n - m) / (n * kclip)) - min(a, m / (n * kclip))) for m in range(n + 1))


# =========================================================================================
# B0
# =========================================================================================
def test_e2b_b0_reweighting_lemma():
    rng = np.random.default_rng(101)
    worst = 0.0
    for trial in range(5):
        K = 2 + trial % 2
        child, rew = _e2b_random_tree(rng, K, 3, "bernoulli")
        n = len(child)
        p = _e2b_softmax(rng.normal(size=(n, K)))
        outs = _e2b_outcomes(child, rew, p)
        T = len(outs)
        G = 2 if T > 30 else 3
        P = np.array([o[0] for o in outs])
        feat = np.array([o[1] + 0.37 * len(o[2]) for o in outs])      # statistic of an "other" sample
        pi, Q, V = _e2b_node_quantities(child, rew, p)
        cfun = lambda h, osum: math.cos(1.0 + 0.7 * h + osum) + 0.5
        bfun = lambda h, osum: 3.0 * math.sin(2.0 + 1.3 * h * osum)
        lhs, wbar = np.zeros((n, K)), np.zeros(n)
        for combo in itertools.product(range(T), repeat=G - 1):
            wo = float(np.prod(P[list(combo)]))
            osum = float(feat[list(combo)].sum())
            for h in range(n):
                wbar[h] += wo * cfun(h, osum)
            for (pr, v, path) in outs:
                for (h, a) in path:
                    s = -p[h].copy()
                    s[a] += 1.0
                    lhs[h] += wo * pr * cfun(h, osum) * (v - bfun(h, osum)) * s
        rhs = (pi * wbar)[:, None] * p * (Q - V[:, None])
        worst = max(worst, float(np.abs(lhs - rhs).max()))
    assert worst < 1e-12


# =========================================================================================
# B1 / B5: exact fields by exhaustive enumeration
# =========================================================================================
def test_e2b_b1_b5_exact_field_enumeration():
    rng = np.random.default_rng(20261203)
    worst = dict(P=0.0, S=0.0, Pbin=0.0, Sbin=0.0)
    ncase, big = 0, 0
    for kind in ("binary_det", "bernoulli", "dyadic"):
        for K in (2, 3):
            for Lmax in (1, 2, 3):
                for G in (2, 3, 4):
                    child, rew = _e2b_random_tree(rng, K, Lmax, kind)
                    n = len(child)
                    p = _e2b_softmax(rng.normal(size=(n, K)) * 1.3)
                    T = len(_e2b_outcomes(child, rew, p))
                    if T ** G > 1.5e6:
                        continue
                    big = max(big, T ** G)
                    alpha = float(rng.uniform(-1.5, 2.0))
                    cf = _e2b_closed_form(child, rew, p, G, alpha)
                    for variant in ("P", "S"):
                        bf = _e2b_brute_force_field(child, rew, p, G, alpha, variant)
                        worst[variant] = max(worst[variant], float(np.abs(bf - cf["F" + variant]).max()))
                    if kind != "dyadic":
                        J, kap = cf["J"], _e2b_kappa(G, cf["J"])
                        adv = cf["Q"] - cf["V"][:, None]
                        # B1 (binary):  F = sum_h pi(h) (1 + alpha kappa_G(J) H(h)) sum_z grad p Q
                        FPb = (cf["pi"] * (1 + alpha * kap * cf["H"]))[:, None] * p * adv
                        worst["Pbin"] = max(worst["Pbin"], float(np.abs(FPb - cf["FP"]).max()))
                        # B5 (binary): sigma(h) = E[sign A | h] = Cbar_G(J) + kappa (V(h) - J)
                        sigma = _e2b_cbar(G, J) + kap * (cf["V"] - J)
                        cov = (p * cf["ell"] * adv).sum(axis=1, keepdims=True)
                        FSb = cf["pi"][:, None] * p * (adv + alpha * sigma[:, None] * (cf["ell"] - cf["H"][:, None])
                                                       + alpha * kap * (cf["ell"] * adv - cov))
                        worst["Sbin"] = max(worst["Sbin"], float(np.abs(FSb - cf["FS"]).max()))
                    ncase += 1
    # full-depth trees (no early stop): K=3, L=3, G=4 -> 27^4 = 531441 tuples; K=2, L=3 Bernoulli, G=4 -> 16^4
    for (K, Lmax, G, kind) in ((3, 3, 4, "binary_det"), (2, 3, 4, "bernoulli"), (3, 2, 4, "dyadic"), (3, 3, 3, "dyadic")):
        child, rew = _e2b_random_tree(rng, K, Lmax, kind, p_stop=0.0)
        p = _e2b_softmax(rng.normal(size=(len(child), K)))
        T = len(_e2b_outcomes(child, rew, p))
        big = max(big, T ** G)
        alpha = float(rng.uniform(0.3, 2.0))
        cf = _e2b_closed_form(child, rew, p, G, alpha)
        for variant in ("P", "S"):
            bf = _e2b_brute_force_field(child, rew, p, G, alpha, variant)
            worst[variant] = max(worst[variant], float(np.abs(bf - cf["F" + variant]).max()))
        ncase += 1
    assert ncase >= 45 and big >= 5e5
    assert max(worst.values()) < 1e-12, worst


def test_e2b_b1_generic_baseline_independent_of_tau_g():
    """Constant baselines: kappa_b = P(b<1) + P(b>0) for b in [0,1]:  b in (0,1) -> 2, b in {0,1} -> 1."""
    rng = np.random.default_rng(5)
    for b, kap_expected in ((0.3, 2.0), (0.0, 1.0), (1.0, 1.0)):
        child, rew = _e2b_random_tree(rng, 3, 3, "bernoulli")
        p = _e2b_softmax(rng.normal(size=(len(child), 3)))
        alpha = 0.9
        cf = _e2b_closed_form(child, rew, p, 3, alpha, baseline=b)
        assert abs((cf["ctab"][1.0] - cf["ctab"][0.0]) - kap_expected) < 1e-15
        for variant in ("P", "S"):
            bf = _e2b_brute_force_field(child, rew, p, 3, alpha, variant, baseline=b)
            assert np.abs(bf - cf["F" + variant]).max() < 1e-12
        FP = (cf["pi"] * (1 + alpha * kap_expected * cf["H"]))[:, None] * p * (cf["Q"] - cf["V"][:, None])
        assert np.abs(FP - cf["FP"]).max() < 1e-13


def test_e2b_b1_b5_sympy_exact_bandit():
    """Symbolic enumeration, K=2 Bernoulli bandit, exact polynomial identity (G=2,3)."""
    al, p, r1, r0, Hs, l1, l0 = sp.symbols("alpha p r1 r0 H ell1 ell0")
    outs = [(p * r1, 1, 1 - p, l1), (p * (1 - r1), 0, 1 - p, l1),
            ((1 - p) * r0, 1, -p, l0), ((1 - p) * (1 - r0), 0, -p, l0)]
    for G in (2, 3):
        EP, ES = 0, 0
        for tup in itertools.product(range(4), repeat=G):
            w = sp.Integer(1)
            for i in tup:
                w *= outs[i][0]
            Rs = [outs[i][1] for i in tup]
            for g in range(G):
                d = (G - 1) * Rs[g] - (sum(Rs) - Rs[g])
                sg = (d > 0) - (d < 0)
                EP += w * (sp.Rational(d, G - 1) + al * sg * Hs) * outs[tup[g]][2] / G
                ES += w * (sp.Rational(d, G - 1) + al * sg * outs[tup[g]][3]) * outs[tup[g]][2] / G
        J, D = p * r1 + (1 - p) * r0, r1 - r0
        FP = (1 + al * _e2b_kappa(G, J) * Hs) * p * (1 - p) * D
        X = (1 - p) * l1 + p * l0
        FS = p * (1 - p) * (D * (1 + al * _e2b_kappa(G, J) * X) + al * _e2b_cbar(G, J) * (l1 - l0))
        assert sp.expand(EP - FP) == 0
        assert sp.expand(ES - FS) == 0
    # kappa, Cbar identities
    J = sp.Symbol("J")
    assert sp.expand(_e2b_cbar(2, J)) == 0
    assert sp.expand(_e2b_cbar(3, J) - J * (1 - J) * (2 * J - 1)) == 0
    assert sp.expand(_e2b_kappa(3, J) - (1 + 2 * J * (1 - J))) == 0
    for G in (2, 3, 5):   # Cbar = c0 + kappa*J with c0 = -(1-(1-J)^(G-1))
        assert sp.expand(-(1 - (1 - J) ** (G - 1)) + _e2b_kappa(G, J) * J - _e2b_cbar(G, J)) == 0


# =========================================================================================
# B2: conservativeness
# =========================================================================================
def test_e2b_b2_k2_potential_closed_form():
    # (i) exact symbolic derivative: d Jtilde / d theta = (1 + alpha kappa_G(J) H(p)) p (1-p) Delta
    al, p, r0, D = sp.symbols("alpha p r0 Delta", positive=True)
    Hb = -p * sp.log(p) - (1 - p) * sp.log(1 - p)
    for G in (2, 3, 4):
        Jt = _e2b_potential(G, p, r0, D, al, log=sp.log)
        resid = sp.diff(Jt, p) - (D + al * D * _e2b_kappa(G, r0 + D * p) * Hb)
        assert sp.simplify(sp.expand(resid)) == 0
    # G = 2 simplification
    J2 = r0 + D * p + al * D * (p + (1 - p) ** 2 * sp.log(1 - p) - p ** 2 * sp.log(p)) / 2
    assert sp.simplify(sp.expand(_e2b_potential(2, p, r0, D, al, log=sp.log) - J2)) == 0
    # (ii) finite differences in theta (binary64), < 1e-9
    worst = 0.0
    for G in (2, 3, 4, 8, 16):
        for (r0v, r1v, th, av) in ((0.2, 0.9, -0.8, 1.75), (0.8, 0.1, 1.6, -0.5), (0.0, 1.0, -3.0, 3.0), (0.35, 0.36, 0.0, 10.0)):
            Dv = r1v - r0v
            f = lambda t: float(_e2b_potential(G, _e2b_sig(t), r0v, Dv, av, log=math.log))
            h = 1e-4
            fd = (-f(th + 2 * h) + 8 * f(th + h) - 8 * f(th - h) + f(th - 2 * h)) / (12 * h)
            pv = _e2b_sig(th)
            F = (1 + av * _e2b_kappa(G, r0v + Dv * pv) * _e2b_Hb(pv)) * pv * (1 - pv) * Dv
            worst = max(worst, abs(fd - F))
    assert worst < 1e-9, worst
    # (iii) mpmath 50+ digits against quadrature of the defining integral
    mp.mp.dps = 55
    Hm = lambda t: -t * mp.log(t) - (1 - t) * mp.log(1 - t) if 0 < t < 1 else mp.mpf(0)
    worst = mp.mpf(0)
    for G in (2, 3, 4, 16):
        for (r0v, r1v, pv, av) in ((mp.mpf(1) / 5, mp.mpf(9) / 10, mp.mpf(3) / 10, mp.mpf(7) / 4),
                                   (mp.mpf(4) / 5, mp.mpf(1) / 10, mp.mpf(83) / 100, -mp.mpf(1) / 2)):
            Dv = r1v - r0v
            quad = r0v + Dv * pv + av * Dv * mp.quad(
                lambda t: (2 - (r0v + Dv * t) ** (G - 1) - (1 - r0v - Dv * t) ** (G - 1)) * Hm(t), [0, pv / 2, pv])
            worst = max(worst, abs(quad - _e2b_potential(G, pv, r0v, Dv, av)))
    mp.mp.dps = 15
    assert worst < mp.mpf(10) ** (-50), worst
    # A_m(1) = H_{m+1} / ((m+1)(m+2))  (limit p -> 1)
    for m in range(4):
        lim = sp.limit(_e2b_A_m(m, p, log=sp.log), p, 1, "-")
        assert sp.simplify(lim - sp.harmonic(m + 1) / ((m + 1) * (m + 2))) == 0


def test_e2b_b2_k3_bandit_curl_exact():
    """One-step K=3: dF_i/dth_j - dF_j/dth_i = alpha kappa p_i p_j [(ln p_i+H)(r_j-J) - (ln p_j+H)(r_i-J)]."""
    al = sp.Symbol("alpha")
    th = sp.symbols("theta1:4", real=True)
    rr = sp.symbols("r1:4", real=True)
    Z = sum(sp.exp(t) for t in th)
    pp = [sp.exp(t) / Z for t in th]
    J = sum(a * b for a, b in zip(pp, rr))
    H = -sum(a * sp.log(a) for a in pp)
    G = 3
    F = [(1 + al * _e2b_kappa(G, J) * H) * sp.diff(J, t) for t in th]
    pairs = ((0, 1), (0, 2), (1, 2))
    curls = [sp.diff(F[i], th[j]) - sp.diff(F[j], th[i]) for i, j in pairs]      # symbolic Jacobian asymmetry
    forms = [al * _e2b_kappa(G, J) * pp[i] * pp[j] * ((sp.log(pp[i]) + H) * (rr[j] - J) - (sp.log(pp[j]) + H) * (rr[i] - J))
             for i, j in pairs]
    f_curl = sp.lambdify((al,) + th + rr, curls, "mpmath")
    f_form = sp.lambdify((al,) + th + rr, forms, "mpmath")
    f_F = sp.lambdify((al,) + th + rr, F, "mpmath")
    mp.mp.dps = 45
    tol = mp.mpf(10) ** (-38)
    q = lambda a, b: mp.mpf(a) / b
    # (i) formula vs symbolic differentiation at a generic point
    pt = (q(7, 10), q(3, 10), -q(7, 10), q(1, 5), q(9, 10), q(1, 4), q(3, 5))
    assert max(abs(x - y) for x, y in zip(f_curl(*pt), f_form(*pt))) < tol
    assert min(abs(x) for x in f_curl(*pt)) > mp.mpf(10) ** (-4)                 # genuinely asymmetric Jacobian
    # (ii) exact value at p = (1/2, 1/3, 1/6), r = (1, 0, 0): J = 1/2, kappa_3 = 3/2, curl = (-,+,-) alpha ln2 / 24
    ex = (mp.mpf(1), mp.log(3), mp.log(2), mp.mpf(0), mp.mpf(1), mp.mpf(0), mp.mpf(0))
    expect = (-mp.log(2) / 24, mp.log(2) / 24, -mp.log(2) / 24)
    assert max(abs(x - y) for x, y in zip(f_curl(*ex), expect)) < tol
    #      ... and the same value in exact SymPy arithmetic from the closed formula with rational p
    pr = [sp.Rational(1, 2), sp.Rational(1, 3), sp.Rational(1, 6)]
    rv = [1, 0, 0]
    Jv = sum(a * b for a, b in zip(pr, rv))
    Hv = -sum(a * sp.log(a) for a in pr)
    for (i, j), sgn in zip(pairs, (-1, 1, -1)):
        val = al * _e2b_kappa(G, Jv) * pr[i] * pr[j] * ((sp.log(pr[i]) + Hv) * (rv[j] - Jv) - (sp.log(pr[j]) + Hv) * (rv[i] - Jv))
        val = sp.expand(sp.expand_log(val, force=True))
        assert sp.simplify(val - sgn * al * sp.log(2) / 24) == 0
    # (iii) zero set of the curl = Gibbs curve theta = lambda * r (+ const)
    lam = q(13, 10)
    gib = (mp.mpf(1), lam * q(9, 10), lam * q(1, 4), lam * q(3, 5), q(9, 10), q(1, 4), q(3, 5))
    assert max(abs(x) for x in f_curl(*gib)) < tol
    # (iv) constant rewards: F == 0 (the only globally conservative reward vectors for K >= 3)
    cst = (q(7, 10), q(3, 10), -q(7, 10), q(1, 5), q(2, 5), q(2, 5), q(2, 5))
    assert max(abs(x) for x in f_F(*cst)) < tol and max(abs(x) for x in f_curl(*cst)) < tol
    # (v) two-valued rewards r = (1, 0, 0) at a generic point: still non-conservative
    two = (mp.mpf(1), q(3, 10), -q(7, 10), q(1, 5), mp.mpf(1), mp.mpf(0), mp.mpf(0))
    assert abs(f_curl(*two)[2]) > mp.mpf(10) ** (-4)
    mp.mp.dps = 15


def test_e2b_b2_two_step_curl_exact():
    """Two-step tabular model with K=2 tokens per step is non-conservative:
       d_a F_b - d_b F_a = alpha (H(q) - H(p)) d_a d_b K_G(J),  K_G' = kappa_G."""
    al = sp.Symbol("alpha")
    a, b = sp.symbols("theta_a theta_b", real=True)
    s0, s10, s11 = sp.symbols("rho0 rho10 rho11", real=True)
    P, Q = 1 / (1 + sp.exp(-a)), 1 / (1 + sp.exp(-b))
    Hb = lambda x: -x * sp.log(x) - (1 - x) * sp.log(1 - x)
    J = (1 - P) * s0 + P * ((1 - Q) * s10 + Q * s11)
    y = sp.Symbol("y")
    for G in (2, 3):
        Fa = (1 + al * _e2b_kappa(G, J) * Hb(P)) * sp.diff(J, a)
        Fb = (1 + al * _e2b_kappa(G, J) * Hb(Q)) * sp.diff(J, b)
        curl = sp.diff(Fb, a) - sp.diff(Fa, b)
        KG = sp.integrate(_e2b_kappa(G, y), (y, 0, y))
        form = al * (Hb(Q) - Hb(P)) * sp.diff(KG.subs(y, J), a, b)
        num = {a: sp.Rational(2, 5), b: -sp.Rational(11, 10), s0: sp.Rational(1, 3), s10: sp.Rational(1, 8),
               s11: sp.Rational(7, 8), al: sp.Rational(3, 2)}
        assert abs(sp.N((curl - form).subs(num), 40)) < sp.Float("1e-35")
        if G == 2:   # explicit: p = 1/2, q = 3/4, rewards (rho0; rho10, rho11) = (0; 0, 1)
            ex = {a: 0, b: sp.log(3), s0: 0, s10: 0, s11: 1}
            exact = sp.Rational(3, 256) * al * sp.log(sp.Rational(16, 27))
            assert abs(sp.N((curl.subs(ex) - exact).subs(al, 1), 40)) < sp.Float("1e-35")
            assert float(exact.subs(al, 1)) < -6.1e-3


def test_e2b_b2_stop_gradient_surrogate():
    """L(theta; theta') = sum_h pi'(h) w'(h) sum_z p_theta(z|h) Q'(h,z); grad_theta L at theta'=theta is F_alpha,
    while the gradient of theta -> L(theta; theta) (no stop-gradient) is something else."""
    rng = np.random.default_rng(11)
    child, rew = _e2b_random_tree(rng, 3, 3, "bernoulli", p_stop=0.2)
    n, K, G, alpha = len(child), 3, 4, 1.3
    th0 = rng.normal(size=(n, K))

    def L(theta, theta_prime):
        cf = _e2b_closed_form(child, rew, _e2b_softmax(theta_prime), G, alpha)
        w = 1 + alpha * _e2b_kappa(G, cf["J"]) * cf["H"]
        return float(((cf["pi"] * w)[:, None] * _e2b_softmax(theta) * cf["Q"]).sum())

    F = _e2b_closed_form(child, rew, _e2b_softmax(th0), G, alpha)["FP"]
    g_stop, g_full = np.zeros((n, K)), np.zeros((n, K))
    h = 1e-5
    for i in range(n):
        for k in range(K):
            e = np.zeros((n, K))
            e[i, k] = h
            g_stop[i, k] = (L(th0 + e, th0) - L(th0 - e, th0)) / (2 * h)
            g_full[i, k] = (L(th0 + e, th0 + e) - L(th0 - e, th0 - e)) / (2 * h)
    assert np.abs(g_stop - F).max() < 1e-9
    assert np.abs(g_full - F).max() > 1e-3


# =========================================================================================
# B3: tabular softmax, Lyapunov property, sharp threshold, rates
# =========================================================================================
def test_e2b_b3_tabular_lyapunov_and_kantorovich():
    rng = np.random.default_rng(31)
    for trial in range(30):
        K = 2 + trial % 2
        G = (2, 3, 4, 8)[trial % 4]
        child, rew = _e2b_random_tree(rng, K, 3, "bernoulli", p_stop=0.25)
        p = _e2b_softmax(rng.normal(size=(len(child), K)) * 1.5)
        acrit = -1.0 / ((2 - 2.0 ** (2 - G)) * math.log(K))
        alpha = float(rng.uniform(acrit, 3.0))
        cf = _e2b_closed_form(child, rew, p, G, alpha)
        w = 1 + alpha * _e2b_kappa(G, cf["J"]) * cf["H"]
        assert w.min() > 0.0                                   # alpha > alpha_crit  =>  all weights positive
        assert np.abs(cf["FP"] - w[:, None] * cf["gradJ"]).max() < 1e-14     # F = D grad J, D = diag(w(h))
        gg = float((cf["gradJ"] ** 2).sum())
        ip = float((cf["FP"] * cf["gradJ"]).sum())
        assert ip >= w.min() * gg * (1 - 1e-12)
        if gg > 0:
            cosang = ip / math.sqrt(gg * float((cf["FP"] ** 2).sum()))
            assert cosang >= 2 * math.sqrt(w.min() * w.max()) / (w.min() + w.max()) - 1e-12


def test_e2b_b3_sharp_threshold_and_descent_example():
    # sup of kappa_G(J) H = (2 - 2^(2-G)) ln K, attained at J = 1/2 with a uniform policy
    for G in (2, 3, 4, 8):
        for K in (2, 3):
            acrit = -1.0 / ((2 - 2.0 ** (2 - G)) * math.log(K))
            r = np.array([1.0, 0.0] + [0.5] * (K - 2))        # uniform policy: J = 1/2, H = ln K, gradJ != 0
            p = np.full(K, 1.0 / K)
            J = float(p @ r)
            assert abs(J - 0.5) < 1e-15
            gradJ = p * (r - J)
            for alpha, sgn in ((acrit * 1.001, -1), (acrit * 0.999, +1)):
                w = 1 + alpha * _e2b_kappa(G, J) * math.log(K)
                assert sgn * w > 0 and sgn * float((w * gradJ) @ gradJ) > 0
            # at alpha = alpha_crit this point is a zero of F that is not stationary for J
            assert abs(1 + acrit * _e2b_kappa(G, J) * math.log(K)) < 1e-15 and np.abs(gradJ).max() > 0.1
    # explicit descent example: K=2, r=(1,0), G=2, alpha=-2, p=1/2
    w = 1 + (-2.0) * _e2b_kappa(2, 0.5) * _e2b_LN2
    assert abs(w - (1 - 2 * _e2b_LN2)) < 1e-15 and abs(w / 16 - (-0.0241433975697)) < 1e-12
    # exact enumeration of the same instance (root bandit, deterministic rewards)
    child, rew = [[-1, -1]], [[[(0.0, 1.0)], [(1.0, 1.0)]]]
    bf = _e2b_brute_force_field(child, rew, np.array([[0.5, 0.5]]), 2, -2.0, "P")
    assert abs(bf[0, 1] - (1 - 2 * _e2b_LN2) / 4) < 1e-15
    # spurious attracting zero p_- : H(p_-) = 1/2, 50 digits
    mp.mp.dps = 50
    pm = mp.findroot(lambda x: -x * mp.log(x) - (1 - x) * mp.log(1 - x) - mp.mpf(1) / 2, mp.mpf("0.2"))
    assert abs(pm - mp.mpf("0.1997099025539771945859331889655490605298")) < mp.mpf(10) ** (-38)
    mp.mp.dps = 15
    pmf = float(pm)
    wf = lambda x: 1 - 2 * _e2b_Hb(x)
    assert wf(pmf - 1e-3) > 0 > wf(pmf + 1e-3)        # theta' = w p (1-p): attracting at p_-
    assert wf(1 - pmf - 1e-3) < 0 < wf(1 - pmf + 1e-3)   # repelling at p_+ = 1 - p_-
    sol = solve_ivp(lambda t, y: [wf(_e2b_sig(y[0])) * _e2b_sig(y[0]) * (1 - _e2b_sig(y[0]))], [0, 400], [0.0],
                    rtol=1e-10, atol=1e-12)
    assert abs(_e2b_sig(sol.y[0, -1]) - pmf) < 1e-6      # from p=1/2 the flow DEcreases J to p_- ~ 0.1997


def test_e2b_b3_bandit_time_change_and_rate():
    # (i) one-step bandit: F_alpha = w grad J  =>  identical orbit, clock tau' = w
    r = np.array([0.9, 0.5, 0.2])
    G, alpha = 4, 1.5

    def parts(th):
        p = np.exp(th - th.max())
        p /= p.sum()
        J = float(p @ r)
        H = float(-(p * np.log(p)).sum())
        return p * (r - J), 1 + alpha * _e2b_kappa(G, J) * H

    th0 = np.array([-1.0, 0.3, 1.2])
    solA = solve_ivp(lambda t, y: parts(y)[1] * parts(y)[0], [0, 40], th0, rtol=1e-11, atol=1e-13, dense_output=True)
    # gradient flow in its own clock tau, carrying t(tau) with dt/dtau = 1/w
    solG = solve_ivp(lambda tau, y: np.append(parts(y[:3])[0], 1.0 / parts(y[:3])[1]), [0, 60], np.append(th0, 0.0),
                     rtol=1e-11, atol=1e-13, dense_output=True)
    worst = 0.0
    for tau in (1.0, 10.0, 30.0, 55.0):
        y = solG.sol(tau)
        assert y[3] < 40 and y[3] < tau                 # alpha > 0: the modulated flow is ahead in time
        worst = max(worst, float(np.abs(solA.sol(y[3]) - y[:3]).max()))
    assert worst < 1e-8
    # (ii) rate near the deterministic optimum, K=2, r=(1,0): u = 1/(1-p),
    #      u(t) = t + alpha*kappa*(ln^2 t / 2 + ln t) - 2 ln t + C + o(1), kappa* = kappa_G(1) = 1
    for G, alpha in ((2, 2.0), (4, 2.0), (4, 0.0)):
        rhs = lambda t, y: [(1 + alpha * _e2b_kappa(G, _e2b_sig(y[0])) * _e2b_Hb(_e2b_sig(y[0]))) * _e2b_sig(y[0]) * (1 - _e2b_sig(y[0]))]
        sol = solve_ivp(rhs, [0, 1e6], [0.0], rtol=1e-10, atol=1e-12, method="LSODA", dense_output=True)
        d = []
        for T in (1e5, 1e6):
            u = 1 + math.exp(sol.sol(T)[0])
            d.append(u - (T + alpha * (0.5 * math.log(T) ** 2 + math.log(T)) - 2 * math.log(T)))
            assert abs(u / T - 1) < 2e-3                 # same leading rate 1/t for every alpha
        assert abs(d[1] - d[0]) < 0.05                   # remainder converges to a constant
        if alpha > 0:                                    # ... and the ln^2 term is really there
            assert alpha * 0.5 * (math.log(1e6) ** 2 - math.log(1e5) ** 2) > 25


# =========================================================================================
# B4: function approximation
# =========================================================================================
def _e2b_b4_tree_example1(theta):
    """root (parameter-free, P = (3/4, 1/4)) -> h1: P(z=1)=sigma(theta+ln 9), reward 1 on z=1;
                                               h2: P(z=1)=sigma(theta),      reward 1 on z=0."""
    child = [[1, 2], [-1, -1], [-1, -1]]
    rew = [[None, None], [[(0.0, 1.0)], [(1.0, 1.0)]], [[(1.0, 1.0)], [(0.0, 1.0)]]]
    logits = np.array([[math.log(3.0), 0.0], [0.0, theta + math.log(9.0)], [0.0, theta]])
    return child, rew, _e2b_softmax(logits)


def _e2b_b4_scalar_example1(theta, alpha, G=2):
    p1, p2 = _e2b_sig(theta + math.log(9.0)), _e2b_sig(theta)
    J = 0.75 * p1 + 0.25 * (1 - p2)
    k = _e2b_kappa(G, J)
    a1, a2 = 0.75 * p1 * (1 - p1), -0.25 * p2 * (1 - p2)
    return (1 + alpha * k * _e2b_Hb(p1)) * a1 + (1 + alpha * k * _e2b_Hb(p2)) * a2, a1 + a2, J


def test_e2b_b4_function_approximation_counterexamples():
    # ---- Example 1 at theta = 0, G = 2 (kappa = 1): gradJ = 1/200, F = [2 + alpha(2ln2 + 27ln5 - (243/5)ln3)]/400
    child, rew, p = _e2b_b4_tree_example1(0.0)
    c_exact = 2 * _e2b_LN2 + 27 * math.log(5) - 243 / 5 * math.log(3)
    for alpha in (0.0, 0.2, 0.5, 2.0):
        bf = _e2b_brute_force_field(child, rew, p, 2, alpha, "P")
        F_theta = bf[1, 1] + bf[2, 1]                         # chain rule: d logits / d theta
        assert abs(F_theta - (2 + alpha * c_exact) / 400) < 1e-14
        assert abs(F_theta - _e2b_b4_scalar_example1(0.0, alpha)[0]) < 1e-14
    gradJ = _e2b_b4_scalar_example1(0.0, 0.0)[0]
    assert abs(gradJ - 1 / 200) < 1e-15
    F_half = (2 + 0.5 * c_exact) / 400
    assert F_half < -5.6e-3 and F_half * gradJ < 0            # <F_alpha, grad J> < 0 at alpha = 1/2 > 0
    astar = -2 / c_exact
    assert abs(astar - 0.233878759544) < 1e-11
    # zero of F that is not stationary for J: (theta, alpha) = (0, alpha*)
    assert abs(_e2b_b4_scalar_example1(0.0, astar)[0]) < 1e-15 and gradJ > 4.9e-3
    # alpha = 1/2: attracting zero theta* of F with gradJ(theta*) != 0 and J(theta*) < max J
    ts = brentq(lambda t: _e2b_b4_scalar_example1(t, 0.5)[0], -1.0, 0.0, xtol=1e-15)
    tJ = brentq(lambda t: _e2b_b4_scalar_example1(t, 0.0)[0], -1.0, 1.0, xtol=1e-15)
    assert abs(ts - (-0.077620116925)) < 1e-9 and abs(tJ - 0.098154940771) < 1e-9
    assert _e2b_b4_scalar_example1(ts + 1e-4, 0.5)[0] < 0 < _e2b_b4_scalar_example1(ts - 1e-4, 0.5)[0]
    assert abs(_e2b_b4_scalar_example1(ts, 0.5)[1] - 9.378654e-3) < 1e-8
    assert _e2b_b4_scalar_example1(tJ, 0.0)[2] - _e2b_b4_scalar_example1(ts, 0.5)[2] > 7.9e-4
    # ---- Example 2: every step (root included) depends on theta, logit_h = -theta + c_h
    child = [[1, 2], [-1, -1], [-1, -1]]
    rew = [[None, None], [[(1.0, 1.0)], [(0.0, 1.0)]], [[(0.0, 1.0)], [(1.0, 1.0)]]]
    logits = np.array([[0.0, math.log(1 / 3)], [0.0, math.log(4.0)], [0.0, 0.0]])    # P(1|.) = 1/4, 4/5, 1/2
    p = _e2b_softmax(logits)
    c2 = -367 / 1000 * _e2b_LN2 + 27 / 640 * math.log(3) + 3 / 25 * math.log(5)
    for alpha in (0.0, 1.0):
        bf = _e2b_brute_force_field(child, rew, p, 2, alpha, "P")
        F_theta = -(bf[0, 1] + bf[1, 1] + bf[2, 1])
        assert abs(F_theta - (1 / 800 + alpha * c2)) < 1e-14
    # ascent fails for alpha > alpha*_2 = 1 / (800 (367/1000 ln2 - 27/640 ln3 - 3/25 ln5)) = 0.0838658...
    astar2 = 1 / (800 * (367 / 1000 * _e2b_LN2 - 27 / 640 * math.log(3) - 3 / 25 * math.log(5)))
    assert 1 / 800 + c2 < -0.0136 and abs(astar2 - 0.08386582) < 1e-7 and abs(1 / 800 + astar2 * c2) < 1e-17


def test_e2b_b4_conflict_ratio_sufficient_condition():
    """<F, gradJ> >= w_min |gradJ|^2 - (w_max - w_min) N,  N = sum_h max(0, -<a_h, gradJ>), a_h = pi(h) g_h.
    Hence ascent whenever alpha*kappa*(Hmax - Hmin)*chi < 1 + alpha*kappa*Hmin, chi = N / |gradJ|^2."""
    rng = np.random.default_rng(77)
    tight = 0
    for _ in range(3000):
        nh, d = int(rng.integers(2, 6)), int(rng.integers(1, 4))
        a = rng.normal(size=(nh, d))
        Hh = rng.uniform(0, math.log(3), size=nh)
        ak = float(rng.uniform(0, 4))                          # alpha * kappa >= 0
        w = 1 + ak * Hh
        gJ = a.sum(axis=0)
        F = (w[:, None] * a).sum(axis=0)
        proj = a @ gJ
        N = float(np.maximum(0.0, -proj).sum())
        gg = float(gJ @ gJ)
        lower = w.min() * gg - (w.max() - w.min()) * N
        assert float(F @ gJ) >= lower - 1e-10 * (1 + abs(lower))
        chi = N / gg
        if ak * (Hh.max() - Hh.min()) * chi < 1 + ak * Hh.min():
            assert float(F @ gJ) > 0
            tight += 1
        # norm-coherence corollary: chi <= (1 - rho) / (2 rho), rho = |sum a_h| / sum |a_h|
        rho = math.sqrt(gg) / float(np.linalg.norm(a, axis=1).sum())
        assert chi <= (1 - rho) / (2 * rho) + 1e-9
    assert tight > 500
    # tightness on Example 1 (two histories): equality at alpha = alpha*
    a1, a2, H1, H2 = 27 / 400, -25 / 400, _e2b_Hb(0.9), _e2b_LN2
    chi = (-a2 * (a1 + a2)) / (a1 + a2) ** 2
    assert abs(chi - 12.5) < 1e-12
    astar = 2 / (243 / 5 * math.log(3) - 2 * _e2b_LN2 - 27 * math.log(5))
    assert abs(astar * (H2 - H1) * chi - (1 + astar * H1)) < 1e-12


# =========================================================================================
# B5: variant S (surprisal)
# =========================================================================================
def _e2b_gS(theta, alpha, G, r1, r0):
    """Bracket of the K=2 one-step variant-S field: F^S = p(1-p) * gS,
       gS = Delta (1 + alpha kappa_G(J) X(p)) - alpha Cbar_G(J) theta,  X(p) = -(1-p) ln p - p ln(1-p)."""
    p = _e2b_sig(theta)
    D = r1 - r0
    J = r0 + D * p
    X = (1 - p) * _e2b_softplus(-theta) + p * _e2b_softplus(theta)
    return D * (1 + alpha * _e2b_kappa(G, J) * X) - alpha * _e2b_cbar(G, J) * theta


def test_e2b_b5_variant_s_k2_fixed_points():
    # closed form vs exhaustive enumeration (Bernoulli bandit)
    for (G, r1, r0, th, alpha) in ((2, 0.75, 0.25, 0.4, 1.3), (3, 0.875, 0.75, -1.1, 0.8), (4, 0.25, 0.125, 2.0, -0.6)):
        child, rew = [[-1, -1]], [[[(1.0, r0), (0.0, 1 - r0)], [(1.0, r1), (0.0, 1 - r1)]]]
        p = _e2b_sig(th)
        bf = _e2b_brute_force_field(child, rew, np.array([[1 - p, p]]), G, alpha, "S")
        assert abs(bf[0, 1] - p * (1 - p) * _e2b_gS(th, alpha, G, r1, r0)) < 1e-13
    # G = 2: F^S = (1 + alpha X(p)) grad J; min X = X(1/2) = ln 2;
    #        interior zeros iff -1/ln2 <= alpha < 0 (X(p*) = -1/alpha); global descent for alpha < -1/ln2
    X = lambda x: -(1 - x) * math.log(x) - x * math.log1p(-x)
    xs = np.linspace(1e-6, 1 - 1e-6, 20001)
    Xv = -(1 - xs) * np.log(xs) - xs * np.log1p(-xs)
    assert abs(Xv.min() - _e2b_LN2) < 1e-12 and abs(xs[Xv.argmin()] - 0.5) < 1e-4
    ps = brentq(lambda x: 1 - X(x), 1e-12, 0.5, xtol=1e-15)           # alpha = -1
    assert abs(ps - 0.282747110707) < 1e-10
    assert all(_e2b_gS(t, -1.5, 2, 0.8, 0.3) < 0 for t in np.linspace(-30, 30, 601))     # alpha < -1/ln2
    assert all(_e2b_gS(t, 0.7, 2, 0.8, 0.3) > 0 for t in np.linspace(-30, 30, 601))      # alpha > 0, G = 2
    # deterministic rewards r = (1, 0): no interior zero for any alpha > 0, any G
    for G in (2, 3, 16):
        assert all(_e2b_gS(t, 1.0, G, 1.0, 0.0) > 0 for t in np.linspace(-30, 30, 601))
    # G >= 3, alpha > 0, both arms "good": attracting interior fixed point (policy never becomes deterministic)
    G, r1, r0, alpha = 16, 0.9, 0.8, 1.0
    C0_corner = _e2b_cbar(G, r1) - (r1 - r0) * _e2b_kappa(G, r1)       # = E[sign A | worse arm] at p -> 1
    assert C0_corner > 0.43
    ts = brentq(lambda t: _e2b_gS(t, alpha, G, r1, r0), 0.0, 20.0, xtol=1e-14)
    pst = _e2b_sig(ts)
    assert abs(pst - 0.59476666) < 1e-7
    assert _e2b_gS(ts - 1e-3, alpha, G, r1, r0) > 0 > _e2b_gS(ts + 1e-3, alpha, G, r1, r0)
    # fixed-point form: r_a - alpha C_a ln p_a = lambda for both arms; all C_a of one sign (alpha > 0)
    J = r0 + (r1 - r0) * pst
    C1 = -(1 - (1 - J) ** (G - 1)) + _e2b_kappa(G, J) * r1
    C0 = -(1 - (1 - J) ** (G - 1)) + _e2b_kappa(G, J) * r0
    lam1, lam0 = r1 - alpha * C1 * math.log(pst), r0 - alpha * C0 * math.log(1 - pst)
    assert abs(lam1 - lam0) < 1e-10 and C1 > 0 and C0 > 0 and lam1 > r1
    # inverse closed form alpha(p*) = Delta / (Cbar theta - Delta kappa X)
    Xs = X(pst)
    assert abs((r1 - r0) / (_e2b_cbar(G, J) * ts - (r1 - r0) * _e2b_kappa(G, J) * Xs) - alpha) < 1e-9
    # small-alpha Boltzmann law 1 - p* ~ exp(-Delta / (alpha C0_corner))
    t_small = brentq(lambda t: _e2b_gS(t, 0.05, G, r1, r0), 0.0, 60.0, xtol=1e-14)
    assert abs(math.log(1 - _e2b_sig(t_small)) / (-(r1 - r0) / (0.05 * C0_corner)) - 1) < 0.1
    # mirrored "both arms bad" instance: repelling interior zero, the WORSE arm's corner attracts
    tu = brentq(lambda t: _e2b_gS(t, 1.0, 16, 0.2, 0.1), -20.0, 0.0, xtol=1e-14)
    assert abs(_e2b_sig(tu) - (1 - 0.59476666)) < 1e-7
    assert _e2b_gS(tu - 1e-3, 1.0, 16, 0.2, 0.1) < 0 < _e2b_gS(tu + 1e-3, 1.0, 16, 0.2, 0.1)
    assert _e2b_gS(-25.0, 1.0, 16, 0.2, 0.1) < 0
    # no zero when r0 < 1/2 < r1 (G = 16)
    assert all(_e2b_gS(t, 1.0, 16, 0.7, 0.3) > 0 for t in np.linspace(-40, 40, 801))


def test_e2b_b5_variant_s_conservativeness():
    al = sp.Symbol("alpha")
    th = sp.symbols("theta1:4", real=True)
    rr = [sp.Rational(9, 10), sp.Rational(1, 4), sp.Rational(3, 5)]
    Z = sum(sp.exp(t) for t in th)
    pp = [sp.exp(t) / Z for t in th]
    J = sum(a * b for a, b in zip(pp, rr))
    FS = lambda Cz: [sp.diff(J, t) + al * sum(sp.diff(pp[z], t) * (-sp.log(pp[z])) * Cz[z] for z in range(3)) for t in th]
    mp.mp.dps = 45
    tol = mp.mpf(10) ** (-38)
    pt = (mp.mpf(7) / 10, mp.mpf(3) / 10, -mp.mpf(7) / 10, mp.mpf(1) / 5)
    pairs = ((0, 1), (0, 2), (1, 2))
    # (i) constant baseline b in (0,1): C_z = 2 r_z - 1; exact potential J + alpha sum_z C_z (p_z - p_z ln p_z)
    Cc = [2 * r - 1 for r in rr]
    pot = J + al * sum(Cc[z] * (pp[z] - pp[z] * sp.log(pp[z])) for z in range(3))
    resid = [sp.diff(pot, th[k]) - f for k, f in enumerate(FS(Cc))]
    assert max(abs(v) for v in sp.lambdify((al,) + th, resid, "mpmath")(*pt)) < tol
    # (ii) LOO baseline (G=4): NOT closed for K=3;
    #      d omega = alpha dJ ^ [c0'(J) dH + kappa'(J) d sum_z r_z eta(p_z)],  eta(p) = -p ln p
    G, y = 4, sp.Symbol("y")
    c0, kp = -(1 - (1 - y) ** (G - 1)), _e2b_kappa(G, y)
    F = FS([(c0 + kp * r).subs(y, J) for r in rr])
    H = -sum(a * sp.log(a) for a in pp)
    M = sum(r * (-a * sp.log(a)) for a, r in zip(pp, rr))
    beta = [sp.diff(c0, y).subs(y, J) * sp.diff(H, t) + sp.diff(kp, y).subs(y, J) * sp.diff(M, t) for t in th]
    dJ = [sp.diff(J, t) for t in th]
    curl = [sp.diff(F[j], th[i]) - sp.diff(F[i], th[j]) for i, j in pairs]            # (d omega)_{ij}
    form = [al * (dJ[i] * beta[j] - dJ[j] * beta[i]) for i, j in pairs]
    cv = sp.lambdify((al,) + th, curl, "mpmath")(*pt)
    fv = sp.lambdify((al,) + th, form, "mpmath")(*pt)
    assert max(abs(x - y_) for x, y_ in zip(cv, fv)) < tol
    assert sum(abs(x) > mp.mpf(10) ** (-4) for x in cv) >= 2
    mp.mp.dps = 15
    # (iv) G = 2 one-step identity (any K): F^S - F^P = alpha grad[J + Cov_p(ell, r)]  (same curl, exact difference)
    rng = np.random.default_rng(8)
    for K in (2, 3, 4):
        rv = rng.integers(1, 8, size=K) / 8.0
        th0 = rng.normal(size=K)
        child, rew = [[-1] * K], [[[(1.0, float(x)), (0.0, 1 - float(x))] for x in rv]]

        def psi(t):
            pv = _e2b_softmax(t[None, :])[0]
            Jv = float(pv @ rv)
            return Jv + float((pv * (-np.log(pv)) * (rv - Jv)).sum())

        cf = _e2b_closed_form(child, rew, _e2b_softmax(th0[None, :]), 2, 1.0)
        diff = (cf["FS"] - cf["FP"])[0]
        fd = np.array([(psi(th0 + 1e-5 * np.eye(K)[k]) - psi(th0 - 1e-5 * np.eye(K)[k])) / 2e-5 for k in range(K)])
        assert np.abs(diff - fd).max() < 1e-9
    # (iii) K = 2, G = 2 potential: J + alpha*Delta*Xi(p), Xi(p) = 3p/2 + [(1-p^2) ln(1-p) - p(2-p) ln p]/2
    p = sp.Symbol("p", positive=True)
    Xi = sp.Rational(3, 2) * p + ((1 - p ** 2) * sp.log(1 - p) - p * (2 - p) * sp.log(p)) / 2
    assert sp.simplify(sp.diff(Xi, p) - (-(1 - p) * sp.log(p) - p * sp.log(1 - p))) == 0


def test_e2b_b5_variant_s_g2_ascent_only_for_k2():
    """G = 2 one-step tabular: <F^S, grad J> = |v|^2 + alpha q(v), v_a = p_a (r_a - J),
       q(v) = sum v_a^2 ell_a - (sum ell_a v_a)(sum p_a v_a).
       K = 2: q = X(p) |v|^2 >= ln2 |v|^2 (ascent for all alpha >= 0).
       K = 3: q is unbounded below: p = (eps, (1-eps)/10, 9(1-eps)/10), r = (1, 0, r3), v prop. to (1, -4, 3)."""
    # K = 2 identity
    for pv in (0.03, 0.5, 0.91):
        p = np.array([pv, 1 - pv])
        ell = -np.log(p)
        v = np.array([1.0, -1.0])
        q = float((v * v * ell).sum() - (ell @ v) * (p @ v))
        X = -(1 - pv) * math.log(pv) - pv * math.log1p(-pv)
        assert abs(q - 2 * X) < 1e-12 and X >= _e2b_LN2 - 1e-15
    mp.mp.dps = 60
    # alpha = 1: <F^S, grad J>/|grad J|^2 = 1 + q/26, q ~ 25.2 ln10 + 2.1 ln(10/9) - 1.3 ln(1/eps);
    # q < 0 once ln(1/eps) > 44.8 and the ratio is negative once ln(1/eps) > 64.8
    for k, q_negative, expect_negative in ((20, False, False), (60, True, False), (80, True, True)):
        eps = mp.e ** (-k)
        p = [eps, (1 - eps) / 10, 9 * (1 - eps) / 10]
        ell = [-mp.log(x) for x in p]
        # rewards realising v prop. to (1, -4, 3): r_a = (x_a - x_min)/(x_max - x_min), x = v/p
        x = [1 / p[0], -4 / p[1], 3 / p[2]]
        r = [(xi - x[1]) / (x[0] - x[1]) for xi in x]
        assert r[0] == 1 and r[1] == 0 and 0 < r[2] < 50 * eps
        J = sum(pi * ri for pi, ri in zip(p, r))
        v = [pi * (ri - J) for pi, ri in zip(p, r)]                      # grad J in logit coordinates
        assert abs(v[1] / v[0] + 4) < mp.mpf(10) ** (-50) and abs(v[2] / v[0] - 3) < mp.mpf(10) ** (-50)
        # variant-S field for G = 2: C_z = r_z - J  (c0 = -J, kappa = 1)
        alpha = mp.mpf(1)
        eff = [ri + alpha * li * (ri - J) for ri, li in zip(r, ell)]
        mean_eff = sum(pi * ei for pi, ei in zip(p, eff))
        F = [pi * (ei - mean_eff) for pi, ei in zip(p, eff)]
        ratio = sum(fi * vi for fi, vi in zip(F, v)) / sum(vi * vi for vi in v)
        # closed form of q for this family
        q = (-mp.mpf(13) / 10 * (1 - eps) * ell[0] + (mp.mpf(252) / 10 - mp.mpf(52) / 10 * eps) * ell[1]
             + (mp.mpf(21) / 10 + mp.mpf(39) / 10 * eps) * ell[2])
        assert abs(ratio - (1 + alpha * q / 26)) < mp.mpf(10) ** (-40)
        assert (q < 0) == q_negative and (ratio < 0) == expect_negative
        assert abs(q - (mp.mpf(252) / 10 * mp.log(10) + mp.mpf(21) / 10 * mp.log(mp.mpf(10) / 9) - mp.mpf(13) / 10 * k)) < mp.mpf(10) ** (-6)
    mp.mp.dps = 15


# =========================================================================================
# B6: multi-context difficulty weighting
# =========================================================================================
def test_e2b_b6_multicontext_difficulty_weighting():
    for G in (2, 3, 4, 8, 16):
        xs = np.linspace(0, 1, 2001)
        k = _e2b_kappa(G, xs)
        assert abs(k[0] - 1) < 1e-15 and abs(k[-1] - 1) < 1e-15          # kappa does NOT vanish at {0,1}
        assert abs(k.max() - (2 - 2.0 ** (2 - G))) < 1e-12 and abs(xs[k.argmax()] - 0.5) < 1e-3 or G == 2
        assert k.min() >= 1 - 1e-15
        # excess weight m(p) = kappa - 1 = P(the other G-1 rewards are not unanimous) vanishes at {0,1}
        # P(sign(A) != 0) = 1 - p^G - (1-p)^G
        for pq in (0.1, 0.5, 0.83):
            assert abs(pq * (1 - pq ** (G - 1)) + (1 - pq) * (1 - (1 - pq) ** (G - 1)) - (1 - pq ** G - (1 - pq) ** G)) < 1e-15
    # two one-step contexts (weights 3/4, 1/4) sharing theta: per-context kappa_G(J_q), by enumeration
    G, alpha = 4, 0.15
    ctxs = [(0.75, math.log(9.0), [0.0, 1.0]), (0.25, 0.0, [1.0, 0.0])]       # (weight, logit offset, rewards of z=0,1)
    F_enum, F_formula, gJ = 0.0, 0.0, 0.0
    for wq, cq, rq in ctxs:
        pq = _e2b_sig(cq)
        child, rew = [[-1, -1]], [[[(rq[0], 1.0)], [(rq[1], 1.0)]]]
        bf = _e2b_brute_force_field(child, rew, np.array([[1 - pq, pq]]), G, alpha, "P")
        F_enum += wq * bf[0, 1]
        Jq = (1 - pq) * rq[0] + pq * rq[1]
        gq = pq * (1 - pq) * (rq[1] - rq[0])
        F_formula += wq * (1 + alpha * _e2b_kappa(G, Jq) * _e2b_Hb(pq)) * gq
        gJ += wq * gq
    assert abs(F_enum - F_formula) < 1e-14
    astar_ctx = 2 / (25 * _e2b_kappa(G, 0.5) * _e2b_LN2 - 27 * _e2b_kappa(G, 0.9) * _e2b_Hb(0.9))
    astar_pool = 2 / (_e2b_kappa(G, 0.8) * (25 * _e2b_LN2 - 27 * _e2b_Hb(0.9)))
    assert abs(astar_ctx - 0.104286) < 1e-6 and abs(astar_pool - 0.158026) < 1e-6
    assert gJ > 0 and F_enum < 0 and astar_ctx < alpha < astar_pool       # the hard context's larger kappa flips the sign


# =========================================================================================
# Corollary PUB: the published shaping  A + min(alpha * H_detached, |A| / kappa_clip)
# =========================================================================================
def test_e2b_pub_unclipped_entropy_bonus_has_zero_expected_effect():
    """Without the clip the bonus alpha*H(z_<t) is a history-only baseline: the expected field is exactly grad J."""
    rng = np.random.default_rng(404)
    worst = 0.0
    for kind in ("binary_det", "bernoulli", "dyadic"):
        for K, G in ((2, 2), (3, 3), (2, 4)):
            child, rew = _e2b_random_tree(rng, K, 3, kind, p_stop=0.25)
            p = _e2b_softmax(rng.normal(size=(len(child), K)) * 1.2)
            if len(_e2b_outcomes(child, rew, p)) ** G > 4e5:
                continue
            pi, Q, V = _e2b_node_quantities(child, rew, p)
            gradJ = pi[:, None] * p * (Q - V[:, None])
            F, U, C = _e2b_brute_force_published(child, rew, p, G, 3.7, None)
            worst = max(worst, float(np.abs(F - gradJ).max()), float(np.abs(U).max()), float(np.abs(C).max()))
    assert worst < 1e-13, worst


def test_e2b_pub_clipped_field_exact_enumeration():
    rng = np.random.default_rng(405)
    worst_gen, worst_bin, ncase = 0.0, 0.0, 0
    for kind in ("binary_det", "bernoulli", "dyadic"):
        for K, G in ((2, 2), (3, 2), (2, 3), (3, 3), (2, 4)):
            for alpha in (0.05, 0.6, 30.0):                       # clip binds rarely / sometimes / always
                child, rew = _e2b_random_tree(rng, K, 3, kind, p_stop=0.3)
                p = _e2b_softmax(rng.normal(size=(len(child), K)) * 1.2)
                if len(_e2b_outcomes(child, rew, p)) ** G > 2e5:
                    continue
                kclip = float(rng.uniform(1.1, 4.0))
                F, U, C = _e2b_brute_force_published(child, rew, p, G, alpha, kclip)
                cf = _e2b_published_closed_form(child, rew, p, G, alpha, kclip)
                worst_gen = max(worst_gen, float(np.abs(F - cf).max()))
                if kind != "dyadic":                              # binary: F = sum_h pi(h) (1 + D(alpha H(h); J)) g_h
                    pi, Q, V = _e2b_node_quantities(child, rew, p)
                    H = -(p * np.log(p)).sum(axis=1)
                    w = np.array([1 + _e2b_pub_D(alpha * H[h], V[0], G, kclip) for h in range(len(child))])
                    Fb = (pi * w)[:, None] * p * (Q - V[:, None])
                    worst_bin = max(worst_bin, float(np.abs(F - Fb).max()))
                    assert w.min() > 1 - 1 / kclip - 1e-12 and w.max() < 1 + 1 / kclip + 1e-12
                ncase += 1
    assert ncase >= 30 and worst_gen < 1e-12 and worst_bin < 1e-12, (ncase, worst_gen, worst_bin)
    # constant baseline b in (0,1), binary R, alpha*H <= min(b, 1-b)/kclip: the clip never binds -> exactly grad J
    child, rew = _e2b_random_tree(rng, 3, 3, "bernoulli", p_stop=0.2)
    p = _e2b_softmax(rng.normal(size=(len(child), 3)))
    pi, Q, V = _e2b_node_quantities(child, rew, p)
    gradJ = pi[:, None] * p * (Q - V[:, None])
    F, U, C = _e2b_brute_force_published(child, rew, p, 3, 0.3 / (2.0 * math.log(3)), 2.0, baseline=0.3)
    assert np.abs(F - gradJ).max() < 1e-13 and np.abs(C).max() == 0.0
    # ... and a larger alpha with the same constant baseline does change the field
    F2, _, _ = _e2b_brute_force_published(child, rew, p, 3, 5.0, 2.0, baseline=0.3)
    assert np.abs(F2 - gradJ).max() > 1e-3
    assert np.abs(F2 - _e2b_published_closed_form(child, rew, p, 3, 5.0, 2.0, baseline=0.3)).max() < 1e-13


def test_e2b_pub_effect_is_the_clip_deficit_not_the_clip_branch():
    """LOO baseline, small alpha (alpha*H <= 1/((G-1) kclip)): the clip binds exactly on unanimous groups, where the
    shaped advantage A(1 + sign(A)/kclip) is 0.  The clipped-branch samples contribute NOTHING; the whole deviation
    from grad J is carried by the un-clipped samples:  F - grad J = alpha * delta_G(J) * sum_h pi(h) H(h) g_h,
    delta_G(J) = (1-J)^(G-1) - J^(G-1)."""
    rng = np.random.default_rng(406)
    for K, G in ((2, 2), (3, 3), (2, 4)):
        child, rew = _e2b_random_tree(rng, K, 3, "bernoulli", p_stop=0.3)
        p = _e2b_softmax(rng.normal(size=(len(child), K)))
        if len(_e2b_outcomes(child, rew, p)) ** G > 4e5:
            continue
        kclip = 2.0
        alpha = 0.9 / ((G - 1) * kclip * math.log(K))
        pi, Q, V = _e2b_node_quantities(child, rew, p)
        H = -(p * np.log(p)).sum(axis=1)
        gradJ = pi[:, None] * p * (Q - V[:, None])
        F, U, C = _e2b_brute_force_published(child, rew, p, G, alpha, kclip)
        J = V[0]
        delta = (1 - J) ** (G - 1) - J ** (G - 1)
        expect = alpha * delta * (pi * H)[:, None] * p * (Q - V[:, None])
        assert np.abs(C).max() == 0.0                                   # clip branch: shaped advantage is exactly 0
        assert np.abs(U - expect).max() < 1e-14 and np.abs(F - gradJ - expect).max() < 1e-14
        assert np.abs(U).max() > 1e-5                                   # ... and the un-clipped branch is not zero-mean
        for h in range(len(child)):
            assert abs(_e2b_pub_D(alpha * H[h], J, G, kclip) - alpha * H[h] * delta) < 1e-15


def test_e2b_pub_exact_rational_bandit_and_regimes():
    from fractions import Fraction as Fr
    # exact enumeration, K=2 Bernoulli bandit, G=3, kclip=2: |A|/kclip in {0, 1/4, 1/2}
    p, r1, r0, kc, G = Fr(3, 10), Fr(7, 8), Fr(1, 4), Fr(2), 3
    outs = [(p * r1, 1, 1 - p), (p * (1 - r1), 0, 1 - p), ((1 - p) * r0, 1, -p), ((1 - p) * (1 - r0), 0, -p)]
    J, D_ = p * r1 + (1 - p) * r0, r1 - r0
    for a in (Fr(1, 10), Fr(1, 4), Fr(3, 10), Fr(1, 2), Fr(2)):       # a stands for alpha * H
        E = Fr(0)
        for tup in itertools.product(range(4), repeat=G):
            w = Fr(1)
            for i in tup:
                w *= outs[i][0]
            Rs = [outs[i][1] for i in tup]
            for g in range(G):
                A = Fr((G - 1) * Rs[g] - (sum(Rs) - Rs[g]), G - 1)
                E += w * (A + min(a, abs(A) / kc)) * outs[tup[g]][2] / G
        Dv = _e2b_pub_D(a, J, G, kc)
        assert isinstance(Dv, Fr) and E == (1 + Dv) * p * (1 - p) * D_
        if a <= Fr(1, 4):
            assert Dv == a * ((1 - J) ** 2 - J ** 2)                  # small-alpha regime: a * delta_G(J)
        if a >= Fr(1, 2):
            assert Dv == (1 - 2 * J) / kc                             # fully clipped regime
    # properties of D: antisymmetry in J <-> 1-J, sign = sign(1-2J), |D| <= min(a, 1/kclip), |D| non-decreasing in a
    for G in (2, 3, 4, 8, 16):
        for kc in (1.25, 2.0, 5.0):
            for J in (0.05, 0.3, 0.5, 0.8):
                prev = 0.0
                for a in np.linspace(0.0, 1.2 / kc, 25):
                    d = _e2b_pub_D(a, J, G, kc)
                    assert abs(d + _e2b_pub_D(a, 1 - J, G, kc)) < 1e-15
                    assert d * (1 - 2 * J) >= -1e-16 and abs(d) <= min(a, 1 / kc) + 1e-15
                    assert abs(d) >= prev - 1e-15
                    prev = abs(d)
                assert abs(_e2b_pub_D(5.0, J, G, kc) - (1 - 2 * J) / kc) < 1e-15
            # G = 2:  D = (1 - 2J) min(a, 1/kclip)
            assert G != 2 or abs(_e2b_pub_D(0.3 / kc, 0.2, 2, kc) - 0.6 * 0.3 / kc) < 1e-15


def test_e2b_pub_fully_clipped_potential_lyapunov_and_shared_parameter_descent():
    rng = np.random.default_rng(407)
    # (i) fully clipped (alpha H(h) >= 1/kclip for all h): F = (1 + (1-2J)/kclip) grad J = grad[J + J(1-J)/kclip]
    child, rew = _e2b_random_tree(rng, 2, 3, "bernoulli", p_stop=0.2)
    n, kclip, G = len(child), 1.7, 3
    th0 = rng.normal(size=(n, 2)) * 0.7
    p = _e2b_softmax(th0)
    H = -(p * np.log(p)).sum(axis=1)
    alpha = 1.01 / (kclip * H.min())
    F, _, _ = _e2b_brute_force_published(child, rew, p, G, alpha, kclip)

    def pot(theta):
        Jv = _e2b_node_quantities(child, rew, _e2b_softmax(theta))[2][0]
        return Jv + Jv * (1 - Jv) / kclip

    fd = np.zeros((n, 2))
    for i in range(n):
        for k in range(2):
            e = np.zeros((n, 2))
            e[i, k] = 1e-5
            fd[i, k] = (pot(th0 + e) - pot(th0 - e)) / 2e-5
    assert np.abs(F - fd).max() < 1e-9
    # (ii) tabular: weights in [1 - 1/kclip, 1 + 1/kclip] for every alpha >= 0 -> ascent, cos >= sqrt(1 - kclip^-2)
    for alpha in (0.01, 0.5, 3.0, 100.0):
        F, _, _ = _e2b_brute_force_published(child, rew, p, G, alpha, kclip)
        pi, Q, V = _e2b_node_quantities(child, rew, p)
        gJ = pi[:, None] * p * (Q - V[:, None])
        ip, gg, ff = float((F * gJ).sum()), float((gJ * gJ).sum()), float((F * F).sum())
        assert ip >= (1 - 1 / kclip) * gg * (1 - 1e-12)
        assert ip / math.sqrt(gg * ff) >= math.sqrt(1 - kclip ** -2) - 1e-12
    # (ii') not conservative in general: K=3 bandit, G=2, un-clipped at |A|=1 (alpha H <= 1/kclip):
    #       F = (1 + alpha (1-2J) H) grad J,  dF_i/dth_j - dF_j/dth_i = alpha (1-2J) (d_j H d_i J - d_i H d_j J)
    r3, al3, kc3 = np.array([0.9, 0.25, 0.6]), 0.3, 2.0

    def bandit_parts(th):
        pv = np.exp(th - th.max())
        pv /= pv.sum()
        Jv = float(pv @ r3)
        Hv = float(-(pv * np.log(pv)).sum())
        return pv, Jv, Hv, pv * (r3 - Jv), -pv * (np.log(pv) + Hv)

    def bandit_field(th):
        pv, Jv, Hv, dJ, dH = bandit_parts(th)
        return (1 + _e2b_pub_D(al3 * Hv, Jv, 2, kc3)) * dJ

    th3 = np.array([0.3, -0.7, 0.2])
    pv, Jv, Hv, dJ, dH = bandit_parts(th3)
    assert al3 * math.log(3) <= 1 / kc3
    child3, rew3 = [[-1, -1, -1]], [[[(1.0, float(x)), (0.0, 1 - float(x))] for x in r3]]
    Fbf, _, _ = _e2b_brute_force_published(child3, rew3, pv[None, :], 2, al3, kc3)
    assert np.abs(Fbf[0] - bandit_field(th3)).max() < 1e-14
    Jac = np.zeros((3, 3))
    for j in range(3):
        e = np.zeros(3)
        e[j] = 1e-5
        Jac[:, j] = (bandit_field(th3 + e) - bandit_field(th3 - e)) / 2e-5
    asym_formula = al3 * (1 - 2 * Jv) * (np.outer(dJ, dH) - np.outer(dH, dJ))
    assert np.abs((Jac - Jac.T) - asym_formula).max() < 1e-9 and np.abs(asym_formula).max() > 1e-4
    # (iii) shared parameter (mirror of Example B4-1: rewards flipped, J = 1/5), G = 2, kclip = 2:
    #       grad J = -1/200,  F = [-2 + (3/5) alpha (25 ln2 - 27 H(9/10))]/400  while alpha ln2 <= 1/kclip
    child = [[1, 2], [-1, -1], [-1, -1]]
    rew = [[None, None], [[(1.0, 1.0)], [(0.0, 1.0)]], [[(0.0, 1.0)], [(1.0, 1.0)]]]
    p = _e2b_softmax(np.array([[math.log(3.0), 0.0], [0.0, math.log(9.0)], [0.0, 0.0]]))
    cst = 25 * _e2b_LN2 - 27 * _e2b_Hb(0.9)
    for alpha in (0.0, 0.3, 0.5, 0.7):
        F, _, _ = _e2b_brute_force_published(child, rew, p, 2, alpha, 2.0)
        F_theta = F[1, 1] + F[2, 1]
        assert abs(F_theta - (-2 + 0.6 * alpha * cst) / 400) < 1e-14
    gradJ = -1 / 200
    F_half = (-2 + 0.6 * 0.5 * cst) / 400
    assert F_half > 1.4e-3 and F_half * gradJ < 0                       # published variant: <F, grad J> < 0
    assert abs(2 / (0.6 * cst) - 0.389798) < 1e-6                       # descent for 0.389798 < alpha < 1.044368
    hi = 5.5 / (27 * 0.6 * _e2b_Hb(0.9))                                # h2 clipped (D=0.3), h1 not yet
    assert abs(hi - 1.044368) < 1e-6
    for alpha, descent in ((0.38, False), (0.40, True), (1.0, True), (1.04, True), (1.05, False), (10.0, False)):
        F, _, _ = _e2b_brute_force_published(child, rew, p, 2, alpha, 2.0)
        assert ((F[1, 1] + F[2, 1]) * gradJ < 0) == descent
    # sufficient condition from Thm B4 with m = 1 - 1/kclip, M = 1 + 1/kclip: chi < (kclip - 1)/2
    for _ in range(2000):
        nh, d = int(rng.integers(2, 6)), int(rng.integers(1, 4))
        a = rng.normal(size=(nh, d))
        kc = float(rng.uniform(1.05, 6.0))
        w = rng.uniform(1 - 1 / kc, 1 + 1 / kc, size=nh)
        gJ = a.sum(axis=0)
        chi = float(np.maximum(0.0, -(a @ gJ)).sum()) / float(gJ @ gJ)
        if chi < (kc - 1) / 2:
            assert float((w[:, None] * a).sum(axis=0) @ gJ) > 0


# =========================================================================================
# floating point + complexity
# =========================================================================================
def test_e2b_float_sign_hazard_and_entropy_rounding():
    # (i) sign(A_g) on unanimous groups: reciprocal-multiply LOO mean is wrong in binary64 for G-1 = 49
    n = 49
    R = np.ones(n + 1)
    b_recip = (R.sum() - R[0]) * (1.0 / n)
    assert b_recip != 1.0 and np.sign(R[0] - b_recip) == 1.0             # spurious +1 (true sign is 0)
    assert np.sign(R[0] - (R.sum() - R[0]) / n) == 0.0                   # division is exact here
    assert np.sign((n + 1) * R[0] - R.sum()) == 0.0                      # integer form sign(G R_g - S): exact
    r = 0.1
    assert np.sign(r - (r + r + r) / 3) == -1.0                          # real-valued tie: wrong sign
    # integer form is exact in (1,8,7) for binary rewards while G <= 256
    for G in (4, 8, 16, 128, 256):
        for ones in (0, 1, G // 2, G - 1, G):
            S = float(_e2b_rn187(float(ones)))
            for Rg in (0.0, 1.0):
                if (Rg == 1.0 and ones == 0) or (Rg == 0.0 and ones == G):
                    continue
                d = float(_e2b_rn187(float(_e2b_rn187(G * Rg)) - S))
                true = (G * Rg > ones) - (G * Rg < ones)
                assert np.sign(d) == true
    # (ii) entropy from logits as a sum of non-negative terms.  With d_hat_k = fl(x_max - x_k) = d_k (1 + delta_k):
    #      mixed bound    H_hat = H(d_hat) (1 + theta),  |theta| <= gamma_{2K+2}
    #      forward bound  |H_hat - H(d)| <= [(1 + gamma_{2K+2}) e^{2 Lambda u} (1 + u) - 1] H(d),  Lambda = max_k d_k
    #      and H_hat >= 0 always.   (1,8,7): 8 significant bits, round-to-nearest => u = 2^-8.
    rng = np.random.default_rng(3)
    mp.mp.dps = 40
    for u, rnd in ((2.0 ** -8, _e2b_rn187), (2.0 ** -53, lambda v: v)):
        worst_mixed, worst_fwd = 0.0, 0.0
        for K in (2, 3, 8, 16):
            gam = (2 * K + 2) * u / (1 - (2 * K + 2) * u)
            for scale in (0.5, 2.0, 6.0, 12.0):
                for _ in range(40):
                    x = _e2b_rn187(rng.normal(size=K) * scale)             # logits stored in (1,8,7)
                    Hq, dhat = _e2b_entropy_from_logits(x, rnd)
                    assert Hq >= 0.0
                    H_mixed = _e2b_entropy_ref(dhat)                       # exact entropy of the rounded gaps
                    dtrue = np.delete(x.max() - x, int(np.argmax(x)))       # exact in binary64 for these inputs
                    H_true = _e2b_entropy_ref(dtrue)
                    Lam = float(dtrue.max())
                    if H_mixed > 0:
                        worst_mixed = max(worst_mixed, float(abs(Hq - H_mixed) / H_mixed) / gam)
                    if H_true > 0:
                        fwd = (1 + gam) * math.exp(2 * Lam * u) * (1 + u) - 1
                        worst_fwd = max(worst_fwd, float(abs(Hq - H_true) / H_true) / fwd)
        assert worst_mixed <= 1.0, (u, worst_mixed)
        assert worst_fwd <= 1.0, (u, worst_fwd)
    mp.mp.dps = 15
    # consequence: for alpha >= 0 the rounded weight w_hat = 1 + alpha kappa H_hat >= 1 (ascent survives rounding)


def test_e2b_complexity_model_and_n1024_guard():
    Lbar, K = 32, 256
    rows = {}
    for N in (1024, 2048, 4096, 8192, 16384, 32768):
        c = _e2b_complexity(N, Lbar, K)
        rows[N] = c
        fP = c["extra_flops_P"] / c["base_flops"]
        fS = c["extra_flops_S"] / c["base_flops"]
        assert abs(fP - (2 * K + 3 + 2 / Lbar) / (6 * K + 2)) < 1e-15       # N-independent fraction
        assert fP < 0.335 and fS < 0.0014
        assert c["extra_bytes_P"] == N * Lbar * 8 + N and c["extra_wire_scalars"] == 0
    assert rows[1024]["base_flops"] == 1024 * 32 * 1538 == 50397184
    assert rows[1024]["extra_flops_P"] == 1024 * 32 * 515 + 2048 == 16877568
    assert rows[1024]["extra_flops_S"] == 1024 * 32 * 2 + 2048 == 67584
    assert rows[1024]["extra_bytes_P"] == 263168
    # guard, any K >= 2 and Lbar >= 1 at N = 1024: variant P <= 9/14 of the logit-level score work,
    # and < (1 + 5/(2K)) / (2d) of the full score computation once the K x d logit matmul
    # (forward + backward, 4Kd flops per step) is counted
    for K2 in (2, 3, 16, 256, 50257):
        for L2 in (1, 4, 64):
            c = _e2b_complexity(1024, L2, K2)
            assert c["extra_flops_P"] / c["base_flops"] <= 9 / 14 + 1e-15
            for d in (16, 64, 1024):
                assert c["extra_flops_P"] / (c["base_flops"] + 1024 * L2 * 4 * K2 * d) < (1 + 5 / (2 * K2)) / (2 * d)


# ====================================================================================================
# PART [e2fp]  (merged from scratch/coord-3/fp/test_fp_e2.py)
# ====================================================================================================
"""Floating-point bounds for E2: P4 (subtree (count,sum) accumulation, LOO-sibling means), P5 (distinct-set
Rao-Blackwell weights), P6 (entropy from logits).  Self-contained; every asserted bound is derived in FP_E2.md.
"""
import itertools
import os
import sys
from fractions import Fraction as Fr
from math import ceil, factorial, log2

import mpmath as mp
import numpy as np
from hypothesis import given, settings, strategies as st

_d = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(_d, "verify", "float_formats.py")):
    _d = os.path.dirname(_d)
sys.path.insert(0, os.path.join(_d, "verify"))
from float_formats import rn_1_8_7  # noqa: E402


class _E2fpFmt:
    """b64 / b32 : IEEE.  f7 : every op is rn_1_8_7(binary32 op) on F_7 operands (u = 2^-8).
    cf = accuracy of exp/log/log1p in units of u (f7: exhaustively verified 1; b32: 4 and b64: 2, sampled below)."""

    def __init__(self, name):
        self.name = name
        self.u, self.dt, self.cf = {"b64": (2.0 ** -53, np.float64, 2), "b32": (2.0 ** -24, np.float32, 4),
                                    "f7": (2.0 ** -8, np.float32, 1)}[name]

    def R(self, x):
        return rn_1_8_7(np.asarray(x, dtype=np.float32)) if self.name == "f7" else np.asarray(x, dtype=self.dt)

    def add(self, a, b):
        return self.R(self.R(a) + self.R(b))

    def sub(self, a, b):
        return self.R(self.R(a) - self.R(b))

    def mul(self, a, b):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            return self.R(self.R(a) * self.R(b))

    def div(self, a, b):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
            return self.R(self.R(a) / self.R(b))

    def exp(self, a):
        with np.errstate(over="ignore", under="ignore"):
            return self.R(np.exp(self.R(a)))

    def log(self, a):
        with np.errstate(divide="ignore"):
            return self.R(np.log(self.R(a)))

    def log1p(self, a):
        return self.R(np.log1p(self.R(a)))

    def gamma(self, n):
        return n * self.u / (1 - n * self.u) if n * self.u < 1 else float("inf")

    def rsum(self, x):
        acc = self.R(x[:, 0]).copy()
        for k in range(1, x.shape[1]):
            acc = self.add(acc, x[:, k])
        return acc

    def psum(self, x):
        x = self.R(x)
        while x.shape[1] > 1:
            n = x.shape[1]
            h = n // 2
            s = self.add(x[:, 0:2 * h:2], x[:, 1:2 * h:2])
            x = np.concatenate([s, x[:, 2 * h:]], axis=1) if n % 2 else s
        return x[:, 0]


_E2FP_FMTS = {k: _E2fpFmt(k) for k in ("b64", "b32", "f7")}


# ================================================================================================ P4
def _e2fp_rand_tree(n, shape, rng):
    if n == 1:
        return None
    if shape == "caterpillar":
        return [_e2fp_rand_tree(n - 1, shape, rng), None]
    if shape == "balanced":
        return [_e2fp_rand_tree(n // 2, shape, rng), _e2fp_rand_tree(n - n // 2, shape, rng)]
    if shape == "star":
        return [None] * n
    m = int(rng.integers(2, min(4, n) + 1))
    cuts = np.sort(rng.choice(np.arange(1, n), size=m - 1, replace=False))
    return [_e2fp_rand_tree(int(q), shape, rng) for q in np.diff(np.concatenate([[0], cuts, [n]]))]


def _e2fp_accumulate(fmt, tree, leaves, pos, rec, nodes):
    """post-order (count, sum); h = number of additions the worst leaf of the subtree has passed through."""
    if tree is None:
        v = leaves[pos[0]]
        pos[0] += 1
        nd = {"N": fmt.dt(1), "S": v, "Nx": 1, "Sx": Fr(float(v)), "h": 0}
        nodes.append(nd)
        return nd
    kids = [_e2fp_accumulate(fmt, c, leaves, pos, rec, nodes) for c in tree]
    m = len(kids)
    N, S = kids[0]["N"], kids[0]["S"]
    for c in kids[1:]:
        N, S = fmt.add(N, c["N"]), fmt.add(S, c["S"])
    a = [m - 1, m - 1] + [m - i for i in range(2, m)]
    nd = {"N": N, "S": S, "Nx": sum(c["Nx"] for c in kids), "Sx": sum(c["Sx"] for c in kids),
          "h": max(c["h"] + ai for c, ai in zip(kids, a))}
    nodes.append(nd)
    pre, suf = [None] * (m + 1), [None] * (m + 2)
    for i in range(m):
        pre[i + 1] = kids[i]["S"] if pre[i] is None else fmt.add(pre[i], kids[i]["S"])
    for i in range(m - 1, -1, -1):
        suf[i] = kids[i]["S"] if suf[i + 1] is None else fmt.add(suf[i + 1], kids[i]["S"])
    for j, c in enumerate(kids):
        den = fmt.sub(N, c["N"])
        num_re = suf[1] if j == 0 else (pre[m - 1] if j == m - 1 else fmt.add(pre[j], suf[j + 1]))
        rec.append({"v_sub": fmt.div(fmt.sub(S, c["S"]), den), "v_re": fmt.div(num_re, den),
                    "vx": (nd["Sx"] - c["Sx"]) / (nd["Nx"] - c["Nx"]), "denx": nd["Nx"] - c["Nx"],
                    "den_ok": Fr(float(den)) == nd["Nx"] - c["Nx"], "hp": nd["h"], "hj": c["h"], "aj": a[j],
                    "sj": c["Sx"], "m": m, "hsib": max(k["h"] for i, k in enumerate(kids) if i != j)})
    return nd


def _e2fp_check_tree(fmt, tree, leaves):
    rec, nodes = [], []
    _e2fp_accumulate(fmt, tree, leaves, [0], rec, nodes)
    u = fmt.u
    worst_sub = 0.0
    for nd in nodes:
        assert Fr(float(nd["N"])) == nd["Nx"]                               # counts exact (n <= 2^p)
        g = fmt.gamma(nd["h"])
        if np.isfinite(g):
            assert abs(Fr(float(nd["S"])) - nd["Sx"]) <= g * float(nd["Sx"])   # |S^ - S| <= gamma_h S
    for r in rec:
        assert r["den_ok"]
        vx = float(r["vx"])
        e_sub = float(abs(Fr(float(r["v_sub"])) - r["vx"]))
        e_re = float(abs(Fr(float(r["v_re"])) - r["vx"]))
        b_sub = fmt.gamma(r["hp"] + 2) * vx + (1 + u) ** 2 * (1 + fmt.gamma(r["hj"])) * fmt.gamma(r["aj"]) * float(r["sj"] / r["denx"])
        b_re = fmt.gamma(r["hsib"] + max(r["m"] - 2, 0) + 1) * vx
        if np.isfinite(b_sub):
            assert e_sub <= b_sub
        if np.isfinite(b_re):
            assert e_re <= b_re
        if vx > 0:
            worst_sub = max(worst_sub, e_sub / vx)
    return rec, nodes, worst_sub


def test_e2fp_p4_counts_exact_up_to_2_pow_p():
    f7, b32 = _E2FP_FMTS["f7"], _E2FP_FMTS["b32"]
    c = np.float32(0)
    first_bad = None
    for i in range(1, 300):
        c = f7.add(c, np.float32(1))
        if float(c) != i and first_bad is None:
            first_bad = i
    assert first_bad == 257                                                 # (1,8,7): exact for n <= 2^8 = 256
    assert float(f7.add(np.float32(128), np.float32(129))) == 256.0         # any tree with 257 leaves is wrong at the root
    assert float(b32.add(np.float32(2 ** 24), np.float32(1))) == 2.0 ** 24 and float(np.float32(2 ** 24 - 1) + np.float32(1)) == 2.0 ** 24
    assert np.float64(2.0 ** 53) + 1.0 == 2.0 ** 53 and np.float64(2.0 ** 53 - 1) + 1.0 == 2.0 ** 53


def test_e2fp_p4_tree_sums_and_loo_sibling_bounds():
    rng = np.random.default_rng(4)
    worst = {}
    for name, fmt in _E2FP_FMTS.items():
        for shape in ("random", "balanced", "caterpillar", "star"):
            for n in (7, 64, 200) if name == "f7" else (7, 64, 256):
                tree = _e2fp_rand_tree(n, shape, rng)
                lv = fmt.R(rng.uniform(0, 1, n)).astype(fmt.dt)
                _, _, w = _e2fp_check_tree(fmt, tree, lv)
                worst[(name, shape)] = max(worst.get((name, shape), 0.0), w)
                # binary rewards: all sums are integers <= n <= 2^p -> exact; subtraction == recomputation bitwise
                lb = fmt.R((rng.uniform(size=n) < 0.4).astype(float)).astype(fmt.dt)
                rec, nodes, _ = _e2fp_check_tree(fmt, tree, lb)
                assert all(Fr(float(nd["S"])) == nd["Sx"] for nd in nodes)
                assert all(float(r["v_sub"]) == float(r["v_re"]) for r in rec)
    # cancellation is real: on caterpillars the subtraction form loses (almost) all relative accuracy
    assert worst[("f7", "caterpillar")] > 0.5 and worst[("b32", "caterpillar")] > 1e3 * 2.0 ** -24


def test_e2fp_p4_loo_sibling_failing_input():
    f7, b32 = _E2FP_FMTS["f7"], _E2FP_FMTS["b32"]
    Sc, Rs = np.float32(200.0), f7.R(np.float32(0.3))                         # child with sum 200, one sibling leaf 0.3
    Sp = f7.add(Sc, Rs)
    assert float(Sp) == 200.0 and float(f7.sub(Sp, Sc)) == 0.0                # LOO-sibling mean 0 instead of 0.30078125
    Sc, Rs = np.float32(20000.25), np.float32(0.3)
    err = abs(float(b32.sub(b32.add(Sc, Rs), Sc)) - float(Rs))
    assert 5e-4 < err <= b32.gamma(1) * (1 + b32.u) * float(Sc) + b32.gamma(1) * float(Rs)    # ~ u S_child


@settings(max_examples=80, deadline=None, derandomize=True)
@given(st.integers(min_value=2, max_value=40), st.sampled_from(["random", "balanced", "caterpillar", "star"]),
       st.sampled_from(["f7", "b32", "b64"]), st.integers(min_value=0, max_value=10 ** 6))
def test_e2fp_p4_tree_bounds_hypothesis(n, shape, name, seed):
    rng = np.random.default_rng(seed)
    fmt = _E2FP_FMTS[name]
    lv = rng.uniform(0, 1, n) * 10.0 ** rng.integers(-6, 1, n)
    _e2fp_check_tree(fmt, _e2fp_rand_tree(n, shape, rng), fmt.R(lv).astype(fmt.dt))


# ================================================================================================ P5
def _e2fp_rb_bruteforce(p, G):
    """E[n_i | distinct set] / G by multinomial enumeration, exact rationals."""
    k = len(p)
    pf = [Fr(float(x)) for x in p]
    s = max(pf)
    pf = [x / s for x in pf]
    Z, num = Fr(0), [Fr(0)] * k
    for cuts in itertools.combinations(range(1, G), k - 1):
        comp = [b - a for a, b in zip((0,) + cuts, cuts + (G,))]
        term = Fr(1)
        for pj, nj in zip(pf, comp):
            term *= pj ** nj / factorial(nj)
        Z += term
        for i in range(k):
            num[i] += comp[i] * term
    return [x / (G * Z) for x in num]


def _e2fp_rb_exact(p, G):
    """same, via exact rational truncated series products (phi-factorised)."""
    k, m = len(p), G - len(p)
    pf = [Fr(float(x)) for x in p]
    s = max(pf)
    pf = [x / s for x in pf]

    def mul(A, B):
        return [sum(A[n] * B[d - n] for n in range(d + 1)) for d in range(m + 1)]
    phi = [[q ** n / factorial(n + 1) for n in range(m + 1)] for q in pf]
    ex = [[q ** n / factorial(n) for n in range(m + 1)] for q in pf]
    Z = [Fr(1)] + [Fr(0)] * m
    for c in phi:
        Z = mul(Z, c)
    w = []
    for i in range(k):
        N = ex[i]
        for j in range(k):
            if j != i:
                N = mul(N, phi[j])
        w.append(N[m] / (G * Z[m]))
    return w


def _e2fp_rb_claim_mp(p, G):
    """literal formula of the claim at 60 digits: p_i [x^{G-1}] e^{p_i x} prod_{j!=i}(e^{p_j x}-1) / (G [x^G] prod_j (e^{p_j x}-1))."""
    mp.mp.dps = 60
    pm = [mp.mpf(float(x)) for x in p]

    def mul(A, B):
        return [mp.fsum(A[n] * B[d - n] for n in range(d + 1)) for d in range(G + 1)]
    em1 = [[mp.mpf(0)] + [q ** n / mp.factorial(n) for n in range(1, G + 1)] for q in pm]
    Z = [mp.mpf(1)] + [mp.mpf(0)] * G
    for c in em1:
        Z = mul(Z, c)
    w = []
    for i in range(len(p)):
        N = [pm[i] ** n / mp.factorial(n) for n in range(G + 1)]
        for j in range(len(p)):
            if j != i:
                N = mul(N, em1[j])
        w.append(pm[i] * N[G - 1] / (G * Z[G]))
    return w


def _e2fp_conv(fmt, A, B, deg):
    out = []
    for d in range(deg + 1):
        acc = fmt.mul(A[0], B[d])
        for n in range(1, d + 1):
            acc = fmt.add(acc, fmt.mul(A[n], B[d - n]))
        out.append(acc)
    return out


def _e2fp_rb_phi(fmt, p, G):
    """Algorithm RBW of FP_E2.md: power-of-two prescale, phi(y) = (e^y-1)/y series, prefix/suffix products."""
    k = len(p)
    m = G - k
    if m == 0:
        return [float(fmt.div(fmt.dt(1), fmt.dt(G)))] * k
    _, ex = np.frexp(np.float64(max(p)))
    q = [fmt.R(np.ldexp(np.float64(x), -int(ex))) for x in p]
    phi, eps = [], []
    for qj in q:
        c, e = [fmt.dt(1)], [fmt.dt(1)]
        for n in range(1, m + 1):
            c.append(fmt.div(fmt.mul(c[-1], qj), fmt.dt(n + 1)))
            e.append(fmt.div(fmt.mul(e[-1], qj), fmt.dt(n)))
        phi.append(c)
        eps.append(e)
    pre, suf = [None] * (k + 1), [None] * (k + 2)
    for j in range(k):
        pre[j + 1] = phi[j] if pre[j] is None else _e2fp_conv(fmt, pre[j], phi[j], m)
    for j in range(k - 1, -1, -1):
        suf[j + 1] = phi[j] if suf[j + 2] is None else _e2fp_conv(fmt, suf[j + 2], phi[j], m)
    GZ = fmt.mul(fmt.dt(G), pre[k][m])
    w = []
    for i in range(k):
        A = eps[i] if pre[i] is None else _e2fp_conv(fmt, pre[i], eps[i], m)
        if suf[i + 2] is None:
            Ni = A[m]
        else:
            Ni = fmt.mul(A[0], suf[i + 2][m])
            for n in range(1, m + 1):
                Ni = fmt.add(Ni, fmt.mul(A[n], suf[i + 2][m - n]))
        w.append(float(fmt.div(Ni, GZ)))
    return w


def _e2fp_rb_naive(fmt, p, G, rescale):
    """literal claim formula in the working format (optionally with a common power-of-two rescaling)."""
    k = len(p)
    p = [fmt.dt(x) for x in p]
    if rescale:
        _, ex = np.frexp(np.float64(max(p)))
        p = [fmt.R(np.ldexp(np.float64(x), -int(ex))) for x in p]

    def ser(q, start):
        c = [fmt.dt(1)]
        for n in range(1, G + 1):
            c.append(fmt.div(fmt.mul(c[-1], q), fmt.dt(n)))
        if start:
            c[0] = fmt.dt(0)
        return c
    E1 = [ser(q, 1) for q in p]
    Z = E1[0]
    for j in range(1, k):
        Z = _e2fp_conv(fmt, Z, E1[j], G)
    w = []
    for i in range(k):
        N = ser(p[i], 0)
        for j in range(k):
            if j != i:
                N = _e2fp_conv(fmt, N, E1[j], G)
        w.append(float(fmt.div(fmt.mul(p[i], N[G - 1]), fmt.mul(fmt.dt(G), Z[G]))))
    return w


def _e2fp_rb_c(k, G):
    return 2 * (k + 1) * (G - k) + 2 * k


def _e2fp_check_rb(fmt, p, G):
    p = [float(fmt.R(x)) for x in p]
    wx = _e2fp_rb_exact(p, G)
    w = _e2fp_rb_phi(fmt, p, G)
    rel = max(float(abs(Fr(a) - b) / b) for a, b in zip(w, wx))
    assert rel <= fmt.gamma(_e2fp_rb_c(len(p), G)), (fmt.name, p, G, rel)
    return rel


def test_e2fp_p5_references_agree():
    for (k, G) in ((1, 5), (2, 4), (3, 7), (4, 9), (6, 8)):
        p = [10.0 ** (-8 * j / max(k - 1, 1)) for j in range(k)]
        a, b, c = _e2fp_rb_bruteforce(p, G), _e2fp_rb_exact(p, G), _e2fp_rb_claim_mp(p, G)
        assert a == b and sum(a) == 1                                       # exact identities
        assert max(abs(mp.mpf(x.numerator) / x.denominator - y) / y for x, y in zip(a, c)) < mp.mpf(10) ** -55


def test_e2fp_p5_phi_algorithm_bound_all_formats_extreme_ratios():
    rng = np.random.default_rng(8)
    worst = {}
    for name, fmt in _E2FP_FMTS.items():
        for (k, G) in ((1, 4), (2, 4), (4, 4), (3, 8), (8, 8), (5, 16), (8, 16), (2, 16)):
            pats = [rng.dirichlet(np.ones(k)),
                    np.array([10.0 ** (-8 * j / max(k - 1, 1)) for j in range(k)]),          # ratios up to 1e8
                    np.array([1.0] + [1e-8 * (1 + 0.1 * j) for j in range(k - 1)]),
                    rng.dirichlet(np.ones(k)) * 1e-30, rng.dirichlet(np.ones(k)) * 1e30]
            for p in pats:
                worst[name] = max(worst.get(name, 0.0), _e2fp_check_rb(fmt, p, G) / fmt.u)
    assert all(v < 12 for v in worst.values())                               # observed: a few u in every format
    # k = G (all distinct): weights are exactly fl(1/G)
    assert _e2fp_rb_phi(_E2FP_FMTS["f7"], [0.3, 0.2, 0.1, 0.05], 4) == [0.25] * 4


def test_e2fp_p5_common_rescaling_is_not_enough_failing_inputs():
    b32, f7, b64 = _E2FP_FMTS["b32"], _E2FP_FMTS["f7"], _E2FP_FMTS["b64"]
    p = [1.0] + [1e-8 * (1 + 0.1 * j) for j in range(6)]                      # k = 7, G = 8, ratio 1e8
    for fmt in (b32, f7):
        pp = [float(fmt.R(x)) for x in p]
        assert not np.all(np.isfinite(_e2fp_rb_naive(fmt, pp, 8, True)))     # prod p_j ~ 1e-48 underflows -> 0/0
        _e2fp_check_rb(fmt, p, 8)                                            # phi algorithm: within gamma bound
    # p ~ 1e-30 is inside the exponent range of (1,8,7)/binary32 (min normal 1.2e-38), but p^2 is not:
    p = [3e-30, 2e-30, 1e-30]
    assert float(rn_1_8_7(np.float32(1e-30))) > 0
    for fmt in (b32, f7):
        assert not np.all(np.isfinite(_e2fp_rb_naive(fmt, [float(fmt.R(x)) for x in p], 6, False)))
        assert np.all(np.isfinite(_e2fp_rb_naive(fmt, [float(fmt.R(x)) for x in p], 6, True)))
    # binary32, geometric ratios to 1e8, k = 8, G = 16: finite but garbage (subnormal precision loss) after rescaling
    p = [float(np.float32(10.0 ** (-8 * j / 7))) for j in range(8)]
    wx = _e2fp_rb_exact(p, 16)
    w = _e2fp_rb_naive(b32, p, 16, True)
    assert max(float(abs(Fr(a) - b) / b) for a, b in zip(w, wx)) > 1e3 * b32.u
    assert not np.all(np.isfinite(_e2fp_rb_naive(b64, [1e30 * x for x in (0.5, 0.3, 0.2)], 16, False)))   # overflow, binary64


def test_e2fp_p5_scale_invariance_and_conditioning():
    rng = np.random.default_rng(2)
    for name, fmt in _E2FP_FMTS.items():
        p = [float(fmt.R(x)) for x in rng.dirichlet(np.ones(5))]
        w0 = _e2fp_rb_phi(fmt, p, 9)
        for t in (-90, -17, 33, 80):                                         # exact power-of-two rescaling
            assert _e2fp_rb_phi(fmt, [x * 2.0 ** t for x in p], 9) == w0
    # data conditioning: relative perturbation e of each p_j changes w_i by at most ((1+e)/(1-e))^G - 1
    e = 2.0 ** -8
    for _ in range(40):
        G = int(rng.choice([4, 8, 16]))
        k = int(rng.integers(1, min(G, 6) + 1))
        p = rng.dirichlet(np.ones(k)) * 10.0 ** rng.uniform(-4, 0, k)
        w0, w1 = _e2fp_rb_exact(p, G), _e2fp_rb_exact(p * (1 + e * rng.choice([-1.0, 1.0], k)), G)
        assert max(float(abs(a - b) / a) for a, b in zip(w0, w1)) <= ((1 + e) / (1 - e)) ** G - 1


@settings(max_examples=80, deadline=None, derandomize=True)
@given(st.lists(st.floats(min_value=1e-8, max_value=1.0), min_size=1, max_size=6), st.integers(min_value=0, max_value=6),
       st.sampled_from(["f7", "b32", "b64"]))
def test_e2fp_p5_phi_bound_hypothesis(p, extra, name):
    _e2fp_check_rb(_E2FP_FMTS[name], p, len(p) + extra)


# ================================================================================================ P6
def _e2fp_entropy(fmt, z, pairwise):
    """H = log1p(r) + w/(1+r), r = sum_{i != argmax} e^{t_i}, w = sum e^{t_i}(-t_i), t_i = z_i - z_max."""
    Tn, K = z.shape
    i_star = np.argmax(z, axis=1)
    mask = np.ones_like(z, dtype=bool)
    mask[np.arange(Tn), i_star] = False
    t = fmt.sub(z[mask].reshape(Tn, K - 1), z[np.arange(Tn), i_star][:, None])
    e = fmt.exp(t)
    summ = fmt.psum if pairwise else fmt.rsum
    r, w = summ(e), summ(fmt.mul(e, -t))
    return fmt.add(fmt.log1p(r), fmt.div(w, fmt.add(fmt.dt(1), r))), t


def _e2fp_entropy_naive(fmt, z):
    t = fmt.sub(z, z.max(axis=1, keepdims=True))
    e = fmt.exp(t)
    s = fmt.rsum(e)
    return fmt.add(fmt.log(s), fmt.div(fmt.rsum(fmt.mul(e, -t)), s))


def _e2fp_entropy_ref64(t):
    t = np.sort(t.astype(np.float64), axis=1)
    e = np.exp(t)
    r = e.sum(axis=1)
    return np.log1p(r) + (-t * e).sum(axis=1) / (1 + r)


def _e2fp_entropy_ref_mp(trow):
    mp.mp.dps = 40
    tt = [mp.mpf(float(v)) for v in trow]
    e = [mp.exp(v) for v in tt]
    r = mp.fsum(e)
    return mp.log1p(r) + mp.fsum(-v * ev for v, ev in zip(tt, e)) / (1 + r)


def test_e2fp_p6_library_function_accuracy_model():
    # f7: exhaustive over all F_7 arguments -> exp, log1p within 1 u ; b32 sampled within 4 u ; b64 sampled within 2 u
    F7 = (np.arange(0x10000, dtype=np.uint32) << np.uint32(16)).view(np.float32)
    F7 = F7[np.isfinite(F7)]
    a = F7[np.abs(F7) <= 87.0]
    assert (np.abs(rn_1_8_7(np.exp(a)).astype(np.float64) - np.exp(a.astype(np.float64))) / np.exp(a.astype(np.float64))).max() <= 2.0 ** -8
    b = F7[F7 > 2.0 ** -120]
    assert (np.abs(rn_1_8_7(np.log1p(b)).astype(np.float64) - np.log1p(b.astype(np.float64))) / np.log1p(b.astype(np.float64))).max() <= 2.0 ** -8
    rng = np.random.default_rng(0)
    x = rng.uniform(-80, 80, 200_000).astype(np.float32)
    assert (np.abs(np.exp(x).astype(np.float64) - np.exp(x.astype(np.float64))) / np.exp(x.astype(np.float64))).max() <= 4 * 2.0 ** -24
    y = np.exp(rng.uniform(-80, 80, 200_000)).astype(np.float32)
    assert (np.abs(np.log1p(y).astype(np.float64) - np.log1p(y.astype(np.float64))) / np.log1p(y.astype(np.float64))).max() <= 4 * 2.0 ** -24
    mp.mp.dps = 40
    for v in rng.uniform(-80, 80, 300):
        assert abs(mp.mpf(float(np.exp(v))) - mp.exp(mp.mpf(float(v)))) / mp.exp(mp.mpf(float(v))) <= 2 * mp.mpf(2) ** -53
        yv = float(np.exp(v))
        assert abs(mp.mpf(float(np.log1p(yv))) - mp.log1p(mp.mpf(yv))) / mp.log1p(mp.mpf(yv)) <= 2 * mp.mpf(2) ** -53


def _e2fp_logits(kind, Tn, K, rng):
    if kind == "sigma=1":
        return rng.normal(0, 1, (Tn, K))
    if kind == "uniform[-40,40]":
        return rng.uniform(-40, 40, (Tn, K))
    if kind == "near-uniform":
        return rng.normal(0, 1e-2, (Tn, K)) + rng.uniform(-40, 40, (Tn, 1))
    z = rng.uniform(-40, -5, (Tn, K))                                         # near-deterministic
    z[np.arange(Tn), rng.integers(0, K, Tn)] = rng.uniform(20, 40, Tn)
    return z


def test_e2fp_p6_entropy_forward_bound():
    rng = np.random.default_rng(6)
    for name, fmt in _E2FP_FMTS.items():
        for K in (2, 16, 1024):
            Tn = 60 if K < 1024 else 6
            for kind in ("sigma=1", "uniform[-40,40]", "near-uniform", "near-deterministic"):
                z = fmt.R(_e2fp_logits(kind, Tn, K, rng)).astype(fmt.dt)
                for pw in (False, True):
                    L = ceil(log2(K - 1)) if K > 2 else 0
                    g = fmt.gamma(2 * L + 2 * fmt.cf + 4) if pw else fmt.gamma(2 * K + 2 * fmt.cf)
                    if not np.isfinite(g):
                        continue
                    H, t = _e2fp_entropy(fmt, z, pw)
                    if name == "b64":
                        idx = list(range(0, Tn, 12 if K < 1024 else 6))
                        ref = np.array([float(_e2fp_entropy_ref_mp(t[i])) for i in idx])
                        Hc = H[idx]
                    else:
                        ref, Hc = _e2fp_entropy_ref64(t), H.astype(np.float64)
                    assert np.all(np.abs(Hc - ref) <= g * ref), (name, K, kind, pw)
                # data stage: |H(t^) - H(t)| <= 2 u max|t| max(H)   (rounding of the differences z_i - z_max)
                if name != "b64":
                    _, t = _e2fp_entropy(fmt, z, True)
                    zz = z.astype(np.float64)
                    tex = np.sort(zz, axis=1)[:, :-1] - zz.max(axis=1, keepdims=True)
                    Hex, Hth = _e2fp_entropy_ref64(tex), _e2fp_entropy_ref64(t)
                    assert np.all(np.abs(Hth - Hex) <= 2 * fmt.u * np.abs(tex).max(axis=1) * np.maximum(Hex, Hth) * (1 + 1e-9) + 1e-300)


def test_e2fp_p6_failure_modes_of_naive_forms():
    f7, b64 = _E2FP_FMTS["f7"], _E2FP_FMTS["b64"]
    # near-deterministic: log(1 + r) with the 1 absorbed: 11 % error in (1,8,7), 2.4 % in binary64
    z = f7.R(np.array([[0.0, -8.0]])).astype(np.float32)
    ex = _e2fp_entropy_ref64(np.array([[-8.0]]))[0]
    assert abs(float(_e2fp_entropy_naive(f7, z)[0]) - ex) / ex > 0.1
    assert abs(float(_e2fp_entropy(f7, z, False)[0][0]) - ex) / ex <= f7.gamma(2 * 2 + 2)
    z = np.array([[0.0, -40.0]])
    ex = float(_e2fp_entropy_ref_mp([-40.0]))
    assert abs(float(_e2fp_entropy_naive(b64, z)[0]) - ex) / ex > 0.02
    assert abs(float(_e2fp_entropy(b64, z, False)[0][0]) - ex) / ex <= b64.gamma(8)
    # (1,8,7), K = 1024 uniform: recursive summation stagnates at 256 -> H = 5.56 instead of log 1024 = 6.93
    z = np.zeros((1, 1024), dtype=np.float32)
    assert abs(float(_e2fp_entropy(f7, z, False)[0][0]) - np.log(1024.0)) > 1.3
    assert abs(float(_e2fp_entropy(f7, z, True)[0][0]) - np.log(1024.0)) <= f7.gamma(26) * np.log(1024.0)


@settings(max_examples=150, deadline=None, derandomize=True)
@given(st.lists(st.floats(min_value=-40.0, max_value=40.0, width=32), min_size=2, max_size=20), st.sampled_from(["f7", "b32"]))
def test_e2fp_p6_entropy_bound_hypothesis(z, name):
    fmt = _E2FP_FMTS[name]
    zz = fmt.R(np.array([z])).astype(fmt.dt)
    K = zz.shape[1]
    H, t = _e2fp_entropy(fmt, zz, False)
    ref = _e2fp_entropy_ref64(t)[0]
    assert abs(float(H[0]) - ref) <= fmt.gamma(2 * K + 2 * fmt.cf) * ref


# ====================================================================================================
# PART [e2s]  (merged from scratch/coord-3/e2-summary/test_e2_summary.py)
# ====================================================================================================
"""E2 summary corollary S.5: the published clipped entropy bonus A + min(alpha*H, |A|/kappa_c)
(Cheng et al., arXiv 2506.14758) is a history-reweighted policy gradient with weights in
[1 - 1/kappa_c, 1 + 1/kappa_c]; unclipped it has exactly zero expected effect.
Exact enumeration of all G-tuples of a two-step tabular softmax model."""
import itertools
from math import comb

import numpy as np


def _e2s_model(seed):
    """Root: tokens {0,1}; token 0 stops. Node h1 (after token 1): tokens {0,1,2}, all stop.
    Returns trajectories as lists of (history, token), probabilities, scores, entropies."""
    rng = np.random.default_rng(seed)
    th_root, th_h1 = rng.normal(size=2), 1.3 * rng.normal(size=3)
    p_root = np.exp(th_root - th_root.max()); p_root /= p_root.sum()
    p_h1 = np.exp(th_h1 - th_h1.max()); p_h1 /= p_h1.sum()
    trajs = [[(0, 0)], [(0, 1), (1, 0)], [(0, 1), (1, 1)], [(0, 1), (1, 2)]]
    R = np.array([0.0, 1.0, 0.0, 1.0])
    probs = [p_root, p_h1]
    off = [0, 2]                                    # coordinate offsets of the two logit blocks
    H = [float(-(p * np.log(p)).sum()) for p in probs]
    prob = np.array([np.prod([probs[h][z] for h, z in tr]) for tr in trajs])
    step_scores = []
    for tr in trajs:
        ss = []
        for h, z in tr:
            s = np.zeros(5)
            s[off[h]:off[h] + len(probs[h])] = -probs[h]
            s[off[h] + z] += 1.0
            ss.append((h, s))
        step_scores.append(ss)
    # exact local fields grad_h (tabular): p(a|h) (Q(h,a) - V(h)) in the block of h
    Q_h1 = np.array([1.0, 0.0, 1.0]); V_h1 = float(p_h1 @ Q_h1)
    Q_root = np.array([0.0, V_h1]); J = float(p_root @ Q_root)
    g_root = np.zeros(5); g_root[0:2] = p_root * (Q_root - J)
    g_h1 = np.zeros(5); g_h1[2:5] = p_h1 * (Q_h1 - V_h1)
    pi = [1.0, float(p_root[1])]
    return dict(R=R, prob=prob, steps=step_scores, H=H, J=J, pi=pi, grad=[g_root, g_h1])


def _e2s_expect(m, G, shaped):
    """Exact E[(1/G) sum_g sum_t shaped(A_g, H(h_{g,t})) s_{g,t}] with the LOO-mean baseline."""
    out = np.zeros(5)
    n = len(m['R'])
    for tup in itertools.product(range(n), repeat=G):
        w = float(np.prod(m['prob'][list(tup)]))
        tot = m['R'][list(tup)].sum()
        for g in tup:
            A = m['R'][g] - (tot - m['R'][g]) / (G - 1)
            for h, s in m['steps'][g]:
                out += w * shaped(A, m['H'][h]) * s / G
    return out


def test_e2s_published_clipped_entropy_bonus():
    for seed, G, alpha, kc in [(0, 2, 0.8, 1.5), (1, 3, 0.5, 2.0), (2, 3, 2.5, 1.2), (3, 4, 1.0, 3.0)]:
        m = _e2s_model(seed)
        gradJ = m['pi'][0] * m['grad'][0] + m['pi'][1] * m['grad'][1]
        # (1) unclipped additive bonus alpha*H(h): exactly zero expected effect
        e_unc = _e2s_expect(m, G, lambda A, H: A + alpha * H)
        assert np.abs(e_unc - gradJ).max() < 1e-13
        # (2)-(3) clipped bonus: history-reweighted gradient with omega(h) = 1 + phi0bar - phi1bar
        e_clip = _e2s_expect(m, G, lambda A, H: A + min(alpha * H, abs(A) / kc))
        J = m['J']
        pb = [comb(G - 1, k) * J ** k * (1 - J) ** (G - 1 - k) for k in range(G)]   # law of b = k/(G-1)
        pred = np.zeros(5)
        omegas = []
        for h in (0, 1):
            phi = [sum(pk * max(alpha * m['H'][h] - abs(r - k / (G - 1)) / kc, 0.0) for k, pk in enumerate(pb))
                   for r in (0.0, 1.0)]
            om = 1.0 + phi[0] - phi[1]
            omegas.append(om)
            pred += m['pi'][h] * om * m['grad'][h]
        assert np.abs(e_clip - pred).max() < 1e-13
        assert all(1 - 1 / kc - 1e-15 <= om <= 1 + 1 / kc + 1e-15 for om in omegas)
        # the clip genuinely changes the expected update in these instances, and it stays an ascent direction (tabular)
        assert np.abs(e_clip - gradJ).max() > 1e-4
        assert e_clip @ gradJ >= (1 - 1 / kc) * (gradJ @ gradJ) - 1e-15


def test_e2s_clipped_bonus_constant_half_baseline_has_no_effect():
    """Constant baseline b = 1/2 and binary rewards: |A| = 1/2 for every sample, so phi_0 = phi_1
    and the published shaping leaves the expected update exactly equal to grad J."""
    m = _e2s_model(5)
    gradJ = m['pi'][0] * m['grad'][0] + m['pi'][1] * m['grad'][1]
    out = np.zeros(5)
    for g in range(len(m['R'])):
        A = m['R'][g] - 0.5
        for h, s in m['steps'][g]:
            out += m['prob'][g] * (A + min(1.7 * m['H'][h], abs(A) / 1.4)) * s
    assert np.abs(out - gradJ).max() < 1e-14
    assert np.linalg.norm(gradJ) > 1e-3


# ====================================================================================================
# PART [e2impl]  (merged from scratch/coord-3/wave3/impl-e1e2/test_impl_e2.py)
# ====================================================================================================
"""Gate-4 tests for impl/e2_prefix_tree_rb_entropy_field.py (THM-E2), importing the module directly.

(1) binary64 vs naive oracles (flat per-(sample, step) LOO-sibling TD, the verify file's dict radix trie and
two-pass, multinomial brute force in exact rationals, mpmath), (2) EXACT unbiasedness / bias laws by enumeration of
all G-multisets of tabular softmax sequence models (helpers copied from verify/test_thm_e2_*), incl. under (1,8,7),
(3) (1,8,7) parity with stated bounds, (4) ragged / degenerate inputs.  Target < 5 s.
"""
import itertools
import math
import pathlib
import sys
from fractions import Fraction as Fr

import mpmath as mp
import numpy as np
import pytest

for _p in pathlib.Path(__file__).resolve().parents:
    if (_p / "impl" / "e2_prefix_tree_rb_entropy_field.py").exists():
        sys.path.insert(0, str(_p / "impl"))
        break
import e1_unbiased_baselines_shrinkage_tilt as e1  # noqa: E402
import e2_prefix_tree_rb_entropy_field as e2  # noqa: E402

U7, U32 = 2.0 ** -8, 2.0 ** -24
R7 = e1.fmt_ops("f7")[0]


def gam(n, u=U7):
    return n * u / (1 - n * u) if n * u < 1 else np.inf


# ----------------------------------------------------------------- copied from verify (E2 Part A harness)
class Model:
    """Tabular softmax: tokens 0..K-1 plus stop (= K); a trajectory ends at stop or at length Lmax."""

    def __init__(self, K=2, Lmax=3, seed=0, scale=1.0, binary=False):
        rng = np.random.default_rng(seed)
        self.K, self.Lmax, A = K, Lmax, K + 1
        self.hists = [h for l in range(Lmax) for h in itertools.product(range(K), repeat=l)]
        self.hidx = {h: i for i, h in enumerate(self.hists)}
        H = self.H = len(self.hists)
        logits = rng.normal(size=(H, A)) * scale
        P = np.exp(logits - logits.max(1, keepdims=True))
        self.P = P / P.sum(1, keepdims=True)
        self.step_score = np.eye(H * A).reshape(H, A, H * A) - np.einsum("hz,hzp->hp", self.P,
                                                                          np.eye(H * A).reshape(H, A, H * A))[:, None]
        trajs = []
        for h in self.hists:
            trajs.append(h + (K,))
            if len(h) == Lmax - 1:
                trajs.extend(h + (z,) for z in range(K))
        self.trajs, T = trajs, len(trajs)
        self.T = T
        self.p, self.SS = np.ones(T), np.zeros((T, Lmax, H * A))
        self.pid = -np.ones((T, Lmax), int)
        for i, t in enumerate(trajs):
            for s in range(len(t)):
                h, z = self.hidx[t[:s]], t[s]
                self.pid[i, s] = h
                self.p[i] *= self.P[h, z]
                self.SS[i, s] = self.step_score[h, z]
        self.S = self.SS.sum(1)
        self.R = (rng.uniform(size=T) < 0.5).astype(float) if binary else rng.uniform(size=T)
        self.pi, num, den = np.zeros(H), np.zeros((H, A)), np.zeros((H, A))
        for i, t in enumerate(trajs):
            for s in range(len(t)):
                h, z = self.pid[i, s], t[s]
                self.pi[h] += self.p[i]
                num[h, z] += self.p[i] * self.R[i]
                den[h, z] += self.p[i]
        self.Q = num / np.where(den > 0, den, 1)
        self.local = np.einsum("hz,hzp,hz->hp", self.P, self.step_score, self.Q)
        self.gradJ = (self.p * self.R) @ self.S

    def field(self, w):
        return (self.pi * np.asarray(w, float)) @ self.local


def multisets(m, G):
    arr = np.array(list(itertools.combinations_with_replacement(range(m.T), G)), dtype=np.int64)
    run = np.ones(arr.shape, dtype=np.int64)
    for g in range(1, G):
        run[:, g] = np.where(arr[:, g] == arr[:, g - 1], run[:, g - 1] + 1, 1)
    return arr, math.factorial(G) / run.prod(1) * m.p[arr].prod(1)


def flat_model_i(seqs, rewards, G):
    """verify `_e2a_flat_model_i`: per-(sample, step) LOO-sibling TD, parent fallback (start 0), coef = (r - b)/G."""
    stat = {}
    for s, r in zip(seqs, rewards):
        for t in range(len(s)):
            c = stat.setdefault(tuple(s[:t]), [0, 0.0])
            c[0] += 1
            c[1] += r
    out = []
    for s, r in zip(seqs, rewards):
        row, b = [], 0.0
        for t in range(len(s)):
            n, sr = stat[tuple(s[:t])]
            if n >= 2:
                b = (sr - r) / (n - 1)
            row.append((r - b) / G)
        out.append(row)
    return out


def verify_radix_two_pass(seqs, rewards, G):
    """verify `_e2a_build_radix` + `_e2a_two_pass_model_i` (prefix-free inputs): parent array and coefficients."""
    root = {"ch": {}, "mult": 0, "R": 0.0}
    for s, r in zip(seqs, rewards):
        node = root
        for z in s:
            node = node["ch"].setdefault(z, {"ch": {}, "mult": 0, "R": 0.0})
        node["mult"] += 1
        node["R"] = r
    parent, cnt0, sum0 = [-1], [0], [0.0]

    def rec(node, pidx):
        for z in sorted(node["ch"]):
            child = node["ch"][z]
            while len(child["ch"]) == 1 and child["mult"] == 0:
                child = next(iter(child["ch"].values()))
            parent.append(pidx), cnt0.append(child["mult"]), sum0.append(child["mult"] * child["R"])
            rec(child, len(parent) - 1)
    rec(root, 0)
    parent, cnt, sm = np.array(parent), np.array(cnt0, float), np.array(sum0)
    for v in range(len(parent) - 1, 0, -1):
        cnt[parent[v]] += cnt[v]
        sm[parent[v]] += sm[v]
    coef = np.zeros(len(parent))
    for v in range(1, len(parent)):
        u = parent[v]
        coef[v] = (sm[v] * cnt[u] - cnt[v] * sm[u]) / ((cnt[u] - 1.0) * G)
    return parent, coef


def edge_estimator(m, row, tree, coef, tail):
    """sum_v coef[v] (s(first token) + tail[v] * sum of the other edge scores)."""
    est = np.zeros(m.SS.shape[2])
    for v in range(1, len(tree.parent)):
        t0, t1 = tree.depth[tree.parent[v]], tree.depth[v]
        g = tree.rep[v]
        assert tree.node_of[g, t0] == v and tree.node_of[g, t1 - 1] == v
        est += coef[v] * (m.SS[row[g], t0] + (m.SS[row[g], t0 + 1:t1].sum(0) if tail[v] else 0))
    return est


def tok_est(m, row, A):
    """(1/G) sum_{g,t} A[g,t] s_{g,t} (A padded to Lmax)."""
    A = np.pad(A, ((0, 0), (0, m.Lmax - A.shape[1])))
    return np.einsum("gt,gtp->p", A, m.SS[row]) / len(row)


def random_seqs(rng, G, T=6, V=3, ends=True):
    seqs = []
    for _ in range(G):
        base = seqs[int(rng.integers(len(seqs)))][:-1 if ends else None] if seqs and rng.random() < 0.5 else []
        s = list(base[:int(rng.integers(0, len(base) + 1))]) + list(rng.integers(0, V, int(rng.integers(0, T))))
        seqs.append(s + [V] if ends else s)
    return seqs


# ----------------------------------------------------------------- (1) oracles
def test_radix_tree_and_td_vs_flat_and_verify_two_pass():
    rng = np.random.default_rng(0)
    for trial in range(40):
        G = [1, 2, 3, 5, 9, 33][trial % 6] if trial < 39 else 1023
        prefix_free = trial % 2 == 0
        seqs = random_seqs(rng, G, ends=prefix_free)                    # odd trials: internal endings, empty seqs
        R = rng.random(G)
        tree = e2.build_radix(seqs)
        assert np.all(tree.parent[1:] < np.arange(1, len(tree.parent)))
        for g, s in enumerate(seqs):                                     # every edge carries one token string
            assert np.all((tree.node_of[g] >= 0) == (np.arange(tree.node_of.shape[1]) < len(s)))
            for t in range(len(s)):
                v = tree.node_of[g, t]
                assert tree.depth[tree.parent[v]] <= t < tree.depth[v]
        A = e2.token_advantages(tree, R)
        fl = flat_model_i(seqs, R, G)
        assert max([abs(A[g, t] / G - fl[g][t]) for g in range(G) for t in range(len(seqs[g]))] + [0]) < 1e-11
        coef, tail = e2.sibling_td(tree, R)
        for v in range(1, len(tree.parent)):
            t0, t1 = tree.depth[tree.parent[v]], tree.depth[v]
            through = tree.node_of[:, t0] == v
            assert abs(A[through, t0].sum() / G - coef[v]) < 1e-12
            for t in range(t0 + 1, t1):
                assert (np.all(np.abs(A[through, t] / G - coef[v]) < 1e-12) if tail[v]
                        else abs(A[through, t].sum()) < 1e-12)
        if prefix_free and G >= 2:                                      # verify helper assumes R = R(sequence)
            R = np.array([math.sin(1.0 + sum((i + 1.7) * z for i, z in enumerate(s))) ** 2 for s in seqs])
            coef = e2.sibling_td(tree, R)[0]
            par, cf = verify_radix_two_pass(seqs, R, G)
            assert np.array_equal(par, tree.parent) and np.abs(cf[1:] - coef[1:]).max() < 1e-12
    big = e2.build_radix(random_seqs(rng, 1023, T=40, V=2))
    assert big.node_of.shape[0] == 1023


def test_rb_weights_vs_exact_rationals_closed_form_and_extremes():
    def brute(p, G):
        k, pf = len(p), [Fr(float(x)) for x in p]
        Z, num = Fr(0), [Fr(0)] * k
        for cuts in itertools.combinations(range(1, G), k - 1):
            comp = [b - a for a, b in zip((0,) + cuts, cuts + (G,))]
            term = math.prod(pj ** nj / math.factorial(nj) for pj, nj in zip(pf, comp))
            Z += term
            num = [x + c * term for x, c in zip(num, comp)]
        return np.array([float(x / (G * Z)) for x in num])
    rng = np.random.default_rng(1)
    cases = [([0.5, 0.3, 0.2], 5), (list(rng.random(4)), 8), ([1.0] + [1e-8 * (1 + 0.1 * j) for j in range(6)], 16),
             ([0.7, 1e-30], 6), ([0.25] * 4, 4), ([0.6], 3), (list(10.0 ** (-8 * np.arange(5) / 4)), 12)]
    for p, G in cases:
        w, ref = e2.rb_weights(np.log(p), G), brute(p, G)
        assert np.abs(w / ref - 1).max() < 1e-13 and abs(w.sum() - 1) < 1e-14
        assert np.abs(e2.rb_weights(np.log(p) - 300.0, G) / w - 1).max() < 2 * G * 2.0 ** -44   # ratios only;
        # the tolerance is the data-stage effect of rounding lp - 300 (ulp(300) = 2^-44, Prop 5.2)
    mp.mp.dps = 60
    for G, p1, p2 in [(1024, 0.6, 0.4), (1024, 0.999, 1e-6), (257, 0.5, 0.5)]:
        P1, P2 = mp.mpf(p1), mp.mpf(p2)
        ref = G * P1 * ((P1 + P2) ** (G - 1) - P1 ** (G - 1)) / ((P1 + P2) ** G - P1 ** G - P2 ** G) / G
        assert abs(e2.rb_weights(np.log([p1, p2]), G)[0] / float(ref) - 1) < 1e-11
    for k in (1, 3, 300, 1023, 1024):                                   # G = 1024: every m = G - k stays in range
        w = e2.rb_weights(rng.normal(size=k) * 3, 1024)
        assert np.all(np.isfinite(w)) and np.all(w > 0) and abs(w.sum() - 1) < 1e-11
    for p in (np.r_[1.0, 1e-8 * (1 + 0.1 * np.arange(6))], rng.random(8), rng.random(5) ** 4):  # 1st: NaN naively
        lp7, G = np.log(R7(p / p.max())), 16
        k = len(p)
        K = 2 * (k + 1) * (G - k) + 2 * k + 4                          # C Thm 5.1 + float32 casts of the series
        for fmt in ("f7", "e7", "b32"):
            bound = (U7 * (1 + gam(K, U32)) + gam(K, U32)) if fmt != "b32" else gam(K, U32)
            w = e2.rb_weights(lp7, G, fmt=fmt)
            assert np.all(np.abs(w / e2.rb_weights(lp7, G) - 1) <= bound)


def rb_inclusion_exclusion_mp(lp, G):
    """E[N_j | D]/G by inclusion-exclusion in mpmath with enough digits to absorb the cancellation (reference only)."""
    k = len(lp)
    mp.mp.dps = G // 2 + 60
    p = [mp.e ** mp.mpf(float(x - max(lp))) for x in lp]
    sub = lambda idx, e: mp.fsum((-1) ** (len(idx) - r) * mp.fsum(p[i] for i in S) ** e         # noqa: E731
                                 for r in range(len(idx) + 1) for S in itertools.combinations(idx, r))
    den = sub(list(range(k)), G) / mp.factorial(G)
    num = [p[j] * mp.fsum((-1) ** (k - 1 - r) * (p[j] + mp.fsum(p[i] for i in S)) ** (G - 1)
                          for r in range(k) for S in itertools.combinations([i for i in range(k) if i != j], r))
           / mp.factorial(G - 1) for j in range(k)]
    return np.array([float(x / den / G) for x in num])


def test_rb_weights_large_m_cx3_regression_and_range():
    """cx3 BUG-1: the old power-of-two prescale overflowed (NaN) from m ~ 1090.  Now exact to ~1e-15 up to m ~ 2400,
    and a ValueError (never a silent NaN) beyond."""
    for lp, G in [([0., -1., -2.], 1092), ([0., -1.], 1983), ([0., -20.], 1451), ([0., -1., -2., -3.], 1129),
                  ([0., 0.], 2300)]:
        w = e2.rb_weights(np.array(lp), G)
        assert np.all(np.isfinite(w)) and abs(w.sum() - 1) < 1e-13
        assert np.abs(w / rb_inclusion_exclusion_mp(lp, G) - 1).max() < 1e-13
    w = e2.rb_weights(-np.arange(10.0), 1156)
    assert np.all(np.isfinite(w)) and abs(w.sum() - 1) < 1e-13
    with pytest.raises(ValueError):
        e2.rb_weights(np.array([0.0, -1.0]), 3000)
    with pytest.raises(ValueError):                                     # k > G is not a distinct set of G draws
        e2.rb_weights(np.log([0.3, 0.3, 0.4]), 2)


def test_ht_weights_and_w_incl_stable_forms():
    mp.mp.dps = 40
    for p, G in [(1e-20, 16), (1e-250, 1024), (0.3, 8), (1.0, 4), (1e-5, 1024), (0.999, 3)]:
        P = mp.mpf(p)
        ref = P / (-mp.expm1(G * mp.log1p(-P))) if p < 1 else mp.mpf(1)  # 40-digit, no cancellation
        assert abs(e2.ht_weights(np.log([p]), G)[0] / float(ref) - 1) < 1e-13
    for G, pi in [(2, 1e-9), (8, 1e-12), (16, 0.37), (1024, 1e-6), (1, 0.5)]:
        P = mp.mpf(pi)
        ref = 1 - (1 - (1 - P) ** G) / (G * P)
        got = e2.w_incl(np.array([pi]), G)[0]
        assert (got == 0 if G == 1 else abs(got / float(ref) - 1) < 1e-12)


def test_entropy_algorithm_h_vs_mpmath_and_masked_logits():
    mp.mp.dps = 40
    rng = np.random.default_rng(2)
    Z = np.r_[rng.normal(size=(6, 16)) * 3, [[0.0, -40.0] + [-np.inf] * 14], [[0.0, -8.0] + [-np.inf] * 14]]
    H = e2.entropy_from_logits(Z)
    for z, h in zip(Z, H):
        zz = [mp.mpf(x) for x in z if np.isfinite(x)]
        lse = mp.log(mp.fsum(mp.exp(x) for x in zz))
        ref = -mp.fsum(mp.exp(x - lse) * (x - lse) for x in zz)
        assert abs(h / float(ref) - 1) < 1e-13
    assert e2.entropy_from_logits(np.zeros(1024)) == pytest.approx(math.log(1024), rel=1e-15)
    for fmt in ("b64", "b32", "e7", "f7"):                              # cx3: fully masked (pad) rows give 0, not NaN
        Hm = e2.entropy_from_logits(np.array([[-np.inf] * 5, [0.0, -np.inf, -np.inf, 1.0, -np.inf]]), fmt=fmt)
        assert Hm[0] == 0.0 and np.isfinite(Hm[1]) and Hm[1] > 0


# ----------------------------------------------------------------- (2) exact unbiasedness / bias laws
@pytest.mark.parametrize("G,Lmax", [(3, 3), (4, 2), (5, 2)])
def test_sibling_td_exactly_unbiased_inclusive_law_and_f7_token_form(G, Lmax):
    m = Model(2, Lmax, seed=1)
    arr, w = multisets(m, G)
    E = {k: np.zeros(m.SS.shape[2]) for k in ("edge", "tok", "incl", "incl_tok", "f7")}
    R7v = R7(m.R)
    for row, wt in zip(arr, w):
        tree = e2.build_radix([m.trajs[i] for i in row])
        R = m.R[row]
        coef, tail = e2.sibling_td(tree, R)
        est = edge_estimator(m, row, tree, coef, tail)
        E["edge"] += wt * est
        tok = tok_est(m, row, e2.token_advantages(tree, R))
        assert np.abs(tok - est).max() < 1e-13                          # same random variable
        E["tok"] += wt * tok
        ci, ti = e2.sibling_td(tree, R, biased=True)
        E["incl"] += wt * edge_estimator(m, row, tree, ci, ti)
        E["incl_tok"] += wt * tok_est(m, row, e2.token_advantages(tree, R, biased=True))
        if G == 3:
            E["f7"] += wt * tok_est(m, row, e2.token_advantages(tree, R, fmt="f7"))
    assert np.abs(E["edge"] - m.gradJ).max() < 1e-12 and np.abs(E["tok"] - m.gradJ).max() < 1e-12
    law = m.field(e2.w_incl(m.pi, G))                                   # A Thm 2: sum_h pi w_G(pi) grad_h
    assert np.abs(E["incl"] - law).max() < 1e-12 and np.abs(E["incl_tok"] - law).max() < 1e-12
    assert np.abs(law - m.gradJ).max() > 1e-3
    if G == 3:                                                          # tau_g-free baseline: exact under (1,8,7)
        assert np.abs(E["f7"] - (m.p * R7v) @ m.S).max() < 1e-12


def test_rb_and_ht_unbiased_and_rb_is_conditional_mean():
    m, G = Model(2, 3, seed=21), 4
    arr, w = multisets(m, G)
    Erb, Eht, groups = np.zeros(m.SS.shape[2]), np.zeros(m.SS.shape[2]), {}
    for row, wt in zip(arr, w):
        D = np.unique(row)
        rb = e2.rb_weights(np.log(m.p[D]), G)
        est_rb = (rb * m.R[D]) @ m.S[D]
        Erb += wt * est_rb
        Eht += wt * (e2.ht_weights(np.log(m.p[D]), G) * (m.R[D] - 0.5)) @ m.S[D]
        naive = (m.R[row] @ m.S[row]) / G
        acc = groups.setdefault(tuple(D), [0.0, 0.0, est_rb])
        acc[0] += wt
        acc[1] = acc[1] + wt * naive
    assert np.abs(Erb - m.gradJ).max() < 1e-12 and np.abs(Eht - m.gradJ).max() < 1e-12
    assert max(np.abs(a[1] / a[0] - a[2]).max() for a in groups.values()) < 1e-12


def test_clipped_entropy_shaping_field_law():
    m, G, alpha, kc = Model(2, 3, seed=3, binary=True), 3, 0.4, 2.0
    Hh = e2.entropy_from_logits(np.log(m.P))
    J = m.p @ m.R
    arr, w = multisets(m, G)
    F = np.zeros(m.SS.shape[2])
    for row, wt in zip(arr, w):
        A = m.R[row] - e1.loo_mean(m.R[row], [0, G])
        Ht = np.where(m.pid[row] >= 0, Hh[np.maximum(m.pid[row], 0)], 0.0)
        Ash = e2.clipped_entropy_shaping(A, Ht, alpha, kc) * (m.pid[row] >= 0)
        F += wt * np.einsum("gt,gtp->p", Ash, m.SS[row]) / G
        assert np.array_equal(e2.clipped_entropy_shaping(A, Ht, 0.0, kc), np.broadcast_to(A[:, None], Ht.shape))
    kb = np.arange(G)                                                    # LOO baseline K/(G-1), K ~ Bin(G-1, J)
    pk = np.array([math.comb(G - 1, k) * J ** k * (1 - J) ** (G - 1 - k) for k in kb])
    b = kb / (G - 1)
    phib = lambda r: (pk[None] * np.maximum(alpha * Hh[:, None] - np.abs(r - b)[None] / kc, 0)).sum(1)  # noqa: E731
    omega = 1 + phib(0) - phib(1)                                        # S.5(3)
    assert np.abs(F - m.field(omega)).max() < 1e-12
    assert omega.min() >= 1 - 1 / kc and omega.max() <= 1 + 1 / kc and F @ m.gradJ >= (1 - 1 / kc) * m.gradJ @ m.gradJ


# ----------------------------------------------------------------- (3) (1,8,7) parity
def td_error_scale(tree, R):
    """Per-edge bound for sibling_td in f7 (C §1 (b),(e)): |c^ - c| <= gamma_{K_v} * scale_v, nonnegative R.
    h_v = addition depth of the subtree sum (endsum rounding + one per child added, recursively);
    K_v = max(h_v + 1, max_sib h + 2 ceil(log2 m_u) + 2) + 5 (difference, integer product, division by (N-1)G);
    scale_v = (Vbar_v + Vbar_sib) cnt_v N_sib / ((N_u - 1) G); fallback edges: (R_g + |b|) / G, K = max K + 2."""
    par, V, G = tree.parent, len(tree.parent), len(tree.leaf)
    nch = np.bincount(par[1:], minlength=V)
    cnt, sm = tree.cnt_end.astype(float), np.bincount(tree.leaf, R, V)
    end, h, mch = tree.cnt_end.copy(), np.zeros(V, int), np.zeros(V, int)
    for v in range(V - 1, -1, -1):
        h[v] = max(int(end[v] > 0), mch[v]) + nch[v]
        if v:
            mch[par[v]] = max(mch[par[v]], h[v])
            cnt[par[v]] += cnt[v]
            sm[par[v]] += sm[v]
    no, u = cnt - end, np.maximum(par, 0)
    ssib = np.array([sm[par == par[v]].sum() - sm[v] if v else 0.0 for v in range(V)])
    hsib = np.array([max([h[c] for c in np.flatnonzero(par == par[v]) if c != v] + [0]) if v else 0
                     for v in range(V)])
    nsib = no[u] - cnt
    K = np.maximum(h + 1, hsib + 2 * np.ceil(np.log2(np.maximum(nch[u], 1))).astype(int) + 2) + 5
    scale = (sm / cnt + ssib / np.maximum(nsib, 1)) * cnt * nsib / (np.maximum(no[u] - 1, 1) * G)
    fb = no[u] < 2
    K[fb], scale[fb] = K.max() + 2, (sm[fb] + 1.0) / G
    return np.array([gam(k) for k in K]), scale


def test_f7_parity_bounds_tree_baselines_rb_entropy():
    rng = np.random.default_rng(5)
    for G in (16, 255, 1023):
        seqs = random_seqs(rng, G, T=12, V=2)
        tree, R = e2.build_radix(seqs), R7(rng.random(G))
        alive = tree.node_of >= 0
        b64, b7 = R[:, None] - e2.token_advantages(tree, R), R[:, None] - e2.token_advantages(tree, R, fmt="f7")
        ok = alive & (b64 > 0)
        D = math.ceil(math.log2(G))
        assert np.all(np.abs(b7 - b64)[ok] <= gam(2 * D) * b64[ok])     # tree 2D-1 + fl(n-1)
        assert np.linalg.norm((b7 - b64)[alive]) <= gam(2 * D) * np.linalg.norm(b64[alive])
        c64, c7 = e2.sibling_td(tree, R)[0], e2.sibling_td(tree, R, fmt="f7")[0]
        gk, scale = td_error_scale(tree, R)
        assert np.all(np.abs(c7 - c64)[1:] <= (gk * scale)[1:])
        assert np.linalg.norm(c7 - c64) <= 0.1 * np.linalg.norm(c64)    # observed rel. L2 <= 4.5 % at G = 1023
    for K in (2, 16, 1024):
        z = rng.normal(size=(64, K)) * 4
        z7 = R7(z)
        t = R7(z7 - z7.max(1, keepdims=True))
        ref = e2.entropy_from_logits(t)                                  # exact-ish H of the computed differences
        bound = gam(2 * math.ceil(math.log2(max(K - 1, 1))) + 2 + 4)
        assert np.all(np.abs(e2.entropy_from_logits(z, fmt="f7") - ref) <= bound * ref)


# ----------------------------------------------------------------- (4) degenerate inputs and the guard
def test_degenerate_inputs_and_tree_guard():
    t1 = e2.build_radix([[3, 4, 5]])                                    # G = 1: no shared history -> fill
    c, tail = e2.sibling_td(t1, [0.7], fill=0.2)
    assert len(c) == 2 and abs(c[1] - 0.5) < 1e-15 and tail[1]
    assert np.allclose(e2.token_advantages(t1, [0.7], fill=0.2), 0.5, atol=1e-15)
    t2 = e2.build_radix([[], [], [1]])                                  # empty sequences
    assert e2.token_advantages(t2, [0.1, 0.2, 0.9]).shape == (3, 1)
    for seqs in ([], [[]], [[], []]):                                   # cx3 BUG-2: no tokens at all, G = 0
        t0 = e2.build_radix(seqs)
        assert np.array_equal(e2.token_advantages(t0, np.ones(len(seqs))), np.zeros((len(seqs), 1)))
        c0, tl0 = e2.sibling_td(t0, np.ones(len(seqs)))
        assert c0.tolist() == [0.0] and not tl0.any()
    rng = np.random.default_rng(9)
    t3 = e2.build_radix(random_seqs(rng, 64))
    assert np.abs(e2.sibling_td(t3, np.full(64, 0.3))[0]).max() < 1e-15   # all-equal rewards: zero update
    assert np.abs(e2.token_advantages(t3, np.full(64, 0.3))).max() < 1e-15
    t4 = e2.build_radix([[0], [1], [1], [0]])                           # lengths 1
    assert np.allclose(e2.token_advantages(t4, [1.0, 0, 0.5, 0]).ravel(), [1 - 0.5 / 3, -0.5, 0.5 - 1 / 3, -0.5])
    assert not e2.tree_guard(e2.build_radix([[0], [1]]))                # A §9: 19 > 18, flat form
    two_level = [[7] * 32 + list(rng.integers(0, 50, 32)) for _ in range(64)]
    assert e2.tree_guard(e2.build_radix(two_level))
