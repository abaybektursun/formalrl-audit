"""Gate-2 machine verification for THM-E9 — drop-in advantage toolkit (impl/e9_estimator_toolkit.py).

Merged by coordinator math-swarm-3-stochastic-dynamical from self-contained part files (sources listed in the
PART banners below). End-to-end checks of the toolkit against naive binary64 loops and exact enumeration, byte identity
with the component modules (impl/e1, e3, e5) and with the frozen v1 toolkit where behaviour was not meant to change,
Theorem LP by exact enumeration, and derived low-precision bounds.
Run: pytest -q verify/test_thm_e9_estimator_toolkit.py
"""
from __future__ import annotations


# ====================================================================================================
# PART [e9t]  (merged from scratch/coord-3/wave3/e9/test_e9_toolkit.py)
# ====================================================================================================
"""Gate-2 tests for impl/e9_estimator_toolkit.py (end to end) against naive binary64 loop oracles and exact enumeration.
The EWS / replay / gate modules are tested directly in test_impl_e5.py and test_impl_e3.py; here: bitwise identity of
the toolkit wrappers with those modules and with the frozen v1 toolkit (e9_toolkit_v1_snapshot.py) on unchanged paths.

Self-contained (tiny tabular softmax model + radix-forest builder written here); target runtime < 8 s.
Run: pytest -q scratch/coord-3/wave3/e9/test_e9_toolkit.py
"""

import itertools
import math
import os
import sys

import numpy as np
import pytest


def _impl_dir():
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d):
        if os.path.isfile(os.path.join(d, "impl", "e9_estimator_toolkit.py")):
            return os.path.join(d, "impl")
        d = os.path.dirname(d)
    raise RuntimeError("impl/ not found")


sys.path.insert(0, _impl_dir())
import e3_stale_replay_cov_gate as E3  # noqa: E402
import e5_ews_crossfit_shrinkage as E5  # noqa: E402
import e9_estimator_toolkit as T  # noqa: E402
from e1_unbiased_baselines_shrinkage_tilt import loo_mean  # noqa: E402

TOL = 1e-11
STOP = 99


# ----------------------------------------------------------------------------------------------- helpers
def forest(groups):
    """groups: list of (seqs, rewards).  Radix forest in pre-order; leaf[g], token offset tok0[v], seg[v],
    and the (history, token) pairs of every edge."""
    parent, seg, leaf, R, tok0, edges = [], [], [], [], [], []
    for seqs, rew in groups:
        trie = {"ch": {}, "ids": []}
        base = len(leaf)
        for i, s in enumerate(seqs):
            nd = trie
            for z in s:
                nd = nd["ch"].setdefault(z, {"ch": {}, "ids": []})
            nd["ids"].append(base + i)
        leaf.extend([None] * len(seqs))
        R.extend(rew)
        parent.append(-1), seg.append(0), tok0.append(0), edges.append([])

        def rec(nd, p, depth, hist):
            for z in sorted(nd["ch"]):
                c, chain, h = nd["ch"][z], [(hist, z)], hist + (z,)
                while len(c["ch"]) == 1 and not c["ids"]:
                    (z2, c), = c["ch"].items()
                    chain.append((h, z2))
                    h = h + (z2,)
                v = len(parent)
                parent.append(p), seg.append(len(chain)), tok0.append(depth), edges.append(chain)
                for i in c["ids"]:
                    leaf[i] = v
                rec(c, v, depth + len(chain), h)

        rec(trie, len(parent) - 1, 0, ())
    return np.array(parent), np.array(seg), np.array(leaf), np.array(R, float), np.array(tok0), edges


def naive_tree(groups, b_root=None):
    """Per-(sample, step) LOO-sibling TD by definition (binary64 loops)."""
    out, k = [], 0
    for seqs, rew in groups:
        G = len(seqs)
        for g, s in enumerate(seqs):
            row, b = [], None
            for t in range(len(s)):
                oth = [j for j in range(G) if j != g and len(seqs[j]) > t and seqs[j][:t] == s[:t]]
                if t == 0:
                    b = b_root[k + g] if b_root is not None else (sum(rew[j] for j in oth) / len(oth) if oth else 0.0)
                elif oth:
                    b = sum(rew[j] for j in oth) / len(oth)
                row.append(rew[g] - b)
            out.append(row)
        k += G
    return out


def rand_groups(rng, B, Gmax=9, real=True):
    groups = []
    for _ in range(B):
        G, K, Lm = int(rng.integers(1, Gmax + 1)), int(rng.integers(2, 4)), int(rng.integers(1, 6))
        seqs = [tuple(rng.integers(0, K, int(rng.integers(0, Lm + 1)))) + (STOP,) for _ in range(G)]
        rew = rng.random(G) if real else (rng.random(G) < 0.5).astype(float)
        groups.append((seqs, list(rew)))
    return groups


class Tab:
    """Tabular softmax: tokens 0..K-1, STOP; free logits per history; trajectories end at STOP or L_max."""

    def __init__(self, K=2, Lmax=3, seed=0):
        rng = np.random.default_rng(seed)
        self.hist = [h for l in range(Lmax) for h in itertools.product(range(K), repeat=l)]
        self.hid = {h: i for i, h in enumerate(self.hist)}
        self.A, self.d = K + 1, len(self.hist) * (K + 1)
        lg = rng.standard_normal((len(self.hist), K + 1))
        self.P = np.exp(lg) / np.exp(lg).sum(1, keepdims=True)
        full = [h + (z,) for h in self.hist if len(h) == Lmax - 1 for z in range(K)]
        self.trajs = [h + (K,) for h in self.hist] + full
        self.p = np.array([np.prod([self.P[self.hid[t[:s]], t[s]] for s in range(len(t))]) for t in self.trajs])
        self.S = np.array([sum(self.s(t[:s], t[s]) for s in range(len(t))) for t in self.trajs])
        self.L = np.array([len(t) for t in self.trajs], float)
        self.H = -(self.P * np.log(self.P)).sum(1)

    def s(self, h, z):
        v = np.zeros(self.d)
        i = self.hid[h]
        v[i * self.A:(i + 1) * self.A] -= self.P[i]
        v[i * self.A + z] += 1.0
        return v


# ----------------------------------------------------------------------------------------------- tree TD
@pytest.mark.parametrize("real", [True, False])
def test_tree_td_matches_naive_loop_and_node_form(real):
    rng = np.random.default_rng(1 + real)
    worst = 0.0
    for trial in range(40):
        groups = rand_groups(rng, int(rng.integers(1, 6)), real=real)
        groups = [g for g in groups if len(g[0]) >= 2] or [([(0, STOP), (1, STOP)], [0.0, 1.0])]
        par, seg, leaf, R, tok0, _ = forest(groups)
        b_root = rng.random(len(R)) if trial % 2 else None
        cf, cr, (pg, pv, Af, Ar) = T.tree_td(par, leaf, R, b_root)
        ref = naive_tree(groups, b_root)
        G = np.concatenate([[len(s)] * len(s) for s, _ in groups])
        mine = [np.full(len(r), np.nan) for r in ref]
        for g, v, a, b in zip(pg, pv, Af, Ar):
            mine[g][tok0[v]] = a
            mine[g][tok0[v] + 1:tok0[v] + seg[v]] = b
        worst = max(worst, max(np.abs(m - np.array(r)).max() for m, r in zip(mine, ref)))
        Gn = G[pg]
        worst = max(worst, np.abs(np.bincount(pv, Af / Gn, len(par)) - cf).max())
        rest = np.bincount(pv, Ar / Gn, len(par))
        worst = max(worst, np.abs(np.where(seg > 1, rest, cr) - cr).max())
        assert np.all(cr[(seg > 1) & (cr != 0)] == cf[(seg > 1) & (cr != 0)])
    assert worst < TOL


def test_tree_td_exactly_unbiased_by_enumeration():
    """E[sum_v cf s(first) + cr s(rest)] = grad J over all G-tuples, with an arbitrary LOO-measurable root baseline."""
    m = Tab(2, 3, seed=3)
    R = (np.random.default_rng(4).random(len(m.trajs)) < 0.5).astype(float)
    gJ = (m.p * R) @ m.S
    for G in (2, 3):
        tup = list(itertools.product(range(len(m.trajs)), repeat=G))
        groups = [([m.trajs[i] for i in t], [R[i] for i in t]) for t in tup]
        par, seg, leaf, Rf, tok0, edges = forest(groups)
        Rg = Rf.reshape(-1, G)
        loo = (Rg.sum(1, keepdims=True) - Rg) / (G - 1)
        b_root = (0.2 + 0.7 * loo ** 2).ravel()                      # any function of the other samples
        cf, cr = T.tree_td(par, leaf, Rf, b_root, pairs=False)
        w = np.array([np.prod(m.p[list(t)]) for t in tup])
        root = np.maximum.accumulate(np.where(par < 0, np.arange(len(par)), 0))
        Eg = np.zeros(m.d)
        for v in range(len(par)):
            if par[v] < 0:
                continue
            (h0, z0), rest = edges[v][0], edges[v][1:]
            vec = cf[v] * m.s(h0, z0) + cr[v] * sum((m.s(h, z) for h, z in rest), np.zeros(m.d))
            Eg += w[np.searchsorted(np.nonzero(par < 0)[0], root[v])] * vec
        assert np.abs(Eg - gJ).max() < 1e-12


# ----------------------------------------------------------------------------------------------- entropy shaping
def test_shape_entropy_naive_and_alpha_zero_identity():
    rng = np.random.default_rng(5)
    A, H = rng.standard_normal(1001), rng.random(1001) * 3
    out = T.shape_entropy(A, H, 0.3, 2.0)
    ref = np.array([a + min(0.3 * h, abs(a) / 2.0) for a, h in zip(A, H)])
    assert np.abs(out - ref).max() < TOL
    assert T.shape_entropy(A, H, 0.0) is A


@pytest.mark.parametrize("G", [2, 3, 4])
def test_shape_entropy_exact_bandit_field(G):
    """One-step K-armed bandit, binary R, LOO baseline: E[update] = (1 + D(alpha H; J)) grad J (THM-E2 S.5 / 6b(c))."""
    rng = np.random.default_rng(G)
    K = 3
    lg = rng.standard_normal(K)
    p = np.exp(lg) / np.exp(lg).sum()
    Hh = -(p * np.log(p)).sum()
    r = np.array([1.0, 0.0, 1.0])
    J, gJ = p @ r, p * (r - p @ r)
    S = np.eye(K) - p
    for alpha, kap in [(0.05, 2.0), (0.4, 2.0), (3.0, 1.5)]:
        Eg = np.zeros(K)
        for t in itertools.product(range(K), repeat=G):
            R = r[list(t)]
            A = R - (R.sum() - R) / (G - 1)
            Eg += np.prod(p[list(t)]) * (T.shape_entropy(A, np.full(G, Hh), alpha, kap) @ S[list(t)]) / G
        n, a = G - 1, alpha * Hh
        D = sum(math.comb(n, k) * J ** k * (1 - J) ** (n - k) * (min(a, (n - k) / (n * kap)) - min(a, k / (n * kap)))
                for k in range(n + 1))
        assert np.abs(Eg - (1 + D) * gJ).max() < 1e-13
        assert 1 - 1 / kap <= 1 + D <= 1 + 1 / kap


# ----------------------------------------------------------------------------------------------- length price
def _naive_length(R, L, gid, b, beta, l0, l1):
    out = np.zeros(len(R))
    for i in range(len(R)):
        oth = [j for j in range(len(R)) if j != i and gid[j] == gid[i]]
        if not oth:
            out[i] = R[i] - b[i]
            continue
        p, Lb = np.mean([R[j] for j in oth]), np.mean([L[j] for j in oth])
        out[i] = (1 - beta * l1 * Lb) * (R[i] - b[i]) - beta * (l0 + l1 * p) * (L[i] - Lb)
    return out


def test_length_reg_matches_naive_loop_ragged():
    rng = np.random.default_rng(7)
    for B, Gmax in [(5, 9), (12, 17), (3, 1)]:
        n = rng.integers(1, Gmax + 1, B)
        gid = rng.permutation(np.repeat(rng.choice(1000, B, replace=False), n))
        N = len(gid)
        R, L, b = rng.random(N), rng.integers(1, 4097, N).astype(float), rng.random(N)
        o, off, inv = T.csr(gid)
        out = T.length_reg(R[o], L[o], off, b[o], 0.25 / 4096, 0.1, 0.9)[inv]
        assert np.abs(out - _naive_length(R, L, gid, b, 0.25 / 4096, 0.1, 0.9)).max() < TOL


@pytest.mark.parametrize("G", [2, 3, 4])
def test_length_reg_ascends_U_exactly(G):
    """E[(1/G) sum_g A_g S_g] = grad[J - beta (l0 + l1 J) E L]  (all G-tuples, binary and real rewards)."""
    m = Tab(2, 3, seed=11)
    rng = np.random.default_rng(12)
    for R in [(rng.random(len(m.trajs)) < 0.5).astype(float), rng.random(len(m.trajs))]:
        J, EL, gJ, gL = m.p @ R, m.p @ m.L, (m.p * R) @ m.S, (m.p * m.L) @ m.S
        beta, l0, l1 = 0.2, 0.15, 0.85
        gU = (1 - beta * l1 * EL) * gJ - beta * (l0 + l1 * J) * gL
        idx = np.indices((len(m.trajs),) * G).reshape(G, -1).T
        w = np.prod(m.p[idx], 1)
        off = np.arange(0, idx.size + 1, G)
        Rt = R[idx]
        b = (0.2 + 0.5 * ((Rt.sum(1, keepdims=True) - Rt) / (G - 1)) ** 2).ravel()  # any function of the others
        A = T.length_reg(R[idx].ravel(), m.L[idx].ravel(), off, b, beta, l0, l1).reshape(-1, G)
        Eg = w @ np.einsum("ng,ngd->nd", A, m.S[idx]) / G
        assert np.abs(Eg - gU).max() < 1e-12
        # without the chain-rule factor: E = grad U + beta l1 E[L] grad J exactly (not a gradient field)
        Lt = m.L[idx]
        p_, Lb = (Rt.sum(1, keepdims=True) - Rt) / (G - 1), (Lt.sum(1, keepdims=True) - Lt) / (G - 1)
        An = (Rt - b.reshape(-1, G)) - beta * (l0 + l1 * p_) * (Lt - Lb)
        En = w @ np.einsum("ng,ngd->nd", An, m.S[idx]) / G
        assert np.abs(En - (gU + beta * l1 * EL * gJ)).max() < 1e-12 and np.abs(En - gU).max() > 1e-3


# ----------------------------------------------------------------------------------------------- assembled path
def test_advantages_loo_fallbacks_bit_identical():
    rng = np.random.default_rng(9)
    n = rng.integers(1, 17, 40)
    gid = rng.permutation(np.repeat(np.arange(40), n))
    R, L = (rng.random(len(gid)) < 0.4).astype(float), rng.integers(1, 1025, len(gid)).astype(float)
    A0 = T.advantages(R, gid)
    ref = np.array([R[i] - (np.mean([R[j] for j in np.nonzero(gid == gid[i])[0] if j != i])
                            if n[gid[i]] > 1 else 0.0) for i in range(len(R))])
    assert np.abs(A0 - ref).max() < TOL
    assert np.array_equal(T.advantages(R, gid, L=L, beta_rel=0.0), A0)


U_FMT = {"b32": (2.0 ** -24, 2.0 ** -24), "e7": (2.0 ** -24, 2.0 ** -8), "f7": (2.0 ** -8, 2.0 ** -8)}  # (u_op, u_s)


def parity_tol(A64, R, fmt, Gmax, exact_inputs):
    """fp3 FP_E9 T1 (verbatim): ||A_fmt - A64|| <= u_s ||A64|| + (1 + u_s)(iota + beta) ||R||."""
    us = 2.0 ** -24 if fmt == "b32" else 2.0 ** -8
    uop = 2.0 ** -8 if fmt == "f7" else 2.0 ** -24
    D = int(np.ceil(np.log2(max(Gmax, 2))))
    g = lambda n: n * uop / (1 - n * uop)  # noqa: E731
    iota = 0.0 if exact_inputs else us
    beta = (1 + iota) * (1 + g(2 * D + 1)) * (1 + us) - 1
    return us * np.linalg.norm(A64) + (1 + us) * (iota + beta) * np.linalg.norm(R)


@pytest.mark.parametrize("fmt", ["b32", "e7", "f7"])
def test_low_precision_parity_mixed_bound(fmt):
    """Derived bounds, no fudge factor (fp3 FP_E9).  LOO path, real R: per sample |A_hat - A| <= u_s |A|
    + (1 + u_s)(iota R + beta_L LOO), iota = u_s, beta_L = (1+iota)(1+gamma_{2D+1}(u_op))(1+u_s)-1, and its L2 form
    T1 (parity_tol);
    length-price path: FP_E9 T3 (L2) and its per-sample form (§7); tree on binary R."""
    u_op, u_s = U_FMT[fmt]
    rng = np.random.default_rng(13)
    for G in (4, 8, 16):
        B = 1024 // G + 3
        gid = np.repeat(np.arange(B), G)[: B * G - 5]                    # non-divisible total, ragged last group
        R, L = rng.random(len(gid)), rng.integers(1, 4097, len(gid)).astype(float)
        a64 = T.advantages(R, gid, stein=False)
        alo = np.asarray(T.advantages(R, gid, stein=False, fmt=fmt), np.float64)
        o, off, inv = T.csr(gid)
        loo = loo_mean(R[o], off)[inv]
        D = math.ceil(math.log2(G))
        gam = (2 * D + 1) * u_op / (1 - (2 * D + 1) * u_op)
        betaL = (1 + u_s) * (1 + gam) * (1 + u_s) - 1
        assert np.all(np.abs(alo - a64) <= u_s * np.abs(a64) + (1 + u_s) * (u_s * R + betaL * loo) + 1e-15)
        assert np.linalg.norm(alo - a64) <= parity_tol(a64, R, fmt, G, exact_inputs=False)    # fp3 FP_E9 T1 (L2)
        br, l0, l1 = 0.25, T.L0, T.L1
        kw = dict(L=L, beta_rel=br, L_max=4096, stein=False)
        a64, alo = T.advantages(R, gid, **kw), np.asarray(T.advantages(R, gid, fmt=fmt, **kw), np.float64)
        g7, rho, n2 = 7 * u_op / (1 - 7 * u_op), R.max(), math.sqrt(len(R))           # fp3 FP_E9 T3 (L2)
        nR, nRb, nb = np.linalg.norm(R), np.linalg.norm(R - loo), np.linalg.norm(loo)
        betaLL = (1 + u_s) * (1 + gam) * (1 + u_s) - 1
        inner = (u_s * nR + betaL * nb + l1 * br * betaLL * nRb
                 + n2 * br * (l1 * betaL * rho + (l0 + l1 * rho * (1 + betaL)) * (u_s + betaLL))
                 + g7 * (nRb + u_s * nR + betaL * nb + n2 * br * (l0 + l1 * rho) * (1 + u_s + betaL)))
        assert np.linalg.norm(alo - a64) <= u_s * np.linalg.norm(a64) + (1 + u_s) * inner
        e = np.abs(R - loo)                                          # fp3 FP_E9 §7: per-sample length-price bound
        bnd = u_s * np.abs(a64) + (1 + u_s) * (
            u_s * R + betaL * loo + l1 * br * betaLL * e
            + br * (l1 * betaL * rho + (l0 + l1 * rho * (1 + betaL)) * (u_s + betaLL))
            + g7 * (e + u_s * R + betaL * loo + br * (l0 + l1 * rho) * (1 + u_s + betaL)))
        assert np.all(np.abs(alo - a64) <= bnd)
    groups = [g for g in rand_groups(rng, 30, Gmax=16, real=False) if len(g[0]) >= 2]
    par, seg, leaf, R, tok0, _ = forest(groups)
    c64 = T.tree_td(par, leaf, R, pairs=False)[0]
    clo = np.asarray(T.tree_td(par, leaf, R, fmt=fmt, pairs=False)[0], np.float64)
    assert np.linalg.norm(clo - c64) <= 3 * u_s * np.linalg.norm(c64)  # binary R: counts/sums exact; 2 roundings


# ----------------------------------------------------------------------------------------------- wrappers / v1 identity
@pytest.mark.parametrize("fmt", ["b64", "b32", "e7", "f7"])
def test_toolkit_is_bitwise_the_modules(fmt):
    rng = np.random.default_rng(17)
    n = rng.integers(1, 17, 150)
    gid = rng.permutation(np.repeat(rng.choice(10 ** 5, 150, replace=False), n))
    R, W = (rng.random(len(gid)) < 0.4).astype(float), rng.integers(1, 300, len(gid)).astype(float)
    A = T.advantages(R, gid, W=W, fmt=fmt, stein=True)
    assert A.dtype == T.DT[fmt] and A.tobytes() == T._st(E5.ews_advantages(R, gid, W, fmt=fmt), fmt).tobytes()
    A0 = T.advantages(R, gid, W=W, fmt=fmt)                                  # default: constant LOO
    assert A0.tobytes() == T._st(E5.ews_advantages(R, gid, W, fmt=fmt, n_min=10 ** 9), fmt).tobytes()
    assert np.abs(A0 - A).max() > 0                                          # EWS genuinely differs (opt-in)
    assert T.replay is E3.replay and T.cov_gate is E3.cov_gate and T.ews_baseline is E5.ews_baseline
    assert T.seq_logratio is E3.seq_logratio


def test_unchanged_paths_bitwise_equal_to_v1_snapshot():
    """Byte-identical to the frozen v1 toolkit where behaviour is unchanged: the LOO path, the length price, entropy
    shaping, and tree TD pairs for binary R (b64 / b32 / e7: integer node sums are exact, so the new tau_g-free sums and
    v1's subtraction agree).  Changed by design: tree TD for real R and f7 (GAP-T1 fix), EWS (v2, opt-in): <= 1e-15
    when no v2 fallback and no G = 1 context is involved."""
    import e9_toolkit_v1_snapshot as V1
    rng = np.random.default_rng(19)
    for fmt in ("b64", "b32", "e7", "f7"):
        n = rng.integers(1, 17, 40)
        gid = rng.permutation(np.repeat(np.arange(40), n))
        R, L = rng.random(len(gid)), rng.integers(1, 4097, len(gid)).astype(float)
        for kw in [{}, dict(L=L, beta_rel=0.25, L_max=4096), dict(stein=False)]:
            assert T.advantages(R, gid, fmt=fmt, **kw).tobytes() == V1.advantages(R, gid, fmt=fmt, **kw).tobytes()
        Atok, H = rng.standard_normal(500).astype(T.DT[fmt]), rng.random(500)
        assert T.shape_entropy(Atok, H, 0.3).tobytes() == V1.shape_entropy(Atok, H, 0.3).tobytes()
        if fmt != "f7":
            groups = [g for g in rand_groups(rng, 12, Gmax=9, real=False) if len(g[0]) >= 2]
            par, seg, leaf, Rt, tok0, _ = forest(groups)
            for x, y in zip(T.tree_td(par, leaf, Rt, fmt=fmt)[2], V1.tree_td(par, leaf, Rt, fmt=fmt)[2]):
                assert x.tobytes() == y.tobytes()
    n = rng.integers(2, 17, 120)                                          # EWS active, no singleton, no outlier
    gid = np.repeat(np.arange(120), n)
    R, W = (rng.random(len(gid)) < rng.random(120)[gid]).astype(float), rng.integers(100, 300, len(gid)).astype(float)
    # the opt-in rule is now v2.2 (lead decision); v2 (split=None, c_near=None) still reproduces the v1 snapshot's EWS path
    assert np.abs(E5.ews_advantages(R, gid, W, split=None, c_near=None) - V1.advantages(R, gid, W=W)).max() <= 1e-15
    assert T.advantages(R, gid, W=W, stein=True).tobytes() == E5.ews_advantages(R, gid, W).tobytes()


@pytest.mark.parametrize("fmt", ["b64", "b32", "e7", "f7"])
def test_tree_baselines_never_read_own_reward(fmt):
    """GAP-T1 fix (E1 FP Thm 1.1): changing R_g leaves every baseline of sample g (root and sibling, first and further
    tokens) bitwise unchanged, for real rewards in every format."""
    rng = np.random.default_rng(31)
    groups = [g for g in rand_groups(rng, 25, Gmax=9, real=True) if len(g[0]) >= 2]
    par, seg, leaf, R, tok0, _ = forest(groups)
    pg, pv, bF, bR = T.tree_pairs(par, leaf, R, fmt=fmt)[:4]
    for g in rng.choice(len(R), 12, replace=False):
        R2 = R.copy()
        R2[g] = rng.random() * 1e3
        pg2, pv2, bF2, bR2 = T.tree_pairs(par, leaf, R2, fmt=fmt)[:4]
        mine = pg == g
        assert bF[mine].tobytes() == bF2[mine].tobytes() and bR[mine].tobytes() == bR2[mine].tobytes()
        assert np.abs(bF2[~mine] - bF[~mine]).max() > 0                  # the other samples do see the change


def test_entropy_shaping_equals_impl_e2_in_binary64():
    import e2_prefix_tree_rb_entropy_field as E2
    rng = np.random.default_rng(23)
    A, H = rng.standard_normal((50, 7)), rng.random((50, 7)) * 2
    assert np.array_equal(T.shape_entropy(A, H, 0.4, 2.0), E2.clipped_entropy_shaping(A, H, 0.4, 2.0))


# ----------------------------------------------------------------------------------------------- end to end
@pytest.mark.parametrize("G", [2, 3])
def test_end_to_end_tree_td_with_length_price_ascends_U(G):
    """Thm LP Cor 5: A_{g,t} = (1 - beta l1 Lb_g) TD_{g,t} - beta (l0 + l1 p_g)(L_g - Lb_g) with LOO-sibling TD
    (tree_td pairs, LOO-measurable root baseline) has E[(1/G) sum A s] = grad U exactly (all G-tuples)."""
    m = Tab(2, 3, seed=29)
    rng = np.random.default_rng(30)
    R = rng.random(len(m.trajs))
    beta, l0, l1 = 0.2, 0.1, 0.9
    J, EL = m.p @ R, m.p @ m.L
    gU = (1 - beta * l1 * EL) * ((m.p * R) @ m.S) - beta * (l0 + l1 * J) * ((m.p * m.L) @ m.S)
    tup = list(itertools.product(range(len(m.trajs)), repeat=G))
    groups = [([m.trajs[i] for i in t], [R[i] for i in t]) for t in tup]
    par, seg, leaf, Rf, tok0, edges = forest(groups)
    Rg, Lg = Rf.reshape(-1, G), m.L[np.array(tup)]
    p_, Lb = (Rg.sum(1, keepdims=True) - Rg) / (G - 1), (Lg.sum(1, keepdims=True) - Lg) / (G - 1)
    b_root = (0.1 + 0.8 * p_ ** 3).ravel()
    _, _, (pg, pv, Af, Ar) = T.tree_td(par, leaf, Rf, b_root)
    w = np.array([np.prod(m.p[list(t)]) for t in tup])
    mult, shift = (1 - beta * l1 * Lb).ravel(), (beta * (l0 + l1 * p_) * (Lg - Lb)).ravel()
    Eg = np.zeros(m.d)
    for g, v, af, ar in zip(pg, pv, Af, Ar):
        (h0, z0), rest = edges[v][0], edges[v][1:]
        vec = (mult[g] * af - shift[g]) * m.s(h0, z0)
        for h, z in rest:
            vec = vec + (mult[g] * ar - shift[g]) * m.s(h, z)
        Eg += w[g // G] * vec / G
    assert np.abs(Eg - gU).max() < 1e-12


def test_empty_batch_cx3_bug2():
    """cx3 BUG-2: an empty batch returns an empty advantage array (all paths), not a shape error."""
    for kw in [{}, dict(stein=True), dict(L=np.zeros(0), beta_rel=0.2, L_max=4)]:
        for fmt in ("b64", "e7"):
            A = T.advantages(np.zeros(0), np.zeros(0, int), fmt=fmt, **kw)
            assert A.shape == (0,) and A.dtype == T.DT[fmt]


def test_shape_entropy_mask_zeroes_pad_entropy():
    """A fully masked logit row gives H = NaN; with mask the pads get H = 0, so a multiplicative loss mask stays finite."""
    A, H = np.array([[0.5, -0.5, 0.0]]), np.array([[0.3, 0.2, np.nan]])
    m = np.array([[1, 1, 0]], bool)
    out = T.shape_entropy(A, H, 0.4, mask=m)
    assert np.all(np.isfinite(out * m)) and np.array_equal(out[m], T.shape_entropy(A[m], H[m], 0.4))


def test_tree_functions_accept_a_zero_node_forest():
    """Regression (found by the wave-4 builder): tree_pairs / tree_td on an empty forest used depth.max() of an empty
    array and raised ValueError; an empty batch must give empty outputs."""
    e = np.zeros(0, int)
    out = T.tree_pairs(e, e, np.zeros(0))
    assert all(np.size(x) == 0 for x in out)
    td = T.tree_td(e, e, np.zeros(0))
    assert np.size(td[0]) == 0 and np.size(td[1]) == 0


# ====================================================================================================
# PART [e9fz]  (merged from scratch/coord-3/wave3/cx/test_cx_impl_fuzz.py)
# ====================================================================================================
"""cx3 hypothesis fuzz test of the E9 toolkit and its E1/E2/E3/E5 modules against naive binary64 oracles.

Oracles are written from the docstrings / PART specs, not from the code (scratch/coord-3/wave3/cx/oracles.py, inlined
here so the file is self-contained).  Covered: ragged groups, G = 1, empty batches, all-equal rewards, NaN/inf inputs,
length-1 and empty sequences, ties in the covariance gate, non-divisible N, (1,8,7) storage, bitwise own-sample
independence (exact unbiasedness after rounding), and regression tests for the six bugs cx3 reported (all fixed).
Run:  pytest -q scratch/coord-3/wave3/cx/test_cx_impl_fuzz.py      (target < 6 s)
"""

import itertools
import math
import os
import sys
import warnings

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

_d = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_d, "impl")):
    _d = os.path.dirname(_d)
sys.path.insert(0, os.path.join(_d, "impl"))
import e1_unbiased_baselines_shrinkage_tilt as e1  # noqa: E402
import e2_prefix_tree_rb_entropy_field as e2  # noqa: E402
import e3_stale_replay_cov_gate as e3  # noqa: E402
import e5_ews_crossfit_shrinkage as e5  # noqa: E402
import e9_estimator_toolkit as e9  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
FAST = settings(max_examples=60, deadline=None, suppress_health_check=list(HealthCheck), derandomize=True)
FMTS = ("b64", "b32", "e7", "f7")


# ================================================================================ naive binary64 oracles
def o_loo(R, gid, fill=0.0):
    out = np.empty(len(R))
    for g in range(len(R)):
        oth = [R[h] for h in range(len(R)) if h != g and gid[h] == gid[g]]
        out[g] = sum(oth) / len(oth) if oth else fill
    return out


def o_wloo(R, w, gid, fill=0.0):
    out = np.empty(len(R))
    for g in range(len(R)):
        idx = [h for h in range(len(R)) if h != g and gid[h] == gid[g]]
        den = sum(w[h] for h in idx)
        out[g] = sum(w[h] * R[h] for h in idx) / den if den > 0 else fill
    return out


def o_ews_v2(R, W, gid, n_min=31, z=1.645, r_out=4.0):
    """EWS v2 from the PART_E5 Sec. 1 text, naive loops."""
    ctx = sorted(set(gid.tolist()))
    mem = {c: [i for i in range(len(R)) if gid[i] == c] for c in ctx}
    loo = o_loo(R, gid)
    st_ = {}
    for c in ctx:
        idx = mem[c]
        if len(idx) < 2:
            continue
        Wc, Rc, lc = W[idx], R[idx], loo[idx]
        d = Wc * (Rc - lc)
        al, be = d.sum(), (d * lc).sum()
        st_[c] = np.array([1, Wc.sum(), (Wc * Rc).sum(), (Wc * lc).sum(), (Wc * lc * lc).sum(), al, be, al * al,
                           al * be, be * be, len(idx)], float)
    b = loo.copy()
    if len(ctx) <= n_min:
        return b
    for c in ctx:
        idx = mem[c]
        E = sum((st_[o] for o in ctx if o != c and o in st_), np.zeros(11))
        cnt, s0, s1, s2, s3, al, be, al2, ab, be2, ng = E
        if len(idx) < 2 or not (cnt >= n_min and s0 > 0):
            continue
        t = s1 / s0
        N, Q, m = t * al - be, t * t * s0 - 2 * t * s2 + s3, max(cnt, 2.0)
        var = max(t * t * al2 - 2 * t * ab + be2 - N * N / m, 0.0) / (m - 1)
        lam = min(max(N / Q, 0.0), 1.0) if (Q > 0 and N > z * math.sqrt(m * var)) else 0.0
        for g in idx:
            wloo = np.mean([W[h] for h in idx if h != g])
            if lam > 0 and not wloo > r_out * (s0 / ng):
                b[g] = loo[g] + lam * (t - loo[g])
    return b


def o_replay_adv_only(A, R, gid, c_gid, c_R, c_age, c_jhat, m=2):
    A = np.array(A, float)
    for c in set(gid.tolist()):
        idx = [i for i in range(len(R)) if gid[i] == c]
        if max(R[idx]) != 0:
            continue
        cand = sorted([j for j in range(len(c_gid)) if c_gid[j] == c and c_R[j] > 0], key=lambda j: c_age[j])
        if not cand:
            continue
        cnt = cand[:m]
        beta = sum(c_R[j] for j in cnt) / max(len(idx) + len(cnt) - 1, 1)
        if not np.isnan(c_jhat[cnt[0]]):
            beta = min(beta, c_jhat[cnt[0]])
        for i in idx:
            A[i] = R[i] - beta
    return A


def o_cov_gate(coef, logp, ent, mask, fraction, stat):
    A, lp, H, v = (np.asarray(x, float).ravel() for x in (coef, logp, ent, mask))
    v = v.astype(bool)
    vi = np.nonzero(v)[0]
    if stat == "nat":
        C = A * (lp + H)
    else:
        C = np.where(v, (lp - lp[vi].mean()) * (A - A[vi].mean()), -np.inf) if len(vi) else np.full(A.size, -np.inf)
    det = np.zeros(A.size, bool)
    for i in sorted(vi.tolist(), key=lambda i: (-C[i], i))[:int(math.floor(fraction * len(vi)))]:
        det[i] = C[i] > 0
    return det.reshape(np.shape(coef))


def o_token_adv(seqs, R, include_enders=False, fill=0.0):
    G, T = len(seqs), max([len(s) for s in seqs] + [1])
    out = np.zeros((G, T))
    for g in range(G):
        last = None
        for t in range(len(seqs[g])):
            oth = [R[h] for h in range(G) if h != g and (len(seqs[h]) >= t if include_enders else len(seqs[h]) > t)
                   and list(seqs[h][:t]) == list(seqs[g][:t])]
            if oth:
                last = sum(oth) / len(oth)
            out[g, t] = R[g] - (last if last is not None else fill)
    return out


def o_rb(p, G):
    k = len(p)
    num, den = np.zeros(k), 0.0
    for c in itertools.product(range(1, G + 1), repeat=k):
        if sum(c) == G:
            pr = math.factorial(G) * np.prod([pi ** ci / math.factorial(ci) for ci, pi in zip(c, p)])
            den += pr
            num += pr * np.array(c)
    return num / den / G


# ================================================================================ strategies
@st.composite
def batches(draw, bmin=1, bmax=8, gmax=6, binary=None):
    B = draw(st.integers(bmin, bmax))
    sizes = draw(st.lists(st.integers(1, gmax), min_size=B, max_size=B))
    gid = np.repeat(np.array(draw(st.permutations(list(range(B))))), sizes)
    perm = np.array(draw(st.permutations(list(range(len(gid))))))
    gid = gid[perm]
    binary = draw(st.booleans()) if binary is None else binary
    vals = st.sampled_from([0.0, 1.0]) if binary else st.floats(0, 1, allow_nan=False, width=32)
    R = np.array(draw(st.lists(vals, min_size=len(gid), max_size=len(gid))), float)
    W = np.array(draw(st.lists(st.floats(0.0078125, 50, width=32), min_size=len(gid), max_size=len(gid))), float)
    return gid, R, W


# ================================================================================ E1
@FAST
@given(batches())
def test_e1_loo_and_weighted_loo_match_oracle(b):
    gid, R, W = b
    o, off, inv = e5.csr(gid)
    assert np.allclose(e1.loo_mean(R[o], off)[inv], o_loo(R, gid), atol=1e-14, rtol=0)
    assert np.allclose(e1.weighted_loo(R[o], W[o], off)[inv], o_wloo(R, W, gid), atol=1e-13, rtol=0)


@FAST
@given(batches(), st.sampled_from(FMTS), st.integers(0, 10 ** 6), st.floats(0, 1, width=32))
def test_baselines_bitwise_independent_of_own_sample_all_formats(b, fmt, gi, alt):
    gid, R, W = b
    o, off, inv = e5.csr(gid)
    Rs, Ws = R[o], W[o]
    g = gi % len(Rs)
    R2 = Rs.copy()
    R2[g] = alt
    L = (np.arange(len(Rs)) % 5 + 1).astype(float)
    for f in (lambda r: e1.loo_mean(r, off, fmt=fmt), lambda r: e1.weighted_loo(r, Ws, off, fmt=fmt),
              lambda r: e1.at_risk_baseline(r, L, off, fmt=fmt)):
        assert np.array_equal(f(Rs)[g], f(R2)[g], equal_nan=True)


def o_at_risk(R, L, gid):
    lm = o_loo(R, gid)
    out = np.empty((len(R), int(max(L))))
    for g in range(len(R)):
        for t in range(1, int(max(L)) + 1):
            idx = [h for h in range(len(R)) if h != g and gid[h] == gid[g] and L[h] >= t]
            out[g, t - 1] = sum(R[h] for h in idx) / len(idx) if idx else lm[g]
    return out


@FAST
@given(batches(bmax=5), st.integers(0, 10 ** 6))
def test_e1_at_risk_baseline_matches_oracle(b, seed):
    gid, R, W = b
    L = np.random.default_rng(seed).integers(1, 6, len(R))
    o, off, inv = e5.csr(gid)
    assert np.allclose(e1.at_risk_baseline(R[o], L[o], off)[inv], o_at_risk(R, L, gid), atol=1e-14, rtol=0)


def test_storage_formats_are_representable():
    rng = np.random.default_rng(0)
    sizes = rng.integers(1, 7, 50)
    off = np.r_[0, np.cumsum(sizes)]
    gid = np.repeat(np.arange(50), sizes)
    R, W = rng.random(off[-1]), rng.random(off[-1]) * 10 + 0.1
    for fmt in ("e7", "f7"):
        for x in (e1.loo_mean(R, off, fmt=fmt), e9.advantages(R, gid, W=W, stein=True, fmt=fmt).astype(np.float64),
                  e9.advantages(R, gid, fmt=fmt).astype(np.float64)):
            assert np.array_equal(e1.rn_1_8_7(x).astype(np.float64), x)


# ================================================================================ E5 / E9 advantages
@settings(max_examples=25, deadline=None, suppress_health_check=list(HealthCheck), derandomize=True)
@given(batches(bmin=30, bmax=36, gmax=5, binary=True))
def test_ews_v2_matches_independent_oracle(b):
    gid, R, W = b
    bo = o_ews_v2(R, W, gid)
    assert np.allclose(e9.advantages(R, gid, W=W, stein=True), R - bo, atol=1e-12, rtol=0)
    assert np.allclose(e9.advantages(R, gid, stein=False), R - o_loo(R, gid), atol=1e-14, rtol=0)


@settings(max_examples=15, deadline=None, suppress_health_check=list(HealthCheck), derandomize=True)
@given(batches(bmin=32, bmax=36, gmax=4, binary=True), st.integers(0, 10 ** 6), st.floats(0.0078125, 50, width=32))
def test_ews_v2_bitwise_independent_of_own_reward_and_energy(b, gi, wnew):
    gid, R, W = b
    o, off, inv = e5.csr(gid)
    Rs, Ws = R[o], W[o]
    g = gi % len(Rs)
    base = e5.ews_baseline(Rs, Ws, off)[0][g]
    R2, W2 = Rs.copy(), Ws.copy()
    R2[g], W2[g] = 1.0 - Rs[g], wnew
    assert e5.ews_baseline(R2, W2, off)[0][g] == base


def test_nonfinite_inputs_stay_inside_their_group():
    rng = np.random.default_rng(1)
    gid = np.repeat(np.arange(40), 4)
    R = rng.integers(0, 2, 160).astype(float)
    W = rng.random(160) + 0.5
    for bad_R, bad_W in ((np.nan, None), (np.inf, None), (None, np.nan), (None, np.inf)):
        R2, W2 = R.copy(), W.copy()
        if bad_R is not None:
            R2[5] = bad_R
        if bad_W is not None:
            W2[5] = bad_W
        for stein in (False, True):
            A = e9.advantages(R2, gid, W=W2, stein=stein)
            assert np.all(np.isfinite(A[gid != gid[5]]))


@pytest.mark.parametrize("fmt", FMTS)
def test_degenerate_batches(fmt):
    assert e9.advantages(np.zeros(0), np.zeros(0, int), fmt=fmt).shape == (0,)          # cx3 BUG (fixed): empty csr
    assert np.all(e9.advantages(np.ones(8), np.arange(8), fmt=fmt) == 1.0)             # all G = 1: fill = 0
    gid = np.repeat(np.arange(40), 4)
    for r in (0.0, 1.0):                                                              # all-equal binary rewards: exactly 0
        assert np.all(e9.advantages(np.full(160, r), gid, stein=True, fmt=fmt) == 0.0)
    A = e9.advantages(np.full(160, 0.7), gid, stein=True, fmt=fmt)                   # non-dyadic: rounding residual only
    assert np.all(np.abs(A) <= 4 * 2.0 ** -53)


# ================================================================================ E3 replay and covariance gate
@FAST
@given(st.integers(1, 4), st.lists(st.integers(1, 4), min_size=4, max_size=4), st.integers(0, 7), st.integers(0, 10 ** 6))
def test_replay_adv_only_matches_oracle(B, sizes, nc, seed):
    rng = np.random.default_rng(seed)
    gid = np.repeat(np.arange(B), sizes[:B])
    R = (rng.random(len(gid)) < 0.3).astype(float)
    c_gid, c_R = rng.integers(0, B + 1, nc), rng.choice([0.0, 0.5, 1.0], nc)
    c_age = rng.permutation(nc).astype(float)
    c_j = np.where(rng.random(nc) < 0.3, np.nan, rng.random(nc))
    A0 = rng.standard_normal(len(gid))
    Ai = e3.replay(A0, R, gid, c_gid, c_R, c_age=c_age, c_jhat=c_j, allow_graded=True)[0]   # oracle has no graded guard
    assert np.allclose(Ai, o_replay_adv_only(A0, R, gid, c_gid, c_R, c_age, c_j), atol=1e-15, rtol=0)


@FAST
@given(st.integers(1, 4), st.integers(1, 9), st.sampled_from([0.1, 0.25, 0.5, 1.0]), st.booleans(), st.integers(0, 10 ** 6),
       st.sampled_from(["nat", "batchcov"]))
def test_cov_gate_matches_oracle_with_ties_and_masked_pads(r, c, frac, ties, seed, stat):
    rng = np.random.default_rng(seed)
    coef, lp, H = rng.standard_normal((r, c)), -3 * rng.random((r, c)), rng.random((r, c))
    if ties:
        coef, lp = np.round(coef), np.round(lp)
    mask = rng.random((r, c)) < 0.8
    out, det = e3.cov_gate(coef, lp, H, mask=mask, fraction=frac, stat=stat, on=True)
    assert np.array_equal(det, o_cov_gate(coef, lp, H, mask, frac, stat))
    assert np.array_equal(out, np.where(det, 0.0, coef))
    lp_pad = np.where(mask, lp, -np.inf)                       # cx3 BUG (fixed): -inf pads poisoned the batch mean
    assert np.array_equal(e3.cov_gate(coef, lp_pad, H, mask=mask, fraction=frac, stat=stat, on=True)[1], det)


def test_cov_gate_off_is_identity():
    x = np.arange(6.0).reshape(2, 3)
    out, det = e3.cov_gate(x, -np.ones((2, 3)), np.ones((2, 3)))
    assert out is x and not det.any()


# ================================================================================ E2 trees, RB weights, entropy
seq_lists = st.lists(st.lists(st.integers(0, 1), min_size=0, max_size=3), min_size=1, max_size=5)


@FAST
@given(seq_lists, st.integers(0, 10 ** 6))
def test_token_advantages_and_tree_td_match_oracles(seqs, seed):
    R = np.random.default_rng(seed).integers(0, 2, len(seqs)).astype(float)
    tr = e2.build_radix(seqs)
    ta = e2.token_advantages(tr, R)                            # cx3 BUG (fixed): all-empty sequences crashed
    T = max([len(s) for s in seqs] + [1])
    assert np.allclose(ta[:, :T], o_token_adv(seqs, R), atol=1e-14, rtol=0)
    if all(len(s) > 0 for s in seqs):
        cf, cr, (pg, pv, Af, Ar) = e9.tree_td(tr.parent, tr.leaf, R)
        to = o_token_adv(seqs, R, include_enders=True)         # e9 counts samples ENDING at a node (STOP = action)
        for g, s in enumerate(seqs):
            for t in range(len(s)):
                v = tr.node_of[g, t]
                k = np.nonzero((pg == g) & (pv == v))[0]
                assert len(k) == 1
                first = t == tr.depth[tr.parent[v]]
                assert abs((Af if first else Ar)[k[0]] - to[g, t]) < 1e-14


@FAST
@given(st.lists(st.floats(1e-3, 0.3), min_size=1, max_size=3), st.integers(0, 4))
def test_rb_weights_match_bruteforce(p, extra):
    G = len(p) + extra
    assert np.allclose(e2.rb_weights(np.log(p), G), o_rb(p, G), atol=1e-13, rtol=0)


def test_rb_weights_large_G_finite_or_raises():
    # cx3 BUG (fixed): silent NaN inside the documented range (k = 3, G = 1092)
    w = e2.rb_weights(np.array([0.0, -1.0, -2.0]), 1092)
    assert np.all(np.isfinite(w)) and abs(w.sum() - 1) < 1e-12
    r = 1 / (1 + math.exp(-1.0))
    assert abs(e2.rb_weights(np.array([0.0, -1.0]), 1983)[0] - r) < 1e-12   # (r - r^G)/(1 - r^G - (1-r)^G) ~ r
    with pytest.raises(ValueError):
        e2.rb_weights(np.array([0.0, -1.0]), 5000)


@FAST
@given(st.lists(st.floats(-60, 60, width=32), min_size=1, max_size=12), st.sampled_from(["b64", "b32", "f7"]))
def test_entropy_relative_error_bound(z, fmt):
    store, op = e1.fmt_ops(fmt)
    zs = store(np.array(z))
    H = e2.entropy_from_logits(np.array(z)[None], fmt=fmt)[0]
    i = int(np.argmax(zs))
    t = op(zs - zs[i])                                         # the computed t^ (the bound is relative to H(t^))
    e = np.exp(np.delete(t, i).astype(np.float64))
    r, w = e.sum(), (e * -np.delete(t, i)).sum()
    Hex = math.log1p(r) + w / (1 + r)
    u = {"b64": 2.0 ** -53, "b32": 2.0 ** -24, "f7": 2.0 ** -8}[fmt]
    cf = {"b64": 2, "b32": 4, "f7": 1}[fmt]
    n = 2 * math.ceil(math.log2(max(len(z) - 1, 1))) + 2 * cf + 4
    if Hex > 1e-25:
        assert abs(H - Hex) <= (n * u / (1 - n * u)) * Hex + 4e-16 * Hex   # + slack for the binary64 reference itself
    else:
        assert H >= 0


def test_entropy_edge_cases():
    assert e2.entropy_from_logits(np.array([[0.0, -np.inf, -np.inf]]))[0] == 0.0     # masked logits
    assert e2.entropy_from_logits(np.array([[3.0]]))[0] == 0.0
    assert e2.entropy_from_logits(np.array([[-np.inf, -np.inf, -np.inf]]))[0] == 0.0  # cx3 hazard (fixed): fully masked row
    assert abs(e2.entropy_from_logits(np.zeros((1, 4)))[0] - math.log(4)) < 1e-15


def test_seq_logratio_ignores_masked_pads():
    # cx3 BUG (fixed): -inf / NaN log-probs at masked pads made ell NaN for the whole sequence
    lp_new = np.array([[-0.1, -0.2, -np.inf]], np.float32)
    lp_old = np.array([[-0.15, -0.1, -np.inf]], np.float32)
    ell = e3.seq_logratio(lp_new, lp_old, np.array([[1, 1, 0]], np.float32))
    assert np.isfinite(ell).all() and abs(float(ell[0]) + 0.05) < 1e-6
    lp_nan = np.where(np.isinf(lp_new), np.nan, lp_new).astype(np.float32)
    assert abs(float(e3.seq_logratio(lp_nan, lp_nan * 0 + lp_old, np.array([[1, 1, 0]], np.float32))[0]) + 0.05) < 1e-6
