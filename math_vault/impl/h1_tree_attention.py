"""H1 part 2 -- tree attention (sink, sliding window, shared-KV) + branch-weighted MoE router over radix trees (numpy, single head).

Tree layout (same convention as A3): nodes v = 0..n-1, parent[v] < v or -1 (a forest is allowed), lens[v] = L_v >= 0
tokens (0-length and short edges allowed), ends[v] = weight of the sequences ending at v (default 1 at leaves, 0 else).
Per-token arrays live in a POOL: node v owns rows start[v] : start[v]+L_v.  off[v] = path position of v's first token.
idx[v] = pool rows of the root-to-v path (length off[v]+L_v): the page table.  The FLATTENED model is one independent
sequence per node with ends[v] != 0, made of pool rows idx[v] (Tree.flatten builds it as a chain forest).
w[v] = sum of end weights in subtree(v) (branch weight); m[v] = number of sequences through v (multiplicity).

Exactness contract (see notes/coord1/ALG-H1.md):
 * attn_fwd: every query runs the online softmax over its path keys in ABSOLUTE-POSITION-ALIGNED key blocks [jB,(j+1)B);
   with det=True every row is computed by a fixed op sequence independent of the batch, so tree outputs are BITWISE equal
   to the flattened ones (any dtype).  blocking="segment" (blocks restart at every tree edge) is NOT bitwise-compatible.
 * attn_bwd takes PATH-SUMMED output cotangents  dO[t] = sum_{sequences pi through t} dO_pi[t]  (branch-weighted loss:
   w[node(t)] * dl_t/do_t) and returns the gradient of the flattened loss w.r.t. the shared q, k, v and sink logit s.
 * router_stats: top-k load counters / importance / aux + z-loss over the flattened batch, weighting node tokens by w.
"""
import math
import numpy as np


class Tree:
    def __init__(self, parent, lens, ends=None):
        p, L = np.asarray(parent, dtype=np.int64), np.asarray(lens, dtype=np.int64)
        n = len(p)
        assert all(p[v] < v for v in range(n)) and (L >= 0).all()
        nchild = np.bincount(p[p >= 0], minlength=n)
        self.parent, self.lens, self.n = p, L, n
        self.ends = np.asarray((nchild == 0) if ends is None else ends, dtype=np.float64)
        self.start = np.concatenate([[0], np.cumsum(L)[:-1]]).astype(np.int64)
        self.U = int(L.sum())
        self.off = np.zeros(n, dtype=np.int64)
        self.idx, self.path = [None] * n, [None] * n
        for v in range(n):
            own = np.arange(self.start[v], self.start[v] + L[v])
            if p[v] < 0:
                self.idx[v], self.path[v] = own, [v]
            else:
                self.off[v] = self.off[p[v]] + L[p[v]]
                self.idx[v], self.path[v] = np.concatenate([self.idx[p[v]], own]), self.path[p[v]] + [v]
        self.w, self.m = self.ends.copy(), (self.ends != 0).astype(np.int64)
        for v in range(n - 1, -1, -1):
            if p[v] >= 0:
                self.w[p[v]] += self.w[v]
                self.m[p[v]] += self.m[v]
        self.node_of = np.repeat(np.arange(n), L)                       # pool row -> node
        self.pos = np.arange(self.U) - self.start[self.node_of] + self.off[self.node_of]  # pool row -> path position

    def flatten(self):
        """Flattened model as a chain forest; returns (Tree, rows): flat pool row i is a copy of tree pool row rows[i]."""
        seq = [v for v in range(self.n) if self.ends[v] != 0]
        rows = np.concatenate([self.idx[v] for v in seq]) if seq else np.zeros(0, np.int64)
        return Tree([-1] * len(seq), [len(self.idx[v]) for v in seq], self.ends[seq]), rows


def radix_tree(seqs):
    """Compressed trie (radix tree) of token-id sequences -> (Tree, pool token ids). Root is an empty node."""
    ch, tok, end = [{}], [None], [0]
    for s in seqs:
        u = 0
        for t in s:
            if t not in ch[u]:
                ch[u][t] = len(tok)
                ch.append({}), tok.append(t), end.append(0)
            u = ch[u][t]
        end[u] += 1
    parent, lens, ends, toks, stack = [-1], [0], [end[0]], [], [(c, 0) for c in ch[0].values()][::-1]
    while stack:
        c, pv = stack.pop()
        seg = [tok[c]]
        while len(ch[c]) == 1 and end[c] == 0:
            c = next(iter(ch[c].values()))
            seg.append(tok[c])
        parent.append(pv), lens.append(len(seg)), ends.append(end[c]), toks.extend(seg)
        stack.extend([(g, len(parent) - 1) for g in ch[c].values()][::-1])
    return Tree(parent, lens, ends), np.asarray(toks, dtype=np.int64)


# ------------------------------------------------------------------------------------------- attention kernels
def _blocks(T, v, lo, hi, Bk, blocking):
    if blocking == "aligned":                                  # absolute path positions: same blocks as flattened
        return [(max(j, lo), min(j + Bk, hi)) for j in range(lo - lo % Bk, hi, Bk)]
    out = []                                                   # "segment": blocks restart at every tree edge
    for u in T.path[v]:
        a, b = max(T.off[u], lo), min(T.off[u] + T.lens[u], hi)
        out += [(j, min(j + Bk, b)) for j in range(a, b, Bk)]
    return out


def _chunks(T, Bq):
    for v in range(T.n):
        for a in range(0, T.lens[v], Bq):
            b = min(a + Bq, T.lens[v])
            yield v, slice(T.start[v] + a, T.start[v] + b), T.off[v] + np.arange(a, b)


def _mask(tq, j0, j1, W):
    pos = np.arange(j0, j1)
    msk = pos <= tq[:, None]
    return msk & (pos > tq[:, None] - W) if W is not None else msk


def _scores(Q, K, det):                     # det: S_ij = (..((q_i0 k_j0 + q_i1 k_j1) + ...) -- row-independent
    if not det:
        return Q @ K.T
    S = Q[:, :1] * K[:, 0]
    for c in range(1, Q.shape[1]):
        S = S + Q[:, c:c + 1] * K[:, c]
    return S


def _rowsum(P, det):
    if not det:
        return P.sum(1)
    r = P[:, 0]
    for j in range(1, P.shape[1]):
        r = r + P[:, j]                     # masked entries are exact +0 (P >= 0): exact no-ops
    return r


def _pv(P, msk, V, det):
    if not det:
        return P @ V
    acc = np.zeros((P.shape[0], V.shape[1]), dtype=np.result_type(P, V))
    for j in range(P.shape[1]):             # sequential, masked keys skipped (keeps the sign of zero too)
        acc = np.where(msk[:, j:j + 1], acc + P[:, j:j + 1] * V[j], acc)
    return acc


@np.errstate(invalid="ignore")              # no-sink rows with no key yet: -inf - -inf in discarded lanes
def attn_fwd(T, q, k, v, s, W=None, Bk=64, Bq=64, det=False, blocking="aligned"):
    """Sink-anchored causal (optionally sliding-window W) attention over the tree.
    p_tj = exp(q_t.k_j/sqrt d) / (exp(s) + sum_j' exp(q_t.k_j'/sqrt d)), keys j in the window on t's own path.
    q, k: [U, d]; v: [U, dv] pool arrays; s: scalar sink logit (-inf = no sink).  Returns o [U, dv], lse [U]
    (lse includes the sink).  Online softmax state (m, l, acc) starts at the sink: m = s, l = 1, acc = 0."""
    dt = np.result_type(q, k, v, s)
    rdt = np.zeros((), dt).real.dtype
    sc = rdt.type(1.0 / math.sqrt(q.shape[1]))
    o, lse = np.zeros((T.U, v.shape[1]), dt), np.zeros(T.U, dt)
    for nd, r, tq in _chunks(T, Bq):
        Q, nq = q[r] * sc, len(tq)
        m = np.full(nq, np.real(s), dtype=rdt)
        l = np.zeros(nq, dt) if np.isneginf(np.real(s)) else np.full(nq, np.exp(s - np.real(s)), dt)
        acc = np.zeros((nq, v.shape[1]), dt)
        lo = 0 if W is None else max(0, int(tq[0]) - W + 1)
        for j0, j1 in _blocks(T, nd, lo, int(tq[-1]) + 1, Bk, blocking):
            ids, msk = T.idx[nd][j0:j1], _mask(tq, j0, j1, W)
            act = msk.any(1)
            if not act.any():
                continue
            S = np.where(msk, _scores(Q, k[ids], det), -np.inf)
            mn = np.where(act, np.maximum(m, S.real.max(1)), m)
            a = np.exp(np.where(act, m - mn, 0))                  # inactive rows: exact no-op (a = 1)
            P = np.where(msk, np.exp(S - mn[:, None]), 0)
            l = np.where(act, l * a + _rowsum(P, det), l)
            acc = np.where(act[:, None], acc * a[:, None] + _pv(P, msk, v[ids], det), acc)
            m = mn
        o[r], lse[r] = acc / l[:, None], m + np.log(l)
    return o, lse


def attn_bwd(T, q, k, v, s, o, lse, dO, W=None, Bk=64, Bq=64):
    """Exact reverse mode of attn_fwd.  dO must be the PATH-SUMMED cotangent.  Returns dq, dk, dv, ds.
    dS_tj = p_tj (dO_t.v_j - D_t), D_t = dO_t.o_t;  ds = -sum_t p_t,sink D_t,  p_t,sink = exp(s - lse_t).
    dk, dv of an ancestor key accumulate the contributions of ALL descendant queries (scatter into the pool)."""
    sc = 1.0 / math.sqrt(q.shape[1])
    dq, dk, dv, ds = np.zeros_like(q), np.zeros_like(k), np.zeros_like(v), 0.0
    for nd, r, tq in _chunks(T, Bq):
        Q, G, ls = q[r] * sc, dO[r], lse[r]
        D = (G * o[r]).sum(1)
        ds -= np.sum(np.exp(s - ls) * D)
        lo = 0 if W is None else max(0, int(tq[0]) - W + 1)
        for j0, j1 in _blocks(T, nd, lo, int(tq[-1]) + 1, Bk, "aligned"):
            ids, msk = T.idx[nd][j0:j1], _mask(tq, j0, j1, W)
            P = np.exp(np.where(msk, Q @ k[ids].T - ls[:, None], -np.inf))
            dv[ids] += P.T @ G
            dS = P * (G @ v[ids].T - D[:, None])
            dq[r] += sc * (dS @ k[ids])
            dk[ids] += dS.T @ Q
    return dq, dk, dv, ds


# ------------------------------------------------------------------------------------------- MoE router
def exact_wsum(wt, X):
    """Correctly rounded sum_t wt_t X_te per column (order-independent => bitwise equal for tree/flat/any sharding).
    Exact if wt is integral, |wt| <= 2^26, and each X is 0 or normal with |X| < 2^996: the Veltkamp split gives
    26-bit hi and lo, so wt*hi and wt*lo are exact binary64 products and math.fsum rounds the exact sum once."""
    c = 134217729.0 * X
    hi = c - (c - X)
    lo = X - hi
    return np.array([math.fsum(np.concatenate([wt * hi[:, e], wt * lo[:, e]])) for e in range(X.shape[1])])


def router_stats(T, z, k, lam_aux=1.0, lam_z=0.0, exact=False):
    """Top-k routing over the FLATTENED batch evaluated on the tree (node tokens weighted by T.w).
    z: [U, E] router logits.  f_e = c_e / (k N), P_e = I_e / N, aux = E sum_e f_e P_e, zloss = sum_t w_t lse_t^2 / N,
    N = sum_t w_t.  dz = d(lam_aux aux + lam_z zloss)/dz with f treated as constant (top-k is piecewise constant)."""
    wt = T.w[T.node_of]
    E = z.shape[1]
    top = np.argsort(-z.real, axis=1, kind="stable")[:, :k]    # ties -> lower expert index
    integral = np.all(wt == np.round(wt))
    c = np.zeros(E, np.int64 if integral else np.float64)
    np.add.at(c, top, (wt.astype(np.int64) if integral else wt)[:, None])
    N = wt.sum()
    zm = z.real.max(1, keepdims=True)
    ez = np.exp(z - zm)
    Zs = ez.sum(1, keepdims=True)
    pi, lse = ez / Zs, (zm + np.log(Zs))[:, 0]
    imp = exact_wsum(wt, pi) if exact else wt @ pi
    f, P = c / (k * N), imp / N
    aux, zl = E * (f @ P), (wt * lse ** 2).sum() / N
    dz = (lam_aux * (E / N) * wt[:, None] * pi * (f[None, :] - (pi @ f)[:, None])
          + lam_z * (2.0 / N) * (wt * lse)[:, None] * pi)
    return dict(top=top, counts=c, importance=imp, f=f, P=P, aux=aux, zloss=zl, loss=lam_aux * aux + lam_z * zl, dz=dz)


# ------------------------------------------------------------------------------------------- cost model + guard
def _F(n, W):                        # sum_{t=0}^{n-1} min(t+1, W): (query,key) pairs of positions 0..n-1
    if W is None or n <= W:
        return n * (n + 1) // 2
    return W * (W + 1) // 2 + (n - W) * W


def cost(T, W=None, D=4096, H=32, dh=128, nkv=8, F=14336, bytes_kv=2, train=True):
    """Per layer.  Attention core 4*H*dh flops/pair fwd (+10*H*dh bwd incl. recompute of S); linear (QKV, O, SwiGLU
    MLP) 2*params flops/token fwd (+4*params bwd).  Flattened = every node counted m_v times (PROVED identity:
    flat - tree = sum_v (m_v - 1) c_v).  kv = KV-cache bytes; gather = ancestor KV rows each node must read."""
    nparam = D * H * dh + 2 * D * nkv * dh + H * dh * D + 3 * D * F
    ca, cl = (14 if train else 4) * H * dh, (6 if train else 2) * nparam
    c = np.array([cl * int(T.lens[v]) + ca * (_F(int(T.off[v] + T.lens[v]), W) - _F(int(T.off[v]), W))
                  for v in range(T.n)], dtype=np.float64)
    kvrow = 2 * nkv * dh * bytes_kv
    gather = sum(min(int(T.off[v]), W - 1 if W else int(T.off[v])) for v in range(T.n) if T.lens[v] > 0)
    return dict(tree=c.sum(), flat=(T.m * c).sum(), kv_tree=kvrow * T.U, kv_flat=kvrow * int((T.m * T.lens).sum()),
                gather_rows=gather, gather_bytes=kvrow * gather, c_tok=cl)


def plan(T, W=None, node_overhead_tokens=128, **kw):
    """Zero-regression guard: run the tree engine only if the PROVED saving sum_v (m_v - 1) c_v exceeds an overhead
    charge of node_overhead_tokens token-equivalents of linear work per EXTRA kernel segment (tree nodes with tokens
    minus flattened sequences; covers launch + page-table indirection).  A chain (B = 1) saves 0 => 'flat'."""
    cst = cost(T, W, **kw)
    extra = max(0, int((T.lens > 0).sum()) - int((T.ends != 0).sum()))
    return ("tree" if cst["flat"] - cst["tree"] > node_overhead_tokens * cst["c_tok"] * extra else "flat"), cst
