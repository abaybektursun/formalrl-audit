"""H1: shared-prefix (radix-tree) engine — every token of a branched rollout tree is computed once; branches continue from
cached boundary states; the backward sums branch cotangents into the shared prefix. Exact: tree == flattened per-path.

Part 1 (this file): Mamba-type block = depthwise causal conv (K taps, SiLU) over the xBC channels + the 1-semiseparable
scan of impl/a8_tiled_semisep_scan.py. Fork points L_P are arbitrary (not multiples of the chunk C): a child starts
from (conv window = last K-1 xBC rows of its root path, SSM state H of its parent) — windows may span several short
ancestors.  Segment ids (packed documents) mask conv taps and reset the scan, also across a fork.
Tree: nodes = list of dicts {parent (-1 = root), xbc (L, Dc), dt (L, H), seg (L,), ybar (L, H, P) for the backward};
parents precede children; L may be 0.  For a loss summed over root-to-leaf paths, pass ybar_n = w_n * dl/dy_n with
w_n = branch_weights(nodes)[n] (number of leaves below n): the tree backward then equals the flattened backward.
Part 2 (impl/h1_tree_attention.py, re-exported here): Tree/radix_tree pool layout, sink + sliding-window (+ shared-KV)
attention with a bitwise tree == flattened forward (aligned key blocks, det=True), path-summed backward, branch-weighted
top-k router counters/aux/z-loss, cost model and the zero-regression guard plan().  nodes_from_tree() runs the Mamba
block on the same Tree/pool arrays (forests and internal sequence ends included: weights T.w).
"""
import numpy as np

from a3_short_conv import conv_bwd, conv_fwd
from a8_tiled_semisep_scan import ssd_backward, ssd_forward
from h1_tree_attention import Tree, attn_bwd, attn_fwd, cost, exact_wsum, plan, radix_tree, router_stats  # noqa: F401


def branch_weights(nodes):
    """w_n = number of leaves in the subtree of n (multiplicity of node n's tokens in the flattened batch)."""
    kids = [[] for _ in nodes]
    for i, n in enumerate(nodes):
        if n["parent"] >= 0:
            kids[n["parent"]].append(i)
    w = [0] * len(nodes)
    for i in range(len(nodes) - 1, -1, -1):
        w[i] = 1 if not kids[i] else sum(w[j] for j in kids[i])
    return np.array(w)


def window_refs(nodes, i, K, X0len):
    """References (node, row) of the last K-1 xbc rows on the root path ending at node i's parent; ('X0', r) pads."""
    out, cur = [], nodes[i]["parent"]
    while len(out) < K - 1 and cur >= 0:
        for j in range(len(nodes[cur]["xbc"]) - 1, -1, -1):
            out.append((cur, j))
            if len(out) == K - 1:
                break
        cur = nodes[cur]["parent"]
    ntok = len(out)
    out += [("X0", K - 2 - (m - ntok)) for m in range(ntok, K - 1)]
    return out[::-1]


def _split(u, H, P, G, N):
    T = u.shape[0]
    return u[:, :H * P].reshape(T, H, P), u[:, H * P:H * P + G * N].reshape(T, G, N), u[:, H * P + G * N:].reshape(T, G, N)


def mamba_tree_forward(prm, nodes, X0=None, seg0=None, h0=None, eng="fp64"):
    """prm: w (K,Dc), cb (Dc,), A_log, dt_bias, D (H,), dims H,P,G,N, dt_min, dt_max. Returns per-node y, cache."""
    K, H, P, G, N = prm["w"].shape[0], prm["H"], prm["P"], prm["G"], prm["N"]
    Dc = prm["w"].shape[1]
    X0 = np.zeros((K - 1, Dc)) if X0 is None else X0
    seg0 = np.zeros(K - 1, int) if seg0 is None else seg0
    h0 = np.zeros((H, N, P)) if h0 is None else h0
    ys, cache, fin = [], [], []
    for i, n in enumerate(nodes):
        refs = window_refs(nodes, i, K, K - 1)
        Wx = np.array([X0[r] if a == "X0" else nodes[a]["xbc"][r] for a, r in refs]).reshape(K - 1, Dc)
        Ws = np.array([seg0[r] if a == "X0" else nodes[a]["seg"][r] for a, r in refs], int)
        p = n["parent"]
        last_seg = (nodes[p]["seg"][-1] if len(nodes[p]["seg"]) else cache[p]["last_seg"]) if p >= 0 else seg0[-1]
        hin = h0 if p < 0 else fin[p]
        cont = len(n["seg"]) == 0 or n["seg"][0] == last_seg          # a segment change at the fork resets the state
        if len(n["xbc"]) == 0:
            ys.append(np.zeros((0, H, P))); fin.append(hin)
            cache.append(dict(refs=refs, Wx=Wx, Ws=Ws, last_seg=last_seg, empty=True, cont=True)); continue
        u, v = conv_fwd(prm["w"], prm["cb"], n["xbc"], Wx, n["seg"], Ws)
        x, B, C = _split(u, H, P, G, N)
        y, hT, ctx = ssd_forward(x, n["dt"], prm["A_log"], B, C, n["seg"], prm["dt_bias"], prm["D"],
                                 hin if cont else 0 * hin, prm["dt_min"], prm["dt_max"], eng=eng)
        ys.append(y); fin.append(hT)
        cache.append(dict(refs=refs, Wx=Wx, Ws=Ws, ctx=ctx, last_seg=n["seg"][-1], empty=False, cont=cont))  # v not kept
    return ys, dict(nodes=nodes, cache=cache, X0=X0, seg0=seg0, prm=prm, fin=fin)


def mamba_tree_backward(st, hfin_bars=None):
    """Exact backward of mamba_tree_forward for per-node output cotangents nodes[n]['ybar'] (and optional cotangents of
    the leaves' final states). Children are processed before parents: a parent's final-state cotangent is the sum of
    its children's h0 cotangents; window cotangents are scattered to the ancestor rows they came from."""
    nodes, cache, prm = st["nodes"], st["cache"], st["prm"]
    H, P, G, N = prm["H"], prm["P"], prm["G"], prm["N"]
    gx = [np.zeros_like(n["xbc"], dtype=float) for n in nodes]
    gdt = [np.zeros_like(n["dt"], dtype=float) for n in nodes]
    hbar = [np.zeros((H, N, P)) if hfin_bars is None or hfin_bars[i] is None else hfin_bars[i].copy()
            for i in range(len(nodes))]
    gX0, gh0 = np.zeros_like(st["X0"], dtype=float), np.zeros((H, N, P))
    gp = {k: np.zeros_like(prm[k], dtype=float) for k in ("w", "cb", "A_log", "dt_bias", "D")}
    for i in range(len(nodes) - 1, -1, -1):
        n, c, p = nodes[i], cache[i], nodes[i]["parent"]
        if c["empty"]:
            h_in_bar = hbar[i]
        else:
            g = ssd_backward(n["ybar"], c["ctx"], hfin_bar=hbar[i])
            ubar = np.concatenate([g["x"].reshape(len(n["xbc"]), -1), g["B"].reshape(len(n["xbc"]), -1),
                                   g["C"].reshape(len(n["xbc"]), -1)], 1)
            xb, Wb, wb, cbb = conv_bwd(prm["w"], n["xbc"], c["Wx"], n["seg"], c["Ws"], None, ubar, cb=prm["cb"])
            gx[i] += xb; gdt[i] += g["dt"]
            for k, val in (("w", wb), ("cb", cbb), ("A_log", g["A_log"]), ("dt_bias", g["dt_bias"]), ("D", g["D"])):
                gp[k] += val
            for (a, r), row in zip(c["refs"], Wb):
                if a == "X0":
                    gX0[r] += row
                else:
                    gx[a][r] += row
            h_in_bar = g["h0"] if c["cont"] else 0 * g["h0"]
        if p >= 0:
            hbar[p] += h_in_bar
        else:
            gh0 += h_in_bar
    return dict(xbc=gx, dt=gdt, X0=gX0, h0=gh0, **gp)


def nodes_from_tree(T, xbc, dt, seg, ybar=None):
    """Mamba-block node list from an attention-engine Tree and pool arrays (rows T.start[v] : T.start[v] + T.lens[v]).
    ybar (pool, optional) should be path-summed / branch-weighted, e.g. T.w[T.node_of][:, None, None] * g."""
    out = []
    for v in range(T.n):
        r = slice(int(T.start[v]), int(T.start[v] + T.lens[v]))
        out.append(dict(parent=int(T.parent[v]), xbc=xbc[r], dt=dt[r], seg=np.asarray(seg[r], int),
                        **({} if ybar is None else dict(ybar=ybar[r]))))
    return out
