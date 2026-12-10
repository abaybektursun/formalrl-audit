"""Test support for H1: random trees, a dense flattened attention reference, and a tiny 2-layer model
(layer 1: sink attention; layer 2: SHARED-KV stage reusing layer-1 K,V with its own queries/sink/window; top-k router
with aux + z loss on the output).  The same model code runs on a tree and on its flattened chain forest."""
import numpy as np
from h1_tree_attention import Tree, attn_fwd, attn_bwd, router_stats


def random_tree(rng, n=12, maxlen=6, p_zero=0.25, forest=False):
    parent = [-1]
    for v in range(1, n):
        parent.append(-1 if (forest and rng.random() < 0.15) else int(rng.integers(0, v)))
    lens = [0 if rng.random() < p_zero else int(rng.integers(1, maxlen + 1)) for _ in range(n)]
    nchild = np.bincount([p for p in parent if p >= 0], minlength=n)
    ends = [(int(rng.integers(1, 4)) if nchild[v] == 0 else int(rng.random() < 0.2)) for v in range(n)]
    for v in range(n):                      # a sequence must contain >= 1 token
        if ends[v] and len(Tree(parent, lens).idx[v]) == 0:
            lens[v] = 1
    return Tree(parent, lens, ends)


def dense_ref(q, k, v, s, W=None):
    """Two-pass softmax with sink on ONE sequence (independent of the engine).  Returns o, lse."""
    n, d = q.shape
    S = (q @ k.T) / np.sqrt(d)
    t, j = np.arange(n)[:, None], np.arange(n)[None, :]
    msk = (j <= t) & ((j > t - W) if W is not None else True)
    S = np.where(msk, S, -np.inf)
    M = np.maximum(S.max(1), s)
    e = np.exp(S - M[:, None])
    Z = np.exp(s - M) + e.sum(1)
    return (e / Z[:, None]) @ v, M + np.log(Z)


def init_params(rng, D=6, d=4, E=6, dt=np.float64):
    g = lambda *sh: (rng.standard_normal(sh) / np.sqrt(sh[0])).astype(dt)
    return dict(Wq1=g(D, d), Wk=g(D, d), Wv=g(D, d), Wo1=g(d, D), Wq2=g(D, d), Wo2=g(d, D), Wr=g(D, E),
                s1=dt(0.3), s2=dt(-0.5))


def model_loss(T, X, prm, C, cfg, want_grad=True):
    """Loss = sum_t <C_t, H2_t> + (gam/2) sum_t w_t |H2_t|^2 + lam_aux aux + lam_z zloss.
    C must be PATH-SUMMED per pool row (flattened per-copy coefficients scatter-added with their sequence weight)."""
    W1, W2, Bk, k = cfg["W1"], cfg["W2"], cfg["Bk"], cfg["k"]
    wt = T.w[T.node_of]
    Q1, K, V = X @ prm["Wq1"], X @ prm["Wk"], X @ prm["Wv"]
    O1, l1 = attn_fwd(T, Q1, K, V, prm["s1"], W1, Bk, Bk)
    H1 = X + O1 @ prm["Wo1"]
    Q2 = H1 @ prm["Wq2"]
    O2, l2 = attn_fwd(T, Q2, K, V, prm["s2"], W2, Bk, Bk)       # shared-KV stage
    H2 = H1 + O2 @ prm["Wo2"]
    Z = H2 @ prm["Wr"]
    r = router_stats(T, Z, k, cfg["lam_aux"], cfg["lam_z"])
    loss = np.sum(C * H2) + 0.5 * cfg["gam"] * np.sum(wt[:, None] * H2 * H2) + r["loss"]
    if not want_grad:
        return loss, r
    g = {}
    dH2 = C + cfg["gam"] * wt[:, None] * H2 + r["dz"] @ prm["Wr"].T
    g["Wr"] = H2.T @ r["dz"]
    g["Wo2"], dO2 = O2.T @ dH2, dH2 @ prm["Wo2"].T
    dq2, dk2, dv2, g["s2"] = attn_bwd(T, Q2, K, V, prm["s2"], O2, l2, dO2, W2, Bk, Bk)
    g["Wq2"], dH1 = H1.T @ dq2, dH2 + dq2 @ prm["Wq2"].T
    g["Wo1"], dO1 = O1.T @ dH1, dH1 @ prm["Wo1"].T
    dq1, dk1, dv1, g["s1"] = attn_bwd(T, Q1, K, V, prm["s1"], O1, l1, dO1, W1, Bk, Bk)
    dK, dV = dk1 + dk2, dv1 + dv2
    g["Wq1"], g["Wk"], g["Wv"] = X.T @ dq1, X.T @ dK, X.T @ dV
    g["X"] = dH1 + dq1 @ prm["Wq1"].T + dK @ prm["Wk"].T + dV @ prm["Wv"].T
    return loss, r, g
