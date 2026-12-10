"""Machine verification for THM-A3 (theorems/THM-A3-gated-shortconv-branch-algebra.md).

Gated causal depthwise short convolutions (K in {3,4,5}) with static or dynamic (input-dependent) filters, segment masks
and an initial conv state; exact adjoint; prefix-boundary factorisation and its minimality; radix-tree (branched prefix)
evaluation == flattened paths, forward bitwise and backward with prefix cotangents summed over branches; composition
with the A2 semiseparable scan; (1,8,7)/binary32 bounds; complexity / crossover model for T = 1024..32768.

Run:  OMP_NUM_THREADS=1 python -m pytest verify/test_thm_a3_gated_shortconv_branch_algebra.py -q
"""
import json
import math
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from float_formats import rn_1_8_7  # noqa: E402

sys.path.insert(0, str(HERE.parent / "impl"))
import a3_short_conv as A3I  # noqa: E402

f32 = np.float32
ROOT = HERE.parent
BENCH = ROOT / "benchmarks" / "a3_shortconv"


# ======================================================================================
# 1. Operator
# ======================================================================================
def sig(v):
    return 1.0 / (1.0 + np.exp(-v))


def silu(v):
    return v * sig(v)


def dsilu(v):
    s = sig(v)
    return s * (1 + v * (1 - s))


ACT = {"silu": (silu, dsilu), "id": (lambda v: v, lambda v: np.ones_like(v))}


def make_params(K, D, mode="static", Din=None, act="silu", gate=True, seed=0, dtype=np.float64, zero_trailing=None):
    """mode: 'static' (w: K x D), 'self' (filters from x_t: Wf: KD x D), 'stream' (filters from e_t: Wf: KD x Din)."""
    rng = np.random.default_rng(seed)
    P = dict(K=K, D=D, mode=mode, act=act, gate=gate, bias=rng.normal(0, 0.3, D).astype(dtype))
    if mode == "static":
        P["w"] = rng.normal(0, 0.6, (K, D)).astype(dtype)
        if zero_trailing is not None:                      # zero the last taps of some channels (degenerate filters)
            for c, nz in zero_trailing.items():
                P["w"][K - nz:, c] = 0
    else:
        Din = D if mode == "self" else (Din or 3)
        P["Din"] = Din
        P["Wf"] = (rng.normal(0, 0.5, (K * D, Din)) / math.sqrt(Din)).astype(dtype)
        P["bf"] = rng.normal(0, 0.4, K * D).astype(dtype)
    return P


def filters(P, src, T):
    K, D = P["K"], P["D"]
    if P["mode"] == "static":
        return np.broadcast_to(P["w"], (T, K, D))
    W = np.broadcast_to(P["bf"], (T, K * D)).copy() if T else np.zeros((0, K * D), P["bf"].dtype)
    for d in range(P["Din"]):            # fixed accumulation order: results do not depend on T (bitwise tree == flat)
        W = W + src[:, d:d + 1] * P["Wf"][:, d]
    return W.reshape(T, K, D)


def _ext(P, x, seg, X0, seg0):
    T, D = x.shape
    K = P["K"]
    seg = np.zeros(T, int) if seg is None else np.asarray(seg)
    X0 = np.zeros((K - 1, D), x.dtype) if X0 is None else np.asarray(X0)
    if seg0 is None:
        seg0 = np.full(K - 1, seg[0] if T else 0)
    return seg, np.concatenate([X0.astype(x.dtype), x]), np.concatenate([np.asarray(seg0), seg])


def conv_forward(P, x, z=None, e=None, seg=None, X0=None, seg0=None):
    """y_t = act(v_t) * silu(z_t),  v_t = bias + sum_k [seg_t == seg_{t-k}] w_{t,k} * x_{t-k};  x_{1-K..0} = X0."""
    T, D = x.shape
    K = P["K"]
    seg, xe, se = _ext(P, x, seg, X0, seg0)
    W = filters(P, x if P["mode"] == "self" else e, T)
    v = np.broadcast_to(P["bias"], (T, D)).astype(np.result_type(x, W, P["bias"])).copy()
    for k in range(K):
        idx = np.arange(T) + K - 1 - k
        m = (se[idx] == seg)[:, None]
        v = v + np.where(m, W[:, k, :] * xe[idx], 0)
    a = ACT[P["act"]][0](v)
    y = a * silu(z) if P["gate"] else a
    return y, v


def conv_backward(P, x, ybar, z=None, e=None, seg=None, X0=None, seg0=None):
    """Exact adjoint; recomputes v from x (fused scheme: nothing but the layer inputs is kept)."""
    T, D = x.shape
    K = P["K"]
    seg, xe, se = _ext(P, x, seg, X0, seg0)
    src = x if P["mode"] == "self" else e
    W = filters(P, src, T)
    _, v = conv_forward(P, x, z, e, seg, X0, seg0)
    act, dact = ACT[P["act"]]
    out = {}
    if P["gate"]:
        out["z"] = ybar * act(v) * dsilu(z)
        vbar = ybar * silu(z) * dact(v)
    else:
        vbar = ybar * dact(v)
    xebar = np.zeros_like(xe, dtype=np.result_type(xe, vbar, W))
    Wbar = np.zeros((T, K, D), xebar.dtype)
    for k in range(K):
        idx = np.arange(T) + K - 1 - k
        msk = (se[idx] == seg)[:, None]
        c = np.where(msk, vbar, 0)
        Wbar[:, k] = np.where(msk, vbar * xe[idx], 0)      # select, never 0 * x: a masked row may hold Inf/NaN
        xebar[idx] += c * W[:, k, :]
    out["bias"] = vbar.sum(0)
    out["xs"] = xebar[K - 1:]
    if P["mode"] == "static":
        out["w"] = Wbar.sum(0)
    else:
        Wf_ = Wbar.reshape(T, K * D)
        out["Wf"] = Wf_.T @ src
        out["bf"] = Wf_.sum(0)
        sbar = Wf_ @ P["Wf"]
        if P["mode"] == "self":
            out["xs"] = out["xs"] + sbar
        else:
            out["e"] = sbar
    out["x"] = out.pop("xs")
    out["X0"] = xebar[:K - 1]
    out["vbar"] = vbar
    out["v_recomputed"] = v
    return out


def make_inputs(T, P, seed, nseg=1, dtype=np.float64, X0=True):
    rng = np.random.default_rng(seed)
    D, K = P["D"], P["K"]
    x = rng.normal(0, 1, (T, D)).astype(dtype)
    z = rng.normal(0, 1, (T, D)).astype(dtype) if P["gate"] else None
    e = rng.normal(0, 1, (T, P["Din"])).astype(dtype) if P["mode"] == "stream" else None
    seg = np.sort(rng.integers(0, nseg, T)) if nseg > 1 else np.zeros(T, int)
    X0v = rng.normal(0, 1, (K - 1, D)).astype(dtype) if X0 else None
    ybar = rng.normal(0, 1, (T, D)).astype(dtype)
    return dict(x=x, z=z, e=e, seg=seg, X0=X0v, ybar=ybar)


def loss(P, I):
    y, _ = conv_forward(P, I["x"], I["z"], I["e"], I["seg"], I["X0"])
    return np.sum(y * I["ybar"])


def complex_step(P, I, which, V, h=1e-30):
    Pc = {k: (v.astype(complex) if isinstance(v, np.ndarray) else v) for k, v in P.items()}
    Ic = {k: (v.astype(complex) if isinstance(v, np.ndarray) and v.dtype.kind == "f" else v) for k, v in I.items()}
    if which in Pc:
        Pc[which] = Pc[which] + 1j * h * V
    else:
        Ic[which] = Ic[which] + 1j * h * V
    return float(np.imag(loss(Pc, Ic)) / h)


CASES = [(K, mode, act, gate, nseg) for K in (3, 4, 5) for mode in ("static", "self", "stream")
         for (act, gate) in (("silu", True), ("id", False)) for nseg in (1, 3)]


@pytest.mark.parametrize("K,mode,act,gate,nseg", CASES)
def test_adjoint_matches_complex_step(K, mode, act, gate, nseg):
    """Every cotangent (x, z, e, X0, w | Wf, bf, bias) against complex-step directional derivatives, < 1e-11."""
    P = make_params(K, 5, mode, act=act, gate=gate, seed=K)
    T = 23
    I = make_inputs(T, P, seed=7 * K + nseg, nseg=nseg)
    g = conv_backward(P, I["x"], I["ybar"], I["z"], I["e"], I["seg"], I["X0"])
    rng = np.random.default_rng(1)
    keys = ["x", "X0", "bias"] + (["z"] if gate else []) + (["e"] if mode == "stream" else []) + \
           (["w"] if mode == "static" else ["Wf", "bf"])
    for key in keys:
        base = P[key] if key in P else I[key]
        for _ in range(2):
            V = rng.normal(0, 1, base.shape)
            ref = complex_step(P, I, key, V)
            got = float(np.sum(g[key] * V))
            assert abs(got - ref) <= 1e-11 * max(1.0, abs(ref)), (key, got, ref)


def test_identity_conv_backward_is_exact_on_integers():
    """With identity activation, no gate, static integer filters and integer inputs every intermediate is an integer
    < 2^53: the adjoint must equal the explicit transposed Jacobian exactly (zero difference)."""
    for K in (3, 4, 5):
        rng = np.random.default_rng(K)
        P = make_params(K, 3, "static", act="id", gate=False)
        P["w"] = rng.integers(-4, 5, (K, 3)).astype(float)
        P["bias"] = rng.integers(-3, 4, 3).astype(float)
        T = 11
        x = rng.integers(-5, 6, (T, 3)).astype(float)
        X0 = rng.integers(-5, 6, (K - 1, 3)).astype(float)
        seg = np.array([0] * 4 + [1] * 5 + [2] * 2)
        ybar = rng.integers(-3, 4, (T, 3)).astype(float)
        g = conv_backward(P, x, ybar, seg=seg, X0=X0)
        J = np.zeros((T * 3, T * 3))
        for col in range(T * 3):
            E = np.zeros(T * 3); E[col] = 1
            J[:, col] = (conv_forward(P, E.reshape(T, 3), seg=seg, X0=0 * X0)[0] - P["bias"]).ravel()
        assert np.array_equal(g["x"].ravel(), J.T @ ybar.ravel())


# ======================================================================================
# 2. Prefix-boundary factorisation and minimality
# ======================================================================================
def boundary_state(P, x, seg, X0=None, seg0=None):
    """Last K-1 entries of the extended sequence (X0, x) and their segment ids."""
    K = P["K"]
    seg, xe, se = _ext(P, x, seg, X0, seg0)
    return xe[len(xe) - (K - 1):], se[len(se) - (K - 1):]


@pytest.mark.parametrize("K,mode", [(K, m) for K in (3, 4, 5) for m in ("static", "self", "stream")])
def test_split_at_any_point_is_exact(K, mode):
    """For every split point P (including P < K-1, where the window reaches into X0, and splits at segment
    boundaries): suffix outputs from the boundary state are bitwise equal to the unsplit outputs, and the prefix
    cotangent = prefix-local cotangent + the suffix's K-1 window cotangents."""
    Pm = make_params(K, 4, mode, seed=3)
    T = 17
    I = make_inputs(T, Pm, seed=11, nseg=3)
    y_full, _ = conv_forward(Pm, I["x"], I["z"], I["e"], I["seg"], I["X0"])
    g_full = conv_backward(Pm, I["x"], I["ybar"], I["z"], I["e"], I["seg"], I["X0"])
    sl = lambda a, s: None if a is None else a[s]
    for Ps in range(0, T + 1):
        pre, suf = slice(0, Ps), slice(Ps, T)
        Xb, sb = boundary_state(Pm, I["x"][pre], I["seg"][pre], I["X0"],
                                np.full(K - 1, I["seg"][0]))
        y_suf, _ = conv_forward(Pm, I["x"][suf], sl(I["z"], suf), sl(I["e"], suf), I["seg"][suf], Xb, sb)
        assert np.array_equal(y_suf, y_full[suf])
        g_suf = conv_backward(Pm, I["x"][suf], I["ybar"][suf], sl(I["z"], suf), sl(I["e"], suf), I["seg"][suf], Xb, sb)
        g_pre = conv_backward(Pm, I["x"][pre], I["ybar"][pre], sl(I["z"], pre), sl(I["e"], pre), I["seg"][pre],
                              I["X0"], np.full(K - 1, I["seg"][0]))
        xe_bar = np.concatenate([g_pre["X0"], g_pre["x"]])
        xe_bar[len(xe_bar) - (K - 1):] += g_suf["X0"]
        assert np.allclose(xe_bar[K - 1:], g_full["x"][pre], rtol=0, atol=1e-13)
        assert np.allclose(np.concatenate([xe_bar[:K - 1]]), g_full["X0"], rtol=0, atol=1e-13)
        assert np.allclose(g_suf["x"], g_full["x"][suf], rtol=0, atol=1e-13)
        for key in ("bias",) + (("w",) if mode == "static" else ("Wf", "bf")):
            assert np.allclose(g_pre[key] + g_suf[key], g_full[key], rtol=0, atol=1e-12)


def window_jacobian(P, x_suf, seg_suf, Xb, sb, z=None, e=None):
    """Jacobian of all suffix outputs y with respect to the (K-1) x D boundary window (central differences are exact
    up to rounding for the pre-activation; we use the linear map of v and the diagonal act'/gate factors)."""
    K, D = P["K"], P["D"]
    T = x_suf.shape[0]
    J = np.zeros((T * D, (K - 1) * D))
    _, v0 = conv_forward(P, x_suf, z, e, seg_suf, Xb, sb)
    act, dact = ACT[P["act"]]
    fac = (dact(v0) * (silu(z) if P["gate"] else 1)).ravel()
    for col in range((K - 1) * D):
        E = np.zeros((K - 1) * D); E[col] = 1
        _, v1 = conv_forward(P, x_suf, z, e, seg_suf, Xb + E.reshape(K - 1, D), sb)
        J[:, col] = fac * (v1 - v0).ravel()
    return J


def predicted_rank(P, sb, seg_first):
    """min(r, k*_c) summed over channels: r = window entries in the suffix's first segment, k*_c = last nonzero tap."""
    K, D = P["K"], P["D"]
    r = int(np.sum(np.asarray(sb) == seg_first))
    if P["mode"] == "static":
        kstar = [max([k for k in range(1, K) if P["w"][k, c] != 0], default=0) for c in range(D)]
    else:                       # dynamic: tap k of channel c is live iff its generator row (Wf[kD+c], bf[kD+c]) != 0
        live = lambda k, c: np.any(P["Wf"][k * D + c] != 0) or P["bf"][k * D + c] != 0
        kstar = [max([k for k in range(1, K) if live(k, c)], default=0) for c in range(D)]
    return sum(min(r, kc) for kc in kstar)


def test_boundary_state_minimality_rank():
    """Rank of d(all suffix outputs)/d(window) = sum_c min(r, k*_c): (K-1)D generically; smaller exactly when the
    trailing taps of a channel vanish, when a segment boundary lies inside the window, or 0 when the suffix starts a
    new segment. By the block-summary lemma (THM-D1 Lemma 1) no differentiable state of smaller dimension exists."""
    seen = set()
    for K in (3, 4, 5):
        for case in ("generic", "trailing_zero", "seg_in_window", "new_segment", "dynamic", "dynamic_dead_tap"):
            D = 3
            if case == "trailing_zero":
                P = make_params(K, D, "static", seed=K, zero_trailing={0: 1, 2: K - 1})
            elif case in ("dynamic", "dynamic_dead_tap"):
                P = make_params(K, D, "self", seed=K)
                if case == "dynamic_dead_tap":            # generator row of tap K-1, channel 1 is zero
                    P["Wf"][(K - 1) * D + 1] = 0
                    P["bf"][(K - 1) * D + 1] = 0
            else:
                P = make_params(K, D, "static", seed=K)
            rng = np.random.default_rng(K)
            Xb = rng.normal(0, 1, (K - 1, D))
            T = K + 3
            x_suf, z = rng.normal(0, 1, (T, D)), rng.normal(0, 1, (T, D))
            sb = np.zeros(K - 1, int)
            seg_suf = np.zeros(T, int)
            if case == "seg_in_window":
                sb[:1] = -1                                   # oldest window entry from an earlier segment
            if case == "new_segment":
                seg_suf[:] = 1
            J = window_jacobian(P, x_suf, seg_suf, Xb, sb, z=z)
            s = np.linalg.svd(J, compute_uv=False)
            rank = int(np.sum(s > 1e-10 * s[0])) if s[0] > 0 else 0
            assert rank == predicted_rank(P, sb, seg_suf[0]), (K, case, rank)
            seen.add((case, rank == (K - 1) * D))
    assert ("generic", True) in seen and ("trailing_zero", False) in seen and ("new_segment", False) in seen
    assert ("dynamic", True) in seen and ("dynamic_dead_tap", False) in seen


# ======================================================================================
# 3. Radix trees of continuation branches
# ======================================================================================
class Tree:
    """nodes[i] = dict(parent, x, z, e, seg, ybar); parents precede children; root parent = -1."""

    def __init__(self, P, nodes, X0, seg0):
        self.P, self.nodes, self.X0, self.seg0 = P, nodes, X0, seg0
        self.children = {i: [] for i in range(len(nodes))}
        for i, n in enumerate(nodes):
            if n["parent"] >= 0:
                self.children[n["parent"]].append(i)
        self.leaves = [i for i in range(len(nodes)) if not self.children[i]]

    def refs(self, i):
        """Boundary-window references of node i: the last K-1 entries of (X0, path tokens up to its parent)."""
        K = self.P["K"]
        out, cur, ntok = [], self.nodes[i]["parent"], 0
        while len(out) < K - 1 and cur >= 0:
            L = len(self.nodes[cur]["x"])
            for j in range(L - 1, -1, -1):
                out.append((cur, j)); ntok += 1
                if len(out) == K - 1:
                    break
            cur = self.nodes[cur]["parent"]
        while len(out) < K - 1:
            out.append(("X0", K - 2 - (len(out) - ntok)))
        return out[::-1]

    def window(self, i):
        xs, ss = [], []
        for r in self.refs(i):
            if r[0] == "X0":
                xs.append(self.X0[r[1]]); ss.append(self.seg0[r[1]])
            else:
                xs.append(self.nodes[r[0]]["x"][r[1]]); ss.append(self.nodes[r[0]]["seg"][r[1]])
        D = self.P["D"]
        return (np.array(xs).reshape(-1, D) if xs else np.zeros((0, D))), np.array(ss, int)

    def forward(self):
        ys = []
        for i, n in enumerate(self.nodes):
            Xb, sb = self.window(i)
            ys.append(conv_forward(self.P, n["x"], n["z"], n["e"], n["seg"], Xb, sb)[0])
        return ys

    def backward(self):
        P = self.P
        gx = [np.zeros_like(n["x"]) for n in self.nodes]
        gX0 = np.zeros_like(self.X0)
        gp, other = {}, [dict() for _ in self.nodes]
        for i, n in enumerate(self.nodes):
            Xb, sb = self.window(i)
            g = conv_backward(P, n["x"], n["ybar"], n["z"], n["e"], n["seg"], Xb, sb)
            gx[i] += g["x"]
            for k in ("z", "e"):
                if k in g:
                    other[i][k] = g[k]
            for k in ("bias", "w", "Wf", "bf"):
                if k in g:
                    gp[k] = gp.get(k, 0) + g[k]
            for r, row in zip(self.refs(i), g["X0"]):
                if r[0] == "X0":
                    gX0[r[1]] += row
                else:
                    gx[r[0]][r[1]] += row
        return gx, gX0, gp, other

    def path(self, leaf):
        p, cur = [], leaf
        while cur >= 0:
            p.append(cur); cur = self.nodes[cur]["parent"]
        return p[::-1]


def random_tree(P, seed, n_nodes=9, max_len=None, nseg_jump=0.25, dtype=np.float64):
    rng = np.random.default_rng(seed)
    K, D = P["K"], P["D"]
    max_len = K + 1 if max_len is None else max_len
    nodes = []
    for i in range(n_nodes):
        parent = -1 if i == 0 else int(rng.integers(0, i))
        L = int(rng.integers(0, max_len + 1))
        base = 0 if parent < 0 else (nodes[parent]["seg"][-1] if len(nodes[parent]["seg"]) else nodes[parent]["segend"])
        seg = base + np.cumsum(rng.random(L) < nseg_jump)
        nodes.append(dict(parent=parent, x=rng.normal(0, 1, (L, D)).astype(dtype),
                          z=rng.normal(0, 1, (L, D)).astype(dtype) if P["gate"] else None,
                          e=rng.normal(0, 1, (L, P["Din"])).astype(dtype) if P["mode"] == "stream" else None,
                          seg=seg.astype(int), segend=int(seg[-1]) if L else int(base),
                          ybar=rng.normal(0, 1, (L, D)).astype(dtype)))
    X0 = rng.normal(0, 1, (K - 1, D)).astype(dtype)
    return Tree(P, nodes, X0, np.zeros(K - 1, int))


def flat_path_arrays(tr, leaf, field):
    parts = [tr.nodes[i][field] for i in tr.path(leaf)]
    if parts[0] is None:
        return None
    return np.concatenate(parts) if field != "seg" else np.concatenate(parts).astype(int)


@pytest.mark.parametrize("K,mode", [(K, m) for K in (3, 4, 5) for m in ("static", "self", "stream")])
def test_tree_equals_flattened_paths(K, mode):
    """Forward: every node's outputs are BITWISE equal (binary64 and binary32) to the outputs at the same positions of
    every root-to-leaf path through it, although edges have length 0..K+1 (windows span several tree levels).
    Backward: tree cotangents == sum over paths of path cotangents, each node's ybar assigned to one path (< 1e-13)."""
    for dtype in (np.float64, np.float32):
        for seed in range(6):
            P = make_params(K, 3, mode, seed=seed, dtype=dtype)
            tr = random_tree(P, 100 * K + seed, dtype=dtype)
            ys = tr.forward()
            for leaf in tr.leaves:
                path = tr.path(leaf)
                y_flat, _ = conv_forward(P, flat_path_arrays(tr, leaf, "x"), flat_path_arrays(tr, leaf, "z"),
                                         flat_path_arrays(tr, leaf, "e"), flat_path_arrays(tr, leaf, "seg"),
                                         tr.X0, tr.seg0)
                off = 0
                for i in path:
                    L = len(tr.nodes[i]["x"])
                    assert np.array_equal(y_flat[off:off + L], ys[i])
                    off += L
            if dtype is np.float32:
                continue
            gx, gX0, gp, other = tr.backward()
            owner = {}
            for leaf in tr.leaves:
                for i in tr.path(leaf):
                    owner.setdefault(i, leaf)
            fx = [np.zeros_like(n["x"]) for n in tr.nodes]
            fX0, fp = np.zeros_like(tr.X0), {}
            for leaf in tr.leaves:
                path = tr.path(leaf)
                yb = np.concatenate([tr.nodes[i]["ybar"] if owner[i] == leaf else 0 * tr.nodes[i]["ybar"] for i in path])
                g = conv_backward(P, flat_path_arrays(tr, leaf, "x"), yb, flat_path_arrays(tr, leaf, "z"),
                                  flat_path_arrays(tr, leaf, "e"), flat_path_arrays(tr, leaf, "seg"), tr.X0, tr.seg0)
                off = 0
                for i in path:
                    L = len(tr.nodes[i]["x"])
                    fx[i] += g["x"][off:off + L]; off += L
                fX0 += g["X0"]
                for k in ("bias", "w", "Wf", "bf"):
                    if k in g:
                        fp[k] = fp.get(k, 0) + g[k]
            for i in range(len(tr.nodes)):
                assert np.allclose(gx[i], fx[i], rtol=0, atol=1e-13)
            assert np.allclose(gX0, fX0, rtol=0, atol=1e-13)
            for k in fp:
                assert np.allclose(gp[k], fp[k], rtol=0, atol=1e-12)


def test_tree_backward_matches_complex_step():
    """Tree loss sum_nodes <ybar_n, y_n>: tree backward vs complex-step in every node input, the root state X0 and
    the filter parameters (dynamic 'self' filters, SiLU, gate, segments)."""
    K = 4
    P = make_params(K, 3, "self", seed=5)
    tr = random_tree(P, 77, n_nodes=8)
    gx, gX0, gp, _ = tr.backward()
    rng = np.random.default_rng(3)

    def tree_loss(tree):
        return sum(np.sum(y * n["ybar"]) for y, n in zip(tree.forward(), tree.nodes))

    h = 1e-30
    for trial in range(3):
        Vx = [rng.normal(0, 1, n["x"].shape) for n in tr.nodes]
        VX0, VW = rng.normal(0, 1, tr.X0.shape), rng.normal(0, 1, P["Wf"].shape)
        Pc = dict(P); Pc["Wf"] = P["Wf"] + 1j * h * VW
        for k in ("bias", "bf"):
            Pc[k] = P[k].astype(complex)
        nodes_c = [dict(n, x=n["x"] + 1j * h * v, z=n["z"].astype(complex)) for n, v in zip(tr.nodes, Vx)]
        trc = Tree(Pc, nodes_c, tr.X0 + 1j * h * VX0, tr.seg0)
        ref = float(np.imag(tree_loss(trc)) / h)
        got = sum(np.sum(g * v) for g, v in zip(gx, Vx)) + np.sum(gX0 * VX0) + np.sum(gp["Wf"] * VW)
        assert abs(got - ref) <= 1e-11 * max(1, abs(ref))


def test_tree_backward_exact_on_integers():
    """Identity activation, no gate, static integer filters, integer inputs: tree backward == flattened backward
    EXACTLY (every summation order gives the same integers)."""
    K = 5
    P = make_params(K, 2, "static", act="id", gate=False)
    rng = np.random.default_rng(9)
    P["w"] = rng.integers(-3, 4, (K, 2)).astype(float); P["bias"] = np.zeros(2)
    tr = random_tree(P, 5, n_nodes=10, max_len=3)
    for n in tr.nodes:
        n["x"] = rng.integers(-4, 5, n["x"].shape).astype(float)
        n["ybar"] = rng.integers(-4, 5, n["ybar"].shape).astype(float)
    tr.X0 = rng.integers(-4, 5, tr.X0.shape).astype(float)
    gx, gX0, gp, _ = tr.backward()
    # dense Jacobian of the whole tree map: inputs (all node tokens + X0) -> all node outputs
    sizes = [n["x"].size for n in tr.nodes]
    nin = sum(sizes) + tr.X0.size

    def unpack(vec):
        out, off = [], 0
        for n, s in zip(tr.nodes, sizes):
            out.append(vec[off:off + s].reshape(n["x"].shape)); off += s
        return out, vec[off:].reshape(tr.X0.shape)

    yb = np.concatenate([n["ybar"].ravel() for n in tr.nodes])
    grad = np.zeros(nin)
    for col in range(nin):
        E = np.zeros(nin); E[col] = 1
        xs, X0 = unpack(E)
        t2 = Tree(P, [dict(n, x=xx) for n, xx in zip(tr.nodes, xs)], X0, tr.seg0)
        grad[col] = np.sum(np.concatenate([y.ravel() for y in t2.forward()]) * yb)
    gx_ref, gX0_ref = unpack(grad)
    for a, b in zip(gx, gx_ref):
        assert np.array_equal(a, b)
    assert np.array_equal(gX0, gX0_ref)


def tree_cost(Pfx, Lb, B, K, D, macs_per_tok_ch):
    flat = B * (Pfx + Lb) * D * macs_per_tok_ch
    tree = (Pfx + B * Lb) * D * macs_per_tok_ch
    gather = B * (K - 1) * D                                  # boundary-window reads (scalars)
    return dict(flat_macs=flat, tree_macs=tree, ratio=tree / flat, window_scalars=gather)


def test_tree_cost_counts_are_exact():
    """Instrumented token counts of the reference tree evaluation equal (P + B*L_b) vs B*(P + L_b)."""
    K, D = 4, 3
    P = make_params(K, D, "static", seed=1)
    for B, Pfx, Lb in ((2, 7, 3), (4, 5, 2), (8, 9, 1)):
        rng = np.random.default_rng(B)
        nodes = [dict(parent=-1, x=rng.normal(0, 1, (Pfx, D)), z=rng.normal(0, 1, (Pfx, D)), e=None,
                      seg=np.zeros(Pfx, int), ybar=np.zeros((Pfx, D)))]
        for b in range(B):
            nodes.append(dict(parent=0, x=rng.normal(0, 1, (Lb, D)), z=rng.normal(0, 1, (Lb, D)), e=None,
                              seg=np.zeros(Lb, int), ybar=np.zeros((Lb, D))))
        tr = Tree(P, nodes, np.zeros((K - 1, D)), np.zeros(K - 1, int))
        tok_tree = sum(len(n["x"]) for n in tr.nodes)
        tok_flat = sum(len(flat_path_arrays(tr, l, "x")) for l in tr.leaves)
        c = tree_cost(Pfx, Lb, B, K, D, 1)
        assert tok_tree * D == c["tree_macs"] and tok_flat * D == c["flat_macs"]
        assert sum(len(tr.refs(i)) for i in range(1, len(nodes))) * D == c["window_scalars"]


# ======================================================================================
# 4. Composition with the A2 semiseparable scan (Mamba-type block)
# ======================================================================================
sys.path.insert(0, str(HERE))
from test_thm_a2_zero5d_chunked_adjoint import adjoint_seq, forward_seq  # noqa: E402


def block_forward(PP, I, X0s=None, H0=None):
    """X = silu(conv_x(xs)), B = conv_b(bs), C = conv_c(cs) (identity act), y = SSM(a, r, B, C, X, H0).
    Resets r_t <=> new conv segment.  Returns y, final SSM state, boundary windows."""
    seg = I["seg"]
    X0s = X0s or {}
    outs = {}
    for s in ("x", "b", "c"):
        outs[s] = conv_forward(PP[s], I[s + "s"], None, None, seg, *(X0s.get(s, (None, None))))[0]
    Y, _, Hall = forward_seq(I["a"], I["r"], outs["b"], outs["c"], outs["x"], H0, return_states=True)
    return Y, Hall[-1], outs


def block_backward(PP, I, Ybar, X0s=None, H0=None, Phi=None):
    seg = I["seg"]
    X0s = X0s or {}
    _, _, outs = block_forward(PP, I, X0s, H0)
    g = adjoint_seq(I["a"], I["r"], outs["b"], outs["c"], outs["x"], Ybar, H0, Phi)
    res = {"H0": g["H0bar"], "abar": g["abar"]}
    for s, key in (("x", "Xbar"), ("b", "Bbar"), ("c", "Cbar")):
        gc = conv_backward(PP[s], I[s + "s"], g[key], None, None, seg, *(X0s.get(s, (None, None))))
        res[s] = gc
    return res


def make_block(K, n, p, T, seed):
    rng = np.random.default_rng(seed)
    PP = {"x": make_params(K, p, "static", act="silu", gate=False, seed=seed),
          "b": make_params(K, n, "static", act="id", gate=False, seed=seed + 1),
          "c": make_params(K, n, "static", act="id", gate=False, seed=seed + 2)}
    r = np.zeros(T, int); r[[5, 13]] = 1
    I = dict(xs=rng.normal(0, 1, (T, p)), bs=rng.normal(0, 1, (T, n)), cs=rng.normal(0, 1, (T, n)),
             a=-rng.uniform(0, 0.4, T), r=r, seg=np.cumsum(r))
    return PP, I


def test_block_split_state_is_conv_windows_plus_ssm_state():
    """Mamba-type block: the exact boundary state at any split is (3 conv windows of K-1 rows, SSM state n x p) and
    the boundary costate is (3 window cotangents, H0bar of the suffix); split forward bitwise, backward < 1e-12."""
    K, n, p, T = 4, 3, 2, 19
    PP, I = make_block(K, n, p, T, seed=4)
    Ybar = np.random.default_rng(8).normal(0, 1, (T, p))
    Y, _, _ = block_forward(PP, I)
    G = block_backward(PP, I, Ybar)
    for Ps in (1, 2, 5, 6, 11, 14, 18):
        pre = {k: (v[:Ps] if isinstance(v, np.ndarray) else v) for k, v in I.items()}
        suf = {k: (v[Ps:] if isinstance(v, np.ndarray) else v) for k, v in I.items()}
        _, Hp, _ = block_forward(PP, pre)
        win = {s: boundary_state(PP[s], pre[s + "s"], pre["seg"]) for s in ("x", "b", "c")}
        Ys, _, _ = block_forward(PP, suf, win, Hp)
        assert np.array_equal(Ys, Y[Ps:])
        Gs = block_backward(PP, suf, Ybar[Ps:], win, Hp)
        Gp = block_backward(PP, pre, Ybar[:Ps], None, None, Phi=Gs["H0"])
        for s in ("x", "b", "c"):
            xe_bar = np.concatenate([Gp[s]["X0"], Gp[s]["x"]])
            xe_bar[len(xe_bar) - (K - 1):] += Gs[s]["X0"]
            assert np.allclose(xe_bar[K - 1:], G[s]["x"][:Ps], rtol=0, atol=1e-12)
            assert np.allclose(Gs[s]["x"], G[s]["x"][Ps:], rtol=0, atol=1e-12)
            assert np.allclose(Gp[s]["w"] + Gs[s]["w"], G[s]["w"], rtol=0, atol=1e-12)
        assert np.allclose(np.concatenate([Gp["abar"], Gs["abar"]]), G["abar"], rtol=0, atol=1e-12)
    # the composite backward itself against complex-step
    rng = np.random.default_rng(2)
    for s in ("xs", "bs", "cs"):
        V = rng.normal(0, 1, I[s].shape)
        Ic = dict(I); Ic[s] = I[s] + 1j * 1e-30 * V
        PPc = {k: {kk: (vv.astype(complex) if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()}
               for k, v in PP.items()}
        ref = float(np.imag(np.sum(block_forward(PPc, Ic)[0] * Ybar)) / 1e-30)
        got = float(np.sum(G[s[0]]["x"] * V))
        assert abs(got - ref) <= 1e-11 * max(1, abs(ref))


# ======================================================================================
# 5. Low-mantissa engine: (1,8,7) operands, binary32 accumulation
# ======================================================================================
U8, U32 = 2.0 ** -8, 2.0 ** -24


def gam(k):
    return k * U32 / (1 - k * U32)


def conv_v_187(w, bias, x):
    """Static filter, no segments: v_t = fl32(...fl32(bias + rn(w_0) rn(x_t)) + ...) in tap order k = 0..K-1."""
    K, D = w.shape
    T = x.shape[0]
    wq, xq = rn_1_8_7(w).astype(f32), rn_1_8_7(x).astype(f32)
    xe = np.concatenate([np.zeros((K - 1, D), f32), xq])
    v = np.broadcast_to(bias.astype(f32), (T, D)).copy()
    for k in range(K):
        v = (v + wq[k] * xe[np.arange(T) + K - 1 - k]).astype(f32)   # each product exact in binary32
    return v


def test_forward_componentwise_bound_and_attainment():
    """|v_hat - v| <= (2u + u^2) S + gamma_K (|bias| + (1+u)^2 S),  S = sum_k |w_k x_{t-k}|  (u = 2^-8);
    attained to within 2% by w = x = 1 + 2^-8 + 2^-20 (both round up by ~u)."""
    worst = 0.0
    for K in (3, 4, 5):
        for trial in range(4):
            rng = np.random.default_rng(10 * K + trial)
            D, T = 64, 512
            w = rng.normal(0, 1, (K, D)) * np.exp(rng.uniform(-6, 6, (K, D)))
            x = rng.normal(0, 1, (T, D)) * np.exp(rng.uniform(-6, 6, (T, D)))
            bias = rng.normal(0, 1, D)
            vhat = conv_v_187(w, bias, x).astype(np.float64)
            xe = np.concatenate([np.zeros((K - 1, D)), x])
            v = bias + sum(w[k] * xe[np.arange(T) + K - 1 - k] for k in range(K))
            S = sum(np.abs(w[k] * xe[np.arange(T) + K - 1 - k]) for k in range(K))
            bound = (2 * U8 + U8 ** 2) * S + gam(K) * (np.abs(bias) + (1 + U8) ** 2 * S)
            worst = max(worst, float(np.max(np.abs(vhat - v) / bound)))
    assert worst <= 1.0
    K, D, T = 4, 8, 16
    c = 1 + 2.0 ** -8 + 2.0 ** -20
    w, x = np.full((K, D), c), np.full((T, D), c)
    vhat = conv_v_187(w, np.zeros(D), x).astype(np.float64)[K:]
    v = K * c * c
    S = K * c * c
    ratio = float(np.max(np.abs(vhat - v)) / ((2 * U8 + U8 ** 2) * S + gam(K) * (1 + U8) ** 2 * S))
    assert 0.98 < ratio <= 1.0, ratio


def reduce_recursive32(prod):
    acc = f32(0)
    out = np.empty(1, f32)
    for v in prod:
        acc = f32(acc + v)
    out[0] = acc
    return float(out[0])


def reduce_blocked(prod, b, outer="f64"):
    sums = []
    for i in range(0, prod.size, b):
        acc = f32(0)
        for v in prod[i:i + b]:
            acc = f32(acc + v)
        sums.append(acc)
    if outer == "f64":
        return float(np.sum(np.array(sums, np.float64)))
    acc = f32(0)
    for v in sums:
        acc = f32(acc + v)
    return float(acc)


def test_filter_gradient_reduction_bounds():
    """wbar_k = sum_{t} vbar_t x_{t-k} over n = batch*T terms. Products of (1,8,7) operands are exact in binary32, so
      recursive binary32:            |err| <= (2u+u^2) S + gamma_{n-1} (1+u)^2 S
      blocks of b, binary64 outside: |err| <= (2u+u^2) S + (gamma_{b-1} + 2^-53 n/b)(1+u)^2 S   (first order)
    Measured on n = 32768 all-positive terms (the adversarial sign pattern for accumulation)."""
    n, b = 32768, 256
    rng = np.random.default_rng(0)
    vb = rng.uniform(0.5, 1.5, n)
    xx = rng.uniform(0.5, 1.5, n)
    prod = (rn_1_8_7(vb).astype(np.float64) * rn_1_8_7(xx).astype(np.float64)).astype(f32)   # exact
    exact = float(np.sum(vb * xx))
    S = float(np.sum(np.abs(vb * xx)))
    e_rec = abs(reduce_recursive32(prod) - exact)
    e_blk = abs(reduce_blocked(prod, b) - exact)
    acc_rec = abs(reduce_recursive32(prod) - float(np.sum(prod.astype(np.float64))))
    acc_blk = abs(reduce_blocked(prod, b) - float(np.sum(prod.astype(np.float64))))
    B_rec = (2 * U8 + U8 ** 2) * S + gam(n - 1) * (1 + U8) ** 2 * S
    B_blk = (2 * U8 + U8 ** 2) * S + (gam(b - 1) + 2.0 ** -53 * n / b) * (1 + U8) ** 2 * S
    assert e_rec <= B_rec and e_blk <= B_blk
    # accumulation-only error: recursive binary32 is >> blocked; blocked accumulation error is below 1e-6 relative
    assert acc_rec > 20 * acc_blk and acc_blk / S < 1e-6
    assert gam(n - 1) / (gam(b - 1) + 2.0 ** -53 * n / b) > 100


def test_recompute_in_backward_is_bitwise_and_tree_forward_is_bitwise():
    """The backward recomputes v with the forward's own routine (same tap order, bias first, select-masking, fixed-order
    filter projection), so the recomputed v is bitwise the forward's v in binary32 — checked on the value the backward
    actually used, for every filter mode, and for the impl module (recompute vs stored v). This is a property of sharing
    the routine: reordering taps, moving the bias, FMA contraction or a batched GEMM for W_f x would break it (HUNT-W2:
    31-80 % of entries change). Tree vs flattened forward is bitwise (test_tree_equals_flattened_paths); only the
    scattered prefix-cotangent sums change order."""
    for mode in ("static", "self", "stream"):
        P = make_params(4, 6, mode, seed=2, dtype=np.float32)
        I = make_inputs(40, P, seed=1, nseg=3, dtype=np.float32)
        _, v_fwd = conv_forward(P, I["x"], I["z"], I["e"], I["seg"], I["X0"])
        g = conv_backward(P, I["x"], I["ybar"], I["z"], I["e"], I["seg"], I["X0"])
        assert v_fwd.dtype == np.float32 and np.array_equal(v_fwd, g["v_recomputed"])
    P = make_params(4, 6, "static", act="silu", gate=False, seed=3, dtype=np.float32)
    I = make_inputs(64, P, seed=2, nseg=3, dtype=np.float32)
    seg0 = np.full(3, I["seg"][0])
    _, v = A3I.conv_fwd(P["w"], P["bias"], I["x"], I["X0"], I["seg"], seg0)
    stored = A3I.conv_bwd(P["w"], I["x"], I["X0"], I["seg"], seg0, v, I["ybar"])
    fused = A3I.conv_bwd(P["w"], I["x"], I["X0"], I["seg"], seg0, None, I["ybar"], cb=P["bias"])
    assert all(np.array_equal(a, b) for a, b in zip(stored, fused))
    tr = random_tree(make_params(4, 6, "self", seed=2, dtype=np.float32), 3, n_nodes=10, dtype=np.float32)
    gx32, _, _, _ = tr.backward()
    Pd = {k: (v.astype(np.float64) if isinstance(v, np.ndarray) else v) for k, v in tr.P.items()}
    tr64 = Tree(Pd, [dict(n, x=n["x"].astype(np.float64), z=n["z"].astype(np.float64),
                          ybar=n["ybar"].astype(np.float64)) for n in tr.nodes], tr.X0.astype(np.float64), tr.seg0)
    gx64, _, _, _ = tr64.backward()
    worst = max(float(np.max(np.abs(a - b) / (np.abs(b) + 1))) for a, b in zip(gx32, gx64) if a.size)
    assert worst < 1e-5


@pytest.mark.parametrize("mode", ["static", "self", "stream"])
@pytest.mark.parametrize("bad", [np.inf, np.nan])
def test_masked_nonfinite_rows_never_leak(mode, bad):
    """An Inf/NaN in a row that the segment mask excludes (stale X0 from an earlier document, padding) must leave the
    forward AND every cotangent finite: masks are selects, never multiplications by 0 (0 * Inf = NaN)."""
    P = make_params(4, 5, mode, seed=1)
    I = make_inputs(20, P, seed=2, nseg=2)
    I["X0"][1] = bad
    seg0 = np.full(3, -1)                                   # the window belongs to another document
    y, _ = conv_forward(P, I["x"], I["z"], I["e"], I["seg"], I["X0"], seg0)
    g = conv_backward(P, I["x"], I["ybar"], I["z"], I["e"], I["seg"], I["X0"], seg0)
    assert np.all(np.isfinite(y))
    for k, v in g.items():
        if k != "X0":
            assert np.all(np.isfinite(v)), k
    if mode == "static":
        Pi = make_params(4, 5, "static", act="silu", gate=False, seed=1)
        yi, vi = A3I.conv_fwd(Pi["w"], Pi["bias"], I["x"], I["X0"], I["seg"], seg0)
        out = A3I.conv_bwd(Pi["w"], I["x"], I["X0"], I["seg"], seg0, None, I["ybar"], cb=Pi["bias"])
        assert np.all(np.isfinite(yi)) and all(np.all(np.isfinite(a)) for a in (out[0], out[2], out[3]))


# ======================================================================================
# 6. Complexity and crossover model (T = sequence length)
# ======================================================================================
def complexity_model(T, D=4096, K=4, batch=8, mode="static", bytes_act=2, budget_bytes=512 * 2 ** 20, P_cp=4,
                     gate=True):
    """Per layer (all channels, whole batch). MACs: conv K per token-channel; dynamic projection K*D per
    token-channel (filters from x_t); backward: xbar K, wbar K (+ dynamic: Wf-bar K*D and the input path K*D).
    Schemes: U = store v (and the dynamic filters W_t) for the backward; F = store nothing extra, recompute v (and
    W_t) in the backward.  Traffic counts element reads/writes of T x D arrays (x, z, y, v, ybar, xbar, zbar)."""
    tokch = batch * T * D
    conv_f = K * tokch
    proj = (K * D * tokch) if mode != "static" else 0
    bwd_U = 2 * K * tokch + (2 * proj)
    bwd_F = bwd_U + K * tokch + proj
    retained_U = tokch * bytes_act * (1 + (K if mode != "static" else 0))
    g = 1 if gate else 0
    traffic_U = tokch * bytes_act * ((2 + g + 1) + (3 + g + 1 + g))     # fwd: x,z->y,v ; bwd: ybar,v,x,z -> xbar,zbar
    traffic_F = tokch * bytes_act * ((1 + g + 1) + (2 + g + 1 + g))
    if mode != "static":
        traffic_U += tokch * bytes_act * 2 * K                           # write + read W_t
    out = dict(T=T, D=D, K=K, batch=batch, mode=mode,
               U=dict(macs=conv_f + proj + bwd_U, retained_bytes=retained_U, traffic_bytes=traffic_U),
               F=dict(macs=conv_f + proj + bwd_F, retained_bytes=0, traffic_bytes=traffic_F),
               halo_scalars=dict(forward=(P_cp - 1) * batch * (K - 1) * D, backward=(P_cp - 1) * batch * (K - 1) * D,
                                 forward_if_gathered=(P_cp - 1) * batch * (T // P_cp) * D))
    out["recommended"] = "U" if retained_U <= budget_bytes else "F"
    out["F_mac_overhead"] = out["F"]["macs"] / out["U"]["macs"]
    return out


def build_table():
    Ts = [1024, 2048, 4096, 8192, 16384, 32768]
    return {"static_K4": [complexity_model(T) for T in Ts],
            "static_K3": [complexity_model(T, K=3) for T in Ts],
            "static_K5": [complexity_model(T, K=5) for T in Ts],
            "dynamic_self_K4": [complexity_model(T, mode="self") for T in Ts],
            "tree_B8_P4096_L512_K4": tree_cost(4096, 512, 8, 4, 4096, 3 * 4)}


def test_complexity_table_and_crossover_guard():
    tab = build_table()
    BENCH.mkdir(parents=True, exist_ok=True)
    (BENCH / "thm_a3_complexity.json").write_text(json.dumps(tab, indent=1))
    for key in ("static_K3", "static_K4", "static_K5", "dynamic_self_K4"):
        rows = tab[key]
        assert rows[0]["T"] == 1024 and rows[0]["recommended"] == "U"      # zero regression at N = 1024
        for r in rows:
            assert r["F"]["retained_bytes"] == 0 and r["F"]["traffic_bytes"] < r["U"]["traffic_bytes"]
            assert r["recommended"] == ("U" if r["U"]["retained_bytes"] <= 512 * 2 ** 20 else "F")
            assert r["halo_scalars"]["forward"] * 100 < r["halo_scalars"]["forward_if_gathered"] or r["T"] < 4096
    st = tab["static_K4"][0]
    assert abs(st["F_mac_overhead"] - 4 / 3) < 1e-12                       # K extra MACs on 3K
    dy = tab["dynamic_self_K4"][0]
    assert 1.3 < dy["F_mac_overhead"] < 1.34                              # recomputing the projection dominates
    assert [r["recommended"] for r in tab["static_K4"]] == ["U", "U", "U", "U", "F", "F"]
    assert [r["recommended"] for r in tab["dynamic_self_K4"]] == ["U", "F", "F", "F", "F", "F"]
    assert abs(tab["tree_B8_P4096_L512_K4"]["ratio"] - (4096 + 8 * 512) / (8 * (4096 + 512))) < 1e-15   # 2/9


# ======================================================================================
# 7. Drop-in module impl/a3_short_conv.py (used by impl/h1_shared_prefix_engine.py) against the reference above
# ======================================================================================
@pytest.mark.parametrize("K", [3, 4, 5])
def test_impl_module_matches_reference(K):
    """Static filter, SiLU, no gate, segments and initial window: impl == reference (binary64 < 1e-13); the impl's
    blocked filter-gradient reduction in binary32 is within gamma_{b-1} + gamma_{nb-1} of the exact sum."""
    P = make_params(K, 6, "static", act="silu", gate=False, seed=K)
    I = make_inputs(1000, P, seed=K, nseg=4)
    seg0 = np.full(K - 1, I["seg"][0])
    y_ref, v_ref = conv_forward(P, I["x"], None, None, I["seg"], I["X0"], seg0)
    y, v = A3I.conv_fwd(P["w"], P["bias"], I["x"], I["X0"], I["seg"], seg0)
    assert np.max(np.abs(y - y_ref)) < 1e-13
    g_ref = conv_backward(P, I["x"], I["ybar"], None, None, I["seg"], I["X0"], seg0)
    xb, X0b, wb, cbb = A3I.conv_bwd(P["w"], I["x"], I["X0"], I["seg"], seg0, v, I["ybar"])
    for a, b in ((xb, g_ref["x"]), (X0b, g_ref["X0"]), (wb, g_ref["w"]), (cbb, g_ref["bias"])):
        assert np.max(np.abs(a - b)) < 1e-12 * max(1, np.max(np.abs(b)))
    Xb, sb = A3I.boundary_window(I["x"][:500], I["seg"][:500], I["X0"], seg0)
    assert np.array_equal(Xb, I["x"][500 - (K - 1):500]) and np.array_equal(sb, I["seg"][500 - (K - 1):500])
    rng = np.random.default_rng(0)
    a32 = rng.uniform(0.5, 1.5, (32768, 2)).astype(f32)
    exact = a32.astype(np.float64).sum(0)
    blk = A3I._blocked_sum(a32).astype(np.float64)
    seq = np.add.accumulate(a32, axis=0, dtype=f32)[-1].astype(np.float64)
    bound = (gam(A3I.WBAR_BLOCK - 1) + gam(32768 // A3I.WBAR_BLOCK - 1)) * exact
    assert np.all(np.abs(blk - exact) <= bound) and np.all(np.abs(seq - exact) > 10 * np.abs(blk - exact))
