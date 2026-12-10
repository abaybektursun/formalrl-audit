"""Machine verification for THM-H1: tests impl/h1_shared_prefix_engine.py directly.

Part 1 — conv (K=4, SiLU) + 1-semiseparable scan over radix trees with fork points that are not chunk multiples:
  tree outputs == flattened per-path outputs; tree backward (branch-weighted cotangents) == complex-step derivative of
  the flattened sum-over-paths loss computed by an independent oracle (conv + per-step recurrence); (1,8,7) engine.
Part 2 — sink / sliding-window / shared-KV attention and branch-weighted top-k router over the same trees
  (ported from the alg-h1 subagent suite, now testing impl/h1_tree_attention.py through the H1 engine).
Part 3 — hybrid: the Mamba block on the attention engine's Tree/pool layout (forests, internal sequence ends).
Run:  OMP_NUM_THREADS=1 python -m pytest verify/test_thm_h1_shared_prefix_engine.py -q
"""
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "impl"))
sys.path.insert(0, str(ROOT / "verify"))
import h1_shared_prefix_engine as H1  # noqa: E402
from test_thm_a8_tiled_semisep_scan import oracle as scan_oracle  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402
from h1_shared_prefix_engine import Tree, radix_tree, attn_fwd, attn_bwd, router_stats, exact_wsum, cost, plan  # noqa: E402
from h1_tree_attention import _F  # noqa: E402
from h1_model_support import random_tree, dense_ref, init_params, model_loss  # noqa: E402

BENCH = ROOT / "benchmarks" / "h1_shared_prefix"
DIMS = dict(H=2, P=3, G=1, N=4)
K = 4


def make_prm(seed, dims=DIMS, K=K):
    rng = np.random.default_rng(seed)
    Dc = dims["H"] * dims["P"] + 2 * dims["G"] * dims["N"]
    return dict(w=rng.normal(0, 0.5, (K, Dc)), cb=rng.normal(0, 0.2, Dc), A_log=rng.uniform(-1, 1, dims["H"]),
                dt_bias=rng.normal(0, 0.3, dims["H"]), D=rng.normal(0, 1, dims["H"]), dt_min=0.02, dt_max=4.0, **dims)


def make_tree(seed, lens, parents, prm, seg_jump=0.08, fork_resets=()):
    """fork_resets: node indices whose first token starts a new segment (state and conv window reset at the fork)."""
    rng = np.random.default_rng(seed)
    Dc, H, P = prm["w"].shape[1], prm["H"], prm["P"]
    nodes = []
    for idx, (L, par) in enumerate(zip(lens, parents)):
        base = 0 if par < 0 else (nodes[par]["seg"][-1] if len(nodes[par]["seg"]) else nodes[par]["_last"])
        jumps = rng.random(L) < seg_jump
        if L:
            jumps[0] = idx in fork_resets
        seg = (base + np.cumsum(jumps)).astype(int)
        nodes.append(dict(parent=par, xbc=rng.normal(0, 1, (L, Dc)), dt=rng.normal(-0.5, 1.2, (L, H)), seg=seg,
                          g=rng.normal(0, 1, (L, H, P)), _last=int(seg[-1]) if L else int(base)))
    return nodes


TREES = {   # (lens, parents): fork points at 130 (not a multiple of 128), 2-token and 0-token edges, deep short chains
    "fork_mid_chunk": ([130, 70, 141, 3], [-1, 0, 0, 1]),
    "short_edges": ([5, 1, 0, 2, 1, 40, 9], [-1, 0, 1, 2, 3, 2, 0]),
    "wide": ([200, 17, 17, 17, 17, 17, 17, 17, 17], [-1, 0, 0, 0, 0, 0, 0, 0, 0]),
    "resets_at_forks": ([131, 2, 60, 1, 7], [-1, 0, 0, 1, 3]),
}
FORK_RESETS = {"resets_at_forks": (2, 3)}


def paths(nodes):
    kids = {i: [] for i in range(len(nodes))}
    for i, n in enumerate(nodes):
        if n["parent"] >= 0:
            kids[n["parent"]].append(i)
    out = []
    for leaf in [i for i in kids if not kids[i]]:
        p, cur = [], leaf
        while cur >= 0:
            p.append(cur); cur = nodes[cur]["parent"]
        out.append(p[::-1])
    return out


def path_oracle(prm, nodes, path, X0, seg0, h0):
    """Independent flattened computation of one root-to-leaf path (complex-safe)."""
    xbc = np.concatenate([nodes[i]["xbc"] for i in path])
    dt = np.concatenate([nodes[i]["dt"] for i in path])
    seg = np.concatenate([nodes[i]["seg"] for i in path]).astype(int)
    T = xbc.shape[0]
    xe, se = np.concatenate([X0, xbc]), np.concatenate([seg0, seg])
    v = prm["cb"] + sum(np.where((se[np.arange(T) + K - 1 - k] == seg)[:, None], prm["w"][k] * xe[np.arange(T) + K - 1 - k], 0)
                        for k in range(K))
    u = v / (1 + np.exp(-v))
    H, P, G, N = prm["H"], prm["P"], prm["G"], prm["N"]
    x, B, C = u[:, :H * P].reshape(T, H, P), u[:, H * P:H * P + G * N].reshape(T, G, N), u[:, H * P + G * N:].reshape(T, G, N)
    hstart = h0 if seg[0] == seg0[-1] else 0 * h0
    y, hT = scan_oracle(x, dt, prm["A_log"], B, C, seg, prm["dt_bias"], prm["D"], hstart, prm["dt_min"], prm["dt_max"])
    return y, hT


def flattened_loss(prm, nodes, X0, seg0, h0):
    tot = 0
    for p in paths(nodes):
        y, _ = path_oracle(prm, nodes, p, X0, seg0, h0)
        g = np.concatenate([nodes[i]["g"] for i in p])
        tot = tot + np.sum(y * g)
    return tot


@pytest.mark.parametrize("name", list(TREES))
def test_tree_forward_equals_flattened_paths(name):
    prm = make_prm(1)
    nodes = make_tree(2, *TREES[name], prm, fork_resets=FORK_RESETS.get(name, ()))
    rng = np.random.default_rng(3)
    X0, seg0, h0 = rng.normal(0, 1, (K - 1, prm["w"].shape[1])), np.zeros(K - 1, int), rng.normal(0, 1, (2, 4, 3))
    ys, _ = H1.mamba_tree_forward(prm, nodes, X0, seg0, h0)
    for p in paths(nodes):
        y, _ = path_oracle(prm, nodes, p, X0, seg0, h0)
        off = 0
        for i in p:
            L = len(nodes[i]["xbc"])
            assert np.max(np.abs(ys[i] - y[off:off + L]), initial=0) < 1e-11 * max(1, np.max(np.abs(y)))
            off += L


@pytest.mark.parametrize("name", list(TREES))
def test_tree_backward_equals_complex_step_of_flattened_loss(name):
    """Branch-weighted cotangents ybar_n = w_n g_n: the tree backward equals d/dtheta of sum_paths <g, y_path>."""
    prm = make_prm(4)
    nodes = make_tree(5, *TREES[name], prm, fork_resets=FORK_RESETS.get(name, ()))
    rng = np.random.default_rng(6)
    X0, seg0, h0 = rng.normal(0, 1, (K - 1, prm["w"].shape[1])), np.zeros(K - 1, int), rng.normal(0, 1, (2, 4, 3))
    w = H1.branch_weights(nodes)
    for i, n in enumerate(nodes):
        n["ybar"] = w[i] * n["g"]
    _, st = H1.mamba_tree_forward(prm, nodes, X0, seg0, h0)
    g = H1.mamba_tree_backward(st)
    h = 1e-30
    for target in ("xbc", "dt", "X0", "h0", "w", "cb", "A_log", "dt_bias", "D"):
        if target in ("xbc", "dt"):
            V = [rng.normal(0, 1, n[target].shape) for n in nodes]
            nc = [dict(n, **{target: n[target] + 1j * h * v}) for n, v in zip(nodes, V)]
            ref = np.imag(flattened_loss(prm, nc, X0, seg0, h0)) / h
            got = sum(np.sum(a * b) for a, b in zip(g[target], V))
        elif target in ("X0", "h0"):
            V = rng.normal(0, 1, (X0 if target == "X0" else h0).shape)
            args = dict(X0=X0, h0=h0); args[target] = args[target] + 1j * h * V
            ref = np.imag(flattened_loss(prm, nodes, args["X0"], seg0, args["h0"])) / h
            got = np.sum(g[target] * V)
        else:
            V = rng.normal(0, 1, np.shape(prm[target]))
            pc = dict(prm); pc[target] = prm[target] + 1j * h * V
            ref = np.imag(flattened_loss(pc, nodes, X0, seg0, h0)) / h
            got = np.sum(g[target] * V)
        assert abs(got - ref) <= 1e-10 * max(1, abs(ref)), (name, target, got, ref)


def test_branch_weights_and_tree_cost():
    nodes = make_tree(0, *TREES["wide"], make_prm(0))
    w = H1.branch_weights(nodes)
    assert w[0] == 8 and all(w[1:] == 1)
    tok_tree = sum(len(n["xbc"]) for n in nodes)
    tok_flat = sum(sum(len(nodes[i]["xbc"]) for i in p) for p in paths(nodes))
    assert tok_tree == 200 + 8 * 17 and tok_flat == 8 * (200 + 17)


def test_engine_tree_vs_flattened_parity_low_mantissa():
    """(1,8,7)/binary32 engines on the same Tree: tree vs flattened (same engine) agree to < 1e-4 (only chunk alignment and
    the carried fork state differ); both are ~2e-3 from binary64 because the conv outputs (binary32 activations) are
    rounded to (1,8,7) as scan GEMM operands — an input rounding the bf16x2 slicing of intermediates does not remove."""
    T = H1.Tree([-1, 0, 0, -1, 3, 3], [131, 2, 60, 5, 0, 7], ends=[0, 1, 2, 0, 1, 1])
    prm = make_prm(3)
    xbc, dt, seg, _ = _pool_inputs(T, prm, 4)

    def run(TT, rows, eng):
        ys, _ = H1.mamba_tree_forward(prm, H1.nodes_from_tree(TT, xbc[rows], dt[rows], seg[rows]), eng=eng)
        return np.concatenate([y for y in ys if len(y)])

    Tf, rows = T.flatten()
    for eng in ("bf16x1", "bf16x2"):
        yt, yf = run(T, np.arange(T.U), eng), run(Tf, rows, eng)
        y64 = run(T, np.arange(T.U), "fp64")
        assert np.linalg.norm(yt[rows] - yf) / np.linalg.norm(yf) < 1e-4, eng
        assert np.linalg.norm(yt - y64) / np.linalg.norm(y64) < 5e-3, eng


# ---------------------------------------------------------------------------------------------------------------
# Cost model: shared-prefix tree vs flattened rollouts (Mamba block part), production shape
# ---------------------------------------------------------------------------------------------------------------
def block_cost(T, H=64, P=64, G=8, N=128, K=4, C=128, s=1):
    """MACs of one Mamba block (conv + A8 scan, forward + backward) over T tokens, from the A8/A3 models."""
    Dc = H * P + 2 * G * N
    Q = T / C
    scan = Q * (2 * G * C * C * N + H * (s * C * C * P + 2 * s * C * N * P + C * C * P + s * C * C * P
                                         + 2 * s * C * C * N + 4 * s * C * N * P))
    conv = T * Dc * 3 * K
    return scan + conv


def tree_model(Pfx, Lb, B, H=64, P=64, G=8, N=128, K=4):
    """Tree: prefix once + B branches; flattened: B full paths. Fork cache per branch: K-1 conv rows + SSM state."""
    Dc = H * P + 2 * G * N
    flat = B * block_cost(Pfx + Lb)
    tree = block_cost(Pfx) + B * block_cost(Lb)
    cache = B * ((K - 1) * Dc + H * N * P) * 4
    use_tree = B > 1 and Pfx > 0
    return dict(prefix=Pfx, branch_len=Lb, B=B, flat_macs=flat, tree_macs=tree if use_tree else flat,
                ratio=(tree if use_tree else flat) / flat, fork_cache_bytes=cache if use_tree else 0,
                engine="tree" if use_tree else "flat")


def test_tree_cost_model_and_guard():
    rows = [tree_model(Pfx, 512, B) for Pfx in (1024, 2048, 4096, 8192, 16384, 32768) for B in (1, 2, 4, 8, 16)]
    BENCH.mkdir(parents=True, exist_ok=True)
    (BENCH / "thm_h1_tree_cost.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        if r["B"] == 1:
            assert r["engine"] == "flat" and r["ratio"] == 1.0           # zero regression: nothing to share
        else:
            expect = (r["prefix"] + r["B"] * r["branch_len"]) / (r["B"] * (r["prefix"] + r["branch_len"]))
            assert abs(r["ratio"] - expect) < 0.02                       # cost is linear in tokens (chunk padding aside)
            assert r["fork_cache_bytes"] < 2.2 * 2 ** 20 * r["B"]
    r = [x for x in rows if x["prefix"] == 1024 and x["B"] == 8][0]
    assert abs(r["ratio"] - 5120 / 12288) < 1e-3                         # (1024 + 8*512) / (8*1536) = 0.417


# ===============================================================================================================
# Part 2: attention + router (impl/h1_tree_attention.py)
# ===============================================================================================================

WINDOWS = [None, 1, 2, 3, 5, 40]                     # 40 > every path length in these trees


def bits(a):
    a = np.ascontiguousarray(a)
    return a.view(np.uint32 if a.dtype == np.float32 else np.uint64)


def trees(n_seeds=6):
    out = []
    for sd in range(n_seeds):
        rng = np.random.default_rng(100 + sd)
        out.append(random_tree(rng, n=int(rng.integers(4, 15)), maxlen=int(rng.integers(1, 7)), forest=sd % 3 == 2))
    # hand-made: window reaching back across several 0-length / 1-token edges, and a B-branch shared prefix
    out.append(Tree([-1, 0, 1, 2, 3, 4, 4, 5], [5, 0, 1, 0, 1, 2, 3, 0], [0, 0, 0, 0, 0, 1, 2, 1]))
    out.append(Tree([-1, 0, 0, 0, 0], [13, 3, 5, 1, 7]))
    return out


# ------------------------------------------------------------------------------------------------ forward
@pytest.mark.parametrize("W", WINDOWS)
def test_forward_matches_dense_reference_f64(W):
    for T in trees():
        rng = np.random.default_rng(1)
        q, k, v = (rng.standard_normal((T.U, 4)) * 2 for _ in range(3))
        for Bk in (1, 3, 8):
            o, lse = attn_fwd(T, q, k, v, 0.7, W, Bk, 4)
            for nd in range(T.n):
                if T.ends[nd]:
                    ids = T.idx[nd]
                    oo, ll = dense_ref(q[ids], k[ids], v[ids], 0.7, W)
                    assert np.abs(oo - o[ids]).max() < 1e-14 and np.abs(ll - lse[ids]).max() < 1e-13


@pytest.mark.parametrize("fmt,amp", [("f32", 3.0), ("bf16_inputs", 3.0), ("f32", 40.0)])
def test_forward_tree_bitwise_equals_flattened(fmt, amp):
    """Aligned blocks + row-deterministic kernel => tree == flattened bit-for-bit (incl. lse and sign of zero).
    amp = 40: logits ~1e3, most p_tj underflow to 0 (signed-zero / underflow edge cases)."""
    for T in trees():
        F, rows = T.flatten()
        rng = np.random.default_rng(2)
        q, k, v = (rng.standard_normal((T.U, 8)).astype(np.float32) * amp for _ in range(3))
        if fmt == "bf16_inputs":
            q, k, v = rn_1_8_7(q), rn_1_8_7(k), rn_1_8_7(v)
        for s in (np.float32(0.5), np.float32(-np.inf)):
            for W in WINDOWS:
                for Bk, Bq_tree, Bq_flat in ((1, 2, 5), (4, 3, 64), (7, 1, 4)):
                    o, l = attn_fwd(T, q, k, v, s, W, Bk, Bq_tree, det=True)
                    of, lf = attn_fwd(F, q[rows], k[rows], v[rows], s, W, Bk, Bq_flat, det=True)
                    assert np.array_equal(bits(o[rows]), bits(of)) and np.array_equal(bits(l[rows]), bits(lf))


def test_segment_blocking_is_not_bitwise():
    """Counterexample: restarting key blocks at tree edges changes the online-softmax op order (ulp-level only)."""
    T = Tree([-1, 0, 0, 0], [13, 5, 6, 9])
    F, rows = T.flatten()
    rng = np.random.default_rng(3)
    q, k, v = (rng.standard_normal((T.U, 8)).astype(np.float32) * 3 for _ in range(3))
    o, _ = attn_fwd(T, q, k, v, np.float32(0.5), None, 8, 8, det=True, blocking="segment")
    of, _ = attn_fwd(F, q[rows], k[rows], v[rows], np.float32(0.5), None, 8, 8, det=True)
    diff = np.abs(o[rows] - of)
    assert (diff > 0).any() and diff.max() <= 8 * np.finfo(np.float32).eps * np.abs(of).max()


# ------------------------------------------------------------------------------------------------ backward
def _setup(T, seed):
    rng = np.random.default_rng(seed)
    F, rows = T.flatten()
    X = rng.standard_normal((T.U, 6))
    Cf = rng.standard_normal((F.U, 6))                 # per-COPY (path-dependent) linear loss coefficients
    wf = F.w[F.node_of]
    Ct = np.zeros((T.U, 6))
    np.add.at(Ct, rows, wf[:, None] * Cf)              # path-summed
    return rng, F, rows, X, Ct, wf[:, None] * Cf


CFGS = [dict(W1=None, W2=None, Bk=3, k=2, gam=0.3, lam_aux=0.7, lam_z=0.2),
        dict(W1=4, W2=2, Bk=2, k=2, gam=0.1, lam_aux=1.0, lam_z=0.0),
        dict(W1=1, W2=40, Bk=5, k=4, gam=0.0, lam_aux=0.5, lam_z=0.5)]


@pytest.mark.parametrize("cfg", CFGS)
def test_backward_tree_equals_flattened_f64(cfg):
    for T in trees(4):
        rng, F, rows, X, Ct, Cf = _setup(T, 4)
        prm = init_params(rng)
        Lt, rt, gt = model_loss(T, X, prm, Ct, cfg)
        Lf, rf, gf = model_loss(F, X[rows], prm, Cf, cfg)
        assert abs(Lt - Lf) <= 1e-13 * max(1.0, abs(Lf))
        assert np.array_equal(rt["counts"], rf["counts"])
        gX = np.zeros_like(X)
        np.add.at(gX, rows, gf["X"])
        for name in list(prm) + ["X"]:
            a, b = gt[name], (gX if name == "X" else gf[name])
            assert np.max(np.abs(a - b)) <= 1e-13 * max(1.0, np.max(np.abs(b))), name


@pytest.mark.parametrize("cfg", CFGS)
def test_complex_step_directional_derivative(cfg):
    h = 1e-30
    for T in trees(4):
        rng, F, rows, X, Ct, _ = _setup(T, 5)
        prm = init_params(rng)
        _, _, g = model_loss(T, X, prm, Ct, cfg)
        dX = rng.standard_normal(X.shape)
        dP = {a: rng.standard_normal(np.shape(b)) for a, b in prm.items()}
        pc = {a: prm[a] + 1j * h * dP[a] for a in prm}
        Lc, _ = model_loss(T, X + 1j * h * dX, pc, Ct, cfg, want_grad=False)
        dd = np.sum(g["X"] * dX) + sum(np.sum(g[a] * dP[a]) for a in prm)
        assert abs(Lc.imag / h - dd) <= 1e-12 * max(1.0, abs(dd))


def test_attention_backward_alone_with_branch_weights():
    """Branch-weighted per-token loss sum_t w_t <c_t, o_t>: tree dO = w*c equals the flattened sum over copies."""
    T = Tree([-1, 0, 1, 1, 0, 4, 4], [9, 0, 2, 3, 1, 0, 4], [0, 0, 2, 1, 0, 3, 1])
    F, rows = T.flatten()
    rng = np.random.default_rng(6)
    q, k, v = (rng.standard_normal((T.U, 5)) for _ in range(3))
    c = rng.standard_normal((T.U, 5))
    for W in WINDOWS:
        o, l = attn_fwd(T, q, k, v, 0.2, W, 3, 2)
        gt = attn_bwd(T, q, k, v, 0.2, o, l, T.w[T.node_of][:, None] * c, W, 3, 2)
        of, lf = attn_fwd(F, q[rows], k[rows], v[rows], 0.2, W, 3, 4)
        gf = attn_bwd(F, q[rows], k[rows], v[rows], 0.2, of, lf, F.w[F.node_of][:, None] * c[rows], W, 3, 4)
        for a, b in zip(gt[:3], gf[:3]):
            bb = np.zeros_like(a)
            np.add.at(bb, rows, b)
            assert np.abs(a - bb).max() < 1e-13 * max(1, np.abs(bb).max())
        assert abs(gt[3] - gf[3]) < 1e-13 * max(1, abs(gf[3]))


# ------------------------------------------------------------------------------------------------ router
@pytest.mark.parametrize("k", [2, 4, 8])
def test_router_counters_exact(k):
    for T in trees():
        F, rows = T.flatten()
        rng = np.random.default_rng(7 + k)
        E = 16
        z = rng.standard_normal((T.U, E))
        z[:, 3] = z[:, 5]                                       # exact ties: deterministic lower-index rule
        rt, rf = router_stats(T, z, k, 1.0, 0.3), router_stats(F, z[rows], k, 1.0, 0.3)
        assert rt["counts"].dtype == np.int64 and np.array_equal(rt["counts"], rf["counts"])
        assert rt["counts"].sum() == k * int(round(F.w.dot(F.lens)))
        assert np.abs(rt["importance"] - rf["importance"]).max() < 1e-13 * F.U
        et, ef = router_stats(T, z, k, exact=True), router_stats(F, z[rows], k, exact=True)
        assert np.array_equal(bits(et["importance"]), bits(ef["importance"]))      # bitwise, order-independent
        assert abs(rt["loss"] - rf["loss"]) < 1e-13
        dzf = np.zeros_like(z)
        np.add.at(dzf, rows, rf["dz"])
        assert np.abs(rt["dz"] - dzf).max() < 1e-15


def test_exact_wsum_is_correctly_rounded():
    from fractions import Fraction
    rng = np.random.default_rng(8)
    X = rng.random((50, 3)) ** 7
    wt = rng.integers(1, 2 ** 20, 50).astype(np.float64)
    got = exact_wsum(wt, X)
    for e in range(3):
        assert got[e] == float(sum(Fraction(int(a)) * Fraction(b) for a, b in zip(wt, X[:, e])))


def test_router_gradient_finite_difference():
    T = trees()[0]
    rng = np.random.default_rng(9)
    z = rng.standard_normal((T.U, 8))
    r = router_stats(T, z, 2, 1.0, 0.5)
    dz = rng.standard_normal(z.shape)
    zc = router_stats(T, z + 1e-30j * dz, 2, 1.0, 0.5)["loss"]
    assert abs(zc.imag / 1e-30 - np.sum(r["dz"] * dz)) < 1e-13


# ------------------------------------------------------------------------------------------------ radix tree + cost
def test_radix_tree_roundtrip():
    rng = np.random.default_rng(10)
    base = list(rng.integers(0, 3, 9))
    seqs = [base[:int(rng.integers(0, 10))] + list(rng.integers(0, 3, int(rng.integers(0, 5)))) for _ in range(12)]
    seqs.append(seqs[0])                                        # duplicate sequence -> end weight 2
    T, toks = radix_tree(seqs)
    got = sorted([tuple(toks[T.idx[v]])] * int(T.ends[v]) for v in range(T.n) if T.ends[v])
    assert sorted(sum(got, [])) == sorted(tuple(s) for s in seqs)
    assert all(T.lens[v] > 0 for v in range(1, T.n))


def test_cost_identity_and_guard():
    for T in trees():
        for W in WINDOWS:
            # count the (query,key) pairs the engine actually evaluates
            pairs_tree = sum(_F(int(T.pos[i]) + 1, W) - _F(int(T.pos[i]), W) for i in range(T.U))
            c = cost(T, W, D=8, H=1, dh=4, nkv=1, F=8)
            ca = 14 * 4
            assert c["flat"] - c["tree"] == pytest.approx(
                sum((T.m[v] - 1) * (c["c_tok"] * T.lens[v] + ca * (_F(int(T.off[v] + T.lens[v]), W) - _F(int(T.off[v]), W)))
                    for v in range(T.n)))
            assert c["tree"] == pytest.approx(c["c_tok"] * T.U + ca * pairs_tree)
            assert c["tree"] <= c["flat"]
    for P in (1024, 4096):
        assert plan(Tree([-1, 0], [P, 300]))[0] == "flat"                # B = 1: chain => no saving
        assert plan(Tree([-1, 0, 0], [8, 512, 512]))[0] == "flat"         # tiny prefix: guard
        assert plan(Tree([-1, 0, 0], [P, 512, 512]))[0] == "tree"


def test_nonbitwise_attention_can_flip_router_counts():
    """Why the forward must be BITWISE: an ulp-level difference in h (segment blocking) flips a top-k decision for an
    adversarial router row, changing the integer load counters by O(w).  The aligned det engine cannot flip (h equal)."""
    T = Tree([-1, 0, 0, 0], [13, 5, 6, 9])
    F, rows = T.flatten()
    rng = np.random.default_rng(3)
    q, k, v = (rng.standard_normal((T.U, 8)).astype(np.float32) * 3 for _ in range(3))
    hA, _ = attn_fwd(T, q, k, v, np.float32(0.5), None, 8, 8, det=True, blocking="segment")
    hB, _ = attn_fwd(F, q[rows], k[rows], v[rows], np.float32(0.5), None, 8, 8, det=True)
    hC, _ = attn_fwd(T, q, k, v, np.float32(0.5), None, 8, 8, det=True)
    hA, hB, hC = (x.astype(np.float64) for x in (hA[rows], hB, hC[rows]))
    i = int(np.argmax(np.abs(hA - hB).sum(1)))
    dlt, mid = hA[i] - hB[i], hA[i] + hB[i]
    u = dlt - (dlt @ mid) / (mid @ mid) * mid                  # u.(hA+hB) = 0, u.(hA-hB) > 0
    Wr = np.zeros((8, 4))
    Wr[:, 1] = u / np.abs(u).max()                              # expert 0: logit 0; expert 1: +-tiny; 2,3: -1e3
    za, zb, zc = hA @ Wr, hB @ Wr, hC @ Wr
    za[:, 2:] = zb[:, 2:] = zc[:, 2:] = -1e3
    ca, cb, cc = (router_stats(F, z, 1)["counts"] for z in (za, zb, zc))
    assert not np.array_equal(ca, cb) and np.array_equal(cb, cc)


def test_radix_tree_end_to_end_attention():
    """token sequences -> radix tree -> embeddings -> tree attention == per-sequence dense attention."""
    rng = np.random.default_rng(11)
    base = list(rng.integers(0, 4, 20))
    seqs = [base[:int(rng.integers(1, 21))] + list(rng.integers(0, 4, int(rng.integers(0, 6)))) for _ in range(9)]
    T, toks = radix_tree(seqs)
    emb = rng.standard_normal((4, 3, 5))                     # token id -> (q, k, v) embeddings
    q, k, v = emb[toks, 0], emb[toks, 1], emb[toks, 2]
    for W in (None, 3):
        o, _ = attn_fwd(T, q, k, v, -0.4, W, 4, 4)
        for nd in range(T.n):
            if T.ends[nd]:
                sq = np.asarray(seqs[[tuple(s) for s in seqs].index(tuple(toks[T.idx[nd]]))])
                oo, _ = dense_ref(emb[sq, 0], emb[sq, 1], emb[sq, 2], -0.4, W)
                assert np.abs(oo - o[T.idx[nd]]).max() < 1e-14


# ===============================================================================================================
# Part 3: hybrid — the Mamba block on the attention engine's Tree / pool layout
# ===============================================================================================================
def _pool_inputs(T, prm, seed, jump=0.1):
    rng = np.random.default_rng(seed)
    Dc, H, P = prm["w"].shape[1], prm["H"], prm["P"]
    seg = np.zeros(T.U, int)
    for v in range(T.n):                                   # segment ids non-decreasing along every path
        r = slice(int(T.start[v]), int(T.start[v] + T.lens[v]))
        p = int(T.parent[v])
        base = 0
        while p >= 0 and T.lens[p] == 0:
            p = int(T.parent[p])
        if p >= 0:
            base = seg[T.start[p] + T.lens[p] - 1]
        seg[r] = base + np.cumsum(rng.random(int(T.lens[v])) < jump)
    return (rng.normal(0, 1, (T.U, Dc)), rng.normal(-0.5, 1.2, (T.U, H)), seg, rng.normal(0, 1, (T.U, H, P)))


@pytest.mark.parametrize("which", ["radix_with_internal_end", "forest"])
def test_mamba_block_on_attention_tree_equals_flattened(which):
    """Same Tree as the attention engine: outputs == T.flatten() chain forest (pool rows mapped through `rows`), and the
    tree backward with ybar = T.w * g equals the scatter-sum of the flattened backward with ybar = omega_seq * g."""
    if which == "radix_with_internal_end":
        rng = np.random.default_rng(0)
        base = list(rng.integers(0, 5, 150))
        seqs = [base + [1, 2, 3], base + [1, 2, 3, 4, 4], base[:140], base + [9] * 30, base[:70] + [7] * 5]
        T, _ = radix_tree(seqs)
    else:
        T = Tree([-1, 0, 0, -1, 3, 3], [131, 2, 60, 5, 0, 7], ends=[0, 1, 2, 0, 1, 1])
    prm = make_prm(3)
    xbc, dt, seg, g = _pool_inputs(T, prm, 4)
    ys, st = H1.mamba_tree_forward(prm, H1.nodes_from_tree(T, xbc, dt, seg, T.w[T.node_of][:, None, None] * g))
    gt = H1.mamba_tree_backward(st)
    Tf, rows = T.flatten()
    om = Tf.w[Tf.node_of][:, None, None]
    yf, stf = H1.mamba_tree_forward(prm, H1.nodes_from_tree(Tf, xbc[rows], dt[rows], seg[rows], om * g[rows]))
    gf = H1.mamba_tree_backward(stf)
    y_tree = np.zeros((T.U, prm["H"], prm["P"]))
    for v in range(T.n):
        y_tree[T.start[v]:T.start[v] + T.lens[v]] = ys[v]
    y_flat = np.concatenate([y for y in yf if len(y)]) if Tf.U else np.zeros((0,))
    assert np.max(np.abs(y_flat - y_tree[rows])) < 1e-11 * max(1, np.max(np.abs(y_tree)))
    for key in ("xbc", "dt"):
        tree_pool = np.concatenate([a for a in gt[key] if len(a)])
        flat_pool = np.concatenate([a for a in gf[key] if len(a)])
        acc = np.zeros_like(tree_pool)
        np.add.at(acc, rows, flat_pool)
        assert np.max(np.abs(acc - tree_pool)) < 1e-11 * max(1, np.max(np.abs(acc))), key
    for key in ("w", "cb", "A_log", "dt_bias", "D"):
        assert np.max(np.abs(gt[key] - gf[key])) < 1e-11 * max(1, np.max(np.abs(gf[key]))), key
