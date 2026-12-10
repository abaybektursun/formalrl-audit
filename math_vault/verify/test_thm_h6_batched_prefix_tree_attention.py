"""Machine verification for H6: impl/h6_batched_prefix_tree_attention.py (batched-prefix bitwise tree attention).
Run:  OMP_NUM_THREADS=1 python -m pytest verify/test_thm_h6_batched_prefix_tree_attention.py -q
"""
import math
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "impl"), str(ROOT / "verify")]
import h6_batched_prefix_tree_attention as H6  # noqa: E402
from h1_tree_attention import Tree, radix_tree, attn_fwd  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402


def bits(a):
    a = np.ascontiguousarray(a)
    return a.view({4: np.uint32, 8: np.uint64}[a.dtype.itemsize])


def fork(P, lens):
    return Tree([-1] + [0] * len(lens), [P] + list(lens))


TREES = [fork(13, [5]), fork(37, [11, 3]), fork(37, [9, 1, 20, 6]), fork(29, [4, 7, 2, 9, 3, 12, 1, 6]),
         Tree([-1, 0, 0, 0, 2, 2, 5], [23, 11, 5, 20, 9, 0, 3]),                 # fork inside a fork, empty edge
         Tree([-1, 0, 1, 1, 0], [10, 6, 4, 9, 3], ends=[0, 1, 1, 1, 1])]         # sequence ending at an internal node
CFG = [(4, 3), (7, 5), (8, 64), (1, 2)]                                         # (Bk, Bq): P not divisible by Bk
WINDOWS = [None, 5, 13]


def inputs(T, d, seed, amp=3.0, fmt="f32"):
    rng = np.random.default_rng(seed)
    q, k, v = (rng.standard_normal((T.U, d)) * amp for _ in range(3))
    if fmt == "f64":
        return q, k, v
    q, k, v = (x.astype(np.float32) for x in (q, k, v))
    return (rn_1_8_7(q), rn_1_8_7(k), rn_1_8_7(v)) if fmt == "bf16" else (q, k, v)


# ------------------------------------------------------------------------------------------------ forward
def rotate(ti, si, wi, off=0):
    """One (Bk, Bq) per (tree, sink, window) combination, rotating so every config meets every tree/sink/window."""
    return [CFG[(ti + 2 * si + wi + off) % len(CFG)]]


@pytest.mark.parametrize("fmt,amp,off", [("f32", 3.0, 0), ("bf16", 3.0, 1), ("f32", 40.0, 2)])
def test_forward_bitwise_equals_pernode_and_flattened(fmt, amp, off):
    """amp = 40: logits ~1e3, most p underflow to 0 (signed-zero / underflow paths)."""
    for ti, T in enumerate(TREES):
        F, rows = T.flatten()
        q, k, v = inputs(T, 8, ti, amp, fmt)
        for si, s in enumerate((np.float32(0.5), np.float32(-np.inf))):
            for wi, W in enumerate(WINDOWS):
                for Bk, Bq in rotate(ti, si, wi, off):
                    o, l = H6.fwd_stacked(T, q, k, v, s, W, Bk, Bq)
                    on, ln = attn_fwd(T, q, k, v, s, W, Bk, Bq + 1, det=True)
                    of, lf = attn_fwd(F, q[rows], k[rows], v[rows], s, W, Bk, 4, det=True)
                    assert np.array_equal(bits(o), bits(on)) and np.array_equal(bits(l), bits(ln))
                    assert np.array_equal(bits(o[rows]), bits(of)) and np.array_equal(bits(l[rows]), bits(lf))


@pytest.mark.parametrize("D", [64, 128, 192])
def test_forward_bitwise_production_tiles(D):
    """Production block BK = 64, fork at P = 150 (straddling tile), B = 4, bf16 operands."""
    T = fork(150, [20, 7, 33, 1])
    q, k, v = inputs(T, D, D, 1.0, "bf16")
    bq = H6.FWD_TILE[D][0]
    o, l = H6.fwd_stacked(T, q, k, v, np.float32(0.25), None, H6.BLOCK_K, bq)
    on, ln = attn_fwd(T, q, k, v, np.float32(0.25), None, H6.BLOCK_K, bq, det=True)
    assert np.array_equal(bits(o), bits(on)) and np.array_equal(bits(l), bits(ln))


def dense(q, k, v, s, W, G):
    """Independent binary64 oracle on ONE sequence: two-pass softmax with sink, dense backward."""
    n, d = q.shape
    sc = 1 / math.sqrt(d)
    t, j = np.arange(n)[:, None], np.arange(n)[None, :]
    msk = (j <= t) & ((j > t - W) if W is not None else True)
    S = np.where(msk, q @ k.T * sc, -np.inf)
    M = np.maximum(S.max(1), s)
    e = np.exp(S - M[:, None])
    Z = np.exp(s - M) + e.sum(1)
    P = e / Z[:, None]
    o, lse = P @ v, M + np.log(Z)
    Dt = (G * o).sum(1)
    dS = P * (G @ v.T - Dt[:, None])
    return o, lse, dS @ k * sc, dS.T @ q * sc, P.T @ G, -np.sum(np.exp(s - lse) * Dt)


@pytest.mark.parametrize("W", WINDOWS)
def test_fp64_forward_backward_vs_dense_oracle(W):
    for ti, T in enumerate(TREES):
        F, rows = T.flatten()
        q, k, v = inputs(T, 6, 10 + ti, 1.5, "f64")
        rng = np.random.default_rng(ti)
        Gf = rng.standard_normal((F.U, 6))                   # per-copy cotangents of the flattened model
        dO = np.zeros_like(q)
        np.add.at(dO, rows, Gf)                              # path-summed (THM-H1 Thm 3)
        ref = [np.zeros_like(q) for _ in range(3)] + [0.0]
        for c in range(F.n):
            r, fr = rows[F.start[c]:F.start[c] + F.lens[c]], slice(F.start[c], F.start[c] + F.lens[c])
            oo, ll, dq, dk, dv, ds = dense(q[r], k[r], v[r], 0.3, W, Gf[fr])
            o, lse = H6.fwd_stacked(T, q, k, v, 0.3, W, 4, 3)
            assert np.abs(o[r] - oo).max() < 1e-11 and np.abs(lse[r] - ll).max() < 1e-11
            for a, b in zip(ref[:3], (dq, dk, dv)):
                np.add.at(a, r, b)
            ref[3] += ds
        o, lse = H6.fwd_stacked(T, q, k, v, 0.3, W, 4, 3)
        for det in (True, False):
            got = H6.bwd_stacked(T, q, k, v, 0.3, o, lse, dO, W, 4, 3, det=det)
            for a, b in zip(got, ref):
                assert np.max(np.abs(a - b)) < 1e-11 * max(1.0, np.max(np.abs(b)))


# ------------------------------------------------------------------------------------------------ backward
@pytest.mark.parametrize("fmt", ["f32", "bf16"])
def test_backward_bitwise_equals_pernode_fixed_order(fmt):
    for ti, T in enumerate(TREES):
        q, k, v = inputs(T, 8, 20 + ti, 3.0, fmt)
        dO = np.random.default_rng(ti).standard_normal((T.U, 8)).astype(np.float32)
        for si, s in enumerate((np.float32(0.5), np.float32(-np.inf))):
            for wi, W in enumerate(WINDOWS):
                for Bk, Bq in rotate(ti, si, wi, fmt == "bf16"):
                    o, lse = H6.fwd_stacked(T, q, k, v, s, W, Bk, Bq)
                    a = H6.bwd_stacked(T, q, k, v, s, o, lse, dO, W, Bk, Bq)
                    b = H6.bwd_pernode(T, q, k, v, s, o, lse, dO, W, Bk, Bq + 2)
                    assert all(np.array_equal(bits(x), bits(y)) for x, y in zip(a, b))


@pytest.mark.parametrize("seed", range(6))
def test_random_trees_not_preorder_bitwise_fwd_bwd(seed):
    """Random forests (node ids NOT in DFS preorder, empty edges, internal sequence ends), random branching and lengths;
    fwd vs per-node and flattened, bwd stacked vs per-node, binary32 with (1,8,7) operands."""
    rng = np.random.default_rng(100 + seed)
    n = int(rng.integers(4, 14))
    par = [-1] + [(-1 if rng.random() < 0.1 else int(rng.integers(0, v))) for v in range(1, n)]
    lens = [int(rng.integers(0, 12)) if rng.random() > 0.2 else 0 for _ in range(n)]
    lens[0] = max(lens[0], 1)
    nch = np.bincount([p for p in par if p >= 0], minlength=n)
    ends = [1 if nch[v] == 0 or rng.random() < 0.2 else 0 for v in range(n)]
    for v in range(n):
        if ends[v] and len(Tree(par, lens).idx[v]) == 0:
            lens[v] = 1
    T = Tree(par, lens, ends)
    F, rows = T.flatten()
    q, k, v = inputs(T, 8, seed, 3.0, "bf16")
    dO = rng.standard_normal((T.U, 8)).astype(np.float32)
    s, W, Bk, Bq = np.float32(rng.normal()), [None, 3, 9][seed % 3], int(rng.integers(1, 9)), int(rng.integers(1, 9))
    o, l = H6.fwd_stacked(T, q, k, v, s, W, Bk, Bq)
    on, ln = attn_fwd(T, q, k, v, s, W, Bk, Bq, det=True)
    of, lf = attn_fwd(F, q[rows], k[rows], v[rows], s, W, Bk, 5, det=True)
    assert np.array_equal(bits(o), bits(on)) and np.array_equal(bits(l), bits(ln))
    assert np.array_equal(bits(o[rows]), bits(of)) and np.array_equal(bits(l[rows]), bits(lf))
    a = H6.bwd_stacked(T, q, k, v, s, o, l, dO, W, Bk, Bq)
    b = H6.bwd_pernode(T, q, k, v, s, o, l, dO, W, Bk, 3)
    assert all(np.array_equal(bits(x), bits(y)) for x, y in zip(a, b))


def test_radix_tree_end_to_end_bitwise():
    rng = np.random.default_rng(7)
    base = list(rng.integers(0, 50, 45))
    seqs = [base + list(rng.integers(0, 50, int(rng.integers(1, 15)))) for _ in range(6)] + [base[:30]]
    T, _ = radix_tree(seqs)
    F, rows = T.flatten()
    q, k, v = inputs(T, 8, 3, 2.0, "bf16")
    o, l = H6.fwd_stacked(T, q, k, v, np.float32(0.1), None, 8, 4)
    of, lf = attn_fwd(F, q[rows], k[rows], v[rows], np.float32(0.1), None, 8, 16, det=True)
    assert np.array_equal(bits(o[rows]), bits(of)) and np.array_equal(bits(l[rows]), bits(lf))
    dO = rng.standard_normal(o.shape).astype(np.float32)
    a = H6.bwd_stacked(T, q, k, v, np.float32(0.1), o, l, dO, None, 8, 4)
    b = H6.bwd_pernode(T, q, k, v, np.float32(0.1), o, l, dO, None, 8, 4)
    assert all(np.array_equal(bits(x), bits(y)) for x, y in zip(a, b))


def test_schedule_order_mutants_are_detected():
    """Mutants: (i) visiting key blocks in reverse order (forward), (ii) reversing the item order inside each block
    (backward fixed order) -- both must break bitwise equality."""
    T = fork(37, [9, 20, 6])
    q, k, v = inputs(T, 8, 0, 3.0, "f32")
    dO = np.random.default_rng(0).standard_normal((T.U, 8)).astype(np.float32)
    s, items = np.float32(0.5), H6.schedule(T, 8)
    o, l = attn_fwd(T, q, k, v, s, None, 8, 8, det=True)
    om, _ = H6.fwd_stacked(T, q, k, v, s, None, 8, 8, items=items[::-1])
    assert not np.array_equal(bits(o), bits(om))
    swapped = [it for j in sorted({it[0] for it in items}) for it in [x for x in items if x[0] == j][::-1]]
    a = H6.bwd_pernode(T, q, k, v, s, o, l, dO, None, 8, 8)
    b = H6.bwd_stacked(T, q, k, v, s, o, l, dO, None, 8, 8, items=swapped)
    assert not np.array_equal(bits(a[1]), bits(b[1])) and np.abs(a[1] - b[1]).max() < 1e-5 * np.abs(a[1]).max()


# ------------------------------------------------------------------------------------------------ schedule rules
def test_straddling_tile_is_per_branch_and_prefix_tiles_are_shared():
    P, Bk, lens = 37, 8, [9, 1, 20, 6]
    T = fork(P, lens)
    items = H6.schedule(T, Bk)
    for j, o, segs in items:
        nodes = [sg[2] for sg in segs]
        if (j + 1) * Bk <= P:                                # block inside the prefix: one item, all B+1 nodes
            assert o == 0 and nodes == list(range(len(lens) + 1))
        elif j * Bk < P:                                     # straddling block j = P // Bk: per branch
            assert nodes == [o] and (o == 0 or T.idx[o][j * Bk:(j + 1) * Bk][P % Bk - 1] == T.idx[0][P - 1])
    straddle = [o for j, o, _ in items if j == P // Bk]
    assert straddle == [0, 1, 2, 3, 4]
    assert [j for j, *_ in items] == sorted(j for j, *_ in items)


def test_sharing_a_split_straddle_tile_breaks_bitwise():
    """Counterexample: splitting the straddling tile at the fork (prefix part shared, branch part separate) is the
    'segment' blocking -- algebraically equal but not bitwise."""
    T = fork(13, [5, 6, 9])
    F, rows = T.flatten()
    q, k, v = inputs(T, 8, 3, 3.0, "f32")
    o, _ = attn_fwd(T, q, k, v, np.float32(0.5), None, 8, 8, det=True, blocking="segment")
    of, _ = attn_fwd(F, q[rows], k[rows], v[rows], np.float32(0.5), None, 8, 8, det=True)
    diff = np.abs(o[rows] - of)
    assert (diff > 0).any() and diff.max() <= 8 * np.finfo(np.float32).eps * np.abs(of).max()


# ------------------------------------------------------------------------------------------------ model + guard
@pytest.mark.parametrize("B", [1, 2, 4, 8, 16, 17])
def test_saving_identity_and_guard(B):
    P, L, Bk = 1000, 128, 64
    T = fork(P, [L] * B)
    md = H6.model(T, D=128, Bk=Bk)
    saved = md["kv_sh_pn"] - md["kv_sh_st"]
    assert saved == (B - -(-B // H6.CLUSTER_MAX)) * (P // Bk) * Bk      # (B-1) P_shared rows for B <= 16
    assert md["bytes_fwd_pn"] - md["bytes_fwd_st"] == saved * 4 * 128 * 32
    mode, _ = H6.plan(T, D=128)
    assert mode == ("pernode" if B == 1 else "stacked")
    if B == 1:
        assert md["t_fwd_pn"] == md["t_fwd_st"] and md["speedup"] == 1.0


def test_closed_form_fork_guard_equals_schedule_model():
    for B in (1, 2, 3, 16, 17):
        for P in (5, 63, 64, 150, 1000):
            for L in (1, 7, 130):
                T = fork(P, [L] * B)
                assert H6._counts(T) == H6.fork_counts(B, P, L)
                ma, mb = H6.plan(T)[1], H6.plan_fork(B, P, L)[1]
                assert all(ma[x] == mb[x] for x in ma)


@pytest.mark.parametrize("B,P,L,g,mode", [
    (4, 1024, 128, 1, "stacked"), (16, 32768, 128, 1, "stacked"),      # memory-bound per-node shared phase
    (1, 8192, 128, 1, "pernode"), (8, 50, 128, 1, "pernode"),          # chain; prefix < one key block
    (16, 4096, 1024, 1, "pernode"), (16, 4096, 1024, 4, "pernode"),    # g*L >= 2*ridge: nothing to save
    (4, 32768, 128, 4, "pernode"), (2, 32768, 64, 4, "pernode")])      # prefix's own P^2 attention dominates
def test_guard_cells(B, P, L, g, mode):
    for D in (64, 128):
        got, md = H6.plan_fork(B, P, L, D, H=32, nkv=32 // g)
        assert got == mode
        if mode == "pernode":
            assert md["speedup"] < H6.GUARD_MIN_SPEEDUP or md["kv_sh_pn"] == md["kv_sh_st"]
        if g * L >= 2 * md["ridge"]:
            assert md["speedup"] < 1.0                                  # stacking would be a slowdown (sync cost)


def test_guard_short_prefix_and_dropin_entry_bitwise():
    assert H6.plan(fork(50, [128] * 8), D=64)[0] == "pernode"               # prefix < one key block: nothing shared
    T = fork(150, [20, 7, 33, 1])
    q, k, v = inputs(T, 64, 1, 1.0, "bf16")
    a = H6.attention_fwd(T, q, k, v, np.float32(0.5))
    b = H6.attention_fwd(T, q, k, v, np.float32(0.5), H=1, nkv=1, D_model=64)
    c = attn_fwd(T, q, k, v, np.float32(0.5), None, 64, 64, det=True)
    assert all(np.array_equal(bits(x), bits(y)) for p in (a, b) for x, y in zip(p, c))


def test_sram_budget():
    for D in (64, 128, 192):
        for bwd in (False, True):
            assert H6.sram_bytes(D, bwd) <= 192 * 1024
    assert H6.sram_bytes(128) == 131584 and H6.sram_bytes(128, True) == 147712
