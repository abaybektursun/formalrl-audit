"""Machine verification for THM-I2: tests impl/i2_varlen_compaction.py (and through it the I1 attention, A3 conv and A8
scan kernels on packed data) against independent per-row binary64 oracles on adversarial length vectors, complex-step
derivatives, (1,8,7) parity, and the padded-vs-packed cost table with the pad-ratio guard.
Run:  OMP_NUM_THREADS=1 python -m pytest verify/test_thm_i2_varlen_compaction.py -q
"""
import json
import math
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "impl"))
sys.path.insert(0, str(ROOT / "verify"))
import i2_varlen_compaction as I2  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402
from test_thm_a8_tiled_semisep_scan import oracle as scan_oracle  # noqa: E402
from test_thm_i1_wide_asymmetric_softmax import oracle as attn_oracle  # noqa: E402

BENCH = ROOT / "benchmarks" / "i2_varlen"
LENGTH_SETS = {   # zeros, ones, tile/chunk edges (I1 tiles: 16 rows/head, 64 keys; A8 chunk 128), one long + short
    "edges": [0, 1, 63, 64, 65, 0, 17, 129],
    "chunk_straddle": [130, 0, 1, 127, 129, 5],
    "many_tiny": [1, 2, 1, 3, 1, 1, 2, 9, 1, 1],
    "one_long": [300, 3, 2, 1],
}


def row_slices(L):
    cu = I2.offsets(L)
    return [slice(int(cu[b]), int(cu[b + 1])) for b in range(len(L))]


# ---------------------------------------------------------------------------------------------- packing basics
def test_pack_unpack_offsets_guard():
    rng = np.random.default_rng(0)
    L = [0, 3, 7, 7, 1, 0]
    X = rng.normal(0, 1, (6, 7, 5))
    Xp, cu = I2.pack(X, L)
    assert list(cu) == [0, 0, 3, 10, 17, 18, 18] and Xp.shape == (18, 5)
    assert list(I2.segment_ids(cu)) == [1] * 3 + [2] * 7 + [3] * 7 + [4]
    Y = I2.unpack(Xp, cu, 7)
    for b, l in enumerate(L):
        assert np.array_equal(Y[b, :l], X[b, :l]) and np.all(Y[b, l:] == 0)
    assert I2.pad_ratio(L, 7) == pytest.approx(1 - 18 / 42)
    assert I2.plan([1024] * 8, 1024) == "padded"                       # dense: zero overhead (nothing is copied)
    assert I2.plan([1024] * 19 + [0], 1024) == "packed"                # exactly 5 % padding -> packed (>=)
    assert I2.plan([1024] * 20 + [1023], 1024) == "padded"
    assert I2.plan([970], 1024) == "padded"          # 5.3 % but only 54 padding tokens < one 128-row GEMM tile
    assert I2.plan([896], 1024) == "packed"          # 128 padding tokens = 12.5 %
    Xe, cue = I2.pack(X[:2, :0], [0, 0])
    assert Xe.shape == (0, 5) and list(cue) == [0, 0, 0]


# ---------------------------------------------------------------------------------------------- attention
@pytest.mark.parametrize("name", list(LENGTH_SETS))
@pytest.mark.parametrize("W,sink", [(None, False), (5, True), (2, False)])
def test_packed_attention_equals_per_row(name, W, sink):
    L = LENGTH_SETS[name]
    T = sum(L)
    rng = np.random.default_rng(len(L) + T)
    q, k, v = rng.normal(0, 1, (4, T, 32)), rng.normal(0, 1, (1, T, 32)), rng.normal(0, 1, (1, T, 24))
    s = rng.normal(0, 1, 4) if sink else None
    do = rng.normal(0, 1, (4, T, 24))
    cu = I2.offsets(L)
    o, lse = I2.attention_fwd(q, k, v, cu, s, W)
    dq, dk, dv, ds = I2.attention_bwd(q, k, v, o, lse, do, cu, s, W)

    def per_row(q, k, v, s):
        parts = [attn_oracle(q[:, r], k[:, r], v[:, r], s, W)[0] for r in row_slices(L) if r.stop > r.start]
        return np.concatenate(parts, 1)

    assert np.max(np.abs(o - per_row(q, k, v, s))) < 1e-11
    for nm, g in (("q", dq), ("k", dk), ("v", dv)) + ((("s", ds),) if sink else ()):
        args = dict(q=q, k=k, v=v, s=s)
        V = rng.normal(0, 1, np.shape(args[nm]))
        args[nm] = args[nm] + 1e-30j * V
        ref = float(np.imag(np.sum(per_row(**args) * do)) / 1e-30)
        assert abs(float(np.sum(g * V)) - ref) <= 1e-11 * max(1, abs(ref)), (nm, name)


# ---------------------------------------------------------------------------------------------- conv
def conv_row_oracle(w, cb, x):
    K, T = w.shape[0], x.shape[0]
    xe = np.concatenate([np.zeros((K - 1, x.shape[1]), dtype=x.dtype), x])
    v = cb + sum(w[k] * xe[np.arange(T) + K - 1 - k] for k in range(K))
    return v / (1 + np.exp(-v))


@pytest.mark.parametrize("name", list(LENGTH_SETS))
def test_packed_conv_equals_per_row_and_is_bitwise(name):
    L = LENGTH_SETS[name]
    T = sum(L)
    rng = np.random.default_rng(T)
    w, cb, x, ybar = rng.normal(0, 0.5, (4, 6)), rng.normal(0, 0.2, 6), rng.normal(0, 1, (T, 6)), rng.normal(0, 1, (T, 6))
    cu = I2.offsets(L)
    y, _ = I2.conv_forward(w, cb, x, cu)
    rows = [r for r in row_slices(L) if r.stop > r.start]
    assert np.max(np.abs(y - np.concatenate([conv_row_oracle(w, cb, x[r]) for r in rows]))) < 1e-13
    xb, wb, cbb = I2.conv_backward(w, cb, x, cu, ybar)
    for nm, g in (("x", xb), ("w", wb), ("cb", cbb)):
        args = dict(w=w, cb=cb, x=x)
        V = rng.normal(0, 1, args[nm].shape)
        args[nm] = args[nm] + 1e-30j * V
        ref = float(np.imag(sum(np.sum(conv_row_oracle(args["w"], args["cb"], args["x"][r]) * ybar[r]) for r in rows)) / 1e-30)
        assert abs(float(np.sum(g * V)) - ref) <= 1e-11 * max(1, abs(ref)), nm
    x32, w32, cb32 = x.astype(np.float32), w.astype(np.float32), cb.astype(np.float32)
    yp, _ = I2.conv_forward(w32, cb32, x32, cu)
    yr = np.concatenate([I2.conv_forward(w32, cb32, x32[r], I2.offsets([r.stop - r.start]))[0] for r in rows])
    assert yp.dtype == np.float32 and np.array_equal(yp, yr)          # same per-token op sequence: bitwise


# ---------------------------------------------------------------------------------------------- scan
def scan_problem(T, H=2, G=1, P=3, N=4, seed=0):
    rng = np.random.default_rng(seed)
    return dict(x=rng.normal(0, 1, (T, H, P)), dt=rng.normal(-0.5, 1.2, (T, H)), A_log=rng.uniform(-1, 1, H),
                B=rng.normal(0, 0.5, (T, G, N)), C=rng.normal(0, 0.5, (T, G, N)), dt_bias=rng.normal(0, 0.3, H),
                D=rng.normal(0, 1, H))


def scan_rows(pr, L, dt_min=0.02, dt_max=4.0):
    out = []
    for r in row_slices(L):
        if r.stop == r.start:
            continue
        H, P, N = pr["x"].shape[1], pr["x"].shape[2], pr["B"].shape[2]
        y, _ = scan_oracle(pr["x"][r], pr["dt"][r], pr["A_log"], pr["B"][r], pr["C"][r], np.zeros(r.stop - r.start, int),
                           pr["dt_bias"], pr["D"], np.zeros((H, N, P)), dt_min, dt_max)
        out.append(y)
    return np.concatenate(out)


@pytest.mark.parametrize("name", list(LENGTH_SETS))
def test_packed_scan_equals_per_row(name):
    """Chunks of 128 straddle segments; the state is reset at every segment start."""
    L = LENGTH_SETS[name]
    T = sum(L)
    pr = scan_problem(T, seed=T)
    cu = I2.offsets(L)
    y, ctx = I2.scan_forward(pr["x"], pr["dt"], pr["A_log"], pr["B"], pr["C"], cu, pr["dt_bias"], pr["D"], 0.02, 4.0)
    ref = scan_rows(pr, L)
    assert np.max(np.abs(y - ref)) < 1e-11 * max(1, np.max(np.abs(ref)))
    rng = np.random.default_rng(1)
    ybar = rng.normal(0, 1, y.shape)
    g = I2.scan_backward(ybar, ctx)
    for nm in ("x", "dt", "A_log", "B", "C", "dt_bias", "D"):
        V = rng.normal(0, 1, np.shape(pr[nm]))
        prc = dict(pr)
        prc[nm] = pr[nm] + 1e-30j * V
        refd = float(np.imag(np.sum(scan_rows(prc, L) * ybar)) / 1e-30)
        assert abs(float(np.sum(g[nm] * V)) - refd) <= 1e-10 * max(1, abs(refd)), (nm, name)


# ---------------------------------------------------------------------------------------------- padding cotangents
def test_padding_cotangents_must_be_zero_in_the_padded_baseline():
    """Right padding never changes valid outputs of causal operators, but a nonzero cotangent on a padding position
    leaks into valid-token gradients through attention keys; the packed path has no padding, and unpack() scatters
    gradients into zeros."""
    L, Tmax = [5, 9], 9
    rng = np.random.default_rng(2)
    q = rng.normal(0, 1, (4, 2, Tmax, 16))
    kv = rng.normal(0, 1, (2, 1, 2, Tmax, 16))
    q[:, 0, 5:] = rng.normal(0, 3, (4, 4, 16))                         # garbage in padding (non-saturating)
    o_pad = [attn_oracle(q[:, b], kv[0][:, b], kv[1][:, b])[0] for b in range(2)]
    o_valid = attn_oracle(q[:, 0, :5], kv[0][:, 0, :5], kv[1][:, 0, :5])[0]
    assert np.max(np.abs(o_pad[0][:, :5] - o_valid)) < 1e-12          # forward: causality protects valid rows
    do = rng.normal(0, 1, (4, Tmax, 16))
    k0 = kv[0][:, 0]
    V = rng.normal(0, 1, k0.shape)

    def dk_dir(dO):
        oc, _ = attn_oracle(q[:, 0], k0 + 1e-30j * V, kv[1][:, 0])
        return float(np.imag(np.sum(oc * dO)) / 1e-30)

    dO0 = do.copy(); dO0[:, 5:] = 0
    assert abs(dk_dir(do) - dk_dir(dO0)) > 1e-3                        # leaks unless padding cotangents are zeroed
    Y = I2.unpack(np.ones((14, 3)), I2.offsets(L), Tmax)
    assert np.all(Y[0, 5:] == 0)


# ---------------------------------------------------------------------------------------------- (1,8,7) parity
@pytest.mark.parametrize("L", [[130, 7, 64, 1, 90], [65, 64, 3, 200], [1] * 40 + [129]])
def test_low_mantissa_packed_attention_is_bitwise_per_row(L):
    """(1,8,7)/binary32 engine: with per-segment tiling (query and key tiles start at each segment's start, clipped
    at its end) a packed row runs the same tile shapes and sequence as alone, so packed attention is BITWISE the
    per-row attention — forward and dQ, dK, dV — whatever else is in the batch (band W = 9 here)."""
    T = sum(L)
    rng = np.random.default_rng(4)
    q, k, v = (rn_1_8_7(rng.normal(0, 1, sh)).astype(np.float32) for sh in ((4, T, 64), (1, T, 64), (1, T, 48)))
    do = rn_1_8_7(rng.normal(0, 1, (4, T, 48))).astype(np.float32)
    cu = I2.offsets(L)
    o_p, l_p = I2.attention_fwd(q, k, v, cu, None, 9, eng="bf16")
    g_p = I2.attention_bwd(q, k, v, o_p, l_p, do, cu, None, 9, eng="bf16")
    for r in row_slices(L):
        c1 = I2.offsets([r.stop - r.start])
        o1, l1 = I2.attention_fwd(q[:, r], k[:, r], v[:, r], c1, None, 9, eng="bf16")
        g1 = I2.attention_bwd(q[:, r], k[:, r], v[:, r], o1, l1, do[:, r], c1, None, 9, eng="bf16")
        assert np.array_equal(o_p[:, r], o1) and np.array_equal(l_p[:, r], l1)
        for a, b in zip(g_p[:3], g1[:3]):
            assert np.array_equal(a[:, r], b)


def test_low_mantissa_packed_scan_close_to_per_row():
    """The scan's chunk boundaries move with the packing: equal in exact arithmetic, engine-level differences only."""
    L = [130, 7, 64, 1, 90]
    T = sum(L)
    cu = I2.offsets(L)
    pr = scan_problem(T, seed=5)
    y_p, _ = I2.scan_forward(pr["x"], pr["dt"], pr["A_log"], pr["B"], pr["C"], cu, pr["dt_bias"], pr["D"], 0.02, 4.0, eng="bf16x2")
    y_64, _ = I2.scan_forward(pr["x"], pr["dt"], pr["A_log"], pr["B"], pr["C"], cu, pr["dt_bias"], pr["D"], 0.02, 4.0)
    assert float(np.linalg.norm(y_p - y_64) / np.linalg.norm(y_64)) < 2 ** -7


# ---------------------------------------------------------------------------------------------- cost table + guard
def lengths_for(dist, B, Tmax, rng):
    if dist == "dense":
        return np.full(B, Tmax)
    if dist == "uniform":
        return rng.integers(1, Tmax + 1, B)
    if dist == "lognormal":
        return np.clip(np.round(np.exp(rng.normal(math.log(Tmax / 4), 1.0, B))), 1, Tmax).astype(int)
    return np.array([Tmax] + list(rng.integers(1, max(2, Tmax // 16), B - 1)))      # one long + many short


def test_cost_table_and_guard():
    rng = np.random.default_rng(0)
    rows = []
    for Tmax in (1024, 2048, 4096, 8192, 16384, 32768):
        for dist in ("dense", "uniform", "lognormal", "one_long"):
            L = lengths_for(dist, 16, Tmax, rng)
            c = I2.cost(L, Tmax)
            c["dist"] = dist
            rows.append({k: (v.item() if hasattr(v, "item") else v) for k, v in c.items()})
    BENCH.mkdir(parents=True, exist_ok=True)
    (BENCH / "thm_i2_cost.json").write_text(json.dumps(rows, indent=1, default=int))
    for r in rows:
        if r["dist"] == "dense":
            assert r["plan"] == "padded" and r["pad_ratio"] == 0 and abs(r["saving"]) < 1e-12
        else:
            assert r["plan"] == "packed" and r["saving"] > 0.3
            assert r["copy_bytes"] < 1e-3 * (r["padded_macs"] - r["packed_macs"])   # copies are negligible
    uni = [r["saving"] for r in rows if r["dist"] == "uniform"]
    assert 0.40 < min(uni) and max(uni) < 0.75


def test_input_validation_empty_batch_and_reused_ids():
    """Adversarial-audit repairs: an all-empty batch plans 'empty' (the layer is skipped instead of crashing),
    lengths above Tmax and inconsistent offsets are rejected, and the conv / scan kernels reject reused segment ids
    (ids 0, 1, 0 would leak across segments through the equality masks)."""
    assert I2.plan([0, 0, 0], 8) == "empty"
    with pytest.raises(ValueError):
        I2.pack(np.arange(8.0).reshape(2, 4, 1), [5, 2])
    q = np.zeros((4, 8, 16)); kv = np.zeros((1, 8, 16))
    with pytest.raises(ValueError):
        I2.attention_fwd(q, kv, kv, np.array([0, 5, 9]))
    with pytest.raises(ValueError):
        I2.conv_forward(np.ones((4, 2)), np.zeros(2), np.zeros((0, 2)), np.array([0, 0]))
    import a3_short_conv as A3I
    import a8_tiled_semisep_scan as A8
    with pytest.raises(ValueError):
        A3I.conv_fwd(np.ones((4, 2)), np.zeros(2), np.ones((6, 2)), np.zeros((3, 2)), np.array([0, 0, 1, 1, 0, 0]), np.full(3, -1))
    pr = scan_problem(6)
    with pytest.raises(ValueError):
        A8.ssd_forward(pr["x"], pr["dt"], pr["A_log"], pr["B"], pr["C"], np.array([0, 0, 1, 1, 0, 0]))
    with pytest.raises(ValueError):
        A8.ssd_forward(pr["x"], pr["dt"], pr["A_log"], pr["B"], pr["C"], None, eng="bf16")


@pytest.mark.parametrize("which", ["q", "k", "v", "do"])
@pytest.mark.parametrize("eng", ["fp64", "bf16"])
def test_nonfinite_value_in_one_document_never_reaches_another(eng, which):
    """With per-segment tiling no attention tile spans two segments, so a NaN / Inf in one document's V or K cannot reach
    another document through 0 * NaN inside a tile product — forward and backward (a straddling-tile kernel leaks:
    systems subagent, notes/coord1/SYS-I1.md §5). Inside the poisoned document the usual behaviour remains."""
    L = [70, 50, 80]
    T = sum(L)
    rng = np.random.default_rng(1)
    q, k, v = rng.normal(0, 1, (4, T, 32)), rng.normal(0, 1, (1, T, 32)), rng.normal(0, 1, (1, T, 24))
    do = rng.normal(0, 1, (4, T, 24))
    cu = I2.offsets(L)
    # straddling-tile kernels leak each of these into other documents (symbolic subagent's leak map: Q -> dk,
    # K -> dq, V -> o, dq, dk, dO -> dv, dk; confirmed by the systems subagent); per-segment tiles do not
    arr = dict(q=q[0], k=k[0], v=v[0], do=do[0])[which]
    arr[70 + 30] = np.nan                                             # inside document 1 (rows 70..119)
    o, lse = I2.attention_fwd(q, k, v, cu, eng=eng)
    dq, dk, dv, _ = I2.attention_bwd(q, k, v, o, lse, do, cu, eng=eng)
    for r in (slice(0, 70), slice(120, 200)):                         # documents 0 and 2
        for arr in (o[:, r], lse[:, r], dq[:, r], dk[:, r], dv[:, r]):
            assert np.all(np.isfinite(arr))



def test_padded_reference_needs_select_zero_filled_pads():
    """In a padded implementation, zeroing the padding cotangents is not enough: one NaN in a padding entry of Q makes
    the dK / dV of every valid key NaN (padding queries attend valid keys; 0 * NaN in dS^T Q / P^T dO). Pads must be
    zero-filled by select before the operator runs; the packed path has no pads."""
    rng = np.random.default_rng(3)
    Tmax, L = 12, 7
    q, k, v = rng.normal(0, 1, (4, Tmax, 16)), rng.normal(0, 1, (1, Tmax, 16)), rng.normal(0, 1, (1, Tmax, 8))
    do = rng.normal(0, 1, (4, Tmax, 8))
    do[:, L:] = 0                                                     # padding cotangents zeroed
    q[:, L + 2] = np.nan                                              # garbage in one padding query
    o, lse = I2.attention_fwd(q, k, v, I2.offsets([Tmax]))
    _, dk, dv, _ = I2.attention_bwd(q, k, v, o, lse, do, I2.offsets([Tmax]))
    assert np.all(np.isfinite(o[:, :L])) and not np.all(np.isfinite(dk[:, :L]))
    qz = np.where(np.arange(Tmax)[None, :, None] < L, q, 0)           # select-zero-fill the pads
    o, lse = I2.attention_fwd(qz, k, v, I2.offsets([Tmax]))
    _, dk, dv, _ = I2.attention_bwd(qz, k, v, o, lse, do, I2.offsets([Tmax]))
    assert np.all(np.isfinite(dk)) and np.all(np.isfinite(dv))
