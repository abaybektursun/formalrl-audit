"""Machine verification for THM-I4: impl/i4_dv_split_attention.py (D_V-split two-program forward for D = 512 attention)
against impl/i1 (bitwise o and lse; the two programs agree on lse bit for bit), a dense binary64 oracle, the backward
(I1's, on the identical outputs), SRAM <= 192 KiB, and the byte / FLOP / guard table at N = 1024..32768.
Run:  OMP_NUM_THREADS=1 python -m pytest verify/test_thm_i4_dv_split_attention.py -q
"""
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "impl"))
sys.path.insert(0, str(ROOT / "verify"))
import i1_wide_asymmetric_softmax as I1  # noqa: E402
import i4_dv_split_attention as I4  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402

BENCH = ROOT / "benchmarks" / "i4_dv_split"


def data(Hq, Hkv, N, D=512, seed=0):
    rng = np.random.default_rng(seed)
    r = lambda *s: rn_1_8_7(rng.normal(0, 1, s)).astype(np.float64)
    return r(Hq, N, D), r(Hkv, N, D), r(Hkv, N, D), rng.normal(0, 1, Hq)


def dense_oracle(q, k, v, sink, W, seg):
    Hq, N, D = q.shape
    G = Hq // k.shape[0]
    t = np.arange(N)
    seg = np.zeros(N, int) if seg is None else seg
    msk = (t[None, :] <= t[:, None]) & (seg[:, None] == seg[None, :])
    if W is not None:
        msk &= t[None, :] > t[:, None] - W
    o, lse = np.zeros((Hq, N, v.shape[2])), np.zeros((Hq, N))
    for h in range(Hq):
        S = np.where(msk, q[h] @ k[h // G].T / np.sqrt(D), -np.inf)
        m = np.maximum(S.max(1), sink[h])
        e = np.exp(S - m[:, None])
        Z = e.sum(1) + np.exp(sink[h] - m)
        o[h], lse[h] = (e / Z[:, None]) @ v[h // G], m + np.log(Z)
    return o, lse


@pytest.mark.parametrize("eng", ["fp64", "bf16"])
@pytest.mark.parametrize("W,seg", [(None, None), (100, None), (None, "segs")])
def test_split_forward_is_bitwise_i1(eng, W, seg):
    """Full query tiles (8 and 16 positions at G = 4) and full key tiles (64): o and lse bit for bit I1's."""
    q, k, v, sink = data(8, 2, 320)
    sg = None if seg is None else np.repeat(np.arange(3), [128, 64, 128])
    o1, l1 = I1.attn_fwd(q, k, v, sink, W, sg, eng)
    o4, l4 = I4.attn_fwd_split(q, k, v, sink, W, sg, eng)
    assert np.array_equal(o1, o4) and np.array_equal(l1, l4)


def test_ragged_tail_and_oracle():
    """Ragged N (last query and key tiles partial): fp64 bitwise; bf16 within a few ulp on rows meeting a ragged tile
    (numpy's sgemm switches kernels with the row count on ragged shapes; fixed MMA tiles on hardware do not).
    fp64 vs the dense binary64 oracle < 1e-11."""
    q, k, v, sink = data(8, 2, 300, seed=3)
    o1, l1 = I1.attn_fwd(q, k, v, sink)
    o4, l4 = I4.attn_fwd_split(q, k, v, sink)
    assert np.array_equal(o1, o4) and np.array_equal(l1, l4)
    ro, rl = dense_oracle(q, k, v, sink, None, None)
    assert np.max(np.abs(o4 - ro)) < 1e-11 * np.max(np.abs(ro)) and np.max(np.abs(l4 - rl)) < 1e-11 * np.max(np.abs(rl))
    b1, bl1 = I1.attn_fwd(q, k, v, sink, eng="bf16")
    b4, bl4 = I4.attn_fwd_split(q, k, v, sink, eng="bf16")
    assert np.max(np.abs(bl4 - bl1) / np.abs(bl1)) <= 2.0 ** -21 and np.max(np.abs(b4 - b1)) <= 2.0 ** -21 * np.max(np.abs(b1))


def test_backward_on_split_outputs_equals_i1():
    """The backward is I1's key-tile-stationary kernel; on the bitwise-identical (o, lse) it returns I1's gradients."""
    q, k, v, sink = data(4, 1, 192, seed=5)
    do = rn_1_8_7(np.random.default_rng(6).normal(0, 1, (4, 192, 512))).astype(np.float64)
    for eng in ("fp64", "bf16"):
        o1, l1 = I1.attn_fwd(q, k, v, sink, eng=eng)
        o4, l4 = I4.attn_fwd_split(q, k, v, sink, eng=eng)
        g1 = I1.attn_bwd(q, k, v, o1, l1, do, sink, eng=eng)
        g4 = I1.attn_bwd(q, k, v, o4, l4, do, sink, eng=eng)
        assert all(np.array_equal(a, b) for a, b in zip(g1, g4))


def test_sram_bytes_flops_and_guard():
    """Split programs (64 rows x D_V/2) fit 192 KiB; FLOPs x1.5; HBM bytes -20..25 % without K sharing, -44..50 % with
    the two programs of a query tile sharing K (cluster multicast / L2); the guard splits D = 512 at every production N
    (bandwidth-bound) and never splits D <= 256."""
    sp = I4.sram_plan()
    assert sp["rows"] == 64 and sp["fwd"] <= sp["limit"]
    rows = []
    for N in (1024, 2048, 4096, 8192, 16384, 32768):
        for W in (None, 4096):
            for l2 in (False, True):
                p = I4.plan(N, W=W, l2_pairing=l2)
                assert p["split"] and 1.49 <= p["flop_ratio"] <= 1.52 and p["intensity"] < 40
                assert (0.43 <= p["byte_cut"] <= 0.50) if l2 else (0.20 <= p["byte_cut"] <= 0.25)
                rows.append(dict(N=N, W=W, l2_pairing=l2, **{k: p[k] for k in ("intensity", "intensity_split", "byte_cut",
                                                                                 "time_ratio", "flop_ratio")}))
        assert not I4.plan(N, Dqk=128, Dv=128)["split"] and not I4.plan(N, Dqk=192, Dv=128)["split"]
    BENCH.mkdir(parents=True, exist_ok=True)
    (BENCH / "thm_i4_cost.json").write_text(json.dumps(rows, indent=1))


def test_split_programs_use_twice_the_rows():
    """The split programs run 2x I1's query-tile rows (64 vs 32 stacked rows), so the two programs together visit about
    as many (query tile, key tile) pairs as I1's single program set (each program visits about half)."""
    q, k, v, sink = data(4, 1, 512, seed=8)
    I1.STATS["fwd_visits"] = 0
    I1.attn_fwd(q, k, v, sink)
    base = I1.STATS["fwd_visits"]
    I1.STATS["fwd_visits"] = 0
    I4.attn_fwd_split(q, k, v, sink)
    assert I1.STATS["fwd_visits"] <= 1.1 * base
