"""I4: D_V-split two-program forward for D = 512 attention (on impl/i1_wide_asymmetric_softmax.py).

At D_QK = D_V = 512 the binary32 O accumulator (R x D_V x 4 B) limits an I1 forward program to R = 32 stacked rows
(8 positions x 4 GQA heads), so every K/V tile is re-read N/8 times per KV head. Here the forward runs as S = 2 programs
per (KV head, query tile), program s owning D_V columns [s D_V / S, (s + 1) D_V / S) with R = 64 rows (16 positions):
  * each program recomputes the same scores S = Q K^T (full D_QK contraction, same key tiles in the same order, same
    online-softmax rescale sequence), so m, l and lse are bitwise identical in both programs and equal to I1's;
  * program s accumulates only O[:, its columns] = sum_j P_j V_j[:, cols]: per output element the same dot products as
    I1's (GEMM columns are independent), so o is bitwise I1's o (asserted in verify/);
  * with S x the rows per program, the number of query tiles drops S x; per query tile V is read once in total (each slice
    by one program) and K once per program, unless the S programs of a tile share K through a 2-CTA cluster multicast /
    L2 (l2_pairing). K + V bytes: (D_QK + D_V / S) / (D_QK + D_V) of I1's without sharing (0.75 at S = 2: -20..25 % total
    HBM bytes), (D_QK + D_V) / S / (D_QK + D_V) = 1 / S with sharing (-44..50 %); Q is read S times; the QK^T FLOPs are
    done S times (+50 % forward FLOPs at S = 2, D_QK = D_V). Guard `plan`: split iff >= 5 % faster in the roofline.
Bitwise: the S programs agree on lse bit for bit (always). o, lse equal I1's when the emulated GEMM shapes coincide (e.g. N a
multiple of 64, no segments); otherwise OpenBLAS picks shape-dependent kernels and rows differ by up to 18 ulp (binary32)
/ 49 ulp (binary64) (hunt-w5); on hardware with fixed MMA tiles the per-row arithmetic is identical.
STATUS: KILLED as a > 30 % HBM-byte schedule (kills/KILL-I4-dv-split.md): -20..25 % staged bytes without K sharing, HBM
compulsory bytes unchanged, dominated by an unsplit 48-row forward (-30..33 % at x1.00 FLOPs), and the backward carries
85 % of the bytes (split forward + I1 backward: ~ -3 % end to end). Kept as an exact reference for follow-up I6.
The backward is I1's (key-tile-stationary grid: K/V are not re-read there); it consumes the bitwise-identical o, lse.

    o, lse = attn_fwd_split(q, k, v, sink, W, seg, eng)          # == impl/i1.attn_fwd(...) bit for bit
"""
import numpy as np

import i1_wide_asymmetric_softmax as I1

SPLIT = 2
SRAM_LIMIT = 192 * 1024


def attn_fwd_split(q, k, v, sink=None, W=None, seg=None, eng="fp64", splits=SPLIT):
    """Forward as `splits` programs per query tile, each over D_V / splits columns with splits x I1's rows."""
    Dv, G = v.shape[2], q.shape[0] // k.shape[0]
    I1._require(Dv % splits == 0, "D_V must be divisible by the number of splits")
    bm = I1.tiles(q.shape[2], Dv, G)["BM"] * splits
    outs, lses = [], []
    for s in range(splits):                                              # one program set per D_V slice
        cols = slice(s * Dv // splits, (s + 1) * Dv // splits)
        o_s, lse_s = I1.attn_fwd(q, k, np.ascontiguousarray(v[:, :, cols]), sink, W, seg, eng, bm=bm)
        outs.append(o_s); lses.append(lse_s)
    I1._require(all(np.array_equal(lses[0], x) for x in lses[1:]), "D_V-split programs disagree on lse")
    return np.concatenate(outs, axis=2), lses[0]


def sram_plan(Dqk=512, Dv=512, G=4, splits=SPLIT):
    """Per-program forward bytes of a D_V-split program (Q tile over full D_QK, O accumulator over D_V / splits)."""
    t = I1.tiles(Dqk, Dv, G)
    R, BN, DS, dv = t["Gp"] * t["BM"] * splits, t["BN"], t["DS"], Dv // splits
    items = dict(Q=2 * R * Dqk, O_acc=4 * R * dv, K_slice=2 * BN * min(DS, Dqk), V_slice=2 * BN * min(DS, dv),
                 S=4 * R * BN, P=2 * R * BN, m_l_lse=3 * 4 * R)
    return dict(rows=R, fwd=sum(items.values()), items=items, limit=SRAM_LIMIT)


def fwd_bytes_flops(N, Dqk=512, Dv=512, Hq=32, G=4, splits=1, W=None, bytes_op=2, l2_pairing=False):
    """Forward HBM bytes and FLOPs per layer (causal, optional band W). Query tiles of R = Gp*BM*splits rows; each tile
    reads Q (its rows, full D_QK) once per program, every visited key tile's K (full D_QK) once per program unless the
    `splits` programs of a tile share K through L2 (l2_pairing), its V slice once, writes O and lse once."""
    t = I1.tiles(Dqk, Dv, G)
    BM, BN = t["BM"] * splits, t["BN"]
    Hkv = Hq // G
    n_qt = -(-N // BM)
    keys = sum(min(N, (p + 1) * BM) - (0 if W is None else max(0, p * BM - W + 1)) for p in range(n_qt))   # per KV head
    k_reads = keys * Dqk * bytes_op * (1 if (l2_pairing or splits == 1) else splits)
    v_reads = keys * Dv * bytes_op
    q_reads = N * G * Dqk * bytes_op * splits
    out = N * G * (Dv * bytes_op + 4)
    flops = 2 * keys * BM * G * (Dqk * splits + Dv)                                 # QK^T in every program + PV once
    return dict(bytes=Hkv * (k_reads + v_reads + q_reads + out), flops=Hkv * flops, k_reads=Hkv * k_reads,
                v_reads=Hkv * v_reads, q_reads=Hkv * q_reads)


def plan(N, Dqk=512, Dv=512, Hq=32, G=4, W=None, ridge=185.0, l2_pairing=False, margin=0.05):
    """Guard (roofline, time in byte units t = max(bytes, flops / ridge)): split iff the split forward is >= margin faster;
    the unsplit D = 512 forward is bandwidth-bound (~30 FLOP/B), so the split wins whenever it cuts bytes and stays below
    the ridge. byte_cut >= 0.30 (the registry target) needs the S programs of a query tile to share K (l2_pairing)."""
    a = fwd_bytes_flops(N, Dqk, Dv, Hq, G, 1, W)
    b = fwd_bytes_flops(N, Dqk, Dv, Hq, G, SPLIT, W, l2_pairing=l2_pairing)
    t = lambda c: max(c["bytes"], c["flops"] / ridge)
    wide = max(Dqk, Dv) > 256                          # only there does the O accumulator cap I1's rows (32 vs 64)
    return dict(split=bool(wide and t(b) < (1 - margin) * t(a)), intensity=a["flops"] / a["bytes"],
                intensity_split=b["flops"] / b["bytes"], byte_cut=1 - b["bytes"] / a["bytes"], time_ratio=t(b) / t(a),
                flop_ratio=b["flops"] / a["flops"], unsplit=a, split_=b)
