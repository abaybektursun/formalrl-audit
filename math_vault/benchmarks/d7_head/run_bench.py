"""D7 Gate-3 tables: FLOPs, compulsory HBM bytes, peak workspace, wire scalars; zero-regression guard.

Full-scale numbers are analytic.  The GEMM FLOP model is verified exactly on instrumented small runs of
impl/d7_fused_head_kernels.py (matmul counter on the MMA operands), staged and recompute paths, P = 1 and sharded.
Run: python benchmarks/d7_head/run_bench.py   (a few seconds)
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "impl"), os.path.join(ROOT, "verify")]
import d7_fused_head_kernels as K      # noqa: E402
import d3_shard_protocols_ref as D3    # noqa: E402

NS = [1024, 2048, 4096, 8192, 16384, 32768]
MS = [131072, 202048, 262144]
HS = [2880, 4096, 6656]
PS = [2, 4, 8]
DS, RS = [1024, 4096], [8, 32]


class MM(np.ndarray):
    flops = 0

    def __array_ufunc__(self, uf, method, *ins, **kw):
        a = [i.view(np.ndarray) if isinstance(i, MM) else i for i in ins]
        if uf is np.matmul:
            MM.flops += 2 * a[0].shape[0] * a[0].shape[1] * a[1].shape[1]
        return getattr(uf, method)(*a, **kw)


def verify_flop_model():
    orig = K._Prec.op
    K._Prec.op = lambda self, x: orig(self, x).view(MM)
    out = []
    try:
        rng = np.random.default_rng(0)
        for (N, M, H) in [(70, 2500, 200), (130, 2049, 129)]:
            h, W, b = rng.normal(size=(N, H)), rng.normal(size=(M, H)) / 8, rng.normal(size=M)
            y = rng.integers(0, M, N)
            y[::5] = -1
            nA = int((y != -1).sum())
            for stage in (True, False):
                for bounds in (None, [0, 600, 600, M]):
                    MM.flops = 0
                    K.fused_ce(h, W, b, y, tau=30.0, stage=stage, bounds=bounds)
                    want = (6 if stage else 8) * nA * M * H
                    out.append({"N": N, "M": M, "H": H, "active": nA, "stage": stage, "sharded": bounds is not None,
                                "counted": MM.flops, "model": want})
                    assert MM.flops == want, out[-1]
    finally:
        K._Prec.op = orig
    return out


def path_costs(N, M, H, P=1):
    """Per shard (outcomes M/P).  GEMM FLOPs; compulsory HBM bytes = bf16 operands h, W (+ b) read once,
    fp32 grads written once, plus logit-sized traffic; workspace = buffers beyond inputs/outputs."""
    Ml = M // P
    base = 2 * N * H + 2 * Ml * H + 4 * N * H + 4 * Ml * H + 8 * Ml
    stage = K.plan(N, M, H, P)["stage"]
    return {
        "naive": {"flops": 6 * N * Ml * H, "bytes": base + 14 * N * Ml, "workspace": 6 * N * Ml},   # z fp32 + dz bf16
        "fused_staged": {"flops": 6 * N * Ml * H, "bytes": base + 8 * N * Ml, "workspace": K.BT * Ml * 4 + 20 * N},
        "fused_recompute": {"flops": 8 * N * Ml * H, "bytes": base, "workspace": 20 * N},
        "guard_choice": "fused_staged" if stage else "fused_recompute",
    }


def collectives(k, P):
    """Per-shard sent scalars and latency steps for an all-reduce of k scalars."""
    L = int(math.log2(P))
    return {"butterfly": {"sent": k * L, "steps": L},
            "rs_ag": {"sent": 2 * k * (P - 1) / P, "steps": 2 * L},            # Rabenseifner: halving + doubling
            "ring": {"sent": 2 * k * (P - 1) / P, "steps": 2 * (P - 1)}}


def main():
    res = {"flop_model_verified": verify_flop_model(), "sram": K.sram_bytes(), "tables": [], "wire": [], "lora": []}
    for N in NS:
        for M in MS:
            for H in HS:
                c = path_costs(N, M, H)
                res["tables"].append({"N": N, "M": M, "H": H, **c})
    for P in PS:
        for H in HS:
            row = {"P": P, "H": H,
                   "fwd_ce_(m,s,zy)": collectives(3, P), "fwd_lse_form_(lse,zy)": collectives(2, P),
                   "fwd_logp+entropy_(m,s,t,zy)": collectives(4, P),
                   "bwd_hbar_per_row": collectives(H, P),
                   "jsd_2round": D3.wire_model(D3.make_loss("jsd"), P, "lse"),
                   "naive_gather_per_row_M262144": D3.naive_gather_model(D3.make_loss("kl"), P, 262144)}
            res["wire"].append(row)
    for P in PS:
        for d in DS:
            for r in RS:
                for N in NS:
                    per_row_R = collectives(r, P)["rs_ag"]["sent"]                 # reduce R_n = sum_s B_s^T g_s
                    per_batch = collectives(r * d, P)["rs_ag"]["sent"] / N         # reduce Abar_s (r x d) once
                    res["lora"].append({"P": P, "d": d, "r": r, "N": N, "hbar_per_row": collectives(d, P)["rs_ag"]["sent"],
                                        "Abar_via_R_per_row": per_row_R, "Abar_via_rxd_per_row": per_batch,
                                        "best": "R per row" if per_row_R <= per_batch else "r x d per batch"})
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    md(res)


def gib(x):
    return f"{x / 2 ** 30:.2f}"


def md(res):
    s = res["sram"]
    L = ["# D7 fused head kernels: Gate-3 tables", "",
         f"Tiles: BT={K.BT}, BV={K.BV} (logical LSE/shard tile), BH={K.BH}, MMA sub-tiles {K.BVS_F} (fwd) / {K.BVS_B} (bwd). "
         f"SRAM per tile is {s['fwd']} B fwd and {s['bwd']} B bwd, against a 196608 B limit (bf16 operands, fp32 accumulators, "
         "no double buffering). A literal 64x1024 fp32 accumulator would already take 262144 B.", "",
         "The GEMM FLOP model was checked exactly against an instrumented matmul counter on the impl: "
         f"{len(res['flop_model_verified'])} runs, staged = 6*nA*M*H and recompute = 8*nA*M*H, also when sharded.", "",
         "## Single node, per call (H = 4096). Bytes are compulsory HBM traffic, in GiB.", "",
         "Compulsory traffic means bf16 h and W read once, fp32 grads written once, plus logit-sized traffic: "
         "naive 14 B/logit (z fp32 write and read, dz bf16 write and two reads), staged 8 B/logit, recompute 0. "
         "It does not include tile re-reads. Without L2 reuse, the loop nest's tile intensities are "
         f"fwd {K.BT*K.BVS_F/(K.BT+K.BVS_F):.1f}, dh {K.BT*K.BH/(K.BT+K.BH):.1f} and dW {K.BVS_B*K.BH/(K.BVS_B+K.BH):.1f} flop/B; "
         "for the W-bar accumulation, use a row super-tile of R rows per flush (intensity 0.75 R flop/B).", "",
         "| N | M | naive TFLOP | fused (guard) TFLOP | naive bytes | fused bytes | naive workspace | fused workspace | guard |",
         "|---|---|---|---|---|---|---|---|---|"]
    for t in res["tables"]:
        if t["H"] != 4096:
            continue
        g = t[t["guard_choice"]]
        L.append(f"| {t['N']} | {t['M']} | {t['naive']['flops']/1e12:.2f} | {g['flops']/1e12:.2f} | {gib(t['naive']['bytes'])} | "
                 f"{gib(g['bytes'])} | {gib(t['naive']['workspace'])} | {gib(g['workspace'])} | {t['guard_choice']} |")
    z = [t for t in res["tables"] if t["N"] == 1024]
    ok = all(t[t["guard_choice"]]["flops"] <= t["naive"]["flops"] and t[t["guard_choice"]]["bytes"] <= t["naive"]["bytes"]
             and t[t["guard_choice"]]["workspace"] <= t["naive"]["workspace"] for t in res["tables"])
    L += ["", f"**Zero-regression guard:** the guard picks the staged path in every cell. In every cell (N = 1024 included, "
          f"{len(z)} cells at N = 1024) its FLOPs equal the naive path's and its bytes and workspace are no larger: **{ok}**. "
          "The recompute path (8NMH, x1.33) is used only if one [BT, M] fp32 tile cannot be staged (STAGE_BUDGET = 256 MiB).", "",
         "## Wire scalars per row, per shard (all-reduce algorithms: butterfly / Rabenseifner RS+AG / ring)", "",
         "| P | H | fwd CE (m,s,zy) k=3 | fwd logp+entropy k=4 | bwd hbar k=H: butterfly / RS+AG / ring | JSD (rounds, k) | naive gather KL, M=262144 |",
         "|---|---|---|---|---|---|---|"]
    for w in res["wire"]:
        f3, f4, hb = w["fwd_ce_(m,s,zy)"], w["fwd_logp+entropy_(m,s,t,zy)"], w["bwd_hbar_per_row"]
        L.append(f"| {w['P']} | {w['H']} | {f3['butterfly']['sent']} (bfly) | {f4['butterfly']['sent']} (bfly) | "
                 f"{hb['butterfly']['sent']} / {hb['rs_ag']['sent']:.0f} / {hb['ring']['sent']:.0f} | "
                 f"{w['jsd_2round']['rounds']}, {w['jsd_2round']['k_per_collective']} | {w['naive_gather_per_row_M262144']['root_recv_per_row']} |")
    L += ["", "The forward statistics are O(1) per row, so butterfly is best: latency dominates and the volume is 3*log2(P). "
          "The hbar all-reduce (H per row) is bandwidth-bound: RS+AG and ring send 2H(P-1)/P against H*log2(P) for butterfly. "
          "Wbar and bbar stay local. The pre-softcap mean penalty collapses to one H-vector all-reduce of wbar per W update "
          "(0 per row). The softcapped mean costs +1 scalar per row in the forward collective.", "",
          "## LoRA (W = W0 + alpha*B*A): Abar reduction, RS+AG volume per row per shard", "",
          "| P | d | r | N | hbar (d) | Abar via R_n (r per row) | Abar via r x d per batch | best |", "|---|---|---|---|---|---|---|---|"]
    for l in res["lora"]:
        if l["N"] in (1024, 32768):
            L.append(f"| {l['P']} | {l['d']} | {l['r']} | {l['N']} | {l['hbar_per_row']:.0f} | {l['Abar_via_R_per_row']:.1f} | "
                     f"{l['Abar_via_rxd_per_row']:.1f} | {l['best']} |")
    L += ["", "The r-vector-per-row route wins iff N < d (batch r*d against N*r). Both are small next to hbar (d per row).", "",
          "## Prior art (notes/coord-4/literature/prior_art_I3_D7.md) and what differs", "",
          "* Prior art, not claimed: not writing the logits (CCE), computing the gradient in the forward pass "
          "(Liger FLCE), the softcap with the (1-(z/c)^2) factor (CCE, Liger), and the (m, sum e, sum z e) entropy stream (verl).",
          "* The staged path is Liger-style chunking with chunk = BT = 64 rows: 6NMH FLOPs and a [BT, M] buffer. "
          "The recompute path is CCE-style (8NMH, O(N) workspace). Both are exact: no gradient filtering, unlike CCE's eps = 2^-12 skip.",
          "* What differs: (1) one collective for the vocab-parallel forward. It is a custom (m, s, zy) reduction, "
          "or (m, s, t, zy) with entropy. Megatron, Liger and verl use 2-3 all-reduces (MAX, then SUMs). With a softcap, a fixed "
          "shift tau turns it into one native SUM (THM-D3 'static' mode). (2) The entropy carries a centred t = sum e^{z-m}(z-m), so H = log s - t/s "
          "has no cancellation against m. (3) The exact backward of softcapped entropy, dz = -g_H p (z - E_p z)(1 - (z/tau)^2), is "
          "tested against a complex-step-checked binary64 oracle; the scout found it in no kernel's docs. (4) There is no "
          "device-to-host sync: Liger checks torch.equal(grad_output, 1) in its backward.", ""]
    with open(os.path.join(HERE, "RESULTS.md"), "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
