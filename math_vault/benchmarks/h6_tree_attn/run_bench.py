"""H6 benchmark: roofline MODEL of the batched-prefix vs per-node tree-attention schedule + measured numpy forward.
MODEL constants (impl): F = 989e12 FLOP/s (bf16 dense), BW = 3.35e12 B/s (HBM3), CLUSTER_MAX = 16, BK = 64,
STACK_SYNC_FRAC = 0.05 (assumed stacked-phase overhead), GUARD_MIN_SPEEDUP = 1.02.
Per layer, H = 32 query heads; g = H / nkv in {1 (MHA), 4 (GQA)}.  Run: OMP_NUM_THREADS=1 python benchmarks/h6_tree_attn/run_bench.py
"""
import json, pathlib, sys, time
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "impl"))
import h6_batched_prefix_tree_attention as H6
from h1_tree_attention import Tree, attn_fwd

OUT = pathlib.Path(__file__).resolve().parent
fork = lambda P, B, L: Tree([-1] + [0] * B, [P] + [L] * B)
rows = []
for g in (1, 4):
    for D in (64, 128):
        for L in (128, 1024):
            for B in (1, 4, 8, 16):
                for P in (1024, 2048, 4096, 8192, 16384, 32768):
                    H, nkv = 32, 32 // g
                    md = H6.model(fork(P, B, L), D=D, H=H, nkv=nkv)
                    kvrow = 4 * D * nkv                                   # K+V bf16 bytes of one key row, all KV heads
                    Fsh = md["F_sh"] * 4 * D * H
                    ovl = lambda s: (max(md["flops_fwd"] / H6.F_PEAK, md[f"bytes_fwd_{s}"] / H6.BW_HBM)
                                     + max(md["flops_bwd"] / H6.F_PEAK, md[f"bytes_bwd_{s}"] / H6.BW_HBM))
                    rows.append(dict(
                        g=g, D=D, L=L, B=B, P=P, kv_row_bytes=kvrow,
                        fwd_kv_saving_bytes=(md["kv_sh_pn"] - md["kv_sh_st"]) * kvrow,
                        saving_formula_bytes=(B - 1) * (P // 64) * 64 * kvrow,
                        fwd_hbm_bytes_pernode=md["bytes_fwd_pn"], fwd_hbm_bytes_stacked=md["bytes_fwd_st"],
                        bwd_hbm_bytes_pernode=md["bytes_bwd_pn"], bwd_hbm_bytes_stacked=md["bytes_bwd_st"],
                        flops_fwd=md["flops_fwd"], flops_bwd=md["flops_bwd"],
                        AI_shared_fwd_pernode=Fsh / max(1, md["kv_sh_pn"] * kvrow),
                        AI_shared_fwd_stacked=Fsh / max(1, md["kv_sh_st"] * kvrow),
                        speedup_shared_phase_fwd=md["t_fwd_shared_pn"] / md["t_fwd_shared_st"] if md["t_fwd_shared_st"] else 1.0,
                        speedup_shared_phase_fwdbwd=1.0 if not md["t_fwd_shared_st"] else (md["t_fwd_shared_pn"] + md["t_bwd_shared_pn"])
                        / (md["t_fwd_shared_st"] + md["t_bwd_shared_st"]),
                        speedup_layer_phase_sum=md["speedup"], speedup_layer_full_overlap=ovl("pn") / ovl("st"),
                        guard=H6.plan(fork(P, B, L), D=D, H=H, nkv=nkv)[0]))

guard_map = []                               # guard as a function of (B, P, L, D, g): decision + modelled speedup
for g in (1, 4):
    for D in (64, 128):
        for L in (32, 64, 128, 256, 512, 1024, 2048):
            for P in (256, 512, 1024, 2048, 4096, 8192, 16384, 32768):
                for B in (1, 2, 4, 8, 16):
                    mode, md = H6.plan_fork(B, P, L, D, H=32, nkv=32 // g)
                    guard_map.append(dict(g=g, D=D, L=L, P=P, B=B, prefix_share=md["prefix_share"], mode=mode,
                                          speedup=md["speedup"], intensity_pernode=md["intensity_pernode"]))
meas = []                                    # measured numpy forward (bitwise schedule, det=True), D = 64, BK = 64
for B in (1, 4, 8):
    T = fork(1024, B, 128)
    rng = np.random.default_rng(0)
    q, k, v = (rng.standard_normal((T.U, 64)).astype(np.float32) for _ in range(3))
    t0 = time.perf_counter(); o1, _ = attn_fwd(T, q, k, v, np.float32(0.0), None, 64, 64, det=True)
    t1 = time.perf_counter(); o2, _ = H6.fwd_stacked(T, q, k, v, np.float32(0.0), None, 64, 64)
    t2 = time.perf_counter()
    meas.append(dict(P=1024, L=128, B=B, D=64, t_pernode_s=t1 - t0, t_stacked_s=t2 - t1,
                     speedup=(t1 - t0) / (t2 - t1), bitwise=bool(np.array_equal(o1.view(np.uint32), o2.view(np.uint32)))))
json.dump(dict(model_constants=dict(F_PEAK=H6.F_PEAK, BW_HBM=H6.BW_HBM, STACK_SYNC_FRAC=H6.STACK_SYNC_FRAC,
                                    GUARD_MIN_SPEEDUP=H6.GUARD_MIN_SPEEDUP, CLUSTER_MAX=H6.CLUSTER_MAX, BLOCK_K=H6.BLOCK_K,
                                    H=32, note="roofline MODEL, not a GPU measurement"),
               sram_bytes={D: dict(fwd=H6.sram_bytes(D), bwd=H6.sram_bytes(D, True)) for D in (64, 128, 192)},
               model=rows, guard_map=guard_map, measured_numpy_fwd=meas), open(OUT / "results.json", "w"), indent=1)
for m in meas:
    print(m)
