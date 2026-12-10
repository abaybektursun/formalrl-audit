"""Gate-3 tables for the D3 shard protocols (verify/d3_shard_protocols_ref.py).

Everything at full scale is counted analytically; every count is first verified on instrumented
small runs (wire: Wire message log; FLOPs: CountArr ufunc counter, checked affine in the local width;
workspace: tracemalloc peak, checked independent of M).  No N x M array is ever allocated here.
Run: python benchmarks/d3_shard/run_bench.py   (about 20 s)
"""
import json
import math
import os
import sys
import tracemalloc

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "verify"))
import d3_shard_protocols_ref as D  # noqa: E402

NS = [1024, 2048, 4096, 8192, 16384, 32768]
MS = [131072, 262144]
PS = [2, 4, 8]
MODES = ["lse", "maxsum", "std", "static"]
BLK = 4096


def losses():
    out = [D.make_loss(n, target=np.array([1, 2, 3, 4])) for n in D.LOSSES]
    out.insert(1, D.make_loss("ce", target=np.array([1, 2, 3, 4]), value_everywhere=True))
    out.append(D.make_loss("jsd", xbar_only=True))
    return out


def local_pass(loss, ux, uy, tau, blk, G=None, count=False, gid=None):
    gid = np.arange(ux.shape[1]) if gid is None else gid    # implicit iota in a real kernel
    N, n = ux.shape
    if count:
        ux = ux.view(D.CountArr)
        uy = None if uy is None else uy.view(D.CountArr)
    GG = []
    for r in range(loss.rounds):
        sp = loss.spec(r, GG)
        m, s, A, c = D.local_stats(sp, ux, uy, gid, GG, tau, blk)
        if G is not None:
            GG.append(G[r])
        else:
            l, mu = D._lse_from(np.asarray(m), np.asarray(s), np.asarray(A), list(sp.mom_fam))
            GG.append({"l": l, "mu": mu, "c": np.asarray(c)})
    return GG


def measure_flops(loss, tau):
    res = []
    for n in (2 * 256, 4 * 256, 8 * 256):
        rng = np.random.default_rng(0)
        N = 4
        ux = rng.normal(size=(N, n)) * 3
        uy = None if loss.V == 1 else ux + rng.normal(size=(N, n))
        G = local_pass(loss, ux, uy, tau, 256)
        gx, gy = np.zeros((N, n)), (None if uy is None else np.zeros((N, n)))
        f = D.count_ops(lambda: local_pass(loss, ux, uy, tau, 256, G=G, count=True))
        b = D.count_ops(lambda: D.local_cotangent(
            loss, G, ux.view(D.CountArr), None if uy is None else uy.view(D.CountArr), np.arange(n), tau, 256,
            {"lo": 0, "hi": n, "M": n, "tau": tau}, gx, gy))
        res.append((n, f, b))
    out = {}
    for ph, idx in (("fwd", 1), ("bwd", 2)):
        for key in ("flop", "trans"):
            c = [r[idx][key] for r in res]
            assert c[2] - c[1] == 2 * (c[1] - c[0]), "op count not affine in width"
            slope = (c[1] - c[0]) / (4 * 256)       # per element (N = 4 rows)
            out[f"{ph}_{key}_per_elem"] = slope
    return out


def measure_workspace(loss, tau):
    peaks = []
    N = 4
    for n in (2 * BLK, 6 * BLK):
        rng = np.random.default_rng(1)
        ux = rng.normal(size=(N, n)) * 3
        uy = None if loss.V == 1 else ux + rng.normal(size=(N, n))
        gx, gy = np.zeros((N, n)), (None if uy is None else np.zeros((N, n)))
        gid = np.arange(n)
        tracemalloc.start()
        G = local_pass(loss, ux, uy, tau, BLK, gid=gid)
        D.local_cotangent(loss, G, ux, uy, gid, tau, BLK, {"lo": 0, "hi": n, "M": n, "tau": tau}, gx, gy)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    assert peaks[1] <= 1.02 * peaks[0] + 4096, peaks
    return {"peak_bytes_per_row_blk4096": max(peaks) / N, "independent_of_M": True,
            "state_scalars_per_row": sum(F + J + K for (F, J, K) in D.round_shapes(loss)) * 2}


def verify_wire(loss):
    rng = np.random.default_rng(2)
    N, M = 4, 96
    ux = rng.normal(size=(N, M))
    uy = ux + rng.normal(size=(N, M))
    ok = True
    for mode in MODES:
        for P in [1] + PS:
            for algo in ("butterfly", "direct", "star"):
                r = D.run_protocol(loss, ux, uy, P=P, tau=5.0, mode=mode, algo=algo)
                wm = D.wire_model(loss, P, mode, algo)
                ok &= r.wire.rounds == wm["rounds_logical"] and r.wire.total_scalars() == wm["total_wire_per_row"]
                if wm["sent_per_shard"] is not None:
                    ok &= bool(np.all(r.wire.sent_per_shard() == wm["sent_per_shard"]))
    assert ok
    return ok


def main():
    out = {"meta": {"blk": BLK, "units": "scalars per row unless stated; FLOPs = numpy ufunc element-ops of the "
                    "reference kernels (flop: + - * / max cmp; trans: exp log expm1 log1p tanh logaddexp)",
                    "collective": "butterfly all-reduce (P power of 2)", "alpha_s": 5e-6, "beta_s": 4e-10},
           "losses": {}}
    for loss in losses():
        L = {"V": loss.V, "wire_verified_small": verify_wire(loss)}
        L["flops_softcap"] = measure_flops(loss, 5.0)
        L["flops_nocap"] = measure_flops(loss, None)
        L["workspace"] = measure_workspace(loss, 5.0)
        L["modes"] = {mode: {P: D.wire_model(loss, P, mode) for P in PS} for mode in MODES}
        rows = []
        for M in MS:
            for P in PS:
                ng = D.naive_gather_model(loss, P, M)
                wm = D.wire_model(loss, P, "lse")
                for N in NS:
                    ch, cm = D.plan(loss, P, M, N)
                    nloc = M // P
                    rows.append({
                        "N": N, "M": M, "P": P, "rounds": wm["rounds"], "k_up": wm["k_logical"], "k_down": wm["k_logical"],
                        "butterfly_sent_per_shard_row": wm["sent_per_shard"],
                        "total_wire": N * wm["total_wire_per_row"],
                        "naive_root_recv_per_row": ng["root_recv_per_row"],
                        "naive_total_wire": N * ng["total_wire_per_row"],
                        "naive_allgather_total_wire": N * ng["allgather_total_per_row"],
                        "volume_ratio_naive_over_protocol": ng["total_wire_per_row"] / wm["total_wire_per_row"],
                        "fwd_flops_per_shard": N * nloc * L["flops_softcap"]["fwd_flop_per_elem"],
                        "fwd_trans_per_shard": N * nloc * L["flops_softcap"]["fwd_trans_per_elem"],
                        "bwd_flops_per_shard": N * nloc * L["flops_softcap"]["bwd_flop_per_elem"],
                        "bwd_trans_per_shard": N * nloc * L["flops_softcap"]["bwd_trans_per_elem"],
                        "workspace_bytes_per_shard": N * L["workspace"]["peak_bytes_per_row_blk4096"],
                        "guard_choice": ch, "model_time_protocol_s": cm["protocol"]["time"],
                        "model_time_allgather_s": cm["allgather"]["time"]})
        L["table"] = rows
        # guard: P = 1 never communicates; tiny-M crossover (smallest M where the protocol wins at N = 1024)
        g = {"P1_choice": D.plan(loss, 1, 131072, 1024)[0]}
        for P in PS:
            Mx = next((M for M in range(1, 4097) if D.plan(loss, P, M, 1024)[0] == "protocol"), None)
            g[f"crossover_M_P{P}_N1024"] = Mx
        L["guard"] = g
        out["losses"][loss.name] = L
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    write_md(out)


def write_md(out):
    L = out["losses"]
    md = ["# D3 shard protocols: Gate-3 tables", "",
          "Generated by `run_bench.py` from `verify/d3_shard_protocols_ref.py`. Counts are analytic and were verified on "
          "instrumented small runs: the message log (all modes, P in {1,2,4,8}, butterfly/direct/star), op counters "
          "(checked affine in the local width) and the tracemalloc peak (checked independent of M). "
          "Wire element: the (max, sum-exp) monoid in log form, so k equals THM-D1's minimal statistic count. Every "
          "shard's cotangent comes from its own logits and the reduced globals, with no extra round.", "",
          "## Per-loss rounds and scalars per row (P-independent logical counts)", "",
          "| loss | V | rounds (lse) | k per round (lse) | maxsum: k | std ops (no softcap): rounds, k | static (softcap): rounds, k | butterfly sent=recv per shard, P=2/4/8 | fwd flop+trans /elem | bwd flop+trans /elem | workspace B/row |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, d in L.items():
        m = d["modes"]
        fl = d["flops_softcap"]
        md.append(f"| {name} | {d['V']} | {m['lse'][2]['rounds']} | {m['lse'][2]['k_per_collective']} | "
                  f"{m['maxsum'][2]['k_per_collective']} | {m['std'][2]['rounds']}, {m['std'][2]['k_per_collective']} | "
                  f"{m['static'][2]['rounds']}, {m['static'][2]['k_per_collective']} | "
                  f"{'/'.join(str(m['lse'][P]['sent_per_shard']) for P in PS)} | "
                  f"{fl['fwd_flop_per_elem']:.0f}+{fl['fwd_trans_per_elem']:.0f} | {fl['bwd_flop_per_elem']:.0f}+{fl['bwd_trans_per_elem']:.0f} | "
                  f"{d['workspace']['peak_bytes_per_row_blk4096']/1024:.0f} KiB |")
    md += ["", "FLOPs are per local element with the softcap included (the forward recomputes tanh per element; the backward "
           "recomputes it and applies 1-(z/tau)^2). They are the numpy reference kernels' element-ops, an upper bound for a fused "
           "kernel. Workspace is the tracemalloc peak of a shard's forward and backward at blk = 4096 (N x blk temporaries; "
           "identical at local width 2*blk and 6*blk, so it is O(1) in M); the persistent state is O(k) scalars per row.", "",
           "## Total wire scalars, protocol vs naive gather (lse mode, butterfly)", "",
           "Naive gather means the root receives V(P-1)M/P logits per row and scatters the same number of cotangents back. "
           "`ratio` is naive total wire divided by protocol total wire (independent of N).", "",
           "| loss | M | P | protocol total wire, N=1024 | N=32768 | naive total wire, N=1024 | N=32768 | ratio |", "|---|---|---|---|---|---|---|---|"]
    for name, d in L.items():
        for M in MS:
            for P in PS:
                r = [x for x in d["table"] if x["M"] == M and x["P"] == P]
                a, b = r[0], r[-1]
                md.append(f"| {name} | {M} | {P} | {a['total_wire']:.3g} | {b['total_wire']:.3g} | {a['naive_total_wire']:.3g} | "
                          f"{b['naive_total_wire']:.3g} | {a['volume_ratio_naive_over_protocol']:.3g} |")
    md += ["", "## Crossover guard", "",
           "P = 1 takes the local single-node path: no round, no wire, one sweep. For P > 1, `plan()` picks the cheaper of the "
           "all-gather and the protocol under an alpha-beta model (alpha = 5 us per step, beta = 0.4 ns per scalar). Across "
           "N in {1024..32768}, M in {131072, 262144} and P in {2, 4, 8} the guard picks the protocol in every cell. The "
           "smallest M at which the protocol wins (N = 1024) is listed; below it the all-gather is used, so there is no regression.", "",
           "| loss | P=1 | M* (P=2) | M* (P=4) | M* (P=8) |", "|---|---|---|---|---|"]
    for name, d in L.items():
        g = d["guard"]
        md.append(f"| {name} | {g['P1_choice']} | {g['crossover_M_P2_N1024']} | {g['crossover_M_P4_N1024']} | {g['crossover_M_P8_N1024']} |")
    allp = all(x["guard_choice"] == "protocol" for d in L.values() for x in d["table"])
    md += ["", f"Guard picks the protocol in every full-scale cell: **{allp}**.", ""]
    with open(os.path.join(HERE, "RESULTS.md"), "w") as f:
        f.write("\n".join(md))


if __name__ == "__main__":
    main()
