"""
B3 / T8 -- leading-constant FLOP model for projection + T-stage quintic chain.

Model: a p x q times q x r product costs 2 p q r flops (GEMM); additions,
scalings and transposes are free.  Every closed form below is checked against
an instrumented GEMM counter in verify/test_thm_b3_polar_double_sided_nulling.py
(test_T8_flop_formulas_match_instrumented_counts).

    python flops_b3.py        -> writes flops_b3.json next to this file
"""
import json
import os

T_STAGES = 4
NS = [1024, 2048, 4096, 8192, 16384, 32768]
KS = [4, 16, 64]

FORMULAS = {
    "proj_fused_literal": "10 k m n + 4 k^2 m      G - Uk(Uk^T G) - (G Vk)Vk^T + (Uk (Uk^T G Vk)) Vk^T, three outer products",
    "proj_fused_regrouped": "8 k m n + 4 k^2 m       G - Uk B - (C - Uk D) Vk^T,  B=Uk^T G, C=G Vk, D=Uk^T C   (one read + one write pass over G)",
    "proj_two_pass": "8 k m n                 G1 = G - Uk(Uk^T G);  G1 - (G1 Vk)Vk^T                       (two read + two write passes)",
    "proj_lazy_stage0": "4 k m n + 12 k m^2 + 4 k^2 m   projection folded into stage 0, G~ never formed (two read passes, no m x n write)",
    "proj_left_reduced_incl_lift": "12 k m n - 4 k^2 n      Up^T G via block Householder (4kmn), right projector on (m-k) x n (4(m-k)kn), lift Up X_T (4kmn)",
    "proj_full_reduced_incl_lift": "16 k m n - 8 k^2 n      both sides via block Householder, chain on (m-k) x (n-k), two lifts",
    "chain_ambient": "T (4 m^2 n + 2 m^3)                  2 rectangular + 1 square product per stage",
    "chain_left_reduced": "T (4 (m-k)^2 n + 2 (m-k)^3)",
    "chain_full_reduced": "T (4 (m-k)^2 (n-k) + 2 (m-k)^3)",
    "backward_chain_ambient": "T (6 m^2 n + 2 m^3)                  3 rectangular + 1 square product per stage",
    "chain_ambient_syrk": "T (3 m^2 n + m^3)                    same chain with SYRK for X X^T and A A (symmetry-aware, informational)",
    "gram_forward_ambient": "4 m^2 n + (4T-3) 2 m^3 + 4 k m n + 14 k m^2 + 4 k^2 m    exact-arithmetic equivalent; stability is problem B2",
    "gram_backward_ambient": "6 m^2 n + (6T-5) 2 m^3 + 8 k m n      3 rectangular products in total (exact arithmetic; stability is problem B2)",
    "householder_setup_one_time": "about 3 m k^2 (+ 3 n k^2 for full reduction), non-GEMM, amortised because (Uk, Vk) are fixed",
}

DIRECT_VARIANTS = ["ambient_fused_literal", "ambient_fused_regrouped", "ambient_two_pass",
                   "ambient_lazy_stage0", "left_reduced", "full_reduced"]


def flops(m, n, k, T):
    mk = m - k
    f = {}
    f["proj_fused_literal"] = 10 * k * m * n + 4 * k * k * m
    f["proj_fused_regrouped"] = 8 * k * m * n + 4 * k * k * m
    f["proj_two_pass"] = 8 * k * m * n
    f["proj_left_reduced_incl_lift"] = 12 * k * m * n - 4 * k * k * n
    f["proj_full_reduced_incl_lift"] = 16 * k * m * n - 8 * k * k * n
    f["proj_lazy_stage0"] = 4 * k * m * n + 12 * k * m * m + 4 * k * k * m
    f["chain_ambient"] = T * (4 * m * m * n + 2 * m ** 3)
    f["chain_left_reduced"] = T * (4 * mk * mk * n + 2 * mk ** 3)
    f["chain_full_reduced"] = T * (4 * mk * mk * (n - k) + 2 * mk ** 3)
    f["backward_chain_ambient"] = T * (6 * m * m * n + 2 * m ** 3)
    return f


def row(N, k, T=T_STAGES):
    n, m = N, N // 4
    mk = m - k
    f = flops(m, n, k, T)
    fwd = {
        "ambient_fused_literal": f["proj_fused_literal"] + f["chain_ambient"],
        "ambient_fused_regrouped": f["proj_fused_regrouped"] + f["chain_ambient"],
        "ambient_two_pass": f["proj_two_pass"] + f["chain_ambient"],
        "ambient_lazy_stage0": f["proj_lazy_stage0"] + f["chain_ambient"],
        "left_reduced": f["proj_left_reduced_incl_lift"] + f["chain_left_reduced"],
        "full_reduced": f["proj_full_reduced_incl_lift"] + f["chain_full_reduced"],
    }
    bwd = {
        "ambient": f["backward_chain_ambient"] + 8 * k * m * n,
        "left_reduced": T * (6 * mk * mk * n + 2 * mk ** 3) + 12 * k * m * n - 4 * k * k * n,
    }
    gram = {
        "gram_forward_ambient": 4 * m * m * n + (4 * T - 3) * 2 * m ** 3 + 4 * k * m * n + 14 * k * m * m + 4 * k * k * m,
        "gram_backward_ambient": 6 * m * m * n + (6 * T - 5) * 2 * m ** 3 + 8 * k * m * n,
    }
    best = min(DIRECT_VARIANTS, key=lambda v: fwd[v])
    base = fwd["ambient_two_pass"]
    return {
        "N": N, "m": m, "n": n, "k": k, "T": T,
        "flops": f,
        "totals_forward": fwd,
        "totals_backward": bwd,
        "gram_reference": gram,
        "chain_ambient_syrk": T * (3 * m * m * n + m ** 3),
        "best_direct_variant": best,
        "best_saving_vs_two_pass_pct": round(100.0 * (base - fwd[best]) / base, 4),
        "lazy_saving_vs_two_pass_pct": round(100.0 * (base - fwd["ambient_lazy_stage0"]) / base, 4),
        "fused_literal_overhead_vs_two_pass_pct": round(100.0 * (fwd["ambient_fused_literal"] - base) / base, 4),
        "projection_share_of_two_pass_total_pct": round(100.0 * f["proj_two_pass"] / base, 4),
        "gram_forward_vs_two_pass_ratio": round(gram["gram_forward_ambient"] / base, 4),
        "workspace_scalars": {
            "projection_temporaries_fused": k * (m + n) + k * k,
            "chain_forward_ambient_peak": 2 * m * n + 3 * m * m,
            "chain_forward_left_reduced_peak": 2 * mk * n + 3 * mk * mk + m * k + k * k,
            "reverse_tape_ambient": T * (m * n + 2 * m * m),
            "reverse_tape_left_reduced": T * (mk * n + 2 * mk * mk),
            "reverse_tape_gram": T * 3 * m * m + m * n,
            "tape_free_tangent_as_adjoint": 4 * m * n + 4 * m * m,
        },
    }


def build():
    rows = [row(N, k) for N in NS for k in KS]
    return {
        "problem": "B3 / T8",
        "model": "p x q times q x r product = 2 p q r flops; additions/scalings free; m = N/4, n = N, T = 4",
        "T": T_STAGES,
        "formulas": FORMULAS,
        "direct_variants": DIRECT_VARIANTS,
        "per_stage_products": {
            "forward_direct": {"rectangular": 2, "square": 1},
            "backward_direct": {"rectangular": 3, "square": 1},
            "tangent_direct": {"rectangular": 3, "square": 1},
            "forward_gram_total": {"rectangular": 2, "square": "4T-3"},
            "backward_gram_total": {"rectangular": 3, "square": "6T-5"},
        },
        "notes": [
            "left_reduced is the FLOP argmin among direct variants for every T >= 1: "
            "saving = T[4n(2mk-k^2) + 2(m^3-(m-k)^3)] - 4kn(m-k) > 0.",
            "fused 4-term formula is NOT cheaper than two one-sided passes: equal leading term 8kmn when regrouped "
            "as a rank-2k update (+4k^2 m), and 25% more projection flops (10kmn) when evaluated literally.",
            "gram_* rows are exact-arithmetic equivalents only; their finite-precision stability is problem B2.",
        ],
        "rows": rows,
    }


if __name__ == "__main__":
    out = build()
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flops_b3.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {path}")
    hdr = f"{'N':>6} {'m':>5} {'k':>3} | {'2-pass tot':>11} {'fused-lit':>10} {'lazy':>10} {'left-red':>10} {'full-red':>10} | {'best':>12} {'save%':>7} {'proj%':>6} | {'bwd amb':>10} {'gram fwd':>10}"
    print(hdr)
    for r in out["rows"]:
        t = r["totals_forward"]
        print(f"{r['N']:>6} {r['m']:>5} {r['k']:>3} | {t['ambient_two_pass']:>11.4e} {t['ambient_fused_literal']:>10.4e} "
              f"{t['ambient_lazy_stage0']:>10.4e} {t['left_reduced']:>10.4e} {t['full_reduced']:>10.4e} | "
              f"{r['best_direct_variant']:>12} {r['best_saving_vs_two_pass_pct']:>7.3f} {r['projection_share_of_two_pass_total_pct']:>6.3f} | "
              f"{r['totals_backward']['ambient']:>10.4e} {r['gram_reference']['gram_forward_ambient']:>10.4e}")
