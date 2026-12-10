"""Measured error table for THM-A1 (reuses the Gate-2 test module). Writes thm_a1_measured.json."""
import json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "verify"))
import test_thm_a1_semisep_sub3gemm as T

def main(seeds=range(6)):
    out = {}
    for scheme, (mult, needs_rep) in T.SCHEMES.items():
        acc = {k: [] for k in ("fwd", "abar_rect", "abar_rowcol", "xbar", "ubar", "vbar")}
        for (C, n, p) in ((64, 64, 64), (128, 128, 64), (256, 64, 128), (256, 128, 128)):
            for kind in T.PROFILES:
                for seed in seeds:
                    a, U, V, X, Yb = T.make_chunk(C, n, p, kind, 1000 + seed, needs_rep)
                    ref = T.reference(a, U, V, X, Yb)
                    Y, ab, Xb, Ub, Vb, _ = T.pipeline(a, U, V, X, Yb, mult)
                    _, ab_rc, *_ = T.pipeline(a, U, V, X, Yb, mult, reduction="rowcol")
                    Nref = np.tril(ref["L"] * ref["Z"])
                    acc["fwd"].append(T.rel_l2(Y, ref["Y"]))
                    acc["abar_rect"].append(T.rel_l2(ab[1:], ref["abar"][1:]))
                    acc["abar_rowcol"].append(T.rel_l2(ab_rc[1:], ref["abar"][1:]))
                    acc["xbar"].append(T.rel_l2(Xb, ref["M"].T @ T.d64(Yb)))
                    acc["ubar"].append(T.rel_l2(Ub, Nref @ T.d64(V)))
                    acc["vbar"].append(T.rel_l2(Vb, Nref.T @ T.d64(U)))
        out[scheme] = {"dense_gemms_of_6": T.NOMINAL_GEMMS[scheme], "representable_inputs": needs_rep,
                       **{k: {"median": float(np.median(v)), "max": float(np.max(v))} for k, v in acc.items()}}
    (pathlib.Path(__file__).parent / "thm_a1_measured.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(f"{k:20s} gemms={v['dense_gemms_of_6']:2d} " + " ".join(f"{m}={v[m]['median']:.2e}/{v[m]['max']:.2e}" for m in ("fwd", "abar_rect", "abar_rowcol", "xbar", "ubar", "vbar")))

if __name__ == "__main__":
    main()
