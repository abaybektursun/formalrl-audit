"""B9-K2: THM-B2's dispatch precondition (2 sqrt(m) kappa / 257 <= 1) does NOT protect the Gram path on a chained
truncating A100 engine: alignment truncation drops each tiny product against the O(1) accumulator, so the ENGINE GRAM
A = Xt Xt^T itself loses rank (no operand rounding involved). Part 2: THM-B1's calibrated eps (3.9e-6) is violated
~30x at n = 32768 on the chained engine (orthogonality floor ~ half the coherent Gram truncation bias); B1 safe mode
itself does not lose rank. Promoted engine (per-128 K-tile + RN add) and RN engine are fine. Exits 0 if reproduced."""
import math, os, sys
import numpy as np
sys.path.insert(0, "/workspace/claude-work/impl")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b1_noise_penalised_minimax_chains as B1
import b2_gram_segmented_polar as B2
from tcsim import tc_matmul, tc_promoted_matmul

RN_MM = B1.mm
ENG = {"rn": RN_MM,
       "chain": lambda A, B, engine=True: tc_matmul(A, B) if engine else RN_MM(A, B, engine),
       "promo": lambda A, B, engine=True: tc_promoted_matmul(A, B) if engine else RN_MM(A, B, engine)}
orth = lambda Q: float(np.max(np.abs(np.linalg.svd(Q.astype(np.float64), compute_uv=False) - 1.0)))

if __name__ == "__main__":
    n, ok = 32768, True
    s = math.sqrt(0.45 * 2.0 ** -24)                     # products ~0.9 of the alignment quantum after 1/nu scaling
    X = np.zeros((2, n)); X[:, 0] = 1.0; X[0, 1:] = s; X[1, 1:] = -s
    X = B1.rn_1_8_7(X.astype(np.float32))
    sv = np.linalg.svd(X.astype(np.float64), compute_uv=False)
    kap = 1.01 * sv[0] / sv[-1]
    pre = 2 * math.sqrt(2) * kap / 257
    print("Part 1 (B2): m=2 n=%d kappa=%.2f precondition 2sqrt(m)kappa/257=%.3f <= 1, eps=1e-2" % (n, kap, pre))
    res = {}
    B2.ACC_MODEL = "rn"            # the pre-fix default: reproduces the failure (the shipped default "tc_A100_chain"
    #                               plus the rank-retention guard routes this input to rect -- checked at the end)
    for en, f in ENG.items():
        B1.mm = f
        Xt = B1.rn_1_8_7((X / B1.frobenius_upper(X)).astype(np.float32))
        lam = np.linalg.eigvalsh(f(Xt, Xt.T).astype(np.float64))
        Q, info = B2.polar_dispatch(X, kap, eps=1e-2)
        res[en] = (info["dispatch"], orth(Q))
        print("  %-5s engine Gram eigs %s -> dispatch %s, max|sigma(Q)-1| = %.3e" % (en, lam, *res[en]))
    B1.mm = RN_MM
    ok &= pre <= 1 and res["chain"][0] != "rect" and res["chain"][1] > 1e-2
    ok &= res["rn"][1] < 1e-2 and res["promo"][1] < 1e-2
    # Part 2: B1 calibrated eps on the chained engine
    rng = np.random.default_rng(0)
    m = 4
    U, _ = np.linalg.qr(rng.standard_normal((m, m)))
    V, _ = np.linalg.qr(rng.standard_normal((n, m)))
    Y = (U * np.geomspace(1, 2 * math.sqrt(m) / (0.99 * 257), m)) @ V.T
    Y = (Y + 3.0 * np.outer(np.ones(m), np.abs(rng.standard_normal(n))) / math.sqrt(n)).astype(np.float32)
    sv = np.linalg.svd(Y.astype(np.float64), compute_uv=False)
    out = {}
    for en in ("rn", "chain"):
        B1.mm = ENG[en]
        Q, info = B1.polar_187(Y, kappa=1.01 * sv[0] / sv[-1], safe=True)
        out[en] = orth(Q)
    B1.mm = RN_MM
    print("Part 2 (B1): m=4 n=%d eps_model=%.2e  rn: %.2e  chain: %.2e" % (n, info["eps_model"], out["rn"], out["chain"]))
    ok &= out["rn"] < info["eps_model"] and out["chain"] > 10 * info["eps_model"]
    print("REPRODUCED" if ok else "NOT reproduced")
    sys.exit(0 if ok else 1)
