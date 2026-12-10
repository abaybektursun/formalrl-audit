"""B11-K4c (wave4): impl/b1 polar_187 with OPERAND_FMT = "fp8" reports info['eps_model'] WITHOUT the fp8 stages:
it is max(SR_TABLE bf16-calibrated eps, 0.5 gam(h_acc(n, ACC_MODEL))), identical to the bf16 run, while THM-B11's own
Lemma R8 (verify/b11_fp8.certify_chain, omega = 0.5, FP8_ACC = tc_B200fp8_chain) certifies only 8.4e-4 for the same
chain with FP8_STAGES on (64 x 4096, rho0 key 1/16, fp8 stages (1, 2, 3)).  Reported orthogonality certificate:
1.37e-4 at ACC_MODEL = tc_A100_chain (6x below what R8 proves), 3.9e-6 at ACC_MODEL = "rn" (215x below).  Measured
orthogonality (~1e-6) is fine -- the over-claim is in the reported certificate, not in the arithmetic.
Exits 0 when eps_model(fp8 run) < R8 eps of the fp8 chain."""
import os, sys
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path[:0] = ["/workspace/claude-work/impl", "/workspace/claude-work/verify"]
import numpy as np
import b1_noise_penalised_minimax_chains as B1
import b11_fp8 as F

W, G16 = 0.5, F.gam_units(83)


def lev(fp8, n):
    g8 = F.gam_units(F.h_acc_fp8(n, "B200fp8", None))
    return dict(ups_x=W * (F.U8 if fp8 else F.U187), ups_r=W * F.U187, ups_m=W * (F.U8 if fp8 else F.U187),
                gam_a=g8 if fp8 else G16, gam_r=G16, gam_c=g8 if fp8 else G16, alpha_a2=1.0, alpha_c=1.0)


if __name__ == "__main__":
    m, n, kappa = 64, 4096, 100.0
    rng = np.random.default_rng(0)
    U = np.linalg.qr(rng.standard_normal((m, m)))[0]
    V = np.linalg.qr(rng.standard_normal((n, m)))[0]
    G = (U * np.geomspace(1, 1 / kappa, m)) @ V.T
    hit = 0
    for acc in ("tc_A100_chain", "rn"):
        B1.ACC_MODEL, B1.OPERAND_FMT = acc, "fp8"
        X, info = B1.polar_187(G, kappa=kappa)
        key = next(k for k, v in B1.SR_TABLE.items()
                   if len(v[1]) == info["engine_stages"] and B1.FP8_STAGES[k] == info["fp8_stages"])
        st = B1.SR_TABLE[key][1]
        e8, _ = F.certify_chain(st, key, m, [lev(t in info["fp8_stages"], n) for t in range(len(st))])
        meas = float(np.max(np.abs(np.linalg.svd(X.astype(float), compute_uv=False) - 1)))
        print("ACC_MODEL=%-14s fp8_stages=%s reported eps_model=%.2e  Lemma R8 (fp8 chain)=%.2e  measured=%.1e"
              % (acc, info["fp8_stages"], info["eps_model"], e8, meas))
        hit += bool(info["fp8_stages"]) and info["eps_model"] < e8
    B1.ACC_MODEL, B1.OPERAND_FMT = "tc_A100_chain", "bf16"
    print("REPRODUCED (reported certificate below R8 in %d/2)" % hit if hit else "NOT reproduced")
    sys.exit(0 if hit else 1)
