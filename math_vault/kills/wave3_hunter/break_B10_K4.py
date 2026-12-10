"""B10-K4: (a) flat top spectrum (all top-k singular values equal, kt = 1), k = 16, gap s_{k+1}/s_k = 0.8: B10 uses only
1.29x fewer (1,8,7) G-product FLOPs than B4 (< 1.5x claim at gaps >= 0.8); (b) rank-deficient tail (rank = k + 2),
k = 4, gap 0.8: B10 uses MORE G-product FLOPs than B4 (ratio 0.75 < 1); (c) warm update k = 4, gap 0.8, ||dG|| =
0.3 s_{k+1}: ratio 1.39 < 1.5. Correctness and the certified flag SURVIVE in all three (e < 1e-6, no false certificate).
Exits 0 when the ratio violations reproduce."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path[:0] = ["/workspace/claude-work/impl", "/workspace/claude-work/verify"]
import numpy as np
import b4_svdfree_subspace_tracking as B4
import b10_chebyshev_subspace_tracking as B10
from test_thm_b4_svdfree_subspace_tracking import make, oracle, sint

TOL = 1e-6


def cold(G, k):
    Ue, so, Ve = oracle(G, k)
    U4, V4, _, i4 = B4.topk_subspace(G, k)
    U, V, _, i = B10.topk_subspace_cheb(G, k)
    return max(sint(Ue, U), sint(Ve, V)), i["certified"], i4["gemm_flops_187"] / i["gemm_flops_187"]


def warm(k, gap, amp):
    G0 = make(300, 700, k, gap, 10, 1e4, seed=20)
    i0 = B4.topk_subspace(G0, k)[3]
    dG = np.random.default_rng(21).standard_normal(G0.shape).astype(np.float32)
    G1 = (G0 + dG * np.float32(amp * gap * 0.1 / np.linalg.norm(dG, 2))).astype(np.float32)
    Ue, so, Ve = oracle(G1, k)
    i4 = B4.update_subspace(G1, None, i0["V_block"], k)[3]
    U, V, _, i = B10.update_subspace_cheb(G1, None, i0["V_block"], k)
    return max(sint(Ue, U), sint(Ve, V)), i["certified"], i4["gemm_flops_187"] / i["gemm_flops_187"]


if __name__ == "__main__":
    a = cold(make(300, 700, 16, 0.8, 1, 1e4, seed=0), 16)
    b = cold(make(300, 700, 4, 0.8, 10, 1e4, rank=6, seed=4), 4)
    c = warm(4, 0.8, 0.3)
    for name, (e, cert, r) in (("(a) flat top kt=1, k=16, gap 0.8", a), ("(b) rank k+2, k=4, gap 0.8", b),
                               ("(c) warm, k=4, gap 0.8, |dG|=0.3 s_k+1", c)):
        print("%-40s sin-theta=%.2e certified=%s  B4/B10 FLOP ratio=%.2f" % (name, e, cert, r))
    ok = a[2] < 1.5 and b[2] < 1.0 and c[2] < 1.5
    ok &= all(e < TOL and not (cert and e > TOL) for e, cert, _ in (a, b, c))
    print("REPRODUCED" if ok else "NOT reproduced")
    sys.exit(0 if ok else 1)
