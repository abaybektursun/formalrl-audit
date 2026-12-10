"""THM-B4 cost model: (1,8,7)-GEMM FLOPs, binary32 side work, bytes and wire scalars vs a binary64 SVD.

Units: 1 unit = one (1,8,7)-operand GEMM FLOP (2 per MAC).  Hardware ratios (assumption, '1:64 FP64 parts'):
binary64 FLOP = 64 units, binary32 non-GEMM / small-LAPACK FLOP = 16 units.
binary64 SVD with thin vectors (Golub-Kahan-Reinsch, R-SVD for m <= n): 4 m^2 n + 22 m^3 FLOPs.
"""
R64, R32 = 64.0, 16.0


def iter_cost(m, n, l, fine, S=4):
    """FLOPs of one full iteration (left + right half-step) of impl/b4_svdfree_subspace_tracking._run."""
    P = S * (S + 1) // 2
    gemm = (4 * P if fine else 12) * m * n * l                       # G@V and G.T@U
    pass_ = (2 * P + 12) if fine else 24                             # Gram + basis product per CholQR pass (per d l^2)
    gemm += 3 * pass_ * (m + n) * l * l + 24 * (m + n) * l * l + 24 * m * l * l   # CholQR3 x2, RR rotations, estimate
    side32 = (14 * P * m * n * l / 256 if fine else 0) + 6 * S * (m + n) * l + 2 * (40 * l ** 3)  # TwoSum, slicing, l^3
    return gemm, side32


def run_cost(m, n, k, qc, qf, S=4, p=None):
    l = min(k + (max(16, k) if p is None else p), m)
    gc, sc = iter_cost(m, n, l, False, S)
    gf, sf = iter_cost(m, n, l, True, S)
    gemm = qc * gc + qf * gf
    side = qc * sc + qf * sf + (6 * S * m * n if qf else 0)          # one block-fixed-point slicing pass over G
    units = gemm + R32 * side
    svd = 4.0 * m * m * n + 22.0 * m ** 3
    return dict(m=m, n=n, k=k, l=l, q_coarse=qc, q_fine=qf, S=S, gemm187_flops=gemm, binary32_side_flops=side,
                cost_units=units, svd64_flops=svd, svd64_units=R64 * svd, ratio_vs_svd64=R64 * svd / units,
                workspace_bytes=2 * m * n * (S + 2) + 4 * (m + n) * l * 6,   # G slices + coarse split, 6 blocks
                tile_sram_bytes=128 * 256 * 2 + 256 * 64 * 2 + 3 * 128 * 64 * 4,
                wire_scalars_per_iter=2 * m * l + 6 * l * l + 2 * l * l,     # n-sharded G: double-float G@V, Grams
                use_svdfree=units < R64 * svd)                               # zero-regression guard


def table(qc=8, qf=18, ks=(4, 16, 64)):
    return [run_cost(N // 4, N, k, qc, qf) for N in (1024, 2048, 4096, 8192, 16384, 32768) for k in ks]


if __name__ == "__main__":
    for r in table():
        print(f"N={r['n']:6d} k={r['k']:3d} ratio={r['ratio_vs_svd64']:8.1f} guard={r['use_svdfree']}")
    for r in table(0, 11, (16,)):
        print(f"warm N={r['n']:6d} ratio={r['ratio_vs_svd64']:8.1f}")
