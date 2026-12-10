"""
Leading-constant cost model for odd-polynomial polar chains (theorem B1, Gate 3).

Conventions
-----------
* A dense p x q times q x r product costs 2*p*q*r FLOPs (multiplies + adds); no symmetry is
  exploited (a generic GEMM engine is assumed).
* X is m x n with m <= n.  One odd stage of degree d = 2q+1 evaluated in Gram form
      A = X X^T                      1 rectangular product   2 m^2 n
      A^2, ..., A^q                  (q-1) square products   2 m^3 each
      M = c3 A + ... + cd A^q        axpy, O(m^2)            (q m^2, lower order)
      X+ = c1 X + M X                1 rectangular product   2 m^2 n   (+ 2 m n axpy)
* Workspace is counted in scalars of the accumulator format (binary32, 4 bytes).
* Wire: X is column-sharded over P workers (n/P columns each).  The only cross-shard object per
  stage is the Gram matrix A = sum_s X_s X_s^T; an all-reduce of k scalars over P workers is
  charged 2 (P-1) k scalars (reduce up a tree + broadcast down), with k = m (m+1)/2 (symmetric).
"""
from __future__ import annotations

SIZES = (1024, 2048, 4096, 8192, 16384, 32768)
BYTES_ACC = 4  # binary32 accumulator / storage


def stage_flops(m: int, n: int, d: int = 5) -> int:
    """Forward FLOPs of one odd degree-d stage (leading terms, exact integers)."""
    q = (d - 1) // 2
    return 4 * m * m * n + 2 * (q - 1) * m ** 3 + q * m * m + 2 * m * n


def stage_flops_backward(m: int, n: int, d: int = 5) -> int:
    """Reverse-mode FLOPs of one degree-5 (or 3) stage given saved X_t (A_t, A_t^2 recomputed).

    Xbar = q(A) Xbar' + K X,  K = c3 Sig + c5 (Sig A + A Sig),  Sig = S + S^T,  S = Xbar' X^T.
      recompute A (rect) [+ A^2 (square) for d=5]
      S = Xbar' X^T                 rect
      Sig A                         square (d = 5 only; A Sig is its transpose)
      q(A) Xbar'  and  K X          2 rect
    """
    if d not in (3, 5):
        raise ValueError("backward model implemented for d in {3,5}")
    rect = 2 * m * m * n
    sq = 2 * m ** 3
    if d == 3:
        return 4 * rect
    return 4 * rect + 2 * sq


def chain_flops(m: int, n: int, T: int, d: int = 5) -> int:
    return T * stage_flops(m, n, d)


def chain_workspace_bytes(m: int, n: int, d: int = 5, T: int = 0, reverse: bool = False) -> int:
    """Peak workspace.  Forward: X, X+ (2 m n) and A, A^2.., M (q+1 m x m buffers, at least 2).

    Reverse mode additionally keeps the T stage inputs X_0..X_{T-1} (T m n scalars) and one extra
    m x n cotangent and two m x m temporaries.
    """
    q = (d - 1) // 2
    fwd = 2 * m * n + max(2, q + 1) * m * m
    if not reverse:
        return BYTES_ACC * fwd
    return BYTES_ACC * (fwd + T * m * n + m * n + 2 * m * m)


def chain_wire_scalars(m: int, T: int, P: int) -> int:
    """Inter-shard scalars for a T-stage chain on a column-sharded X (see module docstring)."""
    if P <= 1:
        return 0
    return T * 2 * (P - 1) * (m * (m + 1) // 2)


def depth_for_target(rho0: float, eta: float, d: int, target: float, phi, max_T: int = 12):
    """Smallest T with certified error <= target under the greedy recursion `phi` (rho -> rho'),
    or None if the recursion stalls / leaves (0, 1] first."""
    rho = rho0
    for T in range(1, max_T + 1):
        rho_next = phi(rho, eta, d)
        if not (0.0 < rho_next <= 1.0):
            return None
        eps = (1.0 - rho_next) / (1.0 + rho_next)
        if eps <= target:
            return T
        if rho_next <= rho:  # no certified progress any more
            return None
        rho = rho_next
    return None


def table(T_ours: int, T_base: int = 5, d: int = 5, aspect: int = 4, P: int = 4):
    """Rows for n = N in SIZES, m = N // aspect: baseline (T_base stages) vs ours (T_ours stages)."""
    rows = []
    for N in SIZES:
        n, m = N, N // aspect
        rows.append({
            "N": N, "m": m, "n": n,
            "flops_stage": stage_flops(m, n, d),
            "flops_baseline": chain_flops(m, n, T_base, d),
            "flops_ours": chain_flops(m, n, T_ours, d),
            "flops_ours_backward": T_ours * stage_flops_backward(m, n, d) if d in (3, 5) else None,
            "workspace_bytes_fwd": chain_workspace_bytes(m, n, d),
            "workspace_bytes_rev": chain_workspace_bytes(m, n, d, T=T_ours, reverse=True),
            "wire_scalars_baseline": chain_wire_scalars(m, T_base, P),
            "wire_scalars_ours": chain_wire_scalars(m, T_ours, P),
        })
    return rows


if __name__ == "__main__":
    import json
    print(json.dumps(table(T_ours=4), indent=1))
