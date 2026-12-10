"""C2 cost model: sparse K-routed bank of E gated bilinear operators with frozen block-E2M1 weights and
rank-s trainable perturbations.  Pure Python (stdlib only), exact integer / rational arithmetic.

    python3 verify/c2_cost_model.py        # writes benchmarks/c2_fused/tables.json and tables.md

Operator r (bucket of n = N_r routed rows):   y = D_r( phi(G_r x + g_r) * (U_r x + u_r) ),
    G_r, U_r  =  What + alpha * B A,   What: M x d frozen, 4-bit E2M1 codes + one 16-bit scale per (row, 16 columns),
    B: M x s, A: s x d trainable,  D_r: p x M dense.

STRATEGIES (per bucket)
    "M"   materialise the merged dense weight W = What + alpha B A in 16 bit, dense GEMMs; on the adjoint pass form the
          dense M x d cotangent  Wbar = Zbar^T X  and project it:  Abar = alpha B^T Wbar,  Bbar = alpha Wbar A^T.
    "F"   fused: contract the codes block by block, scale each 16-term partial sum in the accumulator, add the thin
          path alpha (X A^T) B^T; adjoint forms only thin cotangents (n x s and s x d / M x s objects).
    "MF"  (extension) materialised merged weight for the two big GEMMs, thin cotangents.
    "DQ"  (extension) dequantise-only materialisation of What (no merge), thin low-rank path and thin cotangents.
    "Hy"  per-bucket argmin over a menu (default menu = ("M", "F")).

COUNTING CONVENTIONS (all explicit parameters of `Params`)
    * a p x q by q x r product costs 2pqr FLOPs;
    * fused contraction: 16 multiplies + 16 adds per block as in the dense product, plus `c_scale` extra FLOPs per
      (row, sample, block) for the scale (c_scale = 1: exactly one extra multiply, i.e. (2 + 1/16) FLOPs per weight);
    * materialisation: 2 M d s for alpha*B*A plus `c_dq` FLOPs per weight (1 scale multiply + 1 merge add);
      dequantise-only: 1 FLOP per weight;
    * O(n M), O(n p) element-wise work (biases, phi, Hadamard product, routing weights) is identical in every strategy
      and omitted (< 0.2 % of any total); the dense map D_r is counted and reported as "common".
"""
from __future__ import annotations

import heapq
import itertools
import json
import math
import os
from collections import Counter
from dataclasses import asdict, dataclass, replace
from fractions import Fraction as Fr
from functools import lru_cache

PURE = ("M", "F")
EXTENDED = ("M", "MF", "DQ", "F")
MODES = ("inference", "training")
N_GRID = (1024, 2048, 4096, 8192, 16384, 32768)
E_GRID = (64, 128, 256)
K_GRID = (2, 4, 8)
S_GRID = (8, 32)
P_SHARD_GRID = (2, 4, 8)
ROUTINGS = ("uniform", "zipf")
INF = math.inf


@dataclass(frozen=True)
class Params:
    d: int = 1024           # input width
    M: int = 1024           # hidden width (rows of G_r, U_r)
    p: int = 1024           # output width (rows of D_r)
    s: int = 8              # rank of the trainable perturbation
    g: int = 16             # quantisation block (input columns per scale)
    n_mat: int = 2          # quantised matrices per operator (G_r and U_r)
    code_bits: int = 4
    scale_bits: int = 16
    b_w: int = 2            # bytes/entry of a materialised dense weight ((1,8,7) memory)
    b_x: int = 2            # bytes/entry of activations
    b_g: int = 4            # bytes/entry of cotangent accumulators (binary32)
    b_lr: int = 2           # bytes/entry of A, B and of the dense output map D
    c_scale: int = 1        # extra FLOPs per (row, sample, block) for scaling the partial sum in the accumulator
    c_dq: int = 2           # FLOPs/weight for dequantise (1) + merge-add (1) on top of the 2Mds product
    remat: int = 2          # materialisations per training evaluation (2: forward + adjoint; 1: W kept in memory)
    nu: int = 1             # inference evaluations served by one materialisation (>1 only when A, B are frozen)
    rfo: int = 0            # read-for-ownership bytes charged per written dense byte (0 or 1)
    save_T: bool = True     # thin strategies save T = X A^T (n x s) for the adjoint instead of recomputing it
    save_X: bool = True     # gathered inputs X_r are saved for the adjoint (False: regathered from the layer input)
    train_D: bool = True    # the dense output map D_r is trainable (identical in every strategy)

    # ---- derived sizes ------------------------------------------------------------------------------------------
    @property
    def Md(self) -> int:
        return self.M * self.d

    @property
    def lr(self) -> int:
        """s (M + d): entries of one (B, A) pair."""
        return self.s * (self.M + self.d)

    @property
    def q(self) -> Fr:
        return Fr(self.c_scale, self.g)

    @property
    def bits_per_weight(self) -> Fr:
        return Fr(self.code_bits) + Fr(self.scale_bits, self.g)

    @property
    def code_bytes(self) -> Fr:
        """Bytes of one frozen matrix in its compressed form (codes + scales)."""
        return self.bits_per_weight * self.Md / 8

    @property
    def cW(self) -> int:
        """FLOPs to materialise one merged weight."""
        return 2 * self.Md * self.s + self.c_dq * self.Md if self.s > 0 else self.Md

    @property
    def cQ(self) -> int:
        """FLOPs to dequantise one frozen weight (no merge)."""
        return self.Md


# =====================================================================================================================
# 1. FLOPs.  Every per-matrix cost is affine in the bucket size:  cost(n) = a * [n > 0] + b * n.
# =====================================================================================================================
@lru_cache(maxsize=None)
def flops_matrix_coeffs(P: Params, strategy: str, mode: str) -> tuple[Fr, Fr]:
    Md, lr, q = P.Md, P.lr, P.q
    recompute_T = 0 if P.save_T else 2 * P.s * P.d
    if mode == "inference":
        table = {
            "M": (Fr(P.cW, P.nu), Fr(2 * Md)),
            "MF": (Fr(P.cW, P.nu), Fr(2 * Md)),
            "DQ": (Fr(P.cQ, P.nu), Fr(2 * Md + 2 * lr)),
            "F": (Fr(0), (2 + q) * Md + 2 * lr),
        }
    elif mode == "training":
        table = {
            # fwd GEMM + Xbar GEMM + dense cotangent GEMM (6 n M d); two projections of Wbar (4 s M d)
            "M": (Fr(P.remat * P.cW + 4 * P.s * Md), Fr(6 * Md)),
            # fwd GEMM + Xbar GEMM (4 n M d); T = X A^T, S = Zbar B, Abar = S^T X, Bbar = Zbar^T T (4 n s (M + d))
            "MF": (Fr(P.remat * P.cW), Fr(4 * Md + 4 * lr)),
            # fwd: 2nMd + T (2nsd) + T B^T (2nMs);  adj: 2nMd + S (2nMs) + S A (2nsd) + Abar (2nsd) + Bbar (2nMs)
            "DQ": (Fr(P.remat * P.cQ), Fr(4 * Md + 6 * lr + recompute_T)),
            "F": (Fr(0), (4 + 2 * q) * Md + 6 * lr + recompute_T),
        }
    else:
        raise ValueError(mode)
    return table[strategy]


def flops_common_coeff(P: Params, mode: str) -> int:
    """Slope (per routed row) of the strategy-independent dense output map D_r (p x M)."""
    if mode == "inference":
        return 2 * P.p * P.M
    return 2 * P.p * P.M * (3 if P.train_D else 2)   # Y = H D^T, Hbar = Ybar D, (Dbar = Ybar^T H)


def flops_matrix(P: Params, strategy: str, mode: str, n: int) -> Fr:
    a, b = flops_matrix_coeffs(P, strategy, mode)
    return a + b * n if n > 0 else Fr(0)


def flops_operator(P: Params, strategy: str, mode: str, n: int, include_common: bool = True) -> Fr:
    if n <= 0:
        return Fr(0)
    return P.n_mat * flops_matrix(P, strategy, mode, n) + (flops_common_coeff(P, mode) * n if include_common else 0)


# =====================================================================================================================
# 2. Weight bytes streamed per evaluation (bandwidth).  One pass over a weight per contraction, or
#    passes(n) = ceil(n / tile) passes when the batch is processed in sample tiles.
# =====================================================================================================================
def passes(n: int, tile: int | None) -> int:
    return 1 if tile is None else max(1, -(-n // tile))


def stream_bytes_matrix(P: Params, strategy: str, mode: str, n: int, tile: int | None = None) -> Fr:
    if n <= 0:
        return Fr(0)
    Bc, Bw, Blr = P.code_bytes, P.b_w * P.Md, P.b_lr * P.lr
    wr = (1 + P.rfo) * Bw                      # writing a dense weight
    thin_out = P.b_g * P.lr                    # writing Abar, Bbar
    pi = passes(n, tile)
    if mode == "inference":
        table = {
            "F": pi * Bc + Blr,
            "DQ": (Bc + wr) / P.nu + pi * Bw + Blr,
            "MF": (Bc + Blr + wr) / P.nu + pi * Bw,
            "M": (Bc + Blr + wr) / P.nu + pi * Bw,
        }
    elif mode == "training":
        mat = P.remat * (Bc + Blr + wr)        # read codes + factors, write W, once or twice
        table = {
            "F": 2 * pi * Bc + 2 * Blr + thin_out,
            "DQ": P.remat * (Bc + wr) + 2 * pi * Bw + 2 * Blr + thin_out,
            "MF": mat + 2 * pi * Bw + Blr + thin_out,
            # dense cotangent: written once, read twice (two projections); B, A read once more for the projections
            "M": mat + 2 * pi * Bw + (1 + P.rfo) * P.b_g * P.Md + 2 * P.b_g * P.Md + Blr + thin_out,
        }
    else:
        raise ValueError(mode)
    return Fr(table[strategy])


def stream_bytes_common(P: Params, mode: str, n: int, tile: int | None = None) -> Fr:
    if n <= 0:
        return Fr(0)
    D = P.b_lr * P.p * P.M
    if mode == "inference":
        return Fr(passes(n, tile) * D)
    return Fr(2 * passes(n, tile) * D + (P.b_g * P.p * P.M if P.train_D else 0))


def stream_bytes_operator(P: Params, strategy: str, mode: str, n: int, tile: int | None = None,
                          include_common: bool = True) -> Fr:
    if n <= 0:
        return Fr(0)
    return P.n_mat * stream_bytes_matrix(P, strategy, mode, n, tile) + (stream_bytes_common(P, mode, n, tile) if include_common else 0)


# =====================================================================================================================
# 3. Workspace, saved-for-backward state, cotangent state.
# =====================================================================================================================
def act_bytes(P: Params, n: int) -> int:
    """Per-bucket activation buffers: gathered X_r [n, d], pre-activations [n, 2M], hidden [n, M], output [n, p]."""
    return n * (P.d + 3 * P.M + P.p) * P.b_x


def workspace_bucket(P: Params, strategy: str, mode: str, n: int) -> int:
    """Peak transient bytes while one bucket of n rows is being processed (operators processed one at a time)."""
    if n <= 0:
        return 0
    Bw = P.n_mat * P.b_w * P.Md
    thin = P.n_mat * n * P.s * P.b_x           # one n x s buffer per matrix
    if mode == "inference":
        extra = {"F": thin, "DQ": thin + Bw, "MF": Bw, "M": Bw}[strategy]
        return act_bytes(P, n) + extra
    # training: the adjoint sweep is the peak -- primal buffers (restored) + their cotangents + strategy temporaries
    extra = {
        "F": thin,                                   # S = Zbar B   (T is saved state)
        "DQ": thin + Bw,
        "MF": 2 * thin + Bw,                         # T and S
        "M": Bw + P.n_mat * P.b_g * P.Md,            # re-materialised W + dense cotangent Wbar
    }[strategy]
    return 2 * act_bytes(P, n) + extra


def saved_state_bucket(P: Params, strategy: str, n: int) -> int:
    """Bytes kept from the forward to the adjoint pass for one bucket (training)."""
    if n <= 0:
        return 0
    base = n * 2 * P.M * P.b_x + (n * P.d * P.b_x if P.save_X else 0) + 4 * n      # pre-activations, X_r, row index
    if strategy in ("F", "DQ") and P.save_T:
        base += P.n_mat * n * P.s * P.b_x
    if strategy in ("M", "MF", "DQ") and P.remat == 1:
        base += P.n_mat * P.b_w * P.Md                                          # W kept instead of re-materialised
    return base


def cotangent_state_bucket(P: Params, strategy: str, n: int) -> int:
    """Parameter-cotangent bytes that must be held for an active operator until the optimiser / all-reduce."""
    if n <= 0:
        return 0
    per_matrix = P.Md if strategy == "M" else P.lr
    return P.n_mat * per_matrix * P.b_g


# =====================================================================================================================
# 4. Inter-shard wire scalars.
#    W1  E operators are partitioned over P_shard workers (E / P_shard each); every row has a home worker; routing is
#        independent of the home worker, so a routed (row, operator) pair is off-shard with probability 1 - 1/P_shard.
#    W2  an off-shard pair ships x_i (d scalars) to the operator's shard and y_{i,r} (p scalars) back; the adjoint
#        ships ybar (p) and returns the xbar contribution (d).
#    W3  the parameter cotangent of every active operator is all-reduced: 2 (P_shard - 1) * size scalars
#        (reduce + broadcast; equals the total volume of a ring all-reduce).  Strategy "M" all-reduces the dense
#        M x d cotangents, every other strategy the thin (s x d, M x s) ones.
# =====================================================================================================================
def wire_activation(P: Params, N: int, K: int, P_shard: int, mode: str) -> Fr:
    one_way = Fr(N * K * (P_shard - 1), P_shard) * (P.d + P.p)
    return one_way * (2 if mode == "training" else 1)


def wire_activation_dedup_uniform(P: Params, N: int, K: int, E: int, P_shard: int, mode: str) -> Fr:
    """Shard-level aggregation (uniform routing): x_i is shipped once per distinct remote shard it touches and the
    shard returns the already-summed  sum_{r in shard} w_{i,r} y_{i,r}.  Expected distinct remote shards per row =
    (P_shard - 1) * (1 - C(E - E/P_shard, K) / C(E, K))."""
    hit = 1 - Fr(math.comb(E - E // P_shard, K), math.comb(E, K))
    one_way = N * (P_shard - 1) * hit * (P.d + P.p)
    return one_way * (2 if mode == "training" else 1)


def wire_cotangent_operator(P: Params, strategy: str, P_shard: int) -> int:
    per_matrix = P.Md if strategy == "M" else P.lr
    return 2 * (P_shard - 1) * P.n_mat * per_matrix


def wire_cotangent_common_operator(P: Params, P_shard: int) -> int:
    return 2 * (P_shard - 1) * P.p * P.M if P.train_D else 0


# =====================================================================================================================
# 5. Thresholds and the dispatch rule.
# =====================================================================================================================
@lru_cache(maxsize=None)
def objective_coeffs(P: Params, strategy: str, mode: str, lam: Fr | int = 0) -> tuple[Fr, Fr]:
    """Affine coefficients (per matrix) of  J_lam = FLOPs + lam * streamed weight bytes  (single-pass byte model)."""
    a, b = flops_matrix_coeffs(P, strategy, mode)
    if lam:
        a = a + Fr(lam) * stream_bytes_matrix(P, strategy, mode, 1, None)   # byte cost is independent of n (n > 0)
    return a, b


def threshold(P: Params, mode: str, a: str = "M", b: str = "F", lam: Fr | int = 0):
    """Bucket size n* such that strategy `a` is strictly cheaper than `b` in J_lam  iff  n > n*.
    Returns a Fraction, 0 (a never worse for n >= 1 ... strictly cheaper for all n > 0) or math.inf (a never cheaper)."""
    aa, ba = objective_coeffs(P, a, mode, lam)
    ab, bb = objective_coeffs(P, b, mode, lam)
    da, db = aa - ab, ba - bb           # cost_a - cost_b = da + db * n
    if db < 0:
        return max(Fr(0), da / (-db))
    return INF if da >= 0 else None     # None: `a` cheaper only BELOW a finite size (not used by the M-vs-F family)


def byte_threshold(P: Params, mode: str, a: str = "M", b: str = "F", tile: int | None = None, n_max: int = 1 << 20):
    """Smallest n at which `a` streams strictly fewer weight bytes than `b`, or math.inf if none exists up to n_max
    (closed form: materialised strategies never do, because b_w > code bytes per weight)."""
    Bc, Bw = P.code_bytes, P.b_w * P.Md
    if a in ("M", "MF", "DQ") and b == "F" and Bw > Bc:
        return INF
    for n in range(1, n_max + 1):
        if stream_bytes_matrix(P, a, mode, n, tile) < stream_bytes_matrix(P, b, mode, n, tile):
            return n
    return INF


@lru_cache(maxsize=None)
def dispatch(P: Params, mode: str, n: int, menu: tuple[str, ...] = PURE, lam: Fr | int = 0) -> str | None:
    """Per-bucket strategy: argmin of J_lam over the menu (O(|menu|) = O(1)); ties go to the strategy that appears
    LAST in the menu (put "F" last: on a tie prefer the one that streams fewer bytes).  Empty bucket -> None.

    Optimality (separable objective): for ANY assignment pi,  sum_r c_{pi(r)}(N_r) >= sum_r min_sigma c_sigma(N_r),
    which is the cost of this rule; hence it is optimal over all |menu|^E assignments and never worse than any pure
    strategy.  For the menu (M, F) the argmin is a single threshold because c_M - c_F is affine in n (see
    `threshold`, `dispatch_rule_MF`)."""
    if n <= 0:
        return None
    best, best_cost = None, None
    for st in menu:
        a, b = objective_coeffs(P, st, mode, lam)
        c = a + b * n
        if best_cost is None or c <= best_cost:
            best, best_cost = st, c
    return best


def dispatch_rule_MF(P: Params, mode: str, n: int) -> str | None:
    """Closed-form O(1) rule for the menu ("M", "F"), FLOP objective, integer arithmetic only:
           materialise  iff  n * (b_F - b_M) > a_M     (all quantities multiplied by g to stay integral)."""
    if n <= 0:
        return None
    aM, bM = flops_matrix_coeffs(P, "M", mode)
    aF, bF = flops_matrix_coeffs(P, "F", mode)
    lhs, rhs = n * (bF - bM) * P.g, (aM - aF) * P.g
    assert lhs.denominator == 1 and rhs.denominator == 1
    return "M" if lhs.numerator > rhs.numerator else "F"


# =====================================================================================================================
# 6. Routing profiles.
# =====================================================================================================================
def uniform_buckets(N: int, K: int, E: int) -> list[int]:
    base, rem = divmod(N * K, E)
    return [base + (1 if r < rem else 0) for r in range(E)]


def zipf_buckets(N: int, K: int, E: int, a: float = 1.0) -> list[int]:
    """Capped Zipf loads: N_r = min(N, c * r^-a) (an operator can receive each row at most once), sum N_r = N K,
    integerised by largest remainders (ties to the smaller index).  Integer arithmetic only (deterministic).
    By Gale-Ryser any integer load vector with 0 <= N_r <= N and sum N K is realisable by a routing with exactly
    K distinct operators per row."""
    if a == 1:
        L = math.lcm(*range(1, E + 1))
        w = [L // r for r in range(1, E + 1)]             # exact weights proportional to 1/r
    else:
        w = [int((1 << 80) / r ** a) for r in range(1, E + 1)]
    total = N * K
    capped = [False] * E
    while True:                                           # water-filling against the cap N
        free_w = sum(wi for wi, cp in zip(w, capped) if not cp)
        remaining = total - N * sum(capped)
        newly = [i for i in range(E) if not capped[i] and remaining * w[i] > N * free_w]
        if not newly:
            break
        for i in newly:
            capped[i] = True
    out, frac = [], []
    for i in range(E):
        if capped[i]:
            out.append(N)
            frac.append(0)
        else:
            qv, rv = divmod(remaining * w[i], free_w)
            out.append(qv)
            frac.append(rv)
    short = total - sum(out)
    for i in sorted(range(E), key=lambda i: (-frac[i], i))[:short]:
        out[i] += 1
    assert sum(out) == total and all(0 <= x <= N for x in out)
    return out


def buckets(routing: str, N: int, K: int, E: int) -> list[int]:
    return uniform_buckets(N, K, E) if routing == "uniform" else zipf_buckets(N, K, E)


def shard_loads(bucket_sizes: list[int], P_shard: int, policy: str = "lpt") -> list[int]:
    """Routed rows per worker: 'round_robin' (operator r -> r mod P) or 'lpt' (largest bucket to least-loaded worker
    with spare operator slots; balanced operator counts)."""
    E = len(bucket_sizes)
    loads = [0] * P_shard
    if policy == "round_robin":
        for r, n in enumerate(bucket_sizes):
            loads[r % P_shard] += n
        return loads
    slots = [E // P_shard + (1 if i < E % P_shard else 0) for i in range(P_shard)]
    for n in sorted(bucket_sizes, reverse=True):
        i = min((j for j in range(P_shard) if slots[j] > 0), key=lambda j: (loads[j], j))
        loads[i] += n
        slots[i] -= 1
    return loads


# =====================================================================================================================
# 7. Whole-configuration totals.
# =====================================================================================================================
def _as_int(x) -> int:
    x = Fr(x)
    assert x.denominator == 1, x
    return x.numerator


def assign(P: Params, mode: str, sizes: list[int], strategy: str, menu: tuple[str, ...] = PURE, lam: Fr | int = 0):
    """Per-bucket strategy list for a pure strategy name or for "Hy" (argmin over `menu`)."""
    if strategy == "Hy":
        return [dispatch(P, mode, n, menu, lam) for n in sizes]
    return [strategy if n > 0 else None for n in sizes]


def config_costs(P: Params, mode: str, sizes: list[int], strategy: str, menu: tuple[str, ...] = PURE, lam: Fr | int = 0,
                 tile: int | None = None) -> dict:
    """Totals over all buckets of one worker-agnostic evaluation."""
    asg = assign(P, mode, sizes, strategy, menu, lam)
    groups = Counter((st, n) for st, n in zip(asg, sizes) if st)          # identical (strategy, size) pairs
    fl = sum(c * flops_operator(P, st, mode, n) for (st, n), c in groups.items())
    fl_common = flops_common_coeff(P, mode) * sum(sizes)
    by = sum(c * stream_bytes_operator(P, st, mode, n, tile) for (st, n), c in groups.items())
    by_frozen = sum(c * stream_bytes_operator(P, st, mode, n, tile, include_common=False) for (st, n), c in groups.items())
    out = {
        "flops": _as_int(fl),
        "flops_strategy_dependent": _as_int(fl - fl_common),
        "stream_bytes": float(by),
        "stream_bytes_strategy_dependent": float(by_frozen),
        "peak_workspace_bytes": max((workspace_bucket(P, st, mode, n) for (st, n) in groups), default=0),
        "n_materialised_buckets": sum(c for (st, _), c in groups.items() if st in ("M", "MF", "DQ")),
        "n_active_buckets": sum(1 for n in sizes if n > 0),
    }
    if mode == "training":
        out["saved_state_bytes"] = sum(c * saved_state_bucket(P, st, n) for (st, n), c in groups.items())
        out["cotangent_state_bytes"] = sum(c * cotangent_state_bucket(P, st, n) for (st, n), c in groups.items())
        out["wire_cotangent_scalars"] = {
            str(ps): sum(c * wire_cotangent_operator(P, st, ps) for (st, _), c in groups.items()) for ps in P_SHARD_GRID}
    return out


def wire_table(P: Params, N: int, K: int, E: int, mode: str) -> dict:
    out = {}
    for ps in P_SHARD_GRID:
        d = {"activation_naive": _as_int(wire_activation(P, N, K, ps, mode)),
             "activation_dedup_uniform": float(wire_activation_dedup_uniform(P, N, K, E, ps, mode))}
        if mode == "training":
            d["cotangent_thin_all_active"] = E * wire_cotangent_operator(P, "F", ps)
            d["cotangent_dense_all_active"] = E * wire_cotangent_operator(P, "M", ps)
            d["cotangent_common_D"] = E * wire_cotangent_common_operator(P, ps)
        out[str(ps)] = d
    return out


# =====================================================================================================================
# 8. Bucketing (ragged routing realisation).
# =====================================================================================================================
def bucketing_costs(P: Params, N: int, K: int, E: int, method: str) -> dict:
    """Cost of turning (row -> K operators) into per-operator batches and scattering the results back.
    index_ops: integer/compare operations; flops: floating-point operations; temp_bytes: auxiliary memory;
    moved_scalars: activation scalars copied (gather of inputs + accumulate of outputs).

    sort_csr is optimal: every one of the N K incidences must be read and written and every operator needs a boundary
    (Omega(N K + E) index operations; counting sort uses 2 N K + E), N (K - 1) p additions are necessary to sum K
    contributions per output coordinate, and no floating-point multiplication is needed at all.  The one-hot GEMM
    computes the same selection / scatter with 2N FLOPs per moved scalar (N (d + p) / (n_mat M d + p M) times the
    whole operator evaluation) and N K * N one-hot entries, and it turns one non-finite routed row into NaN in every
    output row (0 * inf); mask_gather has the same FLOPs as sort_csr but Theta(N E) index work."""
    NK = N * K
    moved = NK * P.d + NK * P.p
    scatter_adds = NK * P.p                       # each output scalar accumulated once per routed pair
    if method == "sort_csr":                      # counting sort by operator -> CSR (offsets, permutation)
        return {"index_ops": 2 * NK + E, "flops": scatter_adds, "temp_bytes": 4 * NK + 4 * (E + 1) + 4 * E,
                "moved_scalars": moved, "bias_adjoint_flops": NK * P.M * P.n_mat}
    if method == "mask_gather":                   # per operator: scan a boolean N x E membership mask, then gather
        return {"index_ops": N * E + NK, "flops": scatter_adds, "temp_bytes": N * E + 4 * N,
                "moved_scalars": moved, "bias_adjoint_flops": NK * P.M * P.n_mat}
    if method == "onehot_gemm":                   # gather/scatter as GEMMs with one-hot (N_r x N) selection matrices
        return {"index_ops": 0, "flops": 2 * NK * N * P.d + 2 * NK * N * P.p, "temp_bytes": NK * N * P.b_x,
                "moved_scalars": moved, "bias_adjoint_flops": 2 * NK * E * P.M * P.n_mat}
    if method == "dense_all_E_masked":            # evaluate every operator on every row, reduce with an N x E mask
        per_row = P.n_mat * 2 * P.Md + 2 * P.p * P.M
        return {"index_ops": 0, "flops": N * E * per_row + 2 * N * E * P.p, "temp_bytes": N * E * P.p * P.b_x,
                "moved_scalars": N * E * P.p, "bias_adjoint_flops": 2 * N * E * P.M * P.n_mat,
                "wasted_operator_flops": (E - K) * N * per_row}
    raise ValueError(method)


def counting_sort_csr(routes: list[tuple[int, ...]], E: int) -> tuple[list[int], list[int], int]:
    """Stable counting sort of the routed (row, operator) pairs by operator.
    routes[i] = the K operators of row i.  Returns (offsets, rows, index_ops): bucket r is rows[offsets[r]:offsets[r+1]],
    rows ascending inside each bucket; index_ops = 2 N K + E (histogram, prefix sum, placement)."""
    ops = 0
    count = [0] * (E + 1)
    for ops_i in routes:
        for r in ops_i:
            count[r + 1] += 1
            ops += 1
    for r in range(E):
        count[r + 1] += count[r]
        ops += 1
    offsets = list(count)
    cursor = count[:-1]
    rows = [0] * offsets[E]
    for i, ops_i in enumerate(routes):
        for r in ops_i:
            rows[cursor[r]] = i
            cursor[r] += 1
            ops += 1
    return offsets, rows, ops


# =====================================================================================================================
# 9. Hybrid selection under a memory cap (0/1 knapsack with identical item sizes).
# =====================================================================================================================
def materialisation_saving(P: Params, mode: str, n: int, materialised: str = "M", lam: Fr | int = 0) -> Fr:
    """f_r(N_r): objective saved by materialising operator r instead of running it fused (all n_mat matrices)."""
    if n <= 0:
        return Fr(0)
    aF, bF = objective_coeffs(P, "F", mode, lam)
    aM, bM = objective_coeffs(P, materialised, mode, lam)
    return P.n_mat * ((aF + bF * n) - (aM + bM * n))


def knapsack_greedy_equal_size(values, item_bytes: int, budget_bytes: int) -> tuple[list[int], object]:
    """Exact optimum of  max sum_{r in S} v_r  s.t.  |S| * item_bytes <= budget_bytes:
    the (at most) c = floor(budget / item) largest strictly positive values.  O(E log c) with a bounded heap
    (O(E log E) by sorting; O(E) expected with introselect since only the SET of the top c is needed).

    Exchange argument: let G be this set and S any feasible set (|S| <= c).  Dropping non-positive items from S does
    not decrease its value.  While some j is in S but not in G, G must be full (else G holds every positive item,
    including j), so |G| = c >= |S| and some i is in G but not in S, with v_i >= v_j by construction; swapping j for
    i keeps |S| (feasible, identical sizes) and does not decrease the value.  After at most c swaps S is a subset of G,
    and the remaining items of G are positive: value(G) >= value(S)."""
    c = budget_bytes // item_bytes if item_bytes > 0 else len(values)
    cand = [(v, -i) for i, v in enumerate(values) if v > 0]
    top = heapq.nlargest(c, cand)                 # ties broken towards the smaller index
    chosen = sorted(-i for _, i in top)
    return chosen, sum(values[i] for i in chosen)


def knapsack_bruteforce(values, sizes, budget_bytes: int):
    best, best_set = 0, []
    idx = range(len(values))
    for r in range(len(values) + 1):
        for comb in itertools.combinations(idx, r):
            if sum(sizes[i] for i in comb) <= budget_bytes:
                v = sum(values[i] for i in comb)
                if v > best:
                    best, best_set = v, list(comb)
    return best_set, best


def knapsack_dp(values, sizes, budget_bytes: int):
    """Textbook exact 0/1 knapsack DP over capacity in units of gcd(sizes) (used to cross-check the greedy)."""
    unit = 0
    for sz in sizes:
        unit = math.gcd(unit, sz)
    unit = unit or 1
    cap = budget_bytes // unit
    w = [sz // unit for sz in sizes]
    best = [0] * (cap + 1)
    for v, wi in zip(values, w):
        if v <= 0:
            continue
        for c in range(cap, wi - 1, -1):
            cand = best[c - wi] + v
            if cand > best[c]:
                best[c] = cand
    return best[cap]


def hybrid_under_cap(P: Params, mode: str, sizes: list[int], budget_bytes: int, materialised: str = "M",
                     lam: Fr | int = 0) -> dict:
    """Which operators to materialise when at most `budget_bytes` of dense temporaries may be held at once
    (W kept from forward to adjoint, a persistent dequantised cache, or concurrently processed operators)."""
    item = P.n_mat * P.b_w * P.Md
    vals = [materialisation_saving(P, mode, n, materialised, lam) for n in sizes]
    chosen, total = knapsack_greedy_equal_size(vals, item, budget_bytes)
    return {"materialise": chosen, "saving": total, "item_bytes": item, "capacity_items": budget_bytes // item}


# =====================================================================================================================
# 10. Tables.
# =====================================================================================================================
def threshold_table(base: Params = Params()) -> dict:
    out = {}
    for s in S_GRID:
        row = {}
        for remat in (2, 1):
            P = replace(base, s=s, remat=remat)
            key = f"remat={remat}"
            row[key] = {
                "inference_M_vs_F": threshold(P, "inference", "M", "F"),
                "inference_DQ_vs_F": threshold(P, "inference", "DQ", "F"),
                "training_M_vs_F": threshold(P, "training", "M", "F"),
                "training_MF_vs_F": threshold(P, "training", "MF", "F"),
                "training_DQ_vs_F": threshold(P, "training", "DQ", "F"),
                "bytes_inference_M_vs_F": byte_threshold(P, "inference"),
                "bytes_training_M_vs_F": byte_threshold(P, "training"),
            }
            for lam in (1, 4, 16, 64):
                row[key][f"inference_M_vs_F_lambda={lam}"] = threshold(P, "inference", "M", "F", lam)
                row[key][f"inference_DQ_vs_F_lambda={lam}"] = threshold(P, "inference", "DQ", "F", lam)
                row[key][f"training_MF_vs_F_lambda={lam}"] = threshold(P, "training", "MF", "F", lam)
            alt = replace(P, c_scale=2, c_dq=1)          # scale step counted as a MAC; merge add absorbed in the product
            row[key]["alt_convention_c_scale=2_c_dq=1"] = {
                "inference_M_vs_F": threshold(alt, "inference", "M", "F"),
                "training_MF_vs_F": threshold(alt, "training", "MF", "F"),
                "inference_DQ_vs_F": threshold(alt, "inference", "DQ", "F"),
            }
        P = replace(base, s=s)
        row["byte_ratio_M_over_F"] = {
            "inference_single_pass": stream_bytes_matrix(P, "M", "inference", 1) / stream_bytes_matrix(P, "F", "inference", 1),
            "training_single_pass": stream_bytes_matrix(P, "M", "training", 1) / stream_bytes_matrix(P, "F", "training", 1),
            "training_MF_over_F": stream_bytes_matrix(P, "MF", "training", 1) / stream_bytes_matrix(P, "F", "training", 1),
            "frozen_only_single_pass": (P.code_bytes + 2 * P.b_w * P.Md) / P.code_bytes,
            "frozen_only_many_passes_limit": Fr(P.b_w * P.Md) / P.code_bytes,
        }
        row["wire_ratio_dense_over_thin_cotangent"] = Fr(P.Md, P.lr)
        row["flop_overhead_F_over_dense_per_row"] = {
            "inference": flops_matrix_coeffs(P, "F", "inference")[1] / flops_matrix_coeffs(P, "M", "inference")[1],
            "training_vs_MF": flops_matrix_coeffs(P, "F", "training")[1] / flops_matrix_coeffs(P, "MF", "training")[1],
            "training_vs_M": flops_matrix_coeffs(P, "F", "training")[1] / flops_matrix_coeffs(P, "M", "training")[1],
        }
        out[f"s={s}"] = row
    return out


def _jsonable(x):
    if isinstance(x, Fr):
        return x.numerator if x.denominator == 1 else {"frac": f"{x.numerator}/{x.denominator}", "float": float(x)}
    if isinstance(x, float) and math.isinf(x):
        return "inf"
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def build_tables(base: Params = Params()) -> dict:
    rows = []
    for s in S_GRID:
        P = replace(base, s=s)
        for routing in ROUTINGS:
            for N in N_GRID:
                for E in E_GRID:
                    for K in K_GRID:
                        sizes = buckets(routing, N, K, E)
                        srt = sorted(sizes)
                        row = {"s": s, "routing": routing, "N": N, "E": E, "K": K,
                               "bucket_min": srt[0], "bucket_median": srt[len(srt) // 2], "bucket_max": srt[-1]}
                        for mode in MODES:
                            m = {st: config_costs(P, mode, sizes, st) for st in ("M", "F", "Hy")}
                            m["Hy+"] = config_costs(P, mode, sizes, "Hy", menu=EXTENDED)
                            m["wire"] = wire_table(P, N, K, E, mode)
                            row[mode] = m
                        rows.append(row)
    bucketing = []
    for N in N_GRID:
        for (E, K) in ((64, 2), (256, 8)):
            P = base
            op_flops = N * K * (P.n_mat * 2 * P.Md + 2 * P.p * P.M)
            bucketing.append({"N": N, "E": E, "K": K, "operator_forward_flops": op_flops,
                              **{m: bucketing_costs(P, N, K, E, m) for m in ("sort_csr", "mask_gather", "onehot_gemm", "dense_all_E_masked")}})
    return {"params": asdict(base), "assumptions": ASSUMPTIONS, "thresholds": _jsonable(threshold_table(base)),
            "rows": rows, "bucketing": bucketing}


ASSUMPTIONS = [
    "A1 FLOPs: p x q by q x r product = 2pqr; fused contraction = (2 + c_scale/g) FLOPs per weight per routed row (c_scale = 1);"
    " materialising a merged weight = 2Mds + c_dq*Md (c_dq = 2); dequantise-only = Md.",
    "A2 Element-wise O(nM), O(np) work (biases, phi, Hadamard product, routing weights, scatter-add) is strategy independent and omitted;"
    " the dense p x M output map D_r is counted (forward 2npM; training 6npM with trainable D) and included in every total.",
    "A3 Storage: frozen weight 4-bit codes + one 16-bit scale per (row, 16 columns) = 5 bits/weight; materialised weight 2 B/entry;"
    " activations 2 B/entry; cotangent accumulators 4 B/entry; A, B, D 2 B/entry.",
    "A4 Bandwidth = bytes of weight-shaped memory read or written per evaluation, one pass per contraction (single tile);"
    " a dense cotangent is written once and read twice; training re-materialises W for the adjoint (remat = 2).",
    "A5 Operators are processed one at a time per worker: peak workspace = max over buckets of the transient bytes;"
    " training saved state = pre-activations [n,2M] + gathered inputs [n,d] + row index (+ T = X A^T [n,s] per matrix for thin strategies).",
    "A6 Wire: operators partitioned over P_shard workers, routing independent of a row's home worker; an off-shard routed pair ships"
    " d scalars out and p back (twice for training); parameter cotangents of active operators are all-reduced, 2(P_shard-1) x size.",
    "A7 Uniform routing: N_r = N K / E. Zipf routing: N_r = min(N, c / r) (cap: K distinct operators per row), largest-remainder rounding.",
    "A8 Hy = per-bucket argmin of FLOPs over the menu (M, F); Hy+ = argmin over (M, MF, DQ, F); ties resolved towards F.",
]


def _g(x: float, unit: float = 1e9, digits: int = 4) -> str:
    return f"{x / unit:.{digits}g}"


def _thr(x) -> str:
    if x == INF:
        return "inf"
    if x is None:
        return "n/a"
    x = Fr(x)
    return f"{x.numerator}" if x.denominator == 1 else f"{float(x):.1f}"


def render_markdown(T: dict) -> str:
    L = []
    A = L.append
    A("# C2 cost-model tables (generated by verify/c2_cost_model.py -- do not edit)\n")
    A("Status: MODEL-ONLY (exact arithmetic inside the stated counting model).\n")
    A("## Assumptions\n")
    for a in T["assumptions"]:
        A(f"- {a}")
    A("\nParameters: `" + json.dumps(T["params"]) + "`\n")

    A("## T1. Per-bucket thresholds N_r* (materialised strategy strictly cheaper iff N_r > N_r*)\n")
    th = threshold_table(Params(**T["params"]))
    A("| s | remat | inf M vs F | inf DQ vs F | train M vs F | train MF vs F | train DQ vs F | bytes M vs F (inf / train) |")
    A("|---|---|---|---|---|---|---|---|")
    for s in S_GRID:
        for remat in (2, 1):
            r = th[f"s={s}"][f"remat={remat}"]
            A(f"| {s} | {remat} | {_thr(r['inference_M_vs_F'])} | {_thr(r['inference_DQ_vs_F'])} | {_thr(r['training_M_vs_F'])} | "
              f"{_thr(r['training_MF_vs_F'])} | {_thr(r['training_DQ_vs_F'])} | {_thr(r['bytes_inference_M_vs_F'])} / {_thr(r['bytes_training_M_vs_F'])} |")
    A("\nBandwidth-weighted objective J = FLOPs + lambda * bytes (lambda in FLOPs per byte), remat = 2:\n")
    A("| s | lambda | inf M vs F | inf DQ vs F | train MF vs F |")
    A("|---|---|---|---|---|")
    for s in S_GRID:
        r = th[f"s={s}"]["remat=2"]
        A(f"| {s} | 0 | {_thr(r['inference_M_vs_F'])} | {_thr(r['inference_DQ_vs_F'])} | {_thr(r['training_MF_vs_F'])} |")
        for lam in (1, 4, 16, 64):
            A(f"| {s} | {lam} | {_thr(r[f'inference_M_vs_F_lambda={lam}'])} | {_thr(r[f'inference_DQ_vs_F_lambda={lam}'])} | "
              f"{_thr(r[f'training_MF_vs_F_lambda={lam}'])} |")
    A("\nSensitivity to the counting convention (c_scale = 2: scale step counted as a multiply-accumulate; c_dq = 1: merge add"
      " absorbed in the 2Mds product), remat = 2:\n")
    A("| s | inf M vs F | train MF vs F | inf DQ vs F |")
    A("|---|---|---|---|")
    for s in S_GRID:
        r = th[f"s={s}"]["remat=2"]["alt_convention_c_scale=2_c_dq=1"]
        A(f"| {s} | {_thr(r['inference_M_vs_F'])} | {_thr(r['training_MF_vs_F'])} | {_thr(r['inference_DQ_vs_F'])} |")
    A("\n## T2. Per-bucket ratios\n")
    A("| s | bytes M/F inference | bytes M/F training | bytes MF/F training | frozen-only M/F (1 pass .. many passes) | wire dense/thin cotangent | FLOP slope F/M inference | F/MF training | F/M training |")
    A("|---|---|---|---|---|---|---|---|---|")
    for s in S_GRID:
        r = th[f"s={s}"]
        br, fo = r["byte_ratio_M_over_F"], r["flop_overhead_F_over_dense_per_row"]
        A(f"| {s} | {float(br['inference_single_pass']):.3f} | {float(br['training_single_pass']):.3f} | {float(br['training_MF_over_F']):.3f} | "
          f"{float(br['frozen_only_single_pass']):.2f} .. {float(br['frozen_only_many_passes_limit']):.2f} | {float(r['wire_ratio_dense_over_thin_cotangent']):.0f} | "
          f"{float(fo['inference']):.4f} | {float(fo['training_vs_MF']):.4f} | {float(fo['training_vs_M']):.4f} |")

    for mode in MODES:
        for s in S_GRID:
            for routing in ROUTINGS:
                A(f"\n## T3. {mode}, s = {s}, {routing} routing  (d = M = p = 1024)\n")
                hdr = ("| N | E | K | N_r min/med/max | GFLOP M | GFLOP F | GFLOP Hy | Hy/M | F/M | #mat (Hy) | stream GiB M | F | Hy | "
                       "peak wksp MiB M | F | Hy |")
                sep = "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
                if mode == "training":
                    hdr += " saved MiB M | F | cot-state MiB M | F | GFLOP Hy+ |"
                    sep += "---|---|---|---|---|"
                A(hdr)
                A(sep)
                for row in T["rows"]:
                    if row["s"] != s or row["routing"] != routing:
                        continue
                    m = row[mode]
                    line = (f"| {row['N']} | {row['E']} | {row['K']} | {row['bucket_min']}/{row['bucket_median']}/{row['bucket_max']} | "
                            f"{_g(m['M']['flops'])} | {_g(m['F']['flops'])} | {_g(m['Hy']['flops'])} | "
                            f"{m['Hy']['flops'] / m['M']['flops']:.4f} | {m['F']['flops'] / m['M']['flops']:.4f} | "
                            f"{m['Hy']['n_materialised_buckets']}/{m['Hy']['n_active_buckets']} | "
                            f"{_g(m['M']['stream_bytes'], 2**30)} | {_g(m['F']['stream_bytes'], 2**30)} | {_g(m['Hy']['stream_bytes'], 2**30)} | "
                            f"{_g(m['M']['peak_workspace_bytes'], 2**20)} | {_g(m['F']['peak_workspace_bytes'], 2**20)} | {_g(m['Hy']['peak_workspace_bytes'], 2**20)} |")
                    if mode == "training":
                        line += (f" {_g(m['M']['saved_state_bytes'], 2**20)} | {_g(m['F']['saved_state_bytes'], 2**20)} | "
                                 f"{_g(m['M']['cotangent_state_bytes'], 2**20)} | {_g(m['F']['cotangent_state_bytes'], 2**20)} | {_g(m['Hy+']['flops'])} |")
                    A(line)

    A("\n## T4. Inter-shard wire scalars (uniform or Zipf routing; activation wire does not depend on the skew)\n")
    A("Activation wire, forward only (training = 2x), units 1e6 scalars; `dedup` = shard-level aggregation, uniform routing:\n")
    A("| N | K | E | P=2 naive | P=2 dedup | P=4 naive | P=4 dedup | P=8 naive | P=8 dedup |")
    A("|---|---|---|---|---|---|---|---|---|")
    seen = set()
    for row in T["rows"]:
        key = (row["N"], row["K"], row["E"])
        if row["s"] != S_GRID[0] or row["routing"] != "uniform" or key in seen or row["E"] not in (64, 256):
            continue
        seen.add(key)
        w = row["inference"]["wire"]
        A(f"| {row['N']} | {row['K']} | {row['E']} | " + " | ".join(
            f"{_g(w[str(ps)]['activation_naive'], 1e6)} | {_g(w[str(ps)]['activation_dedup_uniform'], 1e6)}" for ps in P_SHARD_GRID) + " |")
    A("\nParameter-cotangent all-reduce per training step (all E operators active), units 1e6 scalars:\n")
    A("| s | E | P | thin (F, MF, DQ, Hy) | dense (M) | dense/thin | common D map |")
    A("|---|---|---|---|---|---|---|")
    for s in S_GRID:
        P = replace(Params(**T["params"]), s=s)
        for E in E_GRID:
            for ps in P_SHARD_GRID:
                thin, dense = E * wire_cotangent_operator(P, "F", ps), E * wire_cotangent_operator(P, "M", ps)
                A(f"| {s} | {E} | {ps} | {_g(thin, 1e6)} | {_g(dense, 1e6)} | {dense / thin:.0f} | {_g(E * wire_cotangent_common_operator(P, ps), 1e6)} |")

    A("\n## T5. Zero-regression guard at N = 1024 (FLOPs relative to the materialised baseline M)\n")
    A("| s | routing | E | K | mode | Hy/M | F/M | pure F regresses? | Hy+/M |")
    A("|---|---|---|---|---|---|---|---|---|")
    for row in T["rows"]:
        if row["N"] != 1024:
            continue
        for mode in MODES:
            m = row[mode]
            hy, f, hp = (m[k]["flops"] / m["M"]["flops"] for k in ("Hy", "F", "Hy+"))
            A(f"| {row['s']} | {row['routing']} | {row['E']} | {row['K']} | {mode} | {hy:.4f} | {f:.4f} | {'YES' if f > 1 else 'no'} | {hp:.4f} |")

    A("\n## T6. Bucketing: realising the ragged routing (forward; operator work shown for scale)\n")
    A("| N | E | K | operator GFLOP | sort_csr idx ops | mask_gather idx ops | sort/mask GFLOP (scatter adds) | one-hot GEMM GFLOP | one-hot / operator | one-hot temp GiB | CSR temp MiB | all-E masked / operator |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for b in T["bucketing"]:
        A(f"| {b['N']} | {b['E']} | {b['K']} | {_g(b['operator_forward_flops'])} | {b['sort_csr']['index_ops']} | {b['mask_gather']['index_ops']} | "
          f"{_g(b['sort_csr']['flops'])} | {_g(b['onehot_gemm']['flops'])} | {b['onehot_gemm']['flops'] / b['operator_forward_flops']:.2f} | "
          f"{_g(b['onehot_gemm']['temp_bytes'], 2**30)} | {_g(b['sort_csr']['temp_bytes'], 2**20)} | {b['dense_all_E_masked']['flops'] / b['operator_forward_flops']:.1f} |")
    return "\n".join(L) + "\n"


def write_tables(out_dir: str | None = None) -> dict:
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks", "c2_fused")
    T = build_tables()
    with open(os.path.join(out_dir, "tables.json"), "w") as f:
        json.dump(T, f, indent=1)
    with open(os.path.join(out_dir, "tables.md"), "w") as f:
        f.write(render_markdown(T))
    return T


if __name__ == "__main__":
    T = write_tables()
    print(f"wrote tables.json / tables.md: {len(T['rows'])} configurations")
    for s in S_GRID:
        r = T["thresholds"][f"s={s}"]["remat=2"]
        print(f"s={s}: N_r* inference M-vs-F = {r['inference_M_vs_F']}, training M-vs-F = {r['training_M_vs_F']}, "
              f"training MF-vs-F = {r['training_MF_vs_F']}")
