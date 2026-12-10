"""
C2 -- sparse K-routed bank of gated bilinear operators with frozen block-scaled 4-bit weights
      plus thin trainable low-rank perturbations: reference and fused implementations (NumPy only).

Model (names follow DERIVATION.md)
----------------------------------
    y_i = sum_{t : row(t) = i}  w_t * D_r ( phi(G_r x_i + g_r) (.) (U_r x_i + u_r) ),   r = op(t)
    G_r = Ghat_r + alpha * BG_r AG_r ,   U_r = Uhat_r + alpha * BU_r AU_r
    What[j, 16 b + l] = Sc[j, b] * C[j, 16 b + l]      (frozen; layout of quantize_fp4_e2m1_block)

Routing is COO: entry t = (row[t], op[t], w[t]).  It may be ragged (different K per row), may contain
w = 0, repeated (row, op) pairs and empty buckets.  Bucket r = { t : op[t] = r }.

Public API
----------
    QBlock, quantize_rows, stack_q                    frozen block-scaled code matrices
    qmul_after(X, Q)      Z    = X    What^T          "accumulate, then scale"   (forward kernel)
    qmul_before(Zb, Q)    Xbar = Zbar What            "scale, then accumulate"   (its exact adjoint)
    qmul_regdequant(X, Q) / qmul_regdequant_T(Zb, Q)  same maps, weights-outer loop order (register dequant)
    qlr_strip_forward / qlr_strip_adjoint             register-level MERGED strips  Sc*C + alpha*B*A
    Bank, Routing, make_bank, make_routing_topk
    forward_ref / adjoint_ref                          dense, row-looped oracle (materialises everything)
    forward_fused / adjoint_fused                      bucketed, never forms a dense M x d object (strategy 'F')
        strategy in {'F', 'Fr', 'R', 'MF', 'M', 'Hy'} or callable N_r -> name,
        save in {'full', 'lean', 'none'},  packed in {False, True}
    jvp_complex_step                                   derivative-free exact JVP of forward_ref
    Flops, Audit                                       instrumentation (2pqr convention / shape audit)
    flops_bucket, crossover, crossover_inference, crossover_train, crossover_train_dense_cotangent,
    hybrid_total                                       closed-form FLOP model

All array code is dtype-generic: float64, complex128 (complex-step), and dtype=object holding mpmath
mpf/mpc numbers or SymPy expressions (Bank.phi may then be a pair of scalar callables (phi, dphi)).
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, replace

import numpy as np

__all__ = [
    "QBlock", "quantize_rows", "stack_q", "qmul_after", "qmul_before", "qmul_regdequant",
    "Bank", "Routing", "make_bank", "make_routing_topk", "phi_and_dphi",
    "forward_ref", "adjoint_ref", "forward_fused", "adjoint_fused", "jvp_complex_step",
    "qmul_regdequant_T", "qlr_strip_forward", "qlr_strip_adjoint",
    "Flops", "Audit", "flops_bucket", "crossover", "crossover_inference", "crossover_train",
    "crossover_train_dense_cotangent", "hybrid_total", "PARAM_KEYS", "FUSED", "DENSE",
]

PARAM_KEYS = ("AG", "BG", "AU", "BU", "g", "u", "D", "alpha")


def _load_quantizer():
    try:
        from float_formats import quantize_fp4_e2m1_block  # type: ignore
        return quantize_fp4_e2m1_block
    except Exception:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    cur = here
    for _ in range(8):
        cand = os.path.join(cur, "verify", "float_formats.py")
        if os.path.exists(cand):
            sys.path.insert(0, os.path.join(cur, "verify"))
            from float_formats import quantize_fp4_e2m1_block  # type: ignore
            return quantize_fp4_e2m1_block
        if os.path.exists(os.path.join(cur, "float_formats.py")):
            sys.path.insert(0, cur)
            from float_formats import quantize_fp4_e2m1_block  # type: ignore
            return quantize_fp4_e2m1_block
        cur = os.path.dirname(cur)
    raise ImportError("verify/float_formats.py not found")


# ----------------------------------------------------------------------------- small dtype helpers
def _rtype(*arrs):
    dts = [np.asarray(a).dtype for a in arrs]
    if any(dt == object for dt in dts):
        return np.dtype(object)
    return np.result_type(*dts)


def _zeros(shape, *like):
    return np.zeros(shape, dtype=_rtype(*like))


def _mp_ufunc(name):
    import mpmath
    return np.frompyfunc(getattr(mpmath, name), 1, 1)


def _sigmoid(v):
    v = np.asarray(v)
    if v.dtype == object:
        return 1 / (1 + _mp_ufunc("exp")(-v))
    sgn = np.where(v.real >= 0, 1.0, -1.0)
    e = np.exp(-sgn * v)                      # |e| <= 1, never overflows
    return np.where(v.real >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def _tanh(v):
    v = np.asarray(v)
    if v.dtype == object:
        return _mp_ufunc("tanh")(v)
    return np.tanh(v)


def phi_and_dphi(z, bank):
    """Return (phi(z), phi'(z)) elementwise.

    silu    : phi = z*sigma(beta z),      phi' = sigma(beta z) * (1 + beta z (1 - sigma(beta z)))
    softcap : phi = tau*tanh(z/tau),      phi' = 1 - tanh(z/tau)^2
    callable pair (f, df): generic scalar functions (SymPy verification).
    """
    kind = bank.phi
    if isinstance(kind, tuple):
        f, df = kind
        z = np.asarray(z, dtype=object)
        return np.frompyfunc(f, 1, 1)(z), np.frompyfunc(df, 1, 1)(z)
    if kind == "silu":
        sg = _sigmoid(bank.beta * z)
        return z * sg, sg * (1 + bank.beta * z * (1 - sg))
    if kind == "softcap":
        t = _tanh(z / bank.tau)
        return bank.tau * t, 1 - t * t
    raise ValueError(kind)


def _scatter_add(dst, idx, vals):
    """dst[idx] += vals with ACCUMULATION over repeated indices (a buffered `dst[idx] += vals` silently
    drops repeats, which is wrong as soon as a row lists the same operator twice; DERIVATION.md Prop. 8.4)."""
    np.add.at(dst, idx, vals)


# ----------------------------------------------------------------------------- instrumentation
class Flops(dict):
    """FLOP ledger.  A p x q by q x r product counts 2pqr; an isolated multiply or add counts 1.
    Not counted (identical for all strategies, or O(N_r s + M s + s d)): bias adds, gates, gather/scatter,
    routing weights, alpha scalings.

    keys: 'q'      fused code contractions (2 n M d  +  n M nb scale multiplies)
          'lr'     thin low-rank products (T, T B^T, P, P A, Abar, Bbar)
          'W'      formation of dense W = dequant + alpha B A      (strategies M / MF only)
          'dense'  dense n x M x d products with W, and Wbar       (strategies M / MF only)
          'wbar'   contraction of the dense cotangent with A, B     (strategy M only)
          'D'      output-map products (H D^T, ybar D, Dbar)        (identical for all strategies)
    """

    def add(self, key, n):
        self[key] = self.get(key, 0) + int(n)

    def mm(self, key, p, q, r):
        self.add(key, 2 * int(p) * int(q) * int(r))

    def contraction(self):
        return sum(v for k, v in self.items() if k != "D")


class Audit(list):
    """Shape audit: every named intermediate created by the fused path with its symbolic shape."""

    def note(self, name, arr, sym):
        self.append((name, tuple(np.shape(arr)), tuple(sym)))


def _mm(a, b, fl=None, key="lr"):
    if fl is not None:
        fl.mm(key, a.shape[0], a.shape[1], b.shape[1])
    return a @ b


# ----------------------------------------------------------------------------- frozen block-scaled codes
@dataclass(frozen=True)
class QBlock:
    """Frozen block-scaled code matrix, blocks of `block` consecutive INPUT columns (layout L1).

    What[j, k] = scales[j, b(k)] * codes[j, k],   b(k) = k // block.
    The last block may be ragged (d % block != 0): this is exactly zero-padding the columns
    (DERIVATION.md Prop. 5.6).
    """
    codes: np.ndarray    # (M, d)  entries on the 4-bit grid {0, +-.5, +-1, +-1.5, +-2, +-3, +-4, +-6}
    scales: np.ndarray   # (M, nb)
    block: int = 16

    @property
    def M(self):
        return self.codes.shape[0]

    @property
    def d(self):
        return self.codes.shape[1]

    @property
    def nb(self):
        return self.scales.shape[1]

    def cols(self, b):
        return slice(b * self.block, min((b + 1) * self.block, self.d))

    def dense(self):
        """REFERENCE ONLY: the dequantised dense M x d matrix (the object the fused path never forms)."""
        rep = np.repeat(self.scales, self.block, axis=1)[:, : self.d]
        return self.codes * rep

    def astype(self, conv):
        f = np.frompyfunc(conv, 1, 1)
        return QBlock(f(self.codes).astype(object), f(self.scales).astype(object), self.block)


def quantize_rows(W0, block=16):
    """QBlock of an (M, d) matrix via verify/float_formats.quantize_fp4_e2m1_block (blocks along last axis).

    If d % block != 0 the matrix is zero-padded on the right before quantisation; the pad codes are
    exactly 0 and are dropped (zero padding never changes a block's max-abs, hence never its scale).
    """
    quant = _load_quantizer()
    W0 = np.asarray(W0, dtype=np.float64)
    M, d = W0.shape
    nb = -(-d // block)
    pad = nb * block - d
    Wp = np.concatenate([W0, np.zeros((M, pad))], axis=1) if pad else W0
    q, sc = quant(Wp, block_size=block)
    q = np.asarray(q, dtype=np.float64)
    sc = np.asarray(sc, dtype=np.float64).reshape(M, nb)
    if pad:
        assert not np.any(q[:, d:]), "pad codes must be exactly zero"
    return QBlock(np.ascontiguousarray(q[:, :d]), sc, block)


def stack_q(*qs):
    """Row-stack QBlocks sharing (d, block): [G; U] as one 2M x d operator (codes and scales stack)."""
    assert len({(q.d, q.block) for q in qs}) == 1
    return QBlock(np.concatenate([q.codes for q in qs], 0), np.concatenate([q.scales for q in qs], 0), qs[0].block)


def qmul_after(X, Q, fl=None):
    """Z = X What^T by 'accumulate, then scale':  Z[:, j] = sum_b Sc[j, b] * (X[:, B_b] @ C[j, B_b]).

    Exact operation count per (i, j): d + nb multiplies and d - 1 additions  (dense: d and d - 1).
    """
    n = X.shape[0]
    Z = _zeros((n, Q.M), X, Q.codes, Q.scales)
    for b in range(Q.nb):
        sl = Q.cols(b)
        Z = Z + (X[:, sl] @ Q.codes[:, sl].T) * Q.scales[:, b]
    if fl is not None:
        fl.add("q", 2 * n * Q.M * Q.d + n * Q.M * Q.nb)
    return Z


def qmul_before(Zb, Q, fl=None):
    """Xbar = Zbar What by 'scale, then accumulate':  Xbar[:, B_b] = (Zbar * Sc[:, b]^T) @ C[:, B_b].

    This is the exact adjoint (transpose) contraction of qmul_after, and at the same time the FORWARD
    kernel of the dual layout L2 (blocks along the output axis)."""
    n = Zb.shape[0]
    Xb = _zeros((n, Q.d), Zb, Q.codes, Q.scales)
    for b in range(Q.nb):
        sl = Q.cols(b)
        Xb[:, sl] = (Zb * Q.scales[:, b]) @ Q.codes[:, sl]
    if fl is not None:
        fl.add("q", 2 * n * Q.M * Q.d + n * Q.M * Q.nb)
    return Xb


def qmul_regdequant(X, Q, fl=None):
    """Z = X What^T with the weights-outer loop order: dequantise one (row j, block b) strip of at most
    `block` weights 'in registers', then sweep it over all rows of X.  No dense matrix is stored; the
    dequantisation costs M*d multiplies per call independent of n (cheaper than qmul_after iff n > block)."""
    n = X.shape[0]
    Z = _zeros((n, Q.M), X, Q.codes, Q.scales)
    for b in range(Q.nb):
        sl = Q.cols(b)
        Xb = X[:, sl]
        for j in range(Q.M):
            strip = Q.scales[j, b] * Q.codes[j, sl]       # <= block numbers ("register")
            Z[:, j] = Z[:, j] + Xb @ strip
    if fl is not None:
        fl.add("q", 2 * n * Q.M * Q.d + Q.M * Q.d)
    return Z


def qmul_regdequant_T(Zb, Q, fl=None):
    """Xbar = Zbar What, weights-outer loop order (exact adjoint of qmul_regdequant; M*d dequant multiplies)."""
    n = Zb.shape[0]
    Xb = _zeros((n, Q.d), Zb, Q.codes, Q.scales)
    for b in range(Q.nb):
        sl = Q.cols(b)
        for j in range(Q.M):
            strip = Q.scales[j, b] * Q.codes[j, sl]
            Xb[:, sl] = Xb[:, sl] + np.multiply.outer(Zb[:, j], strip)
    if fl is not None:
        fl.add("q", 2 * n * Q.M * Q.d + Q.M * Q.d)
    return Xb


def _strip_cost(fl, n, Q, s):
    if fl is not None:
        fl.add("dense", 2 * n * Q.M * Q.d)
        fl.add("W", 2 * Q.M * Q.d * s + Q.M * Q.d)          # strip: dequant multiplies + accumulate aB[j] @ A[:, B_b]


def qlr_strip_forward(X, Q, B, A, alpha, fl=None):
    """Z = X (What + alpha B A)^T with register-level MERGED strips (strategy 'R'):
    for each (row j, block b) form  strip = Sc[j,b] C[j,B_b] + alpha B[j,:] A[:,B_b]  (<= block numbers),
    then sweep it over the rows of X.  Dense FLOP rate 2 n M d, no M x d object in memory; the strips cost
    2 M d s + M d per call (dequantisation multiplies + accumulate-into product)."""
    n = X.shape[0]
    Z = _zeros((n, Q.M), X, Q.codes, Q.scales, A, B, alpha)
    aB = alpha * B
    for b in range(Q.nb):
        sl = Q.cols(b)
        Xb, Ab = X[:, sl], A[:, sl]
        for j in range(Q.M):
            strip = Q.scales[j, b] * Q.codes[j, sl] + aB[j] @ Ab
            Z[:, j] = Z[:, j] + Xb @ strip
    _strip_cost(fl, n, Q, A.shape[0])
    return Z


def qlr_strip_adjoint(Zb, Q, B, A, alpha, fl=None):
    """Xbar = Zbar (What + alpha B A) with register-level merged strips (exact adjoint of qlr_strip_forward)."""
    n = Zb.shape[0]
    Xb = _zeros((n, Q.d), Zb, Q.codes, Q.scales, A, B, alpha)
    aB = alpha * B
    for b in range(Q.nb):
        sl = Q.cols(b)
        Ab = A[:, sl]
        for j in range(Q.M):
            strip = Q.scales[j, b] * Q.codes[j, sl] + aB[j] @ Ab
            Xb[:, sl] = Xb[:, sl] + np.multiply.outer(Zb[:, j], strip)
    _strip_cost(fl, n, Q, A.shape[0])
    return Xb


# ----------------------------------------------------------------------------- bank / routing containers
@dataclass
class Bank:
    Gq: list
    Uq: list
    phi: object = "silu"         # 'silu' | 'softcap' | (f, df) scalar callables
    beta: object = 1.0
    tau: object = 1.5
    shared_A: bool = False       # AG_r == AU_r (params then has no 'AU')
    GUq: list = field(default_factory=list)

    def __post_init__(self):
        if not self.GUq:
            self.GUq = [stack_q(a, b) for a, b in zip(self.Gq, self.Uq)]

    @property
    def E(self):
        return len(self.Gq)

    @property
    def M(self):
        return self.Gq[0].M

    @property
    def d(self):
        return self.Gq[0].d


@dataclass
class Routing:
    rows: np.ndarray   # (nnz,) int
    ops: np.ndarray    # (nnz,) int
    w: np.ndarray      # (nnz,)
    N: int
    E: int

    @classmethod
    def from_topk(cls, idx, w, E):
        idx = np.asarray(idx)
        N, K = idx.shape
        rows = np.repeat(np.arange(N), K)
        return cls(rows, idx.reshape(-1).copy(), np.asarray(w).reshape(-1).copy(), N, E)

    def with_w(self, w):
        return replace(self, w=w)

    def buckets(self):
        """List over r of the COO positions t with op[t] = r (stable; no one-hot matrix is ever built)."""
        order = np.argsort(self.ops, kind="stable")
        bounds = np.searchsorted(self.ops[order], np.arange(self.E + 1))
        return [order[bounds[r]: bounds[r + 1]] for r in range(self.E)]

    def bucket_sizes(self):
        return np.bincount(self.ops, minlength=self.E)

    def coalesce(self):
        """Merge repeated (row, op) pairs by summing their weights.  Returns (routing, inverse map)."""
        key = self.rows.astype(np.int64) * self.E + self.ops
        uniq, inv = np.unique(key, return_inverse=True)
        w = _zeros((len(uniq),), self.w)
        np.add.at(w, inv, self.w)
        return Routing((uniq // self.E).astype(int), (uniq % self.E).astype(int), w, self.N, self.E), inv


def make_bank(rng, E, d, M, p, s, phi="silu", beta=1.0, tau=1.5, shared_A=False, block=16, alpha=0.5):
    """Random bank: frozen codes/scales from quantize_fp4_e2m1_block, random trainables."""
    Gq = [quantize_rows(rng.standard_normal((M, d)) / np.sqrt(d), block) for _ in range(E)]
    Uq = [quantize_rows(rng.standard_normal((M, d)) / np.sqrt(d), block) for _ in range(E)]
    bank = Bank(Gq, Uq, phi=phi, beta=beta, tau=tau, shared_A=shared_A)
    params = {
        "AG": rng.standard_normal((E, s, d)) / np.sqrt(d),
        "BG": rng.standard_normal((E, M, s)),
        "BU": rng.standard_normal((E, M, s)),
        "g": 0.3 * rng.standard_normal((E, M)),
        "u": 0.3 * rng.standard_normal((E, M)),
        "D": rng.standard_normal((E, p, M)) / np.sqrt(M),
        "alpha": np.float64(alpha),
    }
    if not shared_A:
        params["AU"] = rng.standard_normal((E, s, d)) / np.sqrt(d)
    return bank, params


def make_routing_topk(rng, N, E, K, allow_repeat=False):
    """Random K-of-E routing (distinct operators per row unless allow_repeat) with random weights."""
    if allow_repeat:
        idx = rng.integers(0, E, size=(N, K))
    else:
        idx = np.stack([rng.permutation(E)[:K] for _ in range(N)])
    w = rng.standard_normal((N, K))
    return Routing.from_topk(idx, w, E)


def _AU(bank, params):
    return params["AG"] if bank.shared_A else params["AU"]


def _shape_p(params):
    return params["D"].shape[1]


# ----------------------------------------------------------------------------- dense reference (oracle)
def _dense_ops(bank, params):
    """REFERENCE ONLY: materialise every dequantised + merged dense operator G_r, U_r (M x d each)."""
    al = params["alpha"]
    AU = _AU(bank, params)
    G = [bank.Gq[r].dense() + al * (params["BG"][r] @ params["AG"][r]) for r in range(bank.E)]
    U = [bank.Uq[r].dense() + al * (params["BU"][r] @ AU[r]) for r in range(bank.E)]
    return G, U


def forward_ref(bank, params, x, routing):
    """Oracle forward: dense operators, plain loop over routing entries (rows)."""
    G, U = _dense_ops(bank, params)
    g, u, D = params["g"], params["u"], params["D"]
    y = _zeros((routing.N, _shape_p(params)), x, routing.w, *[params[k] for k in params])
    for t in range(len(routing.rows)):
        i, r, wt = routing.rows[t], routing.ops[t], routing.w[t]
        zg = G[r] @ x[i] + g[r]
        zu = U[r] @ x[i] + u[r]
        f, _ = phi_and_dphi(zg, bank)
        y[i] = y[i] + wt * (D[r] @ (f * zu))
    return y


def adjoint_ref(bank, params, x, routing, ybar):
    """Oracle reverse mode: dense operators, dense M x d weight cotangents, loop over routing entries."""
    G, U = _dense_ops(bank, params)
    g, u, D, al = params["g"], params["u"], params["D"], params["alpha"]
    AU = _AU(bank, params)
    E, M, d = bank.E, bank.M, bank.d
    like = [x, routing.w, ybar] + [params[k] for k in params]
    Gbar = [_zeros((M, d), *like) for _ in range(E)]
    Ubar = [_zeros((M, d), *like) for _ in range(E)]
    out = {
        "x": _zeros(x.shape, *like), "w": _zeros(routing.w.shape, *like),
        "g": _zeros(g.shape, *like), "u": _zeros(u.shape, *like), "D": _zeros(D.shape, *like),
        "AG": _zeros(params["AG"].shape, *like), "BG": _zeros(params["BG"].shape, *like),
        "BU": _zeros(params["BU"].shape, *like), "alpha": 0,
    }
    if not bank.shared_A:
        out["AU"] = _zeros(params["AU"].shape, *like)
    for t in range(len(routing.rows)):
        i, r, wt = routing.rows[t], routing.ops[t], routing.w[t]
        xi = x[i]
        zg = G[r] @ xi + g[r]
        zu = U[r] @ xi + u[r]
        f, df = phi_and_dphi(zg, bank)
        h = f * zu
        out["w"][t] = np.sum(ybar[i] * (D[r] @ h))
        yb = wt * ybar[i]
        out["D"][r] = out["D"][r] + np.outer(yb, h)
        hb = D[r].T @ yb
        zgb = hb * df * zu
        zub = hb * f
        out["g"][r] = out["g"][r] + zgb
        out["u"][r] = out["u"][r] + zub
        Gbar[r] = Gbar[r] + np.outer(zgb, xi)
        Ubar[r] = Ubar[r] + np.outer(zub, xi)
        out["x"][i] = out["x"][i] + G[r].T @ zgb + U[r].T @ zub
    for r in range(E):
        BG, BU, AG, AUr = params["BG"][r], params["BU"][r], params["AG"][r], AU[r]
        out["BG"][r] = al * (Gbar[r] @ AG.T)
        out["BU"][r] = al * (Ubar[r] @ AUr.T)
        aG = al * (BG.T @ Gbar[r])
        aU = al * (BU.T @ Ubar[r])
        if bank.shared_A:
            out["AG"][r] = aG + aU
        else:
            out["AG"][r] = aG
            out["AU"][r] = aU
        out["alpha"] = out["alpha"] + np.sum(Gbar[r] * (BG @ AG)) + np.sum(Ubar[r] * (BU @ AUr))
    return out


def jvp_complex_step(bank, params, x, routing, dparams=None, dx=None, dw=None, h=1e-30):
    """Exact (to rounding) directional derivative of forward_ref via complex-step differentiation.
    No hand-written derivative code is involved: this is an independent oracle for the JVP."""
    dparams = dparams or {}
    pc = {}
    for k, v in params.items():
        v = np.asarray(v).astype(np.complex128)
        if k in dparams:
            v = v + 1j * h * np.asarray(dparams[k])
        pc[k] = v
    xc = x.astype(np.complex128) + (1j * h * dx if dx is not None else 0)
    wc = routing.w.astype(np.complex128) + (1j * h * dw if dw is not None else 0)
    return forward_ref(bank, pc, xc, routing.with_w(wc)).imag / h


# ----------------------------------------------------------------------------- fused bucketed path
FUSED = ("F", "Fr", "R")          # strategies that never hold a dense M x d object
DENSE = ("MF", "M")               # strategies that materialise W (and, for 'M', the M x d cotangent)


def _thin_T(bank, params, r, Xr, packed, fl, au):
    """T = X_r A^T  (N_r x s per factor; one product if the right factor is shared)."""
    AG = params["AG"][r]
    s = AG.shape[0]
    if bank.shared_A:
        TG = _mm(Xr, AG.T, fl)
        TU = TG
        if au is not None:
            au.note("T", TG, ("N_r", "s"))
    elif packed:
        As = np.concatenate([AG, params["AU"][r]], axis=0)         # (2s, d) stacked right factor
        T = _mm(Xr, As.T, fl)                                       # one pass over X_r
        TG, TU = T[:, :s], T[:, s:]
        if au is not None:
            au.note("T", T, ("N_r", "2s"))
    else:
        TG = _mm(Xr, AG.T, fl)
        TU = _mm(Xr, params["AU"][r].T, fl)
        if au is not None:
            au.note("T_G", TG, ("N_r", "s"))
            au.note("T_U", TU, ("N_r", "s"))
    return TG, TU


def _Z_fused(bank, params, r, Xr, packed, fl, au, st="F"):
    """(ZG, ZU, TG, TU) for one bucket, never forming a dense M x d object.

    st 'F' : accumulate-then-scale code kernel + thin low-rank path
       'Fr': register-dequantisation code kernel (weights-outer) + thin low-rank path
       'R' : register-level merged strips (no T needed in the forward sweep)."""
    al = params["alpha"]
    M = bank.M
    BG, BU = params["BG"][r], params["BU"][r]
    if st == "R":
        ZG = qlr_strip_forward(Xr, bank.Gq[r], BG, params["AG"][r], al, fl) + params["g"][r]
        ZU = qlr_strip_forward(Xr, bank.Uq[r], BU, _AU(bank, params)[r], al, fl) + params["u"][r]
        TG = TU = None
    else:
        kern = qmul_after if st == "F" else qmul_regdequant
        TG, TU = _thin_T(bank, params, r, Xr, packed, fl, au)
        if packed:
            Zq = kern(Xr, bank.GUq[r], fl)                           # N_r x 2M, one pass over X_r
            if au is not None:
                au.note("Zq", Zq, ("N_r", "2M"))
            ZG = Zq[:, :M] + _mm(al * TG, BG.T, fl) + params["g"][r]
            ZU = Zq[:, M:] + _mm(al * TU, BU.T, fl) + params["u"][r]
        else:
            ZG = kern(Xr, bank.Gq[r], fl) + _mm(al * TG, BG.T, fl) + params["g"][r]
            ZU = kern(Xr, bank.Uq[r], fl) + _mm(al * TU, BU.T, fl) + params["u"][r]
    if au is not None:
        au.note("ZG", ZG, ("N_r", "M"))
        au.note("ZU", ZU, ("N_r", "M"))
    return ZG, ZU, TG, TU


def _W_dense(bank, params, r, fl):
    """Strategies M / MF only: materialise W = dequant(What) + alpha * B A for G and U (dense M x d)."""
    al = params["alpha"]
    AG, AUr = params["AG"][r], _AU(bank, params)[r]
    BG, BU = params["BG"][r], params["BU"][r]
    M, d, s = bank.M, bank.d, AG.shape[0]
    WG = bank.Gq[r].dense() + _mm(al * BG, AG, fl, "W")   # = GEMM accumulating into the dequantised matrix
    WU = bank.Uq[r].dense() + _mm(al * BU, AUr, fl, "W")
    if fl is not None:
        fl.add("W", 2 * M * d)                            # dequantisation multiplies Sc * C (both matrices)
    return WG, WU


def _pick(strategy, n, hy_threshold):
    """Per-bucket strategy: a name, a callable n -> name, or 'Hy' (= 'MF' if n > hy_threshold else 'F')."""
    if callable(strategy):
        return strategy(n)
    if strategy == "Hy":
        return "MF" if n > hy_threshold else "F"
    return strategy


def forward_fused(bank, params, x, routing, save="full", packed=False, strategy="F",
                  hy_threshold=None, skip_empty=False, flops=None, audit=None):
    """Bucketed forward.  Returns (y, cache).

    strategy (name, or callable N_r -> name, chosen per bucket):
        'F'  : fused accumulate-then-scale kernels + thin low-rank path           -- the C2 path
        'Fr' : as 'F' with the register-dequantisation (weights-outer) code kernel
        'R'  : register-level merged strips  Sc*C + alpha*B*A  (no dense object in memory)
        'MF' : dense merged W in memory for the two big contractions, thin cotangents
        'M'  : dense merged W and dense M x d cotangent in the reverse sweep
        'Hy' : 'MF' if N_r > hy_threshold else 'F'
    save 'full': keep ZG, ZU, T_G, T_U per bucket;  'lean': ZG, ZU;  'none': nothing (recompute).
    skip_empty=False runs empty buckets through the algebra (0-row arrays) to exercise the identities.
    """
    fl, au = flops, audit
    D = params["D"]
    y = _zeros((routing.N, _shape_p(params)), x, routing.w, *[params[k] for k in params])
    cache = {"save": save, "b": {}, "W": {}, "strategy": strategy, "hy_threshold": hy_threshold}
    for r, tr in enumerate(routing.buckets()):
        n = len(tr)
        st = _pick(strategy, n, hy_threshold)
        if n == 0 and (skip_empty or st != "F"):
            continue
        I, wr = routing.rows[tr], routing.w[tr]
        Xr = x[I]                                                    # gather, N_r x d
        fused = st in FUSED
        if fused:
            if au is not None:
                au.note("X_r", Xr, ("N_r", "d"))
            ZG, ZU, TG, TU = _Z_fused(bank, params, r, Xr, packed, fl, au, st)
        else:
            WG, WU = _W_dense(bank, params, r, fl)
            cache["W"][r] = (WG, WU)
            ZG = _mm(Xr, WG.T, fl, "dense") + params["g"][r]
            ZU = _mm(Xr, WU.T, fl, "dense") + params["u"][r]
            TG = TU = None
        F_, _ = phi_and_dphi(ZG, bank)
        H = F_ * ZU
        Yr = _mm(H, D[r].T, fl, "D")
        if au is not None and fused:
            au.note("H", H, ("N_r", "M"))
            au.note("Y_r", Yr, ("N_r", "p"))
        _scatter_add(y, I, wr[:, None] * Yr)                            # accumulating scatter (repeats safe)
        if save == "full":
            cache["b"][r] = {"ZG": ZG, "ZU": ZU, "T": (TG, TU) if TG is not None else None}
        elif save == "lean":
            cache["b"][r] = {"ZG": ZG, "ZU": ZU, "T": None}
    return y, cache


def adjoint_fused(bank, params, x, routing, ybar, cache=None, packed=False, strategy=None,
                  hy_threshold=None, skip_empty=False, flops=None, audit=None):
    """Bucketed reverse mode.  Returns dict of cotangents for x, w, AG, BG, (AU), BU, g, u, D, alpha.

    The fused strategies ('F', 'Fr', 'R') form only objects of shapes (N_r, .), (s, d), (M, s), (p, M)
    -- never M x d.  `cache` is the second return value of forward_fused (or None: recompute everything)."""
    fl, au = flops, audit
    cache = cache or {"save": "none", "b": {}, "W": {}, "strategy": strategy or "F", "hy_threshold": hy_threshold}
    strategy = strategy or cache["strategy"]
    if hy_threshold is None:
        hy_threshold = cache.get("hy_threshold")
    D, al = params["D"], params["alpha"]
    like = [x, routing.w, ybar] + [params[k] for k in params]
    out = {
        "x": _zeros(x.shape, *like), "w": _zeros(routing.w.shape, *like),
        "g": _zeros(params["g"].shape, *like), "u": _zeros(params["u"].shape, *like),
        "D": _zeros(D.shape, *like),
        "AG": _zeros(params["AG"].shape, *like), "BG": _zeros(params["BG"].shape, *like),
        "BU": _zeros(params["BU"].shape, *like), "alpha": 0,
    }
    if not bank.shared_A:
        out["AU"] = _zeros(params["AU"].shape, *like)
    for r, tr in enumerate(routing.buckets()):
        n = len(tr)
        st = _pick(strategy, n, hy_threshold)
        if n == 0 and (skip_empty or st != "F"):
            continue
        I, wr = routing.rows[tr], routing.w[tr]
        fused = st in FUSED
        Xr = x[I]
        AG, AUr = params["AG"][r], _AU(bank, params)[r]
        BG, BU = params["BG"][r], params["BU"][r]
        s = AG.shape[0]
        saved = cache["b"].get(r)
        # ---- forward quantities: saved, or recomputed
        TG = TU = None
        if fused:
            if saved is None:
                ZG, ZU, TG, TU = _Z_fused(bank, params, r, Xr, packed, fl, None, st)
            else:
                ZG, ZU = saved["ZG"], saved["ZU"]
                if saved["T"] is not None:
                    TG, TU = saved["T"]
            if TG is None:
                TG, TU = _thin_T(bank, params, r, Xr, packed and st != "R", fl, None)
        else:
            if r in cache["W"]:
                WG, WU = cache["W"][r]
            else:
                WG, WU = _W_dense(bank, params, r, fl)
            if saved is None:
                ZG = _mm(Xr, WG.T, fl, "dense") + params["g"][r]
                ZU = _mm(Xr, WU.T, fl, "dense") + params["u"][r]
            else:
                ZG, ZU = saved["ZG"], saved["ZU"]
            if st == "MF":
                TG, TU = _thin_T(bank, params, r, Xr, False, fl, None)
        F_, dF = phi_and_dphi(ZG, bank)
        H = F_ * ZU
        # ---- output map
        Yb0 = ybar[I]                                                # N_r x p (unweighted)
        Hb0 = _mm(Yb0, D[r], fl, "D")                                # N_r x M
        out["w"][tr] = np.sum(Hb0 * H, axis=1)                       # wbar_t = <D^T ybar_i, h_t>  (valid at w = 0)
        out["D"][r] = _mm((wr[:, None] * Yb0).T, H, fl, "D")         # p x M
        Hb = wr[:, None] * Hb0
        ZGb = Hb * dF * ZU
        ZUb = Hb * F_
        out["g"][r] = ZGb.sum(axis=0)
        out["u"][r] = ZUb.sum(axis=0)
        if au is not None and fused:
            au.note("Hbar0", Hb0, ("N_r", "M"))
            au.note("ZGbar", ZGb, ("N_r", "M"))
            au.note("ZUbar", ZUb, ("N_r", "M"))
        # ---- operator cotangents and x cotangent
        if st == "M":
            WbG = _mm(ZGb.T, Xr, fl, "dense")                        # dense M x d cotangents
            WbU = _mm(ZUb.T, Xr, fl, "dense")
            out["BG"][r] = al * _mm(WbG, AG.T, fl, "wbar")
            out["BU"][r] = al * _mm(WbU, AUr.T, fl, "wbar")
            QG = _mm(BG.T, WbG, fl, "wbar")
            QU = _mm(BU.T, WbU, fl, "wbar")
            out["alpha"] = out["alpha"] + np.sum(QG * AG) + np.sum(QU * AUr)
            if bank.shared_A:
                out["AG"][r] = al * (QG + QU)
            else:
                out["AG"][r] = al * QG
                out["AU"][r] = al * QU
            Xb = _mm(ZGb, WG, fl, "dense") + _mm(ZUb, WU, fl, "dense")
        else:
            PG = _mm(ZGb, BG, fl)                                    # N_r x s
            PU = _mm(ZUb, BU, fl)
            out["BG"][r] = al * _mm(ZGb.T, TG, fl)                   # M x s
            out["BU"][r] = al * _mm(ZUb.T, TU, fl)
            out["alpha"] = out["alpha"] + np.sum(PG * TG) + np.sum(PU * TU)
            thin_x = st in ("F", "Fr")                               # x-cotangent through P A ?
            if bank.shared_A:
                P = PG + PU                                          # N_r x s
                out["AG"][r] = al * _mm(P.T, Xr, fl)                 # s x d
                lowx = (lambda: _mm(al * P, AG, fl))
                if au is not None and fused:
                    au.note("P", P, ("N_r", "s"))
            elif packed and thin_x:
                P = np.concatenate([PG, PU], axis=1)                 # N_r x 2s
                As = np.concatenate([AG, AUr], axis=0)               # 2s x d
                Ab = al * _mm(P.T, Xr, fl)                           # 2s x d, one pass over X_r
                out["AG"][r], out["AU"][r] = Ab[:s], Ab[s:]
                lowx = (lambda: _mm(al * P, As, fl))
                if au is not None:
                    au.note("P", P, ("N_r", "2s"))
            else:
                out["AG"][r] = al * _mm(PG.T, Xr, fl)
                out["AU"][r] = al * _mm(PU.T, Xr, fl)
                lowx = (lambda: _mm(al * PG, AG, fl) + _mm(al * PU, AUr, fl))
                if au is not None and fused:
                    au.note("P_G", PG, ("N_r", "s"))
                    au.note("P_U", PU, ("N_r", "s"))
            if st == "MF":
                Xb = _mm(ZGb, WG, fl, "dense") + _mm(ZUb, WU, fl, "dense")
            elif st == "R":
                Xb = (qlr_strip_adjoint(ZGb, bank.Gq[r], BG, AG, al, fl)
                      + qlr_strip_adjoint(ZUb, bank.Uq[r], BU, AUr, al, fl))
            else:
                kern = qmul_before if st == "F" else qmul_regdequant_T
                if packed:
                    Zb = np.concatenate([ZGb, ZUb], axis=1)          # N_r x 2M
                    Xb = kern(Zb, bank.GUq[r], fl) + lowx()          # one pass writing Xbar_r
                else:
                    Xb = kern(ZGb, bank.Gq[r], fl) + kern(ZUb, bank.Uq[r], fl) + lowx()
        if au is not None and fused:
            au.note("Xbar_r", Xb, ("N_r", "d"))
            au.note("AGbar_r", out["AG"][r], ("s", "d"))
            au.note("BGbar_r", out["BG"][r], ("M", "s"))
            au.note("Dbar_r", out["D"][r], ("p", "M"))
        _scatter_add(out["x"], I, Xb)                                   # accumulating scatter (repeats safe)
    return out


# ----------------------------------------------------------------------------- closed-form FLOP model
def flops_bucket(strategy, mode, n, d, M, s, nb=None, shared_A=False, block=16, nu=1, save="full"):
    """Contraction FLOPs of ONE bucket of size n, BOTH matrices (G and U), excluding the D-path.

    strategy in {'F', 'Fr', 'R', 'MF', 'M'};  mode 'infer' (forward only; a dense W held in memory is
    amortised over nu evaluations) or 'train' (forward + reverse, W in memory built once per step).
    save (fused strategies, train only): 'full' | 'lean' (recompute T) | 'none' (recompute Z as well).
    Exact count in the 2pqr convention (see Flops); returns int or Fraction."""
    from fractions import Fraction
    nb = -(-d // block) if nb is None else nb
    a = 1 if shared_A else 2
    pos = 1 if n > 0 else 0
    if strategy == "F":
        qk = 2 * n * M * d + n * M * nb                   # accumulate-then-scale (one matrix, one sweep)
    else:
        qk = 2 * n * M * d + pos * M * d                  # register dequantisation
    T = a * 2 * n * d * s                                 # thin T = X A^T (both factors)
    TB = 2 * 2 * n * s * M                                # T B^T, both
    P = 2 * 2 * n * M * s                                 # P = Zbar B, both
    PA = a * 2 * n * s * d
    Ab = a * 2 * n * s * d
    Bb = 2 * 2 * n * M * s
    cW2 = pos * 2 * (2 * M * d * s + M * d)               # dense/strip W = Sc*C + (alpha B) A, both matrices, once
    if strategy in ("F", "Fr"):
        fwd = 2 * qk + T + TB
        if mode == "infer":
            return fwd
        extra = {"full": 0, "lean": T, "none": fwd}[save]
        return fwd + 2 * qk + P + PA + Ab + Bb + extra
    if strategy == "R":
        fwd = 4 * n * M * d + cW2
        if mode == "infer":
            return fwd
        extra = {"full": 0, "lean": 0, "none": fwd}[save]
        return fwd + 4 * n * M * d + cW2 + T + P + Ab + Bb + extra
    if strategy == "M":
        if mode == "infer":
            return 4 * n * M * d + Fraction(cW2, nu)
        return 12 * n * M * d + cW2 + pos * 8 * M * d * s
    if strategy == "MF":
        if mode == "infer":
            return 4 * n * M * d + Fraction(cW2, nu)
        return 8 * n * M * d + cW2 + T + P + Ab + Bb
    raise ValueError(strategy)


def crossover(sa, sb, mode, d, M, s, **kw):
    """N_r* such that strategy `sa` is cheaper than `sb` iff 1 <= N_r < N_r* (costs are affine in N_r >= 1).
    Returns a Fraction, or inf if `sa` is never more expensive, or 0 if `sa` is never cheaper."""
    from fractions import Fraction
    a1, a2 = (Fraction(flops_bucket(sa, mode, n, d, M, s, **kw)) for n in (1, 2))
    b1, b2 = (Fraction(flops_bucket(sb, mode, n, d, M, s, **kw)) for n in (1, 2))
    slope_a, slope_b = a2 - a1, b2 - b1
    ia, ib = a1 - slope_a, b1 - slope_b
    if slope_a <= slope_b:
        return float("inf") if ia <= ib else Fraction(0)
    return max((ib - ia) / (slope_a - slope_b), Fraction(0))


def crossover_inference(d, M, s, nu=1, block=16, shared_A=False):
    """N_r* (inference, F vs M).  Per matrix, unshared:  (2Mds + Md) / (nu (M nb + 2 s (d + M)))."""
    return crossover("F", "M", "infer", d, M, s, nu=nu, block=block, shared_A=shared_A)


def crossover_train(d, M, s, block=16, shared_A=False):
    """N_r* (training, F vs MF = dense W in memory, thin cotangents):  (2Mds + Md) / (2 M nb + 2 s (d + M))."""
    return crossover("F", "MF", "train", d, M, s, block=block, shared_A=shared_A)


def crossover_train_dense_cotangent(d, M, s, block=16, shared_A=False):
    """N_r* (training, F vs M = dense W AND dense M x d cotangent).  inf when F wins for every N_r."""
    return crossover("F", "M", "train", d, M, s, block=block, shared_A=shared_A)


def hybrid_total(sizes, mode, d, M, s, block=16, shared_A=False, nu=1, menu=("F", "MF", "M")):
    """Totals over a ragged batch {N_r}: per-strategy sums and 'Hy' = sum_r min over `menu`."""
    tot = {k: 0 for k in menu}
    tot["Hy"] = 0
    for n in sizes:
        c = {k: flops_bucket(k, mode, int(n), d, M, s, block=block, shared_A=shared_A, nu=nu) for k in menu}
        for k in menu:
            tot[k] += c[k]
        tot["Hy"] += min(c.values())
    return tot
