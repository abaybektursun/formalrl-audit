"""
Gate-2 machine verification for THM-A1 (theorems/THM-A1-semisep-sub3gemm.md).

Single-chunk 1-semiseparable contraction  Y = tril(L o (U V^T)) X ,  L_ij = exp(S_i - S_j),
on a matrix engine that rounds operands to (1,8,7) and accumulates in binary32.

Notation: U has rows c_i, V has rows b_j (the paper's "C" and "B" matrices; renamed so that C can
denote the chunk length), u8 = 2^-8 (max relative error of round-to-nearest (1,8,7)), u32 = 2^-24.

Run:  python -m pytest verify/test_thm_a1_semisep_sub3gemm.py -q
      python verify/test_thm_a1_semisep_sub3gemm.py      # regenerates the complexity JSON
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from float_formats import sr_1_8_7, matmul_1_8_7_acc32, rn_1_8_7  # noqa: E402

f32 = np.float32
U8 = 2.0 ** -8
U32 = 2.0 ** -24
JSON_PATH = ROOT / "benchmarks" / "a1_semisep" / "thm_a1_complexity.json"
SIZES = (1024, 2048, 4096, 8192, 16384, 32768)


def gamma32(k: int) -> float:
    return k * U32 / (1.0 - k * U32)


def d64(x):
    return np.asarray(x, dtype=np.float64)


# --------------------------------------------------------------------------------------
# Engine with multiply-accumulate (MAC) counter
# --------------------------------------------------------------------------------------
class Engine:
    """(1,8,7)-operand / binary32-accumulate matrix engine; counts multiply-accumulates."""

    def __init__(self):
        self.macs = 0
        self.calls = 0

    def mm(self, a, b):
        a = np.asarray(a, f32)
        b = np.asarray(b, f32)
        self.macs += a.shape[0] * a.shape[1] * b.shape[1]
        self.calls += 1
        return matmul_1_8_7_acc32(a, b)


def split2(x):
    x = np.asarray(x, f32)
    h = rn_1_8_7(x)
    lo = rn_1_8_7(x - h)
    return h, lo


def split3(x):
    x = np.asarray(x, f32)
    h = rn_1_8_7(x)
    r1 = x - h
    lo = rn_1_8_7(r1)
    ll = rn_1_8_7(r1 - lo)
    return h, lo, ll


def prod_1term(eng, A, B):
    return eng.mm(A, B)


def prod_asym2(eng, A, B):
    """Split A only: 2 GEMMs. O(u8^2) accurate iff B is (1,8,7)-representable."""
    Ah, Al = split2(A)
    return eng.mm(Al, B) + eng.mm(Ah, B)


def prod_asym3(eng, A, B):
    """Three exact slices of A: 3 GEMMs. Exact up to binary32 accumulation iff B is (1,8,7)-representable."""
    Ah, Al, All = split3(A)
    return (eng.mm(All, B) + eng.mm(Al, B)) + eng.mm(Ah, B)


def prod_sym2(eng, A, B):
    """Ozaki-2: 3 GEMMs (A_l B_l dropped)."""
    Ah, Al = split2(A)
    Bh, Bl = split2(B)
    return (eng.mm(Al, Bh) + eng.mm(Ah, Bl)) + eng.mm(Ah, Bh)


def prod_sym2_full(eng, A, B):
    """Ozaki-2 with the low-low term: 4 GEMMs."""
    Ah, Al = split2(A)
    Bh, Bl = split2(B)
    return ((eng.mm(Al, Bl) + eng.mm(Al, Bh)) + eng.mm(Ah, Bl)) + eng.mm(Ah, Bh)


def prod_two(eng, A, B, k=21):
    """Two engine GEMMs for generic binary32 operands (construction found by the counterexample hunter, K5):
        A1 = rn(A k/(k+1)),  A2 = rn(A - A1),  B1 = rn(B),  B2 = rn(B - k (B1 - B)),   A B ~ A1 B1 + A2 B2.
    The first-order rounding error of B1 is cancelled through A1 - k A2 ~ 0; what remains is
    2u/(k+1) (rounding of A2 and B2, weighted by |A2| ~ |A|/(k+1)) + k u^2: minimal ~ 2 sqrt(2) u^1.5 at k ~ sqrt(2/u)."""
    A, B = np.asarray(A, f32), np.asarray(B, f32)
    A1 = rn_1_8_7((A * f32(k / (k + 1.0))).astype(f32))
    A2 = rn_1_8_7((A - A1).astype(f32))
    B1 = rn_1_8_7(B)
    B2 = rn_1_8_7((B - f32(k) * (B1 - B)).astype(f32))
    return eng.mm(A2, B2) + eng.mm(A1, B1)


# --------------------------------------------------------------------------------------
# Decay masks
# --------------------------------------------------------------------------------------
def L_ref(a):
    S = np.cumsum(d64(a))
    return np.tril(np.exp(S[:, None] - S[None, :]))


def L_naive32(a):
    """binary32 cumulative sum, then difference: absolute exponent error ~ gamma_C * max|S|."""
    S = np.cumsum(np.asarray(a, f32), dtype=f32)
    return np.tril(np.exp(S[:, None] - S[None, :], dtype=f32))


def L_comp32(a):
    """Double-binary32 prefix sums S = (hi, lo); difference formed as (hi_i-hi_j)+(lo_i-lo_j).
    (The pair is produced here from a binary64 cumsum, which is what a TwoSum-compensated
    binary32 cumsum delivers up to O(u32^2).)"""
    S = np.cumsum(d64(a))
    hi = S.astype(f32)
    lo = (S - hi).astype(f32)
    D = (hi[:, None] - hi[None, :]) + (lo[:, None] - lo[None, :])
    return np.tril(np.exp(D.astype(f32), dtype=f32))


# --------------------------------------------------------------------------------------
# abar reductions
# --------------------------------------------------------------------------------------
def abar_rect(W):
    """Rectangle identity, cancellation-free: column suffix sums then strictly-lower row sums."""
    V = np.cumsum(W[::-1], axis=0, dtype=W.dtype)[::-1]
    return np.sum(np.tril(V, -1), axis=1, dtype=W.dtype)


def abar_rowcol(W):
    """Plain autodiff form: Sbar = rowsum - colsum, abar = reverse cumsum."""
    Sb = W.sum(axis=1, dtype=W.dtype) - W.sum(axis=0, dtype=W.dtype)
    return np.cumsum(Sb[::-1], dtype=W.dtype)[::-1]


def abar_costate(a, U, V, X, Yb):
    """Sequential state/costate form  abar_r = e^{a_r} <Lam_r, H_{r-1}>  (binary64/complex)."""
    C, n = U.shape
    p = X.shape[1]
    H = np.zeros((C + 1, n, p), dtype=np.result_type(a, U, X))
    for t in range(C):
        H[t + 1] = np.exp(a[t]) * H[t] + np.outer(V[t], X[t])
    out = np.zeros(C, dtype=H.dtype)
    Lam = np.zeros((n, p), dtype=H.dtype)
    for t in range(C - 1, -1, -1):
        Lam = (np.exp(a[t + 1]) * Lam if t + 1 < C else 0 * Lam) + np.outer(U[t], Yb[t])
        out[t] = np.exp(a[t]) * np.sum(Lam * H[t])
    return out


def forward_dense(a, U, V, X):
    S = np.cumsum(a)
    L = np.tril(np.exp(S[:, None] - S[None, :]))
    return (L * (U @ V.T)) @ X


# --------------------------------------------------------------------------------------
# Test data
# --------------------------------------------------------------------------------------
PROFILES = ("mild", "steep", "spiky", "flat")


def make_decay(kind, C, rng):
    if kind == "mild":
        a = np.full(C, -8.0 / C)
    elif kind == "steep":
        a = np.full(C, -80.0 / C)
    elif kind == "spiky":
        a = np.full(C, -0.01)
        a[rng.choice(np.arange(1, C), 3, replace=False)] = -20.0
    elif kind == "flat":
        a = np.full(C, -1e-4)
    else:
        raise ValueError(kind)
    jitter = np.clip(1.0 + 0.3 * rng.standard_normal(C), 0.1, 3.0)
    a = a * jitter
    if a.sum() < -80.0:
        a *= -80.0 / a.sum()
    return a.astype(f32)


def make_chunk(C, n, p, kind, seed, representable):
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((C, n)).astype(f32)
    V = rng.standard_normal((C, n)).astype(f32)
    X = rng.standard_normal((C, p)).astype(f32)
    Yb = rng.standard_normal((C, p)).astype(f32)
    if representable:
        U, V, X, Yb = (rn_1_8_7(z) for z in (U, V, X, Yb))
    a = make_decay(kind, C, rng)
    return a, U, V, X, Yb


def reference(a, U, V, X, Yb):
    L = L_ref(a)
    G = d64(U) @ d64(V).T
    M = L * G
    Y = M @ d64(X)
    Z = d64(Yb) @ d64(X).T
    W = M * Z
    return dict(L=L, G=G, M=M, Y=Y, Z=Z, W=W, abar=abar_rect(W))


def rel_l2(hat, ref):
    return float(np.linalg.norm(d64(hat) - ref) / np.linalg.norm(ref))


# --------------------------------------------------------------------------------------
# Tiled triangular contractions (every contraction of the pipeline is triangular)
# --------------------------------------------------------------------------------------
def tri_out_lower(prod, eng, A, B, t):
    """Lower triangle (block level) of A @ B where A: C x n, B: n x C. Rows tile I need columns < end(I)."""
    C = A.shape[0]
    out = np.zeros((C, C), f32)
    for lo in range(0, C, t):
        hi = min(lo + t, C)
        out[lo:hi, :hi] = prod(eng, A[lo:hi], B[:, :hi])
    return out


def tri_lower_times(prod, eng, M, X, t):
    """Y = M X for lower-triangular M (C x C), X: C x p."""
    C = M.shape[0]
    out = np.zeros((C, X.shape[1]), f32)
    for lo in range(0, C, t):
        hi = min(lo + t, C)
        out[lo:hi] = prod(eng, M[lo:hi, :hi], X[:hi])
    return out


def tri_lowerT_times(prod, eng, M, Yb, t):
    """Xbar = M^T Ybar for lower-triangular M: column tile J needs rows >= start(J)."""
    C = M.shape[0]
    out = np.zeros((C, Yb.shape[1]), f32)
    for lo in range(0, C, t):
        hi = min(lo + t, C)
        out[lo:hi] = prod(eng, M[lo:, lo:hi].T, Yb[lo:])
    return out


def tri_fraction(C, t):
    """MACs of a tiled triangular contraction relative to the dense one (t | C): (1 + t/C)/2."""
    return 0.5 * (1.0 + t / C)


# --------------------------------------------------------------------------------------
# Pipelines.  Each returns (Y, abar, Xbar, Ubar, Vbar, macs_by_contraction)
# --------------------------------------------------------------------------------------
def prescaled(prod):
    """Underflow guard: scale every row of the left operand by a power of two so that its largest entry lies in [1/2, 1),
    multiply, scale back.  Bitwise identical to prod() absent underflow (Lemma 4); it keeps the low slices of rows that are
    damped as a whole (all entries ~ e^-80) inside the domain of Lemma 1."""
    def f(eng, A, B):
        A = np.asarray(A, f32)
        mx = np.max(np.abs(A), axis=1)
        ex = np.where(mx > 0, np.frexp(np.where(mx > 0, mx, 1.0))[1], 0).astype(np.int32)
        return np.ldexp(prod(eng, np.ldexp(A, -ex[:, None]).astype(f32), B), ex[:, None]).astype(f32)
    return f


def pipeline(a, U, V, X, Yb, mult, tile=None, reduction="rect", Lfun=L_comp32, guard=True, w_order="L(GZ)"):
    """mult: dict contraction -> product routine, for F1 (G), F2 (Y), B1 (Z), B2 (Xbar), B3 (Ubar), B4 (Vbar).
    guard: power-of-two row prescaling of the L-masked operands (M, M^T, N, N^T) before slicing.
    w_order: 'L(GZ)' forms W = L o (G o Z) (no intermediate underflow when G o Z is in range); '(LG)Z' reuses M."""
    C = U.shape[0]
    L = Lfun(a)
    macs = {}
    if guard:
        mult = {k: (prescaled(v) if k in ("F2", "B2", "B3", "B4") else v) for k, v in mult.items()}

    def run(key, fn):
        eng = Engine()
        res = fn(eng)
        macs[key] = eng.macs
        return res

    if tile is None:
        G = run("F1", lambda e: mult["F1"](e, U, V.T))
        M = np.tril(L * G).astype(f32)
        Y = run("F2", lambda e: mult["F2"](e, M, X))
        Z = run("B1", lambda e: mult["B1"](e, Yb, X.T))
        Nm = np.tril(L * Z).astype(f32)
        Xb = run("B2", lambda e: mult["B2"](e, M.T, Yb))
        Ub = run("B3", lambda e: mult["B3"](e, Nm, V))
        Vb = run("B4", lambda e: mult["B4"](e, Nm.T, U))
    else:
        G = run("F1", lambda e: tri_out_lower(mult["F1"], e, U, V.T, tile))
        M = np.tril(L * G).astype(f32)
        Y = run("F2", lambda e: tri_lower_times(mult["F2"], e, M, X, tile))
        Z = run("B1", lambda e: tri_out_lower(mult["B1"], e, Yb, X.T, tile))
        Nm = np.tril(L * Z).astype(f32)
        Xb = run("B2", lambda e: tri_lowerT_times(mult["B2"], e, M, Yb, tile))
        Ub = run("B3", lambda e: tri_lower_times(mult["B3"], e, Nm, V, tile))
        Vb = run("B4", lambda e: tri_lowerT_times(mult["B4"], e, Nm, U, tile))
    if w_order == "L(GZ)":
        W = (np.tril(L) * (G * Z).astype(f32)).astype(f32)
    else:
        W = (M * np.tril(Z)).astype(f32)
    ab = abar_rect(W) if reduction == "rect" else abar_rowcol(W)
    return Y, ab, Xb, Ub, Vb, macs


def dense_macs(C, n, p):
    return {"F1": C * n * C, "F2": C * C * p, "B1": C * p * C, "B2": C * C * p, "B3": C * C * n, "B4": C * C * n}


def gemm_equivalents(macs, C, n, p):
    dm = dense_macs(C, n, p)
    per = {k: macs[k] / dm[k] for k in dm}
    return per, sum(per.values()) / len(per)


SCHEMES = {
    # name: (multiplicities, needs representable primary operands)
    "one_term": (dict(F1=prod_1term, F2=prod_1term, B1=prod_1term, B2=prod_1term, B3=prod_1term, B4=prod_1term), False),
    "ozaki2_everywhere": (dict(F1=prod_sym2, F2=prod_sym2, B1=prod_sym2, B2=prod_sym2, B3=prod_sym2, B4=prod_sym2), False),
    "generic_selective": (dict(F1=prod_sym2, F2=prod_sym2, B1=prod_sym2, B2=prod_1term, B3=prod_1term, B4=prod_1term), False),
    "repr_exact": (dict(F1=prod_1term, F2=prod_asym2, B1=prod_1term, B2=prod_asym2, B3=prod_asym2, B4=prod_asym2), True),
    "repr_selective": (dict(F1=prod_1term, F2=prod_asym2, B1=prod_1term, B2=prod_1term, B3=prod_1term, B4=prod_1term), True),
}
NOMINAL_GEMMS = {
    "one_term": 6, "ozaki2_everywhere": 18, "generic_selective": 12, "repr_exact": 10, "repr_selective": 7,
}


# ======================================================================================
# 1. Exact adjoint identities (binary64) + complex-step check
# ======================================================================================
def test_rectangle_costate_rowcol_identities_binary64():
    rng = np.random.default_rng(1)
    worst = 0.0
    for (C, n, p) in ((37, 5, 3), (64, 4, 2), (1, 3, 2), (2, 1, 1)):
        a = -rng.exponential(0.7, C)
        a[rng.integers(0, C)] = 0.0                       # a_t = 0 edge case (gamma = 1)
        U = rng.standard_normal((C, n))
        V = rng.standard_normal((C, n))
        V[rng.integers(0, C)] = 0.0                       # zero-weight row
        X = rng.standard_normal((C, p))
        Yb = rng.standard_normal((C, p))
        L = L_ref(a)
        W = L * (U @ V.T) * (Yb @ X.T)
        r_rect = abar_rect(W)
        r_rowcol = abar_rowcol(W)
        r_cost = abar_costate(a, U, V, X, Yb)
        # complex-step derivative of phi(a) = <Ybar, Y(a)> (analytic in a)
        h = 1e-30
        r_cs = np.empty(C)
        for r in range(C):
            ac = a.astype(np.complex128)
            ac[r] += 1j * h
            r_cs[r] = np.imag(np.sum(Yb * forward_dense(ac, U.astype(complex), V.astype(complex), X.astype(complex)))) / h
        scale = max(1.0, float(np.max(np.abs(r_cs))))
        for other in (r_rect, r_rowcol, r_cost):
            worst = max(worst, float(np.max(np.abs(other - r_cs))) / scale)
        assert abs(r_rect[0]) == 0.0                      # a_1 multiplies the zero carry-in state
    assert worst < 1e-11, worst


# ======================================================================================
# 2. Slicing lemma: exact residual, slice bounds, exact 3-slice reconstruction
# ======================================================================================
def _adversarial_f32(rng, m):
    e = rng.integers(-100, 120, size=m)
    x = (rng.uniform(1.0, 2.0, size=m) * np.exp2(e) * rng.choice([-1.0, 1.0], size=m)).astype(f32)
    k = rng.integers(0, 128, size=64)
    ties = ((1.0 + k * 2.0 ** -7 + 2.0 ** -8) * np.exp2(rng.integers(-90, 90, size=64))).astype(f32)  # exact midpoints
    near = np.nextafter(ties, f32(np.inf), dtype=f32)
    pows = np.exp2(np.arange(-103, 127)).astype(f32)
    below = np.nextafter(pows, f32(0), dtype=f32)[1:]
    return np.concatenate([x, ties, -ties, near, pows, -pows, below, np.zeros(2, f32), np.array([-0.0], f32)])


def test_slicing_lemma_exactness():
    rng = np.random.default_rng(2)
    A = _adversarial_f32(rng, 200_000)
    assert np.all((A == 0) | (np.abs(A) >= 2.0 ** -103))
    Ah, Al, All = split3(A)
    A64, Ah64, Al64, All64 = map(d64, (A, Ah, Al, All))
    r1_f32 = d64(A - Ah)                                   # the binary32 subtraction
    assert np.array_equal(r1_f32, A64 - Ah64)              # ... is exact
    ex = np.floor(np.log2(np.where(A == 0, 1.0, np.abs(A64))))
    two_e = np.where(A == 0, 0.0, np.exp2(ex))
    assert np.all(np.abs(A64 - Ah64) <= two_e * 2.0 ** -8)
    assert np.all(np.abs(Al64) <= two_e * 2.0 ** -8)
    assert np.all(np.abs(A64 - Ah64 - Al64) <= two_e * 2.0 ** -17)
    assert np.array_equal(Ah64 + Al64 + All64, A64)        # three slices capture all 24 bits
    # every slice is itself (1,8,7)-representable
    for s in (Ah, Al, All):
        assert np.array_equal(rn_1_8_7(s), s)


def test_slicing_relative_bound_fails_below_2pow_minus103():
    """Domain of the lemma is sharp-ish: for subnormal residuals the relative bound on the 2nd slice is lost."""
    # A = 2^-125 (1 + 3*2^-10): residual 3*2^-135 is subnormal, where (1,8,7) spacing is 2^-133.
    A = np.array([2.0 ** -125 * (1 + 2.0 ** -9 + 2.0 ** -10)], dtype=f32)
    Ah, Al = split2(A)
    assert float(Ah[0]) == 2.0 ** -125
    resid = abs(float(A[0]) - float(Ah[0]) - float(Al[0]))
    assert resid == 2.0 ** -135
    assert resid > 2.0 ** -17 * float(abs(A[0]))           # violates the normal-range bound (2^-10 relative)


# ======================================================================================
# 3. Single-product componentwise bounds
# ======================================================================================
@pytest.mark.parametrize("n", [64, 256])
def test_engine_products_are_exact_for_representable_operands(n):
    rng = np.random.default_rng(3 + n)
    A = rn_1_8_7((rng.standard_normal((48, n)) * np.exp2(rng.integers(-20, 20, (48, n)))).astype(f32))
    B = rn_1_8_7((rng.standard_normal((n, 40)) * np.exp2(rng.integers(-20, 20, (n, 40)))).astype(f32))
    P = Engine().mm(A, B)
    bound = gamma32(n - 1) * (np.abs(d64(A)) @ np.abs(d64(B)))
    err = np.abs(d64(P) - d64(A) @ d64(B))
    assert np.all(err <= bound * (1 + 1e-9))


@pytest.mark.parametrize("n", [64, 256])
def test_single_product_componentwise_bounds(n):
    rng = np.random.default_rng(30 + n)
    A = rng.standard_normal((48, n)).astype(f32)
    B = rng.standard_normal((n, 40)).astype(f32)
    Brep = rn_1_8_7(B)
    exact = d64(A) @ d64(B)
    absAB = np.abs(d64(A)) @ np.abs(d64(B))
    absABr = np.abs(d64(A)) @ np.abs(d64(Brep))
    u = U8
    # Theorem 3 (a): 1-term, generic operands
    e1 = np.abs(d64(prod_1term(Engine(), A, B)) - exact)
    assert np.all(e1 <= (2 * u + u * u + gamma32(n - 1) * (1 + u) ** 2) * absAB)
    # (d): asymmetric 2-term, generic B -> still first order in u
    ea = np.abs(d64(prod_asym2(Engine(), A, B)) - exact)
    assert np.all(ea <= (u + 0.5 * u * u + 0.5 * u ** 3 + gamma32(n) * (1 + 2 * u) * (1 + u)) * absAB)
    # (c): asymmetric 2-term, representable B -> u^2/2
    exact_r = d64(A) @ d64(Brep)
    ear = np.abs(d64(prod_asym2(Engine(), A, Brep)) - exact_r)
    assert np.all(ear <= (0.5 * u * u + gamma32(n) * (1 + 2 * u)) * absABr)
    # (g): three exact slices, representable B -> accumulation error only
    e3 = np.abs(d64(prod_asym3(Engine(), A, Brep)) - exact_r)
    assert np.all(e3 <= gamma32(n + 1) * (1 + 2 * u + u * u) * absABr)
    # (e): Ozaki-2 (3 GEMMs) and (f): with the low-low term (4 GEMMs)
    es = np.abs(d64(prod_sym2(Engine(), A, B)) - exact)
    assert np.all(es <= (2 * u * u + 0.25 * u ** 4 + gamma32(n + 1) * (1 + u) * (1 + 3 * u)) * absAB)
    e4 = np.abs(d64(prod_sym2_full(Engine(), A, B)) - exact)
    assert np.all(e4 <= (u * u + 0.25 * u ** 4 + gamma32(n + 2) * (1 + 2 * u) ** 2) * absAB)
    # orders of magnitude (relative L2): first order vs second order vs accumulation level
    r = lambda e, ref: float(np.linalg.norm(e) / np.linalg.norm(ref))
    assert r(e1, exact) > 1e-3 and r(ea, exact) > 1e-3
    assert 5e-7 < r(ear, exact_r) < 5e-6 and r(es, exact) < 1e-5
    assert r(e3, exact_r) < 5e-7


def test_ozaki2_worst_case_exceeds_1e5_on_midpoint_data():
    """Deterministic witness: all entries 1 + 2^-8 (a rounding tie).  A_l B_l/(AB) = 2^-16/(1+2^-8)^2 > 1e-5."""
    n = 64
    A = np.full((8, n), 1.0 + 2.0 ** -8, dtype=f32)
    B = np.full((n, 8), 1.0 + 2.0 ** -8, dtype=f32)
    exact = d64(A) @ d64(B)
    rel3 = np.abs(d64(prod_sym2(Engine(), A, B)) - exact) / exact
    rel4 = np.abs(d64(prod_sym2_full(Engine(), A, B)) - exact) / exact
    assert np.all(rel3 > 1.5e-5) and np.all(rel3 <= 2 * U8 * U8 + gamma32(n + 1) * 1.1)
    assert np.all(rel4 <= gamma32(n + 2) * 1.1)             # the 4th GEMM restores binary32 accuracy here


def test_ozaki2_bound_is_attained_within_one_percent():
    """Entries 1 + 2^-8 + 2^-17: A_h = 1, A_l = 2^-8 (the low slice rounds its own tie away), residual 2^-17 twice plus
    the dropped A_l B_l: relative error 3.03e-5 in every entry against the first-order bound 2u^2 = 3.05e-5."""
    n = 64
    v = f32(1.0 + 2.0 ** -8 + 2.0 ** -17)
    A = np.full((n, n), v, dtype=f32)
    rng = np.random.default_rng(0)
    B = A * rng.choice([-1.0, 1.0], (n, 1)).astype(f32) * np.exp2(rng.integers(-5, 6, (n, 1))).astype(f32)
    for Bm in (A, B):
        exact = d64(A) @ d64(Bm)
        rel = np.abs(d64(prod_sym2(Engine(), A, Bm)) - exact) / (d64(np.abs(A)) @ d64(np.abs(Bm)))
        bound = 2 * U8 ** 2 + U8 ** 4 / 4 + gamma32(n + 1) * (1 + U8) * (1 + 3 * U8)
        assert np.all(rel <= bound)
        l2 = rel_l2(prod_sym2(Engine(), A, Bm), exact)                 # every term has the same relative error
        assert l2 > 0.99 * 2 * U8 ** 2 and l2 > 3e-5, l2


def test_low_slice_underflow_and_power_of_two_row_prescale():
    """Every nonzero entry of M carries e^-80 (only b_1 != 0, c_1 = 0, a_2 = -80): |M| ~ 1e-37 < 2^-118, the low slice
    falls on the absolute (1,8,7) subnormal grid and the two-slice product degrades to first order.  A power-of-two row
    prescale (exact) restores it; on in-range data the guard is a bitwise no-op."""
    C, n, p = 64, 16, 16
    rng = np.random.default_rng(0)
    errs = {}
    for gscale in (1e-1, 1e-2, 1e-3):
        U = rng.standard_normal((C, n)).astype(f32)
        U[0] = 0
        V = np.zeros((C, n), f32)
        V[0] = (gscale * rng.standard_normal(n)).astype(f32)
        X = rng.standard_normal((C, p)).astype(f32)
        Yb = rng.standard_normal((C, p)).astype(f32)
        a = np.zeros(C, f32)
        a[1] = -80.0
        ref = reference(a, U, V, X, Yb)
        mult = SCHEMES["ozaki2_everywhere"][0]
        raw = pipeline(a, U, V, X, Yb, mult, guard=False)[0]
        grd = pipeline(a, U, V, X, Yb, mult, guard=True)[0]
        errs[gscale] = (rel_l2(raw, ref["Y"]), rel_l2(grd, ref["Y"]))
        assert float(np.max(np.abs(ref["M"]))) < 2.0 ** -110
    assert errs[1e-3][0] > 1e-4 and errs[1e-2][0] > 1e-5, errs          # unguarded: target missed by 10x .. 100x
    assert max(e[1] for e in errs.values()) < 1e-5, errs                 # guarded: back to the two-slice level
    # no-op on in-range data
    a, U, V, X, Yb = make_chunk(64, 32, 32, "steep", 3, False)
    mult = SCHEMES["ozaki2_everywhere"][0]
    o1 = pipeline(a, U, V, X, Yb, mult, guard=False)
    o2 = pipeline(a, U, V, X, Yb, mult, guard=True)
    assert all(np.array_equal(x, y) for x, y in zip(o1[:5], o2[:5]))


def test_hadamard_order_of_W_matters_under_underflow():
    """W = L o G o Z with G ~ 1e-9, Z ~ 1e10, L ~ e^-80: (L o G) o Z passes through subnormals, L o (G o Z) does not."""
    C, n, p = 64, 8, 8
    rng = np.random.default_rng(1)
    U = np.abs(rng.standard_normal((C, n))).astype(f32)
    V = np.zeros((C, n), f32)
    V[0] = (7e-10 * np.abs(rng.standard_normal(n))).astype(f32)
    X = np.zeros((C, p), f32)
    X[0] = (7e9 * np.abs(rng.standard_normal(p))).astype(f32)
    Yb = np.abs(rng.standard_normal((C, p))).astype(f32)
    a = np.zeros(C, f32)
    a[1] = -80.0
    ref = reference(a, U, V, X, Yb)
    mult = SCHEMES["ozaki2_everywhere"][0]
    bad = pipeline(a, U, V, X, Yb, mult, w_order="(LG)Z")[1]
    good = pipeline(a, U, V, X, Yb, mult, w_order="L(GZ)")[1]
    nz = np.abs(ref["abar"]) > 0
    e_bad = float(np.max(np.abs(d64(bad)[nz] - ref["abar"][nz]) / np.abs(ref["abar"][nz])))
    e_good = float(np.max(np.abs(d64(good)[nz] - ref["abar"][nz]) / np.abs(ref["abar"][nz])))
    assert e_bad > 1e-4 and e_good < 5e-5, (e_bad, e_good)


def test_two_product_scheme_is_order_u_to_the_three_halves():
    """Two GEMMs on generic operands: componentwise bound 2u/(k+1) + k u^2 (k+2)/(k+1) (+ accumulation), k = 21:
    7e-4 worst case, ~1.1e-4 relative L2 on Gaussian data -- 20x better than one GEMM, 25x worse than three."""
    rng = np.random.default_rng(2)
    k, n = 21, 64
    worst, l2 = 0.0, []
    for trial in range(6):
        A = rng.standard_normal((48, n)).astype(f32)
        B = rng.standard_normal((n, 40)).astype(f32)
        if trial >= 3:
            A = (A * np.exp(rng.uniform(-6, 6, A.shape))).astype(f32)
            B = (B * np.exp(rng.uniform(-6, 6, B.shape))).astype(f32)
        exact = d64(A) @ d64(B)
        eng = Engine()
        got = d64(prod_two(eng, A, B, k))
        assert eng.calls == 2
        bound = (2 * U8 / (k + 1) * (1 + k * U8) + k * U8 ** 2 * (k + 2) / (k + 1) + 2 * gamma32(n) + 4 * k * U32)
        worst = max(worst, float(np.max(np.abs(got - exact) / (bound * (np.abs(d64(A)) @ np.abs(d64(B)))))))
        l2.append(rel_l2(got, exact))
        one = rel_l2(d64(prod_1term(Engine(), A, B)), exact)
        three = rel_l2(d64(prod_sym2(Engine(), A, B)), exact)
        assert three * 10 < l2[-1] < one / 10
    assert worst <= 1.0, worst
    assert 5e-5 < min(l2) and max(l2) < 2e-4, l2
    assert min(l2) > 1e-5                                                # the forward target is not reached with two


def test_averaging_stochastically_rounded_gemms_converges_like_inverse_sqrt_K():
    """Unbiased (stochastic) rounding averaged over K independent GEMMs: error ~ 3.3e-3 / sqrt(K); 1e-5 needs K ~ 1e5."""
    rng = np.random.default_rng(3)
    n = 64
    A = rng.standard_normal((n, n)).astype(f32)
    B = rng.standard_normal((n, n)).astype(f32)
    exact = d64(A) @ d64(B)
    acc = np.zeros((n, n))
    errs = {}
    for K in range(1, 65):
        acc += d64(np.matmul(sr_1_8_7(A, rng), sr_1_8_7(B, rng), dtype=f32))
        if K in (1, 4, 16, 64):
            errs[K] = rel_l2(acc / K, exact)
    scaled = [errs[K] * math.sqrt(K) for K in errs]
    assert 2.5e-3 < min(scaled) and max(scaled) < 4.5e-3, errs
    assert errs[64] > 3e-4                                               # 64 GEMMs: still 30x above the forward target


def test_power_of_two_equilibration_is_an_exact_noop():
    rng = np.random.default_rng(5)
    A = rng.standard_normal((32, 64)).astype(f32)
    B = rng.standard_normal((64, 24)).astype(f32)
    dr = np.exp2(rng.integers(-20, 20, 32)).astype(f32)
    dm = np.exp2(rng.integers(-20, 20, 64)).astype(f32)
    dc = np.exp2(rng.integers(-20, 20, 24)).astype(f32)
    base = Engine().mm(A, B)
    scaled = Engine().mm(dr[:, None] * A * dm[None, :], (B / dm[:, None]) * dc[None, :])
    assert np.array_equal(scaled, dr[:, None] * base * dc[None, :])      # bitwise
    assert np.array_equal(rn_1_8_7(A * dm[None, :]), rn_1_8_7(A) * dm[None, :])
    # a non-power-of-two equilibration does not reduce the 1-term error below first order either
    s = rng.uniform(0.5, 2.0, 64).astype(f32)
    exact = d64(A) @ d64(B)
    e_plain = np.linalg.norm(d64(base) - exact) / np.linalg.norm(exact)
    e_eq = np.linalg.norm(d64(Engine().mm(A * s[None, :], B / s[:, None])) - exact) / np.linalg.norm(exact)
    assert e_plain > 1e-3 and e_eq > 1e-3


# ======================================================================================
# 4. Exponent-difference error
# ======================================================================================
def test_exponent_difference_error():
    rng = np.random.default_rng(6)
    worst_comp = 0.0
    gap = []
    for kind in ("steep", "spiky"):
        for C in (64, 256):
            a = make_decay(kind, C, rng)
            Lr = L_ref(a)
            S = np.cumsum(d64(a))
            D = np.abs(S[:, None] - S[None, :])
            mask = np.tril(np.ones((C, C), bool))
            comp = np.abs(d64(L_comp32(a)) - Lr)[mask]
            naive = np.abs(d64(L_naive32(a)) - Lr)[mask]
            # compensated: |Dhat - D| <= 2 u32 |D| (two roundings relative to |D|), exp within 2 ulp:
            # relative error of L <= u32 (2|D| + 4), hence absolute error <= 4 u32 since (2x+4)e^{-x} <= 4.
            bound = U32 * (2.0 * D[mask] + 4.0) * Lr[mask] * (1 + 1e-3) + 1e-44
            assert np.all(comp <= bound)
            worst_comp = max(worst_comp, float(np.max(comp)))
            # naive binary32 cumsum-difference: relative error <= u32 ((i-j) max|S| + |D| + 4)  (Theorem 4a)
            lag = (np.arange(C)[:, None] - np.arange(C)[None, :])[mask]
            nb = U32 * (lag * np.max(np.abs(S)) + D[mask] + 4.0) * Lr[mask] * (1 + 1e-3) + 1e-44
            assert np.all(naive <= nb)
            gap.append(float(np.max(naive)) / float(np.max(comp)))
    assert worst_comp <= U32 * 4.0 * (1 + 1e-3)
    assert max(gap) > 10.0, gap


@pytest.mark.parametrize("C", [64, 256])
def test_naive_exponent_difference_breaks_targets_regardless_of_gemm_count(C):
    """One strong decay early in the chunk (S ~ -70) followed by slow decay: the binary32 cumulative sum
    stagnates (|a_t| below half an ulp of S), L_ij is off by ~|a|(i-j), and no number of GEMMs repairs it."""
    n = p = 64
    a = np.full(C, -3e-6, dtype=f32)
    a[0] = -70.0
    assert a.sum() >= -80.0
    for scheme in ("repr_exact", "ozaki2_everywhere"):
        mult, needs_rep = SCHEMES[scheme]
        _, U, V, X, Yb = make_chunk(C, n, p, "mild", seed=21, representable=needs_rep)
        ref = reference(a, U, V, X, Yb)
        Yn, abn, *_ = pipeline(a, U, V, X, Yb, mult, Lfun=L_naive32)
        Yc, abc, *_ = pipeline(a, U, V, X, Yb, mult, Lfun=L_comp32)
        assert rel_l2(Yn, ref["Y"]) > 5e-5                   # > 5x over the forward target
        assert rel_l2(abn[1:], ref["abar"][1:]) > 5e-5       # over the cotangent target
        assert rel_l2(Yc, ref["Y"]) < 1e-5
        assert rel_l2(abc[1:], ref["abar"][1:]) < 5e-5


# ======================================================================================
# 5. Pipeline: targets met with < 3 GEMM-equivalents per contraction
# ======================================================================================
CASES = [(64, 64, 64), (128, 128, 64), (256, 64, 128)]


@pytest.mark.parametrize("kind", PROFILES)
def test_pipeline_targets_and_gemm_counts(kind):
    results = {}
    for (C, n, p) in CASES:
        for scheme, (mult, needs_rep) in SCHEMES.items():
            a, U, V, X, Yb = make_chunk(C, n, p, kind, seed=100 + C + n, representable=needs_rep)
            ref = reference(a, U, V, X, Yb)
            Y, ab, Xb, Ub, Vb, macs = pipeline(a, U, V, X, Yb, mult)
            per, avg = gemm_equivalents(macs, C, n, p)
            assert sum(per.values()) == NOMINAL_GEMMS[scheme]
            Nref = np.tril(ref["L"] * ref["Z"])
            errs = dict(
                fwd=rel_l2(Y, ref["Y"]), abar=rel_l2(ab[1:], ref["abar"][1:]),
                xbar=rel_l2(Xb, ref["M"].T @ d64(Yb)), ubar=rel_l2(Ub, Nref @ d64(V)), vbar=rel_l2(Vb, Nref.T @ d64(U)),
            )
            results[(C, n, p, scheme)] = (errs, avg)
            if scheme == "one_term":
                # baseline: first-order errors (this is the ~1e-2 cotangent error of the problem statement)
                assert errs["fwd"] > 5e-4 and (needs_rep or errs["abar"] > 5e-4)
                continue
            assert errs["fwd"] < 1e-5, (scheme, C, n, p, errs)
            assert errs["abar"] < 5e-5, (scheme, C, n, p, errs)
            if scheme in ("ozaki2_everywhere", "repr_exact"):
                assert max(errs["xbar"], errs["ubar"], errs["vbar"]) < 1e-5, (scheme, errs)
            if scheme != "ozaki2_everywhere":
                assert avg < 3.0
        # headline counts (dense GEMMs / 6 contractions)
        assert results[(C, n, p, "repr_exact")][1] == pytest.approx(10 / 6)
        assert results[(C, n, p, "generic_selective")][1] == pytest.approx(2.0)
        assert results[(C, n, p, "repr_selective")][1] == pytest.approx(7 / 6)
        # representable regime: abar is binary32-accurate with ZERO extra GEMMs (G and Z are exact products)
        assert results[(C, n, p, "repr_exact")][0]["abar"] < 2e-6


@pytest.mark.parametrize("C,tile", [(64, 16), (256, 16), (256, 32), (96, 32)])
def test_tiled_triangular_pipeline_halves_the_macs(C, tile):
    n, p = 64, 64
    for scheme in ("ozaki2_everywhere", "repr_exact"):
        mult, needs_rep = SCHEMES[scheme]
        a, U, V, X, Yb = make_chunk(C, n, p, "mild", seed=7, representable=needs_rep)
        ref = reference(a, U, V, X, Yb)
        Y, ab, Xb, Ub, Vb, macs = pipeline(a, U, V, X, Yb, mult, tile=tile)
        per, avg = gemm_equivalents(macs, C, n, p)
        frac = tri_fraction(C, tile)
        assert avg == pytest.approx(NOMINAL_GEMMS[scheme] / 6 * frac)
        assert avg < 3.0 and frac < 1.0
        assert rel_l2(Y, ref["Y"]) < 1e-5
        assert rel_l2(ab[1:], ref["abar"][1:]) < 5e-5
        Nref = np.tril(ref["L"] * ref["Z"])
        assert rel_l2(Xb, ref["M"].T @ d64(Yb)) < 1e-5
        assert rel_l2(Ub, Nref @ d64(V)) < 1e-5
        assert rel_l2(Vb, Nref.T @ d64(U)) < 1e-5


def _illcond(rng, m, n, kappa):
    P, _ = np.linalg.qr(rng.standard_normal((m, m)))
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    k = min(m, n)
    s = np.logspace(0, -np.log10(kappa), k)
    return ((P[:, :k] * s) @ Q[:, :k].T * np.sqrt(k)).astype(f32)


@pytest.mark.parametrize("kappa", [1.0, 1e4, 1e8])
def test_extreme_condition_numbers_and_zero_weights(kappa):
    """2-norm condition numbers kappa in [1, 1e8] of the operands are irrelevant: the bounds are componentwise and the
    only amplification factor is the cancellation ratio || |M||X| || / || M X ||.  Also zero rows ("zero weights")."""
    C, n, p = 128, 64, 64
    for scheme in ("repr_exact", "ozaki2_everywhere"):
        mult, needs_rep = SCHEMES[scheme]
        rng = np.random.default_rng(17)
        U, V, X = _illcond(rng, C, n, kappa), _illcond(rng, C, n, kappa), _illcond(rng, C, p, kappa)
        Yb = rng.standard_normal((C, p)).astype(f32)
        V[5] = 0.0
        X[9] = 0.0
        U[C - 1] = 0.0
        if needs_rep:
            U, V, X, Yb = (rn_1_8_7(z) for z in (U, V, X, Yb))
        else:
            assert np.linalg.cond(d64(U[:C - 1])) > 0.5 * kappa
        a = make_decay("mild", C, rng)
        ref = reference(a, U, V, X, Yb)
        Y, ab, *_ = pipeline(a, U, V, X, Yb, mult)
        assert np.all(Y[C - 1] == 0)                                    # zero row of U gives an exactly zero output row
        cond_y = np.linalg.norm(np.abs(ref["M"]) @ np.abs(d64(X))) / np.linalg.norm(ref["Y"])
        assert cond_y < 20
        assert rel_l2(Y, ref["Y"]) < 1e-5
        assert rel_l2(ab[1:], ref["abar"][1:]) < 5e-5


def test_ragged_tiles_non_divisible_chunk_length():
    C, n, p, t = 100, 64, 64, 16                                         # 100 is not a multiple of 16
    mult, _ = SCHEMES["repr_exact"]
    a, U, V, X, Yb = make_chunk(C, n, p, "steep", seed=19, representable=True)
    ref = reference(a, U, V, X, Yb)
    Y, ab, Xb, Ub, Vb, macs = pipeline(a, U, V, X, Yb, mult, tile=t)
    Yd, abd, *_ , macs_d = pipeline(a, U, V, X, Yb, mult)
    assert sum(macs.values()) < 0.62 * sum(macs_d.values())
    assert rel_l2(Y, ref["Y"]) < 1e-5 and rel_l2(ab[1:], ref["abar"][1:]) < 5e-5
    Nref = np.tril(ref["L"] * ref["Z"])
    assert rel_l2(Xb, ref["M"].T @ d64(Yb)) < 1e-5 and rel_l2(Ub, Nref @ d64(V)) < 1e-5


# ======================================================================================
# 6. abar: deterministic rectangle bound; rowsum-colsum loses small components entirely
# ======================================================================================
@pytest.mark.parametrize("kind", PROFILES)
def test_abar_rectangle_bound_representable_regime(kind):
    C, n, p = 128, 64, 64
    a, U, V, X, Yb = make_chunk(C, n, p, kind, seed=11, representable=True)
    ref = reference(a, U, V, X, Yb)
    L = L_comp32(a)
    G = Engine().mm(U, V.T)
    Z = Engine().mm(Yb, X.T)
    W = ((L * G).astype(f32) * np.tril(Z)).astype(f32)
    S = np.cumsum(d64(a))
    D = np.abs(S[:, None] - S[None, :])
    calW = ref["L"] * (np.abs(d64(U)) @ np.abs(d64(V)).T) * (np.abs(d64(Yb)) @ np.abs(d64(X)).T)
    eps_entry = (1 + U32 * (D + 4)) * (1 + gamma32(n - 1)) * (1 + gamma32(p - 1)) * (1 + U32) ** 2 - 1
    # entrywise error of W, then accumulation of at most C-1 additions per entry
    bound = abar_rect(np.tril(eps_entry * calW)) + gamma32(C - 1) * abar_rect(np.tril((1 + eps_entry) * calW)) + 1e-36
    err = np.abs(d64(abar_rect(W)) - ref["abar"])
    assert np.all(err <= bound), float(np.max(err / bound))


def test_rowcol_destroys_small_components_rectangle_does_not():
    C, n, p = 128, 64, 64
    a, U, V, X, Yb = make_chunk(C, n, p, "spiky", seed=12, representable=True)
    ref = reference(a, U, V, X, Yb)
    L = L_comp32(a)
    W = ((L * Engine().mm(U, V.T)).astype(f32) * np.tril(Engine().mm(Yb, X.T))).astype(f32)
    spikes = np.where(a < -10)[0]
    assert len(spikes) == 3
    rect = d64(abar_rect(W))
    rowcol = d64(abar_rowcol(W))
    kappa = abar_rect(np.abs(ref["W"]))[spikes] / np.abs(ref["abar"][spikes])
    rel_rect = np.abs(rect[spikes] - ref["abar"][spikes]) / np.abs(ref["abar"][spikes])
    rel_rowcol = np.abs(rowcol[spikes] - ref["abar"][spikes]) / np.abs(ref["abar"][spikes])
    assert np.all(rel_rect < 1e-5 * np.maximum(kappa, 1.0))
    assert np.all(rel_rowcol > 1.0)                         # no correct digit at the strongly-decaying steps
    assert np.all(rel_rowcol > 1e4 * rel_rect)


# ======================================================================================
# 7. Negative results that are part of the theorem (see kills/)
# ======================================================================================
def test_rank_k_residual_correction_fails():
    """The rounding residual is spectrally flat: a rank-n/4 correction removes < half of it."""
    rng = np.random.default_rng(13)
    n = 128
    A = rng.standard_normal((n, n)).astype(f32)
    R = d64(A) - d64(rn_1_8_7(A))
    s = np.linalg.svd(R, compute_uv=False)
    k = n // 4
    assert np.sqrt(np.sum(s[k:] ** 2) / np.sum(s ** 2)) > 0.5
    assert s[0] / np.sqrt(np.mean(s ** 2)) < 2.5            # no dominant direction


def test_asymmetric_split_and_one_term_cannot_reach_1e5_on_generic_operands():
    rng = np.random.default_rng(14)
    A = rng.standard_normal((128, 128)).astype(f32)
    B = rng.standard_normal((128, 128)).astype(f32)
    exact = d64(A) @ d64(B)
    for prod in (prod_1term, prod_asym2):
        assert rel_l2(prod(Engine(), A, B), exact) > 1e-3
    assert rel_l2(prod_sym2(Engine(), A, B), exact) < 1e-5


# ======================================================================================
# 8. Complexity / crossover model  (Gate 3)
# ======================================================================================
def complexity_model(N, C=256, n=64, p=64, H=64, Gr=8, tile=16, bytes_per=4):
    """Intra-chunk contractions for a length-N sequence cut into chunks of length C (H heads, Gr groups sharing U,V).
    MACs are multiply-accumulates on the engine; workspace is the peak transient of one chunk (chunks serial);
    wire scalars are the chunk-boundary states/costates exchanged if consecutive chunks live on different shards."""
    C_eff = min(C, N)
    Q = math.ceil(N / C_eff)
    dense = {"F1": Gr * n * C_eff ** 2, "F2": H * p * C_eff ** 2, "B1": H * p * C_eff ** 2,
             "B2": H * p * C_eff ** 2, "B3": Gr * n * C_eff ** 2, "B4": Gr * n * C_eff ** 2}
    mult = {
        "one_term": dict(F1=1, F2=1, B1=1, B2=1, B3=1, B4=1),
        "ozaki2_everywhere": dict(F1=3, F2=3, B1=3, B2=3, B3=3, B4=3),
        "generic_selective": dict(F1=3, F2=3, B1=3, B2=1, B3=1, B4=1),
        "repr_exact": dict(F1=1, F2=2, B1=1, B2=2, B3=2, B4=2),
        "repr_selective": dict(F1=1, F2=2, B1=1, B2=1, B3=1, B4=1),
    }
    use_tile = tile is not None and C_eff >= 2 * tile and C_eff % tile == 0      # crossover guard: else dense
    frac = tri_fraction(C_eff, tile) if use_tile else 1.0
    out = {"N": N, "C": C_eff, "Q": Q, "n": n, "p": p, "H": H, "Gr": Gr, "tile": tile if use_tile else None,
           "tri_fraction": frac, "schemes": {}}
    base_macs = Q * sum(dense.values())
    for name, m in mult.items():
        macs_dense = Q * sum(m[k] * dense[k] for k in dense)
        macs_tri = macs_dense * frac
        slices = 2 if name != "one_term" else 1
        # peak transient per chunk: G (Gr C^2) + M, Z, W-in-place (2 H C^2) + operand slices of M or N (slices-1) H C^2
        work = (Gr + 2 * H + (slices - 1) * H) * C_eff ** 2 * bytes_per
        out["schemes"][name] = {
            "macs_dense": int(macs_dense), "macs_tiled": int(round(macs_tri)),
            "gemm_equiv_per_contraction_dense": sum(m.values()) / 6,
            "gemm_equiv_per_contraction_tiled": sum(m.values()) / 6 * frac,
            "flops_tiled": int(round(2 * macs_tri)),
            "peak_workspace_bytes": int(work),
            "wire_scalars_fwd_plus_bwd": int(2 * (Q - 1) * H * n * p),
            "cost_ratio_vs_ozaki2_dense": macs_tri / (3 * base_macs),
        }
    return out


def build_table():
    return {"model": "THM-A1 intra-chunk engine MACs; see theorem doc section 7",
            "rows": [complexity_model(N) for N in SIZES],
            "rows_C64": [complexity_model(N, C=64) for N in SIZES]}


def test_complexity_table_and_crossover_guard():
    table = build_table()
    for rows in (table["rows"], table["rows_C64"]):
        for row in rows:
            oz = row["schemes"]["ozaki2_everywhere"]
            for name, s in row["schemes"].items():
                # zero regression against the 3-GEMM Ozaki-2 baseline at every N (incl. N = 1024)
                assert s["macs_tiled"] <= oz["macs_dense"]
                assert s["macs_tiled"] <= s["macs_dense"]
            assert row["schemes"]["repr_exact"]["gemm_equiv_per_contraction_dense"] < 3
            assert row["schemes"]["ozaki2_everywhere"]["gemm_equiv_per_contraction_tiled"] < 3
    # guard: chunks too short for tiling fall back to dense, never worse
    tiny = complexity_model(24, C=24, tile=16)
    assert tiny["tile"] is None and tiny["tri_fraction"] == 1.0
    short = complexity_model(100, C=256)
    assert short["C"] == 100 and short["Q"] == 1 and short["tile"] is None
    # MAC model agrees with the instrumented engine on one chunk (H = Gr = 1)
    C, n, p, t = 64, 64, 64, 16
    a, U, V, X, Yb = make_chunk(C, n, p, "mild", seed=3, representable=True)
    *_, macs = pipeline(a, U, V, X, Yb, SCHEMES["repr_exact"][0], tile=t)
    model = complexity_model(C, C=C, n=n, p=p, H=1, Gr=1, tile=t)["schemes"]["repr_exact"]
    assert sum(macs.values()) == model["macs_tiled"]
    if JSON_PATH.exists():
        assert json.loads(JSON_PATH.read_text()) == json.loads(json.dumps(table))


if __name__ == "__main__":
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(build_table(), indent=1) + "\n")
    print("wrote", JSON_PATH)
