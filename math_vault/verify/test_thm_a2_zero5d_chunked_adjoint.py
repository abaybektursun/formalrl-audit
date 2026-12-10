"""
Gate-2 machine verification for THM-A2 (theorems/THM-A2-zero5d-chunked-adjoint.md).

Chunked 1-semiseparable scan with interior resets
    gamma_t = (1 - r_t) exp(a_t),   H_t = gamma_t H_{t-1} + b_t x_t^T,   y_t = H_t^T c_t
and its exact reverse-mode adjoint computed chunk by chunk from the inputs, the output cotangent and
(at most) the Q-1 boundary states -- no C x C (5-D) tensor is retained between forward and backward.

Run:  python -m pytest verify/test_thm_a2_zero5d_chunked_adjoint.py -q
      python verify/test_thm_a2_zero5d_chunked_adjoint.py      # regenerates the complexity JSON
"""
from __future__ import annotations

import itertools
import json
import math
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from float_formats import matmul_1_8_7_acc32, rn_1_8_7  # noqa: E402

JSON_PATH = ROOT / "benchmarks" / "a2_zero5d" / "thm_a2_complexity.json"
SIZES = (1024, 2048, 4096, 8192, 16384, 32768)
f32 = np.float32
U8 = 2.0 ** -8
U32 = 2.0 ** -24


# ======================================================================================
# Kernels (dtype generic: float64, complex128 for complex-step, float32 for the engine model)
# ======================================================================================
def prep(a, r):
    """(a_tilde, r_bool): a_tilde = a off resets and 0 on resets; a = -inf is a reset."""
    a = np.asarray(a)
    r = np.asarray(r).astype(bool) | (np.real(a) == -np.inf)
    return np.where(r, 0, a).astype(a.dtype), r


def gammas(a, r):
    at, rb = prep(a, r)
    return np.where(rb, 0, np.exp(at)).astype(at.dtype)


def L_ext(a, r, method="direct"):
    """(C+1) x (C+1) extended decay matrix, index 0 = carry-in slot:
    Lx[i, j] = [i >= j][sig_i == sig_j] exp(S_i - S_j),  S = prefix sums of a_tilde, sig = reset counter.
    'direct' forms S_i - S_j = sum_{k=j+1..i} a_tilde_k by summation, 'diff' by subtracting prefix sums."""
    at, rb = prep(a, r)
    C = at.shape[0]
    sig = np.concatenate(([0], np.cumsum(rb)))
    idx = np.arange(C + 1)
    mask = (idx[:, None] >= idx[None, :]) & (sig[:, None] == sig[None, :])
    ax = np.concatenate((np.zeros(1, at.dtype), at))
    if method == "diff":
        S = np.cumsum(ax)
        D = S[:, None] - S[None, :]
    else:
        D = np.cumsum(np.where(idx[:, None] > idx[None, :], ax[:, None], np.zeros(1, at.dtype)), axis=0)
    return np.where(mask, np.exp(np.where(mask, D, 0)), 0).astype(at.dtype)


def d_le(a, r):
    """Carry vectors from O(C) work, no C x C matrix: d_i = L_{i,s-1}, le_j = L_{e,j}."""
    at, rb = prep(a, r)
    sig = np.cumsum(rb)
    S = np.cumsum(at)
    Dl = np.concatenate((np.cumsum(at[:0:-1])[::-1], np.zeros(1, at.dtype)))
    md, ml = sig == 0, sig == sig[-1]
    d = np.where(md, np.exp(np.where(md, S, 0)), 0).astype(at.dtype)
    le = np.where(ml, np.exp(np.where(ml, Dl, 0)), 0).astype(at.dtype)
    return d, le


def rect_sum(W):
    """out[k] = sum_{i >= k > j} W[i, j]; only the needed entries are added."""
    V = np.cumsum(np.tril(W, -1)[::-1], axis=0)[::-1]
    return np.tril(V, -1).sum(axis=1)


def suffix_cumsum(v):
    return np.cumsum(v[::-1])[::-1]


def excl_prefix_cumsum(v):
    return np.concatenate((np.zeros(1, v.dtype), np.cumsum(v)[:-1]))


def forward_seq(a, r, B, C, X, H0=None, return_states=False):
    T, n = B.shape
    p = X.shape[1]
    g = gammas(a, r)
    dt = np.result_type(g, B, C, X, *( [H0] if H0 is not None else []))
    H = np.zeros((n, p), dt) if H0 is None else np.asarray(H0).astype(dt)
    Y = np.zeros((T, p), dt)
    Hall = np.zeros((T + 1, n, p), dt)
    Hall[0] = H
    for t in range(T):
        H = g[t] * H + np.outer(B[t], X[t])
        Y[t] = H.T @ C[t]
        Hall[t + 1] = H
    return (Y, H, Hall) if return_states else (Y, H)


def adjoint_seq(a, r, B, C, X, Ybar, H0=None, Phi=None):
    """Costate recursion on ALL stored states (definition of the adjoint; reference only)."""
    T, n = B.shape
    p = X.shape[1]
    g = gammas(a, r)
    _, _, Hall = forward_seq(a, r, B, C, X, H0, return_states=True)
    K = np.zeros((n, p), Hall.dtype) if Phi is None else np.asarray(Phi).astype(Hall.dtype)
    out = dict(abar=np.zeros(T, Hall.dtype), Bbar=np.zeros((T, n), Hall.dtype), Cbar=np.zeros((T, n), Hall.dtype),
               Xbar=np.zeros((T, p), Hall.dtype))
    for t in range(T - 1, -1, -1):
        Lam = K + np.outer(C[t], Ybar[t])
        out["Cbar"][t] = Hall[t + 1] @ Ybar[t]
        out["Bbar"][t] = Lam @ X[t]
        out["Xbar"][t] = Lam.T @ B[t]
        out["abar"][t] = g[t] * np.sum(Lam * Hall[t])
        K = g[t] * Lam
    out["H0bar"] = K
    return out


def chunk_forward(a, r, B, C, X, Hin, mm=np.matmul, method="direct"):
    """Y = (L o C B^T) X + diag(d) C Hin,   Hout = delta Hin + B^T diag(le) X."""
    Lx = L_ext(a, r, method)
    L, d, le = Lx[1:, 1:], Lx[1:, 0], Lx[-1, 1:]
    Y = mm(L * mm(C, B.T), X) + d[:, None] * mm(C, Hin)
    Hout = d[-1] * Hin + mm(B.T, le[:, None] * X)
    return Y, Hout


def chunk_backward(a, r, B, C, X, Ybar, Hin, Lin, mm=np.matmul, method="direct", abar_form="rect"):
    """Exact adjoint of one chunk from that chunk's (a, r, B, C, X, Ybar) and the two n x p carries Hin, Lin.
    Returns abar, Bbar, Cbar, Xbar and the carry-out costate Lout (the Lin of the previous chunk)."""
    Lx = L_ext(a, r, method)
    L, d, le = Lx[1:, 1:], Lx[1:, 0], Lx[-1, 1:]
    G = mm(C, B.T)
    Z = mm(Ybar, X.T)
    M = L * G
    N = L * Z
    W = M * Z
    YH = mm(Ybar, Hin.T)
    XL = mm(X, Lin.T)
    Xbar = mm(M.T, Ybar) + le[:, None] * mm(B, Lin)
    Cbar = mm(N, B) + d[:, None] * YH
    Bbar = mm(N.T, C) + le[:, None] * XL
    wH = d * np.sum(C * YH, axis=1)
    wL = le * np.sum(B * XL, axis=1)
    if abar_form == "rect":
        abar = rect_sum(W) + suffix_cumsum(wH) + excl_prefix_cumsum(wL) + d[-1] * np.sum(Lin * Hin)
    else:                                   # "rowcol": autodiff form, adds and subtracts the triangle {i >= j >= k}
        lin_he = d[-1] * np.sum(Lin * Hin) + np.sum(wL)
        abar = suffix_cumsum(W.sum(1) - W.sum(0) + wH - wL) + lin_he
    Lout = mm(C.T, d[:, None] * Ybar) + d[-1] * Lin
    return abar, Bbar, Cbar, Xbar, Lout


def make_boundaries(T, C):
    return list(range(0, T, C)) + [T]


def forward_chunked(a, r, B, C, X, bounds, H0=None, mm=np.matmul, method="direct"):
    """Returns Y, Hb (Hb[q] = carry-in state of chunk q; Hb[0] = H0) and H_T."""
    T, n = B.shape
    p = X.shape[1]
    Q = len(bounds) - 1
    dt = np.result_type(a, B, C, X, *( [H0] if H0 is not None else []))
    H = np.zeros((n, p), dt) if H0 is None else np.asarray(H0).astype(dt)
    Y = np.zeros((T, p), dt)
    Hb = np.zeros((Q, n, p), dt)
    for q in range(Q):
        s, e = bounds[q], bounds[q + 1]
        Hb[q] = H
        Y[s:e], H = chunk_forward(a[s:e], r[s:e], B[s:e], C[s:e], X[s:e], H, mm, method)
    return Y, Hb, H


def adjoint_chunked(a, r, B, C, X, Ybar, bounds, Hb, Phi=None, mm=np.matmul, method="direct", abar_form="rect"):
    """Scheme (ii): consumes the inputs, Ybar and the boundary states only."""
    T, n = B.shape
    p = X.shape[1]
    Q = len(bounds) - 1
    dt = np.result_type(Hb, Ybar, a)
    Lin = np.zeros((n, p), dt) if Phi is None else np.asarray(Phi).astype(dt)
    out = dict(abar=np.zeros(T, dt), Bbar=np.zeros((T, n), dt), Cbar=np.zeros((T, n), dt), Xbar=np.zeros((T, p), dt))
    for q in range(Q - 1, -1, -1):
        s, e = bounds[q], bounds[q + 1]
        out["abar"][s:e], out["Bbar"][s:e], out["Cbar"][s:e], out["Xbar"][s:e], Lin = chunk_backward(
            a[s:e], r[s:e], B[s:e], C[s:e], X[s:e], Ybar[s:e], Hb[q], Lin, mm, method, abar_form)
    out["H0bar"] = Lin
    return out


def transfer(a, r, B, X, mm=np.matmul):
    """Chunk transfer element (delta, R): H_out = delta H_in + R.  O(C) vectors and one n x C x p GEMM."""
    d, le = d_le(a, r)
    return d[-1], mm(B.T, le[:, None] * X)


def compose(later, earlier):
    """(d2, R2) o (d1, R1) = (d2 d1, d2 R1 + R2): associative, identity (1, 0)."""
    return later[0] * earlier[0], later[0] * earlier[1] + later[1]


def boundary_states(a, r, B, X, bounds, H0=None, mm=np.matmul):
    T, n = B.shape
    p = X.shape[1]
    Q = len(bounds) - 1
    dt = np.result_type(a, B, X, *( [H0] if H0 is not None else []))
    H = np.zeros((n, p), dt) if H0 is None else np.asarray(H0).astype(dt)
    Hb = np.zeros((Q, n, p), dt)
    for q in range(Q):
        s, e = bounds[q], bounds[q + 1]
        Hb[q] = H
        delta, R = transfer(a[s:e], r[s:e], B[s:e], X[s:e], mm)
        H = delta * H + R
    return Hb, H


def boundary_costates(a, r, C, Ybar, bounds, Phi=None, mm=np.matmul):
    T, n = C.shape
    p = Ybar.shape[1]
    Q = len(bounds) - 1
    dt = np.result_type(a, C, Ybar, *( [Phi] if Phi is not None else []))
    Lin = np.zeros((n, p), dt) if Phi is None else np.asarray(Phi).astype(dt)
    Lb = np.zeros((Q, n, p), dt)
    for q in range(Q - 1, -1, -1):
        s, e = bounds[q], bounds[q + 1]
        Lb[q] = Lin
        d, _ = d_le(a[s:e], r[s:e])
        Lin = mm(C[s:e].T, d[:, None] * Ybar[s:e]) + d[-1] * Lin
    return Lb, Lin


class Meter:
    def __init__(self):
        self.retained = 0          # scalars held between the end of the forward and the start of the backward
        self.peak_transient = 0    # extra n x p states alive at once during the backward
        self.recomputed_chunks = 0


def adjoint_checkpointed(a, r, B, C, X, Ybar, bounds, k, H0=None, Phi=None, meter=None):
    """Checkpoint every k-th boundary state in the forward (k = 1: scheme (ii); k >= Q: scheme (iii), nothing retained);
    the others are recomputed segment by segment with the C x C-free transfer recurrence."""
    T, n = B.shape
    p = X.shape[1]
    Q = len(bounds) - 1
    Hb_all, _ = boundary_states(a, r, B, X, bounds, H0)          # stands for the forward pass
    ckpt = {q: Hb_all[q].copy() for q in range(0, Q, k)}
    if H0 is None:
        ckpt[0] = np.zeros((n, p), Hb_all.dtype)
    del Hb_all
    if meter:
        meter.retained = (len(ckpt) - 1) * n * p                # ckpt[0] = H0 is an input
    dt = np.result_type(ckpt[0], Ybar)
    Lin = np.zeros((n, p), dt) if Phi is None else np.asarray(Phi).astype(dt)
    out = dict(abar=np.zeros(T, dt), Bbar=np.zeros((T, n), dt), Cbar=np.zeros((T, n), dt), Xbar=np.zeros((T, p), dt))
    for q0 in sorted(ckpt, reverse=True):
        q1 = min(q0 + k, Q)
        seg = [ckpt[q0]]
        for q in range(q0, q1 - 1):                              # recompute carry-ins of chunks q0+1 .. q1-1
            s, e = bounds[q], bounds[q + 1]
            delta, R = transfer(a[s:e], r[s:e], B[s:e], X[s:e])
            seg.append(delta * seg[-1] + R)
            if meter:
                meter.recomputed_chunks += 1
        if meter:
            meter.peak_transient = max(meter.peak_transient, (len(seg) - 1) * n * p)
        for q in range(q1 - 1, q0 - 1, -1):
            s, e = bounds[q], bounds[q + 1]
            out["abar"][s:e], out["Bbar"][s:e], out["Cbar"][s:e], out["Xbar"][s:e], Lin = chunk_backward(
                a[s:e], r[s:e], B[s:e], C[s:e], X[s:e], Ybar[s:e], seg[q - q0], Lin)
    out["H0bar"] = Lin
    return out


# --------------------------------------------------------------------------------------
# Scheme (i): explicit reverse-mode tape of the chunked einsum (what autodiff retains)
# --------------------------------------------------------------------------------------
def tape_forward(a, r, B, C, X, bounds, H0):
    H = H0
    Y = np.zeros((B.shape[0], X.shape[1]))
    tape = []
    for q in range(len(bounds) - 1):
        s, e = bounds[q], bounds[q + 1]
        Lx = L_ext(a[s:e], r[s:e])
        L, d, le = Lx[1:, 1:], Lx[1:, 0], Lx[-1, 1:]
        G = C[s:e] @ B[s:e].T
        M = L * G
        Uc = C[s:e] @ H
        V = le[:, None] * X[s:e]
        Y[s:e] = M @ X[s:e] + d[:, None] * Uc
        tape.append(dict(L=L, d=d, le=le, G=G, M=M, U=Uc, V=V, Hin=H))
        H = d[-1] * H + B[s:e].T @ V
    return Y, H, tape


def tape_backward(tape, B, C, X, Ybar, bounds, Phi):
    T, n = B.shape
    p = X.shape[1]
    Lin = Phi
    out = dict(abar=np.zeros(T), Bbar=np.zeros((T, n)), Cbar=np.zeros((T, n)), Xbar=np.zeros((T, p)))
    for q in range(len(bounds) - 2, -1, -1):
        s, e = bounds[q], bounds[q + 1]
        t = tape[q]
        Mbar = Ybar[s:e] @ X[s:e].T
        Vbar = B[s:e] @ Lin
        out["Xbar"][s:e] = t["M"].T @ Ybar[s:e] + t["le"][:, None] * Vbar
        Gbar = Mbar * t["L"]
        Lbar = Mbar * t["G"]
        Ubar = t["d"][:, None] * Ybar[s:e]
        out["Cbar"][s:e] = Gbar @ B[s:e] + Ubar @ t["Hin"].T
        out["Bbar"][s:e] = Gbar.T @ C[s:e] + t["V"] @ Lin.T
        dbar = np.sum(t["U"] * Ybar[s:e], axis=1)
        dbar[-1] += np.sum(Lin * t["Hin"])
        lebar = np.sum(X[s:e] * Vbar, axis=1)
        Wl = np.tril(Lbar * t["L"])
        Sbar = Wl.sum(1) - Wl.sum(0) + t["d"] * dbar - t["le"] * lebar
        Sbar[-1] += np.sum(t["le"] * lebar)
        out["abar"][s:e] = suffix_cumsum(Sbar)
        Lin = C[s:e].T @ Ubar + t["d"][-1] * Lin
    out["H0bar"] = Lin
    return out


# ======================================================================================
# Data
# ======================================================================================
def make_seq(T, n, p, seed, decay="mild", resets=(), reset_prob=0.0, zero_frac=0.0, kappa=1.0):
    rng = np.random.default_rng(seed)
    if decay == "mild":
        a = -rng.uniform(0, 0.25, T)
    elif decay == "steep":
        a = -rng.uniform(0.5, 2.0, T)                       # about -80 per 64 steps
    elif decay == "zero":
        a = np.zeros(T)
    elif decay == "growing":
        a = rng.uniform(-0.3, 0.1, T)                       # nothing in the algebra needs a <= 0
    elif decay == "underflow":
        a = np.full(T, -700.0)
    elif decay == "hard":
        a = -rng.uniform(0, 0.25, T)
        a[rng.choice(T, 8, replace=False)] = -700.0
        a[rng.choice(T, 4, replace=False)] = -800.0         # exp underflows to exactly 0 in binary64
        a[rng.choice(T, 2, replace=False)] = -np.inf        # hard reset written as a decay
    else:
        raise ValueError(decay)
    r = np.zeros(T, bool)
    r[list(resets)] = True
    if reset_prob:
        r |= rng.random(T) < reset_prob
    B, C, X, Yb = (rng.standard_normal((T, n)), rng.standard_normal((T, n)), rng.standard_normal((T, p)),
                   rng.standard_normal((T, p)))
    if zero_frac:
        B[rng.random(T) < zero_frac] = 0.0
        C[rng.random(T) < zero_frac / 2] = 0.0
        X[rng.random(T) < zero_frac / 2] = 0.0
    if kappa > 1:                                           # badly scaled rows / columns, condition number kappa
        B = B * np.logspace(0, np.log10(kappa), n)[None, :] * 10 ** rng.uniform(-2, 2, (T, 1))
        C = C * np.logspace(0, -np.log10(kappa), n)[rng.permutation(n)][None, :]
        X = X * np.logspace(0, np.log10(kappa) / 2, p)[None, :]
    H0, Phi = rng.standard_normal((n, p)), rng.standard_normal((n, p))
    return dict(a=a, r=r, B=B, C=C, X=X, Ybar=Yb, H0=H0, Phi=Phi)


def nrel(got, ref):
    return float(np.max(np.abs(got - ref)) / max(float(np.max(np.abs(ref))), 1e-290)) if np.size(ref) else 0.0


KEYS = ("abar", "Bbar", "Cbar", "Xbar", "H0bar")


def worst(got, ref):
    return max(nrel(got[k], ref[k]) for k in KEYS)


def loss_seq(D):
    Y, HT = forward_seq(D["a"], D["r"], D["B"], D["C"], D["X"], D["H0"])
    return np.sum(D["Ybar"] * Y) + np.sum(D["Phi"] * HT)


IN2BAR = dict(a="abar", B="Bbar", C="Cbar", X="Xbar", H0="H0bar")


def complex_step(D, key, V, h=1e-30):
    Dc = dict(D)
    Dc[key] = D[key].astype(np.complex128) + 1j * h * V
    return float(np.imag(loss_seq(Dc)) / h)


# T = 100, C = 24: T is not divisible by C; chunk boundaries at 24, 48, 72, 96 (0-based step index of a chunk's first step)
SCENARIOS = {
    "generic": dict(decay="mild", reset_prob=0.05),
    "reset_at_chunk_first_step": dict(decay="mild", resets=(24, 72)),
    "reset_at_chunk_last_step": dict(decay="mild", resets=(23, 47, 99)),
    "resets_straddling_boundary": dict(decay="mild", resets=(22, 23, 24, 25, 47, 48)),
    "three_consecutive": dict(decay="mild", resets=(50, 51, 52)),
    "reset_at_step_1": dict(decay="mild", resets=(0,)),
    "reset_every_step": dict(decay="mild", resets=tuple(range(100))),
    "no_reset_no_decay": dict(decay="zero"),
    "no_decay_with_resets": dict(decay="zero", reset_prob=0.1),
    "growing": dict(decay="growing", reset_prob=0.03),
    "steep_minus80_per_chunk": dict(decay="steep", reset_prob=0.03),
    "underflow_a_minus700": dict(decay="underflow"),
    "hard_steps_and_minus_inf": dict(decay="hard", reset_prob=0.02),
    "zero_weights": dict(decay="mild", reset_prob=0.05, zero_frac=0.5),
    "kappa_1e4": dict(decay="mild", reset_prob=0.05, kappa=1e4),
    "kappa_1e8": dict(decay="mild", reset_prob=0.05, kappa=1e8),
}


# ======================================================================================
# 1. Log-domain representation with resets (Theorem 1)
# ======================================================================================
@pytest.mark.parametrize("method", ["direct", "diff"])
def test_log_domain_reset_representation(method):
    rng = np.random.default_rng(0)
    for trial in range(40):
        C = int(rng.integers(1, 30))
        a = -rng.uniform(0, 2, C)
        r = rng.random(C) < rng.choice([0.0, 0.1, 0.5, 1.0])
        if trial % 5 == 0 and C > 2:
            a[rng.integers(0, C)] = -np.inf
        g = gammas(a, r)
        ref = np.zeros((C + 1, C + 1))
        for i in range(C + 1):
            for j in range(i + 1):
                ref[i, j] = np.prod(g[j:i])                # prod_{k=j+1..i} gamma_k  (g is 0-based: g[k-1])
        Lx = L_ext(a, r, method)
        assert np.all(np.isfinite(Lx))
        assert np.max(np.abs(Lx - ref)) < 1e-13
        assert np.all(Lx[ref == 0] == 0)                   # exact zeros across resets, no (-inf) - (-inf)
        d, le = d_le(a, r)
        assert np.max(np.abs(d - ref[1:, 0])) < 1e-13 and np.max(np.abs(le - ref[-1, 1:])) < 1e-13


# ======================================================================================
# 2. Chunked forward == sequential; chunked adjoint == costate recursion == complex-step
# ======================================================================================
@pytest.mark.parametrize("name", list(SCENARIOS))
def test_chunked_forward_and_adjoint_match_sequential_and_complex_step(name):
    T, Cl, n, p = 100, 24, 4, 3
    D = make_seq(T, n, p, seed=list(SCENARIOS).index(name), **SCENARIOS[name])
    bounds = make_boundaries(T, Cl)
    args = (D["a"], D["r"], D["B"], D["C"], D["X"])
    Yref, HTref = forward_seq(*args, D["H0"])
    Y, Hb, HT = forward_chunked(*args, bounds, D["H0"])
    assert nrel(Y, Yref) < 1e-11 and nrel(HT, HTref) < 1e-11
    ref = adjoint_seq(*args, D["Ybar"], D["H0"], D["Phi"])
    got = adjoint_chunked(*args, D["Ybar"], bounds, Hb, D["Phi"])
    assert worst(got, ref) < 1e-11, {k: nrel(got[k], ref[k]) for k in KEYS}
    rb = prep(D["a"], D["r"])[1]
    assert np.all(got["abar"][rb] == 0.0)                  # exactly zero at resets, term by term
    # zero-retention scheme and the "diff" construction of L give the same cotangents
    got3 = adjoint_checkpointed(*args, D["Ybar"], bounds, k=10 ** 9, H0=D["H0"], Phi=D["Phi"])
    assert worst(got3, ref) < 1e-11
    gotd = adjoint_chunked(*args, D["Ybar"], bounds, Hb, D["Phi"], method="diff")
    assert worst(gotd, ref) < (1e-9 if name in ("underflow_a_minus700", "hard_steps_and_minus_inf") else 1e-11)
    # directional complex-step derivatives of the sequential definition
    rng = np.random.default_rng(99)
    for key, bar in IN2BAR.items():
        scale = max(float(np.linalg.norm(got[bar])), 1e-290)
        for _ in range(2):
            V = rng.standard_normal(D[key].shape)
            V /= np.linalg.norm(V)
            assert abs(complex_step(D, key, V) - float(np.sum(got[bar] * V))) < 1e-11 * scale, (name, key)


def test_adjoint_every_coordinate_complex_step():
    """All T(1 + 2n + p) + np partial derivatives, resets inside chunks and on both sides of a chunk boundary."""
    T, n, p = 23, 3, 2
    D = make_seq(T, n, p, seed=7, decay="mild", resets=(4, 5, 11, 12, 17))
    bounds = [0, 5, 6, 12, 18, 23]
    args = (D["a"], D["r"], D["B"], D["C"], D["X"])
    _, Hb, _ = forward_chunked(*args, bounds, D["H0"])
    got = adjoint_chunked(*args, D["Ybar"], bounds, Hb, D["Phi"])
    worst_err = 0.0
    for key, bar in IN2BAR.items():
        scale = max(1.0, float(np.max(np.abs(got[bar]))))
        for flat in range(D[key].size):
            V = np.zeros(D[key].size)
            V[flat] = 1.0
            worst_err = max(worst_err, abs(complex_step(D, key, V.reshape(D[key].shape)) - got[bar].flat[flat]) / scale)
    assert worst_err < 1e-12, worst_err
    assert np.all(got["abar"][D["r"]] == 0.0)


def test_exhaustive_reset_patterns_times_chunkings():
    """Every reset pattern (2^T) x every chunking (2^(T-1)) for T = 6: 2048 cases, nonzero H0 and Phi."""
    T, n, p = 6, 2, 2
    D = make_seq(T, n, p, seed=3, decay="steep")
    worst_err = 0.0
    for rbits in itertools.product([False, True], repeat=T):
        r = np.array(rbits)
        args = (D["a"], r, D["B"], D["C"], D["X"])
        Yref, HTref = forward_seq(*args, D["H0"])
        ref = adjoint_seq(*args, D["Ybar"], D["H0"], D["Phi"])
        for cuts in itertools.product([False, True], repeat=T - 1):
            bounds = [0] + [i + 1 for i, c in enumerate(cuts) if c] + [T]
            Y, Hb, HT = forward_chunked(*args, bounds, D["H0"])
            got = adjoint_chunked(*args, D["Ybar"], bounds, Hb, D["Phi"])
            worst_err = max(worst_err, nrel(Y, Yref), nrel(HT, HTref), worst(got, ref))
            assert np.all(got["abar"][r] == 0.0)
    assert worst_err < 1e-12, worst_err


@pytest.mark.parametrize("Cl", [1, 7, 64, 100, 1000])
def test_ragged_and_degenerate_chunk_lengths(Cl):
    T, n, p = 100, 5, 4
    D = make_seq(T, n, p, seed=11, decay="mild", reset_prob=0.08)
    args = (D["a"], D["r"], D["B"], D["C"], D["X"])
    ref = adjoint_seq(*args, D["Ybar"], D["H0"], D["Phi"])
    rng = np.random.default_rng(Cl)
    ragged = [0] + sorted(rng.choice(np.arange(1, T), 9, replace=False).tolist()) + [T]
    for bounds in (make_boundaries(T, Cl), ragged):
        Y, Hb, HT = forward_chunked(*args, bounds, D["H0"])
        assert nrel(Y, forward_seq(*args, D["H0"])[0]) < 1e-12
        assert worst(adjoint_chunked(*args, D["Ybar"], bounds, Hb, D["Phi"]), ref) < 1e-12


# ======================================================================================
# 3. Chunk locality, carry-out costate, transfer monoid, conservation law
# ======================================================================================
def test_chunk_locality_and_transfer_monoid():
    T, Cl, n, p = 100, 24, 4, 3
    D = make_seq(T, n, p, seed=21, decay="mild", resets=(23, 24, 60))
    bounds = make_boundaries(T, Cl)
    Q = len(bounds) - 1
    args = (D["a"], D["r"], D["B"], D["C"], D["X"])
    _, _, Hall = forward_seq(*args, D["H0"], return_states=True)
    ref = adjoint_seq(*args, D["Ybar"], D["H0"], D["Phi"])
    # boundary states / costates from the scalar-coefficient scans: no C x C tensor is ever formed
    Hb, HT = boundary_states(D["a"], D["r"], D["B"], D["X"], bounds, D["H0"])
    Lb, H0bar = boundary_costates(D["a"], D["r"], D["C"], D["Ybar"], bounds, D["Phi"])
    assert max(nrel(Hb[q], Hall[bounds[q]]) for q in range(Q)) < 1e-12 and nrel(HT, Hall[T]) < 1e-12
    assert nrel(H0bar, ref["H0bar"]) < 1e-12
    # given (Hin, Lin) every chunk is independent of all the others: process them in a scrambled order
    order = np.random.default_rng(0).permutation(Q)
    for q in order:
        s, e = bounds[q], bounds[q + 1]
        ab, Bb, Cb, Xb, Lout = chunk_backward(D["a"][s:e], D["r"][s:e], D["B"][s:e], D["C"][s:e], D["X"][s:e],
                                              D["Ybar"][s:e], Hb[q], Lb[q])
        assert max(nrel(ab, ref["abar"][s:e]), nrel(Bb, ref["Bbar"][s:e]), nrel(Cb, ref["Cbar"][s:e]),
                   nrel(Xb, ref["Xbar"][s:e])) < 1e-11
        assert nrel(Lout, Lb[q - 1] if q > 0 else ref["H0bar"]) < 1e-12
    # monoid: associativity, identity, any bracketing (here a balanced tree) gives the same boundary state
    els = [transfer(D["a"][bounds[q]:bounds[q + 1]], D["r"][bounds[q]:bounds[q + 1]], D["B"][bounds[q]:bounds[q + 1]],
                    D["X"][bounds[q]:bounds[q + 1]]) for q in range(Q)]
    e1, e2, e3 = els[0], els[1], els[2]
    left, right = compose(compose(e3, e2), e1), compose(e3, compose(e2, e1))
    assert abs(left[0] - right[0]) < 1e-15 and np.max(np.abs(left[1] - right[1])) < 1e-13
    ident = (1.0, np.zeros((n, p)))
    assert np.array_equal(compose(e1, ident)[1], e1[1]) and np.array_equal(compose(ident, e1)[1], e1[1])

    def tree(lo, hi):
        if hi - lo == 1:
            return els[lo]
        mid = (lo + hi) // 2
        return compose(tree(mid, hi), tree(lo, mid))

    delta, R = tree(0, Q)
    assert nrel(delta * D["H0"] + R, Hall[T]) < 1e-12
    # a reset inside a chunk makes its transfer scalar exactly 0: the chunk is a free checkpoint
    assert els[0][0] == 0.0 and els[1][0] == 0.0 and els[2][0] == 0.0 and els[3][0] != 0.0


def test_conservation_law_and_euler_identities():
    T, n, p = 60, 4, 3
    D = make_seq(T, n, p, seed=31, decay="mild", reset_prob=0.1)
    args = (D["a"], D["r"], D["B"], D["C"], D["X"])
    Y, HT = forward_seq(*args, D["H0"])
    ref = adjoint_seq(*args, D["Ybar"], D["H0"], D["Phi"])
    yy = np.sum(Y * D["Ybar"], 1)
    xx = np.sum(D["X"] * ref["Xbar"], 1)
    ab_next = np.append(ref["abar"][1:], np.sum(D["Phi"] * HT))
    assert np.max(np.abs(ref["abar"] - ab_next - (yy - xx))) < 1e-11      # abar_t - abar_{t+1} = <y,ybar> - <x,xbar>
    assert np.max(np.abs(np.sum(D["B"] * ref["Bbar"], 1) - xx)) < 1e-11   # <b_t, bbar_t> = <x_t, xbar_t>
    assert np.max(np.abs(np.sum(D["C"] * ref["Cbar"], 1) - yy)) < 1e-11   # <c_t, cbar_t> = <y_t, ybar_t>


def test_rectangle_form_is_exactly_zero_at_resets_autodiff_form_is_not():
    T, Cl, n, p = 128, 64, 8, 8
    D = make_seq(T, n, p, seed=41, decay="mild", resets=(10, 63, 64, 100))
    bounds = make_boundaries(T, Cl)
    args = (D["a"], D["r"], D["B"], D["C"], D["X"])
    for dt in (np.float64, f32):
        cast = [np.asarray(v).astype(dt) if v.dtype != bool else v for v in args]
        Yb, H0, Phi = D["Ybar"].astype(dt), D["H0"].astype(dt), D["Phi"].astype(dt)
        _, Hb, _ = forward_chunked(*cast, bounds, H0)
        rect = adjoint_chunked(*cast, Yb, bounds, Hb, Phi, abar_form="rect")["abar"]
        rowcol = adjoint_chunked(*cast, Yb, bounds, Hb, Phi, abar_form="rowcol")["abar"]
        assert rect.dtype == dt and np.all(rect[D["r"]] == 0.0)
        floor = 1e-15 if dt is np.float64 else 1e-7
        assert np.max(np.abs(rowcol[D["r"]])) > floor                    # rounding residue of the cancelled triangle
        ref = adjoint_seq(*args, D["Ybar"], D["H0"], D["Phi"])["abar"]
        assert nrel(rect, ref) < (1e-12 if dt is np.float64 else 2e-5)


# ======================================================================================
# 4. Retention: autodiff tape (i) vs boundary states (ii) vs checkpoints vs nothing (iii)
# ======================================================================================
def test_retention_tape_vs_boundary_states_vs_checkpoints():
    Hh, Gr, Q, Cl, n, p = 4, 2, 5, 8, 3, 2
    T = Q * Cl - 3                                                       # ragged last chunk
    bounds = make_boundaries(T, Cl)
    Q = len(bounds) - 1
    rng = np.random.default_rng(51)
    Bg, Cg = rng.standard_normal((Gr, T, n)), rng.standard_normal((Gr, T, n))
    tape_scalars_head, tape_scalars_group = 0, 0
    for h in range(Hh):
        g = h // (Hh // Gr)
        D = make_seq(T, n, p, seed=60 + h, decay="mild", reset_prob=0.1)
        D["B"], D["C"] = Bg[g], Cg[g]
        args = (D["a"], D["r"], D["B"], D["C"], D["X"])
        ref = adjoint_seq(*args, D["Ybar"], D["H0"], D["Phi"])
        # (i) tape
        Y, HT, tape = tape_forward(*args, bounds, D["H0"])
        got_i = tape_backward(tape, D["B"], D["C"], D["X"], D["Ybar"], bounds, D["Phi"])
        assert nrel(Y, forward_seq(*args, D["H0"])[0]) < 1e-12 and worst(got_i, ref) < 1e-11
        tape_scalars_head += sum(sum(v.size for k_, v in t.items() if k_ != "G") for t in tape)
        if h % (Hh // Gr) == 0:
            tape_scalars_group += sum(t["G"].size for t in tape)
        # (ii), checkpointed, (iii)
        for k, exp_ret, exp_peak in ((1, (Q - 1) * n * p, 0), (2, (math.ceil(Q / 2) - 1) * n * p, n * p),
                                     (3, (math.ceil(Q / 3) - 1) * n * p, 2 * n * p), (Q, 0, (Q - 1) * n * p)):
            m = Meter()
            got = adjoint_checkpointed(*args, D["Ybar"], bounds, k, D["H0"], D["Phi"], meter=m)
            assert worst(got, ref) < 1e-11
            assert m.retained == exp_ret and m.peak_transient == exp_peak, (k, m.retained, m.peak_transient)
            assert m.recomputed_chunks == Q - math.ceil(Q / k)
    sumC2 = sum((bounds[q + 1] - bounds[q]) ** 2 for q in range(Q))
    formula = (2 * Hh + Gr) * sumC2 + 2 * Hh * T * p + 2 * Hh * T + Q * Hh * n * p
    assert tape_scalars_head + tape_scalars_group == formula
    model = retention_model(T=Q * Cl, C=Cl, n=n, p=p, H=Hh, Gr=Gr)       # uniform-C closed form
    assert model["tape"] == (Q * Cl) * ((2 * Hh + Gr) * Cl + 2 * Hh * p + 2 * Hh) + Q * Hh * n * p
    assert model["boundary_states"] == (Q - 1) * Hh * n * p and model["zero_state"] == 0


def test_reversible_recomputation_of_boundary_states_is_unusable():
    """Inverting H_q = delta_q H_{q-1} + R_q (to avoid storing or re-sweeping) amplifies rounding by 1/delta."""
    T, Cl, n, p = 64 * 8, 64, 4, 4
    bounds = make_boundaries(T, Cl)
    Q = len(bounds) - 1
    errs = {}
    for decay in ("mild", "steep"):
        D = make_seq(T, n, p, seed=71, decay=decay)
        Hb, HT = boundary_states(D["a"], D["r"], D["B"], D["X"], bounds, D["H0"])
        H = HT
        err = 0.0
        with np.errstate(all="ignore"):
            for q in range(Q - 1, 0, -1):
                s, e = bounds[q], bounds[q + 1]
                delta, R = transfer(D["a"][s:e], D["r"][s:e], D["B"][s:e], D["X"][s:e])
                H = (H - R) / delta
                err = max(err, nrel(H, Hb[q]) if np.all(np.isfinite(H)) else np.inf)
        errs[decay] = err
    assert errs["mild"] > 1e3 and errs["steep"] > 1e30                   # amplification exp(8), exp(80) per chunk
    D = make_seq(T, n, p, seed=72, decay="mild", resets=(100,))
    delta, _ = transfer(D["a"][64:128], D["r"][64:128], D["B"][64:128], D["X"][64:128])
    assert delta == 0.0                                                  # a reset: the map is not invertible at all


# ======================================================================================
# 5. Low-mantissa engine: (1,8,7) operands, binary32 accumulation
# ======================================================================================
def mm1(A, B):
    return matmul_1_8_7_acc32(np.asarray(A, f32), np.asarray(B, f32))


def split2(A):
    A = np.asarray(A, f32)
    Ah = rn_1_8_7(A)
    return Ah, rn_1_8_7(A - Ah)


def mm_ozaki2(A, B):
    """Two-slice product, 3 engine GEMMs (THM-A1 Theorem 3(e))."""
    Ah, Al = split2(A)
    Bh, Bl = split2(B)
    return (mm1(Ah, Bh) + mm1(Ah, Bl)) + mm1(Al, Bh)


def engine_run(D, bounds, mm):
    c = {k: (v.astype(f32) if v.dtype != bool else v) for k, v in D.items()}
    args = (c["a"], c["r"], c["B"], c["C"], c["X"])
    Y, Hb, HT = forward_chunked(*args, bounds, c["H0"], mm=mm)
    out = adjoint_chunked(*args, c["Ybar"], bounds, Hb, c["Phi"], mm=mm)
    out["Y"], out["Hb"], out["HT"] = Y, Hb, HT
    return out


def rel_l2(got, ref):
    return float(np.linalg.norm(np.asarray(got, np.float64) - ref) / np.linalg.norm(ref))


@pytest.mark.parametrize("decay", ["mild", "steep"])
def test_low_mantissa_engine_chunked_pipeline(decay):
    T, Cl, n, p = 4 * 64 + 40, 64, 32, 32                                # ragged: 5 chunks, the last of length 40
    D = make_seq(T, n, p, seed=81, decay=decay, resets=(63, 64, 150, 200))
    D32 = {k: (v.astype(f32).astype(np.float64) if v.dtype != bool else v) for k, v in D.items()}   # same inputs
    bounds = make_boundaries(T, Cl)
    args = (D32["a"], D32["r"], D32["B"], D32["C"], D32["X"])
    Yref, HTref, Hall = forward_seq(*args, D32["H0"], return_states=True)
    ref = adjoint_seq(*args, D32["Ybar"], D32["H0"], D32["Phi"])
    one = engine_run(D, bounds, mm1)
    oz = engine_run(D, bounds, mm_ozaki2)
    for out in (one, oz):
        assert out["abar"].dtype == f32 and np.all(out["abar"][D["r"]] == 0.0)     # exact zeros survive the engine
    e1 = dict(Y=rel_l2(one["Y"], Yref), **{k: rel_l2(one[k], ref[k]) for k in KEYS})
    e2 = dict(Y=rel_l2(oz["Y"], Yref), **{k: rel_l2(oz[k], ref[k]) for k in KEYS})
    # one engine GEMM per contraction: first-order (1,8,7) error, 1e-3 .. 2e-2
    assert 5e-4 < e1["Y"] < 2e-2 and max(e1.values()) < 3e-2, e1
    # two-slice products everywhere: second order; A1 targets met across chunk and reset boundaries
    assert e2["Y"] < 1e-5 and e2["abar"] < 5e-5 and max(e2.values()) < 5e-5, e2
    # boundary states: componentwise bound, no growth along the chain of Q transfers
    gabs = gammas(D32["a"], D32["r"])
    Habs = np.abs(D32["H0"])
    eps = 2 * U8 + U8 ** 2 + 1e-4                                        # one-term GEMM bound + binary32 terms
    worst_ratio = 0.0
    for t in range(T):
        Habs = gabs[t] * Habs + np.outer(np.abs(D32["B"][t]), np.abs(D32["X"][t]))
        if (t + 1) in bounds[1:]:
            q = bounds.index(t + 1)
            got = one["Hb"][q] if q < len(bounds) - 1 else one["HT"]
            worst_ratio = max(worst_ratio, float(np.max(np.abs(got - Hall[t + 1]) / (eps * Habs))))
    assert worst_ratio <= 1.0, worst_ratio


def test_low_mantissa_boundary_state_error_does_not_grow_with_Q():
    n, p, Cl = 16, 16, 32
    ratios = []
    for Q in (2, 8, 32):
        T = Q * Cl
        D = make_seq(T, n, p, seed=91, decay="mild")
        D32 = {k: (v.astype(f32).astype(np.float64) if v.dtype != bool else v) for k, v in D.items()}
        bounds = make_boundaries(T, Cl)
        Hb, HT = boundary_states(D["a"].astype(f32), D["r"], D["B"].astype(f32), D["X"].astype(f32), bounds,
                                 D["H0"].astype(f32), mm=mm1)
        _, HTref = forward_seq(D32["a"], D32["r"], D32["B"], D32["C"], D32["X"], D32["H0"])
        ratios.append(rel_l2(HT, HTref))
    assert max(ratios) < 2 * U8 and max(ratios) < 3 * min(ratios), ratios


# ======================================================================================
# 6. Complexity / crossover model (Gate 3)
# ======================================================================================
def retention_model(T, C, n, p, H, Gr):
    Q = math.ceil(T / C)
    return dict(tape=T * ((2 * H + Gr) * C + 2 * H * p + 2 * H) + Q * H * n * p,
                tape_cxc_part=T * (2 * H + Gr) * C,
                boundary_states=(Q - 1) * H * n * p, zero_state=0,
                sequential_all_states=T * H * n * p)


def complexity_model(N, C=64, n=64, p=64, H=64, Gr=8, budget_bytes=256 * 2 ** 20, bytes_per=4, shards=4):
    """Leading multiply counts in GEMM-shaped contractions, retained scalars, peak transient states, wire scalars.
    Per batch element; dense GEMMs (the triangular structure of L is not exploited)."""
    Q = math.ceil(N / C)
    al = Gr / H
    hc = Q * H                                                           # head-chunks
    fwd = hc * (al * C * C * n + C * C * p + 2 * C * n * p)
    bwd_tape = hc * (2 * al * C * C * n + 2 * C * C * p + 4 * C * n * p)
    bwd_ii = bwd_tape + hc * al * C * C * n                              # recompute G
    k_opt = max(1, math.ceil(math.sqrt(Q)))
    n_ck = math.ceil(Q / k_opt)
    bwd_ck = bwd_ii + (Q - n_ck) * H * C * n * p                         # recompute the non-checkpointed boundary states
    bwd_iii = bwd_ii + (Q - 1) * H * C * n * p
    ret = retention_model(N, C, n, p, H, Gr)
    schemes = {
        "tape": dict(fwd_mults=fwd, bwd_mults=bwd_tape, retained_scalars=ret["tape"], peak_transient_states=0),
        "boundary_states": dict(fwd_mults=fwd, bwd_mults=bwd_ii, retained_scalars=ret["boundary_states"],
                                peak_transient_states=0),
        "checkpoint_sqrtQ": dict(fwd_mults=fwd, bwd_mults=bwd_ck, retained_scalars=(n_ck - 1) * H * n * p,
                                 peak_transient_states=(k_opt - 1) * H * n * p, k=k_opt),
        "zero_state": dict(fwd_mults=fwd, bwd_mults=bwd_iii, retained_scalars=0,
                           peak_transient_states=(Q - 1) * H * n * p),
    }
    for s in schemes.values():
        s["retained_bytes"] = s["retained_scalars"] * bytes_per
        s["bwd_ratio_vs_tape"] = s["bwd_mults"] / bwd_tape
    order = ["tape", "boundary_states", "checkpoint_sqrtQ", "zero_state"]   # increasing multiply count
    recommended = next((name for name in order if schemes[name]["retained_bytes"] <= budget_bytes), "zero_state")
    return dict(N=N, C=C, n=n, p=p, H=H, Gr=Gr, Q=Q, budget_bytes=budget_bytes, schemes=schemes,
                recommended=recommended,
                transient_cxc_bytes_per_chunk=dict(forward=(H + Gr) * C * C * bytes_per,
                                                   backward=(3 * H + Gr) * C * C * bytes_per),
                sequential=dict(fwd_mults=3 * N * H * n * p, bwd_mults=6 * N * H * n * p,
                                retained_scalars=ret["sequential_all_states"]),
                wire=dict(shards=shards, scalars_forward=(shards - 1) * H * n * p,
                          scalars_backward=(shards - 1) * H * n * p, scalars_total=2 * (shards - 1) * H * n * p,
                          scalars_if_tape_were_shipped=ret["tape_cxc_part"]))


def build_table():
    return {"model": "THM-A2 section 8",
            "rows_C64": [complexity_model(N) for N in SIZES],
            "rows_C256": [complexity_model(N, C=256) for N in SIZES]}


def test_complexity_table_and_crossover_guard():
    table = build_table()
    for row in table["rows_C64"] + table["rows_C256"]:
        sc = row["schemes"]
        assert sc["boundary_states"]["retained_scalars"] < sc["tape"]["retained_scalars"] / 5
        assert sc["tape"]["bwd_mults"] < sc["boundary_states"]["bwd_mults"] <= sc["checkpoint_sqrtQ"]["bwd_mults"] \
            <= sc["zero_state"]["bwd_mults"]
        assert sc["boundary_states"]["bwd_ratio_vs_tape"] < 1.05 and sc["zero_state"]["bwd_ratio_vs_tape"] < 1.20
        # guard: the recommended scheme is the cheapest one (in multiplies) that fits the retention budget
        rec = sc[row["recommended"]]
        assert rec["retained_bytes"] <= row["budget_bytes"]
        cheaper = [s for s in sc.values() if s["bwd_mults"] < rec["bwd_mults"]]
        assert all(s["retained_bytes"] > row["budget_bytes"] for s in cheaper)
        assert row["wire"]["scalars_total"] < row["wire"]["scalars_if_tape_were_shipped"]
        assert row["sequential"]["retained_scalars"] >= row["C"] * sc["boundary_states"]["retained_scalars"]
    c64 = {r["N"]: r["recommended"] for r in table["rows_C64"]}
    assert c64[1024] == "tape"                                           # zero regression at N = 1024
    assert c64[4096] == "boundary_states" and c64[32768] == "checkpoint_sqrtQ"
    # the multiply model agrees with instrumented kernels on a small shape (alpha = 1)
    cnt = {"m": 0}

    def mmc(A, B):
        cnt["m"] += A.shape[0] * A.shape[1] * B.shape[1]
        return A @ B

    T, Cl, n, p = 96, 32, 5, 7
    D = make_seq(T, n, p, seed=5)
    bounds = make_boundaries(T, Cl)
    args = (D["a"], D["r"], D["B"], D["C"], D["X"])
    _, Hb, _ = forward_chunked(*args, bounds, D["H0"], mm=mmc)
    Q = 3
    assert cnt["m"] == Q * (Cl * Cl * n + Cl * Cl * p + 2 * Cl * n * p)
    cnt["m"] = 0
    adjoint_chunked(*args, D["Ybar"], bounds, Hb, D["Phi"], mm=mmc)
    assert cnt["m"] == Q * (3 * Cl * Cl * n + 2 * Cl * Cl * p + 4 * Cl * n * p)
    if JSON_PATH.exists():
        assert json.loads(JSON_PATH.read_text()) == json.loads(json.dumps(table))


if __name__ == "__main__":
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(build_table(), indent=1) + "\n")
    print("wrote", JSON_PATH)
