"""
Reference operators for odd-polynomial polar chains (theorems B1 / B3).

Forward stage (degree 5, Gram form), X is m x n with m <= n:
    A = X X^T,   M = c3 A + c5 A^2,   X+ = c1 X + M X            (= p(X), p(x) = c1 x + c3 x^3 + c5 x^5)

Exact reverse-mode adjoint of one stage (cotangent Xbar' of X+  ->  cotangent Xbar of X):
    S   = Xbar' X^T                      (m x m)
    Sig = S + S^T
    K   = c3 Sig + c5 (Sig A + A Sig)
    Xbar = (c1 I + c3 A + c5 A^2) Xbar' + K X

Derivation: dX+ = c1 dX + c3 (dA X + A dX) + c5 (dA A X + A dA X + A^2 dX), dA = dX X^T + X dX^T.
<Xbar', c3 dA X> = <c3 S, dA>, <Xbar', c5 dA A X> = <c5 S A, dA>, <Xbar', c5 A dA X> = <c5 A S, dA>,
so Abar = c3 S + c5 (S A + A S) and <Abar, dX X^T + X dX^T> = <(Abar + Abar^T) X, dX>, with
Abar + Abar^T = K because A is symmetric.

The same code runs in binary64 (mm = np.matmul) or in the simulated (1,8,7)-operand /
binary32-accumulate matrix engine (mm = float_formats.matmul_1_8_7_acc32).
"""
from __future__ import annotations
import numpy as np


def stage_forward(X, c, mm=np.matmul):
    """One odd stage. c = (c1, c3, c5) or (c1, c3) or (c1, c3, c5, c7)."""
    A = mm(X, X.T)
    M = c[1] * A
    if len(c) >= 3:
        A2 = mm(A, A)
        M = M + c[2] * A2
        if len(c) >= 4:
            A3 = mm(A, A2)
            M = M + c[3] * A3
    return c[0] * X + mm(M, X)


def chain_forward(X0, coeffs, mm=np.matmul, keep=False):
    """Apply the stages in `coeffs` (list of coefficient tuples). Returns X_T (and the list of
    stage inputs X_0..X_{T-1} if keep=True, which is exactly the state needed for reverse mode)."""
    X = X0
    tape = []
    for c in coeffs:
        if keep:
            tape.append(X)
        X = stage_forward(X, c, mm)
    return (X, tape) if keep else X


def stage_backward(X, c, Xbar_out):
    """Exact adjoint of stage_forward at X (binary64). Supports degree 3 and 5."""
    if len(c) > 3:
        raise NotImplementedError("adjoint implemented for degree <= 5")
    c1, c3 = c[0], c[1]
    c5 = c[2] if len(c) == 3 else 0.0
    A = X @ X.T
    S = Xbar_out @ X.T
    Sig = S + S.T
    K = c3 * Sig
    QA = c1 * np.eye(A.shape[0]) + c3 * A
    if c5 != 0.0:
        SA = Sig @ A
        K = K + c5 * (SA + SA.T)
        QA = QA + c5 * (A @ A)
    return QA @ Xbar_out + K @ X


def chain_backward(tape, coeffs, Xbar_T):
    """Pull a cotangent of X_T back to X_0 through the chain (tape from chain_forward(keep=True))."""
    Xbar = Xbar_T
    for X, c in zip(reversed(tape), reversed(coeffs)):
        Xbar = stage_backward(X, c, Xbar)
    return Xbar


def poly_scalar(x, c):
    """Scalar odd polynomial c1 x + c3 x^3 + ... evaluated by Horner in x^2."""
    x = np.asarray(x, dtype=np.float64)
    y = x * x
    acc = np.zeros_like(x) + c[-1]
    for ck in reversed(c[:-1]):
        acc = acc * y + ck
    return acc * x


def with_singular_values(m, n, sigma, rng):
    """Random m x n matrix (m <= n) with prescribed singular values `sigma` (length m)."""
    U, _ = np.linalg.qr(rng.standard_normal((m, m)))
    V, _ = np.linalg.qr(rng.standard_normal((n, m)))
    return (U * np.asarray(sigma)) @ V.T
