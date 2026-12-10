"""A4(b) (THM-A4; reference derived by the symbolic subagent, notes/coord1/ALG-W5.md): gated delta rule in chunked WY / UT-transform form (fla chunk_gated_delta_rule / chunk_kda): forward + exact adjoint.
    S_t = S_{t-1} D_t (I - beta_t k_t k_t^T) + beta_t v_t k_t^T,   o_t = S_t q_t,   D_t = diag(exp g_t),   S_t in R^{dv x dk}
(variant='fla', the published GDN / KDA order: decay, then delta step).  variant='additive': S_t = S_{t-1}(D_t - beta_t k_t k_t^T)
+ beta_t v_t k_t^T.  g (T,H): scalar decay alpha_t = exp(g_t) (GDN);  g (T,H,dk): diagonal decay (KDA).
Shapes q, k (T,H,dk), v (T,H,dv), beta (T,H), S0 (H,dv,dk).  Per chunk (C rows; G = in-chunk cumsum of g; Gl = G ('fla') or
G - g ('additive'); for g <= 0 every exponent below is <= 0):
  K1 (chunk-parallel)  P_ij = sum_d k_id k_jd e^{Gl_id - G_jd} (i > j),  R_ij = sum_d q_id k_jd e^{G_id - G_jd} (i >= j),
                       Minv = (I + diag(beta) P)^{-1},  U = Minv diag(beta) V,  W = Minv diag(beta) (K o e^{Gl})
  K2 (sequential)      Dl = U - W S^T,   S <- S o e^{G_C} + Dl^T (K o e^{G_C - G})          (only boundary states are kept)
  K3 (chunk-parallel)  O = (Q o e^G) S^T + R Dl
Adjoint (notes/coord1/ALG-W5.md, Thm 2): costate pass  Dlbar = Khat Sbar^T + R^T Obar,  Sbar <- Sbar o e^{G_C} + Obar^T Qt - Dlbar^T W;
then per chunk  Y = Minv^T Dlbar,  Vbar = beta Y,  betabar = <Y, V - Kt S^T> + <Abar, P>,  Abar = -strict_lower(Y Dl^T), ...
and every decay enters through X o e^{+-G}, so Gbar = sum(+-X o Xbar) and gbar = reverse cumsum of Gbar.
Engines: 'fp64' (also complex128 inputs, for complex-step checks); 'bf16': GEMM operands rounded to (1,8,7), binary32
accumulation, everything else (exp, triangular solve, elementwise) binary32.  Diagonal decay: row blocks of BS; columns before
the block go through one GEMM with the reference G_{i0-1} (exponents <= 0), the BS x BS diagonal block is elementwise.
"""
import numpy as np

from a8_tiled_semisep_scan import rn  # (1,8,7) RNE rounding, returned as binary32

CHUNK, BS = 64, 16
f32 = np.float32
tr = lambda x: np.swapaxes(x, -1, -2)


def mm(A, B, eng):
    return A @ B if eng == "fp64" else np.matmul(rn(A), rn(B), dtype=f32)


def oz(A, B, eng):
    """Ozaki-2: both operands binary32 intermediates, split into hi + lo (1,8,7) slices, 3 GEMMs (lo x lo dropped)."""
    if eng == "fp64":
        return A @ B
    Ah, Bh = rn(A), rn(B)
    Al, Bl = rn(A - Ah), rn(B - Bh)
    return np.matmul(Ah, Bh, dtype=f32) + np.matmul(Ah, Bl, dtype=f32) + np.matmul(Al, Bh, dtype=f32)


def mm2(A, B, eng):
    """A (here Minv, a binary32 intermediate with O(1) alternating entries) as a 2-slice (1,8,7) operand: rounding it once
    breaks the massive cancellation of W K for near-parallel keys at beta ~ 2 (o error 13..18 -> 3.9e-2; hunt-w5)."""
    if eng == "fp64":
        return A @ B
    hi = rn(A)
    return np.matmul(hi, rn(B), dtype=f32) + np.matmul(rn(A - hi), rn(B), dtype=f32)


def _pair(L, GL, R, GR, incl, eng, Xb=None):
    """Decayed causal Gram X_ij = sum_d L_id R_jd exp(GL_id - GR_jd) on i > j (i >= j if incl), 0 elsewhere.  With Xb (the
    cotangent of X) returns (Lbar, Rbar) instead; the G-cotangents are then GLbar = L o Lbar, GRbar = -R o Rbar."""
    C = L.shape[-2]
    m = np.tri(C, k=0 if incl else -1, dtype=bool)
    if GL.shape[-1] == 1:                                            # scalar decay (GDN): masked exp times one GEMM
        E = np.where(m, np.exp(np.where(m, GL - tr(GR), 0)), 0).astype(L.dtype)
        if Xb is None:
            return E * mm(L, tr(R), eng)
        Z = Xb * E
        return mm(Z, R, eng), mm(tr(Z), L, eng)
    X = np.zeros(L.shape[:-1] + (C,), L.dtype) if Xb is None else None
    Lb, Rb = (None, None) if Xb is None else (np.zeros_like(L), np.zeros_like(R))
    Lq, Rq = (L, R) if eng == "fp64" else (rn(L), rn(R))            # inputs as loaded ((1,8,7) storage)
    for i0 in range(0, C, BS):
        I = slice(i0, i0 + BS)
        mb = m[I, I]                                                 # diagonal block: elementwise, n x n x dk
        E = np.where(mb[..., None], np.exp(np.where(mb[..., None], GL[..., I, None, :] - GR[..., None, I, :], 0)), 0)
        if Xb is None:
            X[..., I, I] = np.sum(Lq[..., I, None, :] * Rq[..., None, I, :] * E, -1)
        else:
            Lb[..., I, :] += np.sum(Xb[..., I, I, None] * Rq[..., None, I, :] * E, -2)
            Rb[..., I, :] += np.sum(Xb[..., I, I, None] * Lq[..., I, None, :] * E, -3)
        if i0:                                                       # columns j < i0: one GEMM through ref = GR_{i0-1}
            ref = GR[..., i0 - 1:i0, :]
            eL, eR = np.exp(GL[..., I, :] - ref).astype(L.dtype), np.exp(ref - GR[..., :i0, :]).astype(L.dtype)
            if Xb is None:
                X[..., I, :i0] = mm(L[..., I, :] * eL, tr(R[..., :i0, :] * eR), eng)
            else:
                Lb[..., I, :] += eL * mm(Xb[..., I, :i0], R[..., :i0, :] * eR, eng)
                Rb[..., :i0, :] += eR * mm(tr(Xb[..., I, :i0]), L[..., I, :] * eL, eng)
    return X if Xb is None else (Lb, Rb)


def _unit_lower_inv(A):
    """(I + A)^{-1} for strictly lower A (..., C, C) by forward substitution (row i = e_i - A_i,:i X_:i)."""
    C = A.shape[-1]
    X = np.broadcast_to(np.eye(C, dtype=A.dtype), A.shape).copy()
    for i in range(1, C):
        X[..., i:i + 1, :i] -= A[..., i:i + 1, :i] @ X[..., :i, :i]
    return X


def _prep(q, k, v, g, beta, S0, chunk, eng, variant):
    if eng not in ("fp64", "bf16") or variant not in ("fla", "additive"):
        raise ValueError(f"unknown engine {eng!r} or variant {variant!r}")
    T, H, dk = k.shape
    dv = v.shape[2]
    g_ndim = g.ndim
    if eng == "bf16":                                # inputs as (1,8,7) storage: GEMMs and element-wise decay-cotangent terms
        q, k, v = rn(q), rn(k), rn(v)                # must see the same values (hunt-w5: g-bar 0.15 -> 1.9e-3 at g ~ -U(0,30))
    g = np.maximum(g[..., None] if g.ndim == 2 else g, -110.0)   # g = -inf (hard reset) -> e^-110: underflows in binary32
    dt = np.result_type(q, k, v, g, beta, np.float64 if S0 is None else S0, np.float64) if eng == "fp64" else f32
    Q = -(-T // chunk)
    pad = Q * chunk - T          # pads: k = v = q = 0, beta = 0, g = 0 -> no state change, outputs dropped

    def blk(x):                  # (T, H, d) -> (Q, H, C, d)
        x = np.concatenate([x, np.zeros((pad,) + x.shape[1:], x.dtype)]).astype(dt)
        return x.reshape(Q, chunk, H, -1).transpose(0, 2, 1, 3)
    return dict(T=T, H=H, dk=dk, dv=dv, Q=Q, C=chunk, eng=eng, variant=variant, dt=dt, dg=g.shape[2], g2d=g_ndim == 2,
                q=blk(q), k=blk(k), v=blk(v), g=blk(g), b=blk(beta[..., None])[..., 0],
                S0=np.zeros((H, dv, dk), dt) if S0 is None else np.asarray(S0).astype(dt))


def _intra(c, i):
    """K1 for chunk i: decay factors, P, R, Minv, U, W (everything that does not depend on the carried state)."""
    eng, Q_, K, V, g, b = c["eng"], c["q"][i], c["k"][i], c["v"][i], c["g"][i], c["b"][i]
    G = np.cumsum(g, -2, dtype=g.dtype)
    Gl = G if c["variant"] == "fla" else G - g
    eG, eGl, eGC, eKh = np.exp(G), np.exp(Gl), np.exp(G[..., -1, :]), np.exp(G[..., -1:, :] - G)
    P = _pair(K, Gl, K, G, False, eng)
    R = _pair(Q_, G, K, G, True, eng)
    Minv = _unit_lower_inv(b[..., None] * P)
    Kt = K * eGl
    if c["dg"] == 1:      # scalar decay: fold diag(beta), diag(beta e^Gl) into the binary32 2-slice Minv so the (1,8,7) K, V
        U, W = mm2(Minv * b[..., None, :], V, eng), mm2(Minv * (b * eGl[..., 0])[..., None, :], K, eng)   # enter raw
    else:                 # (hunt-w5: final state 2.7e-3 -> 3.8e-6); per-channel (KDA) decay: beta folds, K o e^Gl via Ozaki-2
        U, W = mm2(Minv * b[..., None, :], V, eng), oz(Minv * b[..., None, :], Kt, eng)
    return dict(G=G, Gl=Gl, eG=eG, eGl=eGl, eGC=eGC, eKh=eKh, P=P, R=R, Minv=Minv, Qt=Q_ * eG, Kt=Kt, Kh=K * eKh,
                U=U, W=W)


def gdr_forward(q, k, v, g, beta, S0=None, chunk=CHUNK, eng="fp64", variant="fla"):
    """Returns o (T,H,dv), final state (H,dv,dk), ctx (inputs in chunk layout + boundary states Hb[i] = carry-in of chunk i)."""
    c = _prep(q, k, v, g, beta, S0, chunk, eng, variant)
    S, Hb = c["S0"], np.empty((c["Q"], c["H"], c["dv"], c["dk"]), c["dt"])
    O = np.empty((c["Q"], c["H"], chunk, c["dv"]), c["dt"])
    for i in range(c["Q"]):
        x = _intra(c, i)
        Hb[i] = S
        Dl = x["U"] - mm(x["W"], tr(S), eng)                                   # K2: pseudo-values
        O[i] = mm(x["Qt"], tr(S), eng) + mm(x["R"], Dl, eng)                   # K3
        upd = mm2(tr(Dl * x["eKh"]), c["k"][i], eng) if c["dg"] == 1 else oz(tr(Dl), x["Kh"], eng)    # raw K / Ozaki-2 (KDA)
        S = (S * x["eGC"][..., None, :] + upd).astype(c["dt"])
    c["Hb"] = Hb
    return O.transpose(0, 2, 1, 3).reshape(-1, c["H"], c["dv"])[:c["T"]], S, c


def gdr_backward(do, c, dS_final=None):
    """Exact adjoint of gdr_forward: dict q, k, v, g (shape of the g passed), beta, S0."""
    eng, dt, Q, H, C = c["eng"], c["dt"], c["Q"], c["H"], c["C"]
    red = (lambda x: np.sum(x, -1, keepdims=True)) if c["dg"] == 1 else (lambda x: x)
    Ob = np.concatenate([do, np.zeros((Q * C - c["T"],) + do.shape[1:])]).astype(dt)
    Ob = Ob.reshape(Q, C, H, -1).transpose(0, 2, 1, 3)
    Lin = np.empty_like(c["Hb"])                         # Lin[i] = cotangent of the state leaving chunk i
    Sb = np.zeros_like(c["S0"]) if dS_final is None else np.asarray(dS_final).astype(dt)
    for i in range(Q - 1, -1, -1):                       # costate pass (sequential, reverse)
        x = _intra(c, i)
        Lin[i] = Sb
        Db = mm(x["Kh"], tr(Sb), eng) + mm(tr(x["R"]), Ob[i], eng)
        Sb = (Sb * x["eGC"][..., None, :] + mm(tr(Ob[i]), x["Qt"], eng) - mm(tr(Db), x["W"], eng)).astype(dt)
    out = {n: np.zeros_like(c[n]) for n in ("q", "k", "v", "g", "b")}
    lo = np.tri(C, k=-1, dtype=bool)
    for i in range(Q):                                   # chunk-parallel backward
        x, S, SbC, Obi = _intra(c, i), c["Hb"][i], Lin[i], Ob[i]
        K, b = c["k"][i], c["b"][i][..., None]
        Dl = x["U"] - mm(x["W"], tr(S), eng)
        Db = mm(x["Kh"], tr(SbC), eng) + mm(tr(x["R"]), Obi, eng)
        Rb = np.tril(mm(Obi, tr(Dl), eng))                                     # R cotangent (i >= j)
        Qtb, Khb = mm(Obi, S, eng), mm(Dl, SbC, eng)                           # (Q o e^G), (K o e^{G_C - G}) cotangents
        Y = mm2(tr(x["Minv"]), Db, eng)
        Ab = np.where(lo, -mm(Y, tr(Dl), eng), 0)                              # cotangent of A = diag(beta) P
        bb = np.sum(Y * (c["v"][i] - mm(x["Kt"], tr(S), eng)), -1) + np.sum(Ab * x["P"], -1)
        Ktb = -mm(b * Y, S, eng)
        KbPl, KbPr = _pair(K, x["Gl"], K, x["G"], False, eng, Xb=b * Ab)
        QbR, KbR = _pair(c["q"][i], x["G"], K, x["G"], True, eng, Xb=Rb)
        out["q"][i] = Qtb * x["eG"] + QbR
        out["k"][i] = Khb * x["eKh"] + Ktb * x["eGl"] + KbPl + KbPr + KbR
        out["v"][i] = b * Y
        out["b"][i] = bb
        Glb = red(x["Kt"] * Ktb + K * KbPl)                                    # cotangent of Gl
        wK = red(x["Kh"] * Khb)
        Gb = red(x["Qt"] * Qtb + c["q"][i] * QbR - K * (KbPr + KbR)) - wK + Glb
        Gb[..., -1, :] += np.sum(wK, -2) + red(x["eGC"] * np.sum(SbC * S, -2))  # G_C = G_{C-1}: K-hat and S o e^{G_C}
        out["g"][i] = np.flip(np.cumsum(np.flip(Gb, -2), -2), -2) - (0 if c["variant"] == "fla" else Glb)
    unb = lambda x: x.transpose(0, 2, 1, 3).reshape(Q * C, H, -1)[:c["T"]]
    res = {n: unb(out[n]) for n in ("q", "k", "v", "g")}
    res["beta"] = unb(out["b"][..., None])[..., 0]
    if c["g2d"]:                                         # g-bar has the shape of g ((T, H) or (T, H, d_k), d_k = 1 included)
        res["g"] = res["g"][..., 0]
    res["S0"] = Sb
    return res


SRAM_LIMIT = 192 * 1024


def sram_plan(dk=128, dv=128, op=2, acc=4):
    """Largest chunk C in 64 / 32 / 16 and dv tile BV (grid (chunk, head, dv tile)) whose three kernels fit SRAM_LIMIT:
    K1 intra: Q, K tiles (C x dk), V tile (C x BV), P, R (C x C, binary32), Minv (C x C binary32 + 2 (1,8,7) slices),
    U (C x BV), W (C x dk) binary32;  K2 state passing: S (BV x dk) binary32, W, U, K;  K3 output: Q, S, R, Dl."""
    for C in (64, 32, 16):
        for BV in (b for b in (dv, 128, 64, 32) if b <= dv):
            k = (_k1(C, dk, BV, op, acc), acc * BV * dk + acc * C * dk + acc * C * BV + op * C * dk,
                 op * C * dk + acc * BV * dk + acc * C * C + 2 * acc * C * BV)
            if max(k) <= SRAM_LIMIT:
                return dict(C=C, BV=BV, K1=k[0], K2=k[1], K3=k[2], limit=SRAM_LIMIT)
    raise ValueError("no tile plan fits")


def _k1(C, dk, BV, op, acc):
    return 2 * op * C * dk + op * C * BV + 2 * acc * C * C + (acc + 2 * op) * C * C + acc * C * BV + acc * C * dk


def cost(N, H=32, dk=128, dv=128, C=CHUNK, eng="bf16", op=2):
    """Forward FLOPs and HBM bytes per layer: chunked WY form vs the per-step recurrence (state in SRAM, no MMA).
    Chunk FLOPs per head and chunk: P, R (2 C^2 dk each), Minv (C^3 / 3), U, W (2 C^2 (dv + dk), x2 for the 2-slice Minv
    in 'bf16'), Dl, S update, Q S^T (2 C dk dv each), R Dl (2 C^2 dv). Per-step: 8 dk dv FLOPs per token.
    Bytes: q, k, v in, o out (op bytes) for both; the chunk form also writes + reads one binary32 boundary state per chunk."""
    nq = -(-N // C)
    s = 2 if eng == "bf16" else 1
    chunk_fl = nq * (4 * C * C * dk + C ** 3 / 3 + 2 * s * C * C * (dv + dk) + 6 * C * dk * dv + 2 * C * C * dv)
    step_fl = N * 8 * dk * dv
    io = N * (2 * dk + dv + dv) * op
    states = nq * 2 * dk * dv * 4
    return dict(N=N, chunk_flops=H * chunk_fl, step_flops=H * step_fl, chunk_bytes=H * (io + states), step_bytes=H * io,
                flop_ratio=chunk_fl / step_fl, mma_fraction=1 - (C ** 3 / 3) / chunk_fl)
