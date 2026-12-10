"""Symbolic (SymPy) verification of the contraction-order / FLOP claims of DERIVATION.md sections 6-7.

Run:  python3 c2_symbolic_flops.py     (prints PASS lines; exits non-zero on failure)
"""
import itertools
import sympy as sp

N, d, M, s, q, nu = sp.symbols("N d M s q nu", positive=True)

# ---------------------------------------------------------------- L1: 3-chain lemma
a, b, c, e = sp.symbols("a b c e", positive=True)
left = 2 * a * b * c + 2 * a * c * e      # (PQ)R
right = 2 * b * c * e + 2 * a * b * e     # P(QR)
# left <= right  <=>  1/b + 1/e <= 1/a + 1/c
lhs = sp.simplify((right - left) / (2 * a * b * c * e) - ((1 / a + 1 / c) - (1 / b + 1 / e)))
assert lhs == 0
print("PASS L1  (right-left)/(2abce) == (1/a+1/c)-(1/b+1/e)")

# four chains of the cycle (N, d, s, M): thin cost vs dense cost
thin = 2 * N * s * (d + M)
dense = 2 * d * M * (N + s)
chains = {
    "Z_lr  = (X A^T) B^T   dims (N,d,s,M) left ": ((N, d, s, M), "left"),
    "Xb_lr = (Zb B) A      dims (N,M,s,d) left ": ((N, M, s, d), "left"),
    "Bbar  = Zb^T (X A^T)  dims (M,N,d,s) right": ((M, N, d, s), "right"),
    "Abar  = (B^T Zb^T) X  dims (s,M,N,d) left ": ((s, M, N, d), "left"),
}
for name, ((p0, p1, p2, p3), which) in chains.items():
    L = 2 * p0 * p1 * p2 + 2 * p0 * p2 * p3
    R = 2 * p1 * p2 * p3 + 2 * p0 * p1 * p3
    t, dn = (L, R) if which == "left" else (R, L)
    assert sp.expand(t - thin) == 0 and sp.expand(dn - dense) == 0, name
print("PASS L2  all four chains: thin = 2Ns(d+M), dense = 2dM(N+s)")
assert sp.simplify((dense - thin) / (2 * N * s * d * M) - (1 / N + 1 / s - 1 / d - 1 / M)) == 0
print("PASS L2' (dense-thin)/(2NsdM) == 1/N + 1/s - 1/d - 1/M")

# ---------------------------------------------------------------- full menu, one matrix, one bucket, one train step
cW = 2 * M * d * s + M * d              # dequant multiplies Sc*C (Md) + accumulate-into product (alpha B) A (2Mds)
INT = {"T": 2 * N * d * s, "P": 2 * N * M * s, "Wbar": 2 * N * M * d, "W": cW}
OPT = {
    "fwd": {"F": ((2 + q) * N * M * d + 2 * N * s * M, {"T"}), "D": (2 * N * M * d, {"W"})},
    "xbar": {"F": ((2 + q) * N * M * d + 2 * N * s * d, {"P"}), "D": (2 * N * M * d, {"W"})},
    "Bbar": {"T": (2 * N * M * s, {"T"}), "W": (2 * M * d * s, {"Wbar"})},
    "Abar": {"P": (2 * N * s * d, {"P"}), "W": (2 * M * d * s, {"Wbar"})},
}


def cost(combo):
    tot, need = 0, set()
    for k, ch in zip(("fwd", "xbar", "Bbar", "Abar"), combo):
        cst, nd = OPT[k][ch]
        tot += cst
        need |= nd
    return sp.expand(tot + sum(INT[i] for i in need))


combos = list(itertools.product("FD", "FD", "TW", "PW"))
C = {cmb: cost(cmb) for cmb in combos}
F = C[("F", "F", "T", "P")]
MF = C[("D", "D", "T", "P")]
Mm = C[("D", "D", "W", "W")]
assert sp.expand(F - ((4 + 2 * q) * N * M * d + 6 * N * s * (d + M))) == 0
assert sp.expand(MF - (4 * N * M * d + 4 * N * s * (d + M) + cW)) == 0
assert sp.expand(Mm - (6 * N * M * d + 6 * M * d * s + M * d)) == 0
print("PASS T1  closed forms F, MF, M (train, per matrix, per bucket)")

# crossovers
Ntrain = sp.solve(sp.Eq(F, MF), N)[0]
assert sp.simplify(Ntrain - cW / (2 * q * M * d + 2 * s * (d + M))) == 0
print("PASS T2  N*_train = cW/(2 q M d + 2 s (d+M)) =", sp.factor(Ntrain.subs(q, sp.Rational(1, 16))))
NM = sp.solve(sp.Eq(F, Mm), N)[0]
assert sp.simplify(NM - (6 * M * d * s + M * d) / (6 * s * (d + M) - (2 - 2 * q) * M * d)) == 0
print("PASS T3  N*_(F vs M) = (6Mds+Md)/(6s(d+M)-(2-2q)Md) =", sp.factor(NM.subs(q, sp.Rational(1, 16))))
Finf = (2 + q) * N * M * d + 2 * N * s * (d + M)
Minf = 2 * N * M * d + cW / nu
Ninf = sp.solve(sp.Eq(Finf, Minf), N)[0]
assert sp.simplify(Ninf - cW / (nu * (q * M * d + 2 * s * (d + M)))) == 0
print("PASS T4  N*_inf(nu) = cW/(nu (q M d + 2 s (d+M))) =", sp.factor(Ninf.subs(q, sp.Rational(1, 16))))

# dominance: MF - X  for every combo X that uses W, as an explicit expression (must be <= 0 in thin regime)
# thin regime (TR2): M d >= 2 s (d+M).  Write M d = 2 s (d+M) + eps, eps >= 0, eliminate via substitution on a slack.
eps = sp.symbols("eps", nonnegative=True)
print("     dominance table (X - min(F,MF) decomposed):")
for cmb, cst in C.items():
    if cmb in (("F", "F", "T", "P"), ("D", "D", "T", "P")):
        continue
    dF = sp.expand(cst - F)
    dMF = sp.expand(cst - MF)
    # try to certify cst >= F or cst >= MF with slack substitution  Md -> 2s(d+M)+eps  in the *difference*, which is
    # linear in the monomial M*d once we treat d*M as a block: do it via polynomial division.
    ok = None
    for nm, diff in (("F", dF), ("MF", dMF)):
        # coefficients must be nonnegative after substituting d*M = 2 s (d+M) + eps where d*M appears with negative sign
        poly = sp.Poly(diff, N, d, M, s, q)
        if all(co >= 0 for co in poly.coeffs()):
            ok = nm + " (termwise>=0)"
            break
    if ok is None:
        # certificate with thin-regime slack: diff = alpha*(M d - 2 s (d+M)) * (positive) + positive
        for nm, diff in (("F", dF), ("MF", dMF)):
            for lam_expr in (2 * N, N, 4 * N, 2 * N + 2 * s, N + s):
                rest = sp.expand(diff - lam_expr * (M * d - 2 * s * (d + M)))
                poly = sp.Poly(rest, N, d, M, s, q)
                if all(co >= 0 for co in poly.coeffs()):
                    ok = f"{nm} + ({lam_expr})*(Md-2s(d+M)) + termwise>=0"
                    break
            if ok:
                break
    print("      ", cmb, "->", ok)
    assert ok is not None, cmb
print("PASS T5  in the thin regime Md >= 2s(d+M) every one of the other 14 menu entries is dominated by F or MF")

# ---------------------------------------------------------------- refined kernels (register dequantisation / merged strips)
q16 = sp.Rational(1, 16)
Fa_inf = (2 + q16) * N * M * d + 2 * N * s * (d + M)
Fr_inf = 2 * N * M * d + M * d + 2 * N * s * (d + M)
R_inf = 2 * N * M * d + cW
assert sp.solve(sp.Eq(Fa_inf, Fr_inf), N) == [16]
assert sp.simplify(sp.solve(sp.Eq(Fr_inf, R_inf), N)[0] - d * M / (d + M)) == 0
Fa_tr = (4 + 2 * q16) * N * M * d + 6 * N * s * (d + M)
Fr_tr = 4 * N * M * d + 2 * M * d + 6 * N * s * (d + M)
R_tr = 4 * N * M * d + 2 * cW + 4 * N * s * (d + M)
MF_tr = 4 * N * M * d + cW + 4 * N * s * (d + M)
assert sp.solve(sp.Eq(Fa_tr, Fr_tr), N) == [16]
assert sp.simplify(sp.solve(sp.Eq(Fr_tr, MF_tr), N)[0] - d * M * (2 * s - 1) / (2 * s * (d + M))) == 0
assert sp.simplify(sp.solve(sp.Eq(Fr_tr, R_tr), N)[0] - 2 * d * M / (d + M)) == 0
assert sp.expand(R_tr - MF_tr - cW) == 0
print("PASS R1  F|Fr at N=16 (= block size); Fr|R(infer) at dM/(d+M); Fr|R(train) at 2dM/(d+M); "
      "Fr|MF(train) at dM(2s-1)/(2s(d+M)); R = MF + cW")
# per-sweep mixing without a stored W: R forward + Fr backward (thin cotangents)
RF = (2 * N * M * d + cW) + (2 * N * M * d + M * d + 2 * N * s * d) + (2 * N * d * s + 2 * N * M * s) + 2 * N * M * s + 2 * N * s * d
lo = sp.solve(sp.Eq(RF, Fr_tr), N)[0]
hi = sp.solve(sp.Eq(RF, R_tr), N)[0]
assert sp.simplify(lo - d) == 0 and sp.simplify(hi - M) == 0
print("PASS R2  (R fwd, Fr bwd) beats Fr iff N > d and beats R iff N < M  [window iff d < M; mirror image if d > M]")
# delta-only materialisation (What stays fused): never wins in the thin regime
delta_only = 2 * M * d * s + 2 * N * M * d          # per sweep, replaces the thin 2 N s (d+M)
assert sp.simplify((delta_only - 2 * N * s * (d + M)) / (2 * N * s * d * M) - (1 / N + 1 / s - 1 / d - 1 / M)) == 0
print("PASS R3  delta-only: (cost - thin)/(2NsdM) = 1/N + 1/s - 1/d - 1/M  (>= 0 for all N when 1/s >= 1/d + 1/M)")

# ---------------------------------------------------------------- activation derivatives
z, beta, tau = sp.symbols("z beta tau", positive=True)
sg = 1 / (1 + sp.exp(-beta * z))
assert sp.simplify(sp.diff(z * sg, z) - sg * (1 + beta * z * (1 - sg))) == 0
t = sp.tanh(z / tau)
assert sp.simplify(sp.diff(tau * t, z) - (1 - t ** 2)) == 0
print("PASS A1  d/dz[z sigma(beta z)] = sigma(1 + beta z (1 - sigma));  d/dz[tau tanh(z/tau)] = 1 - tanh^2(z/tau)")
# Jacobian of the per-entry reverse-sweep state map (zg, zu) -> (phi(zg), phi'(zg) zu): det = phi'(zg)^2
zg, zu = sp.symbols("zg zu", real=True)
ph = sp.Function("phi")
J = sp.Matrix([ph(zg), sp.diff(ph(zg), zg) * zu]).jacobian([zg, zu])
assert sp.simplify(J.det() - sp.diff(ph(zg), zg) ** 2) == 0
print("PASS A2  det d(phi(zg), phi'(zg) zu)/d(zg, zu) = phi'(zg)^2")
print("ALL PASS")
