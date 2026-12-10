"""B9 piece: tensor-core arithmetic model (verify/tc_formats.py). Checks the simulator against an exact-rational
oracle, the examples in Khattak-Mikaitis arXiv:2512.07004 and the authors' published GPU vectors. Checks the proven
per-block and chain bounds (a)/(b) on random and adversarial inputs, and the B5 counterexample (an RN-derived
certificate undershoots sigma_1 on truncating tensor cores; the corrected one does not). pytest; about 3 s.
"""
from __future__ import annotations

import math
import os
import sys
import time
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p_ in (HERE, os.path.join(ROOT, "impl")):
    if p_ not in sys.path:
        sys.path.insert(0, p_)
import tc_formats as tc  # noqa: E402

ARCHS = ("V100", "A100", "H100")
U = 2.0 ** -24
GPU_DATA = os.path.join(ROOT, "scratch", "math-swarm-2", "wave3", "tc_model", "gpu_data")


# ---------------- exact-rational oracle (spec of the paper/toolbox, independent of the numpy implementation) ------
def _flog2(x):
    e = x.numerator.bit_length() - x.denominator.bit_length()
    return e - 1 if Fraction(2) ** e > x else e


def _rz32(S):
    if S == 0:
        return 0.0
    x = abs(S)
    if x >= 2 ** 128:
        return math.copysign(math.inf, S)
    ulp = Fraction(2) ** (max(_flog2(x), -126) - 23)
    return math.copysign(float((x // ulp) * ulp), S)


def oracle_block(pairs, c, neab, elim, emin=-126):
    terms = [(Fraction(a) * Fraction(b), max(math.frexp(abs(a))[1] - 1, emin) + max(math.frexp(abs(b))[1] - 1, emin))
             for a, b in pairs if a != 0 and b != 0]
    if c != 0:
        terms.append((Fraction(c), max(math.frexp(abs(c))[1] - 1, -126)))
    if not terms:
        return 0.0
    q = Fraction(2) ** (max(max(e for _, e in terms), elim) - 23 - neab)
    return _rz32(sum((1 if x > 0 else -1) * (abs(x) // q) * q for x, _ in terms))


def oracle_dot(a, b, arch, c=0.0, emin=-126):
    _, n, neab, elim = tc.arch_params(arch)
    d = float(np.float32(c))
    for k0 in range(0, len(a), n):
        d = oracle_block(list(zip(a[k0:k0 + n], b[k0:k0 + n])), d, neab, elim, emin)
    return d


def bf16(x):
    return tc.rn_1_8_7(np.asarray(x, np.float32)).astype(np.float64)


def rand_ops(rng, K, span=20, signs=True, p_zero=0.08, p_sub=0.04):
    x = rng.uniform(1, 2, K) * 2.0 ** rng.integers(-span, 1, K)          # |x| < 2, magnitudes spanning 2^span
    x *= rng.choice([-1.0, 1.0], K) if signs else 1.0
    x[rng.random(K) < p_zero] = 0.0
    sub = rng.random(K) < p_sub
    x[sub] = rng.integers(1, 128, sub.sum()) * 2.0 ** -133                  # bf16 subnormals
    return bf16(x)


def tc_dot(a, b, arch, c=None):
    return float(tc.matmul_tc(np.asarray(a)[None, :], np.asarray(b)[:, None], arch, c=c)[0, 0])


# ---------------- 1. simulator == exact-rational oracle -------------------------------------------------------------
def test_simulator_matches_rational_oracle():
    rng = np.random.default_rng(2026)
    for arch in ARCHS:
        for t in range(70):
            K = int(rng.integers(1, 41))
            a, b = rand_ops(rng, K, span=int(rng.integers(0, 21))), rand_ops(rng, K, span=int(rng.integers(0, 21)))
            if t % 7 == 0:                                                  # massive cancellation
                b[: K // 2 * 2] = np.repeat(b[: K // 2 * 2: 2], 2)
                a[1: K // 2 * 2: 2] = -a[0: K // 2 * 2: 2]
            if t % 11 == 0:                                                 # everything subnormal-ish (ELIM clamp)
                a, b = a * 2.0 ** -60, b * 2.0 ** -60
                a, b = bf16(a), bf16(b)
            c = float(np.float32(rng.choice([0.0, 1.0, 2.0 ** -130, 2.0 ** -12]) * rng.standard_normal()))
            assert tc_dot(a, b, arch, c) == oracle_dot(a, b, arch, c), (arch, t)
    big = [2.0 ** 100, -2.0 ** 100]                                         # products beyond fp32 range
    for arch in ARCHS:
        assert tc_dot(big[:1], big[:1], arch) == math.inf == oracle_dot(big[:1], big[:1], arch)
        assert tc_dot(big, [2.0 ** 100] * 2, arch) == 0.0 == oracle_dot(big, [2.0 ** 100] * 2, arch)


# ---------------- 2. the paper's examples ----------------------------------------------------------------------------
def test_paper_examples():
    e23 = 2.0 ** -23
    # V100: p1 = 2.25 formed as 1.5*1.5 (unnormalised, 10.01b) keeps p2, p3; as 1*2.25 it does not; c = 2.25 does not.
    assert tc_dot([1.5, e23, e23], [1.5, 1, 1], "V100") == 2.25 + 2.0 ** -22
    assert tc_dot([1.0, e23, e23], [2.25, 1, 1], "V100") == 2.25
    assert tc_dot([0.0, e23, e23], [0.0, 1, 1], "V100", c=2.25) == 2.25
    # A100 (neab = 1): 1.5*1.5 + 2^-23 + 2^-24 + 2^-24 -> 2.25 + 2^-22.
    assert tc_dot([1.5, e23, 2 ** -24, 2 ** -24], [1.5, 1, 1, 1], "A100") == 2.25 + 2.0 ** -22
    # A100 ELIM = -132: p1 = sum_{i=-150}^{-155} 2^i = (63/32) 2^-150, p2 = p3 = 2^-156 -> 2^-149; with 2^-157s -> 0.
    p1 = (1.96875 * 2.0 ** -75, 2.0 ** -75)
    assert tc_dot([p1[0], 2.0 ** -78, 2.0 ** -78], [p1[1], 2.0 ** -78, 2.0 ** -78], "A100") == 2.0 ** -149
    assert tc_dot([p1[0], 2.0 ** -78, 2.0 ** -78, 2.0 ** -78], [p1[1], 2.0 ** -78, 2.0 ** -79, 2.0 ** -79],
                  "A100") == 0.0
    # A100 subnormal c: alignment at -126: c = 2^-127, p1 = 2^-150, p2 = p3 = 2^-151 -> 2^-127.
    assert tc_dot([2.0 ** -75, 2.0 ** -75, 2.0 ** -75], [2.0 ** -75, 2.0 ** -76, 2.0 ** -76], "A100",
                  c=2.0 ** -127) == 2.0 ** -127
    # H100 (neab = 2): 1.5*1.5 + (2^-23+2^-24+2^-25) + 2^-25 -> 2.25 + 2^-22 (product kept unnormalised).
    assert tc_dot([1.5, 1.75 * 2.0 ** -23, 2.0 ** -25], [1.5, 1, 1], "H100") == 2.25 + 2.0 ** -22
    # H100 ELIM = -133: p1 = (127/64) 2^-150, p2 = 2^-157, p3 = p4 = 2^-158 -> 2^-149; second variant -> 0.
    q1 = (1.984375 * 2.0 ** -75, 2.0 ** -75)
    assert tc_dot([q1[0], 2.0 ** -78, 2.0 ** -79, 2.0 ** -79], [q1[1], 2.0 ** -79, 2.0 ** -79, 2.0 ** -79],
                  "H100") == 2.0 ** -149
    assert tc_dot([q1[0], 1.5 * 2.0 ** -78, 2.0 ** -79, 2.0 ** -79], [q1[1], 2.0 ** -79, 2.0 ** -80, 2.0 ** -80],
                  "H100") == 0.0
    assert tc_dot([2.0 ** -75, 2.0 ** -76, 2.0 ** -76], [2.0 ** -76, 2.0 ** -76, 2.0 ** -76], "H100",
                  c=2.0 ** -127) == 2.0 ** -127
    # MMA-Sim (arXiv:2511.10909) Table d00: c = 2^23, products -2^23, -0.5, -0.25, -0.125 (exact -0.875).
    d00 = ([-2.0 ** 23, -0.5, -0.25, -0.125], [1.0] * 4)
    assert [tc_dot(*d00, arch, c=2.0 ** 23) for arch in ("V100", "A100", "H100", "B200")] == [0.0, -0.5, -0.75, -0.75]


# ---------------- 3. published GPU vectors (Khattak-Mikaitis toolbox, model_validation/) ----------------------------
# 12 vectors on which the GPU differs from BOTH RN(exact) and RZ(exact): (gpu, a hex, b hex, c hex, d_gpu hex).
GPU_VECTORS = [
    ("A100", "3ed00000 bef00000 bf8d0000 3fa40000 3ea60000 3ee90000 bcd10000 3fd80000",
     "bf360000 3f190000 be940000 bf890000 40110000 be650000 3e870000 3ee00000", "3e871edf", "3bd07980"),
    ("A100", "be280000 3f970000 3ee50000 3fd90000 3e080000 3f610000 3f400000 bde20000",
     "3e100000 40050000 3df20000 3dd70000 bfb00000 c01e0000 bfb10000 bf1b0000", "3f2dddd9", "3c80ff00"),
    ("A100", "bdf60000 3ef30000 400a0000 bf020000 3e350000 bef50000 bf750000 3f320000",
     "3e920000 bf630000 bf850000 bd2c0000 3f0a0000 bf010000 3c970000 3f8e0000", "3e934a87", "bfa5f1cb"),
    ("H100", "bfe20000 3fc90000 bf0d0000 3f700000 40180000 3f4d0000 bed40000 3e1a0000 3eb60000 bfdc0000 3c770000 40800000 3d350000 bcd80000 bebb0000 3f8d0000",
     "3f090000 3f480000 3e9c0000 bf3d0000 3f940000 3dab0000 bde60000 bee10000 bf900000 bf1a0000 bf0f0000 beb60000 bf9b0000 3ea50000 3f0c0000 bf800000", "3e82e3c5", "3e9f70bc"),
    ("H100", "3f4f0000 bed60000 bf710000 bfa10000 bf850000 3f170000 3fdd0000 3ead0000 3f430000 3f8f0000 3f400000 3f9b0000 40160000 3fee0000 3d380000 bbd70000",
     "bf420000 3f140000 3d730000 bda00000 3e0c0000 40130000 3f010000 3f7d0000 bfc30000 bf320000 3f150000 3d1c0000 3cca0000 be040000 be0d0000 bf7a0000", "3d8a431b", "3d1353f0"),
    ("H100", "bf880000 bfaa0000 bf080000 3f4e0000 bec80000 be820000 bfc40000 3d430000 be1a0000 bf900000 3ec50000 3fee0000 bd3a0000 3f3c0000 bf5d0000 bd230000",
     "bf0a0000 3fd00000 3f550000 bf400000 bf320000 3f6d0000 bf290000 3f820000 3f860000 c00f0000 bf950000 be960000 3fba0000 be920000 3cad0000 3e9e0000", "3e675e17", "be80cfa6"),
    ("B200", "3f7a0000 3f870000 bea60000 3fbf0000 bf3d0000 3ead0000 3f800000 3fe80000 3f620000 3f5d0000 bf8c0000 3eb30000 3cf10000 3e9c0000 3f860000 3f590000",
     "3f190000 bf260000 3ed70000 3e9d0000 bff30000 3ef20000 bfc10000 bf900000 3dbf0000 bf310000 bf520000 400e0000 bc710000 401e0000 3e1c0000 bea40000", "3d93b3ab", "3dd8aec8"),
    ("B200", "3fb10000 bfa10000 bf8b0000 3fbe0000 be570000 3fa00000 bf940000 3f290000 bea70000 bd7a0000 c0000000 3ec00000 beae0000 bf560000 bdf20000 beca0000",
     "bea10000 bf1d0000 3d090000 bf010000 3fb50000 3f6f0000 bf8d0000 be440000 bfcf0000 bfec0000 3fc40000 3e710000 3dc80000 bdee0000 c01c0000 3d4b0000", "3e34338e", "be8325da"),
    ("B200", "bf310000 3f8d0000 bea80000 c0210000 bdf90000 bf650000 bf690000 bdca0000 3d7a0000 bfc00000 3f040000 bdf50000 3edb0000 3ec10000 bf150000 bdaf0000",
     "3ee70000 beba0000 3fa60000 bf690000 3f120000 be490000 3f0c0000 bf070000 3f6e0000 3ea60000 be660000 3f2b0000 bf680000 bf010000 bd0d0000 3ec20000", "3de9d483", "be93c140"),
    ("V100", "bf3a6000 3ee98000 bfe92000 bf42c000",
     "bfdde000 bfaba000 3bb9a000 3f99a000", "3f0ccefe", "3e8de6be"),
    ("V100", "bee02000 bee72000 3f982000 bf15c000",
     "bed36000 3fa08000 bfdbc000 3e54c000", "3f745874", "bfcbdf1b"),
    ("V100", "3ed06000 bef0a000 bf8d4000 3fa40000",
     "bf364000 3f196000 be948000 bf890000", "3f2f58e1", "bf70089a"),
]


def _h(s):
    return np.array([int(t, 16) for t in s.split()], dtype=np.uint32).view(np.float32).astype(np.float64)


def test_published_gpu_vectors_embedded():
    for gpu, a, b, c, d in GPU_VECTORS:
        fmt = "fp16" if gpu == "V100" else "bf16"
        got = tc.matmul_tc(_h(a)[None], _h(b)[:, None], gpu, c=_h(c)[0], in_fmt=fmt)[0, 0]
        assert got.view(np.uint32) == int(d, 16), gpu


def test_published_gpu_vectors_full():
    """All 5000 vectors per GPU (downloaded to scratch); skipped if absent."""
    if not os.path.isdir(GPU_DATA):
        return
    for gpu, fmt in (("A100", "bf16"), ("H100", "bf16"), ("B200", "bf16"), ("V100", "fp16")):
        rows = lambda f: [ln.split() for ln in open(os.path.join(GPU_DATA, f)) if ln.strip()]  # noqa: E731
        A = np.array([[int(t, 16) for t in r] for r in rows(f"a_{gpu}_{fmt}.txt")], np.uint32).view(np.float32)
        B = np.array([[int(t, 16) for t in r] for r in rows(f"b_{gpu}_{fmt}.txt")], np.uint32).view(np.float32)
        C, D = (np.array([int(r[0], 2) for r in rows(f"{x}_{gpu}_fp32.txt")], np.uint32).view(np.float32)
                for x in "cd")
        A64, B64 = A.astype(np.float64), B.astype(np.float64)
        _, n, neab, elim = tc.arch_params(gpu)
        ep = tc._exps(A64, tc.EMIN_IN[fmt]) + tc._exps(B64, tc.EMIN_IN[fmt])
        got = tc.bfma(A64 * B64, ep, C, neab, elim)
        assert np.array_equal(got.view(np.uint32), D.view(np.uint32)), gpu
        assert A.shape == (5000, n)


# ---------------- 4. per-block constant DELTA: valid and near-sharp; RN per-op model fails --------------------------
def sharp_block(arch):
    """c = 1 (E = 0, q = 2^-F); r = 2^neab - 1 products ~1.98q (kept as q) and n - r products ~0.99q (dropped):
    sum t = 1 + r q, normalisation drops r q more. Loss -> (n + 2^neab - 1) q = DELTA."""
    _, n, neab, _ = tc.arch_params(arch)
    F, r, s = 23 + neab, 2 ** neab - 1, 1.9921875                          # s = 1.1111111b, s^2 = 3.969
    x1, x2 = (F + 1) // 2, (F + 1) - (F + 1) // 2                           # exponents of a ~1.98q product
    a = [s * 2.0 ** -x1] * n
    b = [s * 2.0 ** -x2] * r + [s * 2.0 ** -(x2 + 1)] * (n - r)
    return np.array(a), np.array(b)


def test_block_constant_valid_and_near_sharp():
    for arch in ARCHS:
        name, n, _, _ = tc.arch_params(arch)
        a, b = sharp_block(arch)
        X = 1.0 + math.fsum(a * b)
        d = tc_dot(a, b, arch, c=1.0)
        assert d == 1.0 and d <= X
        ratio = (X - d) / X / tc.DELTA[name]
        assert 0.985 < ratio <= 1.0, (arch, ratio)
        if arch != "H100":                         # one block already breaks the RN model |err| <= gamma_n A
            assert X - d > n * U / (1 - n * U) * X
    rng = np.random.default_rng(5)
    for arch in ARCHS:                                                       # random single blocks (c included)
        name, n, _, _ = tc.arch_params(arch)
        for _ in range(60):
            a, b = rand_ops(rng, n, span=24), rand_ops(rng, n, span=24)
            c = float(np.float32(rng.standard_normal() * 2.0 ** rng.integers(-8, 2)))
            P = a * b
            err = abs(math.fsum(list(P) + [c]) - tc_dot(a, b, arch, c))
            assert err <= tc.DELTA[name] * (math.fsum(abs(P)) + abs(c)) * (1 + 2 ** -50) + tc.ETA_BLOCK


# ---------------- 5. chain bounds (a) nonnegative and (b) mixed signs ----------------------------------------------
def _chain_check(a, b, arch, nonneg):
    name = tc.arch_params(arch)[0]
    K = a.shape[1]
    B = tc.n_blocks(K, arch)
    d = tc.matmul_tc(a, b, arch).astype(np.float64)
    X = tc.exact_dot(a, b)
    Aabs = tc.exact_dot(np.abs(a), np.abs(b))
    eta = B * tc.ETA_BLOCK * (1 + tc.DELTA[name]) ** B
    slack = 2.0 ** -51 * Aabs                                               # fsum is correctly rounded
    if nonneg:
        assert np.all(d <= X + slack)
        assert np.all(d >= tc.lower_factor_tc(K, arch) * X - eta - slack)
    assert np.all(np.abs(d - X) <= tc.gamma_tc(K, arch) * Aabs + eta + slack)
    return float(np.max(np.abs(d - X) / Aabs) / tc.gamma_tc(K, arch))


def test_chain_bounds_random_and_adversarial():
    rng = np.random.default_rng(7)
    for arch in ARCHS:
        for K, nonneg in ((1000, True), (2048, False), (777, False), (3001, True)):
            a = np.stack([rand_ops(rng, K, span=20, signs=not nonneg) for _ in range(4)])
            b = np.stack([rand_ops(rng, K, span=20, signs=not nonneg) for _ in range(3)], axis=1)
            _chain_check(a, b, arch, nonneg)
        K = 4096                                                            # stagnation: big term first, rest < q
        _, n, neab, _ = tc.arch_params(arch)
        F = 23 + neab                                                       # g^2 just below q = 2^-F
        a = np.full((1, K), 1.9921875 * 2.0 ** -(F // 2 + 1) if F % 2 == 0 else 1.40625 * 2.0 ** -((F + 1) // 2))
        a[0, 0] = 1.0
        r = _chain_check(a, a.T.copy(), arch, True)
        assert tc.matmul_tc(a, a.T, arch)[0, 0] == 1.0 and r > 0.8          # bound (a) is within 20% of sharp
        a2 = a.copy()
        a2[0, 1::2] *= -1                                                   # mixed-sign variant
        _chain_check(a2, np.abs(a.T), arch, False)


# ---------------- 6. B5 counterexample: RN-derived certificate undershoots sigma_1 on tensor cores -----------------
_CACHE = {}


def _tc_mm(arch):
    def mm(A, B):
        key = (arch, A.shape, B.shape, hash(np.asarray(A, np.float32).tobytes()), hash(np.asarray(B, np.float32).tobytes()))
        if key not in _CACHE:
            _CACHE[key] = tc.matmul_tc(A, B, arch)
        return _CACHE[key].copy()
    return mm


def _rn_tree_height(K):                                                     # impl/b5 tile-tree model (RN, BLOCK_K = 128)
    return min(K, 128) - 1 + (-(-K // 128) - 1)


def certified_nu_under(G, arch, acc_u=U, tree_height=_rn_tree_height, acc="rn"):
    """impl/b5 certified_nu run on the `arch` tensor-core engine (None = its RN engine). acc="rn" with ACC_U and
    tree_height pinned gives the RN-derived (or, with DELTA and ceil(K/N_FMA), the corrected) certificate; acc =
    "tc_<ARCH>_chain" is impl/b5's own THM-B9 accumulator model."""
    import b5_certified_spectral_brackets as b5
    saved = (b5.ACC_U, b5.tree_height)
    b5.ACC_U, b5.tree_height = acc_u, tree_height
    try:
        return b5.certified_nu(G, acc=acc, engine=_tc_mm(arch) if arch else None)
    finally:
        b5.ACC_U, b5.tree_height = saved


def test_b5_counterexample_rn_certificate_undershoots_on_tensor_cores():
    m, n = 8, 8192
    v = np.full(n, 1.9921875 * 2.0 ** -14)                                  # g^2 = 0.248 * 2^-24 < q on all archs
    v[0] = 1.0
    G = (np.ones((m, 1)) * v[None]).astype(np.float32)                      # rank one: the Schatten ladder is exact
    sigma1 = math.sqrt(m * math.fsum(v * v))
    assert certified_nu_under(G, None, U, _rn_tree_height) >= sigma1        # RN engine: certificate holds
    for arch in ARCHS:
        name, nf = tc.arch_params(arch)[:2]
        C0 = tc.matmul_tc(G, G.T, arch)
        assert np.all(C0 == 1.0)                                            # stagnation: every g^2 truncated away
        rn = certified_nu_under(G, arch, U, _rn_tree_height)
        patch = certified_nu_under(G, arch, 2.0 ** -22, _rn_tree_height)    # the ACC_U = 2^-22 note in impl/b5
        fixed = certified_nu_under(G, arch, tc.DELTA[name], lambda K, nf=nf: -(-K // nf))
        assert rn / sigma1 - 1 < -5e-5 and patch / sigma1 - 1 < -3e-5, arch  # undershoot: certificate violated
        assert fixed >= sigma1, arch                                         # corrected constants: valid
        assert certified_nu_under(G, arch, acc=f"tc_{name}_chain") >= sigma1, arch   # impl/b5 native THM-B9 mode
    # Typical (non-adversarial) data: v ~ lognormal, A100. Seed 26 makes the three bf16 re-roundings of the ladder
    # round down (no accidental slack); the truncation bias of the 1024-block chain alone breaks the RN certificate.
    w = np.exp(np.random.default_rng(26).standard_normal(n))
    w = bf16(w / w.max())
    G = (np.ones((m, 1)) * w[None]).astype(np.float32)
    sigma1 = math.sqrt(m * math.fsum(w * w))
    assert certified_nu_under(G, None, U, _rn_tree_height) >= sigma1
    assert certified_nu_under(G, "A100", U, _rn_tree_height) / sigma1 - 1 < -2e-5
    assert certified_nu_under(G, "A100", 2.0 ** -22, _rn_tree_height) / sigma1 - 1 < -1e-5
    assert certified_nu_under(G, "A100", tc.DELTA["A100"], lambda K: -(-K // 8)) >= sigma1
    c0 = float(tc.matmul_tc(w[None], w[:, None], "A100")[0, 0])             # the Gram step alone: 1008 u bias
    rel = (math.fsum(w * w) - c0) / math.fsum(w * w)
    assert 4 * 190 * U < rel < tc.gamma_tc(n, "A100")


# ---------------- 7. speed ---------------------------------------------------------------------------------------------
def test_speed_256_cubed():
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((256, 256)), rng.standard_normal((256, 256))
    t = time.perf_counter()
    D = tc.matmul_tc(a, b, "A100")
    assert time.perf_counter() - t < 1.0
    R = tc.rn_acc(a, b)
    rel = np.linalg.norm(D - R) / np.linalg.norm(R)
    assert 0 < rel < 1e-5


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            t0 = time.perf_counter()
            f()
            print(f"{k}: ok ({time.perf_counter() - t0:.2f} s)")
