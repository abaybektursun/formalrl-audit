"""B9-K1: the RN-derived B5 certificate (ACC_MODEL="rn", the default), the old docstring recipe ACC_U = 2^-22, and the
promoted model "tc_A100" all UNDERSHOOT sigma_1 when the engine GEMM is a chained truncating A100 block FMA (N_FMA = 8,
neab = 1, plain cuBLAS / tl.dot(acc) chaining). "tc_A100_chain" covers it. Exits 0 when the undershoot reproduces.
Input: G = 1_8 g^T (8 identical rows, rank 1), n = 32768 (zero-padded tail), g bf16-exact in [1, 2), last block tuned so
the truncated Gram entry is 2^16 (1 - 2^-24): then every ladder level j >= 1 is exact and the only slack is eG."""
import math, os, sys
import numpy as np
sys.path.insert(0, "/workspace/claude-work/impl")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b5_certified_spectral_brackets as b5
from tcsim import tc_matmul, tc_dot_prefix, rn_1_8_7          # independent bit-level truncating simulator


def bf_floor_sqrt(r):
    x = math.sqrt(r); q = 2.0 ** (math.floor(math.log2(x)) - 7)
    x = math.floor(x / q) * q
    while x * x > r:
        x -= q
    return x


def build(n=32768, seed=0):
    g = rn_1_8_7(1 + np.random.default_rng(seed).random(n).astype(np.float32)).astype(np.float64)
    h = tc_dot_prefix(g, g)
    k = int(math.floor(math.log2(h[-1])))
    L = max(int(np.searchsorted(h, 2.0 ** k * (1 - 2.0 ** -7))) - 1, 1)
    r, last = 2.0 ** k - h[L - 1], []
    for _ in range(8):
        x = bf_floor_sqrt(r) if r > 0 else 0.0
        last.append(x); r -= x * x
    g = np.concatenate([g[:8 * L], last])
    return np.concatenate([g, np.zeros(n - g.size)])


if __name__ == "__main__":
    g = build()
    G = np.tile(g.astype(np.float32), (8, 1))
    sig = math.sqrt(8 * float(np.sum(g ** 2)))               # exact sigma_1 (rank 1, entries bf16-exact)
    eng = lambda A, B, engine=True: tc_matmul(A, B)          # chained truncating A100 engine
    res = {acc: b5.certified_nu(G, acc=acc, engine=eng) for acc in ("rn", "tc_A100", "tc_A100_chain")}
    b5.ACC_U = 2.0 ** -22
    res["rn, ACC_U=2^-22"] = b5.certified_nu(G, acc="rn", engine=eng)
    b5.ACC_U = 2.0 ** -24
    res["rn on RN engine (control)"] = b5.certified_nu(G)
    for k, v in res.items():
        print("%-28s nu_hat = %.10e   (nu_hat - sigma_1)/sigma_1 = %+.3e" % (k, v, (v - sig) / sig))
    ok = (res["rn"] < sig and res["tc_A100"] < sig and res["rn, ACC_U=2^-22"] < sig
          and res["tc_A100_chain"] >= sig and res["rn on RN engine (control)"] >= sig)
    print("REPRODUCED" if ok else "NOT reproduced")
    sys.exit(0 if ok else 1)
