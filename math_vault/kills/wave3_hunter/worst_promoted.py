import math, sys, numpy as np
sys.path.insert(0, '/workspace/claude-work/impl'); sys.path.insert(0, '.')
import b5_certified_spectral_brackets as b5
from tcsim import tc_promoted_matmul, tc_matmul
q = 2.0 ** -24
big = 1.0
s_hi = 181 / 128 * 2.0 ** -12          # s_hi^2 = 1.99957 q -> keeps q, loses 0.9996 q
s_lo = (1 - 2.0 ** -8) * 2.0 ** -12    # s_lo^2 = 0.99220 q -> lost entirely
n = 32768
g = np.zeros(n)
g[0] = big
g[1:128] = s_hi
g[128::128] = s_lo                     # tiles 2..256: one product just below half an ulp of the master
for m in (1, 8):
    G = np.tile(g.astype(np.float32), (m, 1))
    sig = math.sqrt(m * float(np.sum(g ** 2)))
    c = float(tc_promoted_matmul(g[None], g[:, None])[0, 0]); ex = float(np.sum(g ** 2))
    print("loss (in units of 2^-24 S): %.1f ; bound h_acc = %.1f" % ((ex - c) / ex / q, b5.h_acc(n, "tc_A100")))
    for acc, eng in (("tc_A100", lambda A, B, engine=True: tc_promoted_matmul(A, B)),
                     ("tc_A100_chain", lambda A, B, engine=True: tc_matmul(A, B))):
        nu = b5.certified_nu(G, acc=acc, engine=eng)
        print(m, acc, "(nu - sig)/sig = %+.3e" % ((nu - sig) / sig))
