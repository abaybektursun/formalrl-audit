"""Generate the B5 precision tables (certified overshoot vs ladder depth, cost model, J*).
Not part of the pytest suite (minutes of runtime at m >= 2048).  Usage: python make_tables.py [mmax]"""
import json
import math
import sys
import time
import numpy as np

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))), "verify"))
from b5_cert import certified_ladder, make_G  # noqa: E402

LOG_Q = math.log(4.257)
mmax = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
out = {}
for N in [1024, 2048, 4096, 8192, 16384, 32768]:
    m, n = N // 4, N
    if m > mmax:
        break
    b = int(2 ** round(math.log2(math.sqrt(n))))
    bs = int(2 ** round(math.log2(math.sqrt(m))))
    rng = np.random.default_rng(N)
    res = {}
    kinds = ["gauss", "flat"] if m <= 2048 else ["gauss"]
    for kind in kinds:
        G = make_G(m, n, kind, rng=rng)
        Gd = G.astype(np.float64)
        lam = np.linalg.eigvalsh(Gd @ Gd.T)[::-1]
        s1 = math.sqrt(lam[0])
        for chunk_tag in ["any", "chunk"]:
            for mode in ["E", "S"]:
                rows = []
                t = time.time()
                ch = None if chunk_tag == "any" else b
                _, _, info = certified_ladder(G, 5, mode=mode, chunk=ch, return_info=True)
                for J in range(0, 6):
                    nh, nn = info["all"][J]
                    p = 2 ** (J + 1)
                    ex = math.sqrt(lam[0]) * float(np.sum((lam / lam[0]) ** p)) ** (1 / (2 * p))
                    rows.append(dict(J=J, p=p, cert=nh / s1, naive=nn / s1, exact=ex / s1, hs=info["hs"]))
                    print(N, kind, chunk_tag, mode, J, f"cert={nh/s1:.5f} naive={nn/s1:.6f} exact={ex/s1:.6f}",
                          f"t={time.time()-t:.1f}s", flush=True)
                res[f"{kind}/{chunk_tag}/{mode}"] = rows
    out[N] = res
    json.dump(out, open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "tables.json"), "w"), indent=1)
