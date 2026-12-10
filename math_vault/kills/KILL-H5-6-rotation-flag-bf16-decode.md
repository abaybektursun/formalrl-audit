# KILL-H5-6 — the inverse FWHT_16 in (1,8,7) loses accuracy and breaks per-block never-worse

**Claim (H5-6).** "A per-block rotation flag costs only one inverse FWHT_16 per block in weight-only decode, with
no accuracy loss from rotating in (1,8,7)."

**Verdict: the accuracy half is refuted; the cost half survives.** The cost is 64 add/subs per flagged block. A
branch-free decoder (`impl/h5_best_of_k_fp4.decode`) computes the FWHT for every block and selects afterwards.

**Why.** With E4M3 scales, an unrotated E2M1 block decodes as `q·s`: at most 2 significant bits of `q` times 4
bits of `s`, which is exact in `(1,8,7)`. A rotated block decodes as `H₁₆(s·q)/4`. An output is
`s·(k/2)` with `|k| ≤ 192`, which needs up to 12 significant bits, so `(1,8,7)` must round. With butterflies
rounded to `(1,8,7)` at each of the 4 stages, the error compounds. The selector compared candidates at fp64 decode,
so a rotated candidate that won by a small margin can lose after rounding.

**Counterexample.** 8,192 Gaussian blocks with b = 16, `ROT1_46 = {none, rht1} × {a6, a4}` and E4M3 scales:
* about 49% of blocks are flagged;
* unrotated blocks decode **bit-exactly** in `(1,8,7)`;
* **21 rotated blocks (0.52%)** decode with a larger error than the best unrotated candidate the selector
  rejected. The worst is 1.026×;
* tensor relMSE rises by 0.036%.

With `TWO_BIT`, 58 blocks (1.4%) are affected, the worst is 1.038×, and the tensor relMSE rises 0.13%. Exact fp32
butterflies with a single final rounding to `(1,8,7)` still leave 16 blocks worse (+0.026%).

```python
import sys
import numpy as np
sys.path.insert(0, "impl")
import h5_best_of_k_fp4 as h
def bf(x):                                          # RNE to (1,8,7) significand (8 bits)
    m, e = np.frexp(x); return np.ldexp(np.rint(m * 256.0) / 256.0, e)
def fwht_bf(z):                                     # inverse FWHT_16, each butterfly output rounded to (1,8,7)
    T, b = z.shape; y, s = z, 1
    while s < b:
        y = y.reshape(T, b // (2 * s), 2, s)
        y = bf(np.stack((y[:, :, 0, :] + y[:, :, 1, :], y[:, :, 0, :] - y[:, :, 1, :]), axis=2)); s *= 2
    return y.reshape(T, b) * 0.25
rng = np.random.default_rng(0)
x = rng.standard_normal((1 << 13, 16))
cands = h.ROT1_46
codes, sc, sel = h.encode(x, 16, cands, "e4m3")
sel = sel.reshape(-1); x64 = h.decode(codes, sc, sel[:, None], cands).reshape(-1, 16)
t = np.array([tt for tt, _ in h._parse(cands)])[sel]; rot = t > 0
C, S = codes.reshape(-1, 16), sc.reshape(-1)
u = bf(np.where((C >> 3).astype(bool), -h.GRID[(C & 7).astype(int)], h.GRID[(C & 7).astype(int)]) * S[:, None])
D = np.stack((np.ones(16),) + h.sign_vectors(16))
xbf = np.where(rot[:, None], fwht_bf(u) * D[t], u)
E = h.candidate_sse(x, 16, cands, "e4m3").reshape(len(cands), -1)
e_unrot = E[:2].min(0)                              # best unrotated candidate (none/a6, none/a4), fp64 error
ebf, e64 = ((x - xbf) ** 2).sum(1), ((x - x64) ** 2).sum(1)
print(rot.mean(), int((rot & (ebf > e_unrot)).sum()), ebf.sum() / e64.sum() - 1)
assert np.array_equal(xbf[~rot], x64[~rot])         # unrotated: bit-exact in (1,8,7)
assert np.all(e64 <= e_unrot + 1e-15)               # fp64 decode: never worse (as designed)
assert (rot & (ebf > e_unrot)).sum() > 0            # (1,8,7) decode: rotated blocks now worse than unrotated
assert ebf.sum() > e64.sum()                        # tensor accuracy loss > 0
```

**What is true instead.**
1. Run the inverse FWHT_16 in fp32. It is exact there: outputs are `s·k/2` with `|k| ≤ 192`, at most 12 significant
   bits. If needed, round to `(1,8,7)` once at the end. This leaves an unavoidable tensor loss of about 0.03% when
   the dequantised weights must be `(1,8,7)`; keeping them fp32 costs nothing.
2. To keep the **per-block never-worse guarantee** for a `(1,8,7)` consumer, the encoder must score each candidate
   on the decoder's *actual* output, i.e. `err(bf(T⁻¹(s·q)))`, not on the fp64 reconstruction. This is the same
   lesson as KILL-H5-3: select on what is stored or consumed. Then never-worse holds by construction.
