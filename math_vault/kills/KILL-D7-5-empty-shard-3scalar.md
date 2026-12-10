# KILL-D7-5: "the P-shard 3-scalar (m, s, z_y) collective is exact with empty shards (m = -inf) and masked targets"

Problem D7(c). Hunter: h-hunter. Mechanism shared with `kills/KILL-D3-1-maxsumexp-monoid-nan.md`; this file adds the z_y scalar.
Scratch: `scratch/coord-4/h-hunter/d7_attack.py`.

**False statement.** Each shard p computes (m_p, s_p = sum e^{z - m_p}, z_y^p) over its columns, with z_y^p = -inf when it
does not own the target. All-reduce max on m and z_y and a rescaled sum on s then give CE = M + log S - z_y exactly,
including shards whose columns are all masked (vocabulary-constrained decoding, shard padding) and masked targets.

**Counterexamples** (P = 8, 64 logits).
1. Shard 3 fully masked (all -inf): locally m_3 = -inf and s_3 = sum e^{-inf - (-inf)} = **NaN**, so CE = NaN for a valid row.
2. Masked target (t = -1, no owner): z_y = max of 8 copies of -inf = -inf, so CE = +inf, and the row's `CE * 0` = **NaN**.
   With a sum-combine and fill 0 instead, CE = LSE != 0 is silently counted unless it is masked by a select.

```python
import numpy as np
np.seterr(all="ignore"); f32 = np.float32
def local(zs, zt): m = np.max(zs); return m, np.sum(np.exp(zs - m), dtype=f32), zt
def allreduce(st):
    M = max(a[0] for a in st); return M, sum(a[1] * np.exp(a[0] - M) for a in st), max(a[2] for a in st)
sh = np.array_split(np.random.default_rng(0).standard_normal(64).astype(f32), 8)
sh[3] = np.full(8, -np.inf, f32)
M, S, zy = allreduce([local(sh[p], sh[0][0] if p == 0 else f32(-np.inf)) for p in range(8)])
print("masked shard:", M + np.log(S) - zy); assert np.isnan(M + np.log(S) - zy)
sh[3] = np.zeros(8, f32)
M, S, zy = allreduce([local(sh[p], f32(-np.inf)) for p in range(8)])
ce = M + np.log(S) - zy; print("masked target:", ce, ce * 0.0); assert np.isinf(ce) and np.isnan(ce * 0.0)
```

**What is true instead.** Use the guarded monoid of KILL-D3-1: an empty or fully masked shard is (-inf, 0), and the
rescale is s_p * e^{m_p - M} := 0 when s_p = 0. Its row-level CE must be selected, not multiplied:
CE = where(active, M + log S - z_y, 0). Then the collective is exact for any split. The wire cost is unchanged: 1 max
all-reduce on (m, z_y) packed as 2 fp32, then 1 sum all-reduce on s; or a single all-gather of 3 fp32 per row per shard
(24 B/row at P = 8). The backward needs no further communication: p = e^{z - M}/S is local.
