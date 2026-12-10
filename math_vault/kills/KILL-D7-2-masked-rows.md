# KILL-D7-2: "inactive rows (target = -1) are handled by weighting their loss by 0 and averaging over active rows"

Problem D7(a) ("active-row mask != -1"). Hunter: h-hunter. Scratch: `scratch/coord-4/h-hunter/d7_attack.py`.

**False statements and counterexamples.**
1. *"Mean over active rows is always defined."* With every row masked (a fully padded micro-batch, or a pipeline bubble),
   sum(mask*CE)/sum(mask) = 0/0 = **NaN**. Its gradient is NaN too and poisons W.
2. *"A masked row contributes 0 because its loss is multiplied by 0."* Padding rows often carry uninitialised or garbage
   hidden states. With h = NaN (or inf), CE_row = NaN and **0 * NaN = NaN**. `where(mask, CE, 0)` gives 0.
3. *"Target -1 is never dereferenced."* In NumPy/PyTorch fancy indexing, z[row, -1] silently reads column **M-1**. The
   in-place backward `grad[row, t] -= 1` then writes -1 into the last vocabulary column of a masked row. In a Triton
   kernel the same index is an out-of-bounds load or store.

```python
import numpy as np
np.seterr(all="ignore")
z = np.random.default_rng(0).standard_normal((4, 8)).astype(np.float32); t = np.array([-1, -1, -1, -1])
mask = t != -1; lse = np.log(np.exp(z).sum(1)); ce = lse - z[np.arange(4), t]
mean = np.sum(np.where(mask, ce, 0)) / np.sum(mask); print("mean:", mean); assert np.isnan(mean)
ce_pad = np.float32(np.nan); assert np.isnan(ce_pad * 0.0) and np.where(False, ce_pad, 0.0) == 0.0
g = np.exp(z - lse[:, None]); g[np.arange(4), t] -= 1.0; print("last col:", g[:, -1]); assert np.all(g[:, -1] < 0)
```

**What is true instead.** Use the rule safe_t = where(t >= 0, t, 0) for any gather, then apply select-based masking
everywhere: CE_row = where(active, LSE - z[safe_t], 0), grad_row = where(active, (p - e_safe_t)/max(N_active, 1), 0).
Divide by max(N_active, 1), or return 0 and flag it, so all-masked batches give loss 0 with zero gradient.
N_active must be a device scalar (one reduction) to keep zero host syncs. Inactive rows can skip the V loop entirely
(a row-level early exit), which also saves (1 - active fraction) of the FLOPs.
