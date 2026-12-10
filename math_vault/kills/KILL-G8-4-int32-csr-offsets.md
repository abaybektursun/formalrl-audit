# KILL-G8-4 — int32 CSR offsets do not suffice for N = 10^6 documents of length ≤ 32768

**False statement (G8-4).** "int32 offsets suffice for N = 10^6 documents of length ≤ 32768."

**Counterexample.** `offsets[N] = Σ lengths` can reach `10^6 · 32768 = 3.2768·10^10 ≈ 15.3 · 2^31`. Already with
every length equal to 32768, `offsets[65536] = 2^31 > INT32_MAX`, so the 65,537-th offset overflows; with
`N = 10^6` any mean length above 2147.48 (e.g. all lengths 2148: `offsets[N] = 2.148·10^9`) overflows. A
cumulative sum in int32 (what `torch.cumsum(lengths.int())` or `std::partial_sum` into `int32_t` produce) wraps,
the buffer is no longer non-decreasing, and every offset used as a token index after the wrap is negative.

```python
import numpy as np
INT32_MAX = np.iinfo(np.int32).max
L = np.full(10**6, 32768, np.int64)
off64 = np.concatenate([[0], np.cumsum(L)])
assert off64[-1] == 32768 * 10**6 > INT32_MAX
off32 = np.concatenate([np.zeros(1, np.int32), np.cumsum(L.astype(np.int32), dtype=np.int32)])  # producer in int32: wraps
assert (np.diff(off32.astype(np.int64)) < 0).any()                 # not monotone -> CSR validation fails
assert off32[65537] < 0 and off64[65537] == 2**31 + 32768          # token index of doc 65537 is negative
# smallest uniform length that overflows at N = 10^6, and largest safe N at length 32768
assert 2148 * 10**6 > INT32_MAX >= 2147 * 10**6
assert 65535 * 32768 <= INT32_MAX < 65536 * 32768
# the WEIGHTS survive: int32 differences of the wrapped buffer are exact modulo 2^32 (|w| < 2^31)
assert off32.dtype == np.int32; w = np.diff(off32)                  # int32 subtraction wraps
assert np.array_equal(w.astype(np.int64), L)
print("KILL-G8-4 reproduced")
```

**What is true instead.**
* int32 offsets are safe iff `Σ lengths ≤ 2^31 − 1`: at the maximum length 32768 that is `N ≤ 65,535`; at
  `N = 10^6` it needs mean length `≤ 2147`. uint32 doubles it (`N ≤ 131,071` at length 32768).
* Use int64 offsets (8 MB at `N = 10^6`), or accept int32 only behind a guard `offsets[N] ≤ INT32_MAX` checked once
  on the host (the `O(1)` last element; no per-item branch).
* The BFD weights themselves are robust: `w_i = offsets[i+1] − offsets[i]` computed with wrapping int32/uint32
  arithmetic is exact as long as each `w_i < 2^31`, so a packer that only reads weights works even on a wrapped
  buffer; anything that uses offsets as token addresses (arena staging, `cu_seqlens` gather) does not.
* Counts are fine in int32: the per-thread histograms and their prefix sums are bounded by `N = 10^6`, and the
  bin index and in-row offsets by `N` and `C ≤ 32768`.
