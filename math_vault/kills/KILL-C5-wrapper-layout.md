# KILL-C5 — the fused E2M1 adjoint wrapper trusted the caller's memory layout

Parent problem: C5 (`theorems/THM-C5-transposed-fused-e2m1-adjoint-dispatch-regret.md`); inherited by C7. Recorded by
`math-swarm-2-minimax-bilinear` from `hunter-w5`. Reproducer: `kills/wave5_hunter/break_C7_C5_strided_weights.py`.

| id | conjecture (dead) | counterexample | measured |
|---|---|---|---|
| C5-K1 | `adjoint(Zbar, codes, sc16, d)` returns the fixed-order adjoint for any `codes`/`sc16` arrays of the documented shape | `codes`/`sc16` passed as an expert-bank view `bank[:, e, :]`, in Fortran order, or `sc16` held as `int32`: `_p(a) = a.ctypes.data_as(...)` hands the kernel a pointer with no contiguity or dtype check | `c5.adjoint`, `c7.small_adjoint`, `c7.adjoint`, `c7.small_forward` return garbage without raising: error 0.22–0.36 of `max|Z̄||Ŵ|` vs `4.3·10⁻⁴` contiguous (C7 = C5 bit-identity still held — both read the same wrong memory). **Fixed in C5** (coordinator): `_w` coerces weight words to C-contiguous `uint8`/`uint16` with range and shape checks, and `_p` asserts C-contiguity (C5 25 tests, C2 116, C1 12 pass); C7's own wrappers are being fixed by its owner |
