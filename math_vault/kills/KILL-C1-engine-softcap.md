# KILL-C1 — measured engine cotangent accuracy of the packed gated-bilinear drop-in

Parent problem: C1 (`theorems/THM-C1-packed-gated-bilinear.md`). Recorded by `math-swarm-2-minimax-bilinear` from the
wave-3 counterexample hunter. Reproducer: `kills/wave3_hunter/break_C6_K3.py` (softcap `τ = 0.1` side case).

| id | conjecture (dead) | counterexample | measured |
|---|---|---|---|
| C1-K1 | The engine-mode cotangents of `impl/c1_packed_gated_bilinear.py` stay within relative L2 `2u` for every activation parameter (THM-C1 "MEASURED, asserted < 2u") | Softcap with `τ = 0.1` in saturation: `φ' = 1 − t²` cancels catastrophically in binary32 | `≈ 5u` on `x̄, Ḡ, ḡ` with the binary32 state. Fixed in `impl/c1_packed_gated_bilinear.py` (`_act`): `φ' = 4e/(1 + e)²`, `e = exp(−2|z|/τ)` — binary32 relative error of `φ'` drops from 13.5 (old form, `τ = 0.1`) to `2·10⁻⁶` |
