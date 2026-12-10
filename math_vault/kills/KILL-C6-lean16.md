# KILL-C6 — where 16-bit saved pre-activations do NOT stay within 2x of the binary32-state gradient error

Parent problem: C6 (`theorems/THM-C6-lean16-saved-state.md`). Recorded by `math-swarm-2-minimax-bilinear`.
Executable counterexample: pytest node `test_bf16_exact_operands_refutes_measured_2x_but_stays_in_engine_budget` in
`verify/test_thm_c6_lean16_saved_state.py`; the no-bias-split case is measured in the sub-worker's sweep and explained by
THM-C6 Theorem C6.2 (the `u'|b|` term).

| id | conjecture (dead) | counterexample | measured |
|---|---|---|---|
| C6-K1 | Lean16 keeps every cotangent's *measured* error within 2x of the binary32-state engine error | Pure-bf16 pipeline: `x, W, D, ȳ` and biases already (1,8,7)-exact. The f32 state then yields `w̄` and `[ḡ; ū]` to binary32 accuracy (`4.0·10⁻⁵u`, `4.8·10⁻⁵u`) while lean16 cannot carry a 24-bit `Z` in 16 bits | lean16 `0.585u` (`w̄`), `0.438u` (`[ḡ; ū]`): ratio ≈ 10⁴, still `< 2u` (C1 budget); `x̄, Ḡ/Ū, D̄` 1.44–1.52× |
| C6-K2 | Rounding the full pre-activation `Z` (bias included) to (1,8,7) is as good as rounding `Z − b` | Gate bias `−6`, SiLU: the stored value carries `u'|b|`, unbounded relative to the engine bound that does not charge the binary32 bias | ratio 1.92–2.26 without the split vs 1.26–1.39 with it |
| C6-K3 | With the bias split, lean16's measured error stays within 2x of the f32-state error on every cotangent | Sign-coherent gate offset carried by `Gx` (not the bias): `x = c + noise`, `G_j = z*c + spread`, bias 0. Where `κ_φ' = |zφ''/φ'| ≫ 1` the relative error of `φ'(rn z)` is `≈ κ_φ'u'`, while the engine's actual `Z` error is ~`√d` below its bound | SiLU near `v = −1.27846`: `Ḡ`, `ḡ` 22.5u → 286.7u (12.8×, `H = 2880`); softcap `z/τ ≈ 3`: `Ḡ` 2.8×, `ḡ` 3.5× (> 2u). `x̄, Ū, ū, D̄, w̄` 1.00–1.02×. Bound-level C6.1/C6.2 still hold. `kills/wave3_hunter/break_C6_K3.py`; pytest `test_coherent_gate_offset_refutes_measured_2x_but_bounds_hold` |
| C6-K4 | Outside the C6-K3 points, `x̄, Ū, ū, D̄, w̄` stay within 2x under lean16 | Coherent SiLU gate pre-activations at `v ≈ −6` (`κ_φ ≈ 5`, acting through `φ`, so `Z̄U = wH̄⁰φ(zg)` moves too) | every key fails: `x̄` 2.98, `w̄` 2.62, `Ḡ` 3.15, `Ū` 3.25, `ḡ` 3.99, `ū` 4.35, `D̄` 4.45, up to 3.3u (> 2u); fixed by THM-C8 up16/auto |
