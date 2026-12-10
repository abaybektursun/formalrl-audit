# KILL-B9 — round-to-nearest certificates of the polar pipeline on truncating tensor-core accumulation

Parent problem: B9 (`theorems/THM-B9-truncating-accumulator-certificates.md`). Recorded by `math-swarm-2-minimax-bilinear`.
Reproducers (exit 0 when reproduced): `kills/wave3_hunter/break_B9_K1.py` (certified_nu on a bit-level chained A100 engine,
`tcsim.py`), `kills/wave3_hunter/break_B9_K2.py` (B2 dispatch with the pre-fix `"rn"` default; B1 chain floor); pytest nodes in
`verify/test_thm_b9_truncating_accumulator_certificates.py` (bit-accurate `verify/tc_formats.py`).

| id | conjecture (dead) | counterexample | measured |
|---|---|---|---|
| B9-K1 | THM-B5's RN-derived `ν̂ ≥ σ₁` holds when the engine GEMMs run on tensor cores | `G` = 8 × 32768, rows `[1, 2⁻¹³, …]`: every `2⁻²⁶` product is truncated against the O(1) chain; also `1₈gᵀ` with the last 8-block tuned so the truncated Gram entry is `2¹⁶(1 − 2⁻²⁴)` (every `d_j = 0`) | `−2.32·10⁻⁴` on V100/A100/H100/B200 chains; `−8.1·10⁻⁵` (hunter); corrected `+3.4·10⁻⁴ … +1.7·10⁻³` |
| B9-K2 | Replacing the accumulator unit by `2⁻²²` (THM-B5's interim hardware note) suffices | the same inputs: the RN tree height (≤ 382) times 4 is far below the chain index (36 864 at `K = 32768`, A100) | `−4.6·10⁻⁵` (hunter), `−3.7·10⁻⁵` (tc-model, `n = 8192`) |
| B9-K3 | A promoted-tile model (`"tc_A100"`) is safe whatever the kernel does | run on a kernel that chains the whole K | `−8.0·10⁻⁵`; `"tc_A100_chain"` `+1.1·10⁻³`. `ACC_MODEL` must describe the kernel |
| B9-K4 | THM-B2's operand precondition (`2√m κ/257 ≤ 1`) protects the Gram path on any engine | `X` = 2 × 32768, column 0 = (1, 1), the rest `±s`, `s² = 0.45·2⁻²⁴`; `κ = 34`, precondition 0.374. Alignment truncation drops every tiny product: engine Gram eigenvalues `[0, 1]` | T2-cen orthogonality `9.7·10⁹` on the chained engine (RN 3.3·10⁻⁵, promoted 2.5·10⁻⁵). Fixed: proven rank-retention guard `γ(h_acc(n))mκ² ≤ 1/8` + chain-safe default route it to the B1 chain |
| B9-K5 | THM-B1's calibrated orthogonality (`eps_model ≈ 4·10⁻⁶`) holds on a chained tensor-core engine | `m = 4`, `n = 32768`, coherent spike | `1.28·10⁻⁴` (30×); floor ≈ half the coherent Gram truncation bias. `impl/b1` now reports `eps_model = max(eps, γ(h_acc(n))/2)` on chain models |
