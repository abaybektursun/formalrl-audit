# KILL-B2 — Gram-space accumulation horizon claims that are false

Parent problem: B2 (Gram-space `W`-accumulation, `Q = W_T X₀` with two `m×n` contractions). Recorded by
`math-swarm-2-minimax-bilinear`. Executable counterexample: `kills/b_track_hunter/break_H14.py` (1.3 s, exits 0 when it
reproduces). Engine: `(1,8,7)` operands, `u = 2⁻⁸`, binary32 accumulation.

| id | conjecture (dead) | counterexample | measured |
|---|---|---|---|
| B2-K1 | With every product in the engine, Gram accumulation (Newton–Schulz quintic, `A_{t+1} = q(A_t)² A_t`, `W_{t+1} = q(A_t)W_t`, `Q = mm(W_T, X₀)`) gives `‖QQᵀ − I‖₂ ≤ 0.05` whenever `κ(X₀) ≤ 2⁴` | `κ = 16`, `m = 32…256`: 0.06–0.14 (log-spaced or one-small spectra), 0.8–1.3 (half/half spectrum). The small eigenvalues `κ⁻²` of `A_t` drown in the `2⁻⁸` operand rounding | largest κ with error ≤ 0.05 (log-spaced family): `2³` |
| B2-K2 | If the `m×m` work is exact binary32 (only the two `m×n` products in the engine), the horizon is `κ ≤ 2¹²` | Error `≈ 0.33·κ·2⁻⁸` (log-spaced) to `≈ 1.0·κ·2⁻⁸` (half/half), independent of `m` and **unchanged with binary64 `m×m` work**: the single final contraction `rn(W_T)·rn(X₀)` with `‖W_T‖ ≈ κ` is the bottleneck. Binary32: 0.20 at `κ = 2⁸`, 2.0–2.4 at `2¹²` | largest κ with error ≤ 0.05: `2⁵` |

Consequence for B2: no polynomial basis or scaling *inside* the Gram iteration can lift the horizon beyond `Θ(1/(κu))`
while the final product rounds `W_T` entrywise to (1,8,7); remedies must change the final contraction (error-free split
of `W_T`) or restart (segmented accumulation). These are the subject of the B2 theorem.
| B2-K3 | Gram accumulation with binary32 `m×m` work and a 2-slice Ozaki split of `W_T` (3 engine GEMMs) reaches `‖QQᵀ − I‖ ≤ 0.05` for `κ ≤ 2¹⁰`; a restarted Gram scheme with `S` segments has error `≤ 3Suκ^{1/S} + 0.01` | Chain-independent: `X₀ = F + θ1hᵀ`, `F` = Hadamard columns (±1, `Fᵀ1 = 0`, rank `m − 1`), `θ = 2⁻⁹(1 − 2⁻¹²)`: `rn(X₀) = F` exactly, so every product `mm(·, X₀)` has rank `≤ m − 1` and `‖QQᵀ − I‖ = 1.0000` at `m = 2, 64, 512` (`κ = 512, 64.5, 22.65`) for every `S = 1…6`. Generic input also fails J5: Gaussian vectors, spectrum `{1 ×127, 2⁻¹⁰}`, `m = 128`, `n = 16384`: 0.294. Precondition for ANY scheme that rounds `X₀` to (1,8,7): `κ(X₀)·α(X₀)·2⁻⁸ < 1` (`α = ‖|X₀|‖₂/‖X₀‖₂`), roughly `κ < 257/√m`; the B1 drop-in's `safe` mode enforces it by a binary32 prefix | `kills/wave2_hunter/break_J5_J6.py` |
