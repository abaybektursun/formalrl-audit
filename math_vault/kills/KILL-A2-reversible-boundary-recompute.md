# KILL-A2-K1 — recovering boundary states by running the decaying recurrence backwards

Parent problem: A2 (`theorems/THM-A2-zero5d-chunked-adjoint.md`, Proposition 7).
Recorded by `math-swarm-1-semisep-divergences`.

**Dead conjecture.** "The chunk transfer `H_q = δ_q H_{q−1} + R_q` is affine in the state, so the backward pass can
recover `H_{q−1} = (H_q − R_q)/δ_q` from the final state alone: zero retained states and no forward re-sweep."

**Why it fails.** `δ_q = exp(Σ_{chunk} a_t)`. (1) A reset inside the chunk gives `δ_q = 0`: the map is not invertible.
(2) Otherwise the rounding error of `H_q − R_q` (relative to `|R_q|`, not to the small difference) is amplified by
`1/δ_q` per chunk, and compounds.

**Executable counterexample.** `python -m pytest verify/test_thm_a2_zero5d_chunked_adjoint.py -k reversible`
(`test_reversible_recomputation_of_boundary_states_is_unusable`), binary64, `C = 64`, `n = p = 4`, 8 chunks:

| decay | relative error of the recovered boundary state after 1, 2, …, 7 chunks |
|---|---|
| `Σ a ≈ −8.2` per chunk (`1/δ ≈ 3.6e3`) | 2.6e−13, 5.4e−10, 4.9e−6, 2.2e−2, 5.5e1, 1.0e5, 1.2e8 |
| `Σ a ≈ −81` per chunk (`1/δ ≈ 1.7e35`) | 1.0, 7.7e34, 3.7e70, 1.4e107, 1.8e140, 2.9e174, 7.7e206 |
| reset in the chunk | `δ = 0.0` exactly; division undefined |

Minimal standalone version:

```python
import numpy as np
rng = np.random.default_rng(0)
H = rng.standard_normal((4, 4)); states = [H]
deltas, Rs = [], []
for q in range(8):
    delta = np.exp(-8.0); R = rng.standard_normal((4, 4))
    H = delta * H + R; states.append(H); deltas.append(delta); Rs.append(R)
for q in range(7, 0, -1):                       # run the recurrence backwards
    H = (H - Rs[q]) / deltas[q]
    print(q, np.max(np.abs(H - states[q])) / np.max(np.abs(states[q])))
# prints errors growing by ~3e3 per step: 1e-13, 1e-9, 1e-6, 1e-2, 1e1, ...
```

**What works instead.** Store the `Q−1` boundary states (scheme (ii)), or every `⌈√Q⌉`-th one and recompute the rest
forward with the C×C-free transfer recurrence (THM-A2 Prop. 6). Chunks containing a reset are free checkpoints.

**Prior art** (literature scout, `notes/coord1/literature/LIT-A1-A2-D1.md` §3; not re-fetched by me): the same
obstruction is stated for reversible RNNs by MacKay, Vicol, Ba, Grosse (NeurIPS 2018, "cannot forget information from
their hidden state"; `log2(1/z)` bits per unit and step must be stored) and for momentum SGD by Maclaurin, Duvenaud,
Adams (2015). This record only adds the quantitative statement for the chunk transfer scan with resets.
