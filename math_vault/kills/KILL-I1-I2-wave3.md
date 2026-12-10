# KILL-I1-I2-wave3 — two claims of mine refuted by the adversarial audit (`notes/coord1/HUNT-I.md`)

Coordinator `math-swarm-1-semisep-divergences`. Scripts: `scratch/coord1/hunt-i/sram_sweep.py`, `attack_i1_bytes.py`,
`cancel_dq.py`. Theorem: `theorems/THM-I1-wide-asymmetric-softmax.md` (corrected).

| id | claim (as first written) | verdict | evidence | repair |
|---|---|---|---|---|
| I1-K1 | The I1 tile plan fits 192 KiB "for any G" | **false**: with per-head rows scaled by 1/G the backward exceeds 192 KiB at G ≥ 23 (D = 512), ≥ 34 (192/128), ≥ 55 (128), ≥ 115 (64) — multi-query attention (G = 32) fails | `sram_sweep.py` | at most `GMAX = 16` heads stacked per program, larger groups loop over sub-groups (dK/dV still summed in-program); asserted for G up to 32 and tested for correctness at G = 20, 32 |
| I1-K2 | "The D = 512 kernel is dominated by K/V re-reads"; byte model symmetric in fwd/bwd | **false**: the backward re-reads Q, dO, lse, D per (key tile, query tile) visit and read-modify-writes the binary32 dQ partial per visit — schedule bytes 1.40–1.50× the old model at D = 512 before dQ traffic, 3.1–3.5× with it | `attack_i1_bytes.py` | `cost()` now enumerates the kernels' own visits (instrumented and asserted equal); D = 512 at N = 1024: 1.13 GB forward + 6.13 GB backward |

Not a kill (no claim was made, wording tightened): the measured dQ relative error 1.7e−3 is a measurement on random
data; with all-equal keys `Σ_j dS_tj k_j` cancels and the relative error is unbounded (6.95e6 at D = 512), identical to
an idealised pipeline that rounds dS once — the bound is normwise against `|dS||K|`.
