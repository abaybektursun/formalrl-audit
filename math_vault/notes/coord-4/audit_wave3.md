# Audit wave 3: adversarial pass on H3, G6, H6 (w2-hunter, coord-4)

Scratch: `scratch/coord-4/w2-hunter/` (`h3_attack.py`, `h3_c.py`, `h3_d.py`, `h3_e.py`, `g6_attack.py`, `h6_fuzz.py`,
`snips/`, `build_kills.py`). Every kill snippet below exits 0 from the repository root in 0.04–1.15 s (re-run after writing).

## Verdicts

| claim | verdict | kill / evidence |
|---|---|---|
| H3-1 plug-in fixed-policy dL/da unbiased | **survives for a policy independent of ℓ̂** (affine in ℓ; correlated noise OK, error 0). **Refuted** when the same samples set the policy: plug-in E = 0, true E = +0.0315 | `kills/KILL-H3-1-same-sample-policy-gradient.md` |
| H3-2 plug-in bias ≤ Var/(2β) | **refuted**: Bernoulli-success losses, P = 8, β = 0.2, bias = 1.41 × Var/(2β) (P = 16: 2.37×; unbounded as β → 0). True: bias = β E log Σ q* e^{−δ/β} ≤ max_l β·CGF_{−δ_l}(1/β); Gaussian gives σ²/(2β) exactly; with one noisy depth the bound is σ²/(8β) | `kills/KILL-H3-2-plugin-bias-var-over-2beta.md` |
| H3-3 jackknife never worse | **refuted**: MSE 2.42× plug-in (P = 3, n = 3, β = 0.02); \|bias\| up to 16.7× (over-correction). JK ≥ plug-in always (concavity) | `kills/KILL-H3-3-jackknife-not-dominant.md` |
| H3-4 score function + LOO baseline unbiased | **survives for i.i.d. halts** (also with shared noisy ℓ̂; error 0). **Refuted** for distinct halts (w/o replacement), std-normalised advantages (4.7× / 3.8×, direction changes) and K = 1 (NaN) | `kills/KILL-H3-4-loo-baseline-sampling-scheme.md` |
| H3-5 Z = e^{−W/β} in (1,8,7) safe for β ≥ 1e-2 | **refuted**: Z = 0 for W ≥ 0.93 (W → +inf), overflow for W ≤ −0.887, subnormal 8.6 % error at W = 0.91. Safe iff \|W\|/β ≤ 87.3; use log-domain W (P9 Thm 9.2) or shifted Z | `kills/KILL-H3-5-z-storage-underflow.md` |
| H3-6 halting never costs more than P depths | **refuted**: dense 128-row tiles at hazard 0.3, P = 8: ratio 1.0000157; low hazard a = −14: 1.0000149 | `kills/KILL-H3-6-halting-compute-overhead.md` |
| G6-1 Lagrangian + rounding exact on class instances | **refuted**: OPT 3, dual 8/3, best Lagrangian minimiser 4 (optimum is non-supported) | `kills/KILL-G6-1-lagrangian-duality-gap.md` |
| G6-2 threshold structure with active E_max | **survives under exact H1** (400 random instances, 76 with E_max active, 0 mismatches). **Refuted** for the position-dependent ε_i² of THM-G1 §5 with (m, a, t) class-shared and H2/H3 true: OPT 1.1 at (Q, R), threshold 2.0; smooth sensitivity profiles up to 20 % worse | `kills/KILL-G6-2-threshold-position-dependent-error.md` |
| G6-3 (1+ε) rounding of e keeps optimum feasible | **refuted** both ways: round-up excludes OPT (cost 0 → 1), round-down returns error 2.08 > E_max 2.05. Only bicriteria holds | `kills/KILL-G6-3-geometric-rounding-feasibility.md` |
| H6-1 stacked = per-node bitwise | **refuted in the literal/Hydragen form** (straddling tile split at the fork or LSE merge: 19/50 rows differ). **Survives for the owner rule** of `impl/h6_batched_prefix_tree_attention.py`: 0/250 fuzz mismatches (nested forks in one block, zero-length nodes, forests, internal ends, W ∈ {1, 2, B_k, B_k+1, 7, ∞}, no sink, binary32/64/(1,8,7)) | `kills/KILL-H6-1-split-straddling-tile.md` |
| H6-2 any-order dK/dV reproducible | **refuted**: 24 branch orders → 12 bit patterns. Fixed-order `bwd_stacked` == `bwd_pernode` (0/80) but ≠ H1 GEMM `attn_bwd` (80/80) | `kills/KILL-H6-2-order-dependent-dkdv.md` |
| H6-3 B = 1 never regresses | **survives in the bytes/FLOPs model**: `plan()` returns `pernode` (no item with ≥ 2 streams). Caveat (not a kill): host-side `plan()` takes 0.146 ms at P = 1024 vs modelled fwd+bwd kernel 0.090 ms per layer. Cache the plan per tree (identical across layers) or compute it off the critical path | — |

## Other findings for the H6 owner (not on the claim list)
* The claimed HBM saving (B−1)·P key rows holds only for full causal attention. With W = 4096, B = 8, P = 32768 the model saves
  28,672 rows, not 229,376 (8× less), and the speedup falls from 1.102 to 1.058.
* `model()` at B = 8, P = 32768, L = 256, D = 128, H = nkv = 32 gives speedup **1.10 < 1.15** (the problem's target). With GQA
  (nkv = 8) KV bytes and the saving shrink further.
* `model()` counts one KV stream per query *node*. The per-node H1 kernel streams once per B_q *chunk*, so long branches are
  undercounted on both sides (the ratio is biased low; this is not a regression).

## Notes for the theorists
* H3 gradient: the estimator is unbiased iff the logits are independent of the loss noise (cross-fit). The A6.3(a) envelope
  makes the same-sample gradient identically 0, a silent failure.
* H3 targets: report the bias bound as a CGF / sub-Gaussian-proxy bound. Var/(2β) is only the second-order term.
* G6: under H1 the precision term depends only on counts, so exact count enumeration (no rounding, no duality gap) is the
  right tool. The Lagrangian is useful only as a pruning bound.
