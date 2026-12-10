# SYS-I1 — I1 tile programs: wide (512/512) and asymmetric (192/128) GQA online softmax, SRAM accounting, C++ loop nests, counters (agent sys-i1)

All tables below are rendered from JSON by `scratch/coord1/sys-i1/make_tables.py --render SYS-I1.template.md ...`
(no hand transcription). Labels: **[PROVED]** (argument given), **[VERIFIED]** (numerically; script, precision, seeds
given), **[MEASURED]** (wall/CPU time on this box), **[MODEL]** (GPU cost model with stated constants, not measured),
**[CONJECTURED]**.

| file (`/workspace/claude-work/scratch/coord1/sys-i1/`) | content |
|---|---|
| `i1_kern.cpp` | C++17 tile programs: `fwd_prog`, `kv_prog` (dK/dV, optional fused atomic dQ), `q_prog` (split dQ), `preprocess` (D, dsink); host grids; `double` exact build and `float` (1,8,7)-storage / binary32 build; tile-visit counters |
| `i1_lib.py` | ctypes wrapper, dense binary64 oracle (`ref_fwd`, `ref_bwd`), dense non-tiled (1,8,7)/binary32 emulation (`ref_fwd(mixed=True)`, `ref_bwd_mixed`) |
| `i1_model.py` → `i1_model.json` | SRAM accounting per buffer, GPU cost model, tile choice, alternatives, exact FLOP / exp / byte counters N = 1024…32768, W ∈ {0, 128, 1024, 4096} |
| `i1_verify.py` → `i1_verify.json` | binary64 build vs oracle (72 configs), bitwise invariances, (1,8,7) errors vs dense emulation, counters == executed loop nest |
| `i1_bench.py`, `run_bench.sh` → `bench/*.json` | CPU timings (1 thread, medians of 5, interleaved), final tiles; `bench_v1/` = an earlier full run with the c0 = 0 tiles |
| `make_tables.py` | all tables of this report |

## 0. Summary

* **Tiles (final, ≤ 192 KiB counting every buffer, table §3)** **[MODEL]** — rows are (head, position) pairs of the
  4 query heads of one KV group (R = 4 × positions):
  * (a) 512/512: forward R = 48 (4 × 12), BN = 64, K/V streamed as 128-wide slices through a 2-slot ring,
    188.4 KiB (O accumulator 96 KiB + Q 48 KiB + ring 32 KiB + S 12 KiB); backward KV program R = 16 (4 × 4), BN = 16,
    162.2 KiB (fused-dQ variant 170.2 KiB); dQ program R = 32 (4 × 8), BN = 16, 172.2 KiB.
  * (b) 192/128 native: forward R = 128 (4 × 32), BN = 64, 177.0 KiB; backward KV program R = 32 (4 × 8), BN = 64,
    176.5 KiB (fused variant R = 16, 156.2 KiB); dQ program R = 96 (4 × 24), BN = 16, 164.8 KiB.
* **Loop nests**: C++17 tile programs (`i1_kern.cpp`), one function per GPU program, index-only tile skipping and
  masking, (1,8,7) storage / binary32 accumulation, P and dS rounded to (1,8,7) before their products, sink folded
  into the online-softmax initial state. **[VERIFIED]** binary64 build = dense binary64 oracle to ≤ 3.7e−14 on 72
  configurations (non-divisible N, band, sink, 1 and 2 KV groups, both dQ variants); the (1,8,7) build has the same
  error as a dense non-tiled (1,8,7)/binary32 emulation (O 0.53 u8, dQ/dK/dV 0.41–0.47 u8); stacked ≡ per-head and
  native ≡ zero-padded **bitwise**; executed tile counts = model counts in 180 configurations.
* **Measured ratios [MEASURED, CPU, 1 thread, N = 1024…4096]** (the CPU is compute-bound, so these test FLOPs and
  schedule, not GPU memory traffic):
  * native 192/128 vs padded 192/192: forward 0.84–0.87× time (FLOP ratio 0.833), backward 0.86–0.88× (0.857);
    vs padded 256/256: forward 0.54–0.68×, backward 0.63–0.67×. The 33 % PV-FLOP cut is exact (128 vs 192 columns)
    and shows up in full; it is 16.7 % of forward and 14.3 % of split-backward MMA FLOPs.
  * GQA stacked vs one head per program (K/V shared by index): forward 0.94–0.98×, backward 0.89–0.98×; vs
    materialised ×4 replication: forward 0.92–0.98×, backward 0.88–0.99×. The gain is diagonal-tile waste
    (stacking uses 4× finer position blocks) plus, in the backward, no expanded dK/dV + reduction — **not** a ×4 cut of
    staged K/V traffic (§9).
  * band W = 128: forward 0.10–0.41×, backward 0.08–0.36× of full causal (FLOP ratios 0.07–0.34); W ≥ N runs the
    identical schedule (1.00×).
  * case (a) D_V split ×2 / ×4 (S recomputed per split): 1.44–1.45× / 2.22–2.26× slower → single pass.
  * backward split dQ program vs fused atomic dQ: split is 1.14–1.43× slower on the CPU (MMA FLOPs ×1.375–1.40).
* **GPU model** (H100-like constants, not measured): (b) forward ≈ 91 % of MMA peak, (b) backward programs 75–83 % (KV program L2-bound);
  (a) forward L2-bound at 36 % MMA utilisation and (a) KV program at 22 % — under the strict 192 KiB rule the 512-wide
  binary32 accumulators (O: 2 KiB/row; dK + dV: 4 KiB/key) cap R = 48 and BN = 16. The model prefers the split dQ
  program over atomics (split/fused 0.79–0.87× at 32 B/clk L2) but this flips for (b) at 64 B/clk (sensitivity table),
  i.e. it is hardware-dependent **[CONJECTURED]**; the CPU prefers fused.
* **Guard (§8)**: stacked GQA whenever G > 1, native D always, band path iff 0 < W < N, single pass for D_V = 512,
  fused atomic dQ by default and the split dQ program iff deterministic gradients are required. Every default is
  ≤ its baseline in counted MMA FLOPs, staged bytes and HBM bytes at every N ∈ {1024…32768} and measured ≤ 1.012× at
  N = 1024 (the 1.012 is band W = 1024 = N, the identical schedule, i.e. noise).

## 1. Problem and numerics conventions

Per KV head g the G = 4 query heads h = 4g … 4g+3 share K_g, V_g. S_tj = q_t·k_j/√D_QK for j ≤ t (and j > t − W with a
band), sink logit s_h = a key with value 0:  p_tj = e^{S_tj}/(e^{s_h} + Σ_j e^{S_tj}), o_t = Σ_j p_tj v_j,
lse_t = log(e^{s_h} + Σ_j e^{S_tj}). Backward: D_t = dO_t·o_t, dP = dO V^T, dS = P∘(dP − D), dQ = dS K/√d,
dK = Σ_h dS^T Q/√d, dV = Σ_h P^T dO, ds_h = −Σ_t e^{s_h − lse_t} D_t.

* Sink gradient **[PROVED]**: with the sink as an extra key of value 0, ∂L/∂S_{t,sink} = p_{t,sink}(dO_t·0 − D_t)
  (the softmax Jacobian row identity Σ_k p_tk dp_tk = dO_t·o_t = D_t still holds because the sink contributes 0 to
  o_t), and ∂S_{t,sink}/∂s_h = 1. The online softmax initialises m = s_h, l = 1, O = 0 (no sink: m = −∞, l = 0),
  so the sink costs nothing inside the tile loop. The dense oracle's gradients match central differences to
  ≤ 1.5e−9 (h = 1e−6, binary64, N = 9, D = (5, 3), W ∈ {0, 4}, sink on/off) **[VERIFIED]**.
* (1,8,7) build: Q, K, V, O, dO stored in (1,8,7) (uint16 bits); S, dP, m, l, lse, D, O-accumulator, dK, dV, dQ in
  binary32; **P rounded to (1,8,7) before PV and before dV += P^T dO; dS rounded to (1,8,7) before dK += dS^T Q and
  dQ += dS K; the row sum l uses the unrounded binary32 P** (FA2/FA3 convention). The 1/√d scale is applied to S in
  binary32 and to dK, dQ once at the end. Masked entries are set by selects: P = select(mask, exp(S − lse), 0) and
  dS = select(mask, P(dP − D), 0). Selecting dS rather than multiplying by P = 0 changes nothing for finite inputs
  (`i1_verify.json` is identical before and after) and removes the dO → dK NaN path (§5). Products of two (1,8,7)
  numbers are exact in binary32, so FMA contraction cannot change any matmul result.
* exp: binary64 build uses libm; binary32 build uses a branch-free Cody–Waite + degree-6 polynomial (Cephes expf
  coefficients) so the softmax vectorises; masked entries (−∞) give exactly 0.

## 2. Loop nests (one function = one GPU tile program; host only enumerates the grid)

Program rows are (head, position) pairs: r = hh·BMt + i ↔ (head 4g + hh, position t0 + i), R = 4·BMt (GQA stacked).
Tile skipping and masking are **index-only** (program id + loop index): `key_range`, `query_range`, `tile_full`,
`valid` in `i1_kern.cpp`; masks are selects, never data-dependent branches. Tails (N not a multiple of BMt / BN) are
handled by zero-filled loads and the `t < N`, `j < N` predicate.

```
fwd_prog(g, qb):                                        # grid (Hkv, ceil(N / BMt)); BMt = R / 4
  Q_s[R, Dqk]  <- (1,8,7) rows (4g+hh, t0+i)            # resident (staged transposed on the CPU)
  m[R] <- s_h or -inf ; l[R] <- 1 or 0 ; O_acc[R, Dv] <- 0             # binary32
  for jt in key_range(t0):                              # causal / band tile skipping (static bounds)
    S[R, BN] = sum_{s in 128-slices of Dqk} Q_s[:, s] @ ring.load(K[g, j0:j0+BN, s])^T
    S *= 1/sqrt(Dqk); if !tile_full(t0, j0): S = where(valid(t, j), S, -inf)
    m' = max(m, rowmax S); mu = (m' == -inf ? 0 : m'); alpha = exp(m - mu)
    P = exp(S - mu); l = alpha*l + rowsum(P); P = rn187(P) (in place); O_acc *= alpha
    for s in 128-slices of Dv: O_acc[:, s] += P @ ring.load(V[g, j0:j0+BN, s]); m = m'
  O <- rn187(O_acc / l); lse <- m + log l

kv_prog(g, kt):                                         # grid (Hkv, ceil(N / BN))
  K_s[BN, Dqk], V_s[BN, Dv] <- (1,8,7); dK_acc, dV_acc <- 0 (binary32)
  for qb in query_range(j0):                            # t >= j0 (and t < j0 + BN - 1 + W)
    Q_s, dO_s, lse, D <- stage ring (2 stages)          # rows of all 4 heads of the group
    S = Q_s K_s^T ; dP = dO_s V_s^T ; P = exp(S/sqrt(d) - lse) masked -> 0
    dS = P*(dP - D) ; Pr = rn187(P), dSr = rn187(dS) (in place)
    dV_acc += Pr^T dO_s ; dK_acc += dSr^T Q_s           # the 4 heads are summed here: no dK/dV expansion, no atomics
    [fused variant] dQ_hbm[rows] +=atomic dSr K_s       # binary32 RED per 128-column slice
  dK <- dK_acc / sqrt(d) ; dV <- dV_acc

q_prog(g, qb):   (split variant, deterministic)        # grid (Hkv, ceil(N / BMt))
  Q_s, dO_s, lse, D resident; dQ_acc <- 0
  for jt in key_range(t0): K tile, V slices; S, dP, P, dS as above; dQ_acc += dSr @ K_tile
  dQ <- dQ_acc / sqrt(d)
preprocess: D_t = dO_t . O_t (stored (1,8,7) O), ds_h = -sum_t exp(s_h - lse_t) D_t   (one row pass)
```

## 3. Tile choice and SRAM accounting (≤ 192 KiB counting every per-program buffer)

Accounting convention: operands (1,8,7) = 2 B, accumulators / statistics binary32 = 4 B; P and dS overwrite the
binary32 S / dP tile (no extra buffer); shared memory AND accumulator registers are counted together (the strict
reading of the 192 KiB rule). Tile rule **[MODEL]**: SRAM ≤ 192 KiB, ≥ 2 stages on the streamed operand, minimise
modelled clocks per useful (row, key) pair at N = 4096 causal with exact tile counts (diagonal waste is charged).
Per-SM per-clock constants (H100-SXM-like): (1,8,7) MMA 4096 FLOP, exp 16, binary32 ALU 128, L2→SRAM 32 B,
tile cost = max(MMA, L2, SFU+ALU) + 128 clk fixed per tile.

| case | program | R rows | positions/head (R/4) | BN keys | stages | K/V staging | SRAM KiB | clk/tile MMA / L2 / SFU+ALU | bound | FLOP per staged B | model MMA util. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) D_QK = D_V = 512 | forward | 48 | 12 | 64 | 2 | slice | 188.4 | 1536 / 4096 / 507 | l2 | 48 | 36.4% |
| (a) D_QK = D_V = 512 | bwd KV (split dQ) | 16 | 4 | 16 | 2 | - | 162.2 | 256 / 1028 / 24 | l2 | 32 | 22.1% |
| (a) D_QK = D_V = 512 | bwd KV (fused dQ, atomics) | 16 | 4 | 16 | 2 | - | 170.2 | 320 / 2052 / 24 | l2 | 20 | 14.7% |
| (a) D_QK = D_V = 512 | bwd dQ program | 32 | 8 | 16 | 2 | - | 172.2 | 384 / 1024 / 48 | l2 | 48 | 33.3% |
| (b) D_QK = 192, D_V = 128 | forward | 128 | 32 | 64 | 2 | slice | 177.0 | 1280 / 1280 / 968 | mma | 128 | 90.9% |
| (b) D_QK = 192, D_V = 128 | bwd KV (split dQ) | 32 | 8 | 64 | 2 | - | 176.5 | 640 / 648 / 192 | l2 | 126 | 82.5% |
| (b) D_QK = 192, D_V = 128 | bwd KV (fused dQ, atomics) | 16 | 4 | 64 | 2 | - | 156.2 | 416 / 708 / 96 | l2 | 75 | 49.8% |
| (b) D_QK = 192, D_V = 128 | bwd dQ program | 96 | 24 | 16 | 2 | - | 164.8 | 384 / 320 / 144 | mma | 154 | 75.0% |

*(a) D_QK = D_V = 512 -- forward: R = 48 (4 heads x 12 positions), BN = 64*

| buffer | bytes | KiB |
|---|---|---|
| Q tile (1,8,7) [R x Dqk] | 49152 | 48.00 |
| O accumulator binary32 [R x Dv] | 98304 | 96.00 |
| m, l binary32 [R] | 384 | 0.38 |
| S / P tile binary32 [R x BN] (P rounded in place) | 12288 | 12.00 |
| K/V slice ring 2 x [BN x 128] (1,8,7) | 32768 | 32.00 |
| **total** (cap 192 KiB = 196608 B) | **192896** | **188.38** |

*(a) D_QK = D_V = 512 -- backward KV program (split dQ): R = 16 (4 heads x 4 positions), BN = 16*

| buffer | bytes | KiB |
|---|---|---|
| K tile (1,8,7) [BN x Dqk] | 16384 | 16.00 |
| V tile (1,8,7) [BN x Dv] | 16384 | 16.00 |
| dK accumulator binary32 [BN x Dqk] | 32768 | 32.00 |
| dV accumulator binary32 [BN x Dv] | 32768 | 32.00 |
| Q + dO tiles 2 x [R x (Dqk+Dv)] (1,8,7) | 65536 | 64.00 |
| lse, D 2 x [R] binary32 | 256 | 0.25 |
| S/P + dP/dS binary32 [R x BN] x 2 | 2048 | 2.00 |
| **total** (cap 192 KiB = 196608 B) | **166144** | **162.25** |

*(a) D_QK = D_V = 512 -- backward KV program (fused dQ): R = 16 (4 heads x 4 positions), BN = 16*

| buffer | bytes | KiB |
|---|---|---|
| K tile (1,8,7) [BN x Dqk] | 16384 | 16.00 |
| V tile (1,8,7) [BN x Dv] | 16384 | 16.00 |
| dK accumulator binary32 [BN x Dqk] | 32768 | 32.00 |
| dV accumulator binary32 [BN x Dv] | 32768 | 32.00 |
| Q + dO tiles 2 x [R x (Dqk+Dv)] (1,8,7) | 65536 | 64.00 |
| lse, D 2 x [R] binary32 | 256 | 0.25 |
| S/P + dP/dS binary32 [R x BN] x 2 | 2048 | 2.00 |
| dQ partial slice binary32 [R x 128] | 8192 | 8.00 |
| **total** (cap 192 KiB = 196608 B) | **174336** | **170.25** |

*(a) D_QK = D_V = 512 -- backward dQ program: R = 32 (4 heads x 8 positions), BN = 16*

| buffer | bytes | KiB |
|---|---|---|
| Q tile (1,8,7) [R x Dqk] | 32768 | 32.00 |
| dO tile (1,8,7) [R x Dv] | 32768 | 32.00 |
| dQ accumulator binary32 [R x Dqk] | 65536 | 64.00 |
| lse, D binary32 [R] | 256 | 0.25 |
| K tiles 2 x [BN x Dqk] (1,8,7) | 32768 | 32.00 |
| V slice ring 2 x [BN x 128] (1,8,7) | 8192 | 8.00 |
| S/P + dP/dS binary32 [R x BN] x 2 | 4096 | 4.00 |
| **total** (cap 192 KiB = 196608 B) | **176384** | **172.25** |

*(b) D_QK = 192, D_V = 128 -- forward: R = 128 (4 heads x 32 positions), BN = 64*

| buffer | bytes | KiB |
|---|---|---|
| Q tile (1,8,7) [R x Dqk] | 49152 | 48.00 |
| O accumulator binary32 [R x Dv] | 65536 | 64.00 |
| m, l binary32 [R] | 1024 | 1.00 |
| S / P tile binary32 [R x BN] (P rounded in place) | 32768 | 32.00 |
| K/V slice ring 2 x [BN x 128] (1,8,7) | 32768 | 32.00 |
| **total** (cap 192 KiB = 196608 B) | **181248** | **177.00** |

*(b) D_QK = 192, D_V = 128 -- backward KV program (split dQ): R = 32 (4 heads x 8 positions), BN = 64*

| buffer | bytes | KiB |
|---|---|---|
| K tile (1,8,7) [BN x Dqk] | 24576 | 24.00 |
| V tile (1,8,7) [BN x Dv] | 16384 | 16.00 |
| dK accumulator binary32 [BN x Dqk] | 49152 | 48.00 |
| dV accumulator binary32 [BN x Dv] | 32768 | 32.00 |
| Q + dO tiles 2 x [R x (Dqk+Dv)] (1,8,7) | 40960 | 40.00 |
| lse, D 2 x [R] binary32 | 512 | 0.50 |
| S/P + dP/dS binary32 [R x BN] x 2 | 16384 | 16.00 |
| **total** (cap 192 KiB = 196608 B) | **180736** | **176.50** |

*(b) D_QK = 192, D_V = 128 -- backward KV program (fused dQ): R = 16 (4 heads x 4 positions), BN = 64*

| buffer | bytes | KiB |
|---|---|---|
| K tile (1,8,7) [BN x Dqk] | 24576 | 24.00 |
| V tile (1,8,7) [BN x Dv] | 16384 | 16.00 |
| dK accumulator binary32 [BN x Dqk] | 49152 | 48.00 |
| dV accumulator binary32 [BN x Dv] | 32768 | 32.00 |
| Q + dO tiles 2 x [R x (Dqk+Dv)] (1,8,7) | 20480 | 20.00 |
| lse, D 2 x [R] binary32 | 256 | 0.25 |
| S/P + dP/dS binary32 [R x BN] x 2 | 8192 | 8.00 |
| dQ partial slice binary32 [R x 128] | 8192 | 8.00 |
| **total** (cap 192 KiB = 196608 B) | **160000** | **156.25** |

*(b) D_QK = 192, D_V = 128 -- backward dQ program: R = 96 (4 heads x 24 positions), BN = 16*

| buffer | bytes | KiB |
|---|---|---|
| Q tile (1,8,7) [R x Dqk] | 36864 | 36.00 |
| dO tile (1,8,7) [R x Dv] | 24576 | 24.00 |
| dQ accumulator binary32 [R x Dqk] | 73728 | 72.00 |
| lse, D binary32 [R] | 768 | 0.75 |
| K tiles 2 x [BN x Dqk] (1,8,7) | 12288 | 12.00 |
| V slice ring 2 x [BN x 128] (1,8,7) | 8192 | 8.00 |
| S/P + dP/dS binary32 [R x BN] x 2 | 12288 | 12.00 |
| **total** (cap 192 KiB = 196608 B) | **168704** | **164.75** |

Sensitivity of the tile choice to the two least certain model constants (fixed clocks per tile, L2→SRAM bytes per
clock per SM); the final choice is the row (128, 32):

| case | fixed clk/tile | L2 B/clk/SM | fwd | KV (split) | KV (fused) | dQ prog | model bwd split / fused time |
|---|---|---|---|---|---|---|---|
| (a) D_QK = D_V = 512 | 0 | 16 | R 48 / BN 16 | R 16 / BN 16 | R 16 / BN 16 | R 32 / BN 16 | 0.750 |
| (b) D_QK = 192, D_V = 128 | 0 | 16 | R 192 / BN 16 | R 16 / BN 64 | R 16 / BN 64 | R 96 / BN 16 | 0.758 |
| (a) D_QK = D_V = 512 | 0 | 32 | R 48 / BN 16 | R 16 / BN 16 | R 16 / BN 16 | R 32 / BN 16 | 0.750 |
| (b) D_QK = 192, D_V = 128 | 0 | 32 | R 128 / BN 32 | R 16 / BN 64 | R 16 / BN 64 | R 96 / BN 16 | 0.818 |
| (a) D_QK = D_V = 512 | 0 | 64 | R 48 / BN 16 | R 16 / BN 16 | R 16 / BN 16 | R 32 / BN 16 | 0.750 |
| (b) D_QK = 192, D_V = 128 | 0 | 64 | R 64 / BN 32 | R 16 / BN 48 | R 16 / BN 64 | R 64 / BN 16 | 1.375 |
| (a) D_QK = D_V = 512 | 64 | 16 | R 48 / BN 48 | R 16 / BN 16 | R 16 / BN 16 | R 32 / BN 16 | 0.762 |
| (b) D_QK = 192, D_V = 128 | 64 | 16 | R 192 / BN 16 | R 32 / BN 64 | R 16 / BN 64 | R 96 / BN 16 | 0.775 |
| (a) D_QK = D_V = 512 | 64 | 32 | R 48 / BN 48 | R 16 / BN 16 | R 16 / BN 16 | R 32 / BN 16 | 0.773 |
| (b) D_QK = 192, D_V = 128 | 64 | 32 | R 128 / BN 64 | R 32 / BN 64 | R 16 / BN 64 | R 96 / BN 16 | 0.847 |
| (a) D_QK = D_V = 512 | 64 | 64 | R 48 / BN 64 | R 16 / BN 16 | R 16 / BN 16 | R 32 / BN 16 | 0.794 |
| (b) D_QK = 192, D_V = 128 | 64 | 64 | R 128 / BN 64 | R 48 / BN 48 | R 16 / BN 64 | R 64 / BN 48 | 1.302 |
| (a) D_QK = D_V = 512 | 128 | 16 | R 48 / BN 48 | R 16 / BN 16 | R 16 / BN 16 | R 32 / BN 16 | 0.773 |
| (b) D_QK = 192, D_V = 128 | 128 | 16 | R 192 / BN 16 | R 32 / BN 64 | R 16 / BN 64 | R 96 / BN 16 | 0.791 |
| (a) D_QK = D_V = 512 | 128 | 32 | R 48 / BN 64 | R 16 / BN 16 | R 16 / BN 16 | R 32 / BN 16 | 0.794 |
| (b) D_QK = 192, D_V = 128 | 128 | 32 | R 128 / BN 64 | R 32 / BN 64 | R 16 / BN 64 | R 96 / BN 16 | 0.871 |
| (a) D_QK = D_V = 512 | 128 | 64 | R 48 / BN 64 | R 16 / BN 16 | R 16 / BN 16 | R 32 / BN 16 | 0.834 |
| (b) D_QK = 192, D_V = 128 | 128 | 64 | R 128 / BN 64 | R 48 / BN 48 | R 16 / BN 64 | R 64 / BN 48 | 1.240 |
| (a) D_QK = D_V = 512 | 256 | 16 | R 48 / BN 64 | R 16 / BN 16 | R 16 / BN 16 | R 32 / BN 16 | 0.794 |
| (b) D_QK = 192, D_V = 128 | 256 | 16 | R 192 / BN 16 | R 32 / BN 64 | R 16 / BN 64 | R 96 / BN 16 | 0.820 |
| (a) D_QK = D_V = 512 | 256 | 32 | R 48 / BN 64 | R 16 / BN 16 | R 16 / BN 16 | R 32 / BN 16 | 0.834 |
| (b) D_QK = 192, D_V = 128 | 256 | 32 | R 128 / BN 64 | R 32 / BN 64 | R 16 / BN 64 | R 64 / BN 48 | 0.888 |
| (a) D_QK = D_V = 512 | 256 | 64 | R 48 / BN 64 | R 16 / BN 16 | R 16 / BN 16 | R 32 / BN 16 | 0.900 |
| (b) D_QK = 192, D_V = 128 | 256 | 64 | R 128 / BN 64 | R 48 / BN 48 | R 32 / BN 48 | R 64 / BN 48 | 1.209 |

Design decisions **[MODEL unless marked]**:

* **Where the 512-wide binary32 O accumulator lives (case a):** in program SRAM (counted), all four 128-slices at once:
  R = 48 rows (4 heads × 12 positions) → O 96 KiB + Q 48 KiB + K/V slice ring 2 × [64 × 128] 32 KiB + S 12 KiB =
  188.4 KiB. R = 64 would need Q + O = 192 KiB alone. Consequence: the forward stages 2 KiB of K/V per key for only
  48 rows → 48 FLOP per staged byte → L2-bound (36 % modelled MMA utilisation). Splitting D_V across programs raises R
  but multiplies the S = QK^T work; it loses in the model (§4: ×1.13 / ×1.29) and on the CPU (§6: ×1.4 / ×2.2).
  Note: R = 48 is a multiple of 16 (mma.sync m16n8k16) but not of 64 (Hopper wgmma M = 64); on a wgmma-only target
  the best in-budget option is the D_V split ×2 with R = 64 (model ×1.13).
* **Backward = KV program + (optionally) dQ program.** The KV program keeps K, V and the binary32 dK, dV accumulators
  for BN keys and loops over the query tiles of all 4 heads of the group, so the group sum Σ_h of dK, dV happens in
  SRAM: no ×4 expanded dK/dV buffer, no reduction pass, no atomics for dK/dV. dQ either (fused, FA2/FA3 style) as a
  binary32 atomic add of the R × D_QK tile partial per (query tile, key tile), or (split) in a separate dQ program that
  recomputes S, P, dP (MMA FLOPs ×1.375 for b, ×1.40 for a) but is deterministic and atomic-free. Both are
  implemented; the guard (§8) picks.
* **Case (a) backward is the weak spot:** K, V (2 KiB/key) + dK, dV binary32 (4 KiB/key) force BN = 16 → 32 FLOP per
  staged byte in the KV program (22 % modelled MMA utilisation); the whole (split) backward is modelled at 4.8× the forward
  time per pair (MMA-FLOP ratio 3.5 split, 2.5 fused). If accumulators may live in a separate ~256 KiB register file (H100-style,
  only shared memory counted against 192 KiB), the same model gives R = 64 for the forward (×1.33 faster) and BN = 32
  for the KV program (×2.0 faster) — the strict "all buffers ≤ 192 KiB" reading costs case (a) about that much.
* **Rejected staging variants:** whole K+V tiles per stage for D = 512 (2 stages × 64 keys × 2 KiB = 256 KiB) do not
  fit; the 128-slice ring is what makes BN = 64 possible in the forward. Padding (192 → 256, 128 → 192) also costs SRAM:
  it forces smaller R / BN (table §4), which is why the modelled time penalty exceeds the FLOP penalty.

## 4. Alternatives

| case (a) forward | programs per query tile | MMA FLOP x | R | BN | SRAM KiB | FLOP/staged B | model clk per useful pair (N=4096) | vs single pass |
|---|---|---|---|---|---|---|---|---|
| single pass (O 512 wide in SRAM) | 1 | 1.00 | 48 | 64 | 188.4 | 48 | 1.404 | 1.00 |
| D_V split x2 (S recomputed x2) | 2 | 1.50 | 64 | 64 | 176.5 | 64 | 1.587 | 1.13 |
| D_V split x4 = recompute S per 128-slice | 4 | 2.50 | 96 | 48 | 186.8 | 96 | 1.805 | 1.29 |

| case (b) | fwd MMA FLOP x | PV FLOP x | bwd (fused, 5 products) MMA FLOP x | best fwd R | BN | fwd SRAM KiB | model fwd time x | model bwd (split) time x |
|---|---|---|---|---|---|---|---|---|
| native 192/128 | 1.000 | 1.000 | 1.000 | 128 | 64 | 177.0 | 1.000 | 1.000 |
| pad V 128->192 (192/192) | 1.200 | 1.500 | 1.154 | 128 | 32 | 177.0 | 1.263 | 1.220 |
| pad QK 192->256 (256/192) | 1.400 | 1.500 | 1.385 | 128 | 16 | 177.0 | 1.624 | 1.756 |
| pad both (256/256) | 1.600 | 2.000 | 1.538 | 96 | 48 | 186.8 | 2.101 | 2.044 |

| case | program rows | R | BN | model fwd clk/pair | model bwd split clk/pair |
|---|---|---|---|---|---|
| (a) D_QK = D_V = 512 | stacked G=4 | 48 | 64 | 1.4042 | 6.7904 |
| (a) D_QK = D_V = 512 | one head per program | 48 | 48 | 1.4267 | 6.7992 |
| (b) D_QK = 192, D_V = 128 | stacked G=4 | 128 | 64 | 0.1745 | 0.7219 |
| (b) D_QK = 192, D_V = 128 | one head per program | 128 | 64 | 0.1772 | 0.7310 |

* Case (a): every D_V split loses although it raises R (48 → 64 → 96): the extra S recomputation (×1.5, ×2.5 MMA
  FLOPs) outweighs the better staging intensity **[MODEL]**; measured on the CPU the split costs close to its FLOP
  ratio (§6) **[MEASURED]**.
* Case (b): padding costs its FLOP ratio plus SRAM pressure: 256/192 and 256/256 can no longer hold R = 128 with
  BN = 64 **[MODEL]**. There is no hardware-granularity argument for padding: 192 and 128 are multiples of 16 (MMA K
  and N granularity) and 192 × 2 B = 384 B = 3 × 128 B rows (TMA/swizzle friendly).
* GQA at equal tiles: stacking vs one head per program changes only the diagonal waste (≤ 2 % at N = 4096 in the
  model), because at a fixed SRAM budget R is fixed and the staged K/V bytes per (row, key) pair are 2(D_QK+D_V)/R in
  both layouts (§9).

## 5. Verification

binary64 build vs dense binary64 oracle: 72 configurations, worst relative error 3.71e-14 (tolerance 1e-11) -> passed = True

| invariance check (binary32 build) | O_bitwise | lse_bitwise | dQ_split_bitwise | dK_rel | dV_rel |
|---|---|---|---|---|---|
| a_W0_stacked_vs_perhead | True | True | True | 5.65e-07 | 5.66e-07 |
| a_W50_stacked_vs_perhead | True | True | True | 1.57e-07 | 1.34e-07 |
| b_W0_stacked_vs_perhead | True | True | True | 5.38e-07 | 5.13e-07 |
| b_W50_stacked_vs_perhead | True | True | True | 1.57e-07 | 1.20e-07 |

| padding check (binary32 build) | O_bitwise | lse_bitwise | grads_bitwise | pad_columns_zero |
|---|---|---|---|---|
| native_vs_pad_192_192 | True | True | True | True |
| native_vs_pad_256_192 | True | True | True | True |
| native_vs_pad_256_256 | True | True | True | True |

| case_W (N = 1024) | O tiled / dense [u8] | lse tiled / dense [rel] | dQ fused / split / dense [u8] | dK [u8] | dV [u8] | ds [u8] |
|---|---|---|---|---|---|---|
| a_W0 | 0.532 / 0.537 | 3.25e-08 / 3.06e-08 | 0.460 / 0.460 / 0.460 | 0.465 / 0.465 / 0.465 | 0.413 / 0.413 / 0.413 | 1.095 / 1.095 / 1.220 |
| a_W128 | 0.538 / 0.545 | 3.85e-08 / 3.55e-08 | 0.460 / 0.460 / 0.461 | 0.456 / 0.456 / 0.457 | 0.426 / 0.426 / 0.426 | 0.706 / 0.706 / 0.961 |
| b_W0 | 0.532 / 0.537 | 3.12e-08 / 3.05e-08 | 0.464 / 0.464 / 0.464 | 0.462 / 0.462 / 0.463 | 0.442 / 0.442 / 0.442 | 0.427 / 0.427 / 0.441 |
| b_W128 | 0.534 / 0.541 | 3.75e-08 / 3.63e-08 | 0.449 / 0.449 / 0.449 | 0.444 / 0.444 / 0.444 | 0.417 / 0.417 / 0.417 | 0.127 / 0.127 / 0.117 |

* Part 1 **[VERIFIED]**: binary64 build of `i1_kern.cpp` vs the dense binary64 oracle `i1_lib.ref_fwd/ref_bwd`
  (itself checked against central differences, §1): O, lse, dQ, dK, dV, ds for both D cases, N ∈ {1, 2, 15, 77, 200,
  260, 333} (non-divisible by every tile), W ∈ {0, 1, 7, 33, 64, 128, 1000}, sink on/off, Hq/Hkv ∈ {4/1, 8/2},
  production and odd tiles, stacked and per-head, fused and split dQ; error = ‖x − x_ref‖_F / max(‖x_ref‖_F, 1)
  (the floor matters only for N = 2, W = 1 where dQ = dK = 0 exactly); seeds `1000 N + W`; script `i1_verify.py`.
* Part 2 **[VERIFIED]** (binary32 build, N = 300, seeds 7/8): stacked and per-head programs give **bitwise identical**
  O, lse and split-dQ (same BN; fully-masked trailing / leading tiles are exact no-ops: α = exp(0) = 1, P = 0), dK, dV
  agree to ≤ 5.7e−7 (different summation order over the 4 heads); native 192/128 equals the zero-padded 192/192,
  256/192, 256/256 kernels **bitwise** in O, lse, dQ, dK, dV when the native scale 1/√192 is passed (adding exact
  zeros never changes a binary32 sum) — padding buys nothing numerically.
* Part 3 **[VERIFIED]** (N = 1024, 4 heads, seeds 11 / 139, final tiles): the tiled (1,8,7)/binary32 kernels have the
  same normwise errors as a dense, non-tiled (1,8,7)/binary32 emulation (≈ 0.53 u8 on O, dominated by the final
  (1,8,7) cast — the unrounded O has 0.33 u8; ≈ 0.41–0.47 u8 on dQ, dK, dV; ds 0.13–1.10 u8 tiled vs 0.12–1.22 u8
  dense (a binary32 sum over N terms); lse 3–4e−8 relative): tiling and the
  online softmax add no measurable error; fused and split dQ agree to the printed digits.
* Part 4 **[VERIFIED]**: the executed loop nest's tile-visit counters (forward tiles, masked forward tiles, KV-program
  query-tile visits, dQ-program tiles and masked tiles) equal `i1_model` counters in all 180 configurations
  (N ∈ {1, 77, 1000, 1024, 2048} × W ∈ {0, 1, 100, 128, 1024, 5000} × 3 tile sets × stacked/per-head).
* dK/dV accumulation depth (caveat raised by prec-i; see PREC-I.md, block "Differences reported by alg-i"):
  - **The issue.** On a GPU the KV program contracts R stacked rows inside one MMA, then does one binary32 add into
    dK/dV per query tile. That is ≈ 4N/R adds per entry: N/4 for (a) with R = 16, N/8 for (b) with R = 32. The worst-case
    term γ_{4N/R} at N = 32768 is 4.9e−4 = 0.125 u8 for (a) and 2.4e−4 = 0.063 u8 for (b); at N = 16384 it is
    0.063 / 0.031 u8.
  - **Size in practice.** prec-i puts the probabilistic size at ≈ √(N/4)·u32 ≈ 5e−6, invisible next to the (1,8,7)
    roundings. Their measured error/bound ratios at the impl tiles are ≤ 0.78 (dV) / 0.26 (dK) for 192/128 and
    ≤ 0.69 / 0.06 for 512.
  - **The CPU code is worse.** Its FMA chain over rows is sequential: 4N adds per entry. It still matches the dense
    emulation at N = 1024 (part 3).
  - **No in-budget fix [MODEL, `i1_model.sram_kv`].**
    - A two-level sum (a second binary32 dK/dV partial flushed every few query tiles) needs +64 KiB for (a) and
      +80 KiB for (b): 226 KiB and 256 KiB, both over the 192 KiB cap.
    - More rows per add: (a) fits only at R = 32 with a single Q/dO stage (164.2 KiB), which halves the depth but
      loses double buffering. (b) cannot go past R = 32 (R = 64 needs 192.5 KiB).
    - Splitting the query range of each KV program into S parts with binary32 partials in HBM costs
      S × 537 MB for (a) and S × 168 MB for (b) at N = 32768, against 873 / 282 MB of compulsory backward traffic.
  - **Recommendation:** keep the tiles and state the worst-case term. Revisit only if a strict worst-case bound at
    N ≥ 16384 is required.
* Non-finite inputs **[VERIFIED]** (prompted by alg-i's i2 reports): a leak is a NaN in an output entry that
  mathematically does not depend on the NaN input. Setup: N = 200, one NaN at position 150 of one input, (b) tiles.
  - **Forward:** a NaN in K_j does not leak, because the mask select replaces the NaN score by −∞. A NaN in V_j does
    leak, through 0 · NaN in the PV product of the diagonal tile: o_t for t = 128–149 (R = 128, BN = 64), or
    t = 144–149 with R = 32, BN = 16.
  - **Backward:** every input leaks, but only inside its diagonal tile, with or without fused dQ:
    - Q_t → dK_j for j = 151–191 (dSr^T Q with dS = 0);
    - K_j → dQ_t for t = 128–149 fused, 144–149 split (dSr K with dS = 0);
    - V_j → o_t and dQ_t for t = 128–149;
    - dO_t → dV_j for j = 151–191 (Pr^T dO with P = 0). The dO_t → dK_j path (dP = dO V^T, then dS = 0 · NaN) existed
      while dS was masked by the multiplication P · (dP − D). Following alg-i, dS is now a select on the mask, which
      is already live for P, so it costs nothing; re-run: dK is clean.
  - All other NaNs that show up are genuine dependencies. For example, K_j or V_j reach every dK_i and dV_i through
    lse_t and D_t of the rows t ≥ j.
  - Standard FA tile kernels behave the same way. In one sequence this only matters for diagnostics. Across packed
    segments (I2) every input leaks across segments, so the cure is segment-anchored tiles, or zeroing the Q, K, V and
    dO rows of other segments by a select (zeroing V alone fixes only the forward; the dS select already removes
    dO → dK). Rows past N are already
    zero-filled by a select at load time (`load_rows` / `load_keys`), so out-of-range memory cannot inject non-finite
    values.

## 6. Measured (CPU, 1 thread, binary32 build with (1,8,7) storage)

Setup: Xeon 8488C (AVX-512), 2 cores allotted on a shared box (load average 3–17 during runs), `OMP_NUM_THREADS=1`,
4 query heads / 1 KV head, causal + sink, medians of 5 with all variants of one table cell interleaved round-robin in
one process; cells give **CPU-time ratio (wall-time ratio)**; `[FLOP x]` = exact MMA-FLOP ratio from the counters.
Every variant runs the same native tiles (so ratios isolate FLOPs / schedule; the SRAM-pressure cost of padding is
model-only). Absolute times of the same configuration differ by up to ~20 % between processes (box load);
within-process ratios are the reliable quantity.

| case | N | fwd s (cpu / wall) | fwd useful GFLOP/s | bwd split s | bwd fused s | bwd fused useful GFLOP/s | split/fused measured (cpu) | split/fused MMA FLOP |
|---|---|---|---|---|---|---|---|---|
| (a) D_QK = D_V = 512 | 1024 | 0.0473 / 0.0473 | 90.9 | 0.1610 / 0.1610 | 0.1365 / 0.1365 | 78.7 | 1.179 | 1.400 |
| (a) D_QK = D_V = 512 | 2048 | 0.1557 / 0.1557 | 110.4 | 0.6417 / 0.6418 | 0.5377 / 0.5378 | 79.9 | 1.193 | 1.400 |
| (a) D_QK = D_V = 512 | 4096 | 0.6052 / 0.6053 | 113.6 | 2.5751 / 2.5752 | 2.2550 / 2.2551 | 76.2 | 1.142 | 1.400 |
| (b) D_QK = 192, D_V = 128 | 1024 | 0.0132 / 0.0132 | 101.5 | 0.0391 / 0.0391 | 0.0283 / 0.0283 | 123.3 | 1.380 | 1.375 |
| (b) D_QK = 192, D_V = 128 | 2048 | 0.0486 / 0.0486 | 110.6 | 0.1495 / 0.1495 | 0.1048 / 0.1048 | 133.3 | 1.427 | 1.385 |
| (b) D_QK = 192, D_V = 128 | 4096 | 0.1623 / 0.1623 | 132.3 | 0.5776 / 0.5776 | 0.4125 / 0.4125 | 135.4 | 1.400 | 1.382 |

| case | N | fwd per-head(shared K/V) / stacked | fwd replicated (copy + attn) / stacked | replicate copy s | bwd per-head (expanded dK/dV + reduce) / stacked | bwd replicated / stacked |
|---|---|---|---|---|---|---|
| (a) D_QK = D_V = 512 | 1024 | 1.065 (1.065) | 1.088 (1.088) | 0.00085 | 1.070 (1.070) | 1.050 (1.050) |
| (a) D_QK = D_V = 512 | 2048 | 1.019 (1.019) | 1.037 (1.037) | 0.00175 | 1.043 (1.043) | 1.033 (1.033) |
| (a) D_QK = D_V = 512 | 4096 | 1.016 (1.016) | 1.025 (1.025) | 0.00568 | 1.016 (1.016) | 1.006 (1.006) |
| (b) D_QK = 192, D_V = 128 | 1024 | 1.064 (1.063) | 1.083 (1.083) | 0.00020 | 1.119 (1.119) | 1.130 (1.130) |
| (b) D_QK = 192, D_V = 128 | 2048 | 1.034 (1.034) | 1.047 (1.047) | 0.00048 | 1.077 (1.077) | 1.072 (1.072) |
| (b) D_QK = 192, D_V = 128 | 4096 | 1.017 (1.017) | 1.024 (1.024) | 0.00100 | 1.031 (1.031) | 1.032 (1.032) |

| N | fwd 192/192 / native | fwd 256/192 / native | fwd 256/256 / native | bwd 192/192 / native | bwd 256/256 / native |
|---|---|---|---|---|---|
| 1024 | 1.156 (1.156) [FLOP 1.2] | 1.330 (1.330) [FLOP 1.4] | 1.473 (1.473) [FLOP 1.6] | 1.143 (1.143) [FLOP 1.167] | 1.503 (1.503) [FLOP 1.556] |
| 2048 | 1.188 (1.188) [FLOP 1.2] | 1.357 (1.357) [FLOP 1.4] | 1.805 (1.805) [FLOP 1.6] | 1.156 (1.156) [FLOP 1.167] | 1.545 (1.545) [FLOP 1.556] |
| 4096 | 1.183 (1.183) [FLOP 1.2] | 1.456 (1.456) [FLOP 1.4] | 1.859 (1.859) [FLOP 1.6] | 1.141 (1.141) [FLOP 1.167] | 1.576 (1.576) [FLOP 1.556] |

| N | D_V split x2 / single pass | D_V split x4 (S recomputed per 128-slice) / single pass |
|---|---|---|
| 1024 | 1.453 (1.453) [FLOP 1.5] | 2.216 (2.216) [FLOP 2.5] |
| 2048 | 1.441 (1.441) [FLOP 1.5] | 2.231 (2.231) [FLOP 2.5] |
| 4096 | 1.436 (1.436) [FLOP 1.5] | 2.257 (2.257) [FLOP 2.5] |

| case | N | fwd W=128 / full | bwd W=128 / full | fwd W=1024 / full | bwd W=1024 / full |
|---|---|---|---|---|---|
| (a) D_QK = D_V = 512 | 1024 | 0.363 (0.363) [FLOP 0.339] | 0.309 (0.309) [FLOP 0.260] | 1.002 (1.002) [FLOP 1.000] | 1.012 (1.012) [FLOP 1.000] |
| (a) D_QK = D_V = 512 | 2048 | 0.198 (0.198) [FLOP 0.182] | 0.162 (0.162) [FLOP 0.135] | 0.777 (0.777) [FLOP 0.774] | 0.761 (0.761) [FLOP 0.756] |
| (a) D_QK = D_V = 512 | 4096 | 0.103 (0.103) [FLOP 0.094] | 0.083 (0.083) [FLOP 0.069] | 0.464 (0.464) [FLOP 0.459] | 0.443 (0.443) [FLOP 0.443] |
| (b) D_QK = 192, D_V = 128 | 1024 | 0.414 (0.414) [FLOP 0.331] | 0.359 (0.359) [FLOP 0.309] | 0.999 (0.999) [FLOP 1.000] | 0.995 (0.995) [FLOP 1.000] |
| (b) D_QK = 192, D_V = 128 | 2048 | 0.234 (0.234) [FLOP 0.176] | 0.191 (0.191) [FLOP 0.164] | 0.789 (0.789) [FLOP 0.773] | 0.769 (0.769) [FLOP 0.766] |
| (b) D_QK = 192, D_V = 128 | 4096 | 0.128 (0.128) [FLOP 0.091] | 0.099 (0.099) [FLOP 0.084] | 0.479 (0.479) [FLOP 0.458] | 0.460 (0.460) [FLOP 0.453] |

Robustness: an earlier complete run (`bench_v1/`, different tiles: (a) forward BN = 16, (b) forward BN = 32 and KV
R = 16) gives the same conclusions:

| case | N | final: fwd per-head/stacked | final: bwd split/fused | final: fwd W128/full | v1: fwd per-head/stacked | v1: bwd split/fused | v1: fwd W128/full |
|---|---|---|---|---|---|---|---|
| (a) D_QK = D_V = 512 | 1024 | 1.065 | 1.179 | 0.363 | 1.068 | 1.221 | 0.294 |
| (a) D_QK = D_V = 512 | 2048 | 1.019 | 1.193 | 0.198 | 1.026 | 1.221 | 0.155 |
| (a) D_QK = D_V = 512 | 4096 | 1.016 | 1.142 | 0.103 | 1.025 | 1.085 | 0.079 |
| (b) D_QK = 192, D_V = 128 | 1024 | 1.064 | 1.380 | 0.414 | 1.088 | 1.399 | 0.380 |
| (b) D_QK = 192, D_V = 128 | 2048 | 1.034 | 1.427 | 0.234 | 1.044 | 1.430 | 0.206 |
| (b) D_QK = 192, D_V = 128 | 4096 | 1.017 | 1.400 | 0.128 | 1.024 | 1.456 | 0.108 |

| case | run | fwd tile | KV tile | dQ tile |
|---|---|---|---|---|
| (a) D_QK = D_V = 512 | final | fwd R 48 / BN 64 | kv R 16 / BN 16 | q R 32 / BN 16 |
| (a) D_QK = D_V = 512 | v1 | fwd R 48 / BN 16 | kv R 16 / BN 16 | q R 32 / BN 16 |
| (b) D_QK = 192, D_V = 128 | final | fwd R 128 / BN 64 | kv R 32 / BN 64 | q R 96 / BN 16 |
| (b) D_QK = 192, D_V = 128 | v1 | fwd R 128 / BN 32 | kv R 16 / BN 64 | q R 96 / BN 16 |

* The CPU runs at 76–135 GFLOP/s of useful MMA work per core (AVX-512 FMA on binary32 copies of the (1,8,7) values);
  the measured ratios track the exact MMA-FLOP ratios (padding, D_V split, split vs fused dQ) because the CPU is
  compute-bound and its 2 MiB L2 holds every tile. They therefore confirm the FLOP side of each claim and say nothing
  about GPU L2/HBM bandwidth — the traffic side is in the counters (§7) and the model only.
* Cell (b), N = 2048, `bwd1` was re-measured with the final kernel (dS select) after the original file was
  overwritten; split/fused moved from 1.407 to 1.427, inside the run-to-run spread.
* Band ratios sit above the FLOP ratio at W = 128 because per-program fixed work (Q staging, O store, the O(N·D)
  preprocess) does not shrink with W.
* Case (a) backward: split/fused = 1.14–1.19 measured vs 1.40 in MMA FLOPs — the fused variant's dQ partial adds
  (R × 512 binary32 per (query tile, key tile) with BN = 16) are not free even on the CPU.

## 7. Exact counters (per KV group = 4 query heads, chosen tiles, stacked, causal)

`MMA GFLOP` counts every computed tile (masked waste included), `useful` counts only valid (t, j) pairs; `L2->SRAM`
= bytes staged into program SRAM (Q once per program, K/V per tile; backward: K/V once per KV program, Q/dO/lse/D per
query tile, dQ-program loads); `HBM` = compulsory unique traffic (each tensor read / written once). Counters are
checked equal to the executed loop nest (§5, part 4). W ∈ {0, 128, 1024, 4096} for every N are in `i1_model.json`.

| N | fwd MMA GFLOP | fwd useful GFLOP | tile waste | masked tiles | fwd exps | fwd L2->SRAM GB | fwd HBM MB | bwd split GFLOP | bwd fused GFLOP | bwd useful GFLOP | bwd split L2->SRAM GB | bwd fused L2->SRAM+atomic GB | bwd HBM MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 4.662 | 4.299 | 8.44% | 15.0% | 2.31e+06 | 0.101 | 10.50 | 15.267 | 10.905 | 10.748 | 0.421 | 0.548 | 27.30 |
| 2048 | 17.849 | 17.188 | 3.84% | 7.9% | 8.85e+06 | 0.380 | 21.00 | 60.599 | 43.285 | 42.971 | 1.648 | 2.173 | 54.59 |
| 4096 | 70.194 | 68.736 | 2.12% | 4.0% | 3.48e+07 | 1.479 | 42.01 | 241.458 | 172.470 | 171.841 | 6.527 | 8.649 | 109.18 |
| 8192 | 277.560 | 274.911 | 0.96% | 2.0% | 1.38e+08 | 5.816 | 84.02 | 963.952 | 688.537 | 687.279 | 25.972 | 34.511 | 218.37 |
| 16384 | 1105.415 | 1099.579 | 0.53% | 1.0% | 5.48e+08 | 23.097 | 168.03 | 3852.049 | 2751.463 | 2748.947 | 103.617 | 137.875 | 436.73 |
| 32768 | 4408.782 | 4398.181 | 0.24% | 0.5% | 2.19e+09 | 91.984 | 336.07 | 15400.679 | 11000.485 | 10995.452 | 413.929 | 551.166 | 873.46 |

| N | fwd MMA GFLOP | fwd useful GFLOP | tile waste | masked tiles | fwd exps | fwd L2->SRAM GB | fwd HBM MB | bwd split GFLOP | bwd fused GFLOP | bwd useful GFLOP | bwd split L2->SRAM GB | bwd fused L2->SRAM+atomic GB | bwd HBM MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 1.426 | 1.343 | 6.15% | 11.8% | 2.26e+06 | 0.013 | 3.29 | 5.100 | 3.708 | 3.493 | 0.041 | 0.050 | 8.81 |
| 2048 | 5.536 | 5.371 | 3.07% | 6.1% | 8.79e+06 | 0.046 | 6.59 | 19.931 | 14.395 | 13.965 | 0.152 | 0.193 | 17.63 |
| 4096 | 21.810 | 21.480 | 1.54% | 3.1% | 3.46e+07 | 0.177 | 13.17 | 78.383 | 56.707 | 55.848 | 0.585 | 0.757 | 35.26 |
| 8192 | 86.570 | 85.910 | 0.77% | 1.6% | 1.37e+08 | 0.689 | 26.35 | 311.654 | 225.083 | 223.366 | 2.298 | 2.998 | 70.52 |
| 16384 | 344.940 | 343.618 | 0.38% | 0.8% | 5.47e+08 | 2.720 | 52.69 | 1241.245 | 896.843 | 893.408 | 9.100 | 11.935 | 141.03 |
| 32768 | 1377.074 | 1374.431 | 0.19% | 0.4% | 2.19e+09 | 10.809 | 105.38 | 4957.466 | 3580.392 | 3573.522 | 36.236 | 47.627 | 282.07 |

| N | a: per-head/stacked fwd MMA FLOP | a: per-head/stacked L2->SRAM | a: replicated/stacked HBM fwd | a: replicated/stacked HBM bwd | b: per-head/stacked fwd MMA FLOP | b: per-head/stacked L2->SRAM | b: replicated/stacked HBM fwd | b: replicated/stacked HBM bwd |
|---|---|---|---|---|---|---|---|---|
| 1024 | 1.0634 | 1.062 | 2.598 | 2.844 | 1.0588 | 1.052 | 2.592 | 2.784 |
| 2048 | 1.0222 | 1.022 | 2.598 | 2.844 | 1.0303 | 1.028 | 2.592 | 2.784 |
| 4096 | 1.0171 | 1.017 | 2.598 | 2.844 | 1.0154 | 1.015 | 2.592 | 2.784 |
| 8192 | 1.0058 | 1.006 | 2.598 | 2.844 | 1.0078 | 1.008 | 2.592 | 2.784 |
| 16384 | 1.0044 | 1.004 | 2.598 | 2.844 | 1.0039 | 1.004 | 2.592 | 2.784 |
| 32768 | 1.0015 | 1.001 | 2.598 | 2.844 | 1.0019 | 1.002 | 2.592 | 2.784 |

| N | a: band W=128 / full fwd MMA FLOP | a: band W=1024 / full fwd MMA FLOP | a: band W=4096 / full fwd MMA FLOP | b: band W=128 / full fwd MMA FLOP | b: band W=1024 / full fwd MMA FLOP | b: band W=4096 / full fwd MMA FLOP |
|---|---|---|---|---|---|---|
| 1024 | 0.3387 | 1.0000 | 1.0000 | 0.3309 | 1.0000 | 1.0000 |
| 2048 | 0.1822 | 0.7744 | 1.0000 | 0.1761 | 0.7727 | 1.0000 |
| 4096 | 0.0942 | 0.4594 | 1.0000 | 0.0909 | 0.4577 | 1.0000 |
| 8192 | 0.0480 | 0.2485 | 0.7563 | 0.0461 | 0.2471 | 0.7558 |
| 16384 | 0.0242 | 0.1290 | 0.4431 | 0.0233 | 0.1282 | 0.4426 |
| 32768 | 0.0122 | 0.0657 | 0.2379 | 0.0117 | 0.0652 | 0.2376 |

| N | 192/192 fwd FLOP x | 192/192 bwd FLOP x | 192/192 model fwd x | 192/192 model bwd x | 256/192 fwd FLOP x | 256/192 bwd FLOP x | 256/192 model fwd x | 256/192 model bwd x | 256/256 fwd FLOP x | 256/256 bwd FLOP x | 256/256 model fwd x | 256/256 model bwd x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 1.165 | 1.167 | 1.235 | 1.220 | 1.359 | 1.369 | 1.588 | 1.739 | 1.601 | 1.524 | 2.103 | 2.013 |
| 4096 | 1.191 | 1.167 | 1.263 | 1.220 | 1.389 | 1.384 | 1.624 | 1.756 | 1.600 | 1.547 | 2.101 | 2.044 |
| 32768 | 1.199 | 1.167 | 1.271 | 1.219 | 1.399 | 1.388 | 1.635 | 1.761 | 1.601 | 1.554 | 2.102 | 2.053 |

## 8. Zero-regression guard

Decisions, guards and the N = 1024 evidence (ratios < 1 favour the I1 choice). **[PROVED]** for all N and W at equal
(R, BN): (i) stacked computes no more tiles and stages no more bytes than one head per program — each stacked program
covers a sub-block [t0 + iR/4, t0 + (i+1)R/4) of a per-head block [t0, t0+R) and the key-tile range
[⌊max(0, t − W + 1)/BN⌋, ⌊t_end/BN⌋] is monotone in the block start and end, so pairing stacked sub-block i with
per-head head i gives a term-by-term ≤; (ii) for W ≥ N the band code path is the causal path (`key_range` gives
jt0 = 0 and `tile_full`'s band clause t1 − W < 0 ≤ j0 is always true), so the guard `band iff 0 < W < N` has exactly
zero regression; for W < N the band tile set is a subset of the causal one; (iii) zero-padding only adds MMA FLOPs and
SRAM. The counted FLOP / byte ratios hold at every N = 1024…32768 (`i1_model.json`; per-head/stacked ratios in §7
decrease towards 1 with N, never below).

```
schedule(N, W, G, Dqk, Dv, deterministic):
    W_eff   = W if 0 < W < N else 0             # W >= N: identical tile set -> plain causal path
    stacked = G > 1                             # 4 heads x BMt positions per program
    tiles   = TILES[(Dqk, Dv)]                  # table §3 (512/512: fwd 48x64, KV 16x16, dQ 32x16;
                                                #           192/128: fwd 128x64, KV 32x64 (fused 16x64), dQ 96x16)
    dq_mode = 'split' if deterministic else 'fused_atomic'
    # never pad D_QK / D_V; never split D_V across programs
```

| case | decision (I1 choice vs baseline) | guard | MMA FLOP ratio N=1024 (fwd) | L2->SRAM ratio N=1024 (fwd) | HBM ratio N=1024 (fwd+bwd) | measured CPU-time ratio N=1024 fwd / bwd |
|---|---|---|---|---|---|---|
| (a) D_QK = D_V = 512 | GQA: stacked vs one head per program (shared K/V) | always (G > 1) | 0.940 | 0.942 | 0.530 | 0.939 / 0.934 |
| (a) D_QK = D_V = 512 | GQA: stacked vs replicated K/V x4 | always (G > 1) | 0.940 | 0.942 | 0.360 | 0.919 / 0.952 |
| (a) D_QK = D_V = 512 | band W = 1024 vs full causal | band path iff 0 < W < N | 1.000 | 1.000 | 1.000 | 1.002 / 1.012 |
| (a) D_QK = D_V = 512 | band W = 128 vs full causal | band path iff 0 < W < N | 0.339 | 0.366 | 1.000 | 0.363 / 0.309 |
| (b) D_QK = 192, D_V = 128 | GQA: stacked vs one head per program (shared K/V) | always (G > 1) | 0.944 | 0.951 | 0.536 | 0.940 / 0.893 |
| (b) D_QK = 192, D_V = 128 | GQA: stacked vs replicated K/V x4 | always (G > 1) | 0.944 | 0.951 | 0.366 | 0.923 / 0.885 |
| (b) D_QK = 192, D_V = 128 | band W = 1024 vs full causal | band path iff 0 < W < N | 1.000 | 1.000 | 1.000 | 0.999 / 0.995 |
| (b) D_QK = 192, D_V = 128 | band W = 128 vs full causal | band path iff 0 < W < N | 0.331 | 0.414 | 1.000 | 0.414 / 0.359 |
| (b) D_QK = 192, D_V = 128 | native 192/128 vs padded 192/192 | always | 0.859 | 0.874 | 0.834 | 0.865 / 0.875 |
| (b) D_QK = 192, D_V = 128 | native 192/128 vs padded 256/256 | always | 0.624 | 0.491 | 0.626 | 0.679 / 0.665 |
| (a) D_QK = D_V = 512 | single pass vs D_V split x2 | always | 0.667 | - | 1.000 | 0.688 / - |
| (a) D_QK = D_V = 512 | single pass vs D_V split x4 | always | 0.400 | - | 1.000 | 0.451 / - |
| (a) D_QK = D_V = 512 | bwd: split dQ program vs fused atomic dQ | split iff deterministic required | 1.400 | 0.767 | - | - / 1.179 |
| (b) D_QK = 192, D_V = 128 | bwd: split dQ program vs fused atomic dQ | split iff deterministic required | 1.375 | 0.811 | - | - / 1.380 |

The only non-dominant default is the dQ mode: split costs 1.18–1.38× on the CPU at N = 1024 (MMA FLOPs ×1.375–1.40)
and is modelled 0.79–0.87× of fused on the GPU, so it is offered only behind the `deterministic` flag; fused is
the FA2/FA3 baseline itself, i.e. zero regression by construction.

## 9. Honest assessment of the claimed savings

* **33 % PV FLOPs (192/128 native vs 192/192 padded)** — exact and visible: PV FLOPs 128/192 = 0.667 (counted), whole
  forward 0.833, split backward 0.857; measured forward 0.84–0.87×, backward 0.86–0.88× **[MEASURED]**; padding to
  256/256 costs 1.47–1.86× forward. Padding gives bitwise-identical results (§5), so there is no numerical reason for
  it. On a GPU padding additionally shrinks the tiles that fit 192 KiB (model ×1.26 forward for 192/192) **[MODEL]**.
* **×4 K/V traffic for GQA** — only partly real. At a fixed SRAM budget the program row count R is fixed, and the K/V
  bytes staged into SRAM per (row, key) pair are 2(D_QK + D_V)/R whether the R rows are 4 heads × R/4 positions or
  1 head × R positions: per-head/stacked staged-byte ratio = 1.001–1.08 (counted, §7), i.e. the "×4" does **not**
  appear in L2→SRAM traffic **[PROVED + counted]**. It would appear only at equal positions per program, which needs
  4× the S/Q/O SRAM. What is real: (1) HBM compulsory K/V bytes vs a materialised repeat_kv (×4 K/V reads + a
  replication pass): total HBM traffic ×2.6 forward and ×2.8 backward against stacked (Q, O, dO, dQ unchanged);
  (2) the backward's dK/dV group sum happens in SRAM — the per-head (FA2-GQA) schedule writes G × N × (D_QK + D_V)
  binary32 expanded gradients and re-reads them (HBM ratio stacked/per-head 0.53 at N = 1024, fwd + bwd); (3) 4× finer
  causal blocks: one head per program computes 6.7–9.1 % more MMA FLOPs at N = 1024 (0.15–0.29 % at N = 32768). On the CPU (compute-bound) the
  measured gain is exactly (3) plus the backward reduction pass: 2–7 % forward, 2–12 % backward.
* **D = 512 and the 192 KiB rule** — the wide case fits only with R = 48 forward rows and BN = 16 backward keys;
  the model puts it at 36 % (forward) / 22 % (KV program) of MMA peak. Recomputing S per D_V slice is not the way out
  (measured 2.2–2.3× slower, modelled 1.29×); relaxing the rule to shared memory only (accumulators in registers)
  would be worth ≈ ×1.33 forward / ×2 KV program **[MODEL]**.
* **Fused vs split dQ** — CPU: fused wins (split/fused 1.14–1.43). GPU model: split wins at our in-budget tiles
  because each fused (query tile, key tile) pair sends R × D_QK binary32 atomics through L2 (staged intensity 75 vs
  126 FLOP/B for b, 20 vs 32 for a); the sign flips for (b) at 64 B/clk/SM. Needs a GPU measurement
  **[CONJECTURED]**.
