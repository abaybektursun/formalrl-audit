# SYS-W5 — I4 / I5 / A4(b): cost, traffic and SRAM models (agent sys-w5, coordinator `math-swarm-1-semisep-divergences`, wave 5)

Every table is rendered from JSON by `scratch/coord1/sys-w5/make_tables.py SYS-W5.template.md SYS-W5.md`; no number in
a table was typed by hand. Labels: **[PROVED]** (argument given; exact counts by enumeration), **[VERIFIED]** (script,
seed, precision), **[MODEL]** (roofline with the constants of §1; not a measurement), **[CONJECTURED]**. Nothing was run
on a GPU.

| file (`/workspace/claude-work/scratch/coord1/sys-w5/`) | content |
|---|---|
| `i4_model.py` → `i4_model.json` | I4: exact vectorised tile counters for the I1 query- and key-stationary schedules (cross-checked against `impl/i1_wide_asymmetric_softmax._fwd_schedule/_bwd_schedule` on 210 small configurations and against `impl/i1.cost()` bytes and FLOPs at N ∈ {1024, 4096}, causal and W = 1024, all asserted); SRAM plans in the impl's `sram_plan` convention; staged / compulsory / wave-model HBM bytes; roofline time; crossover |
| `i5_model.py` → `i5_model.json` | I5: exact byte counts of separate vs fused gather/scatter against a pre-norm block's token-wise traffic; r* |
| `a4_model.py` → `a4_model.json` | A4(b): SRAM plans, per-token FLOPs/bytes, per-layer roofline time of per-step, 3-kernel chunked and fused chunked gated delta rule |
| `a4_reassoc_check.py` → `a4_reassoc_check.out` | binary64 exactness and (1,8,7)/binary32 error of the fused kernel's re-association (seeds 0–9) |
| `make_tables.py`, `SYS-W5.template.md` | renders this report |

## 0. Summary

**I4 (D_QK = D_V = 512, G = 4, Hq = 32).**
* **The registry claim needs correcting.** A plain D_V split (2 programs × 256 columns, R = 64, BN = 64, S recomputed,
  184.75 KiB) does **not** halve K/V re-reads. Each program needs all of K for S = QKᵀ, so per query tile K is read twice
  and V once. K/V bytes per position are therefore × (2·512 + 512)/(2·(512 + 512)) = **0.75** [PROVED].
  - Counted forward staged bytes: × 0.792 (N = 1024) to × 0.751 (N = 32768) for causal, × 0.86 at W = 128.
    FLOPs × 1.50.
  - That is −21…−25 %, so **> 30 % is REFUTED for the plain split**.
* **Variants that do reach the target:**
  - Halving needs K shared by the pair. Either multicast the K tile in a cluster of 2 (F1m), or compute S once per pair:
    each program does half the keys and the halves are swapped through DSMEM (F1x). Both give × 0.50–0.56.
  - F1x keeps FLOPs at × 1.00, and its lse and o stay bitwise I1's.
  - Simpler still: an **unsplit R = 48 forward** (F0w; P rounded in place in the S tile, 188.56 KiB) gives × 0.67–0.70
    staged bytes at × 1.00 FLOPs. It beats the plain split at every N and band.
* **HBM.** No split changes the compulsory HBM bytes, and none changes HBM in a wave/L2 model (× 1.000: the rows in
  flight per wave are the same) [PROVED / MODEL]. The forward's compulsory intensity is 435 FLOP/B at N = 1024, above the
  HBM ridge (295). So the gain is L2→SRAM traffic only.
* **The backward is where the bytes are.** I1's backward is 85 % of forward+backward staged bytes at N = 1024. Split
  forward + I1 backward (the current `impl/i4` draft) cuts forward+backward bytes by only **3.1–3.6 %**.
  - **B1, FA2-style split-dQ backward** (dK/dV key program BN = 16 + dQ program R = 32, BN = 16; deterministic, no
    atomics; already in SYS-I1's C++): backward bytes × 0.50, compulsory HBM 370 → 202 MB at N = 1024 (the binary32 dQ
    partial disappears), model time × 0.54–0.56, at × 1.40 backward FLOPs.
  - **B1w**, the same with a 24-key key program: × 0.39–0.41 bytes, × 0.42–0.44 time.
  - **F0w + B1w**: forward+backward staged bytes × 0.43–0.45, model time × 0.46–0.48, FLOPs × 1.29.
  - So "> 30 %" is **CONFIRMED for this redesign**, but the D_V split is not the reason.
* **Guard (closed form) [PROVED algebra, MODEL constants].**
  - Unsplit forward intensity = R₀ FLOP per staged byte, for any D.
  - The split (S programs, R₁ rows each) wins iff R₁/R₀ > (S·D_QK + D_V)/(D_QK + D_V) **and**
    β_L2 := MMA peak / L2→SRAM BW > (S·D_QK + D_V)/(D_QK + D_V) · R₀.
  - For D = 512, S = 2: split vs R₀ = 32 iff β_L2 > 48 (H100-like β = 64–128: yes, × 1.33). Split vs R₀ = 48: never,
    unless K is shared (then β_L2 > 48 for F1x, > 72 for F1m).
  - On a wgmma-only target (MMA M a multiple of 64), R = 64 is the only full-M forward that fits, which favours the split
    [MODEL].

**I5 (fused varlen gather/scatter).**
* **Removed bytes [PROVED].** Fusion removes exactly 4·T·H·2 B per direction: the gather's write and re-read, and the
  scatter's read and write of the packed tensor. The zero fill of the padding rows, (N_pad − T)·H·2 B, stays unless
  every consumer ignores pads.
* **Against a pre-norm block's token-wise layers** (GQA QKV H→1.5H, out-proj, SwiGLU up H→2F, down, F = 8H/3 rounded
  to 128), single-block packed region:
  - Forward only, activations only: 0.275–0.276.
  - Forward + backward, activations only: 0.183–0.184. Adding weights: 0.10–0.18. Adding unfused elementwise passes:
    0.07–0.09.
  - **"> 30 %" is REFUTED** for every denominator that includes the backward. It holds only for forward-only,
    activation-only traffic with the zero fill also dropped at pad ratio ≥ 0.25–0.27 (MHA: ≥ 0.44–0.45).
* **Scaling and time.** An L-block packed region divides all fractions by L. Under I2's recommended integration (pack
  once at the token-id level) there are no hidden-state copies to remove. The removed time is 0.8–2.6 % of the block's
  token-wise GEMM time [MODEL].
* **Gather efficiency.** Indexed row loads are full-sector at BK ≥ 64: rows are 4–13 KiB and H·2 is a multiple of 128 B
  for all four H. The index list costs ≈ 1 % of the removed bytes.

**A4(b) (chunked gated delta rule, C = 64).**
* **Per token per head, forward:**
  - Per-step: 7d² binary32 ALU FLOPs (114.7k at d = 128, 458.8k at d = 256), 1032 / 2056 HBM B.
  - fla-style 3-kernel chunked form: × 1.58 / × 1.22 MMA FLOPs, but × 4.0 / × 4.9 HBM bytes (W, U, R, Dl and the
    chunk-start states round-trip).
  - **Proposed fused sequential kernel** (re-associated Dl = Minv·b·(V − K̃Sᵀ), W and U never formed, decays applied as
    row scalings, ≤ 184.5 KiB): HBM bytes equal the per-step form's, MMA FLOPs × 1.44 (d = 128, BV = 128) to × 2.33
    (BV = 32, P/R/Minv recomputed per BV program).
* **Model time per layer (H = 4096):**
  - B = 1, N = 32768: fused 6.7–6.8× and 3-kernel 2.3–3.2× faster than per-step.
  - B = 4: fused 7.1–9.5×.
  - N = 1024: fused 5.5–9.0×, so there is no regression at N = 1024.
  - Crossover N* = 64 = C. **Guard:** chunked (fused) iff tokens per call ≥ C; per-step only for decode.
* **Re-association accuracy [VERIFIED, binary64].** The re-association is exact in binary64 (≤ 2.4e−16). In the
  (1,8,7) engine its Dl error is 0.80–0.82× the 3-kernel order's. Both orders lose relative accuracy when V ≈ K̃Sᵀ,
  because S is a (1,8,7) MMA operand. This is a pointer for prec-w5.

## 1. Model and conventions

* **Byte metrics:**
  - **staged** = every global load/store a program issues. This is `impl/i1.cost()`'s "HBM" convention, which gives no
    L2 credit; the backward here adds the D-preprocess and, for variants with a binary32 dQ partial, its zero-init +
    convert.
  - **compulsory** = each tensor read or written once.
  - **wave model** [CONJECTURED]: 132 co-resident programs (1 per SM, since every program uses > 96 KiB), launched in grid
    order (KV head major, longest tiles first, split programs adjacent). L2 de-duplicates rows within a wave (union of
    the streamed ranges) and nothing is reused across waves.
* **Roofline [MODEL]** (SYS-I1 constants, H100-SXM-like, per SM per clock):
  - (1,8,7) MMA 4096 FLOP, exp 16, binary32 FMA 256 FLOP, L2→SRAM 32 B (sensitivity 64 B), 128 clk fixed per tile visit.
  - 132 SMs at 1.83 GHz, HBM 3.35 TB/s, 4 µs per kernel launch.
  - Time = max(Σ per-visit max(MMA, L2, SFU) + fixed, HBM wave bytes / BW). β_L2 = 4096/32 = 128 FLOP/B.
* **SRAM:** the `impl/i1.sram_plan` convention — operands 2 B, accumulators/state 4 B, S binary32 and P (1,8,7) as
  separate buffers, one K and one V 128-column slice. F0w drops the separate P buffer (P rounded in place), as SYS-I1
  did. Limit 192 KiB per program.

## 2. I4 — D_V-split schedule for D = 512

### 2.1 Programs and SRAM

Forward variants (rows R = 4 heads × positions):

| variant | R rows | BN | programs / query tile | Q KiB | O acc KiB | K+V slice KiB | S (+P) KiB | total KiB | note |
|---|---|---|---|---|---|---|---|---|---|
| F0 | 32 | 64 | 1 | 32.00 | 64.00 | 32.00 | 12.00 | 140.38 | I1 impl: R = 32 rows, O_acc 512 wide |
| F0w | 48 | 64 | 1 | 48.00 | 96.00 | 32.00 | 12.00 | 188.56 | unsplit R = 48 (SYS-I1; needs P rounded in place) |
| F1 | 64 | 64 | 2 | 64.00 | 64.00 | 32.00 | 24.00 | 184.75 | D_V split x2, R = 64, S recomputed, K read by both |
| F1m | 64 | 64 | 2 | 64.00 | 64.00 | 32.00 | 24.00 | 184.75 | F1 + K tile multicast to the pair (cluster of 2) |
| F1x | 64 | 64 | 2 | 64.00 | 64.00 | 32.00 | 24.00 | 184.75 | pair computes S once: each half the keys, DSMEM exchange |
| F1n | 80 | 32 | 2 | 80.00 | 80.00 | 16.00 | 15.00 | 191.94 | D_V split x2, R = 80, BN = 32 |

Backward variants (key programs loop over the query tiles that see their key tile; "q" = dQ program looping over key
tiles; R = stacked query rows per visit):

| variant | programs (rows R, key tile BN, SRAM) | schedule |
|---|---|---|
| B0 | key R=16 BN=16: 163.12 KiB | I1 impl: key program BN = 16, 16 rows/visit, dQ binary32 partial RMW per visit |
| B1 | key R=16 BN=16: 131.12 KiB; q R=32 BN=16: 166.25 KiB | FA2 split: key program (dK, dV) BN = 16 + dQ program R = 32, BN = 16 (deterministic, no atomics) |
| B1w | key R=16 BN=24: 180.62 KiB; q R=32 BN=16: 166.25 KiB | B1 with a 24-key key program (dK^T = Q^T dS form: MMA N = 24) + dQ program R = 32, BN = 16 |
| B2 | key R=16 BN=48: 180.62 KiB; key R=16 BN=32: 174.12 KiB | dV program BN = 48 + dK/dQ program BN = 32 (dQ RMW, 128-col slices); S recomputed |
| B3 | keyx2 R=16 BN=32: 182.12 KiB | D-column split x2: both programs recompute S, dP; each owns half of dK, dV, dQ columns; BN = 32 |
| B4 | key R=16 BN=48: 180.62 KiB; key R=16 BN=32: 166.12 KiB; q R=32 BN=16: 166.25 KiB | dV program BN = 48 + dK program BN = 32 + dQ program R = 32, BN = 16 |

**Loop nests (one function = one GPU program).**
```
F1 / F1m (pair p in {0,1}, query tile of 16 positions x 4 heads = 64 rows):
  Q[64,512] resident; m, l <- sink init; O_acc[64,256] <- 0                     # columns 256p .. 256p+255
  for key tile j (64 keys; causal/band skipping identical to I1):
    S = sum_{s in 4 x 128 slices} Q[:, s] K_j[:, s]^T     # F1: K_j loaded by both; F1m: one multicast load per pair
    online-softmax update (identical op sequence in both programs -> identical m, l, P bits)
    O_acc += rn(P) V_j[:, 256p : 256p+256]                # 2 slices of 128
  o[:, cols] = O_acc / l ; if p == 0: lse = m + log l
F1x: as F1 but program p computes S[:, 32p : 32p+32] (its half of the key tile, full 512 contraction), writes it into
  both programs' S tiles (DSMEM), cluster barrier, then the softmax and PV as above.
F0w (unsplit): I1's forward with 12 positions per program (R = 48); P overwrites S in place (bitwise I1 per row).
B1w (backward, no atomics):
  key program (KV head, 24 keys): K, V, dK_acc, dV_acc resident; for query tiles (4 pos x 4 heads) that see it:
     S = Q K^T, dP = dO V^T, P = exp(S/sqrt(d) - lse), dS = P (dP - D); dV^T += dO^T rn(P); dK^T += Q^T rn(dS)
  dQ program (KV head, 8 pos x 4 heads = 32 rows): Q, dO, dQ_acc resident; for key tiles of 16: S, dP, P, dS; dQ_acc += rn(dS) K
```
* **lse consistency [PROVED].** In F1 / F1m both programs run the same S tile with the same operand bits, slice order,
  key-tile order and online-softmax sequence, so m, l and lse are bitwise equal. They are also bitwise I1's, since each
  row's sequence is the one I1 runs.
* **Output columns [PROVED].** PV columns are independent dot products, so o is bitwise I1's on hardware with a fixed
  K-loop order. The numpy emulation can differ in the last bit with GEMM shape, as THM-I1 §7 notes.
* **F1x** exchanges the raw binary32 S bits, so the same argument holds.

### 2.2 Intensity, crossover and guard [PROVED algebra; constants MODEL]

Per stacked (row, key) pair, at steady state:
* FLOPs: 2(μ·D_QK + D_V), with μ = S if S is recomputed and 1 if it is exchanged.
* Staged bytes: 2(κ·D_QK + D_V)/R, with κ = S if every program reads K and 1 if K is shared.
* Unsplit: FLOPs / bytes = R₀.

Time per pair ∝ max(F/β_L2, B), so the alternative wins iff max(F₁, β·B₁) < max(F₀, β·B₀).

| variant | R | S | FLOP per (row, key) | staged B per (row, key) | FLOP / staged B |
|---|---|---|---|---|---|
| F0 | 32 | 1 | 2048 | 64.0 | 32 |
| F0w | 48 | 1 | 2048 | 42.7 | 48 |
| F1 | 64 | 2 | 3072 | 48.0 | 64 |
| F1m | 64 | 2 | 3072 | 32.0 | 96 |
| F1x | 64 | 2 | 2048 | 32.0 | 64 |
| F1n | 80 | 2 | 3072 | 38.4 | 80 |

| alternative vs base | FLOP ratio | staged-byte ratio | wins iff beta_L2 > | speedup @ beta 32 | @ 64 | @ 128 (H100-like) | @ 256 |
|---|---|---|---|---|---|---|---|
| F1_vs_F0 | 1.50 | 0.750 | 48 | 0.667 | 1.333 | 1.333 | 1.333 |
| F1m_vs_F0 | 1.50 | 0.500 | 48 | 0.667 | 1.333 | 2.000 | 2.000 |
| F1x_vs_F0 | 1.00 | 0.500 | 32 | 1.000 | 2.000 | 2.000 | 2.000 |
| F1_vs_F0w | 1.50 | 1.125 | never | 0.667 | 0.889 | 0.889 | 0.889 |
| F1m_vs_F0w | 1.50 | 0.750 | 72 | 0.667 | 0.889 | 1.333 | 1.333 |
| F1x_vs_F0w | 1.00 | 0.750 | 48 | 1.000 | 1.333 | 1.333 | 1.333 |

**Guard (for `impl/i4.plan`):**
```
def fwd_schedule(beta_L2, cluster_pair=False, m_granularity=16):
    # per (row, key): cost(v) = max(F_v, beta_L2 * B_v); candidates that fit 192 KiB and the MMA M granularity
    cands = [F0 (R=32), F0w (R=48, P in place)] if m_granularity <= 16 else []
    cands += [F1 (R=64, S=2)] + ([F1x, F1m] if cluster_pair else [])
    return argmin(cost)
```
* Without clusters this picks F0w for every β_L2 ≥ 32: F1 vs F0w loses at every β, × 0.889 at β ≥ 48.
* With clusters it picks F1x for β_L2 > 48.
* With M granularity 64 (wgmma) it picks F1 (or F1x).
* The choice does not depend on N: the ratios move by at most 0.055 (absolute) between N = 1024 and 32768 (diagonal
  waste) and never change order (§2.3).

### 2.3 Forward: staged-byte ratio / FLOP ratio / wave-HBM ratio / model-time ratio vs F0 (causal)

| N | F0 staged GB | F0 TFLOP | F0w | F1 (plain split) | F1m (K multicast) | F1x (S exchange) | F1n (R=80, BN=32) |
|---|---|---|---|---|---|---|---|
| 1024 | 1.208 | 0.037 | 0.699 / 1.01 / 1.000 / 0.699 | 0.792 / 1.50 / 1.000 / 0.798 | 0.556 / 1.50 / 1.000 / 0.568 | 0.556 / 1.00 / 1.000 / 0.597 | 0.658 / 1.48 / 1.000 / 0.687 |
| 2048 | 4.564 | 0.142 | 0.681 / 1.00 / 0.953 / 0.681 | 0.772 / 1.50 / 1.000 / 0.779 | 0.529 / 1.50 / 1.000 / 0.543 | 0.529 / 1.00 / 1.000 / 0.573 | 0.629 / 1.49 / 0.978 / 0.658 |
| 4096 | 17.717 | 0.558 | 0.675 / 1.00 / 0.906 / 0.675 | 0.761 / 1.50 / 1.000 / 0.768 | 0.515 / 1.50 / 1.000 / 0.530 | 0.515 / 1.00 / 1.000 / 0.559 | 0.612 / 1.49 / 0.941 / 0.642 |
| 8192 | 69.794 | 2.216 | 0.671 / 1.00 / 0.847 / 0.670 | 0.756 / 1.50 / 1.000 / 0.763 | 0.508 / 1.50 / 1.000 / 0.522 | 0.508 / 1.00 / 1.000 / 0.553 | 0.607 / 1.50 / 0.908 / 0.637 |
| 16384 | 277.027 | 8.830 | 0.669 / 1.00 / 0.790 / 0.669 | 0.753 / 1.50 / 1.000 / 0.760 | 0.504 / 1.50 / 1.000 / 0.519 | 0.504 / 1.00 / 1.000 / 0.549 | 0.604 / 1.50 / 0.875 / 0.634 |
| 32768 | 1103.811 | 35.253 | 0.668 / 1.00 / 0.742 / 0.668 | 0.751 / 1.50 / 1.000 / 0.759 | 0.502 / 1.50 / 1.000 / 0.517 | 0.502 / 1.00 / 1.000 / 0.547 | 0.602 / 1.50 / 0.846 / 0.632 |

Bands, and the time ratio with 64 B/clk/SM L2 bandwidth (β = 64):

| band W | N | F0w bytes / time | F1 bytes / time | F1m bytes / time | F1x bytes / time | F1 time @ 64 B/clk | F1m time @ 64 B/clk |
|---|---|---|---|---|---|---|---|
| causal | 1024 | 0.699 / 0.699 | 0.792 / 0.798 | 0.556 / 0.568 | 0.556 / 0.597 | 0.803 | 0.803 |
| causal | 32768 | 0.668 / 0.668 | 0.751 / 0.759 | 0.502 / 0.517 | 0.502 / 0.547 | 0.766 | 0.766 |
| 4096 | 1024 | 0.699 / 0.699 | 0.792 / 0.798 | 0.556 / 0.568 | 0.556 / 0.597 | 0.803 | 0.803 |
| 4096 | 32768 | 0.671 / 0.671 | 0.756 / 0.763 | 0.508 / 0.523 | 0.508 / 0.553 | 0.770 | 0.770 |
| 1024 | 1024 | 0.699 / 0.699 | 0.792 / 0.798 | 0.556 / 0.568 | 0.556 / 0.597 | 0.803 | 0.803 |
| 1024 | 32768 | 0.681 / 0.681 | 0.772 / 0.778 | 0.529 / 0.543 | 0.529 / 0.572 | 0.785 | 0.785 |
| 128 | 1024 | 0.743 / 0.743 | 0.863 / 0.867 | 0.651 / 0.660 | 0.651 / 0.686 | 0.870 | 0.870 |
| 128 | 32768 | 0.738 / 0.737 | 0.857 / 0.861 | 0.643 / 0.652 | 0.643 / 0.678 | 0.865 | 0.865 |

### 2.4 Backward vs B0 (I1): staged / FLOP / wave-HBM / model-time ratios

Causal:

| N | B0 staged GB | B0 TFLOP | B1 (FA2 split dQ) | B1w (B1, 24-key key program) | B2 (dV ; dK+dQ) | B3 (D-column split x2) | B4 (dV ; dK ; dQ) |
|---|---|---|---|---|---|---|---|
| 1024 | 6.82 | 0.087 | 0.511 / 1.40 / 0.608 / 0.558 | 0.405 / 1.41 / 0.608 / 0.440 | 0.638 / 1.22 / 1.161 / 0.635 | 0.693 / 1.42 / 1.036 / 0.695 | 0.464 / 1.62 / 0.769 / 0.505 |
| 2048 | 26.54 | 0.346 | 0.506 / 1.40 / 0.625 / 0.549 | 0.397 / 1.40 / 0.625 / 0.430 | 0.625 / 1.21 / 1.161 / 0.627 | 0.680 / 1.41 / 1.036 / 0.688 | 0.455 / 1.61 / 0.786 / 0.493 |
| 4096 | 104.69 | 1.380 | 0.503 / 1.40 / 0.604 / 0.545 | 0.393 / 1.40 / 0.573 / 0.425 | 0.618 / 1.21 / 0.961 / 0.624 | 0.674 / 1.41 / 1.030 / 0.684 | 0.450 / 1.61 / 0.680 / 0.487 |
| 8192 | 415.81 | 5.508 | 0.502 / 1.40 / 0.577 / 0.543 | 0.391 / 1.40 / 0.523 / 0.423 | 0.615 / 1.20 / 0.863 / 0.622 | 0.670 / 1.40 / 1.022 / 0.682 | 0.447 / 1.60 / 0.611 / 0.483 |
| 16384 | 1657.32 | 22.012 | 0.501 / 1.40 / 0.551 / 0.542 | 0.390 / 1.40 / 0.476 / 0.422 | 0.613 / 1.20 / 0.776 / 0.621 | 0.669 / 1.40 / 1.015 / 0.681 | 0.446 / 1.60 / 0.553 / 0.482 |
| 32768 | 6617.48 | 88.004 | 0.501 / 1.40 / 0.531 / 0.541 | 0.390 / 1.40 / 0.441 / 0.421 | 0.612 / 1.20 / 0.708 / 0.621 | 0.668 / 1.40 / 1.009 / 0.681 | 0.445 / 1.60 / 0.508 / 0.481 |

Band W = 1024:

| N | B0 staged GB | B0 TFLOP | B1 (FA2 split dQ) | B1w (B1, 24-key key program) | B2 (dV ; dK+dQ) | B3 (D-column split x2) | B4 (dV ; dK ; dQ) |
|---|---|---|---|---|---|---|---|
| 1024 | 6.82 | 0.087 | 0.511 / 1.40 / 0.608 / 0.558 | 0.405 / 1.41 / 0.608 / 0.440 | 0.638 / 1.22 / 1.161 / 0.635 | 0.693 / 1.42 / 1.036 / 0.695 | 0.464 / 1.62 / 0.769 / 0.505 |
| 2048 | 20.19 | 0.262 | 0.507 / 1.40 / 0.625 / 0.552 | 0.401 / 1.41 / 0.625 / 0.434 | 0.633 / 1.22 / 1.161 / 0.633 | 0.688 / 1.42 / 1.036 / 0.694 | 0.460 / 1.62 / 0.786 / 0.499 |
| 4096 | 46.94 | 0.611 | 0.506 / 1.40 / 0.605 / 0.550 | 0.399 / 1.41 / 0.602 / 0.432 | 0.632 / 1.22 / 1.048 / 0.633 | 0.686 / 1.42 / 1.032 / 0.693 | 0.458 / 1.62 / 0.718 / 0.497 |
| 8192 | 100.42 | 1.309 | 0.506 / 1.40 / 0.596 / 0.550 | 0.399 / 1.41 / 0.581 / 0.432 | 0.631 / 1.22 / 1.062 / 0.633 | 0.686 / 1.42 / 1.031 / 0.693 | 0.458 / 1.62 / 0.719 / 0.497 |
| 16384 | 207.40 | 2.704 | 0.506 / 1.40 / 0.592 / 0.549 | 0.398 / 1.41 / 0.573 / 0.431 | 0.631 / 1.22 / 1.060 / 0.633 | 0.685 / 1.42 / 1.030 / 0.693 | 0.458 / 1.62 / 0.712 / 0.496 |
| 32768 | 421.35 | 5.496 | 0.506 / 1.40 / 0.590 / 0.549 | 0.398 / 1.41 / 0.571 / 0.431 | 0.631 / 1.22 / 1.063 / 0.633 | 0.685 / 1.42 / 1.030 / 0.693 | 0.457 / 1.62 / 0.713 / 0.496 |

* **B3** is the literal "D_V split" of the backward: both programs recompute S and dP and each owns half of the dK, dV and
  dQ columns. It is dominated by B1 on bytes, FLOPs and time.
* **B2** is the cheapest in FLOPs (× 1.20–1.22). It reads Q/dO in two kernels, so it costs more wave-HBM than B0 at small N.

### 2.5 Forward + backward (training) vs I1: staged / FLOP / model-time ratios

| band W | N | I1 fwd+bwd staged GB | split fwd + I1 bwd (impl/i4 draft) | R=48 fwd + FA2 split dQ | R=48 fwd + B1w | split fwd + FA2 split dQ | S-exchange fwd + 3-program bwd |
|---|---|---|---|---|---|---|---|
| causal | 1024 | 8.03 | 0.969 / 1.15 / 0.969 | 0.539 / 1.28 / 0.579 | 0.449 / 1.29 / 0.479 | 0.553 / 1.43 / 0.594 | 0.478 / 1.44 / 0.519 |
| causal | 2048 | 31.11 | 0.967 / 1.15 / 0.967 | 0.531 / 1.28 / 0.569 | 0.439 / 1.29 / 0.467 | 0.545 / 1.43 / 0.583 | 0.466 / 1.43 / 0.505 |
| causal | 4096 | 122.41 | 0.965 / 1.14 / 0.967 | 0.528 / 1.29 / 0.564 | 0.434 / 1.29 / 0.461 | 0.541 / 1.43 / 0.577 | 0.459 / 1.43 / 0.497 |
| causal | 8192 | 485.60 | 0.965 / 1.14 / 0.966 | 0.526 / 1.29 / 0.561 | 0.431 / 1.29 / 0.458 | 0.538 / 1.43 / 0.574 | 0.456 / 1.43 / 0.493 |
| causal | 16384 | 1934.35 | 0.965 / 1.14 / 0.966 | 0.525 / 1.29 / 0.560 | 0.430 / 1.29 / 0.457 | 0.537 / 1.43 / 0.573 | 0.454 / 1.43 / 0.491 |
| causal | 32768 | 7721.29 | 0.964 / 1.14 / 0.966 | 0.525 / 1.29 / 0.559 | 0.429 / 1.29 / 0.456 | 0.537 / 1.43 / 0.572 | 0.453 / 1.43 / 0.490 |
| 1024 | 1024 | 8.03 | 0.969 / 1.15 / 0.969 | 0.539 / 1.28 / 0.579 | 0.449 / 1.29 / 0.479 | 0.553 / 1.43 / 0.594 | 0.478 / 1.44 / 0.519 |
| 1024 | 2048 | 23.75 | 0.967 / 1.15 / 0.967 | 0.534 / 1.28 / 0.572 | 0.443 / 1.29 / 0.472 | 0.548 / 1.43 / 0.587 | 0.471 / 1.44 / 0.511 |
| 1024 | 4096 | 55.19 | 0.966 / 1.15 / 0.967 | 0.533 / 1.28 / 0.570 | 0.442 / 1.29 / 0.470 | 0.546 / 1.43 / 0.585 | 0.469 / 1.44 / 0.509 |
| 1024 | 8192 | 118.07 | 0.966 / 1.15 / 0.967 | 0.532 / 1.28 / 0.570 | 0.441 / 1.29 / 0.469 | 0.546 / 1.43 / 0.584 | 0.469 / 1.44 / 0.508 |
| 1024 | 16384 | 243.84 | 0.966 / 1.15 / 0.967 | 0.532 / 1.28 / 0.569 | 0.441 / 1.29 / 0.469 | 0.546 / 1.43 / 0.584 | 0.468 / 1.44 / 0.508 |
| 1024 | 32768 | 495.37 | 0.966 / 1.15 / 0.967 | 0.532 / 1.28 / 0.569 | 0.441 / 1.29 / 0.469 | 0.546 / 1.43 / 0.584 | 0.468 / 1.44 / 0.508 |

### 2.6 Absolute numbers at N = 1024, causal (per layer, Hq = 32)

| variant | GFLOP | staged MB | compulsory HBM MB | wave-model HBM MB | model time us | wave HBM time us | programs |
|---|---|---|---|---|---|---|---|
| F0 | 36.5 | 1208 | 84.0 | 84.0 | 160.9 | 25.1 | 1024 |
| F0w | 36.8 | 844 | 84.0 | 84.0 | 112.4 | 25.1 | 688 |
| F1 | 54.8 | 956 | 84.0 | 84.0 | 128.3 | 25.1 | 1024 |
| F1m | 54.8 | 671 | 84.0 | 84.0 | 91.4 | 25.1 | 1024 |
| F1x | 36.5 | 671 | 84.0 | 84.0 | 96.0 | 25.1 | 1024 |
| F1n | 53.9 | 795 | 84.0 | 84.0 | 110.5 | 25.1 | 832 |
| B0 | 87.2 | 6820 | 369.5 | 470.2 | 887.2 | 140.3 | - |
| B1 | 122.1 | 3482 | 201.7 | 285.9 | 494.6 | 85.3 | - |
| B1w | 122.7 | 2763 | 201.7 | 285.9 | 390.1 | 85.3 | - |
| B2 | 106.8 | 4354 | 369.5 | 545.8 | 562.9 | 162.9 | - |
| B3 | 124.0 | 4723 | 369.5 | 486.9 | 616.4 | 145.4 | - |
| B4 | 141.4 | 3163 | 201.7 | 361.5 | 448.2 | 107.9 | - |

Zero regression at N = 1024:
* Every recommended choice (F0w, B1, B1w) is at or below I1 in staged bytes, compulsory bytes and model time at
  N = 1024 and at every larger N, in every band.
* B1 / B1w trade × 1.40 backward FLOPs for that. The model says this pays wherever β_L2 ≥ 32. On the CPU (compute-bound)
  SYS-I1 measured the split dQ program at 1.14–1.43× slower, so the guard must not select it on CPU-like
  (compute-bound) targets.

### 2.7 Verdict and recommendations (I4)

1. **The plain D_V split misses the target.**
   - Forward staged bytes fall 21–25 % (14 % at W = 128). The registry's "halve" assumed K is read once per query tile.
   - It also costs +50 % forward FLOPs and duplicates the exps.
   - **REFUTED** as stated. Correct the registry text to "K/V re-reads × 0.75 (× 0.5 with K shared across the pair)".
2. **No split moves HBM bytes in the compulsory or wave models** [PROVED / MODEL]. Claims about HBM bytes should be
   stated in L2→SRAM (staged) bytes, the metric `impl/i1.cost()` labels as HBM.
3. **What does give > 30 %:**
   - F0w forward (−30…−33 %, × 1.00 FLOPs; bitwise I1).
   - F1x / F1m forward (−44…−50 % causal, −35 % at W = 128; needs clusters).
   - The B1 / B1w backward (−49…−61 %; deterministic; removes the binary32 dQ partial from HBM).
   - Training total F0w + B1w: −55…−57 % staged bytes, model × 0.46–0.48 time.
4. **For `impl/i4`:** keep the split forward as the wgmma / cluster path. Add the R = 48 forward (`bm = 12`, P in place) and
   the split-dQ backward, with the β_L2 guard above. The split dQ is not a D_V split, but it is where the backward bytes
   are.

## 3. I5 — fused varlen gather / scatter

### 3.1 Exact traffic [PROVED: every term is linear in rows]

Let T = Σ L_b valid rows and N_pad = B·Tmax.

**Separate passes (`impl/i2`), per direction:**
* Gather: read T rows, write T rows.
* Scatter: read T rows, write N_pad rows (the zero fill included).
* Total (3T + N_pad)·H·2 B.
* Backward is identical by adjointness: the gather of dY_pad is the adjoint of the scatter, and the zero-filled scatter
  of dX is the adjoint of the gather.

**Fused path:**
* The first token-wise op reads rows of the padded tensor through idx[r] = b·Tmax + (r − cu_b), with the same bytes as
  reading the packed copy, whatever the number of consumers (norm and residual).
* The last projection's epilogue writes its T rows to padded positions.
* Removed: **4·T·H·2 B per direction**. Kept: the (N_pad − T)·H·2 B zero fill, unless consumers are pad-agnostic.
* **dX scatter-add:** when the padded dX accumulates (a residual outside the region), the epilogue reads, adds and writes
  T rows (2T). The separate path writes T, then reads T, reads T and writes T (4T). Removed: 2T, the same as a plain
  scatter. idx is injective, so the epilogue needs no atomics and is deterministic.
* **dW of the first projection** reads X rows by index along the GEMM's reduction (token) axis, with the same bytes.

**Token-wise traffic per block (compulsory):**
* Forward: Σ(in + out)·T·2 over QKV, out-proj, up, down.
* Backward: Σ(2·out + 2·in)·T·2 (dX reads dY and writes dX; dW reads X and dY).
* Weights: read once forward and once backward, dW written in binary32.

### 3.2 Removed fraction, single-block packed region, GQA (B = 16 rows per micro-batch)

| H | pad ratio | fwd, GEMM act. only (fill kept / dropped) | fwd+bwd, GEMM act. (kept / dropped) | fwd+bwd, + weights (Tmax 1024 / 32768) | fwd+bwd, + weights + unfused elementwise (1024 / 32768) | removed time / token-wise GEMM time (1024 / 32768) |
|---|---|---|---|---|---|---|
| 2048 | 0.05 | 0.275 / 0.278 | 0.183 / 0.186 | 0.162 / 0.182 | 0.086 / 0.092 | 0.0255 / 0.0255 |
| 2048 | 0.1 | 0.275 / 0.282 | 0.183 / 0.188 | 0.161 / 0.182 | 0.086 / 0.092 | 0.0255 / 0.0255 |
| 2048 | 0.25 | 0.275 / 0.298 | 0.183 / 0.198 | 0.158 / 0.182 | 0.085 / 0.092 | 0.0255 / 0.0255 |
| 2048 | 0.5 | 0.275 / 0.343 | 0.183 / 0.229 | 0.147 / 0.182 | 0.082 / 0.091 | 0.0255 / 0.0255 |
| 2880 | 0.05 | 0.276 / 0.279 | 0.184 / 0.186 | 0.156 / 0.183 | 0.085 / 0.092 | 0.0182 / 0.0182 |
| 2880 | 0.1 | 0.276 / 0.284 | 0.184 / 0.189 | 0.155 / 0.183 | 0.084 / 0.092 | 0.0182 / 0.0182 |
| 2880 | 0.25 | 0.276 / 0.299 | 0.184 / 0.199 | 0.150 / 0.183 | 0.083 / 0.092 | 0.0182 / 0.0182 |
| 2880 | 0.5 | 0.276 / 0.345 | 0.184 / 0.230 | 0.137 / 0.182 | 0.079 / 0.092 | 0.0182 / 0.0182 |
| 4096 | 0.05 | 0.276 / 0.280 | 0.184 / 0.187 | 0.147 / 0.183 | 0.082 / 0.092 | 0.0129 / 0.0129 |
| 4096 | 0.1 | 0.276 / 0.284 | 0.184 / 0.189 | 0.145 / 0.183 | 0.081 / 0.092 | 0.0129 / 0.0129 |
| 4096 | 0.25 | 0.276 / 0.299 | 0.184 / 0.200 | 0.139 / 0.182 | 0.080 / 0.092 | 0.0129 / 0.0129 |
| 4096 | 0.5 | 0.276 / 0.346 | 0.184 / 0.230 | 0.124 / 0.182 | 0.074 / 0.092 | 0.0129 / 0.0129 |
| 6656 | 0.05 | 0.275 / 0.279 | 0.184 / 0.186 | 0.130 / 0.181 | 0.076 / 0.091 | 0.0079 / 0.0079 |
| 6656 | 0.1 | 0.275 / 0.283 | 0.184 / 0.189 | 0.128 / 0.181 | 0.076 / 0.091 | 0.0079 / 0.0079 |
| 6656 | 0.25 | 0.275 / 0.298 | 0.184 / 0.199 | 0.121 / 0.181 | 0.073 / 0.091 | 0.0079 / 0.0079 |
| 6656 | 0.5 | 0.275 / 0.344 | 0.184 / 0.230 | 0.103 / 0.179 | 0.066 / 0.091 | 0.0079 / 0.0079 |

All settings (min–max over H, pad ratio 0.05–0.5, Tmax 1024–32768):

| QKV, blocks per packed region | best case: fwd only, act. only, fill dropped (max) | fwd+bwd act. only | fwd+bwd act. + weights | + unfused elementwise | share of the separate-pass pipeline | time share (removed bytes at HBM BW / GEMM time) | index-list overhead / removed |
|---|---|---|---|---|---|---|---|
| gqa, L = 1 | 0.346 | 0.183–0.184 | 0.103–0.183 | 0.066–0.092 | 0.091–0.154 | 0.0079–0.0255 | 0.0099 |
| gqa, L = 4 | 0.086 | 0.046–0.046 | 0.026–0.046 | 0.017–0.023 | 0.025–0.044 | 0.0020–0.0064 | 0.0099 |
| gqa, L = 32 | 0.011 | 0.006–0.006 | 0.003–0.006 | 0.002–0.003 | 0.003–0.006 | 0.0002–0.0008 | 0.0099 |
| mha, L = 1 | 0.313 | 0.166–0.167 | 0.092–0.166 | 0.061–0.087 | 0.082–0.142 | 0.0069–0.0223 | 0.0158 |
| mha, L = 4 | 0.078 | 0.042–0.042 | 0.023–0.041 | 0.015–0.022 | 0.022–0.040 | 0.0017–0.0056 | 0.0158 |
| mha, L = 32 | 0.010 | 0.005–0.005 | 0.003–0.005 | 0.002–0.003 | 0.003–0.005 | 0.0002–0.0007 | 0.0158 |

Smallest pad ratio at which the best case (forward only, activations only, zero fill dropped, L = 1) exceeds 30 %:

| QKV | H = 2048 | H = 2880 | H = 4096 | H = 6656 |
|---|---|---|---|---|
| gqa | 0.269 | 0.259 | 0.254 | 0.262 |
| mha | 0.450 | 0.444 | 0.442 | 0.446 |

### 3.3 Gather-load and scatter-store efficiency [PROVED from layout]

* **Row size and alignment.** Padded rows are H·2 B = 4096, 5760, 8192 or 13312 B. All are multiples of 128 B, so
  with a 128 B-aligned base every gathered row starts on a line.
* **K-tiled A loads.** A BM × BK tile with gathered rows reads BM contiguous segments of BK·2 B. These are full
  128 B lines for BK ≥ 64 and full 32 B sectors for BK ≥ 16, so no extra bytes are moved.
* **Epilogue stores.** Rows of BN·2 B are full-line writes for BN ≥ 64.
* **Index list.** BM int32 indices per program: T·4 B × (column tiles of the first and last GEMM) ≈ 1.0 % (GQA) /
  1.6 % (MHA) of the removed bytes.
* **Hardware mapping.**
  - Hopper TMA cannot gather arbitrary rows with one tiled descriptor, so a fused load uses cp.async per row segment, or
    one 1-D TMA per row. That costs issue slots, not bytes.
  - Blackwell's TMA gather4 loads 4 rows per instruction.
  - Assuming no regression from the gather path is **[CONJECTURED]** until measured.

### 3.4 Verdict (I5)

* **REFUTED** as a > 30 % claim for a transformer block's token-wise layers, forward + backward. The removed share is
  18.3–18.4 % of activation traffic for a single-block region (10–18 % with weights, 7–9 % with unfused elementwise
  passes), and it falls as 1/L for an L-block region.
* In time it is 0.8–2.6 % of the block's token-wise GEMMs [MODEL]. That is far below the charter's 1.15× wall-time bar.
* Fusing is still free (it never adds net bytes: the index list is ≈ 1 % of what it removes) and exactly bitwise
  equal (same GEMM tiles). It is worth shipping as an
  interface — padded in, padded out, no copy kernels, no extra launches — but not as a speed-up.
* With I2's recommended token-id-level packing there is nothing to remove.

## 4. A4(b) — chunked gated delta rule (C = 64, d_k = d_v = d)

### 4.1 Schedules, loop nests, SRAM

```
step (grid: heads x d_v/BV; sequential over t):   S[BV, d_k] binary32 resident
  u = S k_t ; S = a_t S + b_t (v_t[BV] - a_t u) k_t^T ; o_t[BV] = S q_t          # 7 d_k BV ALU FLOP per token
chunk3 (alg-w5 / fla):  K1 (grid heads x N/C):   R = mask(Q K^T o Gamma) -> HBM; P = strictly_lower(K~ Khat^T);
                          Minv = (I + diag(b) P)^-1 (triangular, C^3/6 MAC); W = Minv b K~, U = Minv b V -> HBM
                        K2 (grid heads x d_v/BV; sequential over chunks):  Dl = U - W S^T -> HBM;
                          h_n = S -> HBM (bf16); S = e^{G_C} S + Dl^T (K o e^{G_C - G})
                        K3 (grid heads x N/C x d_v/BV3):  O = (Q o e^G) h_n^T + R Dl
fused (grid heads x d_v/BV; sequential over chunks; only O, optional h checkpoints leave SRAM):
  load Q, K [C, d_k], V[:, BV], g, b ; P = strictly_lower(K Khat^T) row/col-scaled by e^{+-G}; Minv in place
  R' = V[:, BV] - diag(e^{Gl}) (K S^T)          # = V - K~ S^T ; decay applied to the product rows
  Dl = (Minv diag b) rn(R')                      # = U - W S^T without forming W, U
  R  = mask(diag(e^G) (Q K^T) diag(e^-G))        # reuses the Minv buffers ; Dl f32 buffer reused for O
  O[:, BV] = diag(e^G)(Q S^T) + R rn(Dl) ;  S = e^{G_C} S + (diag(e^{G_C - G}) rn(Dl))^T K
```
* Rows of S (the d_v index) evolve independently, so the d_v split across BV programs is exact [PROVED: the update
  S_t[i,:] = S_{t−1}[i,:]·(a_t I − …) + b_t v_t[i] k_tᵀ involves row i only].
* The fused kernel recomputes P, Minv and R per BV program (× d_v/BV). That cost buys parallelism when B·heads < 132.

| d | program | buffers (KiB) | total KiB | <= 192 KiB |
|---|---|---|---|---|
| 128 | k2_BV32 | S 16.00, W 16.00, K 16.00, U 4.00, Dl_acc 8.00, Dl_bf16 4.00, G 0.25 | 64.25 | yes |
| 128 | k2_BV64 | S 32.00, W 16.00, K 16.00, U 8.00, Dl_acc 16.00, Dl_bf16 8.00, G 0.25 | 96.25 | yes |
| 128 | k2_BV128 | S 64.00, W 16.00, K 16.00, U 16.00, Dl_acc 32.00, Dl_bf16 16.00, G 0.25 | 160.25 | yes |
| 128 | k3_BV32 | Q 16.00, R 8.00, Dl 4.00, h 8.00, O_acc 8.00, G 0.25 | 44.25 | yes |
| 128 | k3_BV64 | Q 16.00, R 8.00, Dl 8.00, h 16.00, O_acc 16.00, G 0.25 | 64.25 | yes |
| 128 | k3_BV128 | Q 16.00, R 8.00, Dl 16.00, h 32.00, O_acc 32.00, G 0.25 | 104.25 | yes |
| 128 | fused_BV32 | S 16.00, Q 16.00, K 16.00, V 4.00, CxC_f32 16.00, CxC_bf16 8.00, Dl_acc_then_O 8.00, Dl_bf16 4.00, g_beta 0.50 | 88.50 | yes |
| 128 | fused_BV64 | S 32.00, Q 16.00, K 16.00, V 8.00, CxC_f32 16.00, CxC_bf16 8.00, Dl_acc_then_O 16.00, Dl_bf16 8.00, g_beta 0.50 | 120.50 | yes |
| 128 | fused_BV128 | S 64.00, Q 16.00, K 16.00, V 16.00, CxC_f32 16.00, CxC_bf16 8.00, Dl_acc_then_O 32.00, Dl_bf16 16.00, g_beta 0.50 | 184.50 | yes |
| 128 | step_BV32 | S 16.00, q_k 1.00, v_o 0.25, u 0.12 | 17.38 | yes |
| 128 | step_BV64 | S 32.00, q_k 1.00, v_o 0.50, u 0.25 | 33.75 | yes |
| 128 | step_BV128 | S 64.00, q_k 1.00, v_o 1.00, u 0.50 | 66.50 | yes |
| 128 | k1 | Q 16.00, K 16.00, V 16.00, CxC_f32 16.00, CxC_bf16 8.00, WU_acc 32.00, g_beta 0.50 | 104.50 | yes |
| 256 | k2_BV32 | S 32.00, W 32.00, K 32.00, U 4.00, Dl_acc 8.00, Dl_bf16 4.00, G 0.25 | 112.25 | yes |
| 256 | k2_BV64 | S 64.00, W 32.00, K 32.00, U 8.00, Dl_acc 16.00, Dl_bf16 8.00, G 0.25 | 160.25 | yes |
| 256 | k2_BV128 | S 128.00, W 32.00, K 32.00, U 16.00, Dl_acc 32.00, Dl_bf16 16.00, G 0.25 | 256.25 | NO |
| 256 | k3_BV32 | Q 32.00, R 8.00, Dl 4.00, h 16.00, O_acc 8.00, G 0.25 | 68.25 | yes |
| 256 | k3_BV64 | Q 32.00, R 8.00, Dl 8.00, h 32.00, O_acc 16.00, G 0.25 | 96.25 | yes |
| 256 | k3_BV128 | Q 32.00, R 8.00, Dl 16.00, h 64.00, O_acc 32.00, G 0.25 | 152.25 | yes |
| 256 | fused_BV32 | S 32.00, Q 32.00, K 32.00, V 4.00, CxC_f32 16.00, CxC_bf16 8.00, Dl_acc_then_O 8.00, Dl_bf16 4.00, g_beta 0.50 | 136.50 | yes |
| 256 | fused_BV64 | S 64.00, Q 32.00, K 32.00, V 8.00, CxC_f32 16.00, CxC_bf16 8.00, Dl_acc_then_O 16.00, Dl_bf16 8.00, g_beta 0.50 | 184.50 | yes |
| 256 | fused_BV128 | S 128.00, Q 32.00, K 32.00, V 16.00, CxC_f32 16.00, CxC_bf16 8.00, Dl_acc_then_O 32.00, Dl_bf16 16.00, g_beta 0.50 | 280.50 | NO |
| 256 | step_BV32 | S 32.00, q_k 2.00, v_o 0.25, u 0.12 | 34.38 | yes |
| 256 | step_BV64 | S 64.00, q_k 2.00, v_o 0.50, u 0.25 | 66.75 | yes |
| 256 | step_BV128 | S 128.00, q_k 2.00, v_o 1.00, u 0.50 | 131.50 | yes |
| 256 | k1 | Q 32.00, K 32.00, V 32.00, CxC_f32 16.00, CxC_bf16 8.00, WU_acc 64.00, g_beta 0.50 | 184.50 | yes |

### 4.2 FLOPs and bytes per token per head (forward; backward lines are estimates)

| d | schedule | kFLOP / token / head | unit | staged B / token / head | HBM B / token / head | vs per-step: FLOP / HBM |
|---|---|---|---|---|---|---|
| 128 | step_BV32 | 114.7 | binary32 ALU | 2592 | 1032 | 1.00 / 1.00 |
| 128 | step_BV64 | 114.7 | binary32 ALU | 1552 | 1032 | 1.00 / 1.00 |
| 128 | step_BV128 | 114.7 | binary32 ALU | 1032 | 1032 | 1.00 / 1.00 |
| 128 | chunk3_BV128_128 | 181.5 | MMA | 4372.0 | 4112.0 | 1.58 / 3.98 |
| 128 | fused_BV32 | 267.4 | MMA | 2592 | 1032 | 2.33 / 1.00 |
| 128 | fused_BV32_train | 267.4 | MMA | 3616.0 | 2056.0 | 2.33 / 1.99 |
| 128 | fused_BV64 | 199.2 | MMA | 1552 | 1032 | 1.74 / 1.00 |
| 128 | fused_BV64_train | 199.2 | MMA | 2576.0 | 2056.0 | 1.74 / 1.99 |
| 128 | fused_BV128 | 165.1 | MMA | 1032 | 1032 | 1.44 / 1.00 |
| 128 | fused_BV128_train | 165.1 | MMA | 2056.0 | 2056.0 | 1.44 / 1.99 |
| 128 | bwd_chunk3_est | 429.9 | - | - | - | 3.75 x step fwd |
| 128 | bwd_step_est | 458.8 | - | - | - | 4.00 x step fwd |
| 256 | step_BV32 | 458.8 | binary32 ALU | 9280 | 2056 | 1.00 / 1.00 |
| 256 | step_BV64 | 458.8 | binary32 ALU | 5152 | 2056 | 1.00 / 1.00 |
| 256 | step_BV128 | 458.8 | binary32 ALU | 3088 | 2056 | 1.00 / 1.00 |
| 256 | chunk3_BV64_128 | 558.4 | MMA | 14244.0 | 10000.0 | 1.22 / 4.86 |
| 256 | fused_BV32 | 993.5 | MMA | 9280 | 2056 | 2.17 / 1.00 |
| 256 | fused_BV32_train | 993.5 | MMA | 13376.0 | 6152.0 | 2.17 / 2.99 |
| 256 | fused_BV64 | 726.1 | MMA | 5152 | 2056 | 1.58 / 1.00 |
| 256 | fused_BV64_train | 726.1 | MMA | 9248.0 | 6152.0 | 1.58 / 2.99 |
| 256 | bwd_chunk3_est | 1249.1 | - | - | - | 2.72 x step fwd |
| 256 | bwd_step_est | 1835.0 | - | - | - | 4.00 x step fwd |

* "staged" counts the re-reads of q, k (and of W, K, Q, R in chunk3) by each of the d_v/BV programs.
* "HBM" assumes those re-reads hit L2, while chunk3's intermediates (W, U, R, G, Dl, h) go through HBM once each way.
* The backward rows are estimates:
  - chunk3: two products per forward product, plus the inverse's adjoint, plus K1 recomputed.
  - per-step: about 3× the forward mat-vec work plus in-chunk recomputation.
* KDA (diagonal decay) adds, per chunk, C·BS·d_k elementwise MACs for each of the diagonal 16 × 16 blocks of P and R
  (alg-w5's scheme), about 8k ALU FLOP per token at d = 128, and C·d_k exps per scaling. These are not modelled.

### 4.3 Per-layer model time (H = 4096 → 32 heads at d = 128, 16 at d = 256), guard

| d | B | N | per-step ms | chunk3 ms | fused ms | fused + state checkpoints ms | speed-up chunk3 / fused | fused speed-up if per-step latency = 0 | chunk3 HBM / SM time |
|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 1024 | 0.102 | 0.055 | 0.019 (BV 32) | 0.023 | 1.87 / 5.48 | 3.57 | 0.73 |
| 128 | 1 | 2048 | 0.201 | 0.098 | 0.033 (BV 32) | 0.042 | 2.06 / 6.02 | 3.88 | 0.82 |
| 128 | 1 | 4096 | 0.398 | 0.183 | 0.063 (BV 32) | 0.081 | 2.17 / 6.34 | 4.06 | 0.88 |
| 128 | 1 | 8192 | 0.792 | 0.355 | 0.122 (BV 32) | 0.161 | 2.23 / 6.52 | 4.16 | 0.91 |
| 128 | 1 | 16384 | 1.580 | 0.697 | 0.239 (BV 32) | 0.322 | 2.27 / 6.61 | 4.21 | 0.92 |
| 128 | 1 | 32768 | 3.155 | 1.383 | 0.474 (BV 32) | 0.644 | 2.28 / 6.66 | 4.24 | 0.93 |
| 128 | 4 | 1024 | 0.290 | 0.161 | 0.040 (BV 64) | 0.080 | 1.81 / 7.19 | 6.31 | 1.74 |
| 128 | 4 | 2048 | 0.577 | 0.322 | 0.081 (BV 64) | 0.161 | 1.79 / 7.14 | 6.26 | 1.86 |
| 128 | 4 | 4096 | 1.150 | 0.644 | 0.162 (BV 64) | 0.322 | 1.79 / 7.12 | 6.23 | 1.93 |
| 128 | 4 | 8192 | 2.296 | 1.287 | 0.323 (BV 64) | 0.644 | 1.78 / 7.11 | 6.22 | 1.96 |
| 128 | 4 | 16384 | 4.588 | 2.574 | 0.646 (BV 64) | 1.287 | 1.78 / 7.10 | 6.21 | 1.98 |
| 128 | 4 | 32768 | 9.172 | 5.148 | 1.292 (BV 64) | 2.574 | 1.78 / 7.10 | 6.21 | 1.99 |
| 256 | 1 | 1024 | 0.165 | 0.062 | 0.028 (BV 32) | 0.037 | 2.66 / 5.97 | 4.68 | 0.79 |
| 256 | 1 | 2048 | 0.326 | 0.112 | 0.051 (BV 32) | 0.069 | 2.91 / 6.36 | 4.97 | 0.87 |
| 256 | 1 | 4096 | 0.649 | 0.213 | 0.099 (BV 32) | 0.134 | 3.05 / 6.58 | 5.13 | 0.92 |
| 256 | 1 | 8192 | 1.293 | 0.413 | 0.193 (BV 32) | 0.265 | 3.13 / 6.70 | 5.21 | 0.95 |
| 256 | 1 | 16384 | 2.582 | 0.814 | 0.382 (BV 32) | 0.526 | 3.17 / 6.76 | 5.26 | 0.96 |
| 256 | 1 | 32768 | 5.161 | 1.616 | 0.761 (BV 32) | 1.047 | 3.19 / 6.79 | 5.28 | 0.97 |
| 256 | 4 | 1024 | 0.541 | 0.196 | 0.060 (BV 64) | 0.120 | 2.77 / 8.97 | 8.38 | 1.37 |
| 256 | 4 | 2048 | 1.078 | 0.391 | 0.117 (BV 64) | 0.241 | 2.76 / 9.25 | 8.63 | 1.43 |
| 256 | 4 | 4096 | 2.153 | 0.783 | 0.229 (BV 64) | 0.481 | 2.75 / 9.39 | 8.77 | 1.46 |
| 256 | 4 | 8192 | 4.301 | 1.565 | 0.454 (BV 64) | 0.963 | 2.75 / 9.46 | 8.83 | 1.48 |
| 256 | 4 | 16384 | 8.599 | 3.130 | 0.905 (BV 64) | 1.926 | 2.75 / 9.50 | 8.87 | 1.48 |
| 256 | 4 | 32768 | 17.194 | 6.260 | 1.806 (BV 64) | 3.851 | 2.75 / 9.52 | 8.89 | 1.49 |

* **Guard [MODEL].** Use the fused chunked kernel whenever a call processes ≥ C = 64 tokens per sequence; the modelled
  crossover is at the first chunk-aligned length, N* = 64, for d ∈ {128, 256} and B ∈ {1, 4}.
* **BV choice.** Pick BV so that B·heads·d_v/BV ≥ 132 if SRAM allows (B = 1: BV = 32; B ≥ 4: BV = 64), else
  BV = d_v (d = 128 fits BV = 128 at 184.5 KiB).
* **Per-step only for decode** (one token per call) or N < C.
* **Robustness.** The per-step latency floor (64 clk/token) is an assumption; with 0 the fused kernel is still
  3.6–8.9× faster.
* **The 3-kernel structure is HBM-bound at B = 4** (HBM/SM time 1.4–2.0). The fused kernel removes that by never
  writing W, U, R, Dl.
* **Training.** Storing binary32 chunk-start states for the backward doubles (d = 128) or triples (d = 256) the fused
  kernel's HBM bytes. Even so it stays 1.6–2× under chunk3's.

### 4.4 Re-association accuracy [VERIFIED: `a4_reassoc_check.py`, seeds 0–9, one chunk, normalised keys, g ∈ [−0.1, 0]]

* **Exactness.** binary64 re-association error ≤ 2.4e−16.
* **(1,8,7) operands, binary32 accumulation, relative Dl error vs binary64:**
  - 3-kernel order: 2.76e−3 to 2.88e−3 mean.
  - fused order: 2.21e−3 to 2.37e−3 mean.
  - This holds for d ∈ {128, 256}, b ≤ 1 or ≤ 2, and |S| × 1 or × 10.
* **Cancellation case** (V = K̃Sᵀ + ε·noise): at ε = 1e−1, 1e−2, 1e−3 the 3-kernel order gives 1.4e−2, 1.4e−1, 1.4,
  against 8.9e−3, 8.6e−2, 0.86 for the fused order. Both lose relative accuracy because S enters as a (1,8,7)
  operand. A binary32 / Ozaki-split S operand would be needed when prediction errors are small (prec-w5).

## 5. Caveats

* Time numbers are a roofline with assumed constants (L2 bandwidth per SM, fixed per-tile clocks, latency floors). They
  have not been measured on a GPU; the CPU cannot test L2/HBM effects (SYS-I1 §6).
* The wave/L2 model ignores L2 capacity misses inside a wave and any reuse across waves. Under it, "HBM" for the
  forward is never the binding level at D = 512.
* B1w's 24-key program and F0w's 48-row program need 16-row MMA granularity (mma.sync); on wgmma they would run part-empty.
* A4 FLOP/byte counts are exact for the stated product lists, but the triangular inverse is counted triangular-aware
  (C³/6). alg-w5's row-by-row substitution does C³/3.
* I5 assumes compulsory traffic per GEMM: activation tiles re-read across output-column tiles are L2 hits, and weights
  are read once per pass.
