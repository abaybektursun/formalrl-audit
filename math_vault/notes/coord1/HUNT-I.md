# HUNT-I — adversarial audit of I1 (wide/asymmetric GQA online softmax) and I2 (varlen CSR compaction)

Agent `hunt-i`, coordinator math-swarm-1-semisep-divergences. Scripts: `scratch/coord1/hunt-i/` (all seeded, < 60 s each,
`OMP_NUM_THREADS=1`). Independent binary64 references written from the brief: `ref_i1.py` (dense GQA/band/sink/segment
attention + analytic adjoint, itself checked against central differences: max abs err 2.2e-9 — VERIFIED NUMERICALLY),
`ref_i2.py` (sequential per-segment scan and conv, no chunking, no id masks). Impl files audited in their final state
(i1 md5 5dea348d…, i2 after the `_check`/`plan()=='empty'` patch). Tools: hypothesis 6.170 (fuzzing), numpy/scipy.

## Verdict table

| # | target | verdict | evidence |
|---|---|---|---|
| 1 | I1 fp64 fwd/bwd vs dense oracle (D 512 = 4 slices, 192/128, 130/7, 5/3; G 1..4 and 6, 8, 32; W ∈ {1, BN−1, BN, BN+1, N−1, N, N+7, rand}; sink none/−inf/finite/+30/mixed; segments; N 1..300 incl. non-tile-multiples) | SURVIVED | `attack_i1_fp64.py` (hypothesis, 250 derandomized examples + directed), `final_rerun.py`: worst fwd 3.6e-15, grads 1.8e-14 abs, 0 failures |
| 2 | sink double counting (D split / many key blocks), −inf sink, W = 1, W ≥ N, GQA h→h//G, dK/dV group sums, ds | SURVIVED | same runs (sink is the online-softmax initial element only) |
| 3 | rows with no admissible key | SURVIVED (unreachable) | W ≥ 1 asserted, diagonal always admissible; W = 0 rejected (checked) |
| 4 | I1 'bf16' engine: \|S\| ~ 1e3, sink ±1e3, ties ({−1,0,1} inputs, all-equal logits), rank-1 spike key, NaN/Inf scan | SURVIVED | `attack_i1_bf16.py`: 0 non-finite; o rel 1.7e-5–1.3e-3, dk/dv ≤ 2.4e-3, lse abs ≤ 6.4e-4 at \|S\|~1e3 (≈8 ulp of 1e3 in binary32) |
| 5 | dQ relative-L2 parity claim (THM-I1 §4: ≤ 1.7e-3) on rank-1 K | REFUTED as a universal relative bound; impl itself correct | all-equal q, k: dq rel L2 = 6.95e6 (D=512), 1.02e3 (D=192). Error equals the idealised pipeline rn(dS)·K exactly (`cancel_dq.py`: 2.76e-3 vs 2.76e-3 abs) → inherent to (1,8,7) dS; true dq = p_sink·D_t·k/√d ~ 1e-10. State the bound normwise vs \|dS\|\|K\|/√d, not relative to \|dQ\| |
| 6 | I1 reused (non-contiguous) segment ids | REFUTED in the intermediate versions → REPAIRED | v1: tile-dependent semantics (N=200 runs 70/70/60: diff 2.78 vs unique ids); v2 (anchored tiles): fwd had run semantics but bwd id-equality → bwd not the adjoint (dq err 116, dk 91). Final: `assert diff(seg) >= 0` — rejected (verified) |
| 7 | I1 Hq not a multiple of Hkv | REFUTED → REPAIRED | Hq=6, Hkv=4: heads 4, 5 silently left at o = 0; now asserted |
| 8 | I1 SRAM ≤ 192 KiB | SURVIVED for G = 4 (and G ≤ 22 at D=512); REFUTED for "any G" (docstring of `tiles`) | `sram_sweep.py`: fails for G ≥ 23 (D=512, bwd 192.5 KiB at G=23; MQA G=32 fails), G ≥ 34 (192/128), G ≥ 55 (128), G ≥ 115 (64): BMB = max(1, 16//G) floors at 1 so rows = G. Fix: chunk heads (≤ 16 / 32 stacked rows per program) |
| 9 | I1 cost() HBM bytes vs the impl's own program grid | NEEDS-REPAIR | `attack_i1_bytes.py`: bwd re-reads Q, dO, lse, D per (key tile, query tile); with BNB = 16 (D=512) that is 2× the fwd K/V re-reads, which cost() assumes symmetric → schedule bytes 1.40× (N=1024), 1.48× (4096), 1.50× (16384) cost() for D=512; 0.98–1.00× for 192/128. dQ accumulation across key-tile programs is not costed at all: binary32 RMW per visit (L2 traffic, DRAM upper bound) brings totals to 3.1–3.5× (D=512) / 2.0–2.2× (192/128); the alternative separate dQ program adds (Dqk+Dv)/(4Dqk+3Dv) = +28.6 % / +27.8 % FLOPs. THM-I1 §5 sentence "D=512 is dominated by K/V re-reads" is wrong: bwd Q/dO re-reads + dQ dominate. Also §5 table is stale vs cost(): 2.34 → 2.52 GB (512, N=1024), 0.40 → 0.43 GB (192/128) |
| 10 | I1 non-finite V at a non-admissible key in a visited tile | CAVEAT (finite-input claims unaffected) | `attack_i1_api.py`: v[30] = inf/NaN → all 30 earlier rows NaN (0·inf in PV), both engines; packed: v in segment 1 = inf → all 20 rows of segment 0 NaN (cross-document poisoning a per-row padded run would not show). FlashAttention behaves the same; document |
| 11 | engine strings | REFUTED → REPAIRED (I1) | I1 'fp32_typo' ran as 'bf16'; now asserted. a8 still maps eng='bf16' (I1's name) silently to 'bf16x2' (bitwise) — pass a8 names explicitly in I2 |
| 12 | I2 packed ≡ per-row, fwd + bwd: attention (band, sink, GQA), K=4 conv, chunked scan; offsets ≡ 1/127/128/129 and 255/256/257 mod 128; zero, length-1 and Tmax rows; 64 tiny segments in one tile; conv windows at segment starts; scan state across segments | SURVIVED | `attack_i2_equiv.py` seeds 0–4 + `fuzz_i2.py` (hypothesis, 60 examples): NaN in every padding input slot AND every padding cotangent slot, independent sequential refs + finite-difference directional checks; worst attn 1e-14, conv 4e-14, scan 9e-13 abs, FD rel ≤ 1e-8 |
| 13 | padding cotangents must not leak | SURVIVED | NaN cotangents on padding never reach packed gradients (pack drops them); unpack writes exact zeros |
| 14 | I2 (1,8,7)/binary32: does packing degrade accuracy? | SURVIVED | `attack_i2_bf16.py`: packed vs per-row rel errors identical to 3 digits (attention o 5.1e-4, dq 1.8e-3; scan bf16x1 1.7e-3, bf16x2 2.5e-6), incl. strongly decaying preceding segment in the same chunk (A_log = 3, 5). dA_log rel 1.00 at A_log=5 is binary32 underflow of a 1e-158 quantity in both paths (`underflow_check.py`) |
| 15 | all-zero batch | REFUTED → REPAIRED | was: plan() 'packed' (pad_ratio 1) then a8 `seg[-1]` IndexError. Now plan() → 'empty', ops assert |
| 16 | malformed / non-monotone cu, L_b > Tmax | REFUTED → REPAIRED | was: cu=[0,5,9] with T=8 accepted by attention; pack([5,2], Tmax=4) silently returned row 1's token in row 0. Now `_check` + `L <= Tmax` asserts (all 12 malformed cases rejected). Note: `assert`s vanish under `python -O` |
| 17 | guard at exactly 5 %, B = 1, all full, B = 0, Tmax = 0 | SURVIVED | `attack_i2_edges.py`: exhaustive 2216 exact-5 % cases (B·Tmax ≤ 4000) all 'packed'; no just-below case packs (fl(19/20) is the same double for every scaling, so no float flip) |
| 18 | guard calibration "conservative by construction (copies ~1e-3 of saved work)" (THM-I2 §6) | REFUTED as stated | `attack_i2_cost.py`: at exactly 5 % padding copies are 8.4e-3 B/MAC (not 1e-3); with H100 balance (494.5e12 MAC/s, 3.35e12 B/s, no utilisation factor) copy time = 1.23× the saved MAC time if pack/unpack is paid per layer. Break-even pad ratio p* = r/(1+r), r = 2·MACrate/(H·BW·layers): H=2048 → 0.126 (1 layer), 0.067 (2), 0.035 (4); H=4096 → 0.067 / 0.035 / 0.018; H=6656 → 0.043. The 0.05 guard is safe only if the packed layout persists across ≥ 2 layers (H ≥ 2880) or ≥ 4 layers (H = 2048) — true for a whole-model pack; state it |
| 19 | I2 cost model attention entries vs the segment-anchored I1 schedule | NEEDS-REPAIR (minor) | anchored kernel computes up to 15.75× the modelled entries with I1's own tiles (2048 length-1 docs, BM=16/BN=64), 1.32–1.52× for docs of 1–40 / 17 tokens. At cost()'s BM=BN=128: ≤ 1.20× (one_long, Tmax 1024), effect on total saving ≤ 0.001 absolute → the 45–65 % claim (uniform: 0.49–0.64) SURVIVES |
| 20 | building blocks with reused ids (a3 conv, a8 scan) | REFUTED (precondition), not reachable via I2 | `attack_a3a8_segids.py`: ids 0,1,0 → a8 err 0.66, a3 err 1.93 (taps across a short middle segment); a8 also crashes on T = 0. I2 is safe because ids come from cu; add the same monotone-id assert to a3/a8 if they are called directly |

## Notes

* The sink/online-softmax initialisation (m = s, l = [s > −∞]) is exactly-once by construction; no double counting found
  under D slicing (512 = 4×128, 192 = 128 + 64) or multi-tile key ranges.
* D = 192/128 backward SRAM now counts the (1,8,7) P/dS copies: 188.25 KiB of 192 at G = 4 — no room for
  double-buffering Q/dO (+20 KiB) without shrinking tiles.
* Remaining recommended edits (none blocks the finite-input equivalence theorems): fix item 8 docstring or chunk heads;
  re-derive the I1 §5 byte table from the actual bwd grid incl. dQ accumulation (item 9); state the dQ error bound
  normwise (item 5); state the amortisation assumption behind the 0.05 guard (item 18); make `attention_tiles` follow
  `_key_tiles` (item 19).
