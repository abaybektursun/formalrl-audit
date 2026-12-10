# SYS-W4: A12 grouped short-segment schedule (spec, exact counts, host planner, guard, SRAM) and A10 bf16x2 lo-slice economics (agent sys-w4)

`make_tables.py --render SYS-W4.template.md` produces this file; every table comes from the JSON outputs and none is
typed by hand. Scripts and data are in `/workspace/claude-work/scratch/coord1/sys-w4/`. Nothing in `impl/` or
`verify/` was touched.

| file | content |
|---|---|
| `a12_model.py` → `a12_table.json`, `a12_log.txt` | host planner (`plan_a12`), exact counters (tiles at b ∈ {16, 32, 64}, carried rows and columns, boundaries, gap rows, HBM bytes, program instances), self-checks, Monte Carlo over 12 length distributions × 6 N × 40 seeds, 22 adversarial sets |
| `a12_guard.py` → `a12_guard.json` | guard sweep (κ, cap) and counterexample search over 1960 batches. These are the distributions and adversarial sets above plus 1,200 stress batches: tiny_k, tiny+long, C-tails, 65/1 mixes and Dirichlet buckets. It also scores the impl/a12 draft's `plan()` (05:06) under the same model |
| `a12_guard_margin.py` → `a12_guard_margin.json` | worst modelled ratio over the batches where each guard picks A12 |
| `a10_model.py` → `a10_table.json` | MAC share of every mm call in impl/a8 K1–K6; lo-slice savings as a function of f; Monte Carlo of skippable tile and row-block fractions for 4 dt/A distributions; per-kernel roofline |
| `make_tables.py`, `SYS-W4.template.md`, `tables.md` | renderer and template |

Labels:
* **[PROVED]**: exact counts by construction, or a stated proof. Self-checks {"cases": 640, "brute": 0, "layout": 0, "a11cost": 0, "sysw3": 0, "dominance": 0}:
  * `tiles()` matches brute-force O(C²) tile enumeration on 640 layouts × b ∈ {16, 32, 64} × {causal, full}.
  * Planner invariants hold: every token covered exactly once, offsets ≡ 0 (mod A), each piece at a multiple of C from its segment start, carry-in only at row 0.
  * My A11 and absolute counts equal `impl/a11.cost()` exactly.
  * The A = 16 close-on-long short part equals SYS-W3's `SG_ALIGNED`.
  * A12 ≤ A11 (state-elided) in MACs, bytes and programs.
* **[VERIFIED]**: seeded Monte Carlo statistics of those exact counts.
* **[CONJECTURED]**: modelled time on an H100-class roofline. The constants are the SYS-W3 assumptions: 989 TF/s × 0.5, η(16) = 0.67, 3.35 TB/s × 0.8, 2 µs per program instance over 132 SMs, plus 6 variants. Nothing was timed on a GPU, and no MEASURED numbers appear in this report.

Shape: C = 128, H = 64, P = 64, G = 8, N_state = 128, bf16x1 unless stated. Per issued (i, j) entry of L∘(CBᵀ):
30720 MACs (fwd + bwd, all heads). Per carried row or column: 3·H·N·P = 1,572,864 MACs. Per carried boundary:
9 binary32 state passes of 2 MiB. Activations (K3 + K6): 53,768 B/token. The baseline **ABS** is Mamba-2-style:
absolute chunks, causal 64×64 tiles, state terms on every row and column, Q − 1 carried boundaries (SYS-W3 `ABS_CAUSAL`).
**A11** means impl/a11 `segment_bounds`, one program per piece. It is counted two ways: "state-elided" (carry terms
only where a state is really carried, as a hardware port would do) and "`impl/a11.cost()`" (verbatim: 6sHNP MACs on
every token, full 16-granular squares).

---------------------------------------------------------------------------------------------------------------------

## A12.0 Summary

* **Recommended schedule `A12/32`, bitwise [PROVED counts]:**
  * Segments longer than C = 128: C-chunks from their own start, one program each. This is identical to A11, uses 64-row tiles and keeps the carry.
  * Segments of length ≤ C: a slot of `32·⌈ℓ/32⌉` rows at a row offset ≡ 0 (mod 32), packed next-fit in stream order into programs of ≤ 128 rows. Rows between slots are zero-token padding.
  * Grouped programs use **16-row tiles**. A 16×16 tile (I, J) is visited iff J ≤ I and both lie in the same slot's real-row range `[o_p, o_p + ℓ_p)`.
  * Grouped programs run no K1/K2/K4/K5 work, no carry GEMMs (C·Hb, U, Ȳ·Hinᵀ, local, X̃·Linᵀ, B·Lin) and move no state.
* **Headline ratios** (median of 40 seeds, N = 32768; all six N are in the tables below). For every mean < 32 distribution:
  * **2.37–4.00× fewer programs than impl/a11** (minimum over all seeds and N: 1.92×).
  * **2.43–7.40× fewer MMA-granular MACs than `impl/a11.cost()`** as shipped.
  * vs ABS: MACs 0.08–0.24 at 16-row tiles; HBM bytes 0.24–0.28; programs 1.0–2.0×. Carried boundaries go from Q − 1 to ≈ 0.
  * Modelled time [CONJECTURED]: 0.24–0.32 of ABS, worst of the 7 hardware models ≤ 0.65 (N = 1024) and ≤ 0.41 (N = 32768). A11 state-elided is 0.29–0.37.
* **What A12 does *not* reduce [PROVED]:** at 16-row tiles a piece issues exactly the tiles it issues in its own A11 program, because slots start at multiples of 16 and no 16-tile is shared. So A12 MACs equal A11's (state-elided) to the last MAC. The MAC gain over `impl/a11.cost()` is entirely the carry-term elision, which an A11 port could also do. **Only the program reduction is specific to A12.** With 64-row tiles, grouped programs issue 105–140 entries/token on the random mean < 32 mixes (64 on all-32) against ABS's 96, so use 16-row tiles (mma.sync m16n8k16) for groups.
* **Guard (closed form, O(#segments), host, at collation):** A12 iff `nseg > 1` and `P12 ≤ 4⌈N/C⌉` and `saved ≥ ¼·(P12 − ⌈N/C⌉)`, where `saved = (⌈N/C⌉ − 1) − Σ_{ℓ>C}(⌈ℓ/C⌉ − 1)`; otherwise ABS. A dense or single-segment batch therefore runs ABS. Over 1960 batches × 7 models the worst ratio is 1.000; when A12 is picked the worst is 0.997. Mean modelled t is 0.649, against 0.697 for SYS-W3's κ = ½ and 0.654 for impl/a12's 05:17 `plan()`, which counts `saved` against an elided absolute path (A12.8). κ = 1/16 regresses (1.02–1.60), which leaves a 4× margin in κ. The κ rule itself implies `P12 ≤ 5Q − 4`, and the cap 4Q is the static grid and table bound.
* **Planner [PROVED bounds]:**
  * One host pass over `cu_seqlens` builds a CSR program table: 12 B per piece plus 4 B per program, ≈ 13 KB for an RL pack at N = 32768.
  * Static capacities: pieces ≤ N, programs ≤ 4⌈N/C⌉, carried boundaries ≤ ⌈N/C⌉ − 1. These allow a fixed launch grid or a persistent grid with an `n_prog` device scalar, so there is no device→host sync and the graph is CUDA-graph capturable.
* **SRAM [PROVED, from impl/a8_plan.sram_plan, bf16x2 worst case]:** a grouped program adds its table entry (start + ≤ 4 × (offset, real rows, token start) = 40 B), a per-row slot id (128 B) and a 36-bit tile mask, 176 B in total. K6: 190,464 → 190,640 B = **186.17 KiB ≤ 192 KiB** (headroom 5,968 B). K3: 166.17 KiB (A12.4).
* **Follow-up (A12.8):** with an absolute path that elides state at segment starts (the semantics impl/a12 05:17 uses), chunk-aligned packs such as all-16 correctly stay absolute (grouped worst of 7 is 1.27). The 05:17 `plan()` is zero-regression under all 6 time models. It regresses by 3.4 % on 1/1960 batches only under the MAC-only model, and an optional causal-MAC condition removes that.
* **Findings on the impl/a12 draft (05:06), sent to main:**
  1. `cost()` charges each piece at its padded slot length (`le = 32⌈ℓ/32⌉`). That overstates grouped MACs, e.g. 4× for 16-token segments. Its "grouped ÷ segment MACs" column reads 1.28–1.43 / 4.00 for rl_8_64 / all-16 where the correct value is 1.000. The pad rows share the segment id, so the port's predicate must come from the table's real lengths, not from segment ids.
  2. The draft's layout equals my `close_on_long` planner program for program (13 / 97 / 385 at N = 1024 / 8192 / 32768, rl_8_64). Keeping the short stream open across long segments changes mean modelled t by < 0.001; either is fine.

## A12.1 Schedule specification

Input: segment lengths `ℓ_0..ℓ_{S−1}` in stream order (`cu_seqlens`), C = 128, slot alignment A = 32.

1. **Long segment** (ℓ > C): pieces `[a + kC, a + min((k+1)C, ℓ))`, k = 0..⌈ℓ/C⌉ − 1. Each piece is its own program at
   row 0, with `cin = k > 0` and `cout = k < last`. The last (ragged) piece is executed as a full-width zero-padded
   tile (ALG-W3 B4).
2. **Short segment** (ℓ ≤ C): slot rows `r = A⌈ℓ/A⌉`. If `fill + r > C`, open a new group program with `fill = 0`.
   The piece goes to rows `[fill, fill + ℓ)`, rows `[fill + ℓ, fill + r)` are zero tokens, and `fill += r`.
   `cin = cout = 0`.
3. **Per grouped program:**
   * Prefix sums of `a` (double-single, as A8) restart at every slot start (B2).
   * Every token-dimension tile and k-group is slot-aligned (B3: A = 32 = lcm(BN_FWD 32, BN_BWD 16, k 16)).
   * Visited 16×16 tiles: `{(I, J): J ≤ I, I, J ∈ [o_p/16, ⌈(o_p + ℓ_p)/16⌉ − 1]}` per slot p. Skipped tiles contribute an exact +0, so skipping is bitwise-neutral (ALG-W3 A11.5).
   * No carry GEMMs.
   * A program whose only piece has more than 112 real rows (a 128-row slot) runs 64-row tiles, like a long chunk. At 16-row tiles with
     η(16) = 0.67 it would cost 1.12× the MMA time of three 64-tiles. This rule removed the only modelled regression against an elided
     absolute path (N1024_8x128: 1.018 → 1.000, A12.8).
   * Outputs are stored for real rows only. Pad rows are not loaded (masked loads fill zeros) and are not stored. In numpy they can be materialised with x = B = C = 0 and Δ = 0, as the draft does.
4. **Bitwise:** per-token outputs and cotangents equal those of a per-row run with the same rule (B1–B5, PROVED
   sufficient and VERIFIED by ALG-W3). Offsets ≡ 0 (mod 16) are not enough for A8's BN_FWD = 32 partial sums
   (ALG-W3 counterexamples). `A12/16` is therefore a non-bitwise option. It needs 0–50 % fewer programs on mean < 32 packs (10–22 % on the random
   mixes, 50 % on all-16) but saves ≤ 0.02 of modelled time (table A12.5), so it is not recommended.
5. **Options evaluated** (tables A12.5 and A12.6):
   * *Tail-lead*: the ragged last piece of a long segment opens a group at row 0 and keeps its carry-in, matching the registry's "carry-in only for the program's first segment". It helps only C-tail-heavy packs (all_129: 0.995 → 0.937; near-C: 0.704 → 0.687). Those are still rejected by the guard (worst of 7 is 1.034 > 1), so it is not worth the extra carry path in group programs.
   * *ns64* (slots never straddle a 64-row boundary, all 64-row tiles): this makes A12 ≤ A11 at b = 64 as well [PROVED by the dominance check], but modelled t is 0.28–0.41 against 0.24–0.32 with 16-row tiles (N = 32768).

## A12.2 Host planner, table and launch

```python
def plan_a12(L, C=128, A=32):                    # L: int64 segment lengths, stream order; O(#segments)
    progs, t, cur, fill = [], 0, None, C + 1     # progs: list of lists of (tok, len, row, cin, cout)
    for l in L:
        if l == 0:
            continue
        if l > C:                                # long: C-chunks from its own start, one program each
            n = -(-l // C)
            progs += [[(t + k * C, min(C, l - k * C), 0, k > 0, k < n - 1)] for k in range(n)]
            # draft variant: cur, fill = None, C + 1   (close the open group; Δt ≤ 0.001 modelled)
        else:                                    # short: A-aligned slot, next fit in stream order
            r = A * -(-l // A)
            if fill + r > C:
                cur, fill = [], 0
                progs.append(cur)
            cur.append((t, l, fill, False, False))
            fill += r
        t += l
    return progs

def guard(L, progs, C=128, kappa=0.25, cap=4):   # -> 'A12' | 'ABS'
    Q = -(-sum(L) // C)
    saved = (Q - 1) - sum(p[4] for g in progs for p in g)
    nseg = sum(1 for l in L if l > 0)
    return "A12" if nseg > 1 and len(progs) <= cap * Q and saved >= kappa * (len(progs) - Q) else "ABS"
```

* **Device table** (static capacity, uploaded H2D with the batch):
  * `prog_ptr int32[4Q + 1]` (CSR into pieces)
  * `piece_tok int32[N]`
  * `piece_len int16[N]`
  * `piece_row int16[N]` (≡ 0 mod 32)
  * `piece_flags int8[N]` (bit 0 cin, bit 1 cout)
  * `piece_state int32[N]` (boundary-state slot, −1 if none)
  * `n_prog int32`

  Capacity 0.43 MB at N = 32768; the per-batch payload is 12 B·#pieces + 4 B·#programs.
* **Static bounds [PROVED].**
  * Pieces ≤ N.
  * Carried boundaries `Σ_{ℓ>C}(⌈ℓ/C⌉ − 1) ≤ Q − 1`, because `⌈ℓ/C⌉ − 1 < ℓ/C` gives a sum `< N/C ≤ Q`.
  * Programs under the guard: `≤ min(4Q, Q + (Q − 1)/κ)`.
  * Next-fit: two consecutive groups hold > C rows together, so `#groups < 2R/C + 1` with `R = Σ_{ℓ≤C} A⌈ℓ/A⌉`, and `≥ ⌈R/C⌉`.
  * K1/K4 programs ≤ Q − 1.
  * K2/K5 serial depth = `max_{ℓ>C}(⌈ℓ/C⌉ − 1)`, against Q − 1 for ABS (parallel over long segments).
* **Launch.** K3 and K6 are each one kernel over the program table. The branch on `prog_kind` is uniform per program,
  so there is no data-dependent branch in the inner loops.
  * Grid: `(4⌈N/C⌉, G)` with `if pid >= n_prog: return`, or a persistent grid (#SM × k) looping over `[0, n_prog)`.
  * Order: long-chunk programs first, since they carry the state GEMMs (LPT).
  * K1/K2/K4/K5 run only over long-segment pieces, with grids bounded by Q − 1.
  * The plan is built on the host where `cu_seqlens` originates (data loader), so no D2H sync is needed.

## A12.3 Exact counts

**Closed forms [PROVED]** (N a multiple of 128, Q = N/128; MACs per token, bf16x1). ABS: 96 entries/token at b = 64,
giving `96·30720 + 2·1,572,864 = 6,094,848` MACs/token.

| pack | programs ABS / A11 / A12-32 / A12-16 | entries/token A12 b16 / b64 (A11 b64) | MACs A12 b16 ÷ ABS | impl/a11.cost() ÷ A12 | gap rows/token | HBM A12 ÷ ABS |
|---|---|---|---|---|---|---|
| all-16 | Q / 8Q / 2Q / Q | 16 / 128 (256) | 491,520/6,094,848 = 0.0806 | (491,520 + 3,145,728)/491,520 = 7.40 | 0.75 | 53,768/221,968 → 0.243 |
| all-32 | Q / 4Q / Q / Q | 24 / 64 (128) | 737,280/6,094,848 = 0.121 | (983,040 + 3,145,728)/983,040 = 4.20 | 0 | 0.243 |
| dense | Q / Q / Q / Q | 72 / 96 (96) | 1 − 256·1,572,864/(6,094,848 N) | 1 + O(1/N) | 0 | 1 − O(1/N) |

ABS HBM per token = 53,768 + 2·10,372 (K1/K4 rows) + 147,456·(Q − 1)/Q (state passes) → 221,968 for large Q.

**Monte Carlo (40 seeds; medians of per-sample ratios; "min" is the minimum over seeds) [VERIFIED].** "A11÷A12 MACs b16" is
against A11 state-elided at the same tile size; "impl/a11.cost() ÷ A12" uses impl/a11's own convention for both.

| dist | N | mean len | #seg | programs ABS / A11 / A12-32 / A12-16 | A11÷A12-32 programs (min) | A12-32 ÷ ABS programs | issued entries/token A12 b16 / A12 b64 / ABS b64 | MACs A12 b16 ÷ ABS b64 | MACs A12 b64 ÷ ABS b64 | A11÷A12 MACs b16 | A11÷A12 MACs b64 | impl/a11.cost() ÷ A12 | gap rows/token | carried boundaries ABS / A12 | HBM A12 ÷ ABS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 1024 | 1024.0 | 1 | 8 / 8 / 8 / 8 | 1.00× (1.00) | 1.00 | 72 / 96 / 96 | 0.815 | 0.935 | 1.000 | 1.00× | 1.06× | 0.00 | 7 / 7 | 0.987 |
| dense | 4096 | 4096.0 | 1 | 32 / 32 / 32 / 32 | 1.00× (1.00) | 1.00 | 72 / 96 / 96 | 0.863 | 0.984 | 1.000 | 1.00× | 1.01× | 0.00 | 31 / 31 | 0.997 |
| dense | 32768 | 32768.0 | 1 | 256 / 256 / 256 / 256 | 1.00× (1.00) | 1.00 | 72 / 96 / 96 | 0.877 | 0.998 | 1.000 | 1.00× | 1.00× | 0.00 | 255 / 255 | 1.000 |
| rl_8_64 | 1024 | 36.6 | 28 | 8 / 28 / 12 / 11 | 2.32× (2.00) | 1.50 | 39 / 104 / 96 | 0.197 | 0.524 | 1.000 | 1.08× | 2.73× | 0.22 | 7 / 0 | 0.264 |
| rl_8_64 | 4096 | 36.2 | 113 | 32 / 113 / 48 / 44 | 2.36× (2.23) | 1.50 | 39 / 106 / 96 | 0.196 | 0.532 | 1.000 | 1.10× | 2.74× | 0.22 | 31 / 0 | 0.247 |
| rl_8_64 | 32768 | 35.9 | 914 | 256 / 914 / 385 / 347 | 2.37× (2.29) | 1.50 | 39 / 105 / 96 | 0.197 | 0.527 | 1.000 | 1.09× | 2.74× | 0.23 | 255 / 0 | 0.243 |
| all_16 | 1024 | 16.0 | 64 | 8 / 64 / 16 / 8 | 4.00× (4.00) | 2.00 | 16 / 128 / 96 | 0.081 | 0.645 | 1.000 | 2.00× | 7.40× | 0.75 | 7 / 0 | 0.264 |
| all_16 | 4096 | 16.0 | 256 | 32 / 256 / 64 / 32 | 4.00× (4.00) | 2.00 | 16 / 128 / 96 | 0.081 | 0.645 | 1.000 | 2.00× | 7.40× | 0.75 | 31 / 0 | 0.247 |
| all_16 | 32768 | 16.0 | 2048 | 256 / 2048 / 512 / 256 | 4.00× (4.00) | 2.00 | 16 / 128 / 96 | 0.081 | 0.645 | 1.000 | 2.00× | 7.40× | 0.75 | 255 / 0 | 0.243 |
| all_32 | 1024 | 32.0 | 32 | 8 / 32 / 8 / 8 | 4.00× (4.00) | 1.00 | 24 / 64 / 96 | 0.121 | 0.323 | 1.000 | 2.00× | 4.20× | 0.00 | 7 / 0 | 0.264 |
| all_32 | 4096 | 32.0 | 128 | 32 / 128 / 32 / 32 | 4.00× (4.00) | 1.00 | 24 / 64 / 96 | 0.121 | 0.323 | 1.000 | 2.00× | 4.20× | 0.00 | 31 / 0 | 0.247 |
| all_32 | 32768 | 32.0 | 1024 | 256 / 1024 / 256 / 256 | 4.00× (4.00) | 1.00 | 24 / 64 / 96 | 0.121 | 0.323 | 1.000 | 2.00× | 4.20× | 0.00 | 255 / 0 | 0.243 |
| u_1_62 | 1024 | 31.0 | 33 | 8 / 33 / 13 / 12 | 2.37× (1.92) | 1.62 | 40 / 116 / 96 | 0.199 | 0.585 | 1.000 | 1.14× | 2.73× | 0.30 | 7 / 0 | 0.264 |
| u_1_62 | 4096 | 31.3 | 131 | 32 / 131 / 53 / 46 | 2.47× (2.35) | 1.66 | 40 / 114 / 96 | 0.199 | 0.575 | 1.000 | 1.15× | 2.73× | 0.30 | 31 / 0 | 0.247 |
| u_1_62 | 32768 | 31.5 | 1040 | 256 / 1040 / 416 / 360 | 2.50× (2.43) | 1.62 | 39 / 113 / 96 | 0.198 | 0.570 | 1.000 | 1.15× | 2.75× | 0.30 | 255 / 0 | 0.243 |
| u_8_48 | 1024 | 27.7 | 37 | 8 / 37 / 14 / 11 | 2.67× (2.27) | 1.75 | 34 / 120 / 96 | 0.171 | 0.605 | 1.000 | 1.26× | 3.14× | 0.36 | 7 / 0 | 0.264 |
| u_8_48 | 4096 | 27.6 | 148 | 32 / 148 / 55 / 44 | 2.71× (2.49) | 1.72 | 34 / 119 / 96 | 0.171 | 0.600 | 1.000 | 1.25× | 3.14× | 0.37 | 31 / 0 | 0.247 |
| u_8_48 | 32768 | 28.0 | 1171 | 256 / 1171 / 437 / 350 | 2.69× (2.60) | 1.71 | 34 / 119 / 96 | 0.172 | 0.599 | 1.000 | 1.23× | 3.11× | 0.37 | 255 / 0 | 0.243 |
| geom_24 | 1024 | 23.8 | 43 | 8 / 43 / 16 / 13 | 2.69× (2.06) | 2.00 | 43 / 138 / 96 | 0.218 | 0.706 | 1.000 | 1.38× | 2.58× | 0.49 | 7 / 0 | 0.264 |
| geom_24 | 4096 | 23.6 | 174 | 32 / 174 / 64 / 50 | 2.76× (2.43) | 1.98 | 43 / 140 / 96 | 0.224 | 0.714 | 1.000 | 1.42× | 2.54× | 0.51 | 31 / 1 | 0.270 |
| geom_24 | 32768 | 23.8 | 1377 | 256 / 1383 / 503 / 394 | 2.74× (2.68) | 1.96 | 43 / 140 / 96 | 0.223 | 0.713 | 1.000 | 1.39× | 2.55× | 0.52 | 255 / 5 | 0.257 |
| bimodal_1_8_32_64 | 1024 | 25.9 | 40 | 8 / 40 / 16 / 13 | 2.47× (2.08) | 2.00 | 43 / 138 / 96 | 0.216 | 0.696 | 1.000 | 1.16× | 2.60× | 0.49 | 7 / 0 | 0.264 |
| bimodal_1_8_32_64 | 4096 | 25.4 | 161 | 32 / 161 / 64 / 49 | 2.51× (2.35) | 2.00 | 43 / 138 / 96 | 0.217 | 0.696 | 1.000 | 1.16× | 2.59× | 0.51 | 31 / 0 | 0.247 |
| bimodal_1_8_32_64 | 32768 | 26.3 | 1247 | 256 / 1247 / 499 / 390 | 2.50× (2.45) | 1.95 | 43 / 136 / 96 | 0.217 | 0.683 | 1.000 | 1.15× | 2.59× | 0.48 | 255 / 0 | 0.243 |
| lognorm_short | 1024 | 25.6 | 40 | 8 / 41 / 15 / 12 | 2.69× (2.15) | 1.88 | 41 / 128 / 96 | 0.219 | 0.669 | 1.000 | 1.36× | 2.56× | 0.43 | 7 / 0 | 0.264 |
| lognorm_short | 4096 | 26.9 | 152 | 32 / 154 / 58 / 47 | 2.66× (2.33) | 1.81 | 42 / 127 / 96 | 0.223 | 0.662 | 1.000 | 1.36× | 2.52× | 0.40 | 31 / 1 | 0.271 |
| lognorm_short | 32768 | 27.8 | 1179 | 256 / 1196 / 453 / 374 | 2.63× (2.48) | 1.77 | 43 / 126 / 96 | 0.236 | 0.659 | 1.000 | 1.35× | 2.43× | 0.38 | 255 / 14 | 0.284 |
| lognormal_sft | 1024 | 341.3 | 3 | 8 / 9 / 9 / 9 | 1.00× (1.00) | 1.12 | 70 / 100 / 96 | 0.755 | 0.935 | 1.000 | 1.00× | 1.12× | 0.00 | 7 / 7 | 0.976 |
| lognormal_sft | 4096 | 585.1 | 7 | 32 / 36 / 36 / 36 | 1.00× (1.00) | 1.12 | 71 / 100 / 96 | 0.790 | 0.953 | 1.000 | 1.00× | 1.08× | 0.00 | 31 / 29 | 0.941 |
| lognormal_sft | 32768 | 595.8 | 55 | 256 / 283 / 282 / 282 | 1.00× (1.00) | 1.10 | 71 / 99 / 96 | 0.795 | 0.949 | 1.000 | 1.00× | 1.07× | 0.00 | 255 / 230 | 0.920 |
| mixed_short_long | 1024 | 256.0 | 4 | 8 / 11 / 9 / 9 | 1.21× (1.00) | 1.12 | 68 / 100 / 96 | 0.768 | 0.935 | 1.000 | 1.00× | 1.09× | 0.02 | 7 / 7 | 0.981 |
| mixed_short_long | 4096 | 240.9 | 17 | 32 / 43 / 36 / 36 | 1.19× (1.03) | 1.12 | 67 / 100 / 96 | 0.755 | 0.923 | 1.000 | 1.00× | 1.10× | 0.02 | 31 / 27 | 0.896 |
| mixed_short_long | 32768 | 261.1 | 126 | 256 / 340 / 284 / 280 | 1.20× (1.13) | 1.11 | 68 / 98 / 96 | 0.764 | 0.923 | 1.000 | 1.01× | 1.09× | 0.02 | 255 / 216 | 0.880 |
| near_C_96_192 | 1024 | 128.0 | 8 | 8 / 12 / 12 / 12 | 1.00× (1.00) | 1.50 | 67 / 104 / 96 | 0.535 | 0.762 | 1.000 | 1.00× | 1.42× | 0.00 | 7 / 5 | 0.755 |
| near_C_96_192 | 4096 | 141.2 | 29 | 32 / 47 / 47 / 47 | 1.00× (1.00) | 1.47 | 67 / 105 / 96 | 0.530 | 0.747 | 1.000 | 1.00× | 1.43× | 0.00 | 31 / 18 | 0.662 |
| near_C_96_192 | 32768 | 143.1 | 229 | 256 / 378 / 378 / 378 | 1.00× (1.00) | 1.48 | 67 / 104 / 96 | 0.536 | 0.752 | 1.000 | 1.00× | 1.42× | 0.00 | 255 / 149 | 0.665 |

**All six N, short distributions:**

| dist | N | A11 programs | A12-32 programs | A12-16 programs | ABS programs | A11÷A12 programs | impl/a11.cost()÷A12 MACs | A12 b16 MACs ÷ ABS b64 | A12 b64 MACs ÷ ABS b64 | t ÷ ABS (2 µs, sum) |
|---|---|---|---|---|---|---|---|---|---|---|
| rl_8_64 | 1024 | 28 | 12 | 11 | 8 | 2.32× | 2.73× | 0.197 | 0.524 | 0.293 |
| rl_8_64 | 2048 | 57 | 24 | 22 | 16 | 2.36× | 2.74× | 0.197 | 0.534 | 0.283 |
| rl_8_64 | 4096 | 113 | 48 | 44 | 32 | 2.36× | 2.74× | 0.196 | 0.532 | 0.279 |
| rl_8_64 | 8192 | 228 | 97 | 87 | 64 | 2.38× | 2.74× | 0.196 | 0.529 | 0.277 |
| rl_8_64 | 16384 | 454 | 193 | 174 | 128 | 2.35× | 2.73× | 0.197 | 0.528 | 0.276 |
| rl_8_64 | 32768 | 914 | 385 | 347 | 256 | 2.37× | 2.74× | 0.197 | 0.527 | 0.275 |
| all_16 | 1024 | 64 | 16 | 8 | 8 | 4.00× | 7.40× | 0.081 | 0.645 | 0.254 |
| all_16 | 2048 | 128 | 32 | 16 | 16 | 4.00× | 7.40× | 0.081 | 0.645 | 0.246 |
| all_16 | 4096 | 256 | 64 | 32 | 32 | 4.00× | 7.40× | 0.081 | 0.645 | 0.243 |
| all_16 | 8192 | 512 | 128 | 64 | 64 | 4.00× | 7.40× | 0.081 | 0.645 | 0.241 |
| all_16 | 16384 | 1024 | 256 | 128 | 128 | 4.00× | 7.40× | 0.081 | 0.645 | 0.240 |
| all_16 | 32768 | 2048 | 512 | 256 | 256 | 4.00× | 7.40× | 0.081 | 0.645 | 0.239 |
| all_32 | 1024 | 32 | 8 | 8 | 8 | 4.00× | 4.20× | 0.121 | 0.323 | 0.253 |
| all_32 | 2048 | 64 | 16 | 16 | 16 | 4.00× | 4.20× | 0.121 | 0.323 | 0.245 |
| all_32 | 4096 | 128 | 32 | 32 | 32 | 4.00× | 4.20× | 0.121 | 0.323 | 0.241 |
| all_32 | 8192 | 256 | 64 | 64 | 64 | 4.00× | 4.20× | 0.121 | 0.323 | 0.239 |
| all_32 | 16384 | 512 | 128 | 128 | 128 | 4.00× | 4.20× | 0.121 | 0.323 | 0.239 |
| all_32 | 32768 | 1024 | 256 | 256 | 256 | 4.00× | 4.20× | 0.121 | 0.323 | 0.238 |
| geom_24 | 1024 | 43 | 16 | 13 | 8 | 2.69× | 2.58× | 0.218 | 0.706 | 0.311 |
| geom_24 | 2048 | 83 | 31 | 25 | 16 | 2.66× | 2.51× | 0.225 | 0.716 | 0.302 |
| geom_24 | 4096 | 174 | 64 | 50 | 32 | 2.76× | 2.54× | 0.224 | 0.714 | 0.314 |
| geom_24 | 8192 | 343 | 126 | 99 | 64 | 2.73× | 2.53× | 0.224 | 0.715 | 0.304 |
| geom_24 | 16384 | 692 | 250 | 197 | 128 | 2.76× | 2.54× | 0.224 | 0.708 | 0.305 |
| geom_24 | 32768 | 1383 | 503 | 394 | 256 | 2.74× | 2.55× | 0.223 | 0.713 | 0.305 |
| lognorm_short | 1024 | 41 | 15 | 12 | 8 | 2.69× | 2.56× | 0.219 | 0.669 | 0.306 |
| lognorm_short | 2048 | 76 | 29 | 24 | 16 | 2.66× | 2.58× | 0.218 | 0.652 | 0.297 |
| lognorm_short | 4096 | 154 | 58 | 47 | 32 | 2.66× | 2.52× | 0.223 | 0.662 | 0.312 |
| lognorm_short | 8192 | 302 | 114 | 94 | 64 | 2.63× | 2.48× | 0.229 | 0.658 | 0.319 |
| lognorm_short | 16384 | 596 | 227 | 187 | 128 | 2.63× | 2.43× | 0.235 | 0.660 | 0.324 |
| lognorm_short | 32768 | 1196 | 453 | 374 | 256 | 2.63× | 2.43× | 0.236 | 0.659 | 0.323 |

## A12.4 SRAM per program [PROVED]

The base is `impl/a8_plan.sram_plan()`, which counts 2-slice operands twice, so it is the bf16x2 worst case and covers
bf16x1 too: K3 169,984 B, K6 190,464 B. A grouped K3/K6 program adds its table entry in the impl/a12 05:17 format
(`program_table`: start row plus (offset, REAL rows) per piece, ≤ C/32 = 4 pieces) and two derived vectors:

| item | layout | bytes |
|---|---|---|
| program start (row / token) + piece count | int32 + int32 | 8 |
| per piece: offset from program start, real rows | 2 × int16, ≤ 4 pieces | 16 |
| per piece: source token start (for the masked loads) | int32, ≤ 4 pieces | 16 |
| per-row slot id (segmented prefix-sum restart; a 16-row tile never mixes slots at A = 32, so no in-tile mask) | int8 × C | 128 |
| lower-triangular visit mask over 16×16 tiles (or ≤ 4 compares per tile from the table) | 36 bits | 8 |
| **total added** | | **176** |

| kernel | A8 (bf16x2 plan) | + A12 group program | total B | KiB | limit 196,608 B (192 KiB) | headroom |
|---|---|---|---|---|---|---|
| K3 chunk_scan (q, g) | 169,984 | 176 | 170,160 | 166.17 | ok | 26,448 B |
| K6 chunk_bwd (q, g) | 190,464 | 176 | 190,640 | 186.17 | ok | 5,968 B |

Long-chunk programs and the full-slot (> 112 real rows) programs are A8 programs plus the same entry, so ≤ 186.2 KiB.
The A10 per-tile lo predicate adds ≤ 16 bits per head (16 B for Hg = 8), and K6 stays at 186.2 KiB with it.
The segmented prefix sum reuses A8's hi/lo vectors (`v = 16C` B). No other buffer changes. Grouped programs leave the
Hin/Lin staging idle and do not shrink the peak.

## A12.5 Modelled time [CONJECTURED]

t ÷ ABS, median of 40 seeds. The default model is 2 µs per program and no overlap ("sum"); "overlap" takes max(MMA, SFU, HBM).
"worst of 7" is the maximum over 3 program costs × {sum, overlap} plus MAC-only. The time model charges grouped programs
at η(16) = 0.67 and long chunks at 64-row tiles.

| dist | N | A11 (state-elided) t | A12-32 t (sum) | A12-32 t (overlap) | A12-32 worst of 7 | A12-16 t | A12-32 + tail-lead t | A12-32 all-64-row tiles (ns64) t | guard κ=¼,cap 4: share A12 / median t |
|---|---|---|---|---|---|---|---|---|---|
| dense | 1024 | 0.974 | 0.974 | 0.985 | 0.987 | 0.974 | 0.974 | 0.974 | 0.00 / 1.000 |
| dense | 4096 | 0.994 | 0.994 | 0.996 | 0.997 | 0.994 | 0.994 | 0.994 | 0.00 / 1.000 |
| dense | 32768 | 0.999 | 0.999 | 1.000 | 1.000 | 0.999 | 0.999 | 0.999 | 0.00 / 1.000 |
| rl_8_64 | 1024 | 0.330 | 0.293 | 0.287 | 0.366 | 0.291 | 0.293 | 0.361 | 1.00 / 0.293 |
| rl_8_64 | 4096 | 0.313 | 0.279 | 0.270 | 0.334 | 0.276 | 0.279 | 0.342 | 1.00 / 0.279 |
| rl_8_64 | 32768 | 0.309 | 0.275 | 0.265 | 0.325 | 0.273 | 0.275 | 0.337 | 1.00 / 0.275 |
| all_16 | 1024 | 0.360 | 0.254 | 0.299 | 0.387 | 0.237 | 0.254 | 0.409 | 1.00 / 0.254 |
| all_16 | 4096 | 0.343 | 0.243 | 0.281 | 0.366 | 0.226 | 0.243 | 0.390 | 1.00 / 0.243 |
| all_16 | 32768 | 0.339 | 0.239 | 0.276 | 0.360 | 0.223 | 0.239 | 0.385 | 1.00 / 0.239 |
| all_32 | 1024 | 0.306 | 0.253 | 0.275 | 0.303 | 0.253 | 0.253 | 0.298 | 1.00 / 0.253 |
| all_32 | 4096 | 0.292 | 0.241 | 0.259 | 0.287 | 0.241 | 0.241 | 0.284 | 1.00 / 0.241 |
| all_32 | 32768 | 0.288 | 0.238 | 0.254 | 0.283 | 0.238 | 0.238 | 0.280 | 1.00 / 0.238 |
| u_1_62 | 1024 | 0.337 | 0.295 | 0.290 | 0.376 | 0.291 | 0.295 | 0.375 | 1.00 / 0.295 |
| u_1_62 | 4096 | 0.323 | 0.282 | 0.273 | 0.346 | 0.278 | 0.282 | 0.357 | 1.00 / 0.282 |
| u_1_62 | 32768 | 0.318 | 0.278 | 0.268 | 0.336 | 0.274 | 0.278 | 0.351 | 1.00 / 0.278 |
| u_8_48 | 1024 | 0.337 | 0.286 | 0.293 | 0.376 | 0.280 | 0.286 | 0.389 | 1.00 / 0.286 |
| u_8_48 | 4096 | 0.322 | 0.273 | 0.275 | 0.349 | 0.267 | 0.273 | 0.364 | 1.00 / 0.273 |
| u_8_48 | 32768 | 0.317 | 0.269 | 0.270 | 0.340 | 0.264 | 0.269 | 0.360 | 1.00 / 0.269 |
| geom_24 | 1024 | 0.372 | 0.311 | 0.299 | 0.488 | 0.303 | 0.311 | 0.423 | 1.00 / 0.311 |
| geom_24 | 4096 | 0.366 | 0.314 | 0.301 | 0.449 | 0.307 | 0.312 | 0.415 | 1.00 / 0.314 |
| geom_24 | 32768 | 0.361 | 0.305 | 0.290 | 0.387 | 0.298 | 0.304 | 0.409 | 1.00 / 0.305 |
| bimodal_1_8_32_64 | 1024 | 0.362 | 0.309 | 0.299 | 0.439 | 0.302 | 0.309 | 0.417 | 1.00 / 0.309 |
| bimodal_1_8_32_64 | 4096 | 0.346 | 0.295 | 0.281 | 0.378 | 0.287 | 0.295 | 0.395 | 1.00 / 0.295 |
| bimodal_1_8_32_64 | 32768 | 0.339 | 0.290 | 0.275 | 0.363 | 0.283 | 0.290 | 0.385 | 1.00 / 0.290 |
| lognorm_short | 1024 | 0.361 | 0.306 | 0.298 | 0.651 | 0.300 | 0.306 | 0.415 | 1.00 / 0.306 |
| lognorm_short | 4096 | 0.361 | 0.312 | 0.300 | 0.455 | 0.305 | 0.311 | 0.406 | 1.00 / 0.312 |
| lognorm_short | 32768 | 0.371 | 0.323 | 0.312 | 0.408 | 0.318 | 0.321 | 0.410 | 1.00 / 0.323 |
| lognormal_sft | 1024 | 0.974 | 0.974 | 0.980 | 0.994 | 0.974 | 0.958 | 0.974 | 0.38 / 1.000 |
| lognormal_sft | 4096 | 0.949 | 0.949 | 0.945 | 0.999 | 0.949 | 0.940 | 0.949 | 0.93 / 0.949 |
| lognormal_sft | 32768 | 0.931 | 0.931 | 0.924 | 0.971 | 0.931 | 0.926 | 0.932 | 1.00 / 0.931 |
| mixed_short_long | 1024 | 0.969 | 0.964 | 0.983 | 0.995 | 0.964 | 0.961 | 0.972 | 0.45 / 1.000 |
| mixed_short_long | 4096 | 0.905 | 0.901 | 0.901 | 0.978 | 0.901 | 0.896 | 0.908 | 1.00 / 0.901 |
| mixed_short_long | 32768 | 0.893 | 0.889 | 0.884 | 0.938 | 0.889 | 0.886 | 0.895 | 1.00 / 0.889 |
| near_C_96_192 | 1024 | 0.770 | 0.770 | 0.770 | 0.918 | 0.770 | 0.751 | 0.774 | 0.90 / 0.770 |
| near_C_96_192 | 4096 | 0.700 | 0.700 | 0.679 | 0.835 | 0.700 | 0.684 | 0.706 | 1.00 / 0.700 |
| near_C_96_192 | 32768 | 0.703 | 0.703 | 0.681 | 0.758 | 0.703 | 0.687 | 0.708 | 1.00 / 0.703 |

## A12.6 Guard: zero regression

Evidence, over 2178 Monte Carlo batches here plus the 1960-batch stress set:
* Rule 1 (one segment → ABS) makes the dense rows exactly 1.000.
* The κ rule never picks A12 where any of the 7 models gives a ratio > 1.

Physically, one saved boundary avoids 18.9 MB of state traffic (≈ 7 µs at 2.68 TB/s), plus 0.40 GMAC of carry GEMMs and 2G
K1/K4 program instances. One extra program costs 2G instances, ≈ 1 µs at 8 µs per program. The model's break-even is
therefore κ ≈ 1/8, and κ = ¼ keeps a 2× margin.

| κ | cap (× ⌈N/C⌉) | worst ratio over 1960 batches × 7 models | mean t (2 µs, sum) | worst at |
|---|---|---|---|---|
| 0.5 | 2 | 1.0000 | 0.6966 | - |
| 0.5 | 4 | 1.0000 | 0.6586 | - |
| 0.5 | 8 | 1.0000 | 0.6586 | - |
| 0.5 | inf | 1.0000 | 0.6586 | - |
| 0.25 | 2 | 1.0000 | 0.6940 | - |
| 0.25 | 4 | 1.0000 | 0.6493 | - |
| 0.25 | 8 | 1.0000 | 0.6490 | - |
| 0.25 | inf | 1.0000 | 0.6490 | - |
| 0.125 | 2 | 1.0000 | 0.6934 | - |
| 0.125 | 4 | 1.0000 | 0.6481 | - |
| 0.125 | 8 | 1.0000 | 0.6364 | - |
| 0.125 | inf | 1.0000 | 0.6333 | - |
| 0.0625 | 2 | 1.0230 | 0.6926 | stress:tiny_plus_long N=2048 nseg=67 P12=32 Q=16 saved=1 |
| 0.0625 | 4 | 1.0554 | 0.6459 | stress:tiny_plus_long N=2048 nseg=135 P12=48 Q=16 saved=2 |
| 0.0625 | 8 | 1.1613 | 0.6332 | stress:tiny_plus_long N=1024 nseg=234 P12=63 Q=8 saved=4 |
| 0.0625 | inf | 1.6009 | 0.6126 | stress:half_C_plus_1 N=8192 nseg=4102 P12=1069 Q=64 saved=63 |
| 0.0 | 2 | 1.0592 | 0.6909 | stress:tiny_plus_long N=1024 nseg=33 P12=16 Q=8 saved=0 |
| 0.0 | 4 | 1.1090 | 0.6441 | stress:tiny_plus_long N=1024 nseg=51 P12=21 Q=8 saved=0 |
| 0.0 | 8 | 1.1613 | 0.6314 | stress:tiny_plus_long N=1024 nseg=234 P12=63 Q=8 saved=4 |
| 0.0 | inf | 2.9654 | 0.6093 | adv:all_1 N=32768 nseg=32768 P12=8192 Q=256 saved=255 |
| impl/a12 plan() (05:17; saved counted vs elided absolute) | - | 1.0000 | 0.6539 | grouped 0.71, slot 16 0.00 |
| robust 7-model argmin (exact counts) | - | 1.0000 | 0.6246 | - |
| per-batch oracle (min(A12-32, ABS) at default model) | - | - | 0.6088 | - |

Margin (largest ratio among the batches where the guard picks A12):

| guard | share picked | max ratio when picked | binding model | at |
|---|---|---|---|---|
| kappa=0.5 / cap=2 | 0.633 | 0.9946 | t_prog=8us / t_ovl | stress:dirichlet N=32768 nseg=8 {'P12': 260, 'saved': 2, 'Q': 256} |
| kappa=0.25 / cap=4 | 0.726 | 0.9972 | t_prog=8us / t_ovl | stress:dirichlet N=32768 nseg=8 {'P12': 259, 'saved': 1, 'Q': 256} |
| kappa=0.125 / cap=8 | 0.762 | 0.9972 | t_prog=8us / t_ovl | stress:dirichlet N=32768 nseg=8 {'P12': 259, 'saved': 1, 'Q': 256} |

Adversarial sets (N = 32768 unless stated). The guard falls back to ABS in these cases:
* tiny segments (≤ 4 tokens: 32-row slots inflate rows 8–32×);
* C-tails such as all_129 (programs double and 1 boundary is saved);
* one long segment plus singletons.

| set | N | #seg | programs ABS / A11 / A12-32 / A12-16 / A12-32+TL | saved / extra | A12-32 t | A12-32 worst of 7 | A12-16 t | tail-lead t | guard (κ=¼, cap 4) | picked: worst of 7 |
|---|---|---|---|---|---|---|---|---|---|---|
| all_1 | 32768 | 32768 | 256 / 32768 / 8192 / 4096 / 8192 | 255 / 7936 | 1.196 | 2.965 | 0.930 | 1.196 | ABS | 1.000 |
| all_2 | 32768 | 16384 | 256 / 16384 / 4096 / 2048 / 4096 | 255 / 3840 | 0.686 | 1.483 | 0.553 | 0.686 | ABS | 1.000 |
| all_4 | 32768 | 8192 | 256 / 8192 / 2048 / 1024 / 2048 | 255 / 1792 | 0.431 | 0.825 | 0.364 | 0.431 | ABS | 1.000 |
| all_8 | 32768 | 4096 | 256 / 4096 / 1024 / 512 / 1024 | 255 / 768 | 0.303 | 0.515 | 0.270 | 0.303 | A12 | 0.515 |
| all_17 | 32759 | 1927 | 256 / 1927 / 482 / 482 / 482 | 255 / 226 | 0.293 | 0.352 | 0.293 | 0.293 | A12 | 0.352 |
| all_24 | 32768 | 1366 | 256 / 1366 / 342 / 342 / 342 | 255 / 86 | 0.259 | 0.309 | 0.259 | 0.259 | A12 | 0.309 |
| all_33 | 32768 | 993 | 256 / 993 / 497 / 496 / 497 | 255 / 241 | 0.297 | 0.358 | 0.297 | 0.297 | A12 | 0.358 |
| all_48 | 32768 | 683 | 256 / 683 / 342 / 341 / 342 | 255 / 86 | 0.259 | 0.309 | 0.259 | 0.259 | A12 | 0.309 |
| all_65 | 32760 | 504 | 256 / 504 / 504 / 504 / 504 | 255 / 248 | 0.321 | 0.381 | 0.321 | 0.321 | A12 | 0.381 |
| all_96 | 32768 | 342 | 256 / 342 / 341 / 341 / 341 | 255 / 85 | 0.305 | 0.337 | 0.305 | 0.305 | A12 | 0.337 |
| all_128 | 32768 | 256 | 256 / 256 / 256 / 256 / 256 | 255 / 0 | 0.324 | 0.484 | 0.324 | 0.324 | A12 | 0.484 |
| all_129 | 32766 | 254 | 256 / 508 / 508 / 508 / 508 | 1 / 252 | 0.995 | 1.039 | 0.995 | 0.937 | ABS | 1.000 |
| all_130 | 32760 | 252 | 256 / 504 / 504 / 504 / 504 | 3 / 248 | 0.988 | 1.033 | 0.988 | 0.932 | ABS | 1.000 |
| 129_then_1 | 16510 | 254 | 129 / 381 / 286 / 270 / 254 | 1 / 157 | 0.998 | 1.053 | 0.996 | 0.937 | ABS | 1.000 |
| alt_1_127 | 16384 | 256 | 128 / 256 / 256 / 256 / 256 | 127 / 128 | 0.345 | 0.494 | 0.345 | 0.345 | A12 | 0.494 |
| one_long_plus_768x1 | 32768 | 769 | 256 / 1018 / 442 / 346 / 442 | 6 / 186 | 1.004 | 1.039 | 0.998 | 1.004 | ABS | 1.000 |
| geom_mean_32 | 32768 | 1010 | 256 / 1025 / 464 / 381 / 461 | 240 / 208 | 0.335 | 0.389 | 0.329 | 0.332 | A12 | 0.389 |
| N1024_two_halves | 1024 | 2 | 8 / 8 / 8 / 8 / 8 | 1 / 0 | 0.884 | 0.884 | 0.884 | 0.884 | A12 | 0.884 |
| N1024_1000_24 | 1024 | 2 | 8 / 9 / 9 / 9 / 9 | 0 / 1 | 0.977 | 0.988 | 0.977 | 0.976 | ABS | 1.000 |
| N1024_8x128 | 1024 | 8 | 8 / 8 / 8 / 8 / 8 | 7 / 0 | 0.344 | 0.484 | 0.344 | 0.344 | A12 | 0.484 |
| N1024_all_33 | 1024 | 32 | 8 / 32 / 16 / 16 / 16 | 7 / 8 | 0.317 | 0.387 | 0.317 | 0.317 | A12 | 0.387 |
| N1024_255x4+4 | 1024 | 256 | 8 / 256 / 64 / 32 / 64 | 7 / 56 | 0.457 | 0.886 | 0.387 | 0.457 | ABS | 1.000 |

## A12.7 Where A12 loses and its limits

* **Segments of 1–8 tokens.** Bitwise slots of 32 rows give row utilisation ≤ 0.25. all_8 still passes (P12 = 4Q,
  t 0.303, worst 0.515), but all_1/2/4 exceed the 4Q cap and fall back to ABS (A12/32 would give 1.20 / 0.69 / 0.43 with worst 2.97 / 1.48 / 0.83). Non-bitwise dense packing (SYS-W3 `SGD`/`ABS+skip`
  b = 16, 0.28) or A12/16 (0.27 on all_8) are the options when bitwise invariance is not required.
* **Long segments with short tails.** A12 = A11 here and gets no help from grouping; tail-lead gives a 6 % gain that the guard
  still rejects.
* **64-row tiles in groups.** Slot padding makes issued entries exceed ABS, so the gain is carry elision only.
* **Model limits.** The time model is a roofline with assumed constants. Per-slot load overhead and the η(16) MMA efficiency
  are not measured, and the per-program cost is assumed independent of the number of slots. Token reductions (dt_bias,
  A_log, D) are bitwise only with a segment-anchored order (ALG-W3); they are not costed here (H floats per program).

## A12.8 Follow-up (05:20): chunk-aligned packs and the elided absolute path

The coordinator's `plan()` (05:17) counts `saved = carried_abs − carried_grouped`, where `carried_abs` counts only the
absolute boundaries that cut a segment. That definition presumes an absolute port that also elides state passes and carry GEMMs
at boundaries falling on segment starts. My A12.6 sweep assumed the opposite, an absolute path that carries state at every boundary
(Mamba-2 SSD). The current impl/a8 numpy is in between: it runs K1/K2/K4/K5 on every chunk and drops only an opener's Hb.
Script: `a12_elided.py` / `a12_elided_sweep.py` / `a12_elided_mac.py`, same 1960 batches, 7 models (CONJECTURED times,
PROVED counts; elided counts from SYS-W3's validated `ABS_SKIP` counters).

**(a) all-16 (segment starts on every chunk boundary).** Grouped needs 2× the programs and issues 16 entries/token,
against 96 (causal 64) or 128 (A8-full) for absolute.

| N | absolute baseline | its carried boundaries | issued entries/token abs / grouped | grouped ÷ abs program instances | grouped ÷ abs HBM | grouped t (2 µs, sum) | best of 7 | worst of 7 | worst model |
|---|---|---|---|---|---|---|---|---|---|
| 1024 | ABS: every boundary carries state (Mamba-2 style, SYS-W4 baseline) | 7 | 96 / 16 | 1.00 | 0.264 | 0.254 | 0.081 | 0.387 | t_prog=8us / t_ovl |
| 1024 | ABSE64nt: state elided at segment starts, all causal 64-tiles (impl/a8 port + carry flags) | 0 | 96 / 16 | 2.00 | 1.000 | 0.738 | 0.167 | 1.274 | t_prog=8us / t_ovl |
| 1024 | ABSE64: elided + segment tile predicate at 64-row tiles | 0 | 64 / 16 | 2.00 | 1.000 | 0.854 | 0.250 | 1.274 | t_prog=8us / t_ovl |
| 1024 | ABSE16: elided + segment tile predicate at 16-row tiles (not bitwise per row) | 0 | 16 / 16 | 2.00 | 1.000 | 1.074 | 1.000 | 1.274 | t_prog=8us / t_ovl |
| 32768 | ABS: every boundary carries state (Mamba-2 style, SYS-W4 baseline) | 255 | 96 / 16 | 1.00 | 0.243 | 0.239 | 0.081 | 0.360 | t_prog=8us / t_ovl |
| 32768 | ABSE64nt: state elided at segment starts, all causal 64-tiles (impl/a8 port + carry flags) | 0 | 96 / 16 | 2.00 | 1.000 | 0.738 | 0.167 | 1.274 | t_prog=8us / t_ovl |
| 32768 | ABSE64: elided + segment tile predicate at 64-row tiles | 0 | 64 / 16 | 2.00 | 1.000 | 0.854 | 0.250 | 1.274 | t_prog=8us / t_ovl |
| 32768 | ABSE16: elided + segment tile predicate at 16-row tiles (not bitwise per row) | 0 | 16 / 16 | 2.00 | 1.000 | 1.074 | 1.000 | 1.274 | t_prog=8us / t_ovl |

* **Elided absolute port (the coordinator's semantics):** **all-16 → absolute is right.** The two have equal HBM bytes, so the only
  gain is tile MACs, against 2× program instances. The default model gives 0.74, but the HBM-bound model with 8 µs programs gives
  1.27, so the gain is not robust. Against an absolute path that also has a 16-row segment tile predicate, grouped is strictly
  dominated (1.074: same tiles, 2× programs).
* **Absolute path that passes state at every boundary (Mamba-2 kernels):** all-16 grouped is 0.24 (worst 0.36). Absolute then
  leaves 4× on the table.
* **The `saved` definition must match the absolute kernel actually shipped.** My A12.6 rule, used against an elided absolute path, regresses up to
  1.82 (all_8: it counts 255 boundaries as saved that the elided path never pays). With elided semantics, use the
  coordinator's `saved`, as impl/a12 now does.

**(b) Zero regression of the 05:17 `plan()` against the elided baselines.**

| guard | baseline | worst of 7 models | worst of the 6 time models | mean t vs that baseline | share grouped | worst at |
|---|---|---|---|---|---|---|
| G1 draft plan() | ABS | 1.0000 | 1.0000 | 0.6539 | 0.713 | - |
| G1 draft plan() | ABSE64nt | 1.0340 | 1.0000 | 0.6787 | 0.713 | stress:dirichlet N=1024 nseg=5 P12=11 Q=8 saved_el=1 model=compute_only(macs) |
| G1 draft plan() | ABSE64 | 1.0340 | 1.0000 | 0.6794 | 0.713 | stress:dirichlet N=1024 nseg=5 P12=11 Q=8 saved_el=1 model=compute_only(macs) |
| G2 kappa=0.25 + draft-MACs<=abs | ABS | 1.0000 | 1.0000 | 0.6540 | 0.711 | - |
| G2 kappa=0.25 + draft-MACs<=abs | ABSE64nt | 1.0340 | 1.0000 | 0.6789 | 0.711 | stress:dirichlet N=1024 nseg=5 P12=11 Q=8 saved_el=1 model=compute_only(macs) |
| G2 kappa=0.25 + draft-MACs<=abs | ABSE64 | 1.0340 | 1.0000 | 0.6795 | 0.711 | stress:dirichlet N=1024 nseg=5 P12=11 Q=8 saved_el=1 model=compute_only(macs) |
| G3 kappa=0.25 + causal-MACs<=ABSE | ABS | 1.0000 | 1.0000 | 0.6534 | 0.710 | - |
| G3 kappa=0.25 + causal-MACs<=ABSE | ABSE64nt | 1.0000 | 1.0000 | 0.6789 | 0.710 | all_32 N=1024 nseg=32 P12=8 Q=8 saved_el=0 model=t_prog=0.5us / t_ovl |
| G3 kappa=0.25 + causal-MACs<=ABSE | ABSE64 | 1.0010 | 1.0000 | 0.6795 | 0.710 | lognormal_sft N=8192 nseg=7 P12=67 Q=64 saved_el=3 model=compute_only(macs) |
| SYS-W4 A12.6 rule (saved counted vs every-boundary ABS) | ABS | 1.0000 | - | 0.6497 | - | dense N=1024 nseg=1 P12=8 Q=8 |
| SYS-W4 A12.6 rule (saved counted vs every-boundary ABS) | ABSE64nt | 1.8223 | - | 0.6778 | - | adv:all_8 N=32768 nseg=4096 P12=1024 Q=256 |
| SYS-W4 A12.6 rule (saved counted vs every-boundary ABS) | ABSE64 | 1.8223 | - | 0.6788 | - | adv:all_8 N=32768 nseg=4096 P12=1024 Q=256 |
| per-batch oracle | ABS | - | - | 0.6090 | - | - |
| per-batch oracle | ABSE64nt | - | - | 0.6576 | - | - |
| per-batch oracle | ABSE64 | - | - | 0.6594 | - | - |

* Under the 6 time models the 05:17 rule is zero-regression against every baseline. The worst is 1.0000075, which is the 12 B/piece table read
  on an otherwise identical HBM-bound schedule (all_32 at N = 1024).
* Under the MAC-only (fully compute-bound) model, one of 1960 batches regresses by 3.4 % against an elided absolute path:
  `stress:dirichlet`, N = 1024, 5 segments, P12 = 11 vs Q = 8, 1 boundary saved. Long segments split from their own start
  pay extra tail tiles, and the draft's full-square MAC convention does not see this.
* Fix (optional, O(#pieces)): also require `causal MACs(A12) ≤ causal MACs(absolute, elided)`. The A12 side is `Σ_p m_p(m_p+1)/2`
  16-tiles for groups, 64-tiles for long and full-slot programs, plus carried rows. The absolute side is 3 64-tiles per full chunk plus
  carried rows only where a segment continues. This rule (G3) reaches worst 1.0000 against ABSE64nt and 1.0010 against ABSE64, with mean t unchanged
  (0.6789 vs 0.6787 against the elided path).

---------------------------------------------------------------------------------------------------------------------

## A10: bf16x2 split products and lo-slice skipping

### A10.1 MAC share of every mm call [PROVED from impl/a8_tiled_semisep_scan.py]

Per chunk, A8-full convention (all C/BN column tiles × C rows, as impl/a8 computes). `split` is the operand that
`mm(…, split)` turns into hi + lo (1,8,7) slices under bf16x2. Each split call becomes 2 GEMMs, and the lo GEMM has the hi GEMM's MACs.

| kernel | mm call | split | class | MACs/chunk (M, x1) | share of bf16x1 | share of bf16x2 | lo-slice share of bf16x2 |
|---|---|---|---|---|---|---|---|
| K1 | local = (B^T diag(le Delta)) X | A | state | 67.1 | 0.074 | 0.078 | 0.039 |
| K3 | Gm = C B^T | - | unsplit | 16.8 | 0.019 | 0.010 | 0.000 |
| K3 | carry-in C Hb | B | state | 67.1 | 0.074 | 0.078 | 0.039 |
| K3 | (L o Gm o Delta)[:, J] X[J] | A | intra | 67.1 | 0.074 | 0.078 | 0.039 |
| K4 | U = C^T diag(d) Ybar | B | state | 67.1 | 0.074 | 0.078 | 0.039 |
| K6 | Ybar Hin^T | B | state | 67.1 | 0.074 | 0.078 | 0.039 |
| K6 | X~ Lin^T | B | state | 67.1 | 0.074 | 0.078 | 0.039 |
| K6 | B Lin | B | state | 67.1 | 0.074 | 0.078 | 0.039 |
| K6 | G_J = C B[J]^T | - | unsplit | 16.8 | 0.019 | 0.010 | 0.000 |
| K6 | Z_J = Ybar X~[J]^T | - | unsplit | 67.1 | 0.074 | 0.039 | 0.000 |
| K6 | gX[J] += M_J^T Ybar | A | intra | 67.1 | 0.074 | 0.078 | 0.039 |
| K6 | gB[J] += N_J^T C | A | intra | 134.2 | 0.148 | 0.157 | 0.078 |
| K6 | gC += N_J B[J] | A | intra | 134.2 | 0.148 | 0.157 | 0.078 |
| all |  |  |  | x1 906.0 / x2 1711.3 | 1 | 1 | 0.471 |

Three classes:
* intra-chunk L∘G / L∘Z products (K3 `L∘G·X`; K6 `Mᵀ·Ȳ`, `Nᵀ·C`, `N·B`): split left operand;
* state products (K1 local; K3 `C·Hb`; K4 `U`; K6 `Ȳ·Hinᵀ`, `X̃·Linᵀ`, `B·Lin`): split state operand;
* unsplit inputs (both Grams, `Z = Ȳ·X̃ᵀ`).

The lo GEMMs are 47.1 % of bf16x2 MACs: 23.5 % intra and 23.5 % state.

### A10.2 Maximal saving from skipping the intra lo GEMM on a fraction f of the tiles [PROVED]

`speedup(f) = x2 / (x2 − f·lo_intra)`. f is the MAC-weighted fraction of visited intra tiles. Upper-triangle tiles are
exact zeros and are already skipped in the causal conventions.

| tile convention | bf16x2 ÷ bf16x1 MACs | lo intra ÷ x2 | lo state ÷ x2 | max speedup, intra lo (f=1) | f needed for 1.15× | A12 grouped program (no state): lo intra ÷ x2 | its max speedup (f=1) |
|---|---|---|---|---|---|---|---|
| A8-full (all C/BN column tiles x C rows) | 1.889 | 0.235 | 0.235 | 1.308 | 0.554 | 0.444 | 1.800 |
| causal b=64 (3 of 4 tiles) | 1.903 | 0.203 | 0.271 | 1.255 | 0.641 | 0.444 | 1.800 |
| causal b=16 (36 of 64 tiles) | 1.917 | 0.172 | 0.306 | 1.208 | 0.757 | 0.444 | 1.800 |

### A10.3 How many tiles are skippable [VERIFIED, Monte Carlo, 32 seeds per cell, seed 20261203]

Criterion (a placeholder for prec-w4 / alg-w4's θ): the causal tile (I, J) drops its lo GEMM iff
`L_max(I, J) = exp(S_{i0} − S_{j1}) ≤ θ`, with i0 the first row of I and j1 the last column of J. A tile touching the
diagonal has L_max = 1. The added error is ≤ u8·θ·Σ_{j∈J}|G_ij Δ_j x_j| per skipped tile. State products: a BM-row
block drops its lo GEMM iff its maximal weight `d_{i0} = exp(S_{i0})` (carry-in products) or `le_{j1} = exp(S_end − S_{j1})`
(carry-out products) is ≤ θ.

Distributions:
* init: A ~ U[1, 16], dt log-uniform [1e−3, 1e−1];
* trained_heavy: A_log ~ N(log 4, 1.5), dt lognormal(0.01, 1.5);
* trained_bimodal: 25 % slow heads, A·dt ~ 1e−3;
* slow_all: long-memory heads.

| dt/A distribution / tiles | θ = 2^-8 | 2^-10 | 2^-12 | 2^-16 |
|---|---|---|---|---|
| init / BM=64,BN=16 | 0.112 | 0.088 | 0.067 | 0.035 |
| init / BM=64,BN=32 | 0.088 | 0.064 | 0.043 | 0.013 |
| init / BM=16,BN=16 | 0.309 | 0.257 | 0.214 | 0.147 |
| init / state / BM=64 | 0.400 | 0.361 | 0.324 | 0.253 |
| init / state / BM=16 | 0.590 | 0.528 | 0.473 | 0.378 |
| trained_heavy / BM=64,BN=16 | 0.092 | 0.079 | 0.069 | 0.054 |
| trained_heavy / BM=64,BN=32 | 0.069 | 0.060 | 0.052 | 0.040 |
| trained_heavy / BM=16,BN=16 | 0.253 | 0.222 | 0.197 | 0.160 |
| trained_heavy / state / BM=64 | 0.284 | 0.255 | 0.232 | 0.197 |
| trained_heavy / state / BM=16 | 0.467 | 0.422 | 0.386 | 0.327 |
| trained_bimodal / BM=64,BN=16 | 0.095 | 0.074 | 0.055 | 0.024 |
| trained_bimodal / BM=64,BN=32 | 0.074 | 0.051 | 0.031 | 0.004 |
| trained_bimodal / BM=16,BN=16 | 0.263 | 0.220 | 0.181 | 0.117 |
| trained_bimodal / state / BM=64 | 0.364 | 0.324 | 0.292 | 0.224 |
| trained_bimodal / state / BM=16 | 0.506 | 0.460 | 0.413 | 0.319 |
| slow_all / BM=64,BN=16 | 0.000 | 0.000 | 0.000 | 0.000 |
| slow_all / BM=64,BN=32 | 0.000 | 0.000 | 0.000 | 0.000 |
| slow_all / BM=16,BN=16 | 0.000 | 0.000 | 0.000 | 0.000 |
| slow_all / state / BM=64 | 0.000 | 0.000 | 0.000 | 0.000 |
| slow_all / state / BM=16 | 0.000 | 0.000 | 0.000 | 0.000 |

| θ | dist / tiles | f intra | f state | bf16x2 MAC speedup, intra lo only | intra + state lo |
|---|---|---|---|---|---|
| 2^-8 | init / causal b=64 (3 of 4 tiles) | 0.112 | 0.400 | 1.023 | 1.151 |
| 2^-8 | init / causal b=16 (36 of 64 tiles) | 0.309 | 0.590 | 1.056 | 1.305 |
| 2^-8 | trained_heavy / causal b=64 (3 of 4 tiles) | 0.092 | 0.284 | 1.019 | 1.106 |
| 2^-8 | trained_heavy / causal b=16 (36 of 64 tiles) | 0.253 | 0.467 | 1.046 | 1.230 |
| 2^-8 | trained_bimodal / causal b=64 (3 of 4 tiles) | 0.095 | 0.364 | 1.020 | 1.134 |
| 2^-8 | trained_bimodal / causal b=16 (36 of 64 tiles) | 0.263 | 0.506 | 1.047 | 1.250 |
| 2^-8 | slow_all / causal b=64 (3 of 4 tiles) | 0.000 | 0.000 | 1.000 | 1.000 |
| 2^-8 | slow_all / causal b=16 (36 of 64 tiles) | 0.000 | 0.000 | 1.000 | 1.000 |
| 2^-10 | init / causal b=64 (3 of 4 tiles) | 0.088 | 0.361 | 1.018 | 1.131 |
| 2^-10 | init / causal b=16 (36 of 64 tiles) | 0.257 | 0.528 | 1.046 | 1.259 |
| 2^-10 | trained_heavy / causal b=64 (3 of 4 tiles) | 0.079 | 0.255 | 1.016 | 1.093 |
| 2^-10 | trained_heavy / causal b=16 (36 of 64 tiles) | 0.222 | 0.422 | 1.040 | 1.201 |
| 2^-10 | trained_bimodal / causal b=64 (3 of 4 tiles) | 0.074 | 0.324 | 1.015 | 1.115 |
| 2^-10 | trained_bimodal / causal b=16 (36 of 64 tiles) | 0.220 | 0.460 | 1.039 | 1.218 |
| 2^-10 | slow_all / causal b=64 (3 of 4 tiles) | 0.000 | 0.000 | 1.000 | 1.000 |
| 2^-10 | slow_all / causal b=16 (36 of 64 tiles) | 0.000 | 0.000 | 1.000 | 1.000 |
| 2^-12 | init / causal b=64 (3 of 4 tiles) | 0.067 | 0.324 | 1.014 | 1.113 |
| 2^-12 | init / causal b=16 (36 of 64 tiles) | 0.214 | 0.473 | 1.038 | 1.222 |
| 2^-12 | trained_heavy / causal b=64 (3 of 4 tiles) | 0.069 | 0.232 | 1.014 | 1.083 |
| 2^-12 | trained_heavy / causal b=16 (36 of 64 tiles) | 0.197 | 0.386 | 1.035 | 1.180 |
| 2^-12 | trained_bimodal / causal b=64 (3 of 4 tiles) | 0.055 | 0.292 | 1.011 | 1.099 |
| 2^-12 | trained_bimodal / causal b=16 (36 of 64 tiles) | 0.181 | 0.413 | 1.032 | 1.187 |
| 2^-12 | slow_all / causal b=64 (3 of 4 tiles) | 0.000 | 0.000 | 1.000 | 1.000 |
| 2^-12 | slow_all / causal b=16 (36 of 64 tiles) | 0.000 | 0.000 | 1.000 | 1.000 |

**Conclusion [VERIFIED for these distributions].** Intra-tile lo skipping alone gives 1.01–1.06× fewer bf16x2 MACs at
C = 128 for θ ∈ [2^−12, 2^−8]; the 1.15× target needs f ≥ 0.64 (64-row tiles) or 0.76 (16-row tiles). The reason is that the
near corner of every causal tile is ≤ 49 steps (64×16 tiles) or ≤ 97 steps (16×16) from the diagonal, while the init decay rate
is ≈ 0.18/step on average and much lower for small-A heads. Adding the state-term lo GEMMs, with row-block predicates on d and le,
gives 1.08–1.31×. 16-row blocks clear 1.15× for all three non-degenerate distributions at every θ ∈ [2^−12, 2^−8];
64-row blocks clear it only for init at θ = 2^−8.
Long-memory heads give nothing in either case.

### A10.4 Time, SRAM and the predicate [roofline CONJECTURED; SRAM PROVED]

| kernel (per chunk, all heads, causal b=64) | HBM MB | FLOP/B x1 | FLOP/B x2 | ridge | t_mem µs | t x1 (overlap) µs | t x2 µs | t x2, all intra lo skipped µs | f where x2 turns HBM-bound |
|---|---|---|---|---|---|---|---|---|---|
| K3 | 4.74 | 55 | 105 | 185 | 1.77 | 1.77 | 1.77 | 1.77 | 0.000 |
| K6 | 8.44 | 122 | 230 | 185 | 3.15 | 3.15 | 3.92 | 3.15 | 0.757 |
| K3_grouped_no_state | 2.64 | 48 | 86 | 185 | 0.98 | - | 0.98 | 0.98 | - |
| K6_grouped_no_state | 4.24 | 148 | 267 | 185 | 1.58 | - | 2.29 | 1.58 | - |

* **K3** is HBM-bound even in bf16x2 (105 FLOP/B against a ridge of 185), so lo skipping in K3 saves no time under overlap.
* **K6** in bf16x2 is compute-bound by 1.24× (230 FLOP/B) and becomes HBM-bound once f_intra ≥ 0.76. Its time gain is
  capped at 3.92 → 3.15 µs per chunk. At realistic f_intra ≈ 0.09 it is ≈ 2 %.
* **A12 grouped programs** (no state traffic): K6 bf16x2 is MMA-bound (267 FLOP/B), so lo skipping would pay there. The
  pieces are short, though, so their tiles are near-diagonal and f is small.
* **Predicate.** It is one subtract and compare per (tile, head) on the hi/lo prefix sums already resident in SRAM (A8's `v`).
  The mask is ≤ (C/BM)·(C/BN) bits per head, 16 bits at 64×16, so **SRAM is unchanged**. The lo-slice buffers must stay
  for the tiles that are not skipped, so the peak does not drop.
  * The branch is uniform per (tile, head) k-step: issue one wgmma or two, plus skip the lo-slice construction (subtract and round). There is no divergence and no host sync.
  * Row-block predicates for the state products use d and le from the same vectors.

## Reproduction

```
cd /workspace/claude-work/scratch/coord1/sys-w4
OMP_NUM_THREADS=1 python3 a12_model.py 40        # 15 s, writes a12_table.json (self-checks first)
OMP_NUM_THREADS=1 python3 a12_guard.py 60        # 30 s, a12_guard.json
OMP_NUM_THREADS=1 python3 a12_guard_margin.py    # 25 s
OMP_NUM_THREADS=1 python3 a10_model.py           # 10 s
python3 make_tables.py --render SYS-W4.template.md
```
