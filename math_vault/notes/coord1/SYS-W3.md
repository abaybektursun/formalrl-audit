# SYS-W3: A11 segment-aligned chunk scan cost model; A9 fused K = 4 conv + chunk scan SRAM plan and cost model (agent sys-w3)

Every table below comes from the JSON files via `scratch/coord1/sys-w3/make_tables.py`. This file is
`make_tables.py --render SYS-W3.template.md`; nothing is transcribed by hand. Scripts, data and logs are in
`/workspace/claude-work/scratch/coord1/sys-w3/`. The coordinator owns the numpy drop-ins; this report covers the
hardware side: counts, SRAM, HBM bytes, roofline and guards.

| file | content |
|---|---|
| `a11_model.py` → `a11_table.json` | exact numba counters for 6 chunking strategies (tiles visited, useful entries, carried rows/columns, carried state boundaries, programs); a brute-force tile-enumeration check; Monte Carlo over 9 length distributions × N ∈ {1024..32768} × 40 seeds; 17 adversarial length sets; the closed-form and robust guards |
| `a9_model.py` → `a9_table.json` | per-program SRAM (phased liveness, buffer by buffer) for V0/V1/V15/V2/V2b8 × bf16x1/x2; check against `impl/a8_tiled_semisep_scan.sram_plan`; retained bytes, HBM bytes per kernel, conv work, roofline, break-even bandwidth, guard |
| `a9_bench.cpp`, `a9_bench.py` → `a9_bench.json` | CPU timing: conv recompute / conv adjoint (C++) vs the scan work of one chunk program (C++ and numpy + OpenBLAS), checked against `impl/a3_short_conv.py` |
| `make_tables.py`, `SYS-W3.template.md`, `tables.md` | renderer, this template, all tables |

Labels: **[PROVED]** means an exact count by construction (formula plus counter, or checked against brute force).
**[VERIFIED]** means numerically checked. **[MEASURED]** means wall time on this CPU (2 shared cores, load average
7–20 during the runs, so numbers are min over 25 rounds within a run, then min over 3 runs). **[CONJECTURED]** means an H100-class
roofline with assumed constants; nothing here was measured on a GPU.

Shared shape (A8 production): C = 128, H = 64 heads, P = 64, G = 8, N_state = 128, H/G = 8, xBC width
W = HP + 2GN = 6144, K = 4. The engines are bf16x1 / bf16x2 as in A8. Boundary states, costates and local states are
binary32: one tensor for all heads is H·N·P·4 = 2 MiB per chunk.

---------------------------------------------------------------------------------------------------------------------

## A11: segment-aware chunking for packed batches

### A11.0 Summary

* **The big saving is not `C² → Σ len²`. It is removing state passes [PROVED counts, CONJECTURED time].** Every
  carried chunk boundary costs 9 binary32 state passes: local w+r, Hb w + 2r, U w+r, Lin w+r. That is 18 MiB, or
  144 KiB/token at C = 128. It also costs 3·H·N·P MACs per carried row and per carried column. Activations cost only
  52.5 KiB/token in K3 + K6. In the baseline the HBM term is 0.71–0.72 of the modelled time (§A11.6).
  Absolute chunks cut almost every short segment, so they carry state at about every boundary even when tile
  predicates skip all cross-segment entries. For 8–64-token documents, `ABS+skip` (the pure `C² → Σ len²` tile skip)
  gets MACs to 0.31 but HBM bytes stay at 0.91, so time is 0.80. Segment-aligned grouping gets MACs to 0.197, HBM to
  0.245 and time to 0.27 (§A11.3).
* **Recommended schedule: `SGA` [PROVED counts].**
  * Segments longer than C are split into C-chunks from their own start; their tiles use b = 64 (wgmma rows).
  * Segments of length ≤ C get b_short-aligned slots (b_short = 16, or 32 if the mean short length > 40). The slots
    are packed next-fit, in stream order, into programs of ≤ C rows.
  * A block-diagonal tile predicate is computed on the host from `cu_seqlens`. Because the slots are aligned it is
    exact at tile level, and it needs no device branch on data.
  * Single-chunk segments need no K1, K2, K4 or K5 work, no carry-in/carry-out MACs and no state traffic.
  * Bitwise packed == per-row holds if (i) each slot restarts the double-single prefix sum of `a` (A8's chunk-global
    cumsum would give different `S_i − S_j` roundings), (ii) slots start at multiples of the MMA k-block, and
    (iii) token reductions (`dt_bias`, `A_log`, `D`, `w̄`) are done per segment, then combined in a fixed order.
    (Hardware requirement, CONJECTURED; the coordinator's bitwise test is the authority.)
* **Gains (robust bitwise pick, median t/t_base, default model) [CONJECTURED time, PROVED counts]:**
  * short 8–64: 0.27–0.29 (worst over the 7 models 0.31–0.35; MACs 0.197; HBM 0.24–0.26)
  * near-C 96–192: 0.70–0.72
  * mixed (80 % short + long): 0.89–0.96
  * lognormal SFT: 0.94–0.97
  * lognormal RL / uniform: 0.96–0.99
  * dense, one segment per row: ≤ 1, identical schedule. The 0.974 at N = 1024 comes only from skipping chunk 0's
    zero carry-in and the unused final state, which the Mamba-2-style baseline computes.
* **A8 side finding [PROVED]:** A8's K3/K6 visit all C/BN column tiles for all C rows, including the upper triangle.
  Causal tile skipping at b = 64, as Mamba-2 does, cuts 13.9 % of the block's MACs (A8-full = 1.161× the causal
  baseline) and 4.2 % of modelled time.
* **Guards (zero regression):**
  * **Robust exact guard.** On the host, at collation, in O(#segments + N/b), evaluate the exact counts of 10 bitwise
    candidates under 7 hardware models: t_prog ∈ {0.5, 2, 8} µs × {no-overlap, overlap}, plus a MAC-only model.
    Keep the candidate whose worst ratio to the baseline is smallest. The baseline has ratio 1 under every model, so
    this never regresses under any of them. The worst observed is 1.000 over 1,926 Monte Carlo batches and 17
    adversarial sets (§A11.5).
  * **Closed-form guard** (`guard_simple`, no cost evaluation):
    * one segment → baseline
    * 16-row slot inflation of the ≤ C segments > 2 → baseline
    * `saved_boundaries ≥ 0.5 · extra_programs` → `SGA b=64/16` (`/32` if the mean short length > 40)
    * otherwise → baseline

    Here `saved_boundaries = (⌈N/C⌉ − 1) − Σ_{len>C}(⌈len/C⌉ − 1)` and
    `extra_programs = Σ_{len>C}⌈len/C⌉ + ⌈Σ_{len≤C} 16⌈len/16⌉ / C⌉ − ⌈N/C⌉`. Physically: one saved 18 MiB boundary
    pays for two extra chunk programs. Its worst ratio is 1.000 under all 7 models on the same 1,926 + 17 sets. It
    gives up a little of the gain: mean t ratio 0.850 vs 0.834 for the robust guard.

### A11.1 Strategies and model

* `A8-full`: absolute chunks, all (C/b)² tiles, as A8 does now.
* `ABS` (baseline): Mamba-2 style. Causal tile skip at b = 64, chunk_size_limit on the last chunk, state terms on every
  row and column, Q − 1 carried boundaries.
* `ABS+skip`: absolute chunks plus segment predicates. Tile (I, J), I > J, is visited iff
  seg(last row of J) = seg(first row of I). Carry-in rows are kept only for the continued segment, carry-out columns
  only for the segment passed on. Boundaries that fall on a segment start pass no state.
* `SEG`: one program per segment chunk.
* `SGA b=bl/bs`: SEG for long segments, aligned grouping of short ones.
* `SGD`: "snapped" absolute chunks. A chunk never cuts a segment ≤ C that starts inside it; segment predicates as in
  `ABS+skip`. Not bitwise.

Constants: C = 128, H = 64, P = 64, G = 8, N_state = 128; per visited (i, j) entry 30720 MACs (fwd + bwd, all heads); per carried row/column 1572864 MACs; per carried boundary 9 x 2 MiB state passes; activations 53768 B/token (K3 + K6); seeds 40; brute-force mismatches 0; KAPPA = 0.5, slot inflation cap = 2.0. Time model [CONJECTURED]:

    t = 2·MACs/(989e12 · 0.5 · η(b)) + exps/3.9e12 + bytes/(3.35e12 · 0.8) + programs · t_prog / 132

with η(64) = 1 and η(16) = η(32) = 0.67 (mma.sync instead of 64-row wgmma). The overlap variant replaces the sum of the
first three terms by their max. Counts are validated against an O(C²) brute-force tile enumeration on 60 random length
sets × 3 b × 3 strategies: 0 mismatches [VERIFIED]. For a dense row, every strategy has ≤ the baseline's MACs, bytes
and programs (asserted).

### A11.2 Picks and gains per distribution (40 seeds; N = 1024, 4096, 32768; all 6 N are in the JSON)

| dist | N | f_short | mean len | #seg | robust pick (bitwise) | t / t_base | worst of 7 models | MACs | HBM bytes | programs | closed-form: pick, t | non-bitwise: pick, t |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 1024 | 0.00 | 1024 | 1 | SEG b=64 | 0.974 | 0.987 | 0.935 | 0.987 | 0.94 | ABS b=64 1.000 | SEG b=64 0.974 |
| dense | 4096 | 0.00 | 4096 | 1 | SEG b=64 | 0.994 | 0.997 | 0.984 | 0.997 | 0.98 | ABS b=64 1.000 | SEG b=64 0.994 |
| dense | 32768 | 0.00 | 32768 | 1 | SEG b=64 | 0.999 | 1.000 | 0.998 | 1.000 | 1.00 | ABS b=64 1.000 | SEG b=64 0.999 |
| long_few | 1024 | 0.00 | 512 | 2 | SEG b=64 | 0.976 | 0.997 | 0.940 | 0.984 | 1.00 | ABS b=64 1.000 | ABS+skip b=64 0.968 |
| long_few | 4096 | 0.00 | 2048 | 2 | SEG b=64 | 0.994 | 0.999 | 0.985 | 0.996 | 1.00 | ABS b=64 1.000 | ABS+skip b=64 0.992 |
| long_few | 32768 | 0.00 | 16384 | 2 | SEG b=64 | 0.999 | 1.000 | 0.998 | 1.000 | 1.00 | ABS b=64 1.000 | ABS+skip b=64 0.999 |
| uniform_1_2048 | 1024 | 0.00 | 512 | 2 | SEG b=64 | 0.975 | 0.994 | 0.938 | 0.986 | 0.97 | ABS b=64 1.000 | SEG b=64 0.971 |
| uniform_1_2048 | 4096 | 0.00 | 1024 | 4 | SEG b=64 | 0.974 | 1.000 | 0.971 | 0.971 | 1.01 | ABS b=64 0.989 | SEG b=64 0.974 |
| uniform_1_2048 | 32768 | 0.00 | 964 | 34 | SGA b=64/16 | 0.958 | 0.976 | 0.966 | 0.951 | 1.00 | SGA b=64/32 0.958 | SGA b=64/16 0.958 |
| lognormal_sft | 1024 | 0.03 | 341 | 3 | SEG b=64 | 0.974 | 0.997 | 0.938 | 0.981 | 1.00 | ABS b=64 1.000 | ABS+skip b=64 0.962 |
| lognormal_sft | 4096 | 0.01 | 585 | 7 | SEG b=64 | 0.950 | 1.000 | 0.951 | 0.945 | 1.00 | SGA b=64/32 0.951 | SEG b=64 0.950 |
| lognormal_sft | 32768 | 0.01 | 676 | 48 | SGA b=64/16 | 0.937 | 0.983 | 0.950 | 0.926 | 1.00 | SGA b=64/32 0.937 | SGA b=64/16 0.937 |
| lognormal_rl | 1024 | 0.00 | 1024 | 1 | SEG b=64 | 0.974 | 0.989 | 0.935 | 0.987 | 0.94 | ABS b=64 1.000 | SEG b=64 0.974 |
| lognormal_rl | 4096 | 0.00 | 1365 | 3 | SEG b=64 | 0.994 | 1.000 | 0.985 | 0.996 | 1.00 | ABS b=64 1.000 | ABS+skip b=64 0.991 |
| lognormal_rl | 32768 | 0.00 | 1820 | 18 | SEG b=64 | 0.979 | 0.991 | 0.983 | 0.975 | 1.00 | SGA b=64/16 0.979 | SEG b=64 0.979 |
| short_8_64 | 1024 | 1.00 | 35 | 29 | SGA b=16/16 | 0.290 | 0.345 | 0.197 | 0.264 | 0.69 | SGA b=64/16 0.290 | SGD b=16 0.292 |
| short_8_64 | 4096 | 1.00 | 35 | 116 | SGA b=16/16 | 0.276 | 0.319 | 0.195 | 0.247 | 0.69 | SGA b=64/16 0.276 | SGD b=16 0.280 |
| short_8_64 | 32768 | 1.00 | 36 | 908 | SGA b=16/16 | 0.273 | 0.313 | 0.197 | 0.243 | 0.68 | SGA b=64/16 0.273 | SGD b=16 0.277 |
| mixed_short_long | 1024 | 0.11 | 256 | 4 | SGA b=64/16 | 0.964 | 0.997 | 0.889 | 0.982 | 1.00 | ABS b=64 1.000 | ABS+skip b=64 0.962 |
| mixed_short_long | 4096 | 0.12 | 234 | 18 | SGA b=64/16 | 0.891 | 0.981 | 0.880 | 0.887 | 0.98 | SGA b=64/16 0.894 | SGA b=64/16 0.891 |
| mixed_short_long | 32768 | 0.11 | 252 | 130 | SGA b=64/16 | 0.886 | 0.941 | 0.884 | 0.877 | 0.98 | SGA b=64/16 0.886 | SGA b=64/16 0.886 |
| near_C_96_192 | 1024 | 0.34 | 128 | 8 | SEG b=16 | 0.696 | 0.921 | 0.516 | 0.661 | 1.00 | SGA b=64/32 0.716 | SEG b=16 0.696 |
| near_C_96_192 | 4096 | 0.27 | 141 | 29 | SEG b=16 | 0.721 | 0.839 | 0.536 | 0.686 | 1.03 | SGA b=64/32 0.729 | SEG b=16 0.721 |
| near_C_96_192 | 32768 | 0.26 | 144 | 228 | SGA b=64/16 | 0.711 | 0.772 | 0.703 | 0.676 | 1.03 | SGA b=64/32 0.721 | SGA b=64/16 0.711 |
| just_over_C_129_160 | 1024 | 0.02 | 128 | 8 | ABS b=64 | 1.000 | 1.000 | 1.000 | 1.000 | 1.00 | ABS b=64 1.000 | ABS+skip b=16 0.918 |
| just_over_C_129_160 | 4096 | 0.01 | 141 | 29 | SEG b=16 | 0.903 | 0.983 | 0.608 | 0.891 | 1.33 | ABS b=64 1.000 | SEG b=16 0.904 |
| just_over_C_129_160 | 32768 | 0.00 | 144 | 227 | SEG b=16 | 0.896 | 0.956 | 0.610 | 0.880 | 1.33 | ABS b=64 1.000 | SEG b=16 0.896 |

### A11.3 Where the work goes (N = 8192): issued `L∘(CBᵀ)` entries, tile utilisation (useful causal same-segment entries / issued), MACs, bytes, programs (ratios to `ABS b=64`)

| dist (N = 8192) | strategy | issued entries / token | tile util | MACs | HBM bytes | programs | t (sum, 2 us) | t (overlap) | worst of 7 |
|---|---|---|---|---|---|---|---|---|---|
| lognormal_sft | A8-full b=64 | 128 | 0.47 | 1.161 | 1.000 | 1.00 | 1.044 | 1.000 | 1.161 |
| lognormal_sft | ABS b=64 | 96 | 0.63 | 1.000 | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 |
| lognormal_sft | ABS+skip b=16 | 69 | 0.87 | 0.811 | 0.991 | 0.99 | 1.031 | 0.991 | 1.052 |
| lognormal_sft | ABS+skip b=64 | 96 | 0.63 | 0.968 | 0.994 | 0.99 | 0.988 | 0.994 | 0.997 |
| lognormal_sft | SEG b=16 | 71 | 0.88 | 0.795 | 0.923 | 1.01 | 0.977 | 0.926 | 1.043 |
| lognormal_sft | SEG b=64 | 99 | 0.63 | 0.953 | 0.925 | 1.01 | 0.937 | 0.928 | 0.988 |
| lognormal_sft | SGA b=64/16 | 98 | 0.63 | 0.949 | 0.925 | 1.01 | 0.937 | 0.928 | 0.988 |
| lognormal_sft | SGA b=16/16 | 71 | 0.88 | 0.795 | 0.923 | 1.01 | 0.977 | 0.926 | 1.043 |
| lognormal_sft | SGD b=16 | 69 | 0.87 | 0.812 | 0.990 | 0.99 | 1.031 | 0.990 | 1.052 |
| short_8_64 | A8-full b=64 | 128 | 0.15 | 1.161 | 1.000 | 1.00 | 1.044 | 1.000 | 1.161 |
| short_8_64 | ABS b=64 | 96 | 0.20 | 1.000 | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 |
| short_8_64 | ABS+skip b=16 | 39 | 0.50 | 0.314 | 0.907 | 0.98 | 0.802 | 0.910 | 0.938 |
| short_8_64 | ABS+skip b=64 | 96 | 0.21 | 0.727 | 0.930 | 0.98 | 0.890 | 0.932 | 0.958 |
| short_8_64 | SEG b=16 | 39 | 0.57 | 0.197 | 0.245 | 1.77 | 0.311 | 0.312 | 0.500 |
| short_8_64 | SEG b=64 | 114 | 0.19 | 0.572 | 0.245 | 1.77 | 0.393 | 0.312 | 0.607 |
| short_8_64 | SGA b=64/16 | 39 | 0.57 | 0.197 | 0.245 | 0.68 | 0.274 | 0.264 | 0.315 |
| short_8_64 | SGA b=16/16 | 39 | 0.57 | 0.197 | 0.245 | 0.68 | 0.274 | 0.264 | 0.315 |
| short_8_64 | SGD b=16 | 42 | 0.52 | 0.214 | 0.245 | 0.60 | 0.278 | 0.261 | 0.311 |
| mixed_short_long | A8-full b=64 | 128 | 0.45 | 1.161 | 1.000 | 1.00 | 1.044 | 1.000 | 1.161 |
| mixed_short_long | ABS b=64 | 96 | 0.60 | 1.000 | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 |
| mixed_short_long | ABS+skip b=16 | 67 | 0.86 | 0.782 | 0.985 | 0.99 | 1.013 | 0.985 | 1.036 |
| mixed_short_long | ABS+skip b=64 | 96 | 0.60 | 0.949 | 0.990 | 0.99 | 0.981 | 0.990 | 0.994 |
| mixed_short_long | SEG b=16 | 67 | 0.87 | 0.758 | 0.877 | 1.10 | 0.935 | 0.887 | 0.998 |
| mixed_short_long | SEG b=64 | 100 | 0.58 | 0.925 | 0.878 | 1.10 | 0.901 | 0.888 | 0.963 |
| mixed_short_long | SGA b=64/16 | 91 | 0.64 | 0.878 | 0.878 | 0.98 | 0.885 | 0.882 | 0.951 |
| mixed_short_long | SGA b=16/16 | 67 | 0.87 | 0.758 | 0.877 | 0.98 | 0.931 | 0.881 | 0.992 |
| mixed_short_long | SGD b=16 | 67 | 0.86 | 0.773 | 0.922 | 0.96 | 0.966 | 0.924 | 1.017 |
| near_C_96_192 | A8-full b=64 | 128 | 0.36 | 1.161 | 1.000 | 1.00 | 1.044 | 1.000 | 1.161 |
| near_C_96_192 | ABS b=64 | 96 | 0.48 | 1.000 | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 |
| near_C_96_192 | ABS+skip b=16 | 59 | 0.77 | 0.607 | 0.961 | 0.99 | 0.937 | 0.963 | 0.968 |
| near_C_96_192 | ABS+skip b=64 | 96 | 0.48 | 0.873 | 0.977 | 0.99 | 0.955 | 0.978 | 0.980 |
| near_C_96_192 | SEG b=16 | 67 | 0.83 | 0.536 | 0.669 | 1.03 | 0.711 | 0.685 | 0.813 |
| near_C_96_192 | SEG b=64 | 105 | 0.54 | 0.752 | 0.674 | 1.03 | 0.716 | 0.690 | 0.818 |
| near_C_96_192 | SGA b=64/16 | 94 | 0.60 | 0.700 | 0.674 | 1.03 | 0.712 | 0.690 | 0.816 |
| near_C_96_192 | SGA b=16/16 | 67 | 0.83 | 0.536 | 0.669 | 1.03 | 0.711 | 0.685 | 0.813 |
| near_C_96_192 | SGD b=16 | 64 | 0.80 | 0.587 | 0.827 | 0.95 | 0.836 | 0.832 | 0.896 |
| just_over_C_129_160 | A8-full b=64 | 128 | 0.36 | 1.161 | 1.000 | 1.00 | 1.044 | 1.000 | 1.161 |
| just_over_C_129_160 | ABS b=64 | 96 | 0.48 | 1.000 | 1.000 | 1.00 | 1.000 | 1.000 | 1.000 |
| just_over_C_129_160 | ABS+skip b=16 | 59 | 0.77 | 0.608 | 0.962 | 0.99 | 0.941 | 0.963 | 0.967 |
| just_over_C_129_160 | ABS+skip b=64 | 96 | 0.48 | 0.877 | 0.977 | 0.99 | 0.957 | 0.978 | 0.980 |
| just_over_C_129_160 | SEG b=16 | 67 | 0.87 | 0.610 | 0.892 | 1.34 | 0.906 | 0.912 | 0.963 |
| just_over_C_129_160 | SEG b=64 | 114 | 0.51 | 0.919 | 0.906 | 1.34 | 0.931 | 0.925 | 0.974 |
| just_over_C_129_160 | SGA b=64/16 | 114 | 0.51 | 0.919 | 0.906 | 1.34 | 0.931 | 0.925 | 0.974 |
| just_over_C_129_160 | SGA b=16/16 | 67 | 0.87 | 0.610 | 0.892 | 1.34 | 0.906 | 0.912 | 0.963 |
| just_over_C_129_160 | SGD b=16 | 59 | 0.77 | 0.608 | 0.962 | 0.99 | 0.941 | 0.963 | 0.967 |

### A11.4 Tile utilisation vs segment length (own slot vs dense packing) and chunk programs per 1k tokens [PROVED]

| segment len | own slot b=16 | b=32 | b=64 | dense packing (ABS+skip) b=16 | b=64 | chunk programs / 1k tok, SGA b=16 | ABS |
|---|---|---|---|---|---|---|---|
| 1 | 0.004 | 0.001 | 0.000 | 0.062 | 0.016 | 128 | 8 |
| 4 | 0.039 | 0.010 | 0.002 | 0.156 | 0.039 | 32 | 8 |
| 8 | 0.141 | 0.035 | 0.009 | 0.281 | 0.070 | 16 | 8 |
| 12 | 0.305 | 0.076 | 0.019 | 0.250 | 0.074 | 11 | 8 |
| 16 | 0.531 | 0.133 | 0.033 | 0.531 | 0.133 | 8 | 8 |
| 24 | 0.391 | 0.293 | 0.073 | 0.467 | 0.138 | 11 | 8 |
| 32 | 0.688 | 0.516 | 0.129 | 0.688 | 0.258 | 8 | 8 |
| 48 | 0.766 | 0.383 | 0.287 | 0.745 | 0.255 | 11 | 8 |
| 64 | 0.812 | 0.677 | 0.508 | 0.812 | 0.508 | 8 | 8 |
| 96 | 0.866 | 0.758 | 0.379 | 0.835 | 0.442 | 11 | 8 |
| 128 | 0.896 | 0.806 | 0.672 | 0.896 | 0.672 | 8 | 8 |

### A11.5 Guard worst case over all Monte Carlo batches (ratio to baseline; ≤ 1 = no regression)

| hardware model | robust (bitwise) | closed-form (bitwise) | argmin at default model | robust (non-bitwise) |
|---|---|---|---|---|
| t_prog=0.5us, t_sum | 1.000 | 1.000 | 0.999 | 0.999 |
| t_prog=0.5us, t_ovl | 1.000 | 1.000 | 1.000 | 1.000 |
| t_prog=2us, t_sum | 1.000 | 1.000 | 0.999 | 0.999 |
| t_prog=2us, t_ovl | 1.000 | 1.000 | 1.000 | 1.000 |
| t_prog=8us, t_sum | 1.000 | 1.000 | 1.000 | 0.999 |
| t_prog=8us, t_ovl | 1.000 | 1.000 | 1.023 | 0.999 |
| compute_only(macs) | 1.000 | 1.000 | 0.998 | 0.998 |

Adversarial sets (worst ratio over the 7 models):

| length set | N_tot | #seg | robust bitwise: pick, worst | closed-form: pick, worst | argmin@default: pick, worst | robust non-bitwise: pick, worst | SGA 64/16 worst | SEG 64 worst |
|---|---|---|---|---|---|---|---|---|
| all_129 | 32766 | 254 | ABS b=64 1.000 | ABS b=64 1.000 | SEG b=16 1.038 | ABS+skip b=16 0.962 | 1.054 | 1.054 |
| 129_then_1 | 16510 | 254 | ABS b=64 1.000 | ABS b=64 1.000 | SEG b=16 1.111 | ABS+skip b=16 0.959 | 1.125 | 1.175 |
| alt_1_127 | 16384 | 256 | SEG b=16 0.410 | SGA b=64/32 0.444 | SEG b=16 0.410 | ABS+skip b=16 0.363 | 0.410 | 0.645 |
| all_1 | 32768 | 32768 | ABS b=64 1.000 | ABS b=64 1.000 | SGA b=16/16 1.725 | ABS+skip b=16 0.283 | 1.725 | 20.645 |
| all_8 | 32768 | 4096 | SGA b=16/16 0.360 | SGA b=64/16 0.360 | SGA b=16/16 0.360 | ABS+skip b=16 0.283 | 0.360 | 2.581 |
| all_17 | 32759 | 1927 | SGA b=16/16 0.352 | SGA b=64/16 0.352 | SGA b=16/16 0.352 | SGD b=16 0.289 | 0.352 | 1.214 |
| all_65 | 32760 | 504 | SEG b=16 0.381 | SGA b=64/32 0.476 | SEG b=16 0.381 | SEG b=16 0.381 | 0.381 | 0.953 |
| all_128 | 32768 | 256 | SEG b=16 0.363 | SGA b=64/32 0.403 | SEG b=64 0.484 | SEG b=16 0.363 | 0.363 | 0.484 |
| 65_64 | 32508 | 504 | SEG b=16 0.366 | SGA b=64/32 0.404 | SEG b=16 0.366 | SEG b=16 0.366 | 0.366 | 0.640 |
| one_long_plus_768x1 | 32768 | 769 | ABS b=64 1.000 | ABS b=64 1.000 | SGA b=64/16 1.012 | ABS+skip b=64 0.983 | 1.012 | 1.458 |
| geom_mean_32 | 32768 | 1010 | SGA b=16/16 0.371 | SGA b=64/16 0.372 | SGA b=16/16 0.371 | SGD b=16 0.369 | 0.372 | 0.849 |
| all_2 | 32768 | 16384 | SGA b=16/16 0.865 | ABS b=64 1.000 | SGA b=16/16 0.865 | ABS+skip b=16 0.283 | 0.865 | 10.323 |
| all_4 | 32768 | 8192 | SGA b=16/16 0.515 | ABS b=64 1.000 | SGA b=16/16 0.515 | ABS+skip b=16 0.283 | 0.515 | 5.161 |
| all_130 | 32760 | 252 | ABS b=64 1.000 | ABS b=64 1.000 | SEG b=16 1.032 | ABS+skip b=16 0.957 | 1.047 | 1.047 |
| N1024_two_halves | 1024 | 2 | SEG b=64 0.884 | SGA b=64/16 0.884 | SEG b=64 0.884 | SEG b=64 0.884 | 0.884 | 0.884 |
| N1024_1000_24 | 1024 | 2 | SEG b=64 0.989 | ABS b=64 1.000 | SGA b=64/16 0.989 | ABS+skip b=64 0.987 | 0.989 | 0.989 |
| N1024_8x128 | 1024 | 8 | SEG b=16 0.365 | SGA b=64/32 0.403 | SEG b=64 0.484 | SEG b=16 0.365 | 0.365 | 0.484 |

### A11.6 Baseline time breakdown (dense row, default model) [CONJECTURED]

| N (1 packed row) | MMA us | SFU us | HBM us | program overhead us | sum us | HBM share |
|---|---|---|---|---|---|---|
| 1024 | 25.2 | 3.2 | 77.8 | 3.9 | 110.1 | 0.71 |
| 2048 | 50.5 | 6.5 | 162.6 | 7.8 | 227.3 | 0.72 |
| 4096 | 101.0 | 12.9 | 332.2 | 15.5 | 461.6 | 0.72 |
| 8192 | 201.9 | 25.8 | 671.5 | 31.0 | 930.2 | 0.72 |
| 16384 | 403.9 | 51.6 | 1349.9 | 62.1 | 1867.5 | 0.72 |
| 32768 | 807.7 | 103.2 | 2706.9 | 124.1 | 3742.0 | 0.72 |

### A11.7 Where each option loses

* **`ABS+skip`** (C² → Σ len² only) keeps one state pass per cut boundary, and a ≤ C segment is cut with probability
  about len/C. It also keeps the carry rows of every cut segment. HBM stays at 0.91–0.99, and with b = 16 it is slower
  than the baseline under the no-overlap model for long-segment mixes (lognormal SFT 1.031, mixed 1.013), because the
  η(16) penalty exceeds the tile saving.
* **`SEG`**: one program per short segment. For 8–64-token documents that is 1.77× the program instances, and with
  b = 64 it issues 114 entries/token vs 96 for the baseline (64-row tiles for 36-token documents). Pathological for
  1–4-token documents (`all_1`: 20.6×). Tails of long segments (len = kC + small) cost a whole program each:
  `all_129` 1.054 and `129_then_1` 1.175, worst over the 7 models.
* **`SGA`**:
  * Slot padding for tiny documents: len ≤ 4 gives utilisation ≤ 0.04 with 16-row slots (`all_1`: 1.725 at t_prog = 8 µs, overlap model).
    The guard falls back to the baseline, or `SGD`/`ABS+skip` when bitwise is not required (`all_1`: 0.283).
  * Long segments with short tails: `all_129`, `all_130`, `just_over_C` at N = 1024. Robust guard → baseline.
  * b = 16 group programs run at the assumed η = 0.67.
* **`SGD` / `ABS+skip` b=16** are the best non-bitwise choices for 1–8-token documents (0.283), because dense packing
  shares diagonal tiles. They lose bitwise parity, and `SGD` keeps state passes for cut long segments.
* **What the baseline does better:** nothing in this model, except that it needs no host plan. Programs only exceed the
  baseline for SEG-type schedules on short or tail-heavy mixes, and the guard covers that.

---------------------------------------------------------------------------------------------------------------------

## A9: fused K = 4 conv + chunk scan (Mamba-2 block)

### A9.0 Summary

* **Variants.**
  * V0, unfused: the conv kernel writes u (bf16); u is retained; K6 writes ū (bf16); the A3 conv-bwd kernel follows.
  * V1: K1f/K3f/K4f/K6f read xBC plus K − 1 halo rows and recompute u in SRAM on grid (q, g), heads looped. u is
    never written. K6f still writes ū and the A3 conv-bwd kernel K7 runs.
  * V15: V1 plus the conv adjoint of the B and C columns inside K6f.
  * V2: the whole conv adjoint inside K6f. K6f emits x̄BC, w̄/c̄b partials and K − 1 halo cotangent rows (binary32) to
    a buffer, which K8 adds deterministically.
  * V2b8: V2 with 8-column J tiles.
* **SRAM [PROVED, buffer lists in A9.2].** All forward kernels fit: K1f 83.5/91.5, K3f 167.5/179.5, K4f 74.5/78.5 KiB
  (bf16x1/bf16x2). K1f and K4f must be re-gridded (q, h) → (q, g): on (q, h) each head recomputes the B or C conv, which
  is 8× redundant. K3f keeps u_C resident (32 KiB), because A8's K3 reloads C slices per head. The K3f peak
  (heads phase) assumes the raw-staging buffers of the G phase are dead.
  K6f, the critical one:
  * V1: 180.4 / 188.4 KiB. Fits; raw staging aliased into dead J-tile buffers (187.5 / 195.5 without aliasing).
  * V15: 184.4 / **192.4** KiB. Fits in bf16x1 only.
  * V2 at BNB = 16: **200.4 / 208.4 KiB, does not fit.** The persistent w̄ accumulators (10 KiB), c̄b (2.5 KiB) and
    halo carries (7.5 KiB) for the 640 x and B columns of the J loop are 20 KiB on top of A8's 178/186 KiB K6.
  * V2b8: 178.4 / 184.4 KiB. Fits, with two J tiles paired so that `N_J B_J` keeps K = 16. Its MMA efficiency
    (wgmma m64n8) is assumed (0.7), not known.
  * `impl/a8_tiled_semisep_scan.sram_plan` is reproduced exactly by the V0 lists (K1 55296, K3 169984, K4 165888,
    K6 190464 B).
  * Peaks here are per liveness phase. A8's `sram_plan` sums every buffer of a kernel across phases (K3: 166 KiB
    vs a phase peak of 150 KiB), so the V0 column is not larger than A8's numbers.
* **Retained bytes [PROVED]: −29.9 % with Hb retained, −49.7 % without.** Binary32 Hb is 16 KiB/token, larger than u at
  12 KiB/token. So the "> 30 % of the block's retained bytes" claim **fails narrowly (29.9 %)** with A8's default
  `retain_states=True`. It holds without retained states (49.7 %), or if Hb were stored in bf16
  (12288 / 32900 = 37.3 %). V2 also removes the ū transient of the backward: 96 → 9 MiB at T = 1024, batch 8.
* **HBM traffic [PROVED]:** V1 −8.4 % (forward −20.1 %, backward +0.2 %: halo rows), V15 −12.5 %, V2 −20.7 %.
  With ū in binary32, V2 saves −27.1 %.
* **Extra MACs, i.e. how many times the conv runs [PROVED].** Evaluations per xBC element: V0 2.02 (forward + v
  recompute in conv-bwd, 3/128 lookahead). Fused 4.02:
  * K1f 0.83 (x, B columns), K3f 1, K4f 0.17 (C), K6f 1, adjoint recompute 1.02
  * 4.86 if Hb is not retained (+0.83 for the K1f recompute)

  Extra conv FMAs (K taps + SiLU) are +1.36 % of the block's multiply-adds in bf16x1 (+0.73 % in bf16x2), +1.93 %
  without retained Hb. Extra MUFU ops are +24.6k per token (2 per SiLU: ex2 + rcp). Fused always has more MACs, so
  "zero MAC regression" is only reachable by not fusing; the guard does that at T = 1024.
* **Time [CONJECTURED, roofline].**
  * Every kernel is HBM-bound in this model (A9.5 kernel table).
  * Overlap model: V1 1.07–1.09, V15 1.11–1.14, V2 1.19–1.26.
  * No overlap (the conv FMA/MUFU work adds to HBM time): **V1 loses (0.955–0.983)**, V15 is neutral (0.978–1.008),
    V2 +2.4–6.9 %, V2b8 0.95–1.01.
  * Break-even HBM bandwidth (no overlap, H100 MUFU/FMA rates): V1 2.47 TB/s, V15 3.68, V2 6.10. On a 3.35 TB/s part,
    V1 is a memory-capacity play, not a speed play.
  * Fusion improves as state traffic shrinks (bf16 states, C = 256, L2-resident states: V2 up to 1.64 overlap /
    1.11 no-overlap).
* **CPU [MEASURED]:**
  * Conv recompute is 1.3–2.1 ns per element on 1 core (binary32, custom vectorised exp; 1e−7 vs the A3 fp64
    reference). The conv adjoint is 2.4–3.3 ns per element.
  * The V1/V2 extra conv per (q, g) program is 281 µs vs 3802 µs of scan GEMM work (numpy + OpenBLAS), i.e. 7.4 %.
    Across 3 runs this ranged from 5.6 % to 10.2 %: the machine is shared, and kernel times spread up to 1.6× between
    runs for the main kernels (3.3× for the smallest, the 128-channel adjoint). Each kernel is reported as its minimum over the 3 runs.
  * Recomputing the 768-channel conv costs 0.13 of one K3 program (BLAS) and 0.07 (C++ naive GEMM).
* **Guard (zero MAC regression at N = 1024):** fuse iff the unfused retained u (`batch·T·W·2` B) exceeds the activation
  budget (default 1 GiB: T ≥ 16384 at batch 8). Use V15 under bf16x1 and V1 under bf16x2 (V15 is 0.4 KiB over there).
  Use V2b8 only once a measured BN = 8 K6 shows ≥ 0.7 of the BN = 16 MMA rate. The GPU-roofline extension (also fuse
  if ≥ 1.03 faster in both time models) adds nothing at H100 constants, because no fitting variant clears 1.03 without
  overlap. A measured speedup on the target should replace the roofline here.

### A9.1 SRAM per program (KiB; aliased peak, no-alias in parentheses; bf16x1 / bf16x2 = 1 / 2 slices of binary32 operands)

| kernel (KiB) | V0 x1 | V0 x2 | V1 x1 | V1 x2 | V15 x1 | V15 x2 | V2 x1 | V2 x2 | V2b8 x1 BNB=8 | V2b8 x2 BNB=8 |
|---|---|---|---|---|---|---|---|---|---|---|
| K1 | 46.0 | 54.0 | 83.5 | 91.5 | 83.5 | 91.5 | 83.5 | 91.5 | 83.5 | 91.5 |
| K3 | 138.0 | 150.0 | 167.5 | 179.5 | 167.5 | 179.5 | 167.5 | 179.5 | 167.5 | 179.5 |
| K4 | 50.0 | 54.0 | 74.5 | 78.5 | 74.5 | 78.5 | 74.5 | 78.5 | 74.5 | 78.5 |
| K4 (A8 plan) | 162.0 | 162.0 | - | - | - | - | - | - | - | - |
| K6 | 178.0 | 186.0 | 180.4 (187.5) | 188.4 (195.5) | 184.4 (191.5) | 192.4 (199.5) **>192** | 200.4 (207.5) **>192** | 208.4 (215.5) **>192** | 178.4 (182.5) | 184.4 (188.5) |
| conv-bwd | 151.0 | 151.0 | 151.0 | 151.0 | 151.0 | 151.0 | - | - | - | - |

### A9.2 Buffer lists of the critical programs

K6f, V2, bf16x1, BNB = 16 (does not fit: J-loop phase 200.4 KiB aliased; `alias:` buffers are placed in J-tile buffers
that are dead at that point):

| phase | buffer | KiB |
|---|---|---|
| prologue | C resident (bf16) | 32.00 |
| prologue | Cbar acc | 64.00 |
| prologue | abar acc | 4.00 |
| prologue | raw C rows | 8.75 |
| prologue | w C | 1.25 |
| prologue | seg | 0.51 |
| prologue | vectors | 2.00 |
| prologue | **phase total** | **112.51** |
| J,h loop | C resident (bf16) | 32.00 |
| J,h loop | G_J = C B_J^T | 8.00 |
| J,h loop | B_J (bf16) | 4.00 |
| J,h loop | Bbar_J acc | 8.00 |
| J,h loop | Cbar acc | 64.00 |
| J,h loop | abar acc | 4.00 |
| J,h loop | x_J (bf16) | 2.00 |
| J,h loop | Ybar (bf16, 1 head) | 16.00 |
| J,h loop | Z_J | 8.00 |
| J,h loop | M/W_J + slices | 12.00 |
| J,h loop | L_J | 8.00 |
| J,h loop | Xbar_J acc | 4.00 |
| J,h loop | Lin/Hb slice | 4.00 |
| J,h loop | x_J Lin^T slice | 2.00 |
| J,h loop | vectors | 2.00 |
| J,h loop | alias:raw B rows | 4.75 |
| J,h loop | alias:raw x rows | 2.38 |
| J,h loop | w x,B | 1.88 |
| J,h loop | seg | 0.51 |
| J,h loop | wbar acc (J-loop cols) | 10.00 |
| J,h loop | cbbar acc | 2.50 |
| J,h loop | halo carry | 7.50 |
| J,h loop | **phase total** | **207.51** |
| epilogue (C cols adjoint) | Cbar acc -> vbar_C | 64.00 |
| epilogue (C cols adjoint) | raw C rows | 8.75 |
| epilogue (C cols adjoint) | w C | 1.25 |
| epilogue (C cols adjoint) | wbar_C, cbbar_C | 2.50 |
| epilogue (C cols adjoint) | seg | 0.51 |
| epilogue (C cols adjoint) | vectors | 2.00 |
| epilogue (C cols adjoint) | **phase total** | **79.01** |

K3f, bf16x2 (G phase / heads phase). The D-skip term `Y_J += D_h u_x,J` uses the binary32 u_x in registers:

| phase | buffer | KiB |
|---|---|---|
| G | G acc | 64.00 |
| G | uC resident (bf16) | 32.00 |
| G | raw C cols | 8.19 |
| G | raw B cols | 8.19 |
| G | uB slice (bf16) | 8.00 |
| G | w B,C | 0.62 |
| G | seg | 0.51 |
| G | vectors | 2.00 |
| G | **phase total** | **123.51** |
| heads | G acc | 64.00 |
| heads | uC resident (bf16) | 32.00 |
| heads | Hb slices | 8.00 |
| heads | LoGoD tile | 16.00 |
| heads | LoGoD slices | 16.00 |
| heads | raw x rows | 4.38 |
| heads | x_J (bf16) | 4.00 |
| heads | Y acc | 32.00 |
| heads | w x | 0.62 |
| heads | seg | 0.51 |
| heads | vectors | 2.00 |
| heads | **phase total** | **179.51** |

K6f, V1, bf16x2 (fits at 188.4 KiB aliased):

| phase | buffer | KiB |
|---|---|---|
| prologue | C resident (bf16) | 32.00 |
| prologue | Cbar acc | 64.00 |
| prologue | abar acc | 4.00 |
| prologue | raw C rows | 8.75 |
| prologue | w C | 1.25 |
| prologue | seg | 0.51 |
| prologue | vectors | 2.00 |
| prologue | **phase total** | **112.51** |
| J,h loop | C resident (bf16) | 32.00 |
| J,h loop | G_J = C B_J^T | 8.00 |
| J,h loop | B_J (bf16) | 4.00 |
| J,h loop | Bbar_J acc | 8.00 |
| J,h loop | Cbar acc | 64.00 |
| J,h loop | abar acc | 4.00 |
| J,h loop | x_J (bf16) | 2.00 |
| J,h loop | Ybar (bf16, 1 head) | 16.00 |
| J,h loop | Z_J | 8.00 |
| J,h loop | M/W_J + slices | 16.00 |
| J,h loop | L_J | 8.00 |
| J,h loop | Xbar_J acc | 4.00 |
| J,h loop | Lin/Hb slice | 8.00 |
| J,h loop | x_J Lin^T slice | 2.00 |
| J,h loop | vectors | 2.00 |
| J,h loop | alias:raw B rows | 4.75 |
| J,h loop | alias:raw x rows | 2.38 |
| J,h loop | w x,B | 1.88 |
| J,h loop | seg | 0.51 |
| J,h loop | **phase total** | **195.51** |

Loop-nest notes (1:1 with a tile language):
* Every fused program loads `rows + K − 1` xBC rows with their segment ids. The conv runs on load, in row slices of BK
  (K1f, K4f) or column slices of BK (K3f, the G-phase B and C slices). The tap mask `[seg_t = seg_{t−k}]` is a
  per-row select; there is no data-dependent branch.
* The operand is rounded to (1,8,7) once. Rounding u immediately reproduces V0's operands bitwise. Keeping binary32 u
  for the non-MMA uses (D·x, ⟨B, X Lin^T⟩ in ā, ⟨X̄, x⟩ in Δ̄, D̄) is more accurate but not bitwise vs V0.
* K6f V2:
  * x columns: v̄_x = (Δ X̄_J + D Ȳ_J) ∘ silu'(v_x) at the end of each (J, h) step. v_x is recomputed from the raw tile,
    reloaded from L2 into a dead buffer.
  * B columns: v̄_B at the end of each J tile.
  * C columns: in the epilogue, in place in the C̄ accumulator.
  * Contributions of tile J to the K − 1 rows before it go to the carry, or for J = 0 to the HBM halo buffer, which
    K8 adds to chunk q − 1's last rows. Binary32 partials are added once, then rounded to bf16.

### A9.3 Retained bytes and backward transient (batch 8; xBC, dt, seg, [Hb], [u])

| T | Hb retained | V0 retained MiB | fused retained MiB | reduction | bwd transient V0/V1 MiB (ubar) | V15 | V2 |
|---|---|---|---|---|---|---|---|
| 1024 | yes | 321 | 225 | 0.299 | 96 | 67 | 9 |
| 1024 | no | 193 | 97 | 0.497 | 96 | 67 | 9 |
| 2048 | yes | 642 | 450 | 0.299 | 192 | 134 | 18 |
| 2048 | no | 386 | 194 | 0.497 | 192 | 134 | 18 |
| 4096 | yes | 1284 | 900 | 0.299 | 384 | 268 | 36 |
| 4096 | no | 772 | 388 | 0.497 | 384 | 268 | 36 |
| 8192 | yes | 2568 | 1800 | 0.299 | 768 | 536 | 72 |
| 8192 | no | 1544 | 776 | 0.497 | 768 | 536 | 72 |
| 16384 | yes | 5136 | 3600 | 0.299 | 1536 | 1072 | 144 |
| 16384 | no | 3088 | 1552 | 0.497 | 1536 | 1072 | 144 |
| 32768 | yes | 10273 | 7201 | 0.299 | 3072 | 2144 | 288 |
| 32768 | no | 6177 | 3105 | 0.497 | 3072 | 2144 | 288 |

### A9.4 HBM traffic, forward + backward (batch 8, Hb retained, ū bf16; halo rows counted as HBM reads, conv weights L2-resident)

| T | V0 GiB | V1 GiB (saving) | V15 | V2 | V1 fwd/bwd saving | V15 | V2 |
|---|---|---|---|---|---|---|---|
| 1024 | 2.19 | 2.00 (0.084) | 1.91 (0.125) | 1.73 (0.207) | 0.201 / -0.002 | 0.201 / 0.069 | 0.201 / 0.212 |
| 2048 | 4.37 | 4.01 (0.084) | 3.83 (0.125) | 3.47 (0.207) | 0.201 / -0.002 | 0.201 / 0.069 | 0.201 / 0.212 |
| 4096 | 8.74 | 8.01 (0.084) | 7.65 (0.125) | 6.93 (0.207) | 0.201 / -0.002 | 0.201 / 0.069 | 0.201 / 0.213 |
| 8192 | 17.49 | 16.02 (0.084) | 15.30 (0.125) | 13.86 (0.207) | 0.201 / -0.002 | 0.201 / 0.069 | 0.201 / 0.213 |
| 16384 | 34.97 | 32.04 (0.084) | 30.60 (0.125) | 27.72 (0.207) | 0.201 / -0.002 | 0.201 / 0.069 | 0.201 / 0.213 |
| 32768 | 69.94 | 64.08 (0.084) | 61.20 (0.125) | 55.43 (0.207) | 0.201 / -0.002 | 0.201 / 0.069 | 0.201 / 0.213 |

| T | Hb retained | ubar bytes | V1 saving | V15 saving | V2 saving |
|---|---|---|---|---|---|
| 4096 | yes | 2 | 0.084 | 0.125 | 0.207 |
| 4096 | yes | 4 | 0.077 | 0.142 | 0.271 |
| 4096 | no | 2 | 0.069 | 0.103 | 0.171 |
| 4096 | no | 4 | 0.064 | 0.118 | 0.227 |

### A9.5 Per-kernel roofline (one sequence, T = 4096, bf16x1, Hb retained) [CONJECTURED]

| variant | kernel | HBM MiB | MMA us | SFU us | FMA us | HBM us |
|---|---|---|---|---|---|---|
| V0 | fwd:CONV_F | 97.1 | 0.0 | 12.9 | 12.0 | 38.0 |
| V0 | fwd:K1 | 104.5 | 8.7 | 0.0 | 0.0 | 40.9 |
| V0 | fwd:K2 | 128.0 | 0.0 | 0.0 | 0.0 | 50.1 |
| V0 | fwd:K3 | 144.5 | 19.5 | 8.6 | 0.0 | 56.5 |
| V0 | bwd:K4 | 104.5 | 8.7 | 0.0 | 0.0 | 40.9 |
| V0 | bwd:K5 | 128.0 | 0.0 | 0.0 | 0.0 | 50.1 |
| V0 | bwd:K6 | 257.5 | 80.3 | 8.6 | 0.0 | 100.8 |
| V0 | bwd:CONV_B | 151.1 | 0.0 | 13.2 | 25.7 | 59.1 |
| V0 | bwd:W_RED (wbar, cbbar) | 3.9 | 0.0 | 0.0 | 0.0 | 1.5 |
| V2 | fwd:K1f | 105.5 | 8.7 | 10.8 | 10.0 | 41.3 |
| V2 | fwd:K2 | 128.0 | 0.0 | 0.0 | 0.0 | 50.1 |
| V2 | fwd:K3f | 145.6 | 19.5 | 21.5 | 12.0 | 57.0 |
| V2 | bwd:K4f | 104.7 | 8.7 | 2.2 | 2.0 | 41.0 |
| V2 | bwd:K5 | 128.0 | 0.0 | 0.0 | 0.0 | 50.1 |
| V2 | bwd:K6f | 265.8 | 80.3 | 34.7 | 37.7 | 104.0 |
| V2 | bwd:K8 halo finalize | 5.6 | 0.0 | 0.0 | 0.0 | 2.2 |
| V2 | bwd:W_RED (wbar, cbbar) | 3.9 | 0.0 | 0.0 | 0.0 | 1.5 |

### A9.6 Conv work and extra MACs [PROVED counts]

| T | Hb retained | variant | conv evaluations / element | conv FMAs (1e9) | scan MACs bf16x1 (1e9) | extra % of block (bf16x1) | extra % (bf16x2) |
|---|---|---|---|---|---|---|---|
| 1024 | yes | V0 | 2.023 | 1.26 | 58.0 | 0.00 | 0.00 |
| 1024 | yes | V1 | 4.023 | 2.07 | 58.0 | 1.36 | 0.73 |
| 1024 | yes | V15 | 4.023 | 2.07 | 58.0 | 1.36 | 0.73 |
| 1024 | yes | V2 | 4.023 | 2.07 | 58.0 | 1.36 | 0.73 |
| 1024 | no | V0 | 2.023 | 1.26 | 58.0 | 0.00 | 0.00 |
| 1024 | no | V1 | 4.857 | 2.40 | 58.0 | 1.93 | 1.03 |
| 1024 | no | V15 | 4.857 | 2.40 | 58.0 | 1.93 | 1.03 |
| 1024 | no | V2 | 4.857 | 2.40 | 58.0 | 1.93 | 1.03 |
| 32768 | yes | V0 | 2.023 | 40.42 | 1855.4 | 0.00 | 0.00 |
| 32768 | yes | V1 | 4.023 | 66.19 | 1855.4 | 1.36 | 0.73 |
| 32768 | yes | V15 | 4.023 | 66.19 | 1855.4 | 1.36 | 0.73 |
| 32768 | yes | V2 | 4.023 | 66.19 | 1855.4 | 1.36 | 0.73 |
| 32768 | no | V0 | 2.023 | 40.42 | 1855.4 | 0.00 | 0.00 |
| 32768 | no | V1 | 4.857 | 76.92 | 1855.4 | 1.93 | 1.03 |
| 32768 | no | V15 | 4.857 | 76.92 | 1855.4 | 1.93 | 1.03 |
| 32768 | no | V2 | 4.857 | 76.92 | 1855.4 | 1.93 | 1.03 |

### A9.7 Time model, sensitivity and break-even [CONJECTURED]

Speedups vs V0 at T = 4096 (T-independent at this shape): overlap / no-overlap.

| Hb retained | engine | V1 overlap / no-overlap | V15 | V2 (does not fit) | V2b8 |
|---|---|---|---|---|---|
| yes | bf16x1 | 1.091 / 0.980 | 1.143 / 1.008 | 1.262 / 1.069 | 1.224 / 1.010 |
| yes | bf16x2 | 1.083 / 0.983 | 1.130 / 1.007 | 1.239 / 1.059 | 1.065 / 0.970 |
| no | bf16x1 | 1.074 / 0.955 | 1.115 / 0.978 | 1.206 / 1.028 | 1.177 / 0.981 |
| no | bf16x2 | 1.068 / 0.961 | 1.107 / 0.981 | 1.193 / 1.024 | 1.054 / 0.950 |

| state-traffic scale | Hb retained | V1 | V15 | V2 | V2b8 |
|---|---|---|---|---|---|
| 1.0 | yes | 1.091 / 0.980 | 1.143 / 1.008 | 1.262 / 1.069 | 1.224 / 1.010 |
| 1.0 | no | 1.074 / 0.955 | 1.115 / 0.978 | 1.206 / 1.028 | 1.177 / 0.981 |
| 0.5 | yes | 1.127 / 0.975 | 1.205 / 1.009 | 1.399 / 1.085 | 1.221 / 1.013 |
| 0.5 | no | 1.106 / 0.945 | 1.170 / 0.973 | 1.324 / 1.035 | 1.183 / 0.976 |
| 0.25 | yes | 1.149 / 0.973 | 1.244 / 1.011 | 1.490 / 1.096 | 1.263 / 1.014 |
| 0.25 | no | 1.129 / 0.937 | 1.210 / 0.969 | 1.413 / 1.040 | 1.227 / 0.972 |
| 0.0 | yes | 1.181 / 0.969 | 1.301 / 1.012 | 1.635 / 1.111 | 1.327 / 1.016 |
| 0.0 | no | 1.166 / 0.927 | 1.275 / 0.964 | 1.570 / 1.048 | 1.298 / 0.968 |

| variant | Hb retained | HBM bytes saved / token | extra MUFU ops / token | extra FMAs / token | break-even HBM TB/s (no overlap) |
|---|---|---|---|---|---|
| V1 | yes | 24004 | 24576 | 98304 | 2.47 |
| V15 | yes | 35812 | 24576 | 98304 | 3.68 |
| V2 | yes | 59432 | 24576 | 98304 | 6.10 |
| V1 | no | 23764 | 34816 | 139264 | 1.72 |
| V15 | no | 35572 | 34816 | 139264 | 2.58 |
| V2 | no | 59192 | 34816 | 139264 | 4.29 |

### A9.8 Guard decisions

| T | Hb retained | engine | MAC-strict guard | GPU-roofline guard (>= 1.03 in both models) | same, BNB = 8 allowed |
|---|---|---|---|---|---|
| 1024 | yes | bf16x1 | V0 | V0 | V0 |
| 1024 | yes | bf16x2 | V0 | V0 | V0 |
| 1024 | no | bf16x1 | V0 | V0 | V0 |
| 1024 | no | bf16x2 | V0 | V0 | V0 |
| 8192 | yes | bf16x1 | V0 | V0 | V0 |
| 8192 | yes | bf16x2 | V0 | V0 | V0 |
| 8192 | no | bf16x1 | V0 | V0 | V0 |
| 8192 | no | bf16x2 | V0 | V0 | V0 |
| 16384 | yes | bf16x1 | V15 | V15 | V2b8 |
| 16384 | yes | bf16x2 | V1 | V1 | V1 |
| 16384 | no | bf16x1 | V15 | V15 | V2b8 |
| 16384 | no | bf16x2 | V1 | V1 | V1 |
| 32768 | yes | bf16x1 | V15 | V15 | V2b8 |
| 32768 | yes | bf16x2 | V1 | V1 | V1 |
| 32768 | no | bf16x1 | V15 | V15 | V2b8 |
| 32768 | no | bf16x2 | V1 | V1 | V1 |

### A9.9 CPU measurement (1 thread, Xeon 8488C) [MEASURED]

| kernel (one chunk program, C = 128) | us (min over 3 runs x 25 rounds) | ns / element | check vs fp64 ref |
|---|---|---|---|
| conv recompute, 768 ch (K3f / K6f operands) | 138.8 | 1.41 | 1.0e-07 |
| conv recompute, 640 ch (K1f: x, B) | 107.5 | 1.31 | 1.5e-07 |
| conv recompute, 128 ch (K4f: C) | 34.4 | 2.10 | 1.1e-07 |
| conv adjoint, 768 ch (V2 K6f / K7) | 249.4 | 2.54 | xbar 1.3e-07, wbar 3.8e-07 |
| K3 program, C++ naive GEMM | 1906 | - | 1.5e-07 |
| K1 program GEMMs, numpy + OpenBLAS | 257 | - | - |
| K3 program, numpy + OpenBLAS | 1071 | - | - |
| K4 program GEMMs, numpy + OpenBLAS | 220 | - | - |
| K6 program GEMMs + L, numpy + OpenBLAS | 2254 | - | - |

| quantity | value |
|---|---|
| extra conv of V1/V2 per (q, g) (K1f + K4f + K6f operands) | 281 us |
| scan per (q, g): K1 + K3 + K4 + K6 (BLAS) | 3802 us |
| extra conv / scan | 0.074 |
| conv recompute (768 ch) / K3 program (BLAS, C++) | 0.130 / 0.073 |
| 1-min load average at the end of each run | 7.40 7.69 7.87 |
| extra conv / scan per run | 0.056, 0.102, 0.073 |
| max/min spread of kernel times over runs | 1.06 .. 3.29 |

### A9.10 Where fusion loses

1. **No-overlap execution.** V1 is slower (0.955–0.983) whenever the extra conv evaluations (+2.0 per element, +2.83
   without retained Hb) cannot hide under HBM time: HBM above 2.47 TB/s at H100 MUFU/FMA rates. V1 saves only the
   forward u round trip; its backward recomputes with no byte saving.
2. **SRAM.** The fully fused backward (V2) does not fit 192 KiB with A8's BN = 16 K6 tiles. BN = 8 fits, but it relies
   on n8 MMA shapes and pairing for the K = 16 `N_J B_J` product; that is unmeasured. V15 does not fit under bf16x2.
3. **Retained-memory claim.** With binary32 boundary states retained, the cut is 29.9 % (< 30 %). The fused win needs
   `retain_states=False`, which brings back the K1f recompute, or bf16 states.
4. **Grid.** If K1/K4 stay on A8's (q, h) grid, the B/C conv is recomputed by all 8 heads of a group, 8× per chunk: +7·GN·(K + 4) FMAs and +7·GN SiLU per token for each of K1 and K4.
   The fused kernels must use (q, g) with heads looped.
5. **Bitwise.** The halo cotangent split (part of row t's sum from chunk q, part from chunk q + 1) changes the
   association of the K-term sum vs V0. x̄BC agrees after the bf16 rounding except at rare ties; it is not bitwise.
6. **MAC-strict accounting.** Fused always adds 1.36 % (0.73 % bf16x2) multiply-adds. The guard keeps V0 whenever the
   retained u fits the budget, including T = 1024.
