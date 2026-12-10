// G8 -- zero-copy CSR IS-BFD (bit-exact Best-Fit-Decreasing sequence packing) + coalesced bf16 arena staging.
//
// Build: g++ -O3 -march=native -std=c++17 -fopenmp -fno-fast-math -ffp-contract=off -shared -fPIC
//            g8_csr_is_bfd.cpp -o libg8_csr_is_bfd.so            (impl/g8_csr_is_bfd.py does this on first use)
//
// PACKING.  Item i has weight w_i = offsets[i+1] - offsets[i] (CSR, int32 or int64 offsets, read in place).
// Output bin[i] is bit-identical to REF-BFD (THM-G2): items in order (w desc, i asc); each goes to the bin of
// smallest residual >= w, ties to the smallest bin index, else a new bin (bins numbered in opening order).
// Optional inbin[i] = token offset of item i inside its bin = C - residual(bin) just before the placement, so a
// bin's items are laid out in placement order (w desc, i asc) without gaps.
// Edge cases (documented contract):
//   w_i = 0          -> bin -1, inbin -1, no effect on the packing (empty documents are skipped);
//   w_i > C          -> oversize = 0: return G8_E_OVERSIZE, nothing written;  oversize = 1: bin -2, inbin -1;
//   w_i < 0          -> return G8_E_NONMONOTONE, nothing written (non-monotone offsets);
//   N = 0            -> return 0; int64 offsets may exceed 2^31 (only differences are used, computed in int64);
//   int32 offsets that wrapped past 2^31-1 (KILL-G8-4) always show a decrease -> G8_E_NONMONOTONE (use int64);
//   C outside [1, 2^26] -> G8_E_BADARG.  N must be < 2^31 (bin indices are int32).
// Algorithm (THM-G2 A1, fused variant): parallel per-chunk histograms (validation fused in) -> per-chunk rank
// table -> sequential interval state machine (records) -> parallel per-chunk expansion with per-weight record
// cursors.  Small-N guard (SMALL_FACTOR * N <= C): LSD radix sort + lazily cleaned machine, no O(C) per call.
// Every phase is a pure function of the input; the output does not depend on the thread count.
//
// ARENA.  arena[off_k + j] = rn_1_8_7(alpha_k * B_k[j]) as bf16 bits, exactly as verify/float_formats.rn_1_8_7
// on the numpy product: mode 0 = float32 product (fl32(b * a)), mode 1 = float32 B promoted to a float64 product,
// mode 2 = float64 B, float64 product; float64 products are cast to float32 (RNE) before the bf16 rounding
// (double rounding, as numpy does).  NaN -> 0x7FC0.  Padding [off_k + n_k, off_{k+1}) is written as 0.
//
// Unity build: this file only includes the modules in impl/g8/ (each < 250 lines).
#include "g8/capi.cpp"
