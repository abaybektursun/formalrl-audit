// G8 C API (ctypes surface of impl/g8_csr_is_bfd.py).
#include "pack.cpp"
#include "arena.cpp"

extern "C" {
void g8_debug_machine(int mode) { g8::DEBUG_MACHINE = mode; }
void* g8_ws_new() { return new g8::WS(); }
void g8_ws_free(void* p) { delete (g8::WS*)p; }

// offsets: N+1 entries (int32 if off_is_i64 == 0, else int64).  inbin may be NULL.  stats: NULL or int64[8].
// Returns the bin count (>= 0) or G8_E_* (< 0).
int64_t g8_bfd_csr(void* ws, const void* offsets, int off_is_i64, int64_t N, int64_t C, int32_t* bin,
                   int32_t* inbin, int oversize, int nthreads, int path, int64_t* stats) {
    if (!ws) return g8::E_BADARG;
    g8::WS& W = *(g8::WS*)ws;
    return off_is_i64 ? g8::pack(W, (const int64_t*)offsets, N, C, bin, inbin, oversize, nthreads, path, stats)
                      : g8::pack(W, (const int32_t*)offsets, N, C, bin, inbin, oversize, nthreads, path, stats);
}

// K source arrays, n[k] elements each; modes as in the header; arena_off[0..K] (elements, multiples of 32).
int g8_arena_stage(int64_t K, const void* const* srcs, const int32_t* modes, const int64_t* n, const double* alphas,
                   const int64_t* arena_off, uint16_t* arena, int nthreads) {
    return g8::arena_stage(K, srcs, modes, n, alphas, arena_off, arena, nthreads);
}
}
