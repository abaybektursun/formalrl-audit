// G8 benchmark driver: times impl/g8_csr_is_bfd.cpp (compiled into this binary, same flags as the .so) against
// the verified G2 variants, on the G2 instance generators.  Every timed G8 output is compared byte-for-byte with
// G2 is_seq AND ref_segtree (independent algorithm) on the same instance.  One JSON object per line on stdout.
//   bench grid  <N list> <C> <threads list> <reps> [with_inbin 0/1]
//   bench small <C> <N list> <reps>                       (single thread: small path vs dense path vs G2 is_small)
//   bench arena <threads list> <reps>
#define main g2_bfd_main
#include "../g2_bfd/bfd.cpp"
#undef main
#include "../../impl/g8_csr_is_bfd.cpp"

// parse_list(): reused from bfd.cpp (comma list, accepts 1e6)
static const int DISTS[] = {0, 1, 2, 3, 4, 5, 6};   // the 7 G2 benchmark distributions (no "cubic")

static int grid(int argc, char** argv) {
    auto Ns = parse_list(argv[2]);
    const i32 C = (i32)std::atoi(argv[3]);
    auto Ps = parse_list(argv[4]);
    const int reps = std::atoi(argv[5]);
    const int inb = argc > 6 ? std::atoi(argv[6]) : 0;
    void* ws = g8_ws_new();
    if (getenv("G8_MACHINE")) g8_debug_machine(std::atoi(getenv("G8_MACHINE")));   // 1 = G2 heap machine (before)
    ISWS isw; SegWS sg; FusedWS fw;
    std::vector<i32> w, ref, ref2, b, ib;
    std::vector<i64> off;
    for (i64 N64 : Ns) {
        const i32 N = (i32)N64;
        for (int dist : DISTS) {
            generate(dist, N, C, 1, w);
            off.assign((size_t)N + 1, 0);
            for (i32 i = 0; i < N; ++i) off[i + 1] = off[i] + w[i];
            ref.assign(N, -7); ref2.assign(N, -8); b.assign(N, -9); ib.assign(N, -9);
            const i32 nref = is_seq(w.data(), N, C, ref.data(), isw);
            const i32 nref2 = ref_segtree(w.data(), N, C, ref2.data(), sg);
            if (nref != nref2 || ref != ref2) { std::printf("REFERENCE DISAGREEMENT\n"); return 1; }
            double t_fp8 = best_of(reps, [&] { is_fused_par(w.data(), N, C, b.data(), fw, 8); });
            for (i64 P : Ps) {
                i64 st[12];
                bool ok = true;
                auto Sp = timed(reps, [&] {
                    const i64 nb = g8_bfd_csr(ws, off.data(), 1, N, C, b.data(), inb ? ib.data() : nullptr, 0, (int)P, 0, st);
                    ok = ok && nb == nref;
                });
                ok = ok && b == ref;
                if (inb) {                              // in-bin offsets: every bin's items tile [0, load) without gaps
                    std::vector<i64> load((size_t)nref, 0);
                    for (i32 i = 0; i < N; ++i) load[b[i]] += w[i];
                    std::vector<i32> o2(N);
                    std::vector<i64> fill((size_t)nref, 0);
                    std::vector<i32> ord(N);
                    for (i32 i = 0; i < N; ++i) ord[i] = i;
                    std::stable_sort(ord.begin(), ord.end(), [&](i32 x, i32 y) { return w[x] > w[y]; });
                    for (i32 p = 0; p < N; ++p) { const i32 i = ord[p]; ok = ok && ib[i] == fill[b[i]]; fill[b[i]] += w[i]; }
                }
                // int32 offsets parity on the same instance (untimed; only when the token total fits in int32)
                std::vector<i32> off32(off.begin(), off.end());
                std::vector<i32> b32(N, -5);
                if (off[N] <= INT32_MAX) ok = ok && g8_bfd_csr(ws, off32.data(), 0, N, C, b32.data(), nullptr, 0, (int)P, 0, nullptr) == nref && b32 == ref;
                else for (auto& x : off) x += (i64)3 << 31;   // and int64 offsets beyond 2^31
                if (off[N] > INT32_MAX) { ok = ok && g8_bfd_csr(ws, off.data(), 1, N, C, b32.data(), nullptr, 0, (int)P, 0, nullptr) == nref && b32 == ref; const i64 o0 = off[0]; for (auto& x : off) x -= o0; }
                std::printf("{\"mode\":\"grid\",\"N\":%d,\"C\":%d,\"dist\":\"%s\",\"threads\":%lld,\"inbin\":%d,"
                            "\"wait_policy\":\"%s\",\"T\":%lld,\"D\":%lld,\"nbins\":%d,\"path\":%lld,"
                            "\"ms_min\":%.4f,\"ms_med\":%.4f,\"ms_max\":%.4f,\"hist_ms\":%.4f,\"machine_ms\":%.4f,"
                            "\"expand_ms\":%.4f,\"g2_fused_par8_ms\":%.4f,\"identical\":%s,\"load1\":%.2f}\n",
                            N, C, DIST_NAMES[dist], (long long)P, inb, getenv("OMP_WAIT_POLICY") ? getenv("OMP_WAIT_POLICY") : "default",
                            (long long)st[0], (long long)st[1], nref, (long long)st[3], Sp.mn * 1e3, Sp.md * 1e3, Sp.mx * 1e3,
                            st[5] * 1e-6, st[6] * 1e-6, st[7] * 1e-6, t_fp8 * 1e3, ok ? "true" : "false", loadavg_1m());
                std::fflush(stdout);
                if (!ok) return 1;
            }
        }
    }
    g8_ws_free(ws);
    return 0;
}

static int small(int, char** argv) {
    const i32 C = (i32)std::atoi(argv[2]);
    auto Ns = parse_list(argv[3]);
    const int reps = std::atoi(argv[4]);
    void* ws = g8_ws_new();
    SmallWS sws; FusedWS fw;
    std::vector<i32> w, ref, b;
    std::vector<i64> off;
    for (int dist : DISTS) for (i64 N64 : Ns) {
        const i32 N = (i32)N64;
        generate(dist, N, C, 1, w);
        off.assign((size_t)N + 1, 0);
        for (i32 i = 0; i < N; ++i) off[i + 1] = off[i] + w[i];
        ref.assign(N, -7); b.assign(N, -9);
        const i32 nref = is_small(w.data(), N, C, ref.data(), sws);
        double tg = best_of(reps, [&] { is_small(w.data(), N, C, b.data(), sws); });
        double tf = best_of(reps, [&] { is_fused(w.data(), N, C, b.data(), fw); });
        double t[4];
        bool ok = true;
        const int cfg_path[4] = {1, 2, 2, 0}, cfg_P[4] = {1, 1, 2, 0};
        for (int c = 0; c < 4; ++c) {
            t[c] = best_of(reps, [&] { ok = ok && g8_bfd_csr(ws, off.data(), 1, N, C, b.data(), nullptr, 0, cfg_P[c], cfg_path[c], nullptr) == nref; });
            ok = ok && b == ref;
        }
        std::printf("{\"mode\":\"small\",\"N\":%d,\"C\":%d,\"dist\":\"%s\",\"g8_small_us\":%.2f,\"g8_dense1_us\":%.2f,"
                    "\"g8_dense2_us\":%.2f,\"g8_auto_us\":%.2f,\"g2_is_small_us\":%.2f,\"g2_is_fused_us\":%.2f,\"identical\":%s}\n",
                    N, C, DIST_NAMES[dist], t[0] * 1e6, t[1] * 1e6, t[2] * 1e6, t[3] * 1e6, tg * 1e6, tf * 1e6, ok ? "true" : "false");
        std::fflush(stdout);
        if (!ok) return 1;
    }
    return 0;
}

static int arena(int, char** argv) {
    auto Ps = parse_list(argv[2]);
    const int reps = std::atoi(argv[3]);
    // low-rank factor banks: K arrays of shape (H, r), float32 and float64
    struct Cfg { const char* name; int K; i64 H, r; int mode; };
    const Cfg cfgs[] = {{"f32_E64_H4096_r16", 64, 4096, 16, 0}, {"f32_E256_H2048_r8", 256, 2048, 8, 0},
                        {"f32_E32_H6656_r64", 32, 6656, 64, 0}, {"f64_E64_H4096_r16", 64, 4096, 16, 2},
                        {"f32->f64_E64_H4096_r16", 64, 4096, 16, 1}};
    for (const Cfg& cf : cfgs) {
        std::vector<std::vector<float>> s32(cf.K);
        std::vector<std::vector<double>> s64(cf.K);
        std::vector<const void*> src(cf.K);
        std::vector<int32_t> modes(cf.K, cf.mode);
        std::vector<i64> n(cf.K), aoff(cf.K + 1, 0);
        std::vector<double> al(cf.K);
        Rng g(7);
        for (int k = 0; k < cf.K; ++k) {
            n[k] = cf.H * cf.r + (k % 3);               // ragged sizes exercise the padding
            if (cf.mode == 2) { s64[k].resize(n[k]); for (auto& x : s64[k]) x = g.unif() - 0.5; src[k] = s64[k].data(); }
            else { s32[k].resize(n[k]); for (auto& x : s32[k]) x = (float)(g.unif() - 0.5); src[k] = s32[k].data(); }
            al[k] = cf.mode == 0 ? (double)(float)(0.37 + 0.01 * k) : 0.37 + 0.01 * k;
            aoff[k + 1] = aoff[k] + (n[k] + 31) / 32 * 32;
        }
        uint16_t* ar = (uint16_t*)aligned_alloc(64, (size_t)aoff[cf.K] * 2 + 64);
        std::vector<uint16_t> r1((size_t)aoff[cf.K]);
        g8_arena_stage(cf.K, src.data(), modes.data(), n.data(), al.data(), aoff.data(), ar, 1);
        std::memcpy(r1.data(), ar, r1.size() * 2);
        const double bytes = (double)aoff[cf.K] * 2 + [&] { double s = 0; for (auto x : n) s += x; return s; }() * (cf.mode == 2 ? 8 : 4);
        for (i64 P : Ps) {
            double t = best_of(reps, [&] { g8_arena_stage(cf.K, src.data(), modes.data(), n.data(), al.data(), aoff.data(), ar, (int)P); });
            const bool same = std::memcmp(r1.data(), ar, r1.size() * 2) == 0;
            std::printf("{\"mode\":\"arena\",\"cfg\":\"%s\",\"elements\":%lld,\"threads\":%lld,\"wait_policy\":\"%s\","
                        "\"ms\":%.4f,\"GBps\":%.2f,\"identical_to_1t\":%s}\n", cf.name, (long long)aoff[cf.K], (long long)P,
                        getenv("OMP_WAIT_POLICY") ? getenv("OMP_WAIT_POLICY") : "default", t * 1e3, bytes / t * 1e-9,
                        same ? "true" : "false");
            std::fflush(stdout);
        }
        free(ar);
    }
    return 0;
}


// fuzz gate: g8 (segment machine / heap only / mid-way hand-over) x (small, dense) x threads vs literal REF-BFD
static int fuzz(int, char** argv) {
    const i64 iters = (i64)std::atof(argv[2]);
    Rng g(20261203);
    void* ws = g8_ws_new();
    std::vector<i32> w, b0, b1;
    std::vector<i64> off;
    i32 Cblock = 1;
    for (i64 it = 0; it < iters; ++it) {
        if (it % 16 == 0) Cblock = 1 + (i32)g.below(40);
        i32 C = Cblock, N = 1 + (i32)g.below(60);
        const int kind = (int)(it % 10);
        if (kind == 7) { C = 1 + (i32)g.below(3000); N = 1 + (i32)g.below(400); }
        if (kind == 8) { C = 1 << (1 + g.below(10)); N = 1 + (i32)g.below(300); }
        if (kind == 9) { C = 64 + (i32)g.below(2000); N = 200 + (i32)g.below(1500); }
        w.resize(N);
        for (i32 i = 0; i < N; ++i) {
            switch (kind) {
                case 0: case 7: w[i] = 1 + (i32)g.below((u32)C); break;
                case 1: w[i] = C; break;
                case 2: w[i] = 1 + (i32)g.below((u32)std::max(1, C / 3)); break;
                case 3: w[i] = (g.below(3) == 0) ? C : 1 + (i32)g.below((u32)C); break;
                case 4: w[i] = std::max(1, std::min(C, C / 2 + (i32)g.below(5) - 2)); break;
                case 5: w[i] = 1 + (i32)((g.below((u32)C) * (u64)g.below((u32)C)) / (u64)C); break;
                case 6: w[i] = (i == 0) ? 1 + (i32)g.below((u32)C) : w[0]; break;
                case 9: w[i] = (g.below(8) == 0) ? C / 2 + 1 + (i32)g.below((u32)(C - C / 2)) : std::min(C, 1 << g.below(11)); break;
                default: { int j = (int)g.below(12); i32 v = 1 << j; w[i] = v <= C ? v : C; break; }
            }
        }
        off.assign(N + 1, 0);
        for (i32 i = 0; i < N; ++i) off[i + 1] = off[i] + w[i];
        b0.assign(N, -1);
        const i32 n0 = bfd_naive(w.data(), N, C, b0.data());
        for (int mode = 0; mode < 5; ++mode) {
            g8_debug_machine(mode);
            for (int path = 1; path <= 2; ++path) {
                b1.assign(N, -9);
                const int P = 1 + (int)((it + mode) % 3);
                const i64 nb = g8_bfd_csr(ws, off.data(), 1, N, C, b1.data(), nullptr, 0, P, path, nullptr);
                if (nb != n0 || b1 != b0) {
                    std::printf("COUNTEREXAMPLE mode=%d path=%d P=%d C=%d N=%d\n", mode, path, P, C, N);
                    return 1;
                }
            }
        }
    }
    g8_debug_machine(0);
    std::printf("{\"mode\":\"fuzz\",\"instances\":%lld,\"configs_per_instance\":10,\"all_identical\":true}\n", (long long)iters);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    std::string m(argv[1]);
    if (m == "grid") return grid(argc, argv);
    if (m == "small") return small(argc, argv);
    if (m == "arena") return arena(argc, argv);
    if (m == "fuzz") return fuzz(argc, argv);
    return 2;
}
