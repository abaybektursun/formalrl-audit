// G10 benchmark driver: times impl/g10_pipelined_bfd.hpp (pipelined, auto guard) against G8 (impl/g8_csr_is_bfd.cpp,
// g8_bfd_csr) and G4+G8 (G10 direct mode = G8's index-order cursor expansion behind the G4 auto machine), on the G2
// instance generators.  Every timed output is compared with G2 is_seq (and is_seq with ref_segtree).  JSONL on stdout.
//   bench grid <N list> <C> <threads list> <reps>
//   bench fuzz <instances>          (random small instances, 1..16 threads, all G10 modes x machines vs is_seq)
#define main g2_bfd_main
#include "../g2_bfd/bfd.cpp"
#undef main
#include "../../impl/g8_csr_is_bfd.cpp"
#include "../../impl/g10_pipelined_bfd.hpp"

static int grid(char** argv) {
    auto Ns = parse_list(argv[2]);
    const i32 C = (i32)std::atoi(argv[3]);
    auto Ps = parse_list(argv[4]);
    const int reps = std::atoi(argv[5]);
    void* w8 = g8_ws_new();
    void* w10 = g10_ws_new();
    ISWS isw; SegWS sg;
    std::vector<i32> w, ref, ref2, b;
    std::vector<i64> off;
    for (i64 N64 : Ns) {
        const i32 N = (i32)N64;
        for (int dist = 0; dist < 7; ++dist) {
            generate(dist, N, C, 1, w);
            off.assign((size_t)N + 1, 0);
            for (i32 i = 0; i < N; ++i) off[i + 1] = off[i] + w[i];
            ref.assign(N, -7); ref2.assign(N, -8);
            const i32 nref = is_seq(w.data(), N, C, ref.data(), isw);
            const i32 nref2 = ref_segtree(w.data(), N, C, ref2.data(), sg);
            if (nref != nref2 || ref != ref2) { std::printf("REFERENCE DISAGREEMENT\n"); return 1; }
            for (i64 P : Ps) {
                bool ok = true;
                i64 st[12], s10[10], sd[10];
                auto chk = [&](i64 nb) { ok = ok && nb == nref && b == ref; };
                b.assign(N, -9);
                Spread t8 = timed(reps, [&] { b[0] = -9; chk(g8_bfd_csr(w8, off.data(), 1, N, C, b.data(), nullptr, 0, (int)P, 0, st)); });
                b.assign(N, -9);
                Spread td = timed(reps, [&] { b[0] = -9; chk(g10_bfd_csr(w10, off.data(), 1, N, C, b.data(), nullptr, 0, (int)P, N <= C ? 0 : 2, 0, sd)); });
                b.assign(N, -9);
                Spread tp = timed(reps, [&] { b[0] = -9; chk(g10_bfd_csr(w10, off.data(), 1, N, C, b.data(), nullptr, 0, (int)P, 0, 0, s10)); });
                std::printf("{\"mode\":\"grid\",\"N\":%d,\"C\":%d,\"dist\":\"%s\",\"threads\":%lld,\"wait_policy\":\"%s\","
                            "\"T\":%lld,\"D\":%lld,\"nbins\":%d,\"g10_path\":%lld,\"machine_used\":%lld,"
                            "\"g8_ms\":%.4f,\"g8_med\":%.4f,\"g4g8_ms\":%.4f,\"g4g8_med\":%.4f,\"g10_ms\":%.4f,\"g10_med\":%.4f,"
                            "\"g10_hist_ms\":%.4f,\"g10_machine_ms\":%.4f,\"g10_after_ms\":%.4f,\"g8_machine_ms\":%.4f,"
                            "\"identical\":%s,\"load1\":%.2f}\n",
                            N, C, DIST_NAMES[dist], (long long)P, getenv("OMP_WAIT_POLICY") ? getenv("OMP_WAIT_POLICY") : "default",
                            (long long)s10[0], (long long)s10[1], nref, (long long)s10[3], (long long)s10[8],
                            t8.mn * 1e3, t8.md * 1e3, td.mn * 1e3, td.md * 1e3, tp.mn * 1e3, tp.md * 1e3,
                            s10[5] * 1e-6, s10[6] * 1e-6, s10[7] * 1e-6, st[6] * 1e-6, ok ? "true" : "false", loadavg_1m());
                std::fflush(stdout);
                if (!ok) return 1;
            }
        }
    }
    g8_ws_free(w8); g10_ws_free(w10);
    return 0;
}

static int fuzz(char** argv) {               // random instances; small C so that the dense path and every mode run
    const int n_inst = std::atoi(argv[2]);
    void* w10 = g10_ws_new();
    ISWS isw;
    Rng g(12345);
    std::vector<i32> w, ref, b;
    std::vector<i64> off;
    i64 runs = 0;
    for (int it = 0; it < n_inst; ++it) {
        const i32 C = 1 + (i32)g.below(it % 3 == 0 ? 64 : 3000);
        const i32 N = 1 + (i32)g.below(it % 5 == 0 ? 20000 : 3000);
        const int dist = (int)g.below(7);
        generate(dist, N, C, (u64)it + 7, w);
        off.assign((size_t)N + 1, 0);
        for (i32 i = 0; i < N; ++i) off[i + 1] = off[i] + w[i];
        ref.assign(N, -7);
        const i32 nref = is_seq(w.data(), N, C, ref.data(), isw);
        for (int rep = 0; rep < 2; ++rep) {
            const int P = 1 + (int)g.below(16), mode = (int)g.below(4), mach = (int)g.below(3);
            g10_set_guard(1 + (i64)g.below(64), (int)g.below(4), (int)g.below(5));
            b.assign(N, -9);
            const i64 nb = g10_bfd_csr(w10, off.data(), 1, N, C, b.data(), nullptr, 0, P, mode, mach, nullptr);
            ++runs;
            if (nb != nref || b != ref) {
                std::printf("{\"mode\":\"fuzz\",\"FAIL\":true,\"it\":%d,\"N\":%d,\"C\":%d,\"dist\":%d,\"P\":%d,\"m\":%d,\"mach\":%d}\n", it, N, C, dist, P, mode, mach);
                return 1;
            }
        }
    }
    g10_set_guard(12288, 8, 4);
    std::printf("{\"mode\":\"fuzz\",\"instances\":%d,\"runs\":%lld,\"all_identical\":true}\n", n_inst, (long long)runs);
    g10_ws_free(w10);
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 6 && !std::strcmp(argv[1], "grid")) return grid(argv);
    if (argc >= 3 && !std::strcmp(argv[1], "fuzz")) return fuzz(argv);
    std::fprintf(stderr, "usage: bench grid <Ns> <C> <threads> <reps> | bench fuzz <n>\n");
    return 2;
}
