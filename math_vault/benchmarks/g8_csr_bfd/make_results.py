"""Render results.jsonl + env.txt into tables (stdout, pasted into RESULTS.md section 3-6)."""
import json
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(l) for l in open(os.path.join(HERE, "results.jsonl")) if l.startswith("{")]
DIST = ["uniform_1_C", "uniform_1_C2", "uniform_C4_C2", "few50", "zipf", "adv_dense", "adv_chain"]
grid = [r for r in rows if r["mode"] == "grid"]
print(f"grid rows: {len(grid)}, all identical: {all(r['identical'] for r in grid)}; "
      f"small rows: {sum(r['mode'] == 'small' for r in rows)}, all identical: "
      f"{all(r['identical'] for r in rows if r['mode'] == 'small')}; arena rows identical to 1 thread: "
      f"{all(r['identical_to_1t'] for r in rows if r['mode'] == 'arena')}\n")


def g(N, d, P, pol, inb=0):
    for r in grid:
        if r["N"] == N and r["dist"] == d and r["threads"] == P and r["wait_policy"] == pol and r["inbin"] == inb:
            return r
    return None


for N in (1000000, 5000000):
    print(f"### N = {N:,}, C = 32768 (ms, best of 5; 16t = 8 cores + SMT, passive)\n")
    print("| distribution | D | T | 1t | 2t | 4t | 8t | 8t passive | 16t passive (SMT) | 16t + inbin | machine (1t) | "
          "G2 is_fused_par 8t | < 2 ms? |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for d in DIST:
        c = [g(N, d, P, "default") for P in (1, 2, 4, 8)] + [g(N, d, 8, "passive"), g(N, d, 16, "passive"),
                                                               g(N, d, 16, "passive", 1)]
        f = lambda r: f"{r['ms_min']:.2f}" if r else "-"
        best = min(r["ms_min"] for r in c if r)
        print(f"| {d} | {c[0]['D']} | {c[0]['T']} | " + " | ".join(f(r) for r in c) +
              f" | {c[0]['machine_ms']:.2f} | {c[0]['g2_fused_par8_ms']:.2f} | {'yes' if best < 2 else 'no'} ({best:.2f}) |")
    print()

print("### Small N, C = 32768: auto path, ms (best of 7)\n")
print("| distribution | " + " | ".join(f"N={n}" for n in (1024, 2048, 4096, 8192, 16384, 32768)) + " |")
print("|---|" + "---|" * 6)
for d in DIST:
    cells = []
    for n in (1024, 2048, 4096, 8192, 16384, 32768):
        r1, r16 = g(n, d, 1, "default"), g(n, d, 16, "passive")
        cells.append(f"{r1['ms_min']:.3f} / {g(n, d, 8, 'default')['ms_min']:.3f} / {r16['ms_min']:.3f}")
    print(f"| {d} | " + " | ".join(cells) + " |")
print("\n(cells: 1 thread / 8 threads / 16 threads passive; path chosen by the guard)\n")

print("### Small-N guard (single thread, microseconds)\n")
print("| distribution | N | g8 small path | g8 dense 1t | g8 dense 2t | g8 auto | G2 is_small | G2 is_fused |")
print("|---|---|---|---|---|---|---|---|")
for r in rows:
    if r["mode"] == "small":
        print(f"| {r['dist']} | {r['N']} | {r['g8_small_us']:.1f} | {r['g8_dense1_us']:.1f} | {r['g8_dense2_us']:.1f} | "
              f"{r['g8_auto_us']:.1f} | {r['g2_is_small_us']:.1f} | {r['g2_is_fused_us']:.1f} |")

print("\n### Arena staging (GB/s = (bytes read + bytes written) / time)\n")
ar = defaultdict(dict)
for r in rows:
    if r["mode"] == "arena":
        ar[(r["cfg"], r["elements"])][(r["threads"], r["wait_policy"])] = r
print("| config | arena elements | 1t | 2t | 4t | 8t | 16t passive (SMT) |")
print("|---|---|---|---|---|---|---|")
for (cfg, n), m in ar.items():
    cells = [m.get(k) for k in ((1, "default"), (2, "default"), (4, "default"), (8, "default"), (16, "passive"))]
    print(f"| {cfg} | {n:,} | " + " | ".join(f"{r['GBps']:.1f} GB/s ({r['ms']:.2f} ms)" if r else "-" for r in cells) + " |")
