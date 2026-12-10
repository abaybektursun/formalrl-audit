"""results.jsonl -> markdown tables (machine ns/record, speedups, projected end-to-end)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(l) for l in open(os.path.join(HERE, "results.jsonl")) if l.strip()]
print(f"rows: {len(rows)}, all records identical to G8 (all 3 machine modes): {all(r['identical'] for r in rows)}\n")
for N in sorted({r["N"] for r in rows}):
    print(f"### N = {N:,}, C = 32768 (single-threaded machine, best of reps, ms; ns/record in brackets)\n")
    print("| distribution | D | T | G8 heap | G8 slices | G8 adaptive (default) | G4 | G4 speedup vs G8 default | vs best G8 variant | auto: choice, ms | auto speedup vs G8 default |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in (x for x in rows if x["N"] == N):
        T = max(r["T"], 1)
        f = lambda k: f"{r[k]:.3f} ({r[k] * 1e6 / T:.1f})"
        b8 = min(r["g8_heap_ms"], r["g8_slices_ms"], r["g8_adaptive_ms"])
        print(f"| {r['dist']} | {r['D']} | {r['T']} | {f('g8_heap_ms')} | {f('g8_slices_ms')} | {f('g8_adaptive_ms')} | "
              f"{f('g4_ms')} | {r['g8_adaptive_ms'] / r['g4_ms']:.2f}x | {b8 / r['g4_ms']:.2f}x | {r['auto_choice']}, "
              f"{r['auto_ms']:.3f} | {r['g8_adaptive_ms'] / r['auto_ms']:.2f}x |")
    print()
print("### Guard check: chosen machine vs the faster of G4 / G8 default (same measurements)\n")
dev = []
for r in rows:
    ch = r["g4_ms"] if r["auto_choice"] == "g4" else r["g8_adaptive_ms"]
    best = min(r["g4_ms"], r["g8_adaptive_ms"])
    if ch > 1.05 * best:
        dev.append(f"N={r['N']:,} {r['dist']}: chose {r['auto_choice']} {ch * 1e3:.1f} us vs best {best * 1e3:.1f} us "
                   f"({ch / best:.2f}x){'  [sub-10 us row]' if best < 0.010 else ''}")
print(f"rows where the chosen machine is > 1.05x the faster one: {len(dev)}")
for d in dev:
    print(f"* {d}")
print()
print("### Projected end-to-end G8 pack() with the guarded (auto) machine (dense path, measured G8 totals)\n")
print("projected = G8 total - (G8 in-pack machine time) * (1 - auto/G8-adaptive standalone ratio); the machine is on the")
print("critical path of pack_dense (thread 0 runs it while the others trail it), so its saving carries over 1:1.\n")
print("| N | distribution | threads | G8 total ms | G8 machine in pack ms | projected total ms | gain |")
print("|---|---|---|---|---|---|---|")
for r in rows:
    if r["T"] < 1000:
        continue
    ratio = r["auto_ms"] / r["g8_adaptive_ms"]
    proj = r["g8_pack_ms"] - r["g8_pack_machine_ms"] * (1 - ratio)
    print(f"| {r['N']:,} | {r['dist']} | {r['pack_threads']} | {r['g8_pack_ms']:.3f} | {r['g8_pack_machine_ms']:.3f} | "
          f"{proj:.3f} | {r['g8_pack_ms'] / proj:.2f}x |")
print(f"\nload1 during rows: {min(r['load1'] for r in rows):.1f} .. {max(r['load1'] for r in rows):.1f}")

small = [json.loads(l) for l in open(os.path.join(HERE, "results_smallN.jsonl")) if l.strip()]
print("\n### Small N (machine only, microseconds, best of 31; G8's pack() small path always runs the G8 machine)\n")
print("| N | distribution | D | T | G8 default | G4 | auto (choice) |")
print("|---|---|---|---|---|---|---|")
for r in small:
    print(f"| {r['N']} | {r['dist']} | {r['D']} | {r['T']} | {r['g8_adaptive_ms'] * 1e3:.1f} | {r['g4_ms'] * 1e3:.1f} | "
          f"{r['auto_ms'] * 1e3:.1f} ({r['auto_choice']}) |")
print(f"\nsmall-N rows identical: {all(r['identical'] for r in small)}")
