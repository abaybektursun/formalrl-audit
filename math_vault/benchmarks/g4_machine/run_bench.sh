#!/usr/bin/env bash
# G4 machine benchmark: writes results.jsonl + env.txt, then tables.md via make_results.py.
set -euo pipefail
cd "$(dirname "$0")"
FLAGS="-O3 -march=native -std=c++17 -fopenmp -fno-fast-math -ffp-contract=off"
g++ $FLAGS -w bench.cpp -o bench
P=${G4_PACK_THREADS:-2}
{ echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"; echo "nproc: $(nproc); cgroup cpu.max: $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo n/a)"
  lscpu | grep -E "Model name"; echo "compiler: $(g++ --version | head -1)"; echo "flags: $FLAGS"
  echo "start loadavg: $(cut -d' ' -f1-3 /proc/loadavg)"; } > env.txt
./bench 1e5,1e6 32768 15 "$P" > results.jsonl
./bench 5e6 32768 7 "$P" >> results.jsonl
./bench 1024,4096,32768 32768 31 1 > results_smallN.jsonl                  # small N (G8 pack uses its small path here)
g++ $FLAGS -w guard_fit.cpp -o guard_fit && ./guard_fit > guard_fit.txt          # guard fitting scan (17 dists, C 4096..131072)
g++ $FLAGS -w guard_holdout.cpp -o guard_holdout && ./guard_holdout > guard_holdout.txt   # held-out seeds 4-5, new dists
echo "end loadavg: $(cut -d' ' -f1-3 /proc/loadavg)" >> env.txt
python3 make_results.py > tables.md
