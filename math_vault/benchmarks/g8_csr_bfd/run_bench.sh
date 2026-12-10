#!/usr/bin/env bash
# G8 benchmark: writes results.jsonl + env.txt.  Thread counts are set explicitly per call (num_threads); the
# environment default OMP_NUM_THREADS=2 is not exported or changed.  16-thread rows (8 cores + SMT) run in separate
# processes with OMP_WAIT_POLICY=passive (spinning idle threads exceed the 14-CPU cgroup quota and get throttled).
set -euo pipefail
cd "$(dirname "$0")"
FLAGS="-O3 -march=native -std=c++17 -fopenmp -fno-fast-math -ffp-contract=off"
g++ $FLAGS -w bench.cpp -o bench
OUT=results.jsonl; rm -f "$OUT"
stamp() { echo "$1: loadavg $(cut -d' ' -f1-4 /proc/loadavg); cgroup $(grep -E 'nr_throttled|throttled_usec' /sys/fs/cgroup/cpu.stat | tr '\n' ' ')"; }
{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"; echo "nproc: $(nproc) (OMP_NUM_THREADS=${OMP_NUM_THREADS:-unset}); nproc --all: $(nproc --all)"
  echo "cgroup cpu.max: $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo n/a)"
  lscpu | grep -E "Model name|Thread\(s\) per core|Core\(s\) per socket"; echo "compiler: $(g++ --version | head -1)"; echo "flags: $FLAGS"
  stamp "start"
} > env.txt
./bench fuzz 200000 >> "$OUT"                                        # fuzz gate vs literal REF-BFD (5 machine modes)
SMALLN=1024,2048,4096,8192,16384,32768
./bench grid $SMALLN 32768 1,2,4,8 7 >> "$OUT"
./bench grid 1e6,5e6 32768 1,2,4,8 5 >> "$OUT"
./bench grid 1e6 32768 8 5 1 >> "$OUT"                                     # with in-bin offsets
stamp "before passive 8/16-thread rows" >> env.txt
OMP_WAIT_POLICY=passive ./bench grid 1e6,5e6 32768 8,16 5 >> "$OUT"
OMP_WAIT_POLICY=passive ./bench grid 1e6 32768 16 5 1 >> "$OUT"
OMP_WAIT_POLICY=passive ./bench grid $SMALLN 32768 16 7 >> "$OUT"
stamp "before small-N guard table" >> env.txt
./bench small 32768 $SMALLN 30 >> "$OUT"
./bench arena 1,2,4,8 5 >> "$OUT"
OMP_WAIT_POLICY=passive ./bench arena 16 5 >> "$OUT"
stamp "end" >> env.txt
grep -c . "$OUT"
