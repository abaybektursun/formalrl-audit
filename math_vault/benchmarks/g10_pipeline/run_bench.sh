#!/usr/bin/env bash
# G10 benchmark: results.jsonl + env.txt.  Thread counts are set per call (num_threads); OMP_NUM_THREADS is never
# changed.  16-thread rows (8 cores + SMT) use OMP_WAIT_POLICY=passive.  "pinned" rows add OMP_PLACES=cores
# OMP_PROC_BIND=spread (one thread per physical core: the machine thread gets no SMT sibling from its own team).
set -euo pipefail
cd "$(dirname "$0")"
FLAGS="-O3 -march=native -std=c++17 -fopenmp -fno-fast-math -ffp-contract=off"
g++ $FLAGS -w bench.cpp -o bench
OUT=results.jsonl; rm -f "$OUT"
stamp() { echo "$1: loadavg $(cut -d' ' -f1-4 /proc/loadavg); cgroup $(grep -E 'nr_throttled|throttled_usec' /sys/fs/cgroup/cpu.stat | tr '\n' ' ')"; }
{ echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"; echo "nproc --all: $(nproc --all); cgroup cpu.max: $(cat /sys/fs/cgroup/cpu.max 2>/dev/null)"
  lscpu | grep -E "Model name|Thread\(s\) per core|Core\(s\) per socket"; echo "flags: $FLAGS"; stamp start; } > env.txt
./bench fuzz 1500 >> "$OUT"
./bench grid 1024,2048,4096,8192,16384,32768 32768 1,2,4,8 7 >> "$OUT"
./bench grid 1e6,5e6 32768 1,2,4,8 7 >> "$OUT"
stamp "before pinned / passive rows" >> env.txt
OMP_PLACES=cores OMP_PROC_BIND=spread ./bench grid 1e6,5e6 32768 4,8 7 | sed 's/"wait_policy":"default"/"wait_policy":"pinned"/' >> "$OUT"
OMP_WAIT_POLICY=passive ./bench grid 1e6,5e6 32768 16 7 >> "$OUT"
stamp end >> env.txt
grep -c . "$OUT"
