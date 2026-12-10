#!/usr/bin/env bash
# Full G2 benchmark: writes results.jsonl (one JSON object per line) and env.txt.  About 2 minutes wall time.
#
# Thread policy (shared box; the environment default is OMP_NUM_THREADS=2 and is left untouched):
#   * everything runs with <= 2 threads EXCEPT the is_par timing rows, whose thread count the driver sets
#     explicitly (num_threads) to 4, 8 and 16;
#   * one configuration at a time (the driver is strictly sequential), 3 repetitions each, min/median/max recorded;
#   * the 16-thread is_par rows are a separate par-only invocation with OMP_WAIT_POLICY=passive set for that one
#     process: 16 spinning threads exceed the 14-CPU cgroup quota and get the whole cgroup throttled, sleeping
#     idle threads do not.  OMP_NUM_THREADS is never exported, changed or unset.
set -euo pipefail
cd "$(dirname "$0")"
./build.sh
OUT=results.jsonl
rm -f "$OUT"
stamp() { echo "$1: loadavg $(cut -d' ' -f1-4 /proc/loadavg); cgroup $(grep -E 'nr_throttled|throttled_usec' /sys/fs/cgroup/cpu.stat | tr '\n' ' ')"; }
{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "nproc: $(nproc)   (OMP_NUM_THREADS=${OMP_NUM_THREADS:-unset}; nproc honours it)"
  echo "nproc --all: $(nproc --all)"
  echo "cgroup cpu.max: $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo n/a)"
  echo "affinity: $(taskset -p $$ | sed 's/.*: //')"
  lscpu | grep -E "Model name|^CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|L1d|L2|L3"
  echo "compiler: $(g++ --version | head -1)"
  stamp "before fuzz gate (<= 2 threads)"
} > env.txt
# correctness gate first (is_par / is_fused_par with 1-2 threads)
./bfd fuzz 200000 20261203 >> "$OUT"
stamp "before grid, threads 1,2,4,8 (default wait policy)" >> env.txt
# main grid: C = 32768, N in {1e5, 1e6, 5e6}; plus C = 1024 at N = 1e6.  is_fused_par only at 1-2 threads.
./bfd grid "$OUT" 1e5,1e6,5e6 32768 all 1,2,4,8 3
./bfd grid "$OUT" 1e6 1024 all 1,2,4,8 3
stamp "before 16-thread is_par rows (OMP_WAIT_POLICY=passive)" >> env.txt
# 16-thread rows: is_par only (sequential variants run once, untimed, for the reference bins)
OMP_WAIT_POLICY=passive ./bfd grid "$OUT" 1e5,1e6,5e6 32768 all 16 3 0 2 1
OMP_WAIT_POLICY=passive ./bfd grid "$OUT" 1e6 1024 all 16 3 0 2 1
stamp "after 16-thread is_par rows" >> env.txt
# small-N table, single thread
for d in uniform_1_C uniform_1_C2 uniform_C4_C2 few50 zipf; do
  ./bfd small "$OUT" $d 32768 16,64,256,1024,2048,4096,8192,16384,32768 400 4
done
stamp "after small-N table (end)" >> env.txt
echo "end: $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> env.txt
grep -c . "$OUT"
