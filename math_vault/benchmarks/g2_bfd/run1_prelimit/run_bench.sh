#!/usr/bin/env bash
# Full G2 benchmark: writes results.jsonl (one JSON object per line).  ~3-6 minutes wall time.
set -euo pipefail
cd "$(dirname "$0")"
./build.sh
OUT=results.jsonl
rm -f "$OUT"
{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "nproc: $(nproc)   (OMP_NUM_THREADS=${OMP_NUM_THREADS:-unset}; nproc honours it)"
  echo "nproc --all: $(nproc --all)"
  echo "cgroup cpu.max: $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo n/a)"
  echo "affinity: $(taskset -p $$ | sed 's/.*: //')"
  lscpu | grep -E "Model name|^CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|L1d|L2|L3"
  echo "compiler: $(g++ --version | head -1)"
  echo "loadavg before: $(cat /proc/loadavg)"
  echo "cgroup throttling before: $(grep -E 'nr_throttled|throttled_usec' /sys/fs/cgroup/cpu.stat | tr '\n' ' ')"
} > env.txt
# correctness gate first
./bfd fuzz 200000 20261203 >> "$OUT"
# main grid: C = 32768, N in {1e5, 1e6, 5e6}; plus C = 1024 at N = 1e6.
# Pass 1: default OpenMP wait policy (idle threads spin).  With 16 spinning threads the process exceeds the
#         14-CPU cgroup quota and is throttled, so 16-thread rows of this pass are an artefact (kept, labelled).
./bfd grid "$OUT" 1e5,1e6,5e6 32768 all 1,2,4,8,16 3
./bfd grid "$OUT" 1e6 1024 all 1,2,4,8,16 3
# Pass 2: OMP_WAIT_POLICY=passive (idle threads sleep; no throttling).  ref_set skipped (already timed).
OMP_WAIT_POLICY=passive ./bfd grid "$OUT" 1e5,1e6,5e6 32768 all 1,2,4,8,16 3 0
OMP_WAIT_POLICY=passive ./bfd grid "$OUT" 1e6 1024 all 1,2,4,8,16 3 0
# small-N table, single thread
for d in uniform_1_C uniform_1_C2 uniform_C4_C2 few50 zipf; do
  ./bfd small "$OUT" $d 32768 16,64,256,1024,2048,4096,8192,16384,32768 400 4
done
echo "loadavg after: $(cat /proc/loadavg)" >> env.txt
echo "cgroup throttling after: $(grep -E 'nr_throttled|throttled_usec' /sys/fs/cgroup/cpu.stat | tr '\n' ' ')" >> env.txt
grep -c . "$OUT"
