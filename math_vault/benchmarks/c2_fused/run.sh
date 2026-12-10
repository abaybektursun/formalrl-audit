#!/usr/bin/env bash
# Build + verify + micro-benchmark the C2 fused kernel (<= 2 threads, each benchmark process < 60 s).
set -euo pipefail
cd "$(dirname "$0")"
exec python3 run_bench.py
