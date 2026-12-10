#!/usr/bin/env bash
# Build the G2 BFD benchmark binary.  Exact flags are recorded in RESULTS.md.
set -euo pipefail
cd "$(dirname "$0")"
CXX=${CXX:-g++}
FLAGS="-O3 -march=native -std=c++17 -fopenmp -Wall -Wextra"
echo "$CXX $FLAGS bfd.cpp -o bfd"
$CXX $FLAGS bfd.cpp -o bfd
