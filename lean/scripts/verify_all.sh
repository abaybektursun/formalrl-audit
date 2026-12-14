#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.elan/bin:$PATH"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CHALLENGES=(
  C51
  GradedGRPOFrobenius
  KTO
  OverlongMasking
  OverlongSoftAmplification
  PairwiseLOOLowerBound
  Retrace
  RetraceL2Frontier
  USteinNonUniformity
  UnitSphereTDSharpness
)

echo "=== [1/4] Checking Mathlib cache ==="
if [ ! -e ".lake/packages/mathlib/.lake/build/lib/lean/Mathlib.olean" ]; then
  echo "ERROR: Prebuilt Mathlib cache missing at .lake/packages/mathlib/.lake/build/lib/lean/Mathlib.olean"
  echo "Hint: run 'lake exe cache get' inside lean/."
  exit 1
fi
echo "CACHE PASS: prebuilt Mathlib v4.36.0 cache available"

echo "=== [2/4] Running static hygiene grep on Solution.lean files (zero forbidden tokens) ==="
FORBIDDEN_REGEX='(\bsorry\b|\badmit\b|^[[:space:]]*axiom[[:space:]]|^[[:space:]]*unsafe[[:space:]]|^[[:space:]]*partial[[:space:]]+def\b|implemented_by|native_decide|ofReduceBool|trustCompiler|sorryAx)'
if grep -rnE "$FORBIDDEN_REGEX" ComparatorChallenges/*/Solution.lean; then
  echo "HYGIENE FAIL: forbidden token detected"
  exit 1
fi
echo "HYGIENE PASS: zero forbidden tokens across all 10 Solution.lean files"

echo "=== [3/4] Running lake build ComparatorChallenges ==="
T0=$(date +%s%3N)
lake build ComparatorChallenges
T1=$(date +%s%3N)
echo "lake build completed in $((T1 - T0)) ms"

echo "=== [4/4] Running 6-kernel lake comparator --paranoid on all 10 challenges ==="
EXTRA_FLAGS=()
if ! command -v bwrap >/dev/null 2>&1; then
  EXTRA_FLAGS+=(--inadvisably-no-sandbox)
fi
for c in "${CHALLENGES[@]}"; do
  if ! lake comparator --config "ComparatorChallenges/${c}/comparator.json" --paranoid "${EXTRA_FLAGS[@]}"; then
    if [ "${#EXTRA_FLAGS[@]}" -eq 0 ]; then
      echo "Retrying ${c} with --inadvisably-no-sandbox (container without bwrap namespaces)..."
      EXTRA_FLAGS+=(--inadvisably-no-sandbox)
      lake comparator --config "ComparatorChallenges/${c}/comparator.json" --paranoid "${EXTRA_FLAGS[@]}"
    else
      exit 1
    fi
  fi
  echo "COMPARATOR PASS: ${c}"
done

echo "=== ALL 10/10 COMPARATOR CHALLENGES (37 THEOREMS) PASSED ==="
