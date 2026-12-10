#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.elan/bin:$PATH"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== [1/3] Running lake build ==="
T0=$(date +%s%3N)
lake build
T1=$(date +%s%3N)
echo "lake build completed in $((T1 - T0)) ms"

echo "=== [2/3] Running static hygiene grep ==="
FORBIDDEN_REGEX='(\bsorry\b|\badmit\b|\baxiom[[:space:]]|\bunsafe\b|\bpartial\b|implemented_by|native_decide|ofReduceBool|trustCompiler|sorryAx)'
if grep -rnE "$FORBIDDEN_REGEX" Halo.lean Halo/; then
  echo "HYGIENE FAIL: forbidden token detected!"
  exit 1
fi
echo "HYGIENE PASS: zero forbidden tokens in Halo.lean and Halo/"

echo "=== [3/3] Running spec match & axiom audit ==="
lake env lean Halo/Audit/CheckSpecs.lean
echo "=== ALL VERIFICATION GATES PASSED ==="
