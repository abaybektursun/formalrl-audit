#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== [1/3] Running lake build ==="
T0=$(date +%s%3N)
lake build MathCert MathCert.Audit.AxiomCheck
T1=$(date +%s%3N)
echo "lake build completed in $((T1 - T0)) ms"

echo "=== [2/3] Running static hygiene grep ==="
FORBIDDEN_REGEX='(\bsorry\b|\badmit\b|\baxiom[[:space:]]|\bunsafe\b|\bpartial\b|implemented_by|native_decide|ofReduceBool|trustCompiler|sorryAx)'
if grep -rnE "$FORBIDDEN_REGEX" MathCert.lean MathCert/Statements MathCert/Proofs; then
  echo "HYGIENE FAIL: forbidden token detected!"
  exit 1
fi
echo "HYGIENE PASS: zero forbidden tokens in MathCert.lean, Statements, and Proofs"

echo "=== [3/3] Running spec match & axiom audit ==="
lake env lean MathCert/Audit/CheckSpecs.lean
echo "=== ALL VERIFICATION GATES PASSED ==="
