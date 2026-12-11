#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.elan/bin:$PATH"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== [1/5] Checking Mathlib cache ==="
if [ ! -e ".lake/packages/mathlib/.lake/build/lib/lean/Mathlib.olean" ]; then
  echo "ERROR: Prebuilt Mathlib cache missing at .lake/packages/mathlib/.lake/build/lib/lean/Mathlib.olean"
  echo "Hint: run 'lake exe cache get' inside lean/."
  exit 1
fi
echo "CACHE PASS: prebuilt Mathlib v4.36.0 cache available"

echo "=== [2/5] Running lake build HaloUnified ==="
T0=$(date +%s%3N)
lake build HaloUnified
T1=$(date +%s%3N)
echo "lake build completed in $((T1 - T0)) ms"

echo "=== [3/5] Running static hygiene grep (zero forbidden tokens) ==="
FORBIDDEN_REGEX='(\bsorry\b|\badmit\b|\baxiom[[:space:]]|\bunsafe\b|\bpartial\b|implemented_by|native_decide|ofReduceBool|trustCompiler|sorryAx)'
if grep -rnE "$FORBIDDEN_REGEX" HaloUnified.lean HaloUnified/Wave1 HaloUnified/Wave2 HaloUnified/Wave3 HaloUnified/Wave4 HaloUnified/Wave5 HaloUnified/Wave6 HaloUnified/Wave7 HaloUnified/Wave8 HaloUnified/Wave9 HaloUnified/Wave10; then
  echo "HYGIENE FAIL: forbidden token detected!"
  exit 1
fi
echo "HYGIENE PASS: zero forbidden tokens in HaloUnified.lean and Wave1/..Wave10/"

echo "=== [4/5] Running unified 432-theorem spec match & axiom audit ==="
AUDIT_OUT="$(lake env lean HaloUnified/Audit/CheckSpecs.lean 2>&1)"
echo "$AUDIT_OUT"

SPEC_PASS_COUNT="$(printf '%s\n' "$AUDIT_OUT" | grep -cE '(^|info: )SPEC PASS:' || true)"
AUDIT_PASS_COUNT="$(printf '%s\n' "$AUDIT_OUT" | grep -cE '(^|info: )AUDIT PASS:' || true)"
FAIL_COUNT="$(printf '%s\n' "$AUDIT_OUT" | grep -cE '(SPEC FAIL|AUDIT FAIL|(^|: )error:)' || true)"

echo "Summary: SPEC PASS = ${SPEC_PASS_COUNT}/49 (frozen Waves 1-3) | AUDIT PASS = ${AUDIT_PASS_COUNT}/432 (Waves 1-10) | FAIL = ${FAIL_COUNT}"
if [ "$SPEC_PASS_COUNT" -ne 49 ] || [ "$AUDIT_PASS_COUNT" -ne 432 ] || [ "$FAIL_COUNT" -ne 0 ]; then
  echo "VERIFICATION FAIL: expected 49/49 SPEC PASS, 432/432 AUDIT PASS, 0 FAIL"
  exit 1
fi

echo "=== [5/5] Running external C++ leanchecker on Waves 6-10 modules (28 modules) ==="
for mod in   HaloUnified.Wave6.W6_1_CrossContextShrinkageOutlier   HaloUnified.Wave6.W6_2_DynamicFilteringSelectionCurl   HaloUnified.Wave6.W6_3_GeometricMeanRatioJensenBias   HaloUnified.Wave6.W6_4_LogisticMarginCollapseVsQuadratic   HaloUnified.Wave6.W6_5_DiscountedChainNonExactCurl   HaloUnified.Wave7.W7_1_WeightedMeanAndBesselScaling   HaloUnified.Wave7.W7_2_GlobalBatchWhiteningAndMixtureShift   HaloUnified.Wave7.W7_3_QuadraticPairwiseSupportShift   HaloUnified.Wave7.W7_4_DyadicBinadeEdgeAsymmetry   HaloUnified.Wave7.W7_5_RetrospectiveSelectionBias   HaloUnified.Wave7.W7_6_MaskedRatioBiasAndPositiveDrift   HaloUnified.Wave8.W8_1_CyclicTournamentAndGibbsMax   HaloUnified.Wave8.W8_2_AsymmetricSigmoidUtilityObstructions   HaloUnified.Wave8.W8_3_LengthDividedPartitionObstruction   HaloUnified.Wave8.W8_4_LogOddsBoundarySingularity   HaloUnified.Wave8.W8_5_ZeroSumSaddleVsCyclicReplicator   HaloUnified.Wave8.W8_6_LinearEmbeddingLikelihoodDisplacement   HaloUnified.Wave9.W9_1_VariableHorizonScoreAndBaseline   HaloUnified.Wave9.W9_2_MetricSteepestAscentAndDiscountBias   HaloUnified.Wave9.W9_3_PerformanceDiffAndMeanKLObstruction   HaloUnified.Wave9.W9_4_ExponentialTDTelescopingAndTimeoutBias   HaloUnified.Wave9.W9_5_ClippedSurrogateUnboundedAndDrop   HaloUnified.Wave9.W9_6_SoftBackupContractionAndTanhSingularity   HaloUnified.Wave9.W9_7_TruncatedImportanceContractionAndShift   HaloUnified.Wave10.W10_1_SubmersionPullbackObstruction   HaloUnified.Wave10.W10_2_GeneralGroupBesselStdFrobenius   HaloUnified.Wave10.W10_3_MultiContextBilinearFrobenius   HaloUnified.Wave10.W10_4_LiteralMixedGroupISBias; do
  lake env leanchecker "$mod"
  echo "LEANCHECKER PASS: $mod"
done

echo "=== ALL 432/432 UNIFIED LEAN 4.36 VERIFICATION GATES PASSED ==="
