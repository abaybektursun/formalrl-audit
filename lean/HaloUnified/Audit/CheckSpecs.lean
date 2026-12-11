import HaloUnified
import HaloUnified.Audit.AxiomCheck

open HaloUnified.Audit

namespace HaloUnified.Audit.CheckSpecs

/-! ### 1. Kernel Type-Checking Witness (`example : Spec := Proof`) for All 49 Theorems -/

-- Wave 1 (15 Theorems)
example : HaloUnified.Wave1.Statements.E9.E9_TheoremLP_Spec :=
  HaloUnified.Wave1.Proofs.E9.E9_TheoremLP
example : HaloUnified.Wave1.Statements.E9.E9_NaiveFieldExpectation_Spec :=
  HaloUnified.Wave1.Proofs.E9.E9_NaiveFieldExpectation
example : HaloUnified.Wave1.Statements.E9.E9_NonExactOneForm_Spec :=
  HaloUnified.Wave1.Proofs.E9.E9_NonExactOneForm
example : HaloUnified.Wave1.Statements.E9.E9_ConcreteWitness_Spec :=
  HaloUnified.Wave1.Proofs.E9.E9_ConcreteWitness
example : HaloUnified.Wave1.Statements.H2.H2_NearestGridInhabited_Spec :=
  HaloUnified.Wave1.Proofs.H2.H2_NearestGridInhabited
example : HaloUnified.Wave1.Statements.H2.H2_PhaseTransition_Spec :=
  HaloUnified.Wave1.Proofs.H2.H2_PhaseTransition
example : HaloUnified.Wave1.Statements.H2.H2_Claim1_Spec :=
  HaloUnified.Wave1.Proofs.H2.H2_Claim1
example : HaloUnified.Wave1.Statements.H2.H2_Claim2b_Spec :=
  HaloUnified.Wave1.Proofs.H2.H2_Claim2b
example : HaloUnified.Wave1.Statements.H2.H2_Claim3a_Spec :=
  HaloUnified.Wave1.Proofs.H2.H2_Claim3a
example : HaloUnified.Wave1.Statements.G3.G3_Claim5_DoubleBufferingRefutation_Spec :=
  HaloUnified.Wave1.Proofs.G3.G3_Claim5_DoubleBufferingRefutation
example : HaloUnified.Wave1.Statements.G3.G3_Claim1_NonFifoRefutation_Spec :=
  HaloUnified.Wave1.Proofs.G3.G3_Claim1_NonFifoRefutation
example : HaloUnified.Wave1.Statements.G3.G3_Claim7_UnimodalityRefutation_Spec :=
  HaloUnified.Wave1.Proofs.G3.G3_Claim7_UnimodalityRefutation
example : HaloUnified.Wave1.Statements.G3.G3_Claim3_BarrierDecomp_Spec :=
  HaloUnified.Wave1.Proofs.G3.G3_Claim3_BarrierDecomp
example : HaloUnified.Wave1.Statements.B9.B9_H100PromDominance_Spec :=
  HaloUnified.Wave1.Proofs.B9.B9_H100PromDominance
example : HaloUnified.Wave1.Statements.A1.A1_PropB_Sterbenz_Spec :=
  HaloUnified.Wave1.Proofs.A1.A1_PropB_Sterbenz

-- Wave 2 (19 Theorems)
example : HaloUnified.Wave2.Statements.P1.P1_HalvingLemma_Spec :=
  HaloUnified.Wave2.Proofs.P1.P1_HalvingLemma
example : HaloUnified.Wave2.Statements.P1.P1_RunSweepEquiv_Spec :=
  HaloUnified.Wave2.Proofs.P1.P1_RunSweepEquiv
example : HaloUnified.Wave2.Statements.P1.P1_RecordBound_Spec :=
  HaloUnified.Wave2.Proofs.P1.P1_RecordBound
example : HaloUnified.Wave2.Statements.P1.P1_PhaseSplitEquiv_Spec :=
  HaloUnified.Wave2.Proofs.P1.P1_PhaseSplitEquiv
example : HaloUnified.Wave2.Statements.P2.P2_ForwardMonoidIdentities_Spec :=
  HaloUnified.Wave2.Proofs.P2.P2_ForwardMonoidIdentities
example : HaloUnified.Wave2.Statements.P2.P2_JSDNonNegativeTwoPass_Spec :=
  HaloUnified.Wave2.Proofs.P2.P2_JSDNonNegativeTwoPass
example : HaloUnified.Wave2.Statements.P2.P2_JSDShiftStationarity_Spec :=
  HaloUnified.Wave2.Proofs.P2.P2_JSDShiftStationarity
example : HaloUnified.Wave2.Statements.P2.P2_JSDRationalLinearIndependence_Spec :=
  HaloUnified.Wave2.Proofs.P2.P2_JSDRationalLinearIndependence
example : HaloUnified.Wave2.Statements.P2.P2_PilotIdentity_Spec :=
  HaloUnified.Wave2.Proofs.P2.P2_PilotIdentity
example : HaloUnified.Wave2.Statements.P3.P3_ProfileConstants_Spec :=
  HaloUnified.Wave2.Proofs.P3.P3_ProfileConstants
example : HaloUnified.Wave2.Statements.P3.P3_Lemma1_OneBlock_Spec :=
  HaloUnified.Wave2.Proofs.P3.P3_Lemma1_OneBlock
example : HaloUnified.Wave2.Statements.P3.P3_Thm2_ChainBound_Spec :=
  HaloUnified.Wave2.Proofs.P3.P3_Thm2_ChainBound
example : HaloUnified.Wave2.Statements.P3.P3_LemmaT_PromotedIndex_Spec :=
  HaloUnified.Wave2.Proofs.P3.P3_LemmaT_PromotedIndex
example : HaloUnified.Wave2.Statements.P4.P4_KKTGlobalOptimality_Spec :=
  HaloUnified.Wave2.Proofs.P4.P4_KKTGlobalOptimality
example : HaloUnified.Wave2.Statements.P4.P4_StandardStallAndHorizon_Spec :=
  HaloUnified.Wave2.Proofs.P4.P4_StandardStallAndHorizon
example : HaloUnified.Wave2.Statements.P4.P4_CentredQuadraticFloor_Spec :=
  HaloUnified.Wave2.Proofs.P4.P4_CentredQuadraticFloor
example : HaloUnified.Wave2.Statements.P5.P5_HiLoImpossibility_Spec :=
  HaloUnified.Wave2.Proofs.P5.P5_HiLoImpossibility
example : HaloUnified.Wave2.Statements.P5.P5_SterbenzExact_Spec :=
  HaloUnified.Wave2.Proofs.P5.P5_SterbenzExact
example : HaloUnified.Wave2.Statements.P5.P5_PropB_TightBound_Spec :=
  HaloUnified.Wave2.Proofs.P5.P5_PropB_TightBound

-- Wave 3 (15 Theorems)
example : HaloUnified.Wave3.Statements.Q1.Q1_BlockScaleRoundingClassification_Spec :=
  HaloUnified.Wave3.Proofs.Q1.Q1_BlockScaleRoundingClassification
example : HaloUnified.Wave3.Statements.Q1.Q1_VoronoiMidpointTieFlip_Spec :=
  HaloUnified.Wave3.Proofs.Q1.Q1_VoronoiMidpointTieFlip
example : HaloUnified.Wave3.Statements.Q1.Q1_ThinBilinearContractionOptimality_Spec :=
  HaloUnified.Wave3.Proofs.Q1.Q1_ThinBilinearContractionOptimality
example : HaloUnified.Wave3.Statements.Q2.Q2_GatedReweightingPotential_Spec :=
  HaloUnified.Wave3.Proofs.Q2.Q2_GatedReweightingPotential
example : HaloUnified.Wave3.Statements.Q2.Q2_CovarianceGateReversal_Spec :=
  HaloUnified.Wave3.Proofs.Q2.Q2_CovarianceGateReversal
example : HaloUnified.Wave3.Statements.Q2.Q2_TruncationFrontierAndGuardImpossibility_Spec :=
  HaloUnified.Wave3.Proofs.Q2.Q2_TruncationFrontierAndGuardImpossibility
example : HaloUnified.Wave3.Statements.Q3.Q3_BLUPExactUnbiasednessAndRiskDecomposition_Spec :=
  HaloUnified.Wave3.Proofs.Q3.Q3_BLUPExactUnbiasednessAndRiskDecomposition
example : HaloUnified.Wave3.Statements.Q3.Q3_UniformShrinkageImpossibility_Spec :=
  HaloUnified.Wave3.Proofs.Q3.Q3_UniformShrinkageImpossibility
example : HaloUnified.Wave3.Statements.Q3.Q3_RadixFutureLeakageBias_Spec :=
  HaloUnified.Wave3.Proofs.Q3.Q3_RadixFutureLeakageBias
example : HaloUnified.Wave3.Statements.Q4.Q4_UniversalTwoRoundFDivergence_Spec :=
  HaloUnified.Wave3.Proofs.Q4.Q4_UniversalTwoRoundFDivergence
example : HaloUnified.Wave3.Statements.Q4.Q4_AbelsonAndMultiRoundRankLowerBound_Spec :=
  HaloUnified.Wave3.Proofs.Q4.Q4_AbelsonAndMultiRoundRankLowerBound
example : HaloUnified.Wave3.Statements.Q4.Q4_PointwiseRankFourAndStackedSeparation_Spec :=
  HaloUnified.Wave3.Proofs.Q4.Q4_PointwiseRankFourAndStackedSeparation
example : HaloUnified.Wave3.Statements.Q5.Q5_OptimalCenteredShiftRatio_Spec :=
  HaloUnified.Wave3.Proofs.Q5.Q5_OptimalCenteredShiftRatio
example : HaloUnified.Wave3.Statements.Q5.Q5_CommutantLowerBound_Spec :=
  HaloUnified.Wave3.Proofs.Q5.Q5_CommutantLowerBound
example : HaloUnified.Wave3.Statements.Q5.Q5_GramPerturbationAndCertifiability_Spec :=
  HaloUnified.Wave3.Proofs.Q5.Q5_GramPerturbationAndCertifiability

/-! ### 2. Automated `Meta.isDefEq` Spec Audit + `Lean.collectAxioms` Whitelist Audit (49/49) -/

def allTheoremPairs : List (Lean.Name × Lean.Name) := [
  -- Wave 1 (15)
  (``HaloUnified.Wave1.Proofs.E9.E9_TheoremLP,                        ``HaloUnified.Wave1.Statements.E9.E9_TheoremLP_Spec),
  (``HaloUnified.Wave1.Proofs.E9.E9_NaiveFieldExpectation,            ``HaloUnified.Wave1.Statements.E9.E9_NaiveFieldExpectation_Spec),
  (``HaloUnified.Wave1.Proofs.E9.E9_NonExactOneForm,                  ``HaloUnified.Wave1.Statements.E9.E9_NonExactOneForm_Spec),
  (``HaloUnified.Wave1.Proofs.E9.E9_ConcreteWitness,                  ``HaloUnified.Wave1.Statements.E9.E9_ConcreteWitness_Spec),
  (``HaloUnified.Wave1.Proofs.H2.H2_NearestGridInhabited,             ``HaloUnified.Wave1.Statements.H2.H2_NearestGridInhabited_Spec),
  (``HaloUnified.Wave1.Proofs.H2.H2_PhaseTransition,                  ``HaloUnified.Wave1.Statements.H2.H2_PhaseTransition_Spec),
  (``HaloUnified.Wave1.Proofs.H2.H2_Claim1,                           ``HaloUnified.Wave1.Statements.H2.H2_Claim1_Spec),
  (``HaloUnified.Wave1.Proofs.H2.H2_Claim2b,                          ``HaloUnified.Wave1.Statements.H2.H2_Claim2b_Spec),
  (``HaloUnified.Wave1.Proofs.H2.H2_Claim3a,                          ``HaloUnified.Wave1.Statements.H2.H2_Claim3a_Spec),
  (``HaloUnified.Wave1.Proofs.G3.G3_Claim5_DoubleBufferingRefutation, ``HaloUnified.Wave1.Statements.G3.G3_Claim5_DoubleBufferingRefutation_Spec),
  (``HaloUnified.Wave1.Proofs.G3.G3_Claim1_NonFifoRefutation,         ``HaloUnified.Wave1.Statements.G3.G3_Claim1_NonFifoRefutation_Spec),
  (``HaloUnified.Wave1.Proofs.G3.G3_Claim7_UnimodalityRefutation,     ``HaloUnified.Wave1.Statements.G3.G3_Claim7_UnimodalityRefutation_Spec),
  (``HaloUnified.Wave1.Proofs.G3.G3_Claim3_BarrierDecomp,             ``HaloUnified.Wave1.Statements.G3.G3_Claim3_BarrierDecomp_Spec),
  (``HaloUnified.Wave1.Proofs.B9.B9_H100PromDominance,                ``HaloUnified.Wave1.Statements.B9.B9_H100PromDominance_Spec),
  (``HaloUnified.Wave1.Proofs.A1.A1_PropB_Sterbenz,                   ``HaloUnified.Wave1.Statements.A1.A1_PropB_Sterbenz_Spec),
  -- Wave 2 (19)
  (``HaloUnified.Wave2.Proofs.P1.P1_HalvingLemma,                     ``HaloUnified.Wave2.Statements.P1.P1_HalvingLemma_Spec),
  (``HaloUnified.Wave2.Proofs.P1.P1_RunSweepEquiv,                    ``HaloUnified.Wave2.Statements.P1.P1_RunSweepEquiv_Spec),
  (``HaloUnified.Wave2.Proofs.P1.P1_RecordBound,                      ``HaloUnified.Wave2.Statements.P1.P1_RecordBound_Spec),
  (``HaloUnified.Wave2.Proofs.P1.P1_PhaseSplitEquiv,                  ``HaloUnified.Wave2.Statements.P1.P1_PhaseSplitEquiv_Spec),
  (``HaloUnified.Wave2.Proofs.P2.P2_ForwardMonoidIdentities,          ``HaloUnified.Wave2.Statements.P2.P2_ForwardMonoidIdentities_Spec),
  (``HaloUnified.Wave2.Proofs.P2.P2_JSDNonNegativeTwoPass,            ``HaloUnified.Wave2.Statements.P2.P2_JSDNonNegativeTwoPass_Spec),
  (``HaloUnified.Wave2.Proofs.P2.P2_JSDShiftStationarity,             ``HaloUnified.Wave2.Statements.P2.P2_JSDShiftStationarity_Spec),
  (``HaloUnified.Wave2.Proofs.P2.P2_JSDRationalLinearIndependence,    ``HaloUnified.Wave2.Statements.P2.P2_JSDRationalLinearIndependence_Spec),
  (``HaloUnified.Wave2.Proofs.P2.P2_PilotIdentity,                    ``HaloUnified.Wave2.Statements.P2.P2_PilotIdentity_Spec),
  (``HaloUnified.Wave2.Proofs.P3.P3_ProfileConstants,                 ``HaloUnified.Wave2.Statements.P3.P3_ProfileConstants_Spec),
  (``HaloUnified.Wave2.Proofs.P3.P3_Lemma1_OneBlock,                  ``HaloUnified.Wave2.Statements.P3.P3_Lemma1_OneBlock_Spec),
  (``HaloUnified.Wave2.Proofs.P3.P3_Thm2_ChainBound,                  ``HaloUnified.Wave2.Statements.P3.P3_Thm2_ChainBound_Spec),
  (``HaloUnified.Wave2.Proofs.P3.P3_LemmaT_PromotedIndex,             ``HaloUnified.Wave2.Statements.P3.P3_LemmaT_PromotedIndex_Spec),
  (``HaloUnified.Wave2.Proofs.P4.P4_KKTGlobalOptimality,              ``HaloUnified.Wave2.Statements.P4.P4_KKTGlobalOptimality_Spec),
  (``HaloUnified.Wave2.Proofs.P4.P4_StandardStallAndHorizon,          ``HaloUnified.Wave2.Statements.P4.P4_StandardStallAndHorizon_Spec),
  (``HaloUnified.Wave2.Proofs.P4.P4_CentredQuadraticFloor,            ``HaloUnified.Wave2.Statements.P4.P4_CentredQuadraticFloor_Spec),
  (``HaloUnified.Wave2.Proofs.P5.P5_HiLoImpossibility,                ``HaloUnified.Wave2.Statements.P5.P5_HiLoImpossibility_Spec),
  (``HaloUnified.Wave2.Proofs.P5.P5_SterbenzExact,                    ``HaloUnified.Wave2.Statements.P5.P5_SterbenzExact_Spec),
  (``HaloUnified.Wave2.Proofs.P5.P5_PropB_TightBound,                 ``HaloUnified.Wave2.Statements.P5.P5_PropB_TightBound_Spec),
  -- Wave 3 (15)
  (``HaloUnified.Wave3.Proofs.Q1.Q1_BlockScaleRoundingClassification,            ``HaloUnified.Wave3.Statements.Q1.Q1_BlockScaleRoundingClassification_Spec),
  (``HaloUnified.Wave3.Proofs.Q1.Q1_VoronoiMidpointTieFlip,                      ``HaloUnified.Wave3.Statements.Q1.Q1_VoronoiMidpointTieFlip_Spec),
  (``HaloUnified.Wave3.Proofs.Q1.Q1_ThinBilinearContractionOptimality,           ``HaloUnified.Wave3.Statements.Q1.Q1_ThinBilinearContractionOptimality_Spec),
  (``HaloUnified.Wave3.Proofs.Q2.Q2_GatedReweightingPotential,                   ``HaloUnified.Wave3.Statements.Q2.Q2_GatedReweightingPotential_Spec),
  (``HaloUnified.Wave3.Proofs.Q2.Q2_CovarianceGateReversal,                      ``HaloUnified.Wave3.Statements.Q2.Q2_CovarianceGateReversal_Spec),
  (``HaloUnified.Wave3.Proofs.Q2.Q2_TruncationFrontierAndGuardImpossibility,     ``HaloUnified.Wave3.Statements.Q2.Q2_TruncationFrontierAndGuardImpossibility_Spec),
  (``HaloUnified.Wave3.Proofs.Q3.Q3_BLUPExactUnbiasednessAndRiskDecomposition,   ``HaloUnified.Wave3.Statements.Q3.Q3_BLUPExactUnbiasednessAndRiskDecomposition_Spec),
  (``HaloUnified.Wave3.Proofs.Q3.Q3_UniformShrinkageImpossibility,               ``HaloUnified.Wave3.Statements.Q3.Q3_UniformShrinkageImpossibility_Spec),
  (``HaloUnified.Wave3.Proofs.Q3.Q3_RadixFutureLeakageBias,                      ``HaloUnified.Wave3.Statements.Q3.Q3_RadixFutureLeakageBias_Spec),
  (``HaloUnified.Wave3.Proofs.Q4.Q4_UniversalTwoRoundFDivergence,                ``HaloUnified.Wave3.Statements.Q4.Q4_UniversalTwoRoundFDivergence_Spec),
  (``HaloUnified.Wave3.Proofs.Q4.Q4_AbelsonAndMultiRoundRankLowerBound,          ``HaloUnified.Wave3.Statements.Q4.Q4_AbelsonAndMultiRoundRankLowerBound_Spec),
  (``HaloUnified.Wave3.Proofs.Q4.Q4_PointwiseRankFourAndStackedSeparation,       ``HaloUnified.Wave3.Statements.Q4.Q4_PointwiseRankFourAndStackedSeparation_Spec),
  (``HaloUnified.Wave3.Proofs.Q5.Q5_OptimalCenteredShiftRatio,                   ``HaloUnified.Wave3.Statements.Q5.Q5_OptimalCenteredShiftRatio_Spec),
  (``HaloUnified.Wave3.Proofs.Q5.Q5_CommutantLowerBound,                         ``HaloUnified.Wave3.Statements.Q5.Q5_CommutantLowerBound_Spec),
  (``HaloUnified.Wave3.Proofs.Q5.Q5_GramPerturbationAndCertifiability,           ``HaloUnified.Wave3.Statements.Q5.Q5_GramPerturbationAndCertifiability_Spec)
]

def wave4And5Theorems : List Lean.Name := [
  ``Wave4QuantCurl.expectedGroupGrad_quantLOO,
  ``Wave4QuantCurl.expectedGroupGrad_loo_exact,
  ``Wave4QuantCurl.schwarz_nonexact_obstruction,
  ``Wave4QuantCurl.pullback_2d_curl,
  ``Wave4QuantCurl.frobenius_no_integrating_factor,
  ``Wave4QuantCurl.rn8_spec,
  ``Wave4QuantCurl.rn8_zero,
  ``Wave4QuantCurl.rn8_neg,
  ``Wave4QuantCurl.isRNE8_third,
  ``Wave4QuantCurl.W4_1a_GeneralBinaryLOOQuantExact,
  ``Wave4QuantCurl.W4_1a_Fin2LOOQuantExact,
  ``Wave4QuantCurl.W4_1a_BinaryLOOQuantExact,
  ``Wave4QuantCurl.q3Num_isRNE8,
  ``Wave4QuantCurl.W4_1b_BF16RTNGradedCurlObstruction,
  ``Wave4QuantCurl.W4_1b_rn8_GradedCurlObstruction,
  ``Wave4QuantCurl.q4Num_isRNE8,
  ``Wave4QuantCurl.W4_1c_BF16RTNFrobeniusNonIntegrable,
  ``Wave4QuantCurl.W4_1c_rn8_FrobeniusNonIntegrable,
  ``Wave4QuantCurl.onSubgrid_fp32_to_bf16,
  ``Wave4QuantCurl.W4_1d_THM_H10_SRUnbiased,
  ``Wave4QuantCurl.W4_1d_KeyedSRRestoresExactGradient,
  ``Wave4QuantCurl.W4_1d_KeyedSRZeroCurl,
  ``Wave4GRPOContact.zero_curl_of_exact,
  ``Wave4GRPOContact.nonExact_of_nonzero_curl,
  ``Wave4GRPOContact.no_integrating_factor_of_nonzero_frobenius,
  ``Wave4GRPOContact.skew4_frobenius_eq_neg_two_pfaffian,
  ``Wave4GRPOContact.W4_2a_GradedGRPOContactFormTheorem,
  ``Wave4GRPOContact.W4_2a_PositiveEpsWitness,
  ``Wave4GRPOContact.W4_2a_UniversalRegularizedGRPOContactTheorem,
  ``Wave4GRPOContact.W4_2b_BinaryGRPO2ExactMiracle,
  ``Wave4GRPOContact.W4_2b_BinaryGRPO2ExactMiracle_epsZero,
  ``Wave4GRPOContact.W4_2b_BinaryGRPO3ExactMiracle,
  ``Wave4GRPOContact.W4_2b_BinaryGRPO2ZeroCurlOnSimplex,
  ``Wave4GRPOContact.W4_2c_UniversalGroupPotentialExactness,
  ``Wave4GRPOContact.W4_2c_UniversalSymmetricRLVRExactness,
  ``Wave4GRPOContact.W4_2c_G2_ExactEquivalence,
  ``Wave4GRPOContact.W4_2c_G2_LocalToGlobalEquivalence,
  ``Wave4GRPOContact.W4_3_PolynomialLengthPrice_general,
  ``Wave4GRPOContact.W4_3_PolynomialLengthPrice_GAPL1,
  ``Wave4GRPOContact.W4_3_PolynomialLengthPrice_LOO_Corollary,
  ``Wave4GRPOContact.W4_3_deg1_recovers_THM_E9,
  ``Wave4BridgeAndMonoid.P1Bridge.P1_OneRunExpandBridge,
  ``Wave4BridgeAndMonoid.P1Bridge.P1_OneRunExpandBridge_expandState,
  ``Wave4BridgeAndMonoid.P1Bridge.P1_ISRunAllExpandBridge,
  ``Wave4BridgeAndMonoid.P1Bridge.P1_EndToEndPhaseSplitEqualsRefBFD,
  ``Wave4BridgeAndMonoid.P1Bridge.P1_RecordBound_Tight,
  ``Wave4BridgeAndMonoid.ErrorMonoid.ErrorTriplet.Phi_comp,
  ``Wave4BridgeAndMonoid.ErrorMonoid.ErrorTriplet.Phi_id,
  ``Wave4BridgeAndMonoid.ErrorMonoid.ErrorTriplet.Phi_injective,
  ``Wave4BridgeAndMonoid.ErrorMonoid.ErrorTriplet.Phi_injective_nonneg,
  ``Wave4BridgeAndMonoid.ErrorMonoid.ErrorTriplet.comp_assoc,
  ``Wave4BridgeAndMonoid.ErrorMonoid.ErrorTriplet.id_comp,
  ``Wave4BridgeAndMonoid.ErrorMonoid.ErrorTriplet.comp_id,
  ``Wave4BridgeAndMonoid.ErrorMonoid.ErrorTriplet.PhiHom_injective,
  ``Wave4BridgeAndMonoid.ErrorMonoid.ErrorTriplet.PhiHomValid_injective,
  ``Wave4BridgeAndMonoid.ErrorMonoid.ErrorTriplet.Phi_mulVec,
  ``Wave4BridgeAndMonoid.ErrorMonoid.ErrorTriplet.pow_eq_sum,
  ``Wave4BridgeAndMonoid.ErrorMonoid.ErrorTriplet.Phi_pow_sum,
  ``Wave4BridgeAndMonoid.ErrorMonoid.ErrorTriplet.Phi_pow_one,
  ``Wave4BridgeAndMonoid.ErrorMonoid.ErrorTriplet.Phi_pow_ne_one,
  ``Wave4BridgeAndMonoid.ErrorMonoid.ErrorTriplet.Phi_pow_nonneg_ne_one,
  ``Wave4BridgeAndMonoid.ErrorMonoid.ErrorTriplet.unit_lipschitz_rtn_vs_sr,
  ``Wave4BridgeAndMonoid.ErrorMonoid.propagator_bug_strict_underestimate,
  ``Wave4BridgeAndMonoid.ErrorMonoid.propagator_bug_contractive_overestimate,
  ``Wave4BridgeAndMonoid.ErrorMonoid.propagator_bug_unit_exact,
  ``Wave4BridgeAndMonoid.ErrorMonoid.propagator_bug_inkling2_variance_ratio,
  ``Wave4BridgeAndMonoid.ErrorMonoid.propagator_bug_inkling2_exact_ratio,
  ``Wave4BridgeAndMonoid.ErrorMonoid.propagator_bug_inkling2_underestimate_gt_67pct,
  ``Wave4BridgeAndMonoid.ErrorMonoid.FiniteProb.mse_eq_sq_exp_add_var,
  ``Wave4BridgeAndMonoid.ErrorMonoid.FiniteProb.exp_mul_eq_zero_of_cond_mean_zero,
  ``Wave4BridgeAndMonoid.ErrorMonoid.FiniteProb.mse_composition_orthogonal,
  ``Wave4BridgeAndMonoid.ErrorMonoid.FiniteProb.mse_composition_cond_mean_zero,
  ``Wave4BridgeAndMonoid.ErrorMonoid.FiniteProb.mse_composition_affine_uncorrelated,
  ``Wave4BridgeAndMonoid.ErrorMonoid.FiniteProb.mse_composition_nonlinear_rectification_counterexample,
  ``Wave5THMB3.B3_1a_ProjectionAlgebra,
  ``Wave5THMB3.oddMonomial_doubleProj,
  ``Wave5THMB3.B3_1b_OddPolyIntertwining,
  ``Wave5THMB3.B3_1b_QuinticChainIntertwining,
  ``Wave5THMB3.posSemidef_eq_of_sq_eq_sq,
  ``Wave5THMB3.canonicalPolarFactor_unique,
  ``Wave5THMB3.canonicalPolarFactor_doubleProj_isSSTNulled,
  ``Wave5THMB3.B3_1c_CanonicalPolarEquivalence,
  ``Wave5THMB3.B3_1c_RightPolarPreservation,
  ``Wave5THMB3.B3_1c_LeftPolarPreservation,
  ``Wave5THMB3.B3_2a_RowOrthonormalPostProjDegradation,
  ``Wave5THMB3.B3_2a_ColOrthonormalPostProjDegradation,
  ``Wave5THMB3.B3_2b_TwoByTwoRotationDegradation,
  ``Wave5THMB3.B3_2c_BlockDiagonalSpectralDegradation,
  ``Wave5THMB3.B3_3a_GeneralZeroRepulsion,
  ``Wave5THMB3.B3_3b_NewtonSchulzRepulsion,
  ``Wave5THMB3.B3_3c_QuinticMuonRepulsion,
  ``Wave5THMB3.B3_3d_MatrixAmbientZeroRepulsion,
  ``Wave5THMB3.B3_4a_LinearSoupSSTInvariance,
  ``Wave5THMB3.B3_4a_FiniteSoupSSTInvariance,
  ``Wave5THMB3.B3_4a_ColRowProjectionSSTInvariance,
  ``Wave5THMB3.B3_4a_TruncatedSVDSSTInvariance,
  ``Wave5THMB3.B3_4a_SoupTruncatedSVDSSTInvariance,
  ``Wave5THMB3.B3_4b_BiOrthogonalRank1ErasureCliff,
  ``Wave5THMB3.B3_4c_BiOrthogonalRankRErasureCliff,
  ``Wave5THMB3.B3_4d_SharedSubspaceRank1Exactness,
  ``Wave5THMB3.B3_4d_SharedSubspaceRankRExactness,
  ``Wave5THMD2D7.D2_1_UniversalBucketLowerBound,
  ``Wave5THMD2D7.D2_1_UniversalBucketLowerBound_dual,
  ``Wave5THMD2D7.D2_1_FullTopKPlusOneBucketDPI,
  ``Wave5THMD2D7.D2_1_StrictConvexEqualityIff,
  ``Wave5THMD2D7.D2_1_KLChainRule,
  ``Wave5THMD2D7.D2_2_SimultaneousWaterFillingKKTOptimality,
  ``Wave5THMD2D7.D2_2_SimultaneousWaterFillingKKTOptimality_dual,
  ``Wave5THMD2D7.D2_2_WaterFillingUniqueMinimizer,
  ``Wave5THMD2D7.D2_2_WaterFillingExistence,
  ``Wave5THMD2D7.D2_2_CertifiedLowerBoundChain,
  ``Wave5THMD2D7.D2_2_ConcreteSimultaneousMinimizer,
  ``Wave5THMD2D7.D7_1_CenteredEntropyMonoid_assoc_comm,
  ``Wave5THMD2D7.D7_1_CenteredExcessMassEntropyMonoid,
  ``Wave5THMD2D7.GuardedEntropyState.D7_1_ShardPartitionInvariance,
  ``Wave5THMD2D7.D7_2_SoftmaxRatioStability,
  ``Wave5THMD2D7.shannonEntropy_softmax_pos,
  ``Wave5THMD2D7.D7_2_ExpectedAbsDeviationLeTwoEntropy,
  ``Wave5THMD2D7.D7_2_EntropyDirectionalDeriv,
  ``Wave5THMD2D7.D7_2_GronwallEntropyStability,
  ``Wave5THMD2D7.D7_2_FullStabilitySuite,
  ``Wave5THMD2D7.D7_2_Log1pRelativeStability,
  ``Wave5THMF1.F1_1.postNorm_fixedPoint_iff,
  ``Wave5THMF1.F1_1.postNorm_antipodal_of_lt_neg_one,
  ``Wave5THMF1.F1_1.postNorm_disk_iff,
  ``Wave5THMF1.F1_1.postNorm_disk_subset_halfplane,
  ``Wave5THMF1.F1_1.postNorm_contraction_unique_fixedPoint,
  ``Wave5THMF1.F1_1.postNorm_tangentMode_gnomonic_step,
  ``Wave5THMF1.F1_1.postNorm_sphere3_exact_contraction,
  ``Wave5THMF1.F1_1.preNorm_projected_euler,
  ``Wave5THMF1.F1_1.preNorm_gamma_ratio_law,
  ``Wave5THMF1.F1_1.preNorm_nested_disk_iff,
  ``Wave5THMF1.F1_1.preNorm_disk_nested,
  ``Wave5THMF1.F1_1.preNorm_disk_union_eq_halfplane,
  ``Wave5THMF1.F1_1.kill_F1_prenorm_algebraic_not_geometric,
  ``Wave5THMF1.F1_1.kill_F1_prenorm_converges_outside_postNorm_disk,
  ``Wave5THMF1.F1_1.kill_F1_prenorm_expands_with_small_jacobian,
  ``Wave5THMF1.F1_1.kill_F1_prenorm_finite_depth_amplification,
  ``Wave5THMF1.F1_4.discrete_duhamel_bound,
  ``Wave5THMF1.F1_4.tied_loop_duhamel_bound,
  ``Wave5THMF1.F1_4.duhamelLeverage_closed_form,
  ``Wave5THMF1.F1_4.duhamelLeverage_one,
  ``Wave5THMF1.F1_4.tied_loop_exact_attainment,
  ``Wave5THMF1.F1_4.untied_last_pass_bound,
  ``Wave5THMF1.F1_4.inkling2_mimimo_leverage_collapse,
  ``Wave5THMF1.F1_4.contractive_fixedPoint_sensitivity,
  ``Wave5THMF1.F1_4.kantorovich_parameter_blowup,
  ``Wave5THME2.wG_eq_geom_sum,
  ``Wave5THME2.wG_eq_horner_sum,
  ``Wave5THME2.wG_one,
  ``Wave5THME2.wG_nonneg,
  ``Wave5THME2.wG_pos,
  ``Wave5THME2.wG_le_root,
  ``Wave5THME2.wG_lt_one,
  ``Wave5THME2.wG_strictMono,
  ``Wave5THME2.wG_le_linear,
  ``Wave5THME2.wG_tendsto_zero,
  ``Wave5THME2.inclusive_eq_bessel_loo,
  ``Wave5THME2.E2_1_InclusiveSubtreeMeanSingleConditional,
  ``Wave5THME2.E2_1_InclusiveSubtreeMeanWeightBias,
  ``Wave5THME2.E2_1_LOOSubtreeMeanUnbiased,
  ``Wave5THME2.E2_1_PrefixFactorizedStratumScoreZero,
  ``Wave5THME2.E2_1_SharedParamSignFlip,
  ``Wave5THMG1.formulaPeak_eq_max_fwd_bwd,
  ``Wave5THMG1.timeline_peak_lemma,
  ``Wave5THMG1.timeline_feasible_iff_prefix_constraints,
  ``Wave5THMG1.timeline_peak_phase_dependent,
  ``Wave5THMG1.prefixMemAt_thresholdSchedule,
  ``Wave5THMG1.homogeneous_threshold_peak_closed_form,
  ``Wave5THMG1.kill_G1_K8_drop_a_ge_m,
  ``Wave5THMG1.kill_G1_K8_drop_phase_free_U
]

#eval checkSpecMatches allTheoremPairs
def fableWave5BTheorems : List Lean.Name := [
  ``PureMathWave5.R1.choiceRank_lt_three,
  ``PureMathWave5.R1.choiceRank_injective,
  ``PureMathWave5.R1.prefixMemAt_succ_fin,
  ``PureMathWave5.R1.prefixMemAt_full,
  ``PureMathWave5.R1.prefixMemAt_mono,
  ``PureMathWave5.R1.swapSchedule_of_ne,
  ``PureMathWave5.R1.totalCost_swap,
  ``PureMathWave5.R1.totalError_swap,
  ``PureMathWave5.R1.sameClassCounts_swap,
  ``PureMathWave5.R1.prefixMemAt_swap,
  ``PureMathWave5.R1.exchange_feasible_H2,
  ``PureMathWave5.R1.exchange_feasible_H2',
  ``PureMathWave5.R1.exchange_feasible_tie_H2,
  ``PureMathWave5.R1.classInvCount_swap_lt,
  ``PureMathWave5.R1.monotone_mem_dominance_H2,
  ``PureMathWave5.R1.monotone_mem_dominance_H2',
  ``PureMathWave5.R1.orderedRQX_of_strict_m_H3,
  ``PureMathWave5.R1.monotone_threshold_RQX_dominance,
  ``PureMathWave5.R1.exists_optimal_monotone_threshold,
  ``PureMathWave5.R1.counterexample_R1_K2_reference,
  ``PureMathWave5.R1.counterexample_R1_K2_strict_cost,
  ``PureMathWave5.R1.counterexample_R1_K1_without_H3,
  ``PureMathWave5.R1.counterexample_R1_K3_without_H1,
  ``PureMathWave5.R1.R1_2_ThresholdPairCard,
  ``PureMathWave5.R1.R1_2_ChooseTwoFormula,
  ``PureMathWave5.R1.R1_3_IndependentRmsLtCoherentSum,
  ``PureMathWave5.R2.expectedGroupGrad_excl_baseline_exact,
  ``PureMathWave5.R2.expectedGroupGrad_loo_exact,
  ``PureMathWave5.R2.schwarz_nonexact_obstruction,
  ``PureMathWave5.R2.schwarz_zero_curl,
  ``PureMathWave5.R2.R2_1_NegLogProbGroupExpectation,
  ``PureMathWave5.R2.R2_1_NegLogProbSignG2Expectation,
  ``PureMathWave5.R2.R2_1_PredictiveEntropyGroupExpectation,
  ``PureMathWave5.R2.negLogProbShapedField_eq_exact_sub_JdH,
  ``PureMathWave5.R2.R2_1_NegLogProbShapingNonExactCurl,
  ``PureMathWave5.R2.R2_1_PredictiveEntropyNonExactCurl,
  ``PureMathWave5.R2.expSimplex3_dH_wedge_dJ,
  ``PureMathWave5.R2.R2_1_ExpSimplex3ExactCurlFormula,
  ``PureMathWave5.R2.R2_1_ConcreteK3ExpFamilyNonExact,
  ``PureMathWave5.R2.R2_1_ExpSimplex3UniversalNoPotential,
  ``PureMathWave5.R2.R2_2_NegLogProbG2ClosedForm,
  ``PureMathWave5.R2.R2_2_NegLogProbAlphaCritCharacterization,
  ``PureMathWave5.R2.R2_2_NegLogProbG2Counterexample,
  ``PureMathWave5.R2.R2_2_NegLogProbG2UnboundedBelowK3,
  ``PureMathWave5.R2.R2_2_NegLogProbG2K2AlwaysAscent,
  ``PureMathWave5.R2.shannonEntropy_le_log_card,
  ``PureMathWave5.R2.kappaG_le_max,
  ``PureMathWave5.R2.R2_2_VariantPSharpAlphaCrit,
  ``PureMathWave5.R2.R2_3_ShannonEntropyFderiv,
  ``PureMathWave5.R2.R2_3_EntropyRegularizedFderiv,
  ``PureMathWave5.R3_Term.terminalOnly_divergent_extrapolation_and_fixedPoint,
  ``PureMathWave5.R3_Term.terminalOnly_bounded_init_still_diverges_expansive,
  ``PureMathWave5.R3_Term.counterexample_R3_terminal_only_sphere_maximal_diameter,
  ``PureMathWave5.R3_Term.counterexample_R3_terminal_only_affine_any_angle,
  ``PureMathWave5.R3_Term.counterexample_R3_two_consecutive_depths_not_stable,
  ``PureMathWave5.R3_Term.counterexample_R3_visited_lyapunov_not_sufficient,
  ``PureMathWave5.R3_Mini.twoDepth_extrapolation_upper,
  ``PureMathWave5.R3_Mini.twoDepth_weighted_minimax,
  ``PureMathWave5.R3_Mini.twoDepth_exact_attainment,
  ``PureMathWave5.R3_Mini.threeDepth_k1_sos_certificate,
  ``PureMathWave5.R3_Mini.threeDepth_k1_upper_bound,
  ``PureMathWave5.R3_Mini.threeDepth_even_k_upper_bound,
  ``PureMathWave5.R3_Mini.threeDepth_planar_similarity_exact_attainment,
  ``PureMathWave5.R3_Mini.threeDepth_strictly_beats_twoDepth,
  ``PureMathWave5.R3_Mini.threeDepth_strictly_beats_twoDepth_all_k,
  ``PureMathWave5.R3_Mini.threeDepth_beats_twoDepth_concrete
]

def fableWave6Theorems : List Lean.Name := [
  ``PureMathWave6.M1.M1_1_OutlierExcessClosedForm,
  ``PureMathWave6.M1.M1_2_OutlierExcessStrictPos,
  ``PureMathWave6.M1.M1_3_UnboundedRiskRatio,
  ``PureMathWave6.M1.M1_4_ConcreteFiveXRegression,
  ``PureMathWave6.M1.M1_5_ZeroWeightFallbackZeroExcess,
  ``PureMathWave6.M2.M2_1_FilteredPotentialDeriv,
  ``PureMathWave6.M2.M2_2_FilteredDirectionReversesSumAscent,
  ``PureMathWave6.M2.M2_3_SharedDenomNoC2Potential,
  ``PureMathWave6.M3.M3_1_TemperedRatioStrictSubNormalized,
  ``PureMathWave6.M3.M3_2_ConcreteRationalWitnessL2,
  ``PureMathWave6.M3.M3_3_ClippedRootExponentialExpansion,
  ``PureMathWave6.M3.M3_4_ClippedRootUnboundedInLength,
  ``PureMathWave6.M4.M4_1_LogisticStrictlyPositive,
  ``PureMathWave6.M4.M4_2_LogisticStrictlyDecreasing,
  ``PureMathWave6.M4.M4_3_LogisticNoFiniteMinimizer,
  ``PureMathWave6.M4.M4_4_LogisticInfimumZero,
  ``PureMathWave6.M4.M4_5_LogisticDerivStrictNeg,
  ``PureMathWave6.M4.M4_6_QuadUniqueGlobalMin,
  ``PureMathWave6.M4.M4_7_QuadOvershootDerivStrictPos,
  ``PureMathWave6.M5.M5_1_SigBounds,
  ``PureMathWave6.M5.M5_2_SigDeriv,
  ``PureMathWave6.M5.M5_3_ExactCurlFormula,
  ``PureMathWave6.M5.M5_4_CurlOriginValue,
  ``PureMathWave6.M5.M5_5_UniversalNoC2Potential
]

def fableWave7To9Theorems : List Lean.Name := [
  ``PureMathWave7.M1.M1_1_InverseLengthWrongDrift,
  ``PureMathWave7.M1.M1_2_InclusiveMeanBesselFactor,
  ``PureMathWave7.M1.M1_3_VariableGroupSizeWeightDistortion,
  ``PureMathWave7.M1.M1_3b_ConcreteVariableGroupSignReversal,
  ``PureMathWave7.M1.M1_4_ConstantDivisorUnbiased,
  ``PureMathWave7.M1.M1_5_AdaptiveStoppingWeightStrictAnti,
  ``PureMathWave7.M2.M2_1_UniformBinaryWhiteningZeroCurl,
  ``PureMathWave7.M2.M2_2_HeterogeneousScaleExactCurl,
  ``PureMathWave7.M2.M2_3_UniversalHeterogeneousCurlStrictNeg,
  ``PureMathWave7.M2.M2_4_BatchWhiteningNoC2Potential,
  ``PureMathWave7.M2.M2_5_AuxiliaryLogBarrierInteriorStationary,
  ``PureMathWave7.M2.M2_6_DecoupledTwoStepMismatch,
  ``PureMathWave7.M3.M3_1_TransitiveCoboundaryWeightInvariance,
  ``PureMathWave7.M3.M3_2_CyclicUniformUniqueMin,
  ``PureMathWave7.M3.M3_3_CyclicShiftedWeightUniqueMin,
  ``PureMathWave7.M3.M3_4_MissingPairNonUniqueness,
  ``PureMathWave7.M4.M4_1_BinadeEdgeAsymmetricHalfWidths,
  ``PureMathWave7.M4.M4_2_BinadeEdgeDeadzoneThreeQuarters,
  ``PureMathWave7.M4.M4_3_BinadeEdgeZeroMeanNegativeDrift,
  ``PureMathWave7.M4.M4_4_BinadeEdgeDriftStrictNeg,
  ``PureMathWave7.M4.M4_5_RandomizedRoundingZeroEdgeDrift,
  ``PureMathWave7.M5.M5_1_FullSetPairingExact,
  ``PureMathWave7.M5.M5_2_BinaryTwoOutcomeAccidentalProportional,
  ``PureMathWave7.M5.M5_3_ThreeOutcomeRetrospectiveSignReversal,
  ``PureMathWave7.M5.M5_4_InversePropensityRepair,
  ``PureMathWave7.M6.M6_1_TwoSidedMaskExpectation,
  ``PureMathWave7.M6.M6_2_TwoSidedMaskStrictSignReversal,
  ``PureMathWave7.M6.M6_3_AsymmetricPositiveBranchNegKLDeriv,
  ``PureMathWave7.M6.M6_4_StepClippedProductExceedsSingle,
  ``PureMathWave7.M6.M6_5_OnPolicyMaskExact,
  ``PureMathWave8.M1.M1_1_LogisticScoreStrictTransitivity,
  ``PureMathWave8.M1.M1_2_CyclicTournamentNoScalarModel,
  ``PureMathWave8.M1.M1_3_LogisticOddsProductUnity,
  ``PureMathWave8.M1.M1_4_FiniteKLNonnegAndZeroIff,
  ``PureMathWave8.M1.M1_5_KLRegularizedTiltingUniqueMax,
  ``PureMathWave8.M1.M1_6_ProxyOveroptimizationWitness,
  ``PureMathWave8.M2.M2_1_SigmoidReflectionCollapse,
  ``PureMathWave8.M2.M2_2_ImbalancedWeightsNoFiniteMinimizer,
  ``PureMathWave8.M2.M2_3_StoppedReferenceNonzeroCurl,
  ``PureMathWave8.M2.M2_4_StoppedReferenceNoC2Potential,
  ``PureMathWave8.M2.M2_5_FullDerivCrossCoupling,
  ``PureMathWave8.M3.M3_1_EqualLengthPartitionCancellation,
  ``PureMathWave8.M3.M3_2_UnequalLengthPartitionResidual,
  ``PureMathWave8.M3.M3_3_UnequalLengthResidualNonzero,
  ``PureMathWave8.M3.M3_4_ReferenceFreeStrictMonotoneOnUnitInterval,
  ``PureMathWave8.M3.M3_5_NoConstantScaleInvariance,
  ``PureMathWave8.M4.M4_1_LogOddsDeriv,
  ``PureMathWave8.M4.M4_2_PairLossDerivU1,
  ``PureMathWave8.M4.M4_3_PairLossDerivU2,
  ``PureMathWave8.M4.M4_4_NegativeBoundaryBlowup,
  ``PureMathWave8.M4.M4_5_NearTieSymmetricBlowup,
  ``PureMathWave8.M4.M4_6_MonolithicDerivStrictlyLessNegOne,
  ``PureMathWave8.M5.M5_1_SkewSymmetricZeroDiagonal,
  ``PureMathWave8.M5.M5_2_RegularizedSaddleUniqueness,
  ``PureMathWave8.M5.M5_3_ReplicatorExactCurl,
  ``PureMathWave8.M5.M5_4_ReplicatorNoC2Potential,
  ``PureMathWave8.M5.M5_5_ReplicatorConservedVolume,
  ``PureMathWave8.M5.M5_6_UnregularizedNonConvergence,
  ``PureMathWave8.M6.M6_1_ExpProb3DerivZero,
  ``PureMathWave8.M6.M6_2_OneDimDisplacementWitness,
  ``PureMathWave8.M6.M6_3_UnitNormPythagoreanWitness,
  ``PureMathWave8.M6.M6_4_FiniteStepStrictDisplacement,
  ``PureMathWave8.M6.M6_5_OrthonormalFeaturesImmune,
  ``PureMathWave9.M1.M1_1_FinitePathScoreUnbiased,
  ``PureMathWave9.M1.M1_2_IndependentCenterInvariance,
  ``PureMathWave9.M1.M1_3_EndogenousLengthCenterBias,
  ``PureMathWave9.M1.M1_4_ScoreNormOptimalCenterDecomposition,
  ``PureMathWave9.M1.M1_5_BernoulliOptimalVsMeanCenterWitness,
  ``PureMathWave9.M2.M2_1_SPD2x2CauchySchwarz,
  ``PureMathWave9.M2.M2_2_MetricStepLinearReparamInvariance,
  ``PureMathWave9.M2.M2_3_TwoStageDiscountedVsUndiscountedGap,
  ``PureMathWave9.M2.M2_4_UndiscountedNaturalStepSignReversal,
  ``PureMathWave9.M2.M2_5_BoundaryInformationSingularity,
  ``PureMathWave9.M3.M3_1_ResolventPerformanceDifference,
  ``PureMathWave9.M3.M3_2_SurrogateGapFromOccupancyL1,
  ``PureMathWave9.M3.M3_3_TrustRegionMonotonicLowerBound,
  ``PureMathWave9.M3.M3_4_BernoulliPinskerLowerBound,
  ``PureMathWave9.M3.M3_5_MeanKLBreaksMonotonicity,
  ``PureMathWave9.M3.M3_6_MaxToMeanKLRatioUnbounded,
  ``PureMathWave9.M4.M4_1_TelescopingAtLambdaOne,
  ``PureMathWave9.M4.M4_2_GeneralLambdaBiasIdentity,
  ``PureMathWave9.M4.M4_3_HorizonZeroingExactBias,
  ``PureMathWave9.M4.M4_4_TwoStepImperfectValueField,
  ``PureMathWave9.M4.M4_5_ImperfectValueSignReversal,
  ``PureMathWave9.M5.M5_1_SingleStateClippedUpperBound,
  ``PureMathWave9.M5.M5_2_ClipTermAtRatioOne,
  ``PureMathWave9.M5.M5_3_UniversalUnboundedRatio,
  ``PureMathWave9.M5.M5_4_ClippedPositivePlateauZeroDeriv,
  ``PureMathWave9.M5.M5_5_TwoStateStrictValueDrop,
  ``PureMathWave9.M5.M5_6_RollbackSlopeRestoresUpperBound,
  ``PureMathWave9.M6.M6_1_LSEInfNormNonExpansive,
  ``PureMathWave9.M6.M6_2_SoftBackupGammaContraction,
  ``PureMathWave9.M6.M6_3_TanhDerivAndPosJacobian,
  ``PureMathWave9.M6.M6_4_TanhLogDetSoftplusIdentity,
  ``PureMathWave9.M6.M6_5_TanhBoundarySingularity,
  ``PureMathWave9.M7.M7_1_TruncatedWeightMassLossIdentity,
  ``PureMathWave9.M7.M7_2_OneStepTruncatedBackupContraction,
  ``PureMathWave9.M7.M7_3_FixedPointEqualsShiftedDistribution,
  ``PureMathWave9.M7.M7_4_ShiftedFixedPointBiasWitness,
  ``PureMathWave9.M7.M7_5_UnclippedExactRecovery
]

def fableWave10Theorems : List Lean.Name := [
  ``PureMathWave10.M1.M1_1_PullbackExteriorDerivEq,
  ``PureMathWave10.M1.M1_2_PullbackFrobeniusEq,
  ``PureMathWave10.M1.M1_3_SubmersionTransfersNoC2Potential,
  ``PureMathWave10.M1.M1_4_SubmersionTransfersNoIntegratingFactor,
  ``PureMathWave10.M1.M1_5_ExpSimplexMapSurjective,
  ``PureMathWave10.M1.M1_6_ExpSimplexTransfersFrobeniusObstruction,
  ``PureMathWave10.M2.M2_1_UniversalBinaryExactPotential,
  ``PureMathWave10.M2.M2_1_StdNormalizedBinaryExact,
  ``PureMathWave10.M2.M2_2_SampleStd3ExactFrobeniusValue,
  ``PureMathWave10.M2.M2_3_SampleStd3FrobeniusStrictlyNegative,
  ``PureMathWave10.M2.M2_4_SampleStd3NoPotentialOrIntegratingFactor,
  ``PureMathWave10.M2.M2_5_SampleStd4FrobeniusStrictlyNegative,
  ``PureMathWave10.M2.M2_6_SampleStd4NoPotentialOrIntegratingFactor,
  ``PureMathWave10.M3.M3_1_TwoContextNaiveExactValuesAtZero,
  ``PureMathWave10.M3.M3_2_TwoContextNaiveExactFrobenius,
  ``PureMathWave10.M3.M3_3_TwoContextNaiveUniversalNoPotentialOrIntegratingFactor,
  ``PureMathWave10.M3.M3_4_TwoContextExactPotentialGlobal,
  ``PureMathWave10.M4.M4_1_MixedGroupExactBiasIdentity,
  ``PureMathWave10.M4.M4_2_MixedGroupExactISSignReversalWitness,
  ``PureMathWave10.M4.M4_3_FilteredMeanOnlyBinaryTilt,
  ``PureMathWave10.M4.M4_4_FilteredMeanOnlyGradedNonCollinear,
  ``PureMathWave10.M4.M4_5_DecoupledBaselineExactUnbiased
]

#eval auditTheorems ((allTheoremPairs.map Prod.fst) ++ wave4And5Theorems ++ fableWave5BTheorems ++ fableWave6Theorems ++ fableWave7To9Theorems ++ fableWave10Theorems)

end HaloUnified.Audit.CheckSpecs
