import MathCert
import MathCert.Audit.AxiomCheck

open MathCert.Audit

#eval checkSpecMatches [
  (``MathCert.Proofs.P1.P1_HalvingLemma,               ``MathCert.Statements.P1.P1_HalvingLemma_Spec),
  (``MathCert.Proofs.P1.P1_RunSweepEquiv,              ``MathCert.Statements.P1.P1_RunSweepEquiv_Spec),
  (``MathCert.Proofs.P1.P1_RecordBound,                ``MathCert.Statements.P1.P1_RecordBound_Spec),
  (``MathCert.Proofs.P1.P1_PhaseSplitEquiv,            ``MathCert.Statements.P1.P1_PhaseSplitEquiv_Spec),
  (``MathCert.Proofs.P2.P2_ForwardMonoidIdentities,    ``MathCert.Statements.P2.P2_ForwardMonoidIdentities_Spec),
  (``MathCert.Proofs.P2.P2_JSDNonNegativeTwoPass,      ``MathCert.Statements.P2.P2_JSDNonNegativeTwoPass_Spec),
  (``MathCert.Proofs.P2.P2_JSDShiftStationarity,       ``MathCert.Statements.P2.P2_JSDShiftStationarity_Spec),
  (``MathCert.Proofs.P2.P2_JSDRationalLinearIndependence, ``MathCert.Statements.P2.P2_JSDRationalLinearIndependence_Spec),
  (``MathCert.Proofs.P2.P2_PilotIdentity,              ``MathCert.Statements.P2.P2_PilotIdentity_Spec),
  (``MathCert.Proofs.P3.P3_ProfileConstants,           ``MathCert.Statements.P3.P3_ProfileConstants_Spec),
  (``MathCert.Proofs.P3.P3_Lemma1_OneBlock,            ``MathCert.Statements.P3.P3_Lemma1_OneBlock_Spec),
  (``MathCert.Proofs.P3.P3_Thm2_ChainBound,            ``MathCert.Statements.P3.P3_Thm2_ChainBound_Spec),
  (``MathCert.Proofs.P3.P3_LemmaT_PromotedIndex,       ``MathCert.Statements.P3.P3_LemmaT_PromotedIndex_Spec),
  (``MathCert.Proofs.P4.P4_KKTGlobalOptimality,        ``MathCert.Statements.P4.P4_KKTGlobalOptimality_Spec),
  (``MathCert.Proofs.P4.P4_StandardStallAndHorizon,    ``MathCert.Statements.P4.P4_StandardStallAndHorizon_Spec),
  (``MathCert.Proofs.P4.P4_CentredQuadraticFloor,      ``MathCert.Statements.P4.P4_CentredQuadraticFloor_Spec),
  (``MathCert.Proofs.P5.P5_HiLoImpossibility,          ``MathCert.Statements.P5.P5_HiLoImpossibility_Spec),
  (``MathCert.Proofs.P5.P5_SterbenzExact,              ``MathCert.Statements.P5.P5_SterbenzExact_Spec),
  (``MathCert.Proofs.P5.P5_PropB_TightBound,           ``MathCert.Statements.P5.P5_PropB_TightBound_Spec)
]

#eval auditTheorems [
  ``MathCert.Proofs.P1.P1_HalvingLemma,
  ``MathCert.Proofs.P1.P1_RunSweepEquiv,
  ``MathCert.Proofs.P1.P1_RecordBound,
  ``MathCert.Proofs.P1.P1_PhaseSplitEquiv,
  ``MathCert.Proofs.P2.P2_ForwardMonoidIdentities,
  ``MathCert.Proofs.P2.P2_JSDNonNegativeTwoPass,
  ``MathCert.Proofs.P2.P2_JSDShiftStationarity,
  ``MathCert.Proofs.P2.P2_JSDRationalLinearIndependence,
  ``MathCert.Proofs.P2.P2_PilotIdentity,
  ``MathCert.Proofs.P3.P3_ProfileConstants,
  ``MathCert.Proofs.P3.P3_Lemma1_OneBlock,
  ``MathCert.Proofs.P3.P3_Thm2_ChainBound,
  ``MathCert.Proofs.P3.P3_LemmaT_PromotedIndex,
  ``MathCert.Proofs.P4.P4_KKTGlobalOptimality,
  ``MathCert.Proofs.P4.P4_StandardStallAndHorizon,
  ``MathCert.Proofs.P4.P4_CentredQuadraticFloor,
  ``MathCert.Proofs.P5.P5_HiLoImpossibility,
  ``MathCert.Proofs.P5.P5_SterbenzExact,
  ``MathCert.Proofs.P5.P5_PropB_TightBound
]
