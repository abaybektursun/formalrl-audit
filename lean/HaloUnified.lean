-- Wave 1: 15 Formal Theorems (THM-E9, THM-H2, THM-G3, THM-B9 H100 Dominance, THM-A1 §8.6 Prop B)
import HaloUnified.Wave1.Core.E9
import HaloUnified.Wave1.Statements.E9
import HaloUnified.Wave1.Proofs.E9
import HaloUnified.Wave1.Core.H2
import HaloUnified.Wave1.Statements.H2
import HaloUnified.Wave1.Proofs.H2
import HaloUnified.Wave1.Core.G3
import HaloUnified.Wave1.Statements.G3
import HaloUnified.Wave1.Proofs.G3
import HaloUnified.Wave1.Core.B9
import HaloUnified.Wave1.Statements.B9
import HaloUnified.Wave1.Proofs.B9
import HaloUnified.Wave1.Core.A1
import HaloUnified.Wave1.Statements.A1
import HaloUnified.Wave1.Proofs.A1

-- Wave 2: 19 Formal Theorems (THM-G2+G4, THM-D1, THM-B9, THM-B1, THM-A1)
import HaloUnified.Wave2.Statements.P1_BinPacking
import HaloUnified.Wave2.Proofs.P1_BinPacking
import HaloUnified.Wave2.Statements.P2_DivergenceMonoids
import HaloUnified.Wave2.Proofs.P2_DivergenceMonoids
import HaloUnified.Wave2.Statements.P3_TruncatingAccum
import HaloUnified.Wave2.Proofs.P3_TruncatingAccum
import HaloUnified.Wave2.Statements.P4_MinimaxPolar
import HaloUnified.Wave2.Proofs.P4_MinimaxPolar
import HaloUnified.Wave2.Statements.P5_TwoProductRounding
import HaloUnified.Wave2.Proofs.P5_TwoProductRounding

-- Wave 3: 15 Formal Theorems (THM-C2, THM-E3, THM-E11, THM-D3, THM-B2)
import HaloUnified.Wave3.Statements.Q1_QuantizedTieFlip
import HaloUnified.Wave3.Proofs.Q1_QuantizedTieFlip
import HaloUnified.Wave3.Statements.Q2_ReweightedScoreFields
import HaloUnified.Wave3.Proofs.Q2_ReweightedScoreFields
import HaloUnified.Wave3.Statements.Q3_ShrinkageImpossibility
import HaloUnified.Wave3.Proofs.Q3_ShrinkageImpossibility
import HaloUnified.Wave3.Statements.Q4_ShardedDivergenceProtocols
import HaloUnified.Wave3.Proofs.Q4_ShardedDivergenceProtocols
import HaloUnified.Wave3.Statements.Q5_ShiftedGramPolar
import HaloUnified.Wave3.Proofs.Q5_ShiftedGramPolar

-- Wave 4: 74 Formal Theorems (Quantization-Induced Curl + THM-H10 SR, Universal Pfaffian GRPO Contact Form + GAP-L1, P1 End-to-End Bridge + 3x3 Matrix Error Monoid)
import HaloUnified.Wave4.QuantCurl.Core
import HaloUnified.Wave4.QuantCurl.W4_1a_BinaryExact
import HaloUnified.Wave4.QuantCurl.W4_1b_BF16GradedCurl
import HaloUnified.Wave4.QuantCurl.W4_1c_BF16Frobenius
import HaloUnified.Wave4.QuantCurl.W4_1d_KeyedSR
import HaloUnified.Wave4.GRPOContact.Core
import HaloUnified.Wave4.GRPOContact.W4_2a_GradedGRPOContactForm
import HaloUnified.Wave4.GRPOContact.W4_2b_BinaryGRPOExactMiracle
import HaloUnified.Wave4.GRPOContact.W4_2c_UniversalSymmetricRLVRExactness
import HaloUnified.Wave4.GRPOContact.W4_3_PolynomialLengthPrice
import HaloUnified.Wave4.BridgeAndMonoid.P1_EndToEndBridge
import HaloUnified.Wave4.BridgeAndMonoid.MatrixErrorPropagationMonoid

-- Wave 5: 97 Formal Theorems (Live-in-Halo Families: THM-B3, THM-D2, THM-D7, THM-F1 [opens Family F], THM-E2, THM-G1)
import HaloUnified.Wave5.THMB3.Core
import HaloUnified.Wave5.THMB3.B3_1_ReducedPolarEquivalenceAndNullInvariance
import HaloUnified.Wave5.THMB3.B3_2_NaivePostProjectionSpectralDegradation
import HaloUnified.Wave5.THMB3.B3_3_AmbientZeroRepulsionObstruction
import HaloUnified.Wave5.THMB3.B3_4_SSTPreservingSVDSoupingAndErasureCliff
import HaloUnified.Wave5.THMD2D7.D2_1_UniversalBucketLowerBound
import HaloUnified.Wave5.THMD2D7.D2_2_SimultaneousWaterFillingKKTOptimality
import HaloUnified.Wave5.THMD2D7.D7_1_CenteredExcessMassEntropyMonoid
import HaloUnified.Wave5.THMD2D7.D7_2_GronwallEntropyStability
import HaloUnified.Wave5.THMF1.F1_1_PostNormDiskVsPreNormRefutation
import HaloUnified.Wave5.THMF1.F1_4_DiscreteDuhamelPassUntyingLaw
import HaloUnified.Wave5.THME2.Core
import HaloUnified.Wave5.THME2.E2_1_InclusiveSubtreeMeanWeightBias
import HaloUnified.Wave5.THMG1.Core
import HaloUnified.Wave5.THMG1.G1_1_TimelinePeakMemoryLemma

-- Wave 5B: 66 Formal Theorems (Air-Gapped Fable 5.2 Pure-Math Completion of THM-G1, THM-E2, THM-F1)
import HaloUnified.Wave5.FablePureMath.R1_Core
import HaloUnified.Wave5.FablePureMath.R1_MonotoneScheduleOptimality
import HaloUnified.Wave5.FablePureMath.R1_StateCountAndDrift
import HaloUnified.Wave5.FablePureMath.R2_Core
import HaloUnified.Wave5.FablePureMath.R2_LogWeightedScoreCurl
import HaloUnified.Wave5.FablePureMath.R2_QuadraticSignReversal
import HaloUnified.Wave5.FablePureMath.R2_EntropyGradientIdentity
import HaloUnified.Wave5.FablePureMath.R3_TerminalImpossibility
import HaloUnified.Wave5.FablePureMath.R3_ThreeDepthMinimax

-- Wave 6: 24 Formal Theorems (Air-Gapped Fable 5.2 FormalRL-Audit Wave A: THM-E5 Zeng/EBPO, DAPO, GSPO, DPO/IPO, Nota & Thomas)
import HaloUnified.Wave6.W6_1_CrossContextShrinkageOutlier
import HaloUnified.Wave6.W6_2_DynamicFilteringSelectionCurl
import HaloUnified.Wave6.W6_3_GeometricMeanRatioJensenBias
import HaloUnified.Wave6.W6_4_LogisticMarginCollapseVsQuadratic
import HaloUnified.Wave6.W6_5_DiscountedChainNonExactCurl

-- Wave 7: 30 Formal Theorems (Air-Gapped Fable 5.2: Dr. GRPO, REINFORCE++/VAPO, IPO, Fair Cast Edge, BPO, TIS/MIS/CISPO)
import HaloUnified.Wave7.W7_1_WeightedMeanAndBesselScaling
import HaloUnified.Wave7.W7_2_GlobalBatchWhiteningAndMixtureShift
import HaloUnified.Wave7.W7_3_QuadraticPairwiseSupportShift
import HaloUnified.Wave7.W7_4_DyadicBinadeEdgeAsymmetry
import HaloUnified.Wave7.W7_5_RetrospectiveSelectionBias
import HaloUnified.Wave7.W7_6_MaskedRatioBiasAndPositiveDrift

-- Wave 8: 33 Formal Theorems (Air-Gapped Fable 5.2: Tier 2 RLHF — InstructGPT/BT, KTO, SimPO, ORPO, Nash-MD, DPO Razin)
import HaloUnified.Wave8.W8_1_CyclicTournamentAndGibbsMax
import HaloUnified.Wave8.W8_2_AsymmetricSigmoidUtilityObstructions
import HaloUnified.Wave8.W8_3_LengthDividedPartitionObstruction
import HaloUnified.Wave8.W8_4_LogOddsBoundarySingularity
import HaloUnified.Wave8.W8_5_ZeroSumSaddleVsCyclicReplicator
import HaloUnified.Wave8.W8_6_LinearEmbeddingLikelihoodDisplacement

-- Wave 9: 37 Formal Theorems (Air-Gapped Fable 5.2: Tier 1 Classic Canon — REINFORCE, NPG, TRPO, GAE, PPO, SAC, IMPALA/V-trace)
import HaloUnified.Wave9.W9_1_VariableHorizonScoreAndBaseline
import HaloUnified.Wave9.W9_2_MetricSteepestAscentAndDiscountBias
import HaloUnified.Wave9.W9_3_PerformanceDiffAndMeanKLObstruction
import HaloUnified.Wave9.W9_4_ExponentialTDTelescopingAndTimeoutBias
import HaloUnified.Wave9.W9_5_ClippedSurrogateUnboundedAndDrop
import HaloUnified.Wave9.W9_6_SoftBackupContractionAndTanhSingularity
import HaloUnified.Wave9.W9_7_TruncatedImportanceContractionAndShift

-- Wave 10: 22 Flagship Theorems (Air-Gapped Fable 5.2: Submersion Pullback, Universal Binary + G=3,4 Bessel GRPO Frobenius, B=2 ALP Frobenius, Literal ExGRPO Mixed-Group IS Bias)
import HaloUnified.Wave10.W10_1_SubmersionPullbackObstruction
import HaloUnified.Wave10.W10_2_GeneralGroupBesselStdFrobenius
import HaloUnified.Wave10.W10_3_MultiContextBilinearFrobenius
import HaloUnified.Wave10.W10_4_LiteralMixedGroupISBias

-- Unified Audit Infrastructure
import HaloUnified.Audit.AxiomCheck
