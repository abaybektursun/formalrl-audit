import Halo
import Lean

open Lean Elab Command Meta

namespace Halo.Audit.CheckSpecs

/-! ### 1. Exact definitional type match against frozen `Halo.Statements.*` specs -/

example : Halo.Statements.E9.E9_TheoremLP_Spec :=
  Halo.Proofs.E9.E9_TheoremLP

example : Halo.Statements.E9.E9_NaiveFieldExpectation_Spec :=
  Halo.Proofs.E9.E9_NaiveFieldExpectation

example : Halo.Statements.E9.E9_NonExactOneForm_Spec :=
  Halo.Proofs.E9.E9_NonExactOneForm

example : Halo.Statements.E9.E9_ConcreteWitness_Spec :=
  Halo.Proofs.E9.E9_ConcreteWitness

example : Halo.Statements.H2.H2_NearestGridInhabited_Spec :=
  Halo.Proofs.H2.H2_NearestGridInhabited

example : Halo.Statements.H2.H2_PhaseTransition_Spec :=
  Halo.Proofs.H2.H2_PhaseTransition

example : Halo.Statements.H2.H2_Claim1_Spec :=
  Halo.Proofs.H2.H2_Claim1

example : Halo.Statements.H2.H2_Claim2b_Spec :=
  Halo.Proofs.H2.H2_Claim2b

example : Halo.Statements.H2.H2_Claim3a_Spec :=
  Halo.Proofs.H2.H2_Claim3a

example : Halo.Statements.G3.G3_Claim5_DoubleBufferingRefutation_Spec :=
  Halo.Proofs.G3.G3_Claim5_DoubleBufferingRefutation

example : Halo.Statements.G3.G3_Claim1_NonFifoRefutation_Spec :=
  Halo.Proofs.G3.G3_Claim1_NonFifoRefutation

example : Halo.Statements.G3.G3_Claim7_UnimodalityRefutation_Spec :=
  Halo.Proofs.G3.G3_Claim7_UnimodalityRefutation

example : Halo.Statements.G3.G3_Claim3_BarrierDecomp_Spec :=
  Halo.Proofs.G3.G3_Claim3_BarrierDecomp

example : Halo.Statements.B9.B9_H100PromDominance_Spec :=
  Halo.Proofs.B9.B9_H100PromDominance

example : Halo.Statements.A1.A1_PropB_Sterbenz_Spec :=
  Halo.Proofs.A1.A1_PropB_Sterbenz

/-! ### 2. Automated `Lean.collectAxioms` + `isDefEq` anti-spec-gaming audit -/

def theoremRegistry : List (Name × Name) := [
  (``Halo.Proofs.E9.E9_TheoremLP, ``Halo.Statements.E9.E9_TheoremLP_Spec),
  (``Halo.Proofs.E9.E9_NaiveFieldExpectation, ``Halo.Statements.E9.E9_NaiveFieldExpectation_Spec),
  (``Halo.Proofs.E9.E9_NonExactOneForm, ``Halo.Statements.E9.E9_NonExactOneForm_Spec),
  (``Halo.Proofs.E9.E9_ConcreteWitness, ``Halo.Statements.E9.E9_ConcreteWitness_Spec),
  (``Halo.Proofs.H2.H2_NearestGridInhabited, ``Halo.Statements.H2.H2_NearestGridInhabited_Spec),
  (``Halo.Proofs.H2.H2_PhaseTransition, ``Halo.Statements.H2.H2_PhaseTransition_Spec),
  (``Halo.Proofs.H2.H2_Claim1, ``Halo.Statements.H2.H2_Claim1_Spec),
  (``Halo.Proofs.H2.H2_Claim2b, ``Halo.Statements.H2.H2_Claim2b_Spec),
  (``Halo.Proofs.H2.H2_Claim3a, ``Halo.Statements.H2.H2_Claim3a_Spec),
  (``Halo.Proofs.G3.G3_Claim5_DoubleBufferingRefutation, ``Halo.Statements.G3.G3_Claim5_DoubleBufferingRefutation_Spec),
  (``Halo.Proofs.G3.G3_Claim1_NonFifoRefutation, ``Halo.Statements.G3.G3_Claim1_NonFifoRefutation_Spec),
  (``Halo.Proofs.G3.G3_Claim7_UnimodalityRefutation, ``Halo.Statements.G3.G3_Claim7_UnimodalityRefutation_Spec),
  (``Halo.Proofs.G3.G3_Claim3_BarrierDecomp, ``Halo.Statements.G3.G3_Claim3_BarrierDecomp_Spec),
  (``Halo.Proofs.B9.B9_H100PromDominance, ``Halo.Statements.B9.B9_H100PromDominance_Spec),
  (``Halo.Proofs.A1.A1_PropB_Sterbenz, ``Halo.Statements.A1.A1_PropB_Sterbenz_Spec)
]

run_cmd do
  let env ← getEnv
  for (proofName, specName) in theoremRegistry do
    let some pInfo := env.find? proofName
      | throwError "SPEC AUDIT FAIL: proof `{proofName}` missing"
    let some sInfo := env.find? specName
      | throwError "SPEC AUDIT FAIL: spec `{specName}` missing"
    let ok ← liftTermElabM <| isDefEq pInfo.type (mkConst specName (sInfo.levelParams.map Level.param))
    unless ok do
      throwError "SPEC AUDIT FAIL: `{proofName}` type does not definitionally match `{specName}`"
  Halo.Audit.auditTheorems (theoremRegistry.map Prod.fst)

/-! ### 3. Explicit `#print axioms` audit trail -/

#print axioms Halo.Proofs.E9.E9_TheoremLP
#print axioms Halo.Proofs.E9.E9_NaiveFieldExpectation
#print axioms Halo.Proofs.E9.E9_NonExactOneForm
#print axioms Halo.Proofs.E9.E9_ConcreteWitness
#print axioms Halo.Proofs.H2.H2_NearestGridInhabited
#print axioms Halo.Proofs.H2.H2_PhaseTransition
#print axioms Halo.Proofs.H2.H2_Claim1
#print axioms Halo.Proofs.H2.H2_Claim2b
#print axioms Halo.Proofs.H2.H2_Claim3a
#print axioms Halo.Proofs.G3.G3_Claim5_DoubleBufferingRefutation
#print axioms Halo.Proofs.G3.G3_Claim1_NonFifoRefutation
#print axioms Halo.Proofs.G3.G3_Claim7_UnimodalityRefutation
#print axioms Halo.Proofs.G3.G3_Claim3_BarrierDecomp
#print axioms Halo.Proofs.B9.B9_H100PromDominance
#print axioms Halo.Proofs.A1.A1_PropB_Sterbenz

end Halo.Audit.CheckSpecs
