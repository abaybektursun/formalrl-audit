import Lean

open Lean Elab Command

namespace Halo.Audit

def allowedAxioms : Array Name := #[``propext, ``Classical.choice, ``Quot.sound]

/-- Audit a list of theorem names: fails elaboration if any theorem is missing or
depends on any foundational assumption outside `{propext, Classical.choice, Quot.sound}`. -/
def auditTheorems (names : List Name) : CommandElabM Unit := do
  let env ← getEnv
  for n in names do
    unless env.contains n do
      throwError "AUDIT FAIL: declaration `{n}` not found in environment"
    let axioms ← liftCoreM <| Lean.collectAxioms n
    let disallowed := axioms.filter fun ax => !allowedAxioms.contains ax
    if !disallowed.isEmpty then
      throwError "AUDIT FAIL: `{n}` uses disallowed axioms: {disallowed.toList} (all: {axioms.toList})"
    let axStr := ", ".intercalate (axioms.toList.map toString)
    logInfo m!"AUDIT PASS: {n} -> [{axStr}]"

end Halo.Audit
