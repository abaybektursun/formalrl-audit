# Lean 4.36 Standalone Proofs (`ComparatorChallenges`)

Lean `v4.36.0` / Mathlib `v4.36.0` formal verification suite containing `10` standalone `import Mathlib` challenge/solution pairs (`37` exported theorems; `58–333` line `Challenge.lean` specs / `114–1703` line `Solution.lean` proofs; zero custom framework dependencies).

## Verification Guarantees

- **6-Kernel Referee Verification (`lake comparator --paranoid`):** Each module pairs a minimal `Challenge.lean` specification with a `Solution.lean` proof checked against the specification by Lean's kernel and five independent external checkers.
- **Standard Axioms Only:** Every exported theorem uses only `{propext, Classical.choice, Quot.sound}` (`0` `sorry`, `0` `admit`, `0` custom `axiom`, `0` `native_decide`).
- **Prebuilt Mathlib Cache:** Run `lake exe cache get` inside `lean/` to fetch the prebuilt Mathlib `v4.36.0` `.olean` cache.

## Quick Verification

```bash
./scripts/verify_all.sh
```

See [`ComparatorChallenges/README.md`](ComparatorChallenges/README.md) for the list of all 10 modules and per-module `lake comparator` commands.
