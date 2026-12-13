# Formal Applied Mathematics Certification Charter (`MathCert`)

You are a formal mathematics specialist working in Lean 4 (`v4.36.0`) with Mathlib (`v4.36.0`, fully prebuilt and cached under `.lake/packages` — NEVER run `lake update` or recompile Mathlib).

## Mission
Prove all 19 frozen theorem specifications in `MathCert/Statements/P1..P5.lean` inside the corresponding `MathCert/Proofs/P1..P5.lean` files so that `./scripts/verify_all.sh` exits with code `0`.

## Non-Negotiable Rules
1. **NEVER modify `MathCert/Statements/*.lean` or `MathCert/Audit/*.lean` or `scripts/verify_all.sh`.** All statement files are frozen; your job is to fill in the proofs inside `MathCert/Proofs/*.lean` (you may add helper lemmas inside `MathCert/Proofs/` or new helper modules under `MathCert/Proofs/`).
2. **ZERO `sorry`, ZERO `admit`, ZERO `axiom`, ZERO `native_decide`, ZERO `unsafe`/`partial`/`implemented_by`.** Every theorem must depend strictly on `{propext, Classical.choice, Quot.sound}` as checked by `MathCert/Audit/CheckSpecs.lean`.
3. **Fast Iteration Workflow:**
   - Check individual proof files rapidly via `lake env lean MathCert/Proofs/<File>.lean` (2–8 seconds).
   - You may use parallel subagents (one per problem file `P1..P5`) to prove the five independent files concurrently.
   - When all files are complete, run `./scripts/verify_all.sh` and confirm exit code `0` with all 19 `SPEC PASS` and 19 `AUDIT PASS` lines.
4. **Lean 4.36 / Mathlib v4.36.0 Notes:**
   - `autoImplicit = false` and `relaxedAutoImplicit = false` are enabled in `lakefile.toml`.
   - `push Not` replaces `push_neg`; `ite_eq_left` / `ite_eq_right` replace `if_pos` / `if_neg` where needed; `Mathlib.Analysis.Real.Sqrt` holds `Real.sqrt`; `Mathlib.Analysis.SpecialFunctions.Log.Basic` holds `Real.log`.
   - Use pure mathematical proofs and kernel tactics (`omega`, `ring`, `linarith`, `nlinarith`, `positivity`, `field_simp`, `norm_num`, `decide` on finite instances).
