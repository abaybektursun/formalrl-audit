---
title: FormalRL-Audit — Does Your RLVR Advantage Have Curl?
emoji: 🧭
colorFrom: green
colorTo: slate
sdk: gradio
sdk_version: 5.12.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: Lean 4.36 pre-flight cohomological & BF16 curl linter for RLVR advantages
---

# FormalRL-Audit Space — *Does Your RLVR Advantage Have Curl?*

**Author:** Abay Bektursun ([abay.tech](https://abay.tech))  
**Interactive Web Playground:** [formalrl-audit.abay.tech](https://formalrl-audit.abay.tech)  
**Repository:** [github.com/abaybektursun/formalrl-audit](https://github.com/abaybektursun/formalrl-audit)

Paste any critic-free RLVR advantage function `def advantage(rewards, lengths=None):` and get an instant (`< 400 ms`) pre-flight verification report:

1. **Exact Cohomological Classification (`rl_audit.curl_probe`):** Detects `LEVEL_0_EXACT` (`dω = 0`), `LEVEL_1_CONFORMALLY_EXACT` (`dω ≠ 0, ω ∧ dω = 0`), and `LEVEL_2_FROBENIUS_NON_INTEGRABLE` (`ω ∧ dω ≠ 0` contact forms and multi-prompt Hopf cycles).
2. **Static AST LOO Taint Gate (`rl_audit.ast_loo_gate`):** Flags `RL-AST-001` (std division without `normalize_std=False`), `RL-AST-002` (`total - self` cancellation), and `RL-AST-003` (`round()` curl injection).
3. **Quantization Voronoi Audit (`rl_audit.quant_voronoi`):** Checks BF16-RTN graded curl (`+1/256`, `+503637/16777216`), `42/128` E2M1×BF16 midpoint ties (`387/256`), Fair Cast `k=128` binade edge (`h_- = u/4`), and `THM-H10` 16-bit counter-keyed SR restoration.
4. **4-Layer Defense-in-Depth Sandbox (`sandbox.py`):** Strict AST allowlist + static pre-check + isolated `spawn` subprocess with OS `RLIMIT_CPU` / `RLIMIT_AS` / `RLIMIT_FSIZE=0` caps and hard parent wall-clock kill.
