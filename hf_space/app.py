"""FormalRL-Audit Hugging Face Space (Gradio 5) — "Does Your RLVR Advantage Have Curl?"

Paste any Python advantage function `def advantage(rewards, lengths=None):` and get an
instant (<400 ms) cohomological classification (`L0 Exact` / `L1 Conformal` / `L2 Contact`),
static AST bug report (`RL-AST-001`..`005`), jackpot ascent projection, and BF16/FP4
Voronoi audit — executed strictly inside the 4-layer sandbox (`hf_space/sandbox.py`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sandbox import SandboxResult, run_sandboxed_audit

PRESET_SNIPPETS: dict[str, dict[str, Any]] = {
    "grpo_std": {
        "label": "1. GRPO std-norm",
        "regime": "graded",
        "dtype": "none",
        "code": """def advantage(rewards, lengths=None):
    n = len(rewards)
    mu = sum(rewards) / n
    var = sum((r - mu) ** 2 for r in rewards) / n
    std = math.sqrt(var)
    if std == 0.0:
        return [0.0] * n
    return [(r - mu) / std for r in rewards]
""",
    },
    "dr_grpo": {
        "label": "2. Dr. GRPO (Fix)",
        "regime": "graded",
        "dtype": "none",
        "code": """def advantage(rewards, lengths=None):
    n = len(rewards)
    mu = sum(rewards) / n
    return [r - mu for r in rewards]
""",
    },
    "alp_naive": {
        "label": "3. Naive ALP",
        "regime": "graded",
        "dtype": "none",
        "code": """def advantage(rewards, lengths=None):
    r_adv = exclusive_loo_advantages(rewards)
    if lengths is None:
        return r_adv
    l_adv = exclusive_loo_advantages(lengths)
    out = []
    for i in range(len(rewards)):
        p_loo = rewards[i] - r_adv[i]
        out.append(r_adv[i] - 0.1 * p_loo * l_adv[i])
    return out
""",
    },
    "thm_e9_lp": {
        "label": "4. THM-E9 LP (Fix)",
        "regime": "graded",
        "dtype": "none",
        "code": """def advantage(rewards, lengths=None):
    if lengths is None:
        return exclusive_loo_advantages(rewards)
    return thm_e9_length_advantages(rewards, lengths, beta=0.1, l0=0.0, l1=1.0)
""",
    },
    "bf16_rtn_loo": {
        "label": "5. BF16-RTN LOO",
        "regime": "graded",
        "dtype": "bf16_rtn",
        "code": """def advantage(rewards, lengths=None):
    advs = exclusive_loo_advantages(rewards)
    return [rn_bf16(a) for a in advs]
""",
    },
    "keyed_sr": {
        "label": "6. Keyed SR (Fix)",
        "regime": "graded",
        "dtype": "bf16_sr_keyed_h10",
        "code": """def advantage(rewards, lengths=None):
    # Exact noise-averaged THM-H10 16-bit Keyed SR expectation E_xi[SR_16(x)]
    advs = exclusive_loo_advantages(rewards)
    return [sr16_expected(a) for a in advs]
""",
    },
}


def render_verdict_markdown(result: SandboxResult) -> str:
    """Format a crisp editorial Markdown report from a `SandboxResult`."""
    if not result.ok:
        lines = [
            f"### ⛔ Blocked at `{result.stage_failed}`",
            f"**Reason:** {result.error}",
            "",
            "**Sandbox Security Trace:**",
        ]
        for chk in result.security_checks:
            lines.append(f"- {chk}")
        return "\n".join(lines)

    cr = result.curl_report or {}
    cls = cr.get("classification", "UNKNOWN")
    mcls = cr.get("multi_prompt_classification", cls)
    if cls == "LEVEL_0_EXACT" and mcls == "LEVEL_0_EXACT":
        icon = "🟢"
        headline = "**LEVEL 0 — EXACT GRADIENT (`dω = 0`, `ω ∧ dω = 0`)**"
    elif mcls == "LEVEL_2_FROBENIUS_NON_INTEGRABLE":
        icon = "🔴"
        headline = f"**LEVEL 2 — FROBENIUS NON-INTEGRABLE (`{cls}` single / `{mcls}` multi-prompt)**"
    else:
        icon = "🟡"
        headline = f"**LEVEL 1 — CONFORMALLY EXACT (`{cls}`)**"

    lines = [
        f"### {icon} {headline}",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| **Function Audited** | `{result.function_name}` |",
        f"| **Binary Exact (`R ∈ {{0,1}}`)** | `{'YES (0 curl)' if cr.get('binary_exact') else 'NO'}` (`dω = {cr.get('binary_curl', 0):.3e}`) |",
        f"| **Graded `Δ₂°` Curl (`G=2 / G=4`)** | `{cr.get('simplex3_curl_g2', 0):+.6f}` / `{cr.get('simplex3_curl_g4', 0):+.6f}` |",
        f"| **Graded `Δ₃°` Frobenius `ω ∧ dω` (`G=2 / G=4`)** | `{cr.get('frobenius_g2', 0):+.6f}` / `{cr.get('frobenius_g4', 0):+.6f}` |",
        f"| **Multi-Prompt `B=2` Frobenius** | `{cr.get('multi_prompt_frobenius', 0):+.6f}` |",
        f"| **Safe-vs-Jackpot Ascent (`⟨E[U],∇J⟩/‖∇J‖²`)** | **`{cr.get('jackpot_ascent_ratio', 0):+.2f}×`** {'⚠️ DOWNHILL REVERSAL' if cr.get('jackpot_reverses_ascent') else '✓ EXACT ASCENT'} |",
        f"| **Lean 4.36 Provenance** | `{cr.get('lean_provenance', '—')}` |",
        f"| **Zero-Overhead Fix** | {cr.get('fix_hint', '—')} |",
    ]

    ast_findings = (result.ast_report or {}).get("findings", [])
    if ast_findings:
        lines.append("\n#### Static AST LOO Gate Findings (`rl_audit.ast_loo_gate`)")
        for f in ast_findings:
            lines.append(f"- **`{f['rule_id']}` ({f['severity']}, line {f['line']}):** {f['message']} *Fix:* {f['fix_hint']}")
    else:
        lines.append("\n#### Static AST LOO Gate: `0` issues detected ✓")

    if result.quant_report:
        qr = result.quant_report
        bf = qr.get("bf16_graded_loo", {})
        e2 = qr.get("e2m1_midpoints", {})
        lines.append("\n#### Quantization Voronoi & BF16 Curl Audit")
        lines.append(f"- **Summary:** {qr.get('summary')}")
        lines.append(
            f"- **Exact Lean Witnesses:** `Δ₂°` curl `{bf.get('fin3_simplex_curl_exact')}`, "
            f"`Δ₃°` Frobenius `{bf.get('fin4_frobenius_exact')}`, "
            f"`E2M1×BF16` ties `{e2.get('midpoint_tie_count')}/128`, "
            f"THM-H10 SR bias `{bf.get('sr_exact_expectation_max_bias')}` (`{bf.get('sr_keyed_tp_compaction_mismatches')}` TP diffs)."
        )

    lines.append("\n*Sandbox Trace:* " + " · ".join(result.security_checks))
    return "\n".join(lines)


def audit_callback(code: str, reward_regime: str, dtype: str) -> tuple[str, str]:
    res = run_sandboxed_audit(
        code,
        reward_regime=reward_regime,
        dtype=None if dtype == "none" else dtype,
    )
    return render_verdict_markdown(res), json.dumps(res.to_dict(), indent=2)


def build_demo():
    import gradio as gr

    with gr.Blocks(
        title="FormalRL-Audit — Does Your RLVR Advantage Have Curl?",
        theme=gr.themes.Soft(primary_hue="emerald", neutral_hue="slate"),
    ) as demo:
        gr.Markdown(
            """
# FormalRL-Audit — *Does Your RLVR Advantage Have Curl?*
**Abay Bektursun · `formalrl-audit.abay.tech` · Lean 4.36 Machine-Checked Pre-Flight RLVR Linter**

Paste any Python advantage function `def advantage(rewards, lengths=None):` below (≤ 30 lines) to check whether it has **exact zero curl (`L0`)**, **conformal Lyapunov drift (`L1`)**, or a **Frobenius non-integrable contact obstruction (`L2`)**—verified in a 4-layer AST + `rlimit` isolated subprocess sandbox.
"""
        )

        with gr.Row():
            preset_btns = {
                key: gr.Button(spec["label"], size="sm")
                for key, spec in PRESET_SNIPPETS.items()
            }

        with gr.Row():
            with gr.Column(scale=5):
                code_box = gr.Code(
                    value=PRESET_SNIPPETS["grpo_std"]["code"],
                    language="python",
                    label="Advantage Estimator — def advantage(rewards, lengths=None):",
                    lines=12,
                )
                with gr.Row():
                    regime_radio = gr.Radio(
                        choices=["graded", "binary"],
                        value="graded",
                        label="Reward Regime",
                    )
                    dtype_dd = gr.Dropdown(
                        choices=["none", "bf16_rtn", "bf16_sr_keyed_h10", "fp4_e2m1"],
                        value="none",
                        label="Quantization Voronoi Audit",
                    )
                run_btn = gr.Button("Run Pre-Flight Cohomological Audit", variant="primary")

            with gr.Column(scale=6):
                verdict_md = gr.Markdown(value="*Click a preset or run the audit to see the live Lean-anchored verdict.*")
                with gr.Accordion("Raw JSON Audit Certificate", open=False):
                    json_out = gr.Code(language="json", label="SandboxResult JSON")

        run_btn.click(
            fn=audit_callback,
            inputs=[code_box, regime_radio, dtype_dd],
            outputs=[verdict_md, json_out],
        )

        for key, btn in preset_btns.items():
            spec = PRESET_SNIPPETS[key]

            def _load_and_run(s=spec):
                md, js = audit_callback(s["code"], s["regime"], s["dtype"])
                return s["code"], s["regime"], s["dtype"], md, js

            btn.click(
                fn=_load_and_run,
                inputs=[],
                outputs=[code_box, regime_radio, dtype_dd, verdict_md, json_out],
            )

    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch()
