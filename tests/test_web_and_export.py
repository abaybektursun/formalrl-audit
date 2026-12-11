"""Comprehensive verification suite for Track A4 (Upgrade #6):
  1. Zero-backend Distill web playground (`web/`) & exact BigInt JS math parity vs Lean 4.36
  2. Sandboxed Gradio 5 Hugging Face Space (`hf_space/sandbox.py`, `app.py`) incl. adversarial attacks
  3. Watermarked dual-format SVG / PDF / PNG figure suite (`figures/generate_figures.py`)
  4. Hermetic private-vs-public release exporter (`tools/export_public_release.py`) & fail-closed leak gate
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"
HF_DIR = REPO_ROOT / "hf_space"
FIG_DIR = REPO_ROOT / "figures"
EXPORT_SCRIPT = REPO_ROOT / "tools" / "export_public_release.py"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HF_DIR))
sys.path.insert(0, str(REPO_ROOT / "tools"))

import export_public_release as exp_mod
from app import PRESET_SNIPPETS, render_verdict_markdown
from rl_audit.fixes import splitmix1_noise_16
from sandbox import run_sandboxed_audit, validate_code_ast


# ===========================================================================
# 1. Zero-Backend Distill Web Playground & Exact JS Math Parity
# ===========================================================================


class TestWebPlayground:
    def test_required_web_files_exist(self) -> None:
        required = [
            "index.html",
            "styles.css",
            "app.js",
            "lib/rat.js",
            "lib/bf16_exact.js",
            "widgets/w1_hopf.js",
            "widgets/w2_contact.js",
            "widgets/w3_bf16.js",
            "widgets/w4_registry.js",
            "scripts/build_bundle.py",
            "data/registry_bundle.json",
        ]
        for rel in required:
            p = WEB_DIR / rel
            assert p.is_file() and p.stat().st_size > 0, f"Missing or empty web file: {rel}"

    def test_index_html_has_credit_embed_and_all_stages(self) -> None:
        html_txt = (WEB_DIR / "index.html").read_text(encoding="utf-8")
        assert "Abay Bektursun · FormalRL-Audit" in html_txt
        assert "?embed=w1|w2|w3|w4" in html_txt
        for stage in ("stage-w1", "stage-w2", "stage-w3", "stage-w4"):
            assert stage in html_txt

    def test_build_bundle_check_and_contents(self, tmp_path: Path) -> None:
        # Build fresh bundle into tmp_path to verify build_bundle.py end-to-end (resilient to live registry bumps)
        tmp_bundle = tmp_path / "registry_bundle.json"
        res_build = subprocess.run(
            [sys.executable, str(WEB_DIR / "scripts" / "build_bundle.py"), "--out", str(tmp_bundle)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_build.returncode == 0, f"build_bundle.py failed: {res_build.stdout}\n{res_build.stderr}"
        res_chk = subprocess.run(
            [sys.executable, str(WEB_DIR / "scripts" / "build_bundle.py"), "--out", str(tmp_bundle), "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_chk.returncode == 0, f"build_bundle.py --check failed: {res_chk.stdout}\n{res_chk.stderr}"

        raw = tmp_bundle.read_text(encoding="utf-8")
        assert "/home/ubuntu" not in raw, "Host path leaked into registry_bundle.json!"
        bundle = json.loads(raw)
        idx = json.loads((REPO_ROOT / "registry" / "index.json").read_text(encoding="utf-8"))
        assert bundle["total_papers"] == idx["total_papers"] >= 35
        assert bundle["detailed_cards_count"] == idx["detailed_cards_count"] >= 21
        assert bundle["queued_count"] == idx["queued_count"]
        assert len(bundle["entries"]) == idx["total_papers"]

        # Verify Lean SHA-256 enrichment on GRPO card
        grpo = next(e for e in bundle["entries"] if e["slug"] == "grpo_2402_03300")
        assert grpo["has_card"] is True
        assert grpo["widget_link"]["widget"] == "w2"
        thms = grpo["card"]["lean_theorems"]
        assert any(t.get("proof_sha256") and len(t["proof_sha256"]) == 64 for t in thms)

    def test_js_syntax_and_exact_lean_witnesses_via_node(self) -> None:
        node_bin = shutil.which("node")
        if node_bin is None:
            pytest.skip("node not installed")

        # Syntax check every JS file
        for js_file in sorted(WEB_DIR.rglob("*.js")):
            chk = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True, check=False)
            assert chk.returncode == 0, f"JS syntax error in {js_file}: {chk.stderr}"

        # Exact BigInt Rat + BF16 + W1 + W2 + W3 mathematical parity against Lean 4.36 & Python
        py_splitmix = splitmix1_noise_16((42, 17, 5, 7, 2))
        js_script = f"""
import assert from "node:assert/strict";
import {{ Rat }} from "./web/lib/rat.js";
import {{
  rnBf16Exact, hardwareFp32AddThenBf16, sr16Bf16ExpectationRat,
  classifyE2M1Significands, simplex3CurlQuantLOO, simplex4FrobeniusQuantLOO, splitmix1Noise16
}} from "./web/lib/bf16_exact.js";
import {{
  exactSoftmax3Curl, computeB1Edge, exactB2Frobenius, computeHopfCriticalKl,
  exactB3JacobianAt0, eig2x2, integrateB3RK4, computeCycleWork
}} from "./web/widgets/w1_hopf.js";
import {{ evaluateGrpoContactForm, evaluateSafeVsJackpot }} from "./web/widgets/w2_contact.js";

// E9 exact witnesses
assert.equal(exactSoftmax3Curl(Rat.ONE, Rat.ONE).naiveCurl.toString(), "1/27");
assert.equal(exactSoftmax3Curl(Rat.ONE, Rat.ONE).thmLpCurl.toString(), "0");
const b1 = computeB1Edge(0.16);
assert.equal(b1.p0Naive.toString(), "7/12");
assert.equal(b1.p0True.toString(), "1/8");
assert.equal(b1.UNaive.toString(), "7/15");
assert.equal(b1.UTrue.toString(), "507/1000");
const b2 = exactB2Frobenius(Rat.ONE);
assert.equal(b2.naive.helicity.toString(), "1/324");
assert.equal(b2.thmLp.helicity.toString(), "0");

// B=3 Hopf eigenvalues & positive loop work
const klCrit = computeHopfCriticalKl(0.90);
const klB = 0.92 * klCrit;
const en = eig2x2(exactB3JacobianAt0("naive", 0.90, klB));
const elp = eig2x2(exactB3JacobianAt0("lp", 0.90, klB));
assert.ok(en.re1 > 0.01 && Math.abs(en.im1) > 0.05);
assert.ok(elp.re1 < 0 && elp.re2 < 0);
const cyc = computeCycleWork(integrateB3RK4(0.15, 0.0, "naive", 0.90, klB, 0.5, 900), 0.90, klB);
assert.ok(cyc.workNaive > 0.10 && Math.abs(cyc.workLp) < 1e-3);

// W4_2a/b/c GRPO Contact Cliff & Safe-vs-Jackpot
assert.equal(evaluateGrpoContactForm([0, 1, 3, 7], 0).frobenius.toString(), "-2");
const ch = evaluateGrpoContactForm([0, 1, 3, 7], new Rat(1n, 2n));
assert.equal(ch.pfaffian.toString(), "143/420");
assert.equal(ch.frobenius.toString(), "-143/210");
assert.equal(evaluateGrpoContactForm([0, 0, 1, 1], new Rat(1n, 2n)).frobenius.toString(), "0");
assert.equal(evaluateGrpoContactForm([0, 1, 3, 7], new Rat(1n, 2n), "dr_grpo").frobenius.toString(), "0");
const jp = evaluateSafeVsJackpot(0.49, 10, 0.05, 4, 0.0);
assert.ok(Math.abs(jp.projLoo - 1.0) < 1e-12);
assert.ok(jp.projGrpo > -137.91 && jp.projGrpo < -137.89);

// Q1 128-significand classification & 387/256 double-rounding vs -2^-23 flip
const cls = classifyE2M1Significands();
assert.equal(cls.exactCount, 43);
assert.equal(cls.nonTieCount, 43);
assert.equal(cls.tieCount, 42);
assert.equal(cls.sixBitInexact, 0);
assert.equal(cls.maxRelErr.toString(), "1/261");
assert.equal(cls.maxRelErrK, 174);

const w = new Rat(387n, 256n);
assert.equal(rnBf16Exact(w).toString(), "97/64");
assert.equal(rnBf16Exact(w.sub(Rat.pow2(-24))).toString(), "193/128");
assert.equal(hardwareFp32AddThenBf16(387/256, -(2**-24)).bf16Rat.toString(), "97/64");
assert.equal(hardwareFp32AddThenBf16(387/256, -(2**-23)).bf16Rat.toString(), "193/128");
assert.equal(rnBf16Exact(Rat.ONE.sub(new Rat(3n, 1024n))).toString(), "255/256");

// W4_1a/b/c/d Quantized LOO curl & Frobenius + splitmix1 bitwise parity
assert.equal(simplex3CurlQuantLOO(rnBf16Exact, [1, 0, 0], 4, new Rat(1n, 5n), new Rat(3n, 10n)).curl.toString(), "0");
const g3 = simplex3CurlQuantLOO(rnBf16Exact, [0, 1, 3], 4);
assert.equal(g3.curl.toString(), "1/256");
assert.equal(g3.softmax3PullbackCurl.toString(), "1/6912");
assert.equal(simplex4FrobeniusQuantLOO(rnBf16Exact, [0, 1, 3, 7], 4).frobenius.toString(), "503637/16777216");
const subR4 = [Rat.ZERO, new Rat(171n, 256n), new Rat(341n, 128n), new Rat(1365n, 256n)];
assert.equal(simplex4FrobeniusQuantLOO(rnBf16Exact, subR4, 3).frobenius.toString(), "-147315/1048576");
assert.equal(simplex4FrobeniusQuantLOO(sr16Bf16ExpectationRat, subR4, 3).frobenius.toString(), "0");
assert.equal(splitmix1Noise16(42, 17, 5, 7, 2), {py_splitmix});
console.log("JS_LEAN_PARITY_OK");
"""
        res = subprocess.run(
            [node_bin, "--input-type=module", "-e", js_script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"Node parity failed:\n{res.stdout}\n{res.stderr}"
        assert "JS_LEAN_PARITY_OK" in res.stdout


# ===========================================================================
# 2. Sandboxed Gradio 5 Hugging Face Space (`hf_space/`)
# ===========================================================================


class TestHFSpaceSandbox:
    def test_hf_space_files_and_yaml_frontmatter(self) -> None:
        for fname in ("app.py", "sandbox.py", "requirements.txt", "README.md"):
            assert (HF_DIR / fname).is_file()
        readme = (HF_DIR / "README.md").read_text(encoding="utf-8")
        assert readme.startswith("---\n")
        assert "sdk: gradio" in readme
        assert "app_file: app.py" in readme
        reqs = (HF_DIR / "requirements.txt").read_text(encoding="utf-8")
        assert "gradio>=5" in reqs

    def test_all_six_presets_produce_expected_verdicts(self) -> None:
        expected = {
            "grpo_std": ("LEVEL_2_FROBENIUS_NON_INTEGRABLE", "LEVEL_2_FROBENIUS_NON_INTEGRABLE"),
            "dr_grpo": ("LEVEL_0_EXACT", "LEVEL_0_EXACT"),
            "alp_naive": ("LEVEL_1_CONFORMALLY_EXACT", "LEVEL_2_FROBENIUS_NON_INTEGRABLE"),
            "thm_e9_lp": ("LEVEL_0_EXACT", "LEVEL_0_EXACT"),
            "bf16_rtn_loo": ("LEVEL_2_FROBENIUS_NON_INTEGRABLE", "LEVEL_2_FROBENIUS_NON_INTEGRABLE"),
            "keyed_sr": ("LEVEL_0_EXACT", "LEVEL_0_EXACT"),
        }
        for key, (exp_single, exp_multi) in expected.items():
            spec = PRESET_SNIPPETS[key]
            res = run_sandboxed_audit(
                spec["code"],
                reward_regime=spec["regime"],
                dtype=None if spec["dtype"] == "none" else spec["dtype"],
            )
            assert res.ok, f"Preset {key} failed: {res}"
            cr = res.curl_report
            assert cr is not None
            assert cr["classification"] == exp_single, f"{key}: {cr['classification']} != {exp_single}"
            assert cr["multi_prompt_classification"] == exp_multi, f"{key}: {cr['multi_prompt_classification']} != {exp_multi}"
            md = render_verdict_markdown(res)
            assert "LEVEL" in md and len(md) > 150

        # Specific witness checks on grpo_std & keyed_sr
        res_grpo = run_sandboxed_audit(PRESET_SNIPPETS["grpo_std"]["code"])
        assert res_grpo.curl_report["jackpot_ascent_ratio"] < -130.0
        assert any(f["rule_id"] == "RL-AST-001" for f in res_grpo.ast_report["findings"])

        res_sr = run_sandboxed_audit(PRESET_SNIPPETS["keyed_sr"]["code"], dtype="bf16_sr_keyed_h10")
        assert res_sr.quant_report is not None and res_sr.quant_report["blocking"] is False

    @pytest.mark.parametrize(
        "name,payload",
        [
            ("import_os", "import os\ndef advantage(rewards):\n    return [0.0]*len(rewards)\n"),
            ("import_from", "from subprocess import Popen\ndef advantage(rewards):\n    return [0.0]*len(rewards)\n"),
            ("dunder_subclasses", "def advantage(rewards):\n    return ().__class__.__bases__[0].__subclasses__()\n"),
            ("dunder_builtins", "def advantage(rewards):\n    return __builtins__\n"),
            ("open_file", "def advantage(rewards):\n    open('/etc/passwd')\n    return [0.0]*len(rewards)\n"),
            ("eval_call", "def advantage(rewards):\n    return eval('[0.0]*len(rewards)')\n"),
            ("exec_call", "def advantage(rewards):\n    exec('x=1')\n    return [0.0]*len(rewards)\n"),
            ("getattr_bypass", "def advantage(rewards):\n    return getattr(math, '__name__')\n"),
            ("while_infinite", "def advantage(rewards):\n    while True:\n        pass\n"),
            ("giant_pow", "def advantage(rewards):\n    return [float(2 ** 999999)] * len(rewards)\n"),
            ("class_def", "class Evil:\n    pass\ndef advantage(rewards):\n    return [0.0]*len(rewards)\n"),
            ("too_many_lines", "def advantage(rewards):\n" + "    x = 1\n" * 35 + "    return [0.0]*len(rewards)\n"),
        ],
    )
    def test_layer1_blocks_malicious_inputs(self, name: str, payload: str) -> None:
        fn_name, err = validate_code_ast(payload)
        assert fn_name is None and err is not None, f"Layer 1 failed to block {name}"
        res = run_sandboxed_audit(payload)
        assert not res.ok and res.stage_failed == "layer1_ast_allowlist"

    def test_layer3_kills_cpu_and_memory_bombs(self) -> None:
        cpu_bomb = """def advantage(rewards):
    s = 0
    for i in range(4000):
        for j in range(4000):
            s += i * j
    return [float(s)] * len(rewards)
"""
        res_cpu = run_sandboxed_audit(cpu_bomb, wall_timeout_s=0.6, cpu_limit_s=1)
        assert not res_cpu.ok and res_cpu.stage_failed in ("layer3_timeout", "layer3_rlimit")

        mem_bomb = """def advantage(rewards):
    a = [0] * (10 ** 8)
    return [float(len(a))] * len(rewards)
"""
        res_mem = run_sandboxed_audit(mem_bomb, wall_timeout_s=2.0, cpu_limit_s=1)
        assert not res_mem.ok and res_mem.stage_failed in ("layer3_rlimit", "layer3_exec")


# ===========================================================================
# 3. Watermarked Dual-Format SVG / PDF / PNG Figures (`figures/`)
# ===========================================================================


class TestWatermarkedFigures:
    FIGURE_STEMS = (
        "fig1_hopf_limit_cycle",
        "fig2_binary_to_graded_contact_cliff",
        "fig3_bf16_curl_and_26b_impact",
    )

    def test_generated_figures_exist_valid_and_watermarked(self) -> None:
        for stem in self.FIGURE_STEMS:
            # Top-level + paper + web files
            for p in (
                FIG_DIR / f"{stem}.svg",
                FIG_DIR / f"{stem}.pdf",
                FIG_DIR / f"{stem}.png",
                FIG_DIR / "paper" / f"{stem}.pdf",
                FIG_DIR / "paper" / f"{stem}.svg",
                FIG_DIR / "web" / f"{stem}.svg",
                FIG_DIR / "web" / f"{stem}.png",
            ):
                assert p.is_file() and p.stat().st_size > 1000, f"Missing/tiny figure: {p}"

            # SVG watermark check
            svg_txt = (FIG_DIR / f"{stem}.svg").read_text(encoding="utf-8")
            assert "<svg" in svg_txt and "</svg>" in svg_txt
            assert "Abay Bektursun" in svg_txt
            assert "FormalRL-Audit (2026)" in svg_txt
            assert "arXiv:2612.xxxxx" in svg_txt
            assert "abay.tech" in svg_txt

            # Paper SVG physical width check (ICML 6.75in)
            paper_svg = (FIG_DIR / "paper" / f"{stem}.svg").read_text(encoding="utf-8")
            assert 'width="6.75in"' in paper_svg

            # PDF validity & watermark stream check
            pdf_bytes = (FIG_DIR / f"{stem}.pdf").read_bytes()
            assert pdf_bytes.startswith(b"%PDF-1.4")
            assert b"%%EOF" in pdf_bytes[-32:]
            assert b"Abay Bektursun" in pdf_bytes
            assert b"arXiv:2612.xxxxx" in pdf_bytes

            # PNG dimensions & non-blank pixel check
            with Image.open(FIG_DIR / f"{stem}.png") as im:
                assert im.size == (1200, 675)
                assert im.mode == "RGB"
                extrema = im.getextrema()
                assert any(lo < 50 and hi > 240 for lo, hi in extrema), f"Blank or low-contrast PNG: {stem}"

    def test_cli_custom_arxiv_id_and_public_only_mode(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "figs_custom"
        res = subprocess.run(
            [
                sys.executable,
                str(FIG_DIR / "generate_figures.py"),
                "--arxiv-id",
                "2701.98765",
                "--out-dir",
                str(out_dir),
                "--public-only",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        svg3 = (out_dir / "fig3_bf16_curl_and_26b_impact.svg").read_text(encoding="utf-8")
        assert "arXiv:2701.98765" in svg3
        assert "Abay Bektursun" in svg3
        for private_tok in ("MiMiMo", "LoopCD", "V7.6-Soup"):
            assert private_tok not in svg3


# ===========================================================================
# 4. Hermetic Private-vs-Public Exporter & Fail-Closed Leak Scanner
# ===========================================================================


class TestPublicReleaseExporter:
    def test_hermetic_export_passes_all_five_gates(self, tmp_path: Path) -> None:
        out = tmp_path / "public_release_default"
        summary = exp_mod.export_public_release(
            out_dir=out,
            strict_p6_only=False,
            force=True,
            verify_lean=False,
            skip_pytest=True,  # still runs reproducers/run_all.py + validate_registry.py + leak scanner
        )
        assert summary["status"] == "READY TO PUSH"
        assert summary["spec_count"] == 13
        assert summary["audit_count"] >= 146

        # Forbidden private directories MUST NOT exist
        for forbidden_dir in ("math_vault", "formal_spine", "evidence/patch_kits", "evidence/math_audit_dossiers", "lean/HaloUnified/Wave2"):
            assert not (out / forbidden_dir).exists(), f"Private dir leaked: {forbidden_dir}"

        # Scrubbed certificates.json checks
        certs_raw = (out / "lean" / "certificates.json").read_text(encoding="utf-8")
        assert "/home/ubuntu" not in certs_raw
        assert "thm_a1_8_6_errata" not in certs_raw
        certs_doc = json.loads(certs_raw)
        assert len(certs_doc["certificates"]) == summary["audit_count"]

        # Leak scanner returns 0 violations on clean export
        assert exp_mod.scan_for_leaks(out) == []

        # Fail-closed test: planting a synthetic leak MUST be caught by scan_for_leaks!
        (out / "README.md").write_text("Leaked path /home/ubuntu/halo-scratch and THM-A1\n", encoding="utf-8")
        leaks = exp_mod.scan_for_leaks(out)
        assert len(leaks) >= 1 and any("/home/ubuntu" in l or "THM-A1" in l for l in leaks)

    def test_strict_p6_only_mode_exports_118_theorems_and_passes(self, tmp_path: Path) -> None:
        out = tmp_path / "public_release_strict"
        summary = exp_mod.export_public_release(
            out_dir=out,
            strict_p6_only=True,
            force=True,
            verify_lean=False,
            skip_pytest=True,
        )
        assert summary["status"] == "READY TO PUSH"
        assert summary["audit_count"] >= 118
        assert not (out / "lean" / "HaloUnified" / "Wave4" / "BridgeAndMonoid" / "MatrixErrorPropagationMonoid.lean").exists()
        assert exp_mod.scan_for_leaks(out) == []
