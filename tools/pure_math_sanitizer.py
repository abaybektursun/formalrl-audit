#!/usr/bin/env python3
"""Fail-closed pure-mathematics sanitizer for Lean 4 files & FormalRL-Bench / air-gapped Fable runs.

Modeled directly on our air-gapped Wave 5B Fable 5.2 pure-math workspace builder:
  1. Rewrites all AI/ML/RL/hardware/arXiv/author/project-domain tokens in Lean files or directories
     into neutral pure-mathematics terminology (preserving mathematical structure and Lean syntax).
  2. Executes an ironclad fail-closed post-sanitization leak audit across every output file: if even
     ONE forbidden AI/ML/RL/arXiv/author/project token survives, exits with code 1 and reports exact
     `(file, line, col, token)` coordinates.
  3. Optionally checks Lean kernel hygiene (`--check-hygiene`: rejects `sorry`, `admit`, `axiom `,
     `unsafe`, `partial`, `implemented_by`, `native_decide`, `ofReduceBool`, `trustCompiler`, `sorryAx`).

Usage:
  python3 tools/pure_math_sanitizer.py --input src.lean --output clean.lean
  python3 tools/pure_math_sanitizer.py --input lean_dir/ --output clean_dir/
  python3 tools/pure_math_sanitizer.py --input clean_dir/ --check-only
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import sys
from typing import Any, Sequence

__all__ = [
    "SANITIZE_RULES",
    "FORBIDDEN_LEAK_RE",
    "HYGIENE_FORBIDDEN_RE",
    "LeakHit",
    "SanitizeReport",
    "sanitize_text",
    "audit_leaks",
    "audit_hygiene",
    "sanitize_path",
    "main",
]

# Ordered deterministic pure-math replacements (longest / most specific phrases first)
SANITIZE_RULES: list[tuple[str, str]] = [
    # arXiv identifiers & citation markers
    (r"arXiv:\s*\d{4}\.\d{4,5}(?:v\d+)?", "Ref-Work"),
    (r"\b(?:19|20|2[1-9])\d{2}\.\d{4,5}(?:v\d+)?\b", "Ref-Id"),
    # Project / vault / theorem / kill tags
    (r"THM-[A-Z][0-9]+(?:\.[0-9]+)?", "Theorem-Ref"),
    (r"KILL-[A-Z][0-9]+-[A-Za-z0-9_-]+", "Refutation-Case"),
    (r"KILL-[A-Z][0-9]+", "Refutation-Case"),
    (r"LAW-A[0-9]+", "Invariant-Ref"),
    (r"HaloUnified", "PureMathSuite"),
    (r"FormalRL-Audit", "FormalVerifySuite"),
    (r"FormalRL-Bench", "PureMathBench"),
    (r"FormalRL", "PureMath"),
    (r"Inkling-2-Mini's", "an expansive map's"),
    (r"Inkling-2-Mini", "expansive benchmark"),
    (r"Inkling", "ExpansiveMap"),
    (r"KernelForge", "OperatorBench"),
    (r"White\s*Circle|WhiteCircle", "AuditCheck"),
    (r"LoopCD-Hidden", "terminal extrapolation"),
    (r"LoopCD", "terminal extrapolation"),
    (r"MiMiMo", "multi-stage"),
    (r"\bHalo\b", "System"),
    (r"\bhalo\b", "system"),
    (r"\bFable\b", "Prover"),
    (r"\bfable\b", "prover"),
    (r"\bVault\b", "Reference"),
    (r"\bvault\b", "reference"),
    # Labs, frameworks & paper/author names
    (r"\b(?:DeepMind|Google|OpenAI|Anthropic|DeepSeek|Qwen|Meta|NVIDIA|ByteDance)\b", "ResearchGroup"),
    (r"\b(?:Kool|Shao|Liu|Wang|Schulman|Sutton|Barto|Rafailov|Zeng|Williams|Scarf|"
     r"Kakade|Langford|Haarnoja|Espeholt|Munos|Azar|Ethayarajh|Meng|Hong|Razin|"
     r"Pardo|Thomas|Nota|Achiam|Engstrom|Ilyas|Vojnovic|Mroueh|Ouyang|Christiano|"
     r"Baird|Tsitsiklis|Watkins|Hasselt|Fujimoto|Kocsis|Szepesvari|Degris|Imani|"
     r"Levine|Abbeel|Jordan|Gao|Nazemi)\b", "AuthorRef"),
    (r"\b(?:OpenRLHF|CleanRL|PyTorch|TorchLean|DeepGEMM|Tinker|verl|TRL|vLLM|SGLang)\b", "RuntimeLib"),
    (r"\b(?:Dr\.\s*GRPO|DrGRPO|ExGRPO|AR3PO|GRPO|DAPO|GSPO|CISPO|PPO|TRPO|GAE|NPG|NAC|SAC|"
     r"V-?trace|IMPALA|Retrace|DPO|DPOP|IPO|KTO|SimPO|ORPO|VAPO|Nash-?MD|InstructGPT|ChatGPT|"
     r"REINFORCE\+\+|REINFORCE|TOPR|IcePop|TIS|MIS|RLVR|RLHF|RLOO)\b", "ScoreMethod"),
    (r"\b(?:Clip-Cov|KL-Cov|ClipCov|KLCov|LASER-D|Fair\s*Cast|Polar\s*Express|Dion3|Muon|AdamW)\b", "UpdateRule"),
    (r"\b(?:TEMPO|TreePO|HAPO|DDCA|ALP|EBPO|RTMC|BPO|OpLoRA|Kimi)\b", "SchemeRef"),
    (r"\b(?:Bradley-?Terry|Condorcet|Kahneman|Tversky|Bellman|Buhlmann)\b", "ClassicalModel"),
    (r"\b(?:MDPs?|critic|actor|bandit|episodic|episode|trajectory|logits?|preference|alignment|unalignment|SFT|NLL)\b", "DomainObj"),
    # Hardware & numeric precision domain tokens
    (r"\b(?:NVFP4|E2M1|E4M3|BF16|FP32|FP16|FP64|FP8|FP4|TF32)\b", "DyadicGrid"),
    (r"\b(?:H100|H200|B200|A100|SM89|SM90|SM100|SM103|SM120|CUDA|Triton|GPU|GPUs|SRAM|HBM|wgmma|tcgen05)\b", "GridUnit"),
    (r"\b(?:AI|ML|LLM|LLMs|RL|LoRA|PEFT|MoE|SSM|SWA)\b", "MathDomain"),
    # RL / ML prose & identifier vocabulary
    (r"rematerialization", "stage recomputation"),
    (r"Rematerialization", "Stage recomputation"),
    (r"\bremat\b", "recompute"),
    (r"checkpointing", "state caching"),
    (r"Checkpointing", "State caching"),
    (r"checkpoint", "cached state"),
    (r"Checkpoint", "Cached state"),
    (r"activation", "stage buffer"),
    (r"Activation", "Stage buffer"),
    (r"policy-gradient", "score-functional"),
    (r"Policy-gradient", "Score-functional"),
    (r"policy", "probability law"),
    (r"Policy", "Probability law"),
    (r"rollout", "sample draw"),
    (r"Rollout", "Sample draw"),
    (r"reward", "payoff"),
    (r"Reward", "Payoff"),
    (r"advantage", "centered weight"),
    (r"Advantage", "Centered weight"),
    (r"backward", "reverse-pass"),
    (r"Backward", "Reverse-pass"),
    (r"forward", "direct-pass"),
    (r"Forward", "Direct-pass"),
    (r"transformer", "iterated operator"),
    (r"Transformer", "Iterated operator"),
    (r"attention", "bilinear pairing"),
    (r"Attention", "Bilinear pairing"),
    (r"training", "optimization"),
    (r"Training", "Optimization"),
    (r"inference", "evaluation"),
    (r"Inference", "Evaluation"),
    (r"optimizer", "iteration rule"),
    (r"Optimizer", "Iteration rule"),
    (r"layer", "stage"),
    (r"Layer", "Stage"),
    (r"token", "symbol"),
    (r"Token", "Symbol"),
    (r"prompt", "context"),
    (r"Prompt", "Context"),
    (r"action", "outcome"),
    (r"Action", "Outcome"),
    (r"gradient", "derivative"),
    (r"Gradient", "Derivative"),
    (r"neural", "iterated"),
    (r"Neural", "Iterated"),
    (r"Softmax3", "ExpSimplex3"),
    (r"softmax3", "expSimplex3"),
    (r"Softmax", "ExpFamily"),
    (r"softmax", "expFamily"),
    (r"Surprisal", "NegLogProb"),
    (r"surprisal", "negLogProb"),
    (r"Looped", "Iterated"),
    (r"looped", "iterated"),
    (r"Tabular", "Finite"),
    (r"tabular", "finite"),
    (r"RMS-normalized", "sphere-projected"),
    (r"\bRMS\b", "scaled-norm"),
]

# Fail-closed forbidden domain-token regex (modeled directly on build_fable_pure_math_ws.py + arXiv/author tokens)
FORBIDDEN_LEAK_RE = re.compile(
    r"(?:"
    r"\b(?:ai|ml|llm|llms|rl|rlvr|rlhf|rloo|grpo|drgrpo|dapo|gspo|cispo|ppo|trpo|gae|npg|nac|sac|"
    r"vtrace|impala|retrace|dpo|dpop|ipo|kto|simpo|orpo|vapo|nashmd|instructgpt|chatgpt|"
    r"reinforce|topr|icepop|tis|mis|lora|peft|"
    r"cuda|triton|pytorch|torchlean|verl|openrlhf|cleanrl|trl|tinker|vllm|sglang|"
    r"gpu|gpus|h100|h200|b200|a100|sm89|sm90|sm100|sm103|sm120|wgmma|tcgen05|"
    r"transformer|neural|attention|token|prompt|halo|inkling|muon|dion3|adamw|"
    r"kernelforge|whitecircle|bf16|fp4|fp8|fp16|fp32|fp64|tf32|e2m1|e4m3|nvfp4|"
    r"mimimo|loopcd|tempo|treepo|hapo|alp|ddca|kimi|exgrpo|ar3po|ebpo|rtmc|bpo|"
    r"oplora|remat|rematerialization|checkpoint|checkpointing|rollout|policy|reward|"
    r"advantage|optimizer|training|inference|activation|layer|vault|fable|softmax|"
    r"softmax3|surprisal|backward|forward|looped|gradient|rms|arxiv|"
    r"mdp|mdps|bellman|critic|actor|bandit|episode|episodic|trajectory|logit|logits|"
    r"preference|alignment|unalignment|sft|nll|condorcet|kahneman|tversky|buhlmann|"
    r"deepmind|openai|anthropic|deepseek|qwen|nvidia|bytedance|"
    r"kool|shao|schulman|sutton|barto|rafailov|williams|kakade|langford|haarnoja|"
    r"espeholt|munos|azar|ethayarajh|meng|hong|razin|pardo|thomas|nota|achiam|"
    r"engstrom|ilyas|vojnovic|mroueh|ouyang|christiano|baird|tsitsiklis|watkins|"
    r"hasselt|fujimoto|kocsis|szepesvari|degris|imani|levine|abbeel|jordan|gao|nazemi|zeng|liu|wang)\b"
    r"|THM-|KILL-|LAW-A\d|clip-cov|kl-cov|laser-d|fair\s+cast|polar\s+express|v-trace|nash-md|bradley-terry|rl-audit"
    r"|\b(?:19|20|2[1-9])\d{2}\.\d{4,5}(?:v\d+)?\b"
    r")",
    re.IGNORECASE,
)

HYGIENE_FORBIDDEN_RE = re.compile(
    r"(\bsorry\b|\badmit\b|\baxiom\s|\bunsafe\b|\bpartial\b|"
    r"implemented_by|native_decide|ofReduceBool|trustCompiler|sorryAx)"
)


@dataclass(frozen=True)
class LeakHit:
    file: str
    line: int
    col: int
    token: str
    preview: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SanitizeReport:
    files_processed: int
    leak_hits: list[LeakHit]
    hygiene_hits: list[LeakHit]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "files_processed": self.files_processed,
            "leak_hits": [h.to_dict() for h in self.leak_hits],
            "hygiene_hits": [h.to_dict() for h in self.hygiene_hits],
            "passed": self.passed,
        }


def sanitize_text(
    text: str,
    *,
    extra_rules: Sequence[tuple[str, str]] = (),
) -> str:
    """Apply all ordered pure-math sanitization rewrites to `text`."""
    out = text
    for pat, rep in list(extra_rules) + list(SANITIZE_RULES):
        out = re.sub(pat, rep, out)
    return out


def audit_leaks(text: str, *, file_label: str = "<string>") -> list[LeakHit]:
    """Fail-closed scan for any surviving AI/ML/RL/arXiv/author/project domain token."""
    hits: list[LeakHit] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for m in FORBIDDEN_LEAK_RE.finditer(line):
            hits.append(
                LeakHit(
                    file=file_label,
                    line=lineno,
                    col=m.start() + 1,
                    token=m.group(0),
                    preview=line.strip()[:120],
                )
            )
    return hits


def audit_hygiene(text: str, *, file_label: str = "<string>") -> list[LeakHit]:
    """Scan for Lean kernel-bypass / proof-hole tokens (`sorry`, `admit`, `axiom `, `native_decide`, etc.)."""
    hits: list[LeakHit] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for m in HYGIENE_FORBIDDEN_RE.finditer(line):
            hits.append(
                LeakHit(
                    file=file_label,
                    line=lineno,
                    col=m.start() + 1,
                    token=m.group(0),
                    preview=line.strip()[:120],
                )
            )
    return hits


def _collect_files(input_path: Path, extensions: tuple[str, ...]) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path not found: {input_path}")
    files: list[Path] = []
    for p in sorted(input_path.rglob("*")):
        if p.is_dir():
            continue
        if ".lake" in p.parts or ".git" in p.parts or "__pycache__" in p.parts:
            continue
        if p.name == "lake-manifest.json":
            continue
        if not extensions or p.suffix.lower() in extensions:
            files.append(p)
    return files


def sanitize_path(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    check_only: bool = False,
    in_place: bool = False,
    check_hygiene: bool = False,
    extensions: tuple[str, ...] = (".lean",),
    extra_rules: Sequence[tuple[str, str]] = (),
) -> SanitizeReport:
    """Sanitize and/or audit a Lean file or directory fail-closed."""
    src_root = Path(input_path)
    files = _collect_files(src_root, extensions)

    if not check_only and not in_place and output_path is None:
        raise ValueError("Provide --output PATH, --in-place, or --check-only")

    out_root = Path(output_path) if output_path is not None else None
    leak_hits: list[LeakHit] = []
    hygiene_hits: list[LeakHit] = []

    for src in files:
        raw = src.read_text(encoding="utf-8")
        processed = raw if check_only else sanitize_text(raw, extra_rules=extra_rules)

        rel_label = src.name if src_root.is_file() else str(src.relative_to(src_root))

        if not check_only:
            if in_place:
                dst = src
            else:
                assert out_root is not None
                dst = out_root if src_root.is_file() else (out_root / src.relative_to(src_root))
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(processed, encoding="utf-8")

        leak_hits.extend(audit_leaks(processed, file_label=rel_label))
        if check_hygiene:
            hygiene_hits.extend(audit_hygiene(processed, file_label=rel_label))

    passed = (len(leak_hits) == 0) and (len(hygiene_hits) == 0)
    return SanitizeReport(
        files_processed=len(files),
        leak_hits=leak_hits,
        hygiene_hits=hygiene_hits,
        passed=passed,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pure_math_sanitizer",
        description="Fail-closed pure-math sanitizer & leak auditor for Lean 4 files/directories.",
    )
    parser.add_argument("--input", required=True, help="Input `.lean` file or directory.")
    parser.add_argument("--output", default=None, help="Output file or directory for sanitized output.")
    parser.add_argument("--check-only", action="store_true", help="Audit input without rewriting files.")
    parser.add_argument("--in-place", action="store_true", help="Rewrite input files in place.")
    parser.add_argument("--check-hygiene", action="store_true", help="Also fail on Lean proof-hole/bypass tokens.")
    parser.add_argument(
        "--all-files",
        action="store_true",
        help="Scan all non-hidden text files in directory (not only `.lean`).",
    )
    parser.add_argument(
        "--extra-rules",
        default=None,
        help="Optional JSON file mapping regex pattern -> replacement string.",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON audit report.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    extra_rules: list[tuple[str, str]] = []
    if args.extra_rules:
        raw_map = json.loads(Path(args.extra_rules).read_text(encoding="utf-8"))
        if not isinstance(raw_map, dict):
            print("ERROR: --extra-rules JSON must be an object mapping regex -> replacement.", file=sys.stderr)
            return 2
        extra_rules = [(str(k), str(v)) for k, v in raw_map.items()]

    exts = () if args.all_files else (".lean",)
    report = sanitize_path(
        args.input,
        args.output,
        check_only=args.check_only,
        in_place=args.in_place,
        check_hygiene=args.check_hygiene,
        extensions=exts,
        extra_rules=extra_rules,
    )

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0 if report.passed else 1

    if not report.passed:
        print(
            f"[PURE-MATH SANITIZER FAILED] {len(report.leak_hits)} domain leak(s), "
            f"{len(report.hygiene_hits)} hygiene hit(s) across {report.files_processed} file(s):"
        )
        for h in report.leak_hits[:40]:
            print(f"  [LEAK]    {h.file}:{h.line}:{h.col} token={h.token!r} | {h.preview}")
        for h in report.hygiene_hits[:40]:
            print(f"  [HYGIENE] {h.file}:{h.line}:{h.col} token={h.token!r} | {h.preview}")
        return 1

    print(
        f"[ZERO-LEAK AUDIT PASS] 0 forbidden AI/ML/RL/arXiv/author tokens across "
        f"{report.files_processed} file(s)!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
