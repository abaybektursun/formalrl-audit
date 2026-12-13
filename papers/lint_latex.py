#!/usr/bin/env python3
"""Comprehensive static LaTeX & BibTeX syntax/integrity linter for PAPER_P6_RLVR_CALCULUS.tex."""

from __future__ import annotations

import re
import sys
from pathlib import Path


def strip_comments(line: str) -> str:
    out = []
    escaped = False
    for ch in line:
        if ch == "%" and not escaped:
            break
        out.append(ch)
        escaped = (ch == "\\") and not escaped
    return "".join(out)


def extract_brace_arg(text: str, pos: int) -> tuple[str, int]:
    """Given pos at '{', return (inside_text, index_after_closing_brace)."""
    assert text[pos] == "{"
    depth = 0
    i = pos
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[pos + 1 : i], i + 1
        i += 1
    raise ValueError(f"Unclosed brace at offset {pos}")


def lint_tex(tex_path: Path, bib_path: Path) -> int:
    text = tex_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    errors: list[str] = []
    warnings: list[str] = []

    # 0. Non-ASCII check (pdflatex safety)
    for lineno, raw in enumerate(lines, 1):
        bad = [c for c in raw if ord(c) > 127]
        if bad:
            errors.append(f"Line {lineno}: non-ASCII character(s) {bad} in .tex")

    # 1. Environment balance
    env_stack: list[tuple[str, int]] = []
    env_re = re.compile(r"\\(begin|end)\{([^}]+)\}")
    math_envs = {"equation", "equation*", "align", "align*", "gather", "gather*", "multline", "multline*"}
    in_math_env_lines: set[int] = set()
    active_math_envs = 0
    for lineno, raw in enumerate(lines, 1):
        line = strip_comments(raw)
        if active_math_envs > 0:
            in_math_env_lines.add(lineno)
        for m in env_re.finditer(line):
            kind, name = m.group(1), m.group(2)
            if kind == "begin":
                env_stack.append((name, lineno))
                if name in math_envs:
                    active_math_envs += 1
                    in_math_env_lines.add(lineno)
            else:
                if name in math_envs:
                    active_math_envs = max(0, active_math_envs - 1)
                if not env_stack:
                    errors.append(f"Line {lineno}: unmatched \\end{{{name}}}")
                else:
                    top_name, top_line = env_stack.pop()
                    if top_name != name:
                        errors.append(
                            f"Line {lineno}: \\end{{{name}}} closes \\begin{{{top_name}}} from line {top_line}"
                        )
    for name, lineno in env_stack:
        errors.append(f"Line {lineno}: unclosed \\begin{{{name}}}")

    # 2. Brace balance ({} and \[\])
    brace_depth = 0
    disp_open_line: int | None = None
    for lineno, raw in enumerate(lines, 1):
        line = strip_comments(raw)
        if disp_open_line is not None:
            in_math_env_lines.add(lineno)
        i = 0
        n = len(line)
        while i < n:
            if line[i] == "\\":
                if i + 1 < n and line[i + 1] == "[":
                    if disp_open_line is not None:
                        errors.append(f"Line {lineno}: nested \\[ (already open at line {disp_open_line})")
                    disp_open_line = lineno
                    in_math_env_lines.add(lineno)
                    i += 2
                    continue
                if i + 1 < n and line[i + 1] == "]":
                    if disp_open_line is None:
                        errors.append(f"Line {lineno}: unmatched \\]")
                    disp_open_line = None
                    i += 2
                    continue
                i += 2
                continue
            if line[i] == "{":
                brace_depth += 1
            elif line[i] == "}":
                brace_depth -= 1
                if brace_depth < 0:
                    errors.append(f"Line {lineno}: negative brace depth (extra '}}')")
                    brace_depth = 0
            i += 1
    if brace_depth != 0:
        errors.append(f"EOF: unbalanced curly braces (net depth = {brace_depth})")
    if disp_open_line is not None:
        errors.append(f"Line {disp_open_line}: unclosed \\[")

    # 3. Inline $ balance
    in_math = False
    for lineno, raw in enumerate(lines, 1):
        line = strip_comments(raw)
        if not line.strip() and in_math:
            errors.append(f"Line {lineno}: blank line while inline $ math mode is open")
            in_math = False
        i = 0
        while i < len(line):
            if line[i] == "\\":
                i += 2
                continue
            if line[i] == "$":
                if i + 1 < len(line) and line[i + 1] == "$":
                    warnings.append(f"Line {lineno}: $$ used (prefer \\[...\\])")
                    i += 2
                    continue
                in_math = not in_math
            i += 1
    if in_math:
        errors.append("EOF: unclosed inline $ math delimiter")

    # 4. Labels vs \ref / \eqref
    stripped_full = "\n".join(strip_comments(l) for l in lines)
    labels = set(re.findall(r"\\label\{([^}]+)\}", stripped_full))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", stripped_full))
    for r in sorted(refs - labels):
        errors.append(f"Undefined reference: \\ref{{{r}}}")

    # 5. Citations vs \bibitem and references.bib
    cite_raw = re.findall(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", stripped_full)
    cited: set[str] = set()
    for group in cite_raw:
        for key in group.split(","):
            k = key.strip()
            if k:
                cited.add(k)
    bibitems = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", stripped_full))
    for k in sorted(cited - bibitems):
        errors.append(f"Missing \\bibitem for citation key: {k}")
    for k in sorted(bibitems - cited):
        warnings.append(f"Uncited \\bibitem key: {k}")

    if bib_path.exists():
        bib_text = bib_path.read_text(encoding="utf-8")
        bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_text))
        for k in sorted(cited - bib_keys):
            errors.append(f"Missing references.bib entry for citation key: {k}")
        for k in sorted(bib_keys - cited):
            warnings.append(f"Unused references.bib entry: {k}")

    # 6. Tabular column count consistency (nested-brace safe!)
    tab_idx = 0
    pos = 0
    while True:
        start = stripped_full.find(r"\begin{tabular}", pos)
        if start == -1:
            break
        tab_idx += 1
        spec_start = start + len(r"\begin{tabular}")
        colspec, body_start = extract_brace_arg(stripped_full, spec_start)
        end = stripped_full.find(r"\end{tabular}", body_start)
        if end == -1:
            errors.append(f"Table #{tab_idx}: missing \\end{{tabular}}")
            break
        body = stripped_full[body_start:end]
        pos = end + len(r"\end{tabular}")
        clean_spec = re.sub(r"@\{[^}]*\}", "", colspec)
        ncols = sum(1 for c in clean_spec if c in "lcrpX")
        for row in body.split(r"\\"):
            row_no_rules = re.sub(
                r"\\(?:toprule|midrule|bottomrule|hline|cline\{[^}]*\})\s*",
                "",
                row.strip(),
            ).strip()
            if not row_no_rules or r"\multicolumn" in row_no_rules:
                continue
            amps = len(re.findall(r"(?<!\\)&", row_no_rules))
            if amps + 1 != ncols:
                errors.append(
                    f"Table #{tab_idx}: expected {ncols} cols ({colspec}), found {amps + 1} in row: {row_no_rules[:80]}"
                )

    # 7. Unescaped underscore outside math / safe commands
    for lineno, raw in enumerate(lines, 1):
        if lineno in in_math_env_lines:
            continue
        line = strip_comments(raw)
        s = re.sub(r"\\leanref\{[^}]*\}", "", line)
        s = re.sub(r"\\detokenize\{[^}]*\}", "", s)
        s = re.sub(r"\\(?:label|ref|eqref|cite[a-z]*|bibitem(?:\[[^\]]*\])?|url|href)\{[^}]*\}", "", s)
        s = re.sub(r"\$[^$]*\$", "", s)
        if re.search(r"(?<!\\)_", s):
            errors.append(f"Line {lineno}: unescaped '_' outside math mode: {s.strip()[:90]}")

    print(f"=== LaTeX Lint Summary for {tex_path.name} ===")
    print(f"Lines       : {len(lines)}")
    print(f"Tables      : {tab_idx} (all column counts checked)")
    print(f"Labels      : {len(labels)} (referenced: {len(refs)})")
    print(f"Citations   : {len(cited)} (bibitems: {len(bibitems)}, bib matched: {bib_path.exists()})")
    print(f"Errors      : {len(errors)}")
    print(f"Warnings    : {len(warnings)}")
    for e in errors:
        print(f"  [ERROR] {e}")
    for w in warnings:
        print(f"  [WARN]  {w}")
    return 1 if errors else 0


if __name__ == "__main__":
    pub_dir = Path(__file__).resolve().parent
    tex_target = Path(sys.argv[1]) if len(sys.argv) > 1 else pub_dir / "PAPER_P6_RLVR_CALCULUS.tex"
    bib_target = Path(sys.argv[2]) if len(sys.argv) > 2 else pub_dir / "references.bib"
    sys.exit(lint_tex(tex_target, bib_target))
