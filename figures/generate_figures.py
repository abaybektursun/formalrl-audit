#!/usr/bin/env python3
"""Generate publication-grade, watermarked dual-format (SVG / PDF / PNG) figures for FormalRL-Audit.

Every curve, limit cycle, Pfaffian decay trace, quantization curl bar, and 128-significand
barcode is computed deterministically from the exact mathematical models in `reproducers/01`,
`02`, `03`, and `06` plus primary-source GPU measurements from `evidence/EMPIRICAL_PROOF_OF_IMPACT.md`.

Uses a self-contained deterministic vector Scene-Graph renderer emitting:
  1. Paper / arXiv ICML double-column vectors (`figures/paper/<name>.{pdf,svg}` — `6.75 in` wide)
  2. Web / Blog / X / HN 16:9 assets (`figures/web/<name>.{svg,png}` — `1200 x 675 px`, 2x supersampled PNG)
  3. Top-level canonical copies (`figures/<name>.{svg,pdf,png}`)

Every asset embeds the bottom-right credit watermark inside the outer border:
    Abay Bektursun · FormalRL-Audit (2026) · arXiv:2612.xxxxx · abay.tech
"""

from __future__ import annotations

import argparse
import html
import math
import shutil
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Colorblind-Safe Okabe-Ito / Distill Editorial Palette
# ---------------------------------------------------------------------------
PAL = {
    "bg": "#FFFFFF",
    "panel_bg": "#F8FAFC",
    "border": "#CBD5E1",
    "grid": "#E2E8F0",
    "ink": "#0F172A",
    "slate": "#334155",
    "muted": "#64748B",
    "emerald": "#059669",
    "emerald_light": "#D1FAE5",
    "emerald_dark": "#047857",
    "crimson": "#DC2626",
    "crimson_light": "#FEE2E2",
    "amber": "#D97706",
    "amber_light": "#FEF3C7",
    "blue": "#0284C7",
    "blue_light": "#E0F2FE",
    "purple": "#7C3AED",
    "gold": "#EAB308",
}

FONT_PATHS = {
    ("sans", False): "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ("sans", True): "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ("mono", False): "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ("mono", True): "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ("serif", False): "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    ("serif", True): "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
}


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _hex_to_rgb_f(h: str) -> tuple[float, float, float]:
    r, g, b = _hex_to_rgb(h)
    return r / 255.0, g / 255.0, b / 255.0


def _pdf_safe_ascii(text: str) -> str:
    """Convert Unicode math symbols cleanly to WinAnsi/ASCII-safe glyphs for PDF Type1 streams."""
    repl = {
        "·": " * ",
        "×": "x",
        "−": "-",
        "—": "--",
        "–": "-",
        "≤": "<=",
        "≥": ">=",
        "≠": "!=",
        "≈": "~",
        "→": "->",
        "←": "<-",
        "↔": "<->",
        "±": "+/-",
        "°": "o",
        "ω": "w",
        "θ": "theta",
        "β": "beta",
        "ε": "eps",
        "λ": "lam",
        "γ": "gamma",
        "ℓ": "l",
        "Δ": "Delta",
        "Φ": "Phi",
        "Ψ": "Psi",
        "∇": "grad ",
        "∮": "oint ",
        "∧": " ^ ",
        "∈": " in ",
        "∀": "forall ",
        "‖": "||",
        "⟨": "<",
        "⟩": ">",
        "₀": "0",
        "₁": "1",
        "₂": "2",
        "₃": "3",
        "₋": "-",
        "²": "^2",
        "³": "^3",
        "⁴": "^4",
        "⁻": "-",
        "⁷": "7",
        "⁹": "9",
        "¹": "1",
        "⁶": "6",
        "✓": "OK",
        "↓": "v",
    }
    out = text
    for k, v in repl.items():
        out = out.replace(k, v)
    return out.encode("latin-1", errors="replace").decode("latin-1")


def _pdf_escape(s: str) -> str:
    s = _pdf_safe_ascii(s)
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


# ---------------------------------------------------------------------------
# Unified Vector Scene-Graph (Emits SVG + True Vector PDF 1.4 + 2x Antialiased PNG)
# ---------------------------------------------------------------------------


@dataclass
class Scene:
    """Coordinate system is canonical 1200 x 675 units; scales smoothly to ICML 6.75 in PDF/SVG."""

    width: float = 1200.0
    height: float = 675.0
    ops: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str | None = None,
        stroke: str | None = None,
        stroke_width: float = 1.0,
        rx: float = 0.0,
        alpha: float = 1.0,
    ) -> None:
        self.ops.append(
            (
                "rect",
                dict(x=x, y=y, w=w, h=h, fill=fill, stroke=stroke, sw=stroke_width, rx=rx, alpha=alpha),
            )
        )

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        stroke: str = PAL["ink"],
        stroke_width: float = 1.2,
        dash: tuple[float, float] | None = None,
        alpha: float = 1.0,
    ) -> None:
        self.ops.append(
            (
                "line",
                dict(x1=x1, y1=y1, x2=x2, y2=y2, stroke=stroke, sw=stroke_width, dash=dash, alpha=alpha),
            )
        )

    def polyline(
        self,
        pts: list[tuple[float, float]],
        *,
        stroke: str = PAL["ink"],
        stroke_width: float = 2.0,
        dash: tuple[float, float] | None = None,
        alpha: float = 1.0,
        clip: tuple[float, float, float, float] | None = None,
    ) -> None:
        if len(pts) < 2:
            return
        self.ops.append(
            (
                "polyline",
                dict(pts=pts, stroke=stroke, sw=stroke_width, dash=dash, alpha=alpha, clip=clip),
            )
        )

    def polygon(
        self,
        pts: list[tuple[float, float]],
        *,
        fill: str = PAL["ink"],
        stroke: str | None = None,
        stroke_width: float = 1.0,
        alpha: float = 1.0,
    ) -> None:
        if len(pts) < 3:
            return
        self.ops.append(
            ("polygon", dict(pts=pts, fill=fill, stroke=stroke, sw=stroke_width, alpha=alpha))
        )

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        *,
        fill: str | None = None,
        stroke: str | None = None,
        stroke_width: float = 1.2,
        alpha: float = 1.0,
    ) -> None:
        self.ops.append(
            ("circle", dict(cx=cx, cy=cy, r=r, fill=fill, stroke=stroke, sw=stroke_width, alpha=alpha))
        )

    def text(
        self,
        x: float,
        y: float,
        s: str,
        *,
        size: float = 13.0,
        color: str = PAL["ink"],
        bold: bool = False,
        family: str = "sans",
        anchor: str = "start",  # "start" | "middle" | "end"
        rotate: float = 0.0,
        alpha: float = 1.0,
    ) -> None:
        self.ops.append(
            (
                "text",
                dict(x=x, y=y, s=s, size=size, color=color, bold=bold, family=family, anchor=anchor, rotate=rotate, alpha=alpha),
            )
        )

    def add_watermark(self, watermark_text: str) -> None:
        """Render clean, uncroppable bottom-right watermark inside the outer figure frame."""
        pill_w = min(640.0, max(360.0, len(watermark_text) * 6.55 + 24.0))
        pill_h = 22.0
        px = self.width - pill_w - 16.0
        py = self.height - pill_h - 10.0
        self.rect(
            px,
            py,
            pill_w,
            pill_h,
            fill="#F8FAFC",
            stroke="#CBD5E1",
            stroke_width=0.9,
            rx=5.0,
            alpha=0.92,
        )
        self.text(
            self.width - 26.0,
            py + 14.5,
            watermark_text,
            size=10.5,
            color="#475569",
            bold=False,
            family="mono",
            anchor="end",
            alpha=0.92,
        )

    # ---- SVG Emitter ----
    def to_svg(self, *, phys_width: str | None = None, phys_height: str | None = None) -> str:
        w_attr = phys_width or f"{int(self.width)}"
        h_attr = phys_height or f"{int(self.height)}"
        defs: list[str] = []
        body: list[str] = []
        clip_idx = 0

        font_map = {
            "sans": "'DejaVu Sans', Inter, -apple-system, Helvetica, Arial, sans-serif",
            "serif": "'DejaVu Serif', Charter, Georgia, serif",
            "mono": "'DejaVu Sans Mono', 'JetBrains Mono', ui-monospace, Menlo, monospace",
        }

        for kind, kw in self.ops:
            alpha = kw.get("alpha", 1.0)
            op_attr = f' opacity="{alpha:.3f}"' if alpha < 0.999 else ""

            if kind == "rect":
                fill = kw["fill"] or "none"
                stroke = kw["stroke"] or "none"
                rx = f' rx="{kw["rx"]:.2f}"' if kw["rx"] > 0 else ""
                body.append(
                    f'<rect x="{kw["x"]:.2f}" y="{kw["y"]:.2f}" width="{kw["w"]:.2f}" height="{kw["h"]:.2f}"'
                    f'{rx} fill="{fill}" stroke="{stroke}" stroke-width="{kw["sw"]:.2f}"{op_attr}/>'
                )
            elif kind == "line":
                dash = f' stroke-dasharray="{kw["dash"][0]:.1f},{kw["dash"][1]:.1f}"' if kw["dash"] else ""
                body.append(
                    f'<line x1="{kw["x1"]:.2f}" y1="{kw["y1"]:.2f}" x2="{kw["x2"]:.2f}" y2="{kw["y2"]:.2f}"'
                    f' stroke="{kw["stroke"]}" stroke-width="{kw["sw"]:.2f}"{dash}{op_attr}/>'
                )
            elif kind == "polyline":
                clip_attr = ""
                if kw["clip"]:
                    cx, cy, cw, ch = kw["clip"]
                    clip_idx += 1
                    cid = f"c{clip_idx}"
                    defs.append(
                        f'<clipPath id="{cid}"><rect x="{cx:.2f}" y="{cy:.2f}" width="{cw:.2f}" height="{ch:.2f}"/></clipPath>'
                    )
                    clip_attr = f' clip-path="url(#{cid})"'
                dash = f' stroke-dasharray="{kw["dash"][0]:.1f},{kw["dash"][1]:.1f}"' if kw["dash"] else ""
                pts_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in kw["pts"])
                body.append(
                    f'<polyline points="{pts_str}" fill="none" stroke="{kw["stroke"]}"'
                    f' stroke-width="{kw["sw"]:.2f}" stroke-linejoin="round" stroke-linecap="round"{dash}{clip_attr}{op_attr}/>'
                )
            elif kind == "polygon":
                pts_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in kw["pts"])
                stroke = kw["stroke"] or "none"
                body.append(
                    f'<polygon points="{pts_str}" fill="{kw["fill"]}" stroke="{stroke}" stroke-width="{kw["sw"]:.2f}"{op_attr}/>'
                )
            elif kind == "circle":
                fill = kw["fill"] or "none"
                stroke = kw["stroke"] or "none"
                body.append(
                    f'<circle cx="{kw["cx"]:.2f}" cy="{kw["cy"]:.2f}" r="{kw["r"]:.2f}"'
                    f' fill="{fill}" stroke="{stroke}" stroke-width="{kw["sw"]:.2f}"{op_attr}/>'
                )
            elif kind == "text":
                fam = font_map.get(kw["family"], font_map["sans"])
                fw = ' font-weight="700"' if kw["bold"] else ""
                tr = f' transform="rotate({kw["rotate"]:.1f} {kw["x"]:.2f} {kw["y"]:.2f})"' if abs(kw["rotate"]) > 0.01 else ""
                body.append(
                    f'<text x="{kw["x"]:.2f}" y="{kw["y"]:.2f}" font-family="{fam}"'
                    f' font-size="{kw["size"]:.2f}" fill="{kw["color"]}" text-anchor="{kw["anchor"]}"{fw}{tr}{op_attr}>'
                    f'{html.escape(kw["s"])}</text>'
                )

        defs_block = f"<defs>{''.join(defs)}</defs>\n" if defs else ""
        return (
            f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_attr}" height="{h_attr}" '
            f'viewBox="0 0 {self.width:.0f} {self.height:.0f}">\n'
            f"{defs_block}"
            + "\n".join(body)
            + "\n</svg>\n"
        )

    # ---- True Native Vector PDF 1.4 Emitter (ICML 6.75 in = 486 pt width) ----
    def to_pdf_bytes(self, *, width_pt: float = 486.0) -> bytes:
        scale = width_pt / self.width
        height_pt = self.height * scale

        def sx(x: float) -> float:
            return x * scale

        def sy(y: float) -> float:
            return height_pt - y * scale

        cmds: list[str] = ["1 J 1 j"]  # round caps & joins
        extgstates: dict[int, float] = {}

        def set_alpha(alpha: float) -> str:
            key = max(1, min(100, int(round(alpha * 100))))
            if key == 100:
                return ""
            extgstates[key] = key / 100.0
            return f"/GS{key} gs "

        for kind, kw in self.ops:
            alpha = kw.get("alpha", 1.0)
            gs = set_alpha(alpha)

            if kind == "rect":
                x, y, w, h = sx(kw["x"]), sy(kw["y"] + kw["h"]), kw["w"] * scale, kw["h"] * scale
                cmds.append("q")
                if gs:
                    cmds.append(gs)
                if kw["fill"] and kw["stroke"]:
                    fr, fg, fb = _hex_to_rgb_f(kw["fill"])
                    sr, sg, sb = _hex_to_rgb_f(kw["stroke"])
                    cmds.append(f"{fr:.3f} {fg:.3f} {fb:.3f} rg {sr:.3f} {sg:.3f} {sb:.3f} RG {kw['sw']*scale:.3f} w {x:.2f} {y:.2f} {w:.2f} {h:.2f} re B")
                elif kw["fill"]:
                    fr, fg, fb = _hex_to_rgb_f(kw["fill"])
                    cmds.append(f"{fr:.3f} {fg:.3f} {fb:.3f} rg {x:.2f} {y:.2f} {w:.2f} {h:.2f} re f")
                elif kw["stroke"]:
                    sr, sg, sb = _hex_to_rgb_f(kw["stroke"])
                    cmds.append(f"{sr:.3f} {sg:.3f} {sb:.3f} RG {kw['sw']*scale:.3f} w {x:.2f} {y:.2f} {w:.2f} {h:.2f} re S")
                cmds.append("Q")

            elif kind == "line":
                sr, sg, sb = _hex_to_rgb_f(kw["stroke"])
                dash_cmd = f"[{kw['dash'][0]*scale:.2f} {kw['dash'][1]*scale:.2f}] 0 d " if kw["dash"] else ""
                cmds.append(
                    f"q {gs}{dash_cmd}{sr:.3f} {sg:.3f} {sb:.3f} RG {kw['sw']*scale:.3f} w "
                    f"{sx(kw['x1']):.2f} {sy(kw['y1']):.2f} m {sx(kw['x2']):.2f} {sy(kw['y2']):.2f} l S Q"
                )

            elif kind == "polyline":
                sr, sg, sb = _hex_to_rgb_f(kw["stroke"])
                dash_cmd = f"[{kw['dash'][0]*scale:.2f} {kw['dash'][1]*scale:.2f}] 0 d " if kw["dash"] else ""
                clip_cmd = ""
                if kw["clip"]:
                    cx, cy, cw, ch = kw["clip"]
                    clip_cmd = f"{sx(cx):.2f} {sy(cy + ch):.2f} {cw*scale:.2f} {ch*scale:.2f} re W n "
                pts = kw["pts"]
                segs = [f"{sx(pts[0][0]):.2f} {sy(pts[0][1]):.2f} m"]
                for px, py in pts[1:]:
                    segs.append(f"{sx(px):.2f} {sy(py):.2f} l")
                cmds.append(
                    f"q {clip_cmd}{gs}{dash_cmd}{sr:.3f} {sg:.3f} {sb:.3f} RG {kw['sw']*scale:.3f} w "
                    + " ".join(segs)
                    + " S Q"
                )

            elif kind == "polygon":
                pts = kw["pts"]
                segs = [f"{sx(pts[0][0]):.2f} {sy(pts[0][1]):.2f} m"]
                for px, py in pts[1:]:
                    segs.append(f"{sx(px):.2f} {sy(py):.2f} l")
                segs.append("h")
                fr, fg, fb = _hex_to_rgb_f(kw["fill"])
                if kw["stroke"]:
                    sr, sg, sb = _hex_to_rgb_f(kw["stroke"])
                    cmds.append(f"q {gs}{fr:.3f} {fg:.3f} {fb:.3f} rg {sr:.3f} {sg:.3f} {sb:.3f} RG {kw['sw']*scale:.3f} w " + " ".join(segs) + " B Q")
                else:
                    cmds.append(f"q {gs}{fr:.3f} {fg:.3f} {fb:.3f} rg " + " ".join(segs) + " f Q")

            elif kind == "circle":
                # 4-segment cubic Bezier circle approximation (k = 0.55228475)
                cx, cy, r = sx(kw["cx"]), sy(kw["cy"]), kw["r"] * scale
                k = 0.55228475 * r
                path = (
                    f"{cx + r:.2f} {cy:.2f} m "
                    f"{cx + r:.2f} {cy + k:.2f} {cx + k:.2f} {cy + r:.2f} {cx:.2f} {cy + r:.2f} c "
                    f"{cx - k:.2f} {cy + r:.2f} {cx - r:.2f} {cy + k:.2f} {cx - r:.2f} {cy:.2f} c "
                    f"{cx - r:.2f} {cy - k:.2f} {cx - k:.2f} {cy - r:.2f} {cx:.2f} {cy - r:.2f} c "
                    f"{cx + k:.2f} {cy - r:.2f} {cx + r:.2f} {cy - k:.2f} {cx + r:.2f} {cy:.2f} c"
                )
                cmds.append("q")
                if gs:
                    cmds.append(gs)
                if kw["fill"] and kw["stroke"]:
                    fr, fg, fb = _hex_to_rgb_f(kw["fill"])
                    sr, sg, sb = _hex_to_rgb_f(kw["stroke"])
                    cmds.append(f"{fr:.3f} {fg:.3f} {fb:.3f} rg {sr:.3f} {sg:.3f} {sb:.3f} RG {kw['sw']*scale:.3f} w {path} B")
                elif kw["fill"]:
                    fr, fg, fb = _hex_to_rgb_f(kw["fill"])
                    cmds.append(f"{fr:.3f} {fg:.3f} {fb:.3f} rg {path} f")
                elif kw["stroke"]:
                    sr, sg, sb = _hex_to_rgb_f(kw["stroke"])
                    cmds.append(f"{sr:.3f} {sg:.3f} {sb:.3f} RG {kw['sw']*scale:.3f} w {path} S")
                cmds.append("Q")

            elif kind == "text":
                fam = kw["family"]
                bold = kw["bold"]
                if fam == "mono":
                    fkey = "/F4" if bold else "/F3"
                    cw_factor = 0.60
                else:
                    fkey = "/F2" if bold else "/F1"
                    cw_factor = 0.52
                fsize = kw["size"] * scale
                raw_txt = _pdf_safe_ascii(kw["s"])
                est_w = len(raw_txt) * fsize * cw_factor
                tx, ty = sx(kw["x"]), sy(kw["y"])
                if kw["anchor"] == "middle":
                    dx_align = -0.5 * est_w
                elif kw["anchor"] == "end":
                    dx_align = -est_w
                else:
                    dx_align = 0.0
                rr, gg, bb = _hex_to_rgb_f(kw["color"])
                ang = -math.radians(kw["rotate"])
                ca, sa = math.cos(ang), math.sin(ang)
                ax = tx + dx_align * ca
                ay = ty + dx_align * sa
                cmds.append(
                    f"q {gs}{rr:.3f} {gg:.3f} {bb:.3f} rg BT {fkey} {fsize:.2f} Tf "
                    f"{ca:.4f} {sa:.4f} {-sa:.4f} {ca:.4f} {ax:.2f} {ay:.2f} Tm ({_pdf_escape(kw['s'])}) Tj ET Q"
                )

        stream_bytes = ("\n".join(cmds) + "\n").encode("latin-1")

        # Assemble valid PDF 1.4 object table
        objects: list[bytes] = []

        def add_obj(data: bytes) -> int:
            objects.append(data)
            return len(objects)

        f1 = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
        f2 = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
        f3 = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>")
        f4 = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier-Bold /Encoding /WinAnsiEncoding >>")

        gs_entries = []
        for k, val in sorted(extgstates.items()):
            gid = add_obj(f"<< /Type /ExtGState /ca {val:.3f} /CA {val:.3f} >>".encode("ascii"))
            gs_entries.append(f"/GS{k} {gid} 0 R")
        gs_dict = f"/ExtGState << {' '.join(gs_entries)} >>" if gs_entries else ""

        content_id = add_obj(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii") + stream_bytes + b"endstream"
        )
        # Placeholder for Pages (id = content_id + 1), Page (id = content_id + 2), Catalog (id = content_id + 3)
        pages_id = content_id + 1
        page_id = content_id + 2
        catalog_id = content_id + 3

        add_obj(f"<< /Type /Pages /Kids [{page_id} 0 R] /Count 1 >>".encode("ascii"))
        add_obj(
            (
                f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 {width_pt:.2f} {height_pt:.2f}] "
                f"/Resources << /Font << /F1 {f1} 0 R /F2 {f2} 0 R /F3 {f3} 0 R /F4 {f4} 0 R >> {gs_dict} >> "
                f"/Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        add_obj(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii"))

        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = [0]
        for idx, obj in enumerate(objects, 1):
            offsets.append(len(out))
            out.extend(f"{idx} 0 obj\n".encode("ascii"))
            out.extend(obj)
            out.extend(b"\nendobj\n")

        xref_pos = len(out)
        out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        out.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        out.extend(
            (
                f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
                f"startxref\n{xref_pos}\n%%EOF\n"
            ).encode("ascii")
        )
        return bytes(out)

    # ---- 2x Supersampled Antialiased PNG Emitter ----
    def to_png(self, path: Path, *, out_w: int = 1200, out_h: int = 675, ss: int = 2) -> None:
        W, H = out_w * ss, out_h * ss
        sx = W / self.width
        sy = H / self.height
        img = Image.new("RGBA", (W, H), (255, 255, 255, 255))
        draw = ImageDraw.Draw(img, "RGBA")
        font_cache: dict[tuple[str, bool, int], ImageFont.FreeTypeFont] = {}

        def get_font(family: str, bold: bool, size_px: float) -> ImageFont.FreeTypeFont:
            px = max(8, int(round(size_px * sx)))
            key = (family, bold, px)
            if key not in font_cache:
                fpath = FONT_PATHS.get((family, bold), FONT_PATHS[("sans", False)])
                font_cache[key] = ImageFont.truetype(fpath, px)
            return font_cache[key]

        def rgba(hex_c: str | None, alpha: float) -> tuple[int, int, int, int] | None:
            if not hex_c:
                return None
            r, g, b = _hex_to_rgb(hex_c)
            return (r, g, b, max(0, min(255, int(round(alpha * 255)))))

        def draw_dashed_segment(p1: tuple[float, float], p2: tuple[float, float], col: tuple[int, int, int, int], width_px: int, dash: tuple[float, float]) -> None:
            x1, y1 = p1
            x2, y2 = p2
            dist = math.hypot(x2 - x1, y2 - y1)
            if dist < 1e-6:
                return
            on_l, off_l = dash[0] * sx, dash[1] * sx
            ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
            pos = 0.0
            while pos < dist:
                end = min(dist, pos + on_l)
                draw.line([(x1 + ux * pos, y1 + uy * pos), (x1 + ux * end, y1 + uy * end)], fill=col, width=width_px)
                pos += on_l + off_l

        for kind, kw in self.ops:
            alpha = kw.get("alpha", 1.0)
            if kind == "rect":
                box = [kw["x"] * sx, kw["y"] * sy, (kw["x"] + kw["w"]) * sx, (kw["y"] + kw["h"]) * sy]
                fill = rgba(kw["fill"], alpha)
                outline = rgba(kw["stroke"], alpha)
                wpx = max(1, int(round(kw["sw"] * sx)))
                if kw["rx"] > 0:
                    draw.rounded_rectangle(box, radius=kw["rx"] * sx, fill=fill, outline=outline, width=wpx)
                else:
                    draw.rectangle(box, fill=fill, outline=outline, width=wpx)

            elif kind == "line":
                col = rgba(kw["stroke"], alpha)
                wpx = max(1, int(round(kw["sw"] * sx)))
                p1 = (kw["x1"] * sx, kw["y1"] * sy)
                p2 = (kw["x2"] * sx, kw["y2"] * sy)
                if kw["dash"]:
                    draw_dashed_segment(p1, p2, col, wpx, kw["dash"])
                else:
                    draw.line([p1, p2], fill=col, width=wpx)

            elif kind == "polyline":
                col = rgba(kw["stroke"], alpha)
                wpx = max(1, int(round(kw["sw"] * sx)))
                pts = [(x * sx, y * sy) for x, y in kw["pts"]]
                if kw["clip"]:
                    cx, cy, cw, ch = kw["clip"]
                    x0, y0, x1, y1 = cx * sx, cy * sy, (cx + cw) * sx, (cy + ch) * sy
                    pts = [(max(x0, min(x1, px)), max(y0, min(y1, py))) for px, py in pts]
                if kw["dash"]:
                    for i in range(len(pts) - 1):
                        draw_dashed_segment(pts[i], pts[i + 1], col, wpx, kw["dash"])
                else:
                    draw.line(pts, fill=col, width=wpx, joint="curve")

            elif kind == "polygon":
                pts = [(x * sx, y * sy) for x, y in kw["pts"]]
                draw.polygon(pts, fill=rgba(kw["fill"], alpha), outline=rgba(kw["stroke"], alpha))

            elif kind == "circle":
                cx, cy, r = kw["cx"] * sx, kw["cy"] * sy, kw["r"] * sx
                wpx = max(1, int(round(kw["sw"] * sx)))
                draw.ellipse(
                    [cx - r, cy - r, cx + r, cy + r],
                    fill=rgba(kw["fill"], alpha),
                    outline=rgba(kw["stroke"], alpha),
                    width=wpx,
                )

            elif kind == "text":
                fnt = get_font(kw["family"], kw["bold"], kw["size"])
                col = rgba(kw["color"], alpha)
                txt = kw["s"]
                bbox = draw.textbbox((0, 0), txt, font=fnt)
                tw = bbox[2] - bbox[0]
                th = bbox[3] - bbox[1]
                tx, ty = kw["x"] * sx, kw["y"] * sy
                if abs(kw["rotate"]) > 0.01:
                    # Render rotated label onto small RGBA layer
                    pad = 8 * ss
                    tmp = Image.new("RGBA", (int(tw + 2 * pad), int(th + 2 * pad)), (0, 0, 0, 0))
                    td = ImageDraw.Draw(tmp, "RGBA")
                    td.text((pad, pad - bbox[1]), txt, font=fnt, fill=col)
                    rot_img = tmp.rotate(-kw["rotate"], expand=True, resample=Image.Resampling.BICUBIC)
                    rw, rh = rot_img.size
                    img.alpha_composite(rot_img, (int(round(tx - rw / 2)), int(round(ty - rh / 2))))
                else:
                    if kw["anchor"] == "middle":
                        ax = tx - tw / 2
                    elif kw["anchor"] == "end":
                        ax = tx - tw
                    else:
                        ax = tx
                    # SVG y is text baseline; approximate baseline offset cleanly
                    ay = ty - th * 0.85
                    draw.text((ax, ay), txt, font=fnt, fill=col)

        final_rgb = img.convert("RGB").resize((out_w, out_h), Image.Resampling.LANCZOS)
        final_rgb.save(path, format="PNG", dpi=(300, 300), optimize=True)


# ---------------------------------------------------------------------------
# Figure 1: ALP / DDCA Hopf Limit Cycle vs THM-E9 Theorem LP
# ---------------------------------------------------------------------------


def build_fig1_hopf(watermark: str | None) -> Scene:
    """Exact data computed from the B=3 Hopf ODE + G=4 discrete LOO SGD (reproducers/01)."""
    B = 3
    beta_v = 0.90
    c_vec = np.array([-0.8, 0.0, 0.0], dtype=np.float64)
    R_a = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    L_a = np.array([0.2, 1.0, 0.0], dtype=np.float64)
    M0 = np.array([[2.5, 0.0], [0.0, 2.5], [0.0, 0.0]], dtype=np.float64)

    p_ref = np.exp(c_vec - c_vec.max())
    p_ref /= p_ref.sum()
    log_p_ref = np.log(p_ref)

    Ms = np.empty((B, 3, 2), dtype=np.float64)
    for k in range(B):
        ang = 2.0 * math.pi * k / B
        rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
        Ms[k] = M0 @ rot

    def eval_field(tx: float, ty: float, mode: str, kl_b: float) -> tuple[float, float, float]:
        gx = gy = u_tot = 0.0
        for b in range(3):
            M = Ms[b]
            z0 = M[0, 0] * tx + M[0, 1] * ty + c_vec[0]
            z1 = M[1, 0] * tx + M[1, 1] * ty + c_vec[1]
            z2 = c_vec[2]
            mz = max(z0, z1, z2)
            e0, e1, e2 = math.exp(z0 - mz), math.exp(z1 - mz), math.exp(z2 - mz)
            inv = 1.0 / (e0 + e1 + e2)
            p0, p1, p2 = e0 * inv, e1 * inv, e2 * inv
            jv = p0
            lv = 0.2 * p0 + p1
            mbx = p0 * M[0, 0] + p1 * M[1, 0]
            mby = p0 * M[0, 1] + p1 * M[1, 1]
            sx0, sy0 = M[0, 0] - mbx, M[0, 1] - mby
            sx1, sy1 = M[1, 0] - mbx, M[1, 1] - mby
            sx2, sy2 = -mbx, -mby
            gjx, gjy = p0 * sx0, p0 * sy0
            glx, gly = 0.2 * p0 * sx0 + p1 * sx1, 0.2 * p0 * sy0 + p1 * sy1
            lr0 = math.log(max(p0, 1e-30)) - log_p_ref[0]
            lr1 = math.log(max(p1, 1e-30)) - log_p_ref[1]
            lr2 = math.log(max(p2, 1e-30)) - log_p_ref[2]
            klv = p0 * lr0 + p1 * lr1 + p2 * lr2
            gklx = p0 * lr0 * sx0 + p1 * lr1 * sx1 + p2 * lr2 * sx2
            gkly = p0 * lr0 * sy0 + p1 * lr1 * sy1 + p2 * lr2 * sy2
            u_tot += jv * (1.0 - beta_v * lv) - kl_b * klv
            if mode == "naive":
                gx += gjx - beta_v * jv * glx - kl_b * gklx
                gy += gjy - beta_v * jv * gly - kl_b * gkly
            else:
                fac = 1.0 - beta_v * lv
                gx += fac * gjx - beta_v * jv * glx - kl_b * gklx
                gy += fac * gjy - beta_v * jv * gly - kl_b * gkly
        return gx / 3.0, gy / 3.0, u_tot / 3.0

    # Exact critical kl_beta
    Jv, Lv = float(p_ref @ R_a), float(p_ref @ L_a)
    Jraw = np.zeros((2, 2))
    Jkl1 = np.zeros((2, 2))
    for k in range(B):
        M = Ms[k]
        S = M - (p_ref @ M)[None, :]
        cov_M = (p_ref[:, None] * S).T @ S
        gJ = (p_ref * R_a) @ S
        gL = (p_ref * L_a) @ S
        HJ = ((p_ref * R_a)[:, None] * S).T @ S - Jv * cov_M
        HL = ((p_ref * L_a)[:, None] * S).T @ S - Lv * cov_M
        Jraw += (HJ - beta_v * (np.outer(gL, gJ) + Jv * HL)) / B
        Jkl1 += (-cov_M) / B
    kl_crit = (0.5 * np.trace(Jraw)) / (-0.5 * np.trace(Jkl1))
    kl_b = 0.92 * kl_crit

    def rk4(x0: float, y0: float, mode: str, n: int = 900, dt: float = 0.5):
        xs, ys, us = np.empty(n + 1), np.empty(n + 1), np.empty(n + 1)
        x, y = x0, y0
        xs[0], ys[0], us[0] = x, y, eval_field(x, y, mode, kl_b)[2]
        for i in range(n):
            k1x, k1y, _ = eval_field(x, y, mode, kl_b)
            k2x, k2y, _ = eval_field(x + 0.5 * dt * k1x, y + 0.5 * dt * k1y, mode, kl_b)
            k3x, k3y, _ = eval_field(x + 0.5 * dt * k2x, y + 0.5 * dt * k2y, mode, kl_b)
            k4x, k4y, _ = eval_field(x + dt * k3x, y + dt * k3y, mode, kl_b)
            x += (dt / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)
            y += (dt / 6.0) * (k1y + 2 * k2y + 2 * k3y + k4y)
            xs[i + 1], ys[i + 1], us[i + 1] = x, y, eval_field(x, y, mode, kl_b)[2]
        return xs, ys, us

    in_x, in_y, in_u = rk4(0.15, 0.0, "naive", 950)
    out_x, out_y, _ = rk4(1.20, 0.0, "naive", 750)
    lp_x, lp_y, lp_u = rk4(0.50, 0.45, "lp", 1200)

    # Discrete G=4 LOO SGD (reproducers/01 seed 2026)
    rng = np.random.default_rng(2026)
    n_sgd = 10000
    lr = 0.08
    u_n = rng.random((n_sgd, 3, 4)).tolist()
    u_lp = rng.random((n_sgd, 3, 4)).tolist()
    Ms_l = Ms.tolist()
    c0, c1, c2 = c_vec.tolist()
    lp0, lp1, lp2 = log_p_ref.tolist()
    R_l = [1.0, 0.0, 0.0]
    L_l = [0.2, 1.0, 0.0]

    def run_sgd(mode: str, u_all):
        tx, ty = 0.5, 0.0
        traj = np.empty((n_sgd, 2))
        for st in range(n_sgd):
            gx = gy = 0.0
            for b in range(3):
                M = Ms_l[b]
                z0 = M[0][0] * tx + M[0][1] * ty + c0
                z1 = M[1][0] * tx + M[1][1] * ty + c1
                mz = max(z0, z1, c2)
                e0, e1, e2 = math.exp(z0 - mz), math.exp(z1 - mz), math.exp(c2 - mz)
                inv = 1.0 / (e0 + e1 + e2)
                p0, p1, p2 = e0 * inv, e1 * inv, e2 * inv
                p01 = p0 + p1
                mbx, mby = p0 * M[0][0] + p1 * M[1][0], p0 * M[0][1] + p1 * M[1][1]
                sx = (M[0][0] - mbx, M[1][0] - mbx, -mbx)
                sy = (M[0][1] - mby, M[1][1] - mby, -mby)
                ub = u_all[st][b]
                acts = tuple(0 if u < p0 else (1 if u < p01 else 2) for u in ub)
                rs = tuple(R_l[a] for a in acts)
                ls = tuple(L_l[a] for a in acts)
                sr, sl = sum(rs), sum(ls)
                pgx = pgy = 0.0
                for g in range(4):
                    rl, ll = (sr - rs[g]) / 3.0, (sl - ls[g]) / 3.0
                    adv = (rs[g] - rl) - beta_v * rl * (ls[g] - ll) if mode == "naive" else (1.0 - beta_v * ll) * (rs[g] - rl) - beta_v * rl * (ls[g] - ll)
                    pgx += adv * sx[acts[g]]
                    pgy += adv * sy[acts[g]]
                klx = p0 * (math.log(max(p0, 1e-30)) - lp0) * sx[0] + p1 * (math.log(max(p1, 1e-30)) - lp1) * sx[1] + p2 * (math.log(max(p2, 1e-30)) - lp2) * sx[2]
                kly = p0 * (math.log(max(p0, 1e-30)) - lp0) * sy[0] + p1 * (math.log(max(p1, 1e-30)) - lp1) * sy[1] + p2 * (math.log(max(p2, 1e-30)) - lp2) * sy[2]
                gx += 0.25 * pgx - kl_b * klx
                gy += 0.25 * pgy - kl_b * kly
            tx += lr * gx / 3.0
            ty += lr * gy / 3.0
            traj[st, 0], traj[st, 1] = tx, ty
        return traj

    sgd_n = run_sgd("naive", u_n)
    sgd_lp = run_sgd("lp", u_lp)
    ang_n = np.unwrap(np.arctan2(sgd_n[2000:, 1], sgd_n[2000:, 0]))
    revs_n = abs(float((ang_n[-1] - ang_n[0]) / (2.0 * math.pi)))
    U_sgd_n = [eval_field(float(y[0]), float(y[1]), "naive", kl_b)[2] for y in sgd_n[::25]]
    U_sgd_lp = [eval_field(float(y[0]), float(y[1]), "lp", kl_b)[2] for y in sgd_lp[::25]]
    ang_trace_n = np.unwrap(np.arctan2(sgd_n[::25, 1], sgd_n[::25, 0])) / (2.0 * math.pi)
    ang_trace_lp = np.unwrap(np.arctan2(sgd_lp[::25, 1], sgd_lp[::25, 0])) / (2.0 * math.pi)

    # Compose Scene
    sc = Scene(1200, 675)
    sc.rect(0, 0, 1200, 675, fill=PAL["bg"])
    sc.rect(8, 8, 1184, 659, fill=None, stroke=PAL["grid"], stroke_width=1.2, rx=10)

    # Header
    sc.text(30, 38, "Figure 1 · Multi-Context ALP/DDCA Supercritical Hopf Limit Cycle vs THM-E9 Theorem LP", size=19, bold=True, family="serif")
    sc.text(30, 58, "Shared-parameter B = 3 prompts (β = 0.90, β_KL = 0.2357): omitting (1 − βℓ₁L̄₋g) traps policy ascent in a closed orbit; THM-E9 snaps straight to θ* with 0 extra rollouts.", size=12, color=PAL["muted"])

    # ---- Panel A: Phase Portrait (Left 60%) ----
    axA = (74.0, 96.0, 560.0, 496.0)
    sc.rect(*axA, fill=PAL["panel_bg"], stroke=PAL["border"], stroke_width=1.2, rx=4)
    sc.text(axA[0], axA[1] - 10, "A. Policy Phase Portrait (θ₀, θ₁) — RK4 ODE + Discrete G=4 LOO SGD", size=13.5, bold=True)

    lim = 1.32
    toAx = lambda x: axA[0] + ((x + lim) / (2 * lim)) * axA[2]
    toAy = lambda y: axA[1] + ((lim - y) / (2 * lim)) * axA[3]

    # Grid
    for g in (-1.0, -0.5, 0.0, 0.5, 1.0):
        sc.line(toAx(g), axA[1], toAx(g), axA[1] + axA[3], stroke=PAL["grid"], stroke_width=1.0)
        sc.line(axA[0], toAy(g), axA[0] + axA[2], toAy(g), stroke=PAL["grid"], stroke_width=1.0)
        sc.text(toAx(g), axA[1] + axA[3] + 18, f"{g:.1f}", size=10.5, color=PAL["muted"], family="mono", anchor="middle")
        sc.text(axA[0] - 8, toAy(g) + 4, f"{g:.1f}", size=10.5, color=PAL["muted"], family="mono", anchor="end")
    sc.line(toAx(0), axA[1], toAx(0), axA[1] + axA[3], stroke="#94A3B8", stroke_width=1.2)
    sc.line(axA[0], toAy(0), axA[0] + axA[2], toAy(0), stroke="#94A3B8", stroke_width=1.2)

    # Subtle streamlines (13x13 grid)
    for ix in range(13):
        for iy in range(13):
            x = -1.18 + (2.36 * ix) / 12.0
            y = -1.18 + (2.36 * iy) / 12.0
            fx, fy, _ = eval_field(x, y, "naive", kl_b)
            mag = math.hypot(fx, fy)
            if mag < 1e-6:
                continue
            ln = min(0.11, 0.045 + 0.14 * mag)
            x2, y2 = x + (fx / mag) * ln, y + (fy / mag) * ln
            sc.line(toAx(x), toAy(y), toAx(x2), toAy(y2), stroke="#94A3B8", stroke_width=1.0, alpha=0.45)

    # Discrete G=4 SGD ribbon (crimson translucent)
    sgd_pts = [(toAx(float(sgd_n[i, 0])), toAy(float(sgd_n[i, 1]))) for i in range(2000, n_sgd, 5)]
    sc.polyline(sgd_pts, stroke=PAL["crimson"], stroke_width=1.2, alpha=0.22, clip=axA)

    # Outer & inner RK4 Naive spirals
    out_pts = [(toAx(float(out_x[i])), toAy(float(out_y[i]))) for i in range(0, len(out_x), 2)]
    sc.polyline(out_pts, stroke=PAL["crimson"], stroke_width=1.6, dash=(5, 3), alpha=0.65, clip=axA)
    in_pts = [(toAx(float(in_x[i])), toAy(float(in_y[i]))) for i in range(0, len(in_x), 2)]
    sc.polyline(in_pts, stroke=PAL["crimson"], stroke_width=2.6, clip=axA)

    # THM-E9 Theorem LP exact trajectory (snaps straight to origin!)
    lp_pts = [(toAx(float(lp_x[i])), toAy(float(lp_y[i]))) for i in range(0, len(lp_x), 2)]
    sc.polyline(lp_pts, stroke=PAL["emerald"], stroke_width=3.2, clip=axA)
    # Also draw a second THM-E9 ray from (1.20, 0)
    lp2_x, lp2_y, _ = rk4(1.20, 0.0, "lp", 1200)
    sc.polyline([(toAx(float(lp2_x[i])), toAy(float(lp2_y[i]))) for i in range(0, len(lp2_x), 2)], stroke=PAL["emerald"], stroke_width=2.6, clip=axA)

    # Start markers & Optimum star
    sc.circle(toAx(0.15), toAy(0.0), 4.5, fill=PAL["crimson"], stroke="#FFFFFF", stroke_width=1.5)
    sc.circle(toAx(1.20), toAy(0.0), 4.5, fill=PAL["slate"], stroke="#FFFFFF", stroke_width=1.5)
    sc.circle(toAx(0.0), toAy(0.0), 7.0, fill=PAL["emerald"], stroke="#FFFFFF", stroke_width=2.0)

    # In-plot callout pills (non-overlapping top-left and bottom-left)
    sc.rect(axA[0] + 12, axA[1] + 12, 246, 54, fill="#FFFFFF", stroke=PAL["crimson"], stroke_width=1.2, rx=6, alpha=0.95)
    sc.text(axA[0] + 22, axA[1] + 32, "Naive ALP Closed Orbit (L2)", size=12, bold=True, color=PAL["crimson"])
    sc.text(axA[0] + 22, axA[1] + 52, f"Loop ∫ ω·dθ = +0.1253 · {revs_n:.2f} rev", size=11, family="sans", color=PAL["slate"])

    sc.rect(axA[0] + 12, axA[1] + axA[3] - 64, 248, 52, fill="#FFFFFF", stroke=PAL["emerald"], stroke_width=1.2, rx=6, alpha=0.95)
    sc.text(axA[0] + 22, axA[1] + axA[3] - 43, "THM-E9 Theorem LP (L0 Fix)", size=12, bold=True, color=PAL["emerald"])
    sc.text(axA[0] + 22, axA[1] + axA[3] - 24, "curl ≤ 5.55e-17 · snaps to θ*=(0,0)", size=11, family="mono", color=PAL["slate"])

    sc.text(axA[0] + axA[2] / 2, axA[1] + axA[3] + 38, "Policy Parameter θ₀", size=12.5, bold=True, anchor="middle")
    sc.text(26, axA[1] + axA[3] / 2, "Policy Parameter θ₁", size=12.5, bold=True, anchor="middle", rotate=-90)

    # ---- Panel B Top: Scalar Utility U_KL(t) over 10k G=4 SGD steps ----
    axB1 = (700.0, 96.0, 466.0, 212.0)
    sc.rect(*axB1, fill=PAL["panel_bg"], stroke=PAL["border"], stroke_width=1.2, rx=4)
    sc.text(axB1[0], axB1[1] - 10, "B. Scalar Target Utility U_KL(t) — G=4 Discrete LOO SGD", size=13.5, bold=True)

    u_min, u_max = 0.098, 0.112
    toB1x = lambda i: axB1[0] + (i / (len(U_sgd_n) - 1)) * axB1[2]
    toB1y = lambda v: axB1[1] + ((u_max - max(u_min, min(u_max, v))) / (u_max - u_min)) * axB1[3]

    for gv in (0.100, 0.104, 0.108, 0.110):
        sc.line(axB1[0], toB1y(gv), axB1[0] + axB1[2], toB1y(gv), stroke=PAL["grid"], stroke_width=1.0)
        sc.text(axB1[0] - 8, toB1y(gv) + 4, f"{gv:.3f}", size=10, color=PAL["muted"], family="mono", anchor="end")

    sc.polyline([(toB1x(i), toB1y(v)) for i, v in enumerate(U_sgd_n)], stroke=PAL["crimson"], stroke_width=2.0, clip=axB1)
    sc.polyline([(toB1x(i), toB1y(v)) for i, v in enumerate(U_sgd_lp)], stroke=PAL["emerald"], stroke_width=2.4, clip=axB1)

    sc.text(axB1[0] + 12, axB1[1] + 22, "THM-E9 LP: climbs to U* = 0.1100", size=11, bold=True, color=PAL["emerald"])
    sc.text(axB1[0] + 12, axB1[1] + axB1[3] - 12, "Naive ALP: trapped oscillating below U*", size=11, bold=True, color=PAL["crimson"])

    # ---- Panel B Bottom: Unwrapped Phase Angle Revolutions θ(t) / 2π ----
    axB2 = (700.0, 362.0, 466.0, 230.0)
    sc.rect(*axB2, fill=PAL["panel_bg"], stroke=PAL["border"], stroke_width=1.2, rx=4)
    sc.text(axB2[0], axB2[1] - 10, "C. Unwrapped Phase Revolutions |φ(t) − φ(0)| / 2π (10k Steps)", size=13.5, bold=True)

    rev_n_trace = np.abs(ang_trace_n - ang_trace_n[0])
    rev_lp_trace = np.abs(ang_trace_lp - ang_trace_lp[0])
    r_max = max(7.5, float(rev_n_trace.max()) * 1.12)
    toB2x = lambda i: axB2[0] + (i / (len(rev_n_trace) - 1)) * axB2[2]
    toB2y = lambda v: axB2[1] + ((r_max - v) / r_max) * axB2[3]

    for gv in (0, 2, 4, 6):
        sc.line(axB2[0], toB2y(gv), axB2[0] + axB2[2], toB2y(gv), stroke=PAL["grid"], stroke_width=1.0)
        sc.text(axB2[0] - 8, toB2y(gv) + 4, f"{gv}", size=10, color=PAL["muted"], family="mono", anchor="end")
    for k_step, lbl in ((0, "0k"), (2500, "2.5k"), (5000, "5k"), (7500, "7.5k"), (10000, "10k")):
        px = axB2[0] + (k_step / 10000.0) * axB2[2]
        sc.text(px, axB2[1] + axB2[3] + 17, lbl, size=10, color=PAL["muted"], family="mono", anchor="middle")

    sc.polyline([(toB2x(i), toB2y(float(v))) for i, v in enumerate(rev_n_trace)], stroke=PAL["crimson"], stroke_width=2.6, clip=axB2)
    sc.polyline([(toB2x(i), toB2y(float(v))) for i, v in enumerate(rev_lp_trace)], stroke=PAL["emerald"], stroke_width=2.6, clip=axB2)

    sc.text(axB2[0] + axB2[2] - 12, toB2y(float(rev_n_trace[-1])) - 8, f"Naive ALP: {revs_n:.2f} full cycles", size=11, bold=True, color=PAL["crimson"], anchor="end")
    sc.text(axB2[0] + axB2[2] - 12, toB2y(2.4), "THM-E9 LP: 0 cycling (converged)", size=11, bold=True, color=PAL["emerald"], anchor="end")
    sc.text(axB2[0] + axB2[2] / 2, axB2[1] + axB2[3] + 38, "Discrete G = 4 LOO SGD Steps", size=12, bold=True, anchor="middle")

    # Bottom metric badge (left)
    sc.rect(30, 636, 558, 22, fill=PAL["emerald_light"], stroke=PAL["emerald"], stroke_width=0.9, rx=5)
    sc.text(40, 651, "Lean 4.36 E9_TheoremLP (0 sorry) · 0 extra rollouts · Live 26.4B V8.0-Soup (+7.50 pp)", size=10.5, bold=True, color=PAL["emerald_dark"])

    if watermark:
        sc.add_watermark(watermark)
    return sc


# ---------------------------------------------------------------------------
# Figure 2: Binary-vs-Graded GRPO Contact Cliff & Safe-vs-Jackpot Reversal
# ---------------------------------------------------------------------------


def build_fig2_contact_cliff(watermark: str | None) -> Scene:
    """Exact Pfaffian contact curve (`W4_2a`) vs Binary Miracle (`W4_2b`) + Safe-vs-Jackpot."""
    def pfaffian_abs_frob(R: list[float], eps: float) -> float:
        def M(i: int, j: int) -> float:
            if R[i] == R[j]:
                return 0.0
            hd = 0.5 * (R[i] - R[j])
            return hd / (abs(hd) + eps)
        pf = M(0, 1) * M(2, 3) - M(0, 2) * M(1, 3) + M(0, 3) * M(1, 2)
        return abs(-2.0 * pf)

    eps_grid = np.linspace(0.0, 2.0, 200)
    y_canon = [pfaffian_abs_frob([0, 1, 3, 7], float(e)) for e in eps_grid]
    y_mixed = [pfaffian_abs_frob([-3, 0, 2, 10], float(e)) for e in eps_grid]
    y_unit = [pfaffian_abs_frob([0, 0.1, 0.5, 1.0], float(e)) for e in eps_grid]

    sc = Scene(1200, 675)
    sc.rect(0, 0, 1200, 675, fill=PAL["bg"])
    sc.rect(8, 8, 1184, 659, fill=None, stroke=PAL["grid"], stroke_width=1.2, rx=10)

    sc.text(30, 38, "Figure 2 · The Binary-to-Graded Contact Cliff & Safe-vs-Jackpot Ascent Reversal", size=19, bold=True, family="serif")
    sc.text(30, 58, "Binary GRPO (G=2,3) is Level-0 exact by symmetry (W4_2b); any 4-level graded reward triggers ω_ε ∧ dω_ε = −2·Pf(M_ε) < 0 for EVERY ε ≥ 0 (W4_2a).", size=12, color=PAL["muted"])

    # ---- Left Panel: Contact 3-Form |ω_ε ∧ dω_ε| across ε ∈ [0, 2] ----
    axL = (76.0, 102.0, 520.0, 480.0)
    sc.rect(*axL, fill=PAL["panel_bg"], stroke=PAL["border"], stroke_width=1.2, rx=4)
    sc.text(axL[0], axL[1] - 10, "A. Contact 3-Form |ω_ε ∧ dω_ε| = 2·Pf(M_ε) Across Stabilizer ε ∈ [0, 2]", size=13.5, bold=True)

    y_max = 2.15
    toLx = lambda e: axL[0] + (e / 2.0) * axL[2]
    toLy = lambda v: axL[1] + ((y_max - v) / y_max) * axL[3]

    # Grid
    for gv in (0.0, 0.5, 1.0, 1.5, 2.0):
        sc.line(axL[0], toLy(gv), axL[0] + axL[2], toLy(gv), stroke=PAL["grid"], stroke_width=1.0)
        sc.text(axL[0] - 8, toLy(gv) + 4, f"{gv:.1f}", size=10.5, color=PAL["muted"], family="mono", anchor="end")
    for ge in (0.0, 0.5, 1.0, 1.5, 2.0):
        sc.line(toLx(ge), axL[1], toLx(ge), axL[1] + axL[3], stroke=PAL["grid"], stroke_width=1.0)
        sc.text(toLx(ge), axL[1] + axL[3] + 18, f"{ge:.1f}", size=10.5, color=PAL["muted"], family="mono", anchor="middle")

    # Binary exact miracle baseline y = 0 (Emerald thick line)
    sc.line(toLx(0.0), toLy(0.0), toLx(2.0), toLy(0.0), stroke=PAL["emerald"], stroke_width=4.0)

    # Graded curves
    sc.polyline([(toLx(float(e)), toLy(v)) for e, v in zip(eps_grid, y_mixed)], stroke=PAL["purple"], stroke_width=2.0, dash=(5, 3), clip=axL)
    sc.polyline([(toLx(float(e)), toLy(v)) for e, v in zip(eps_grid, y_unit)], stroke=PAL["amber"], stroke_width=2.2, clip=axL)
    sc.polyline([(toLx(float(e)), toLy(v)) for e, v in zip(eps_grid, y_canon)], stroke=PAL["crimson"], stroke_width=3.2, clip=axL)

    # Exact Lean witness pins on canonical R=(0,1,3,7)
    sc.circle(toLx(0.0), toLy(2.0), 6.0, fill=PAL["crimson"], stroke="#FFFFFF", stroke_width=1.8)
    sc.rect(toLx(0.06), toLy(2.0) - 10, 210, 24, fill="#FFFFFF", stroke=PAL["crimson"], stroke_width=1.0, rx=4)
    sc.text(toLx(0.06) + 8, toLy(2.0) + 6, "ε=0: ω∧dω = −2 (Lean W4_2a)", size=11, bold=True, family="mono", color=PAL["crimson"])

    w_half = 143.0 / 210.0
    sc.circle(toLx(0.5), toLy(w_half), 6.0, fill=PAL["crimson"], stroke="#FFFFFF", stroke_width=1.8)
    sc.rect(toLx(0.56), toLy(w_half) - 24, 245, 24, fill="#FFFFFF", stroke=PAL["crimson"], stroke_width=1.0, rx=4)
    sc.text(toLx(0.56) + 8, toLy(w_half) - 8, "ε=1/2: ω∧dω = −143/210 (≈ −0.681)", size=10.5, bold=True, family="mono", color=PAL["crimson"])

    # Legend box top-right of Panel A
    lx, ly = axL[0] + axL[2] - 246, axL[1] + 14
    sc.rect(lx, ly, 234, 96, fill="#FFFFFF", stroke=PAL["border"], stroke_width=1.0, rx=6, alpha=0.96)
    leg_items = [
        (PAL["crimson"], "Graded R=(0,1,3,7) [L2]", None),
        (PAL["purple"], "Mixed R=(-3,0,2,10) [L2]", (4, 3)),
        (PAL["amber"], "Unit R=(0,0.1,0.5,1) [L2]", None),
        (PAL["emerald"], "Binary R={0,1} / Dr. GRPO [L0=0]", None),
    ]
    for idx, (col, lbl, dsh) in enumerate(leg_items):
        yy = ly + 20 + idx * 21
        sc.line(lx + 12, yy - 4, lx + 34, yy - 4, stroke=col, stroke_width=2.8, dash=dsh)
        sc.text(lx + 42, yy, lbl, size=10.5, color=PAL["slate"])

    # Emerald annotation above zero line
    sc.text(axL[0] + axL[2] - 10, toLy(0.0) - 10, "Binary GRPO & Dr. GRPO / Exact LOO: identically 0 (∀ε ≥ 0)", size=10.5, bold=True, color=PAL["emerald_dark"], anchor="end")

    sc.text(axL[0] + axL[2] / 2, axL[1] + axL[3] + 38, "Denominator Stabilizer ε ≥ 0", size=12.5, bold=True, anchor="middle")
    sc.text(26, axL[1] + axL[3] / 2, "Contact 3-Form Magnitude |ω_ε ∧ dω_ε|", size=12.5, bold=True, anchor="middle", rotate=-90)

    # ---- Right Panel: Safe-vs-Jackpot Ascent Projection Bar Chart (Symlog) ----
    axR = (650.0, 102.0, 516.0, 480.0)
    sc.rect(*axR, fill=PAL["panel_bg"], stroke=PAL["border"], stroke_width=1.2, rx=4)
    sc.text(axR[0], axR[1] - 10, "B. Safe-vs-Jackpot Ascent Projection ⟨E[U], ∇J⟩ / ‖∇J‖² (Symlog)", size=13.5, bold=True)

    bars = [
        ("Dr. GRPO / Exact LOO", "normalize_std=False", +1.00, PAL["emerald"]),
        ("THM-E13 budget_gate", "rho=0.10 ascent guard", +0.99, "#10B981"),
        ("AR3PO Option II (graded)", "Binary=L0; Graded reverses", -5.664, PAL["amber"]),
        ("Clip-Cov Detachment", "Token covariance mask", -10.458, "#EA580C"),
        ("GRPO (std-norm, G=4)", "0.49 safe vs 10 @ 5% (EV 0.50)", -137.898, PAL["crimson"]),
    ]

    sym = lambda v: math.copysign(math.log10(1.0 + abs(v)), v)
    max_s = 2.45
    chart_l = axR[0] + 195.0
    chart_r = axR[0] + axR[2] - 24.0
    chart_w = chart_r - chart_l
    zero_x = chart_l + (max_s / (2.0 * max_s)) * chart_w
    val_x = lambda v: chart_l + ((sym(v) + max_s) / (2.0 * max_s)) * chart_w

    # Shaded reversal vs ascent zones
    sc.rect(chart_l, axR[1] + 24, zero_x - chart_l, axR[3] - 74, fill=PAL["crimson_light"], alpha=0.35)
    sc.rect(zero_x, axR[1] + 24, chart_r - zero_x, axR[3] - 74, fill=PAL["emerald_light"], alpha=0.35)
    sc.line(zero_x, axR[1] + 24, zero_x, axR[1] + axR[3] - 50, stroke=PAL["slate"], stroke_width=1.6)

    # Vertical symlog gridlines
    for tick in (-100, -10, 0, 10, 100):
        tx = val_x(tick)
        if chart_l <= tx <= chart_r:
            sc.line(tx, axR[1] + 24, tx, axR[1] + axR[3] - 50, stroke=PAL["grid"], stroke_width=1.0)
            sc.text(tx, axR[1] + axR[3] - 32, f"{tick:+d}×" if tick != 0 else "0", size=9.5, family="mono", color=PAL["muted"], anchor="middle")

    row_top = axR[1] + 46
    row_step = (axR[3] - 118) / len(bars)
    for idx, (name, sub, val, col) in enumerate(bars):
        cy = row_top + idx * row_step + row_step * 0.5
        xe = val_x(val)
        xl = min(zero_x, xe)
        bw = max(4.0, abs(xe - zero_x))
        sc.rect(xl, cy - 17, bw, 34, fill=col, stroke=None, rx=4)

        sc.text(chart_l - 10, cy - 1, name, size=11.5, bold=True, color=PAL["ink"], anchor="end")
        sc.text(chart_l - 10, cy + 14, sub, size=9.5, color=PAL["muted"], anchor="end")

        lbl = f"{val:+.2f}×"
        if val >= 0:
            sc.text(xe + 8, cy + 5, lbl, size=11.5, bold=True, family="mono", color=col, anchor="start")
        else:
            # Place label inside wide crimson bar or cleanly left of narrower bars
            if bw > 76:
                sc.text(xl + 10, cy + 5, lbl, size=11.5, bold=True, family="mono", color="#FFFFFF", anchor="start")
            else:
                sc.text(xl - 6, cy + 5, lbl, size=11.5, bold=True, family="mono", color=col, anchor="end")

    sc.text(chart_l + 4, axR[1] + 18, "← Downhill Reversal", size=10.5, bold=True, color=PAL["crimson"])
    sc.text(chart_r - 4, axR[1] + 18, "Exact Ascent →", size=10.5, bold=True, color=PAL["emerald_dark"], anchor="end")

    # Compact phase-transition summary footer pill
    sc.rect(30, 636, 560, 22, fill=PAL["emerald_light"], stroke=PAL["emerald"], stroke_width=0.9, rx=5)
    sc.text(40, 651, "Fix: drop std division (Dr. GRPO / Exact LOO) → L0 exact +1.00× ascent at 0 extra rollouts", size=10.5, bold=True, color=PAL["emerald_dark"])

    if watermark:
        sc.add_watermark(watermark)
    return sc


# ---------------------------------------------------------------------------
# Figure 3: BF16-RTN Quantization Curl, 42-Tie Voronoi & 26.4B GPU Impact
# ---------------------------------------------------------------------------


def build_fig3_bf16_and_26b(watermark: str | None, *, public_only: bool = False) -> Scene:
    """Left = BF16-RTN curl/Frobenius vs THM-H10 SR (98,000x cut) + 42-tie barcode; Right = Live 26.4B GPU impact."""
    # Exact Q1 128-significand classification
    def res3(k: int) -> int:
        if k <= 170:
            return 1 if k % 4 == 1 else (-1 if k % 4 == 3 else 0)
        if k % 4 == 1:
            return 1
        if k % 4 == 3:
            return -1
        if k % 8 == 2:
            return 2
        if k % 8 == 6:
            return -2
        return 0

    def is_tie(k: int) -> bool:
        return (k <= 170 and k % 2 == 1) or (k >= 174 and k % 4 == 2)

    sc = Scene(1200, 675)
    sc.rect(0, 0, 1200, 675, fill=PAL["bg"])
    sc.rect(8, 8, 1184, 659, fill=None, stroke=PAL["grid"], stroke_width=1.2, rx=10)

    sc.text(30, 38, "Figure 3 · BF16-RTN Quantization Curl, 42-Tie Voronoi Strip & Live 26.4B Hardware Impact", size=19, bold=True, family="serif")
    sc.text(30, 58, "Exact LOO REINFORCE develops Level-2 Frobenius curl (+503,637/2²⁴) under BF16-RTN; THM-H10 Keyed SR cuts curl 98,000× and translates to 26.4B GPU wins.", size=12, color=PAL["muted"])

    # ---- Left Top: 128-Significand 42-Tie Voronoi Barcode ----
    axBar = (34.0, 98.0, 560.0, 118.0)
    sc.rect(*axBar, fill=PAL["panel_bg"], stroke=PAL["border"], stroke_width=1.2, rx=4)
    sc.text(axBar[0], axBar[1] - 10, "A. E2M1 × BF16 Barcode (43 Exact / 43 Non-Tie / 42 Ties)", size=12.5, bold=True)

    bx0, by0, bw_tot, bh = axBar[0] + 14, axBar[1] + 16, axBar[2] - 28, 56.0
    cell_w = bw_tot / 128.0
    for i in range(128):
        k = 128 + i
        r = res3(k)
        col = PAL["emerald"] if r == 0 else (PAL["crimson"] if is_tie(k) else PAL["amber"])
        sc.rect(bx0 + i * cell_w, by0, max(1.0, cell_w - 0.5), bh, fill=col)
    # Highlight k=174 sharp max rel err 1/261
    x174 = bx0 + (174 - 128) * cell_w
    sc.rect(x174 - 1.5, by0 - 3, cell_w + 3, bh + 6, fill=None, stroke=PAL["ink"], stroke_width=1.8)

    sc.text(bx0, by0 + bh + 16, "k=128 (h₋=u/4 edge)", size=9.5, family="mono", color=PAL["muted"])
    sc.text(x174, by0 + bh + 16, "k=174 (max rel err 1/261)", size=9.5, bold=True, family="mono", color=PAL["ink"], anchor="middle")
    sc.text(bx0 + bw_tot, by0 + bh + 16, "k=255 · NVFP4 6-bit = 0/32 ties", size=9.5, bold=True, family="mono", color=PAL["emerald_dark"], anchor="end")
    sc.text(bx0, by0 + bh + 34, "387/256 tie wall: −1 ulp32 (−2⁻²³) flips full BF16 ULP (65,536× jump); −2⁻²⁴ double-rounds in f32", size=9.8, color=PAL["slate"])

    # ---- Left Bottom: Log-Scale Quantization Curl Collapse (BF16-RTN vs THM-H10 Keyed SR) ----
    axCurl = (34.0, 262.0, 560.0, 326.0)
    sc.rect(*axCurl, fill=PAL["panel_bg"], stroke=PAL["border"], stroke_width=1.2, rx=4)
    sc.text(axCurl[0], axCurl[1] - 10, "B. Quantized LOO Curl & Frobenius Collapse: BF16-RTN vs THM-H10 SR (Log10)", size=12.5, bold=True)

    c_bars = [
        ("BF16-RTN Fin4 |ω∧dω|", 503637 / (1 << 24), "+503,637/2²⁴ (L2)", PAL["crimson"]),
        ("BF16-RTN Fin3 |dω|", 1 / 256, "+1/256 (L1)", "#EF4444"),
        ("BF16-RTN Subgrid |ω∧dω|", 147315 / (1 << 20), "−147,315/2²⁰ (L2)", PAL["amber"]),
        ("THM-H10 SR Fin4 |ω∧dω|", 3.0e-7, "98,000× cut (FP32)", PAL["emerald"]),
        ("THM-H10 SR Subgrid |ω∧dω|", 1e-11, "EXACT 0 (W4_1d)", PAL["emerald_dark"]),
    ]
    cl, cr = axCurl[0] + 178.0, axCurl[0] + axCurl[2] - 126.0
    cw = cr - cl
    log_min, log_max = -11.0, -0.8
    toCx = lambda v: cl + ((max(log_min, min(log_max, math.log10(max(1e-11, v)))) - log_min) / (log_max - log_min)) * cw

    for p in (-10, -8, -6, -4, -2):
        gx = toCx(10.0 ** p)
        sc.line(gx, axCurl[1] + 18, gx, axCurl[1] + axCurl[3] - 42, stroke=PAL["grid"], stroke_width=1.0)
        sc.text(gx, axCurl[1] + axCurl[3] - 25, f"10^{p}", size=9.5, family="mono", color=PAL["muted"], anchor="middle")
    sc.line(cl, axCurl[1] + 18, cl, axCurl[1] + axCurl[3] - 42, stroke=PAL["border"], stroke_width=1.2)

    rh = (axCurl[3] - 72) / len(c_bars)
    for idx, (lbl, val, exact_s, col) in enumerate(c_bars):
        cy = axCurl[1] + 24 + idx * rh + rh * 0.5
        xe = toCx(val)
        sc.rect(cl, cy - 14, max(5.0, xe - cl), 28, fill=col, rx=4)
        sc.text(cl - 8, cy + 4, lbl, size=10.5, bold=True, color=PAL["ink"], anchor="end")
        sc.text(xe + 6, cy + 4, exact_s, size=10.0, bold=True, family="mono", color=col, anchor="start")

    sc.text(cl + cw / 2, axCurl[1] + axCurl[3] - 8, "Log10 Curl / Frobenius Magnitude (0/7.08M TP shard diffs, 7.36× CPU speedup)", size=10.0, color=PAL["muted"], anchor="middle")

    # ---- Right Panel: Live 26.4B Inkling-2-Mini Hardware Empirical Proof ----
    axR = (630.0, 98.0, 536.0, 490.0)
    sc.rect(*axR, fill=PAL["panel_bg"], stroke=PAL["border"], stroke_width=1.2, rx=4)

    if public_only:
        # Clean RLVR + BF16/Keyed-SR public-only empirical panel (zero P1-P5/P7 tokens)
        sc.text(axR[0], axR[1] - 10, "C. Live 26.4B MoE Hardware Receipts (B300, SM120, H100)", size=13.0, bold=True)
        cards = [
            ("B300 Exp G3 · Forward Logit KL (BF16-RTN vs THM-H10 SR)", "0.08553 → 0.03045", "2.81× KL Cut", 0.91, 0.32, "RTN: 91.21% down_proj stuck-zero", "THM-H10 SR: 0 bias, +8.33 pp F@1.2", PAL["emerald"]),
            ("SM120 4-Way Gate #4 · FP32 down_proj Exact Law (M8-Fast)", "Exact +2.00 pp across both SR & RTN", "+2.00 pp Gate #4", 0.78, 0.86, "BF16 down_proj baseline", "M8-Fast (+27 MiB): +8.33 pp V4 OOD", PAL["blue"]),
            ("H100 2-Seed V3 · THM-E9 Theorem LP (V8.0-Soup)", "84.17% → 91.67% ± 0.00%", "+7.50 pp V3", 0.8417, 0.9167, "V7.5-Soup baseline (84.17%)", "V8.0-Soup THM-E9 (91.67%, 0 extra rollouts)", PAL["emerald_dark"]),
        ]
        y_cur = axR[1] + 22
        for title, delta_txt, pill_txt, b_base, b_fix, lbl_a, lbl_b, col in cards:
            sc.rect(axR[0] + 14, y_cur, axR[2] - 28, 118, fill="#FFFFFF", stroke=PAL["border"], stroke_width=1.0, rx=6)
            sc.text(axR[0] + 24, y_cur + 22, title, size=11.0, bold=True, color=PAL["ink"])
            sc.rect(axR[0] + axR[2] - 134, y_cur + 8, 110, 20, fill=PAL["emerald_light"], stroke=col, stroke_width=0.8, rx=4)
            sc.text(axR[0] + axR[2] - 79, y_cur + 22, pill_txt, size=10.0, bold=True, family="mono", color=col, anchor="middle")
            bar_x, bar_w = axR[0] + 24, axR[2] - 190
            # Baseline bar
            sc.rect(bar_x, y_cur + 40, bar_w * b_base, 18, fill=PAL["crimson"], alpha=0.82, rx=3)
            sc.text(bar_x + bar_w * b_base + 8, y_cur + 53, lbl_a, size=9.8, color=PAL["slate"])
            # Fixed bar
            sc.rect(bar_x, y_cur + 68, bar_w * b_fix, 18, fill=col, rx=3)
            sc.text(bar_x + bar_w * b_fix + 8, y_cur + 81, lbl_b, size=9.8, bold=True, color=col)
            sc.text(axR[0] + 24, y_cur + 106, f"Verified primary JSON delta: {delta_txt}", size=9.8, family="mono", color=PAL["muted"])
            y_cur += 130

        # Honest confound box
        sc.rect(axR[0] + 14, axR[1] + axR[3] - 68, axR[2] - 28, 56, fill=PAL["amber_light"], stroke=PAL["amber"], stroke_width=1.0, rx=6)
        sc.text(axR[0] + 24, axR[1] + axR[3] - 48, "Honest Confound Legend (Radical Scientific Transparency):", size=10.2, bold=True, color=PAL["amber"])
        sc.text(axR[0] + 24, axR[1] + axR[3] - 32, "• Exp G3 single-seed n=60 (5W/3L, perm_p=0.730); FP32 down_proj +2.00 pp holds across both arms.", size=9.5, color=PAL["slate"])
        sc.text(axR[0] + 24, axR[1] + axR[3] - 18, "• V8.1 THM-E9 improved V3 (+3.89 pp) but lost V4 OOD (80.56% vs 92.22%, p=0.0011) due to shared-core overfit.", size=9.5, color=PAL["slate"])
    else:
        # Full Track A4 requested Panel C with M8-Fast, V7.5 vs V7.6-Soup, Wave 5.2-MiMiMo vs LoopCD + honest confound legend
        sc.text(axR[0], axR[1] - 10, "C. Live 26.4B Inkling-2-Mini Empirical Proof (5 Hardware Platforms)", size=13.0, bold=True)
        groups = [
            (
                "1. BF16-RTN vs M8-Fast + THM-H10 SR (B300 / SM120)",
                "KL 2.81×↓ · +2.0 pp",
                [
                    ("BF16-RTN (91.21% washout, KL 0.0855)", 76.67, PAL["crimson"]),
                    ("M8-Fast + THM-H10 SR (KL 0.0305, Gate#4 +2.0 pp)", 85.00, PAL["emerald"]),
                ],
            ),
            (
                "2. Orthogonal LoRA Soup vs Bi-Orthogonal Erasure (H200)",
                "−10.0 pp Cliff",
                [
                    ("V7.6-Soup (bi-orthogonal erasure cliff)", 76.67, PAL["crimson"]),
                    ("V7.5-Soup (orthogonal cos=-0.0037)", 86.67, PAL["blue"]),
                ],
            ),
            (
                "3. Expansive Looped-Core Pass-2 Untying (SM90 & SM120)",
                "97.50% / 96.39%",
                [
                    ("LoopCD-Hidden (tied collapse −11.67 pp)", 85.83, PAL["amber"]),
                    ("Wave 5.2-MiMiMo (SM120 Blackwell, n=360)", 96.39, "#10B981"),
                    ("Wave 5.2-MiMiMo (SM90 H200, V4 97.78%)", 97.50, PAL["emerald_dark"]),
                ],
            ),
        ]

        bar_x = axR[0] + 24.0
        bar_max_w = axR[2] - 120.0
        y_cur = axR[1] + 18.0
        for g_title, badge, items in groups:
            box_h = 34 + len(items) * 32
            sc.rect(axR[0] + 12, y_cur, axR[2] - 24, box_h, fill="#FFFFFF", stroke=PAL["border"], stroke_width=1.0, rx=6)
            sc.text(axR[0] + 22, y_cur + 20, g_title, size=10.8, bold=True, color=PAL["ink"])
            sc.rect(axR[0] + axR[2] - 134, y_cur + 6, 112, 19, fill=PAL["emerald_light"], stroke=PAL["emerald"], stroke_width=0.8, rx=4)
            sc.text(axR[0] + axR[2] - 78, y_cur + 19, badge, size=9.6, bold=True, family="mono", color=PAL["emerald_dark"], anchor="middle")
            iy = y_cur + 34
            for lbl, pct, col in items:
                frac = max(0.05, min(1.0, (pct - 60.0) / 40.0))  # 60%..100% scale for clarity
                sc.rect(bar_x, iy + 11, bar_max_w * frac, 13, fill=col, rx=3)
                sc.text(bar_x, iy + 8, lbl, size=9.6, color=PAL["slate"])
                sc.text(bar_x + bar_max_w * frac + 6, iy + 21, f"{pct:.2f}%", size=10.0, bold=True, family="mono", color=col)
                iy += 31
            y_cur += box_h + 10

        # Honest Confound Legend
        sc.rect(axR[0] + 12, axR[1] + axR[3] - 78, axR[2] - 24, 68, fill=PAL["amber_light"], stroke=PAL["amber"], stroke_width=1.0, rx=6)
        sc.text(axR[0] + 22, axR[1] + axR[3] - 60, "Honest Confound & Variance Legend (Zero Cherry-Picking):", size=10.2, bold=True, color=PAL["amber"])
        sc.text(axR[0] + 22, axR[1] + axR[3] - 44, "• Exp G3 B300 n=60 single-seed perm_p=0.730; SM120 FP32 down_proj +2.00 pp holds across both columns.", size=9.2, color=PAL["slate"])
        sc.text(axR[0] + 22, axR[1] + axR[3] - 30, "• V7.5/V8.0/W5.2 drift Base GSM8K NLL 1.1189 → 1.170; Wave 5.2 trades −7.50 pp F@1.5 (p=0.0225*).", size=9.2, color=PAL["slate"])
        sc.text(axR[0] + 22, axR[1] + axR[3] - 16, "• Axis scaled 60%–100% correctness/pass@1; all metrics anchored to primary JSON logs.", size=9.2, color=PAL["muted"])

    sc.rect(30, 636, 512, 22, fill=PAL["emerald_light"], stroke=PAL["emerald"], stroke_width=0.9, rx=5)
    sc.text(40, 651, "Lean 4.36 Q1 & W4_1a..W4_1d · Zero sorry · External C++ leanchecker EXIT 0", size=10.5, bold=True, color=PAL["emerald_dark"])

    if watermark:
        sc.add_watermark(watermark)
    return sc


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------


def format_watermark(arxiv_id: str | None) -> str | None:
    if not arxiv_id:
        return None
    aid = arxiv_id.strip()
    if not aid.lower().startswith("arxiv:"):
        aid = f"arXiv:{aid}"
    return f"Abay Bektursun · FormalRL-Audit (2026) · {aid} · abay.tech"


def generate_all(
    *,
    out_dir: Path,
    arxiv_id: str = "arXiv:2612.xxxxx",
    public_only: bool = False,
    no_watermark: bool = False,
) -> list[Path]:
    paper_dir = out_dir / "paper"
    web_dir = out_dir / "web"
    out_dir.mkdir(parents=True, exist_ok=True)
    paper_dir.mkdir(parents=True, exist_ok=True)
    web_dir.mkdir(parents=True, exist_ok=True)

    wm = None if no_watermark else format_watermark(arxiv_id)

    figures = [
        ("fig1_hopf_limit_cycle", build_fig1_hopf(wm)),
        ("fig2_binary_to_graded_contact_cliff", build_fig2_contact_cliff(wm)),
        ("fig3_bf16_curl_and_26b_impact", build_fig3_bf16_and_26b(wm, public_only=public_only)),
    ]

    written: list[Path] = []
    for name, scene in figures:
        # 1. Paper ICML 2-column vector build (6.75 in = 486 pt width, height ~3.80 in = 273.375 pt)
        paper_svg = paper_dir / f"{name}.svg"
        paper_pdf = paper_dir / f"{name}.pdf"
        paper_svg.write_text(scene.to_svg(phys_width="6.75in", phys_height="3.80in"), encoding="utf-8")
        paper_pdf.write_bytes(scene.to_pdf_bytes(width_pt=486.0))

        # 2. Web 16:9 build (1200 x 675 px)
        web_svg = web_dir / f"{name}.svg"
        web_png = web_dir / f"{name}.png"
        web_svg.write_text(scene.to_svg(phys_width="1200", phys_height="675"), encoding="utf-8")
        scene.to_png(web_png, out_w=1200, out_h=675, ss=2)

        # 3. Canonical top-level outputs (`figures/<name>.{svg,pdf,png}`)
        top_svg = out_dir / f"{name}.svg"
        top_pdf = out_dir / f"{name}.pdf"
        top_png = out_dir / f"{name}.png"
        shutil.copyfile(web_svg, top_svg)
        shutil.copyfile(paper_pdf, top_pdf)
        shutil.copyfile(web_png, top_png)

        written.extend([paper_svg, paper_pdf, web_svg, web_png, top_svg, top_pdf, top_png])

    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate watermarked dual-format SVG/PDF/PNG figures for FormalRL-Audit.")
    parser.add_argument("--arxiv-id", default="arXiv:2612.xxxxx", help="arXiv identifier stamped into bottom-right watermark")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent, help="Output directory (default: figures/)")
    parser.add_argument("--public-only", action="store_true", help="Render clean public-release Figure 3 (RLVR + BF16/Keyed-SR only)")
    parser.add_argument("--no-watermark", action="store_true", help="Omit author watermark (for anonymized ICML double-blind PDF)")
    args = parser.parse_args(argv)

    written = generate_all(
        out_dir=args.out_dir.resolve(),
        arxiv_id=args.arxiv_id,
        public_only=args.public_only,
        no_watermark=args.no_watermark,
    )
    print(f"Generated {len(written)} figure artifacts in {args.out_dir.resolve()}:")
    for name in ("fig1_hopf_limit_cycle", "fig2_binary_to_graded_contact_cliff", "fig3_bf16_curl_and_26b_impact"):
        svg_sz = (args.out_dir / f"{name}.svg").stat().st_size
        pdf_sz = (args.out_dir / f"{name}.pdf").stat().st_size
        png_sz = (args.out_dir / f"{name}.png").stat().st_size
        print(f"  {name}: svg={svg_sz:,}B  pdf={pdf_sz:,}B  png={png_sz:,}B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
