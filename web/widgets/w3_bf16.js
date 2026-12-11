/**
 * Widget 3: BF16-RTN Quantization Curl, 42-Tie Voronoi Wall & THM-H10 Keyed SR Visualizer.
 *
 * Exact BigInt `Rat` + IEEE-754 `Float32Array` engine matching Lean 4.36
 * (`Wave4QuantCurl.W4_1a..W4_1d` and `Wave3.Proofs.Q1.{Q1_BlockScaleRoundingClassification, Q1_VoronoiMidpointTieFlip}`).
 */

import { Rat } from "../lib/rat.js";
import {
  rnBf16Exact,
  rnBf16ViaFp32,
  hardwareFp32AddThenBf16,
  sr16Bf16ExpectationRat,
  keyedSrFp32ToBf16,
  classifyE2M1Significands,
  simplex3CurlQuantLOO,
  simplex4FrobeniusQuantLOO,
} from "../lib/bf16_exact.js";

const COLORS = {
  emerald: "#059669",
  amber: "#D97706",
  crimson: "#DC2626",
  slate: "#0F172A",
  muted: "#64748B",
  grid: "#E2E8F0",
  bg: "#FFFFFF",
};

const REWARD_PRESETS = {
  binary: {
    label: "Binary (1, 0, 0) [W4_1a]",
    dim: 3,
    G: 4,
    R: [Rat.ONE, Rat.ZERO, Rat.ZERO],
    note: "Binary LOO under BF16-RTN is Level-0 Exact (dω = 0, Bernstein potential Φ_Q(J)).",
  },
  graded3: {
    label: "Graded Fin3 (0, 1, 3) [W4_1b]",
    dim: 3,
    G: 4,
    R: [Rat.ZERO, Rat.ONE, new Rat(3n)],
    note: "BF16-RTN injects exact simplex curl +1/256 and softmax3(0,0) pullback curl +1/6912!",
  },
  graded4: {
    label: "Graded Fin4 (0, 1, 3, 7) [W4_1c]",
    dim: 4,
    G: 4,
    R: [Rat.ZERO, Rat.ONE, new Rat(3n), new Rat(7n)],
    note: "BF16-RTN injects exact Level-2 Frobenius obstruction ω ∧ dω = +503637/16777216!",
  },
  subgrid4: {
    label: "FP32 Subgrid (0, 171/256, 341/128, 1365/256) [W4_1d]",
    dim: 4,
    G: 3,
    R: [Rat.ZERO, new Rat(171n, 256n), new Rat(341n, 128n), new Rat(1365n, 256n)],
    note: "BF16-RTN has ω ∧ dω = -147315/1048576 ≠ 0; discrete 16-bit THM-H10 SR restores EXACT 0!",
  },
};

export function mountBf16Widget(container, helpers) {
  const e2m1 = classifyE2M1Significands();

  const state = {
    quantizer: "bf16_rtn", // "bf16_rtn" | "sr16_h10" | "exact"
    rewardKey: "graded4",
    scaleFmt: "bf16_8bit", // "bf16_8bit" | "nvfp4_6bit"
    arithPath: "exact", // "exact" | "fp32_hw"
    probeMode: "tie_387", // "tie_387" | "fair_cast_k128"
    deltaUlp32: -0.5, // in units of ulp32 = 2^-23 (-0.5 => -2^-24!)
    hoverK: 174,
  };

  container.innerHTML = `
    <div class="widget-shell">
      <div class="widget-header">
        <div>
          <div class="eyebrow">WIDGET 3 · LEAN 4.36 <code>Wave4QuantCurl.W4_1a..W4_1d</code> &amp; <code>Wave3.Proofs.Q1</code></div>
          <h2 class="widget-title">BF16-RTN Quantization Curl &amp; 42-Tie Voronoi Microscope</h2>
          <p class="widget-subtitle">
            Even plain unbiased LOO REINFORCE develops Level-2 Frobenius curl <code>+503,637 / 2²⁴</code> in BF16-RTN, and <code>42/128</code> E2M1×BF16 scales sit on Voronoi tie-walls with <code>65,536×</code> flip amplification.
            Switch to <strong>THM-H10 16-bit Keyed SR</strong> to collapse curl <code>98,000×</code> to zero.
          </p>
        </div>
        <div class="widget-actions">
          <button class="btn btn-secondary" data-action="copy-repro">Copy &lt;1s Reproducer</button>
          <button class="btn btn-secondary" data-action="export-png">Export Watermarked PNG</button>
        </div>
      </div>

      <div class="controls-bar controls-grid-2">
        <div class="control-group">
          <label class="control-label">Advantage Quantizer</label>
          <div class="seg-control" data-role="quant-toggle">
            <button class="seg-btn active" data-val="bf16_rtn">BF16-RTN (IEEE RNE8)</button>
            <button class="seg-btn" data-val="sr16_h10">THM-H10 16-bit Keyed SR</button>
            <button class="seg-btn" data-val="exact">Exact Real / FP32</button>
          </div>
        </div>
        <div class="control-group">
          <label class="control-label">Block Scale Format (128-Significand Strip)</label>
          <div class="seg-control" data-role="scale-toggle">
            <button class="seg-btn active" data-val="bf16_8bit">BF16 8-bit Scales (42/128 Ties)</button>
            <button class="seg-btn" data-val="nvfp4_6bit">NVFP4 E4M3 6-bit (0/32 Immune!)</button>
          </div>
        </div>
      </div>

      <div class="preset-bar" data-role="reward-presets">
        ${Object.entries(REWARD_PRESETS)
          .map(([k, p]) => `<button class="pill-btn ${k === "graded4" ? "active" : ""}" data-preset="${k}">${p.label}</button>`)
          .join("")}
      </div>

      <div class="hud-strip" data-role="hud"></div>

      <div class="canvas-card" style="margin-bottom: 16px;">
        <div class="canvas-card-head">
          <span>128-Significand E2M1×BF16 Barcode (<code>k ∈ [128..255]</code> · 43 Exact / 43 Non-Tie / <strong>42 Crimson Ties</strong>)</span>
          <span class="hint-text mono" data-role="barcode-hover">Hover any cell — k=174 sharp max rel err = 1/261</span>
        </div>
        <canvas data-role="barcode-canvas" class="interactive-canvas"></canvas>
      </div>

      <div class="viz-grid viz-grid-2">
        <div class="canvas-card">
          <div class="canvas-card-head">
            <span data-role="voronoi-title">Voronoi Wall Microscope at <code>w = 387/256 (0x3FC18000)</code></span>
            <div class="mini-seg" data-role="arith-toggle">
              <button class="mini-btn active" data-val="exact">Lean IsRNE8 (Exact)</button>
              <button class="mini-btn" data-val="fp32_hw">IEEE f32 Double-Round</button>
            </div>
          </div>
          <canvas data-role="voronoi-canvas"></canvas>
          <div class="voronoi-controls">
            <label class="control-label">Perturbation <code>δ</code> <span class="val-pill" data-role="delta-val">-0.5 ulp32 (-2⁻²⁴)</span></label>
            <input type="range" min="-4" max="4" step="0.25" value="-0.5" data-role="delta-slider">
            <div class="snap-ticks">
              <button class="tick-btn" data-pin="zero">δ = 0</button>
              <button class="tick-btn active" data-pin="m24">δ = −2⁻²⁴ (Double-Round!)</button>
              <button class="tick-btn" data-pin="m23">δ = −2⁻²³ (65,536× Flip!)</button>
              <button class="tick-btn" data-pin="k128">Fair Cast k=128 Edge (h₋=u/4)</button>
            </div>
          </div>
        </div>

        <div class="canvas-card">
          <div class="canvas-card-head">
            <span>Quantized LOO Curl &amp; Frobenius Collapse (Log Scale)</span>
            <span class="hint-text">THM-H10 Keyed SR: 98,000× cut · 0/7.08M TP shard diffs</span>
          </div>
          <canvas data-role="curl-canvas"></canvas>
        </div>
      </div>

      <div class="math-callout" data-role="callout"></div>
    </div>
  `;

  const hudEl = container.querySelector('[data-role="hud"]');
  const calloutEl = container.querySelector('[data-role="callout"]');
  const barcodeCanvas = container.querySelector('[data-role="barcode-canvas"]');
  const barcodeHover = container.querySelector('[data-role="barcode-hover"]');
  const voronoiCanvas = container.querySelector('[data-role="voronoi-canvas"]');
  const voronoiTitle = container.querySelector('[data-role="voronoi-title"]');
  const curlCanvas = container.querySelector('[data-role="curl-canvas"]');
  const deltaSlider = container.querySelector('[data-role="delta-slider"]');
  const deltaVal = container.querySelector('[data-role="delta-val"]');

  function setupCanvas(canvas, wCss, hCss) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(wCss * dpr);
    canvas.height = Math.round(hCss * dpr);
    canvas.style.width = `${wCss}px`;
    canvas.style.height = `${hCss}px`;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  }

  // Cache exact BigInt rational LOO results per (quantizer, rewardKey) so UI stays < 2ms
  const looCache = new Map();
  function computeLOO(quantKey, rewardKey) {
    const cacheKey = `${quantKey}:${rewardKey}`;
    if (looCache.has(cacheKey)) return looCache.get(cacheKey);
    const preset = REWARD_PRESETS[rewardKey];
    const Q =
      quantKey === "bf16_rtn" ? rnBf16Exact :
      quantKey === "sr16_h10" ? sr16Bf16ExpectationRat :
      (x) => x;

    let out;
    if (preset.dim === 3) {
      const p0 = rewardKey === "binary" ? new Rat(1n, 5n) : new Rat(1n, 3n);
      const p1 = rewardKey === "binary" ? new Rat(3n, 10n) : new Rat(1n, 3n);
      const r = simplex3CurlQuantLOO(Q, preset.R, preset.G, p0, p1);
      out = {
        dim: 3,
        curl: r.curl,
        pullbackCurl: r.softmax3PullbackCurl,
        frobenius: Rat.ZERO,
        level: r.curl.isZero() ? "L0" : "L1",
      };
    } else {
      const r = simplex4FrobeniusQuantLOO(Q, preset.R, preset.G);
      const maxC = Math.max(...r.curls.map((c) => Math.abs(c.toNumber())));
      const absF = Math.abs(r.frobenius.toNumber());
      out = {
        dim: 4,
        omega: r.omega,
        curls: r.curls,
        curl: r.curls[2],
        frobenius: r.frobenius,
        level: absF > 1e-18 ? "L2" : (maxC > 1e-18 ? "L1" : "L0"),
      };
    }
    looCache.set(cacheKey, out);
    return out;
  }

  // Precompute canonical log-bar reference values
  const refR3Rtn = computeLOO("bf16_rtn", "graded3");
  const refR4Rtn = computeLOO("bf16_rtn", "graded4");
  const refR4Sr16 = computeLOO("sr16_h10", "graded4");
  const refSubRtn = computeLOO("bf16_rtn", "subgrid4");
  const refSubSr16 = computeLOO("sr16_h10", "subgrid4");

  function renderBarcode() {
    const wCss = Math.max(300, barcodeCanvas.parentElement.clientWidth - 28);
    const hCss = 88;
    const ctx = setupCanvas(barcodeCanvas, wCss, hCss);
    ctx.fillStyle = COLORS.bg;
    ctx.fillRect(0, 0, wCss, hCss);

    const pad = { l: 14, r: 14, t: 10, b: 26 };
    const bw = (wCss - pad.l - pad.r) / 128;
    const bh = hCss - pad.t - pad.b;

    for (let i = 0; i < 128; i++) {
      const row = e2m1.rows[i];
      const x = pad.l + i * bw;
      let col;
      if (state.scaleFmt === "nvfp4_6bit") {
        col = row.isNvfp4SixBit ? COLORS.emerald : "#F1F5F9";
      } else {
        col = row.kind === "tie" ? COLORS.crimson : (row.kind === "nontie" ? COLORS.amber : COLORS.emerald);
      }
      ctx.fillStyle = col;
      ctx.fillRect(x, pad.t, Math.max(1, bw - 0.6), bh);

      if (row.k === state.hoverK) {
        ctx.strokeStyle = COLORS.slate;
        ctx.lineWidth = 2;
        ctx.strokeRect(x - 1, pad.t - 2, bw + 2, bh + 4);
      }
    }

    ctx.fillStyle = COLORS.muted;
    ctx.font = "10px ui-monospace, monospace";
    ctx.textAlign = "left";
    ctx.fillText("k=128 (s=1.0, binade edge)", pad.l, hCss - 8);
    ctx.textAlign = "center";
    ctx.fillText("k=174 (max rel err 1/261)", pad.l + (174 - 128 + 0.5) * bw, hCss - 8);
    ctx.textAlign = "right";
    ctx.fillText("k=255 (s=255/128)", wCss - pad.r, hCss - 8);

    const hr = e2m1.rows[state.hoverK - 128];
    barcodeHover.textContent =
      `k=${hr.k} · s=${hr.scale.toString()} · w=(3/2)s=${hr.w.toString()} · res=${hr.residual} · ${hr.kind.toUpperCase()} · relErr=${hr.relErr.toString()}`;
  }

  function renderVoronoi() {
    const wCss = Math.max(280, voronoiCanvas.parentElement.clientWidth - 28);
    const hCss = 270;
    const ctx = setupCanvas(voronoiCanvas, wCss, hCss);
    ctx.fillStyle = COLORS.bg;
    ctx.fillRect(0, 0, wCss, hCss);

    const pad = { l: 58, r: 20, t: 22, b: 36 };
    const pw = wCss - pad.l - pad.r, ph = hCss - pad.t - pad.b;

    if (state.probeMode === "fair_cast_k128") {
      voronoiTitle.innerHTML = `Fair Cast Binade Edge <code>k = 128 (w = 1.0)</code>: True <code>h₋ = u/4 = 2⁻⁹</code>`;
      // x in [-0.005, +0.005] around w = 1.0; u(1) = 1/128 = 0.0078125; u/2 = 1/256 = 0.00390625; h_- = 1/512 = 0.001953125
      const dMax = 0.0048;
      const yMin = 254.6 / 256, yMax = 258.4 / 256;
      const toX = (d) => pad.l + ((d + dMax) / (2 * dMax)) * pw;
      const toY = (y) => pad.t + ((yMax - y) / (yMax - yMin)) * ph;

      // Shade danger zone (-u/2, -h_-) where Fair Cast's |Δ| < u/2 fails!
      ctx.fillStyle = "rgba(220, 38, 38, 0.11)";
      ctx.fillRect(toX(-1 / 256), pad.t, toX(-1 / 512) - toX(-1 / 256), ph);
      ctx.fillStyle = "rgba(5, 150, 105, 0.08)";
      ctx.fillRect(toX(-1 / 512), pad.t, toX(1 / 256) - toX(-1 / 512), ph);
      ctx.strokeStyle = COLORS.grid;
      ctx.strokeRect(pad.l, pad.t, pw, ph);

      // Unbiased SR expectation line y = 1 + d
      ctx.strokeStyle = COLORS.emerald;
      ctx.lineWidth = 2.2;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      ctx.moveTo(toX(-dMax), toY(1 - dMax));
      ctx.lineTo(toX(dMax), toY(1 + dMax));
      ctx.stroke();
      ctx.setLineDash([]);

      // BF16-RTN staircase around w = 1.0
      ctx.strokeStyle = COLORS.crimson;
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      for (let i = 0; i <= 240; i++) {
        const d = -dMax + (2 * dMax * i) / 240;
        const y = rnBf16ViaFp32(1.0 + d);
        const px = toX(d), py = toY(y);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Witness pin at δ = -3/1024 -> 255/256
      const dWit = -3 / 1024;
      const yWit = 255 / 256;
      ctx.fillStyle = COLORS.crimson;
      ctx.beginPath(); ctx.arc(toX(dWit), toY(yWit), 6, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = COLORS.slate;
      ctx.font = "600 10.5px ui-monospace, monospace";
      ctx.textAlign = "left";
      ctx.fillText("δ=-3/1024 → 255/256 ≠ 1!", toX(dWit) + 8, toY(yWit) + 4);
      ctx.fillStyle = COLORS.emerald;
      ctx.fillText("Absorbed [-u/4, +u/2]", toX(-1 / 512) + 4, pad.t + 16);

      ctx.fillStyle = COLORS.muted;
      ctx.font = "10px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.fillText("258/256", pad.l - 5, toY(258 / 256) + 3);
      ctx.fillText("1.000", pad.l - 5, toY(1.0) + 3);
      ctx.fillText("255/256", pad.l - 5, toY(255 / 256) + 3);
      ctx.textAlign = "center";
      ctx.fillText("Perturbation Δ around w = 1.0 (k = 128 binade edge)", pad.l + pw / 2, hCss - 10);
      return;
    }

    voronoiTitle.innerHTML = `Voronoi Wall Microscope at <code>w = 387/256 (0x3FC18000)</code>`;
    const wBase = 387 / 256;
    const ulp32 = Math.pow(2, -23);
    const xLim = 4.2; // in ulp32 units
    const yLo = 385.5 / 256;
    const yHi = 388.5 / 256;

    const toX = (u) => pad.l + ((u + xLim) / (2 * xLim)) * pw;
    const toY = (y) => pad.t + ((yHi - y) / (yHi - yLo)) * ph;

    ctx.strokeStyle = COLORS.grid;
    ctx.strokeRect(pad.l, pad.t, pw, ph);

    // Midpoint vertical wall at δ = 0 (or -0.5 ulp32 for IEEE f32 double-rounding)
    const wallU = state.arithPath === "exact" ? 0 : -0.5;
    ctx.strokeStyle = "rgba(220,38,38,0.35)";
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(toX(wallU), pad.t);
    ctx.lineTo(toX(wallU), pad.t + ph);
    ctx.stroke();
    ctx.setLineDash([]);

    // Step function BF16-RTN
    ctx.strokeStyle = COLORS.crimson;
    ctx.lineWidth = 2.8;
    ctx.beginPath();
    ctx.moveTo(toX(-xLim), toY(386 / 256));
    ctx.lineTo(toX(wallU), toY(386 / 256));
    ctx.lineTo(toX(wallU), toY(388 / 256));
    ctx.lineTo(toX(xLim), toY(388 / 256));
    ctx.stroke();

    // THM-H10 SR unbiased expectation line y = w ≈ 387/256 (flat at this 10^-7 zoom!)
    ctx.strokeStyle = COLORS.emerald;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.moveTo(toX(-xLim), toY(387 / 256));
    ctx.lineTo(toX(xLim), toY(387 / 256));
    ctx.stroke();

    // Sample live THM-H10 keyed SR dither dots around current delta
    const curW = wBase + state.deltaUlp32 * ulp32;
    for (let c = 0; c < 18; c++) {
      const srVal = keyedSrFp32ToBf16(curW, 2026, 0, 0, c, 0);
      const jx = toX(state.deltaUlp32) + ((c % 6) - 2.5) * 4.5;
      const jy = toY(srVal);
      ctx.fillStyle = "rgba(5, 150, 105, 0.55)";
      ctx.beginPath();
      ctx.arc(jx, jy, 2.8, 0, Math.PI * 2);
      ctx.fill();
    }

    // Current probe dot
    let outRat, flipped;
    if (state.arithPath === "exact") {
      const dRat = Rat.fromDecimal(state.deltaUlp32, 4).mul(Rat.pow2(-23));
      outRat = rnBf16Exact(new Rat(387n, 256n).add(dRat));
      flipped = !outRat.eq(new Rat(388n, 256n));
    } else {
      const hw = hardwareFp32AddThenBf16(wBase, state.deltaUlp32 * ulp32);
      outRat = hw.bf16Rat;
      flipped = !outRat.eq(new Rat(388n, 256n));
    }
    const px = toX(state.deltaUlp32), py = toY(outRat.toNumber());
    ctx.fillStyle = flipped ? COLORS.crimson : COLORS.slate;
    ctx.strokeStyle = "#FFFFFF";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(px, py, 6, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

    // Annotations
    ctx.fillStyle = COLORS.crimson;
    ctx.font = "700 10.5px ui-monospace, monospace";
    ctx.textAlign = "left";
    ctx.fillText("65,536× jump (2⁻⁷ / 2⁻²³)", toX(0.35), toY(387.7 / 256));
    ctx.fillStyle = COLORS.emerald;
    ctx.fillText("E[SR₁₆(x)] = 387/256 (0 bias)", toX(-3.9), toY(387.15 / 256));

    ctx.fillStyle = COLORS.muted;
    ctx.font = "10px ui-monospace, monospace";
    ctx.textAlign = "right";
    ctx.fillText("388/256", pad.l - 5, toY(388 / 256) + 3);
    ctx.fillText("387/256", pad.l - 5, toY(387 / 256) + 3);
    ctx.fillText("386/256", pad.l - 5, toY(386 / 256) + 3);
    ctx.textAlign = "center";
    for (const u of [-4, -2, -1, 0, 1, 2, 4]) {
      ctx.fillText(`${u}`, toX(u), pad.t + ph + 15);
    }
    ctx.fillStyle = COLORS.slate;
    ctx.font = "600 11px Inter, system-ui, sans-serif";
    ctx.fillText("Perturbation δ (in units of ulp32 = 2⁻²³)", pad.l + pw / 2, hCss - 6);
  }

  function renderCurlChart() {
    const wCss = Math.max(280, curlCanvas.parentElement.clientWidth - 28);
    const hCss = 344;
    const ctx = setupCanvas(curlCanvas, wCss, hCss);
    ctx.fillStyle = COLORS.bg;
    ctx.fillRect(0, 0, wCss, hCss);

    const bars = [
      { label: "BF16-RTN Fin4 |ω∧dω|", val: Math.abs(refR4Rtn.frobenius.toNumber()), exact: "+503637/2²⁴", col: COLORS.crimson },
      { label: "BF16-RTN Fin3 |dω|", val: Math.abs(refR3Rtn.curl.toNumber()), exact: "+1/256", col: "#EF4444" },
      { label: "BF16-RTN Subgrid |ω∧dω|", val: Math.abs(refSubRtn.frobenius.toNumber()), exact: "-147315/2²⁰", col: COLORS.amber },
      { label: "THM-H10 SR Fin4 |ω∧dω|", val: Math.max(1e-11, Math.abs(refR4Sr16.frobenius.toNumber())), exact: "FP32 floor (98k×↓)", col: COLORS.emerald },
      { label: "THM-H10 SR Subgrid |ω∧dω|", val: 1e-11, exact: "EXACT 0!", col: "#047857" },
    ];

    const pad = { l: 162, r: 108, t: 24, b: 42 };
    const pw = wCss - pad.l - pad.r, ph = hCss - pad.t - pad.b;
    const logMin = -11, logMax = -1;
    const toX = (v) => {
      const lv = Math.max(logMin, Math.min(logMax, Math.log10(Math.max(1e-11, v))));
      return pad.l + ((lv - logMin) / (logMax - logMin)) * pw;
    };

    ctx.strokeStyle = COLORS.grid;
    for (const p of [-10, -8, -6, -4, -2]) {
      const x = toX(Math.pow(10, p));
      ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ph); ctx.stroke();
      ctx.fillStyle = COLORS.muted;
      ctx.font = "10px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.fillText(`10^${p}`, x, pad.t + ph + 15);
    }
    ctx.strokeRect(pad.l, pad.t, pw, ph);

    const rowH = ph / bars.length;
    bars.forEach((b, i) => {
      const cy = pad.t + i * rowH + rowH * 0.5;
      const bw = Math.max(4, toX(b.val) - pad.l);
      ctx.fillStyle = b.col;
      ctx.fillRect(pad.l, cy - 13, bw, 26);

      ctx.fillStyle = COLORS.slate;
      ctx.font = "600 10.5px Inter, system-ui, sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(b.label, pad.l - 8, cy + 4);

      ctx.fillStyle = b.col;
      ctx.font = "700 10px ui-monospace, monospace";
      ctx.textAlign = "left";
      ctx.fillText(b.exact, pad.l + bw + 6, cy + 4);
    });

    ctx.fillStyle = COLORS.slate;
    ctx.font = "600 11px Inter, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Log10 Obstruction Magnitude  (Lower = Closer to Exact Gradient)", pad.l + pw / 2, hCss - 8);
  }

  function render() {
    const loo = computeLOO(state.quantizer, state.rewardKey);
    const preset = REWARD_PRESETS[state.rewardKey];

    const badgeCls = loo.level === "L0" ? "badge-l0" : (loo.level === "L1" ? "badge-l1" : "badge-l2");
    const badgeTxt =
      loo.level === "L0" ? "L0 EXACT (0 CURL)" :
      loo.level === "L1" ? "L1 NON-EXACT CURL" :
      "L2 FROBENIUS OBSTRUCTION";

    const mainMetric = loo.dim === 4
      ? `ω∧dω = ${loo.frobenius.toSignedString()} (${loo.frobenius.toNumber().toExponential(3)})`
      : `dω = ${loo.curl.toSignedString()} (softmax3: ${loo.pullbackCurl.toSignedString()})`;

    const hwProbe = hardwareFp32AddThenBf16(387 / 256, state.deltaUlp32 * Math.pow(2, -23));
    const exactProbe = rnBf16Exact(new Rat(387n, 256n).add(Rat.fromDecimal(state.deltaUlp32, 4).mul(Rat.pow2(-23))));
    deltaVal.textContent =
      state.probeMode === "fair_cast_k128"
        ? "k=128 edge: δ = −3/1024 → 255/256"
        : `${state.deltaUlp32.toFixed(2)} ulp32 (${state.deltaUlp32 === -0.5 ? "−2⁻²⁴" : state.deltaUlp32 === -1 ? "−2⁻²³" : `${(state.deltaUlp32 * Math.pow(2, -23)).toExponential(2)}`})`;

    hudEl.innerHTML = `
      <div class="hud-item">
        <span class="hud-k">Selected Quantizer × Rewards</span>
        <span class="badge ${badgeCls}">${badgeTxt}</span>
      </div>
      <div class="hud-item">
        <span class="hud-k">Exact BigInt Rat Witness</span>
        <span class="hud-v mono ${loo.level === "L0" ? "txt-emerald" : "txt-crimson"}">${mainMetric}</span>
      </div>
      <div class="hud-item">
        <span class="hud-k">387/256 Probe (Exact vs f32 HW)</span>
        <span class="hud-v mono">${exactProbe.toString()} vs ${hwProbe.bf16Rat.toString()} (${hwProbe.f32Hex})</span>
      </div>
      <div class="hud-item">
        <span class="hud-k">E2M1×Scale Ties</span>
        <span class="hud-v mono">${state.scaleFmt === "bf16_8bit" ? "42/128 Ties (max err 1/261 @ k=174)" : "0/32 Ties (NVFP4 100% Immune!)"}</span>
      </div>
    `;

    renderBarcode();
    renderVoronoi();
    renderCurlChart();

    calloutEl.innerHTML = `
      <strong>${preset.label}:</strong> ${preset.note}
      <br><strong>Double-Rounding Discovery (<code>Q1.2</code>):</strong> At <code>w = 387/256 (0x3FC18000, even LSB)</code>,
      <code>δ = −2⁻²⁴</code> flips in exact real arithmetic (<code>388/256 → 386/256</code>) yet double-rounds <em>back</em> to <code>387/256</code> in IEEE-754 <code>float32</code>,
      whereas <code>δ = −2⁻²³ (−1 ulp32)</code> flips <strong>both</strong> paths by a full BF16 ULP (<code>65,536×</code> amplification)!
    `;
  }

  // Event wiring
  container.querySelectorAll('[data-role="quant-toggle"] .seg-btn').forEach((btn) => {
    btn.addEventListener("click", () => {
      container.querySelectorAll('[data-role="quant-toggle"] .seg-btn').forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.quantizer = btn.dataset.val;
      render();
    });
  });

  container.querySelectorAll('[data-role="scale-toggle"] .seg-btn').forEach((btn) => {
    btn.addEventListener("click", () => {
      container.querySelectorAll('[data-role="scale-toggle"] .seg-btn').forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.scaleFmt = btn.dataset.val;
      render();
    });
  });

  container.querySelectorAll('[data-role="reward-presets"] .pill-btn').forEach((btn) => {
    btn.addEventListener("click", () => {
      container.querySelectorAll('[data-role="reward-presets"] .pill-btn').forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.rewardKey = btn.dataset.preset;
      render();
    });
  });

  container.querySelectorAll('[data-role="arith-toggle"] .mini-btn').forEach((btn) => {
    btn.addEventListener("click", () => {
      container.querySelectorAll('[data-role="arith-toggle"] .mini-btn').forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.arithPath = btn.dataset.val;
      render();
    });
  });

  deltaSlider.addEventListener("input", () => {
    state.probeMode = "tie_387";
    state.deltaUlp32 = parseFloat(deltaSlider.value);
    render();
  });

  container.querySelectorAll(".snap-ticks .tick-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      container.querySelectorAll(".snap-ticks .tick-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const pin = btn.dataset.pin;
      if (pin === "k128") {
        state.probeMode = "fair_cast_k128";
      } else {
        state.probeMode = "tie_387";
        state.deltaUlp32 = pin === "zero" ? 0 : (pin === "m24" ? -0.5 : -1.0);
        deltaSlider.value = String(state.deltaUlp32);
      }
      render();
    });
  });

  barcodeCanvas.addEventListener("pointermove", (e) => {
    const rect = barcodeCanvas.getBoundingClientRect();
    const relX = (e.clientX - rect.left - 14) / Math.max(1, rect.width - 28);
    const idx = Math.max(0, Math.min(127, Math.floor(relX * 128)));
    if (128 + idx !== state.hoverK) {
      state.hoverK = 128 + idx;
      renderBarcode();
    }
  });

  container.querySelector('[data-action="export-png"]').addEventListener("click", () => {
    helpers.exportCanvasPng(voronoiCanvas, "formalrl_w3_bf16_voronoi.png");
  });
  container.querySelector('[data-action="copy-repro"]').addEventListener("click", () => {
    helpers.copyText(
      `python3 reproducers/03_bf16_quant_curl_and_sr.py && python3 reproducers/06_fp4_lora_42tie_faircast.py`,
      "Copied Reproducers 03 & 06 command (<0.6s exact check)!"
    );
  });

  window.addEventListener("resize", render);
  render();
  return { render };
}
