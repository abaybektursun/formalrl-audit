/**
 * Widget 2: Binary-vs-Graded GRPO Contact Cliff & Safe-vs-Jackpot Explorer.
 *
 * Exact BigInt `Rat` engine matching Lean 4.36 (`Wave4GRPOContact.W4_2a..W4_2c`) and
 * `reproducers/02_graded_grpo_contact_form.py`:
 *   - Pairwise G = 2 kernel `M_ε[i,j] = ((R_i - R_j)/2) / (|R_i - R_j|/2 + ε)`
 *   - Universal Contact 3-Form identity: `ω_ε ∧ dω_ε = -2 · Pf(M_ε) dp₀ ∧ dp₁ ∧ dp₂`
 *     (`-2` at ε=0, `-143/210` at ε=1/2 for `R=(0,1,3,7)`, identically `0` on binary `{0,1}`)
 *   - Exact `3^G` Safe-vs-Jackpot bandit enumeration (`-137.8981×` GRPO std-norm vs `+1.0000×` Dr. GRPO/LOO)
 *   - Live Cohomological Level Badge (`L0 EXACT` / `L1 CONFORMAL` / `L2 CONTACT FORM`).
 */

import { Rat } from "../lib/rat.js";

const COLORS = {
  emerald: "#059669",
  amber: "#D97706",
  crimson: "#DC2626",
  slate: "#0F172A",
  muted: "#64748B",
  grid: "#E2E8F0",
  bg: "#FFFFFF",
};

// ---------------------------------------------------------------------------
// Exact BigInt Rational GRPO Contact Form & Jackpot Engines (exported for Node tests)
// ---------------------------------------------------------------------------

export function aGrpoEpsRat(r1, r2, eps) {
  const a = Rat.of(r1), b = Rat.of(r2), e = Rat.of(eps);
  if (a.eq(b)) return Rat.ZERO;
  const half = a.sub(b).div(new Rat(2n, 1n));
  return half.div(half.abs().add(e));
}

export function pfaffian4Rat(M) {
  return M[0][1].mul(M[2][3]).sub(M[0][2].mul(M[1][3])).add(M[0][3].mul(M[1][2]));
}

/**
 * Exact G = 2 pairwise GRPO 1-form, exterior derivative `dω`, Frobenius 3-form `ω ∧ dω`,
 * and Cohomological level classification on `Δ₃°` for arbitrary 4 rewards & `ε ≥ 0`.
 */
export function evaluateGrpoContactForm(rewards, epsInput, estimator = "grpo_std") {
  const R = rewards.map((v) => Rat.of(v));
  const eps = Rat.of(epsInput);
  const M = [0, 1, 2, 3].map((i) =>
    [0, 1, 2, 3].map((j) =>
      estimator === "dr_grpo" ? R[i].sub(R[j]) : aGrpoEpsRat(R[i], R[j], eps)
    )
  );
  // On Δ₃°, for antisymmetric M, dω = (2*(M01-M03+M13), 2*(M02-M03+M23), 2*(M12-M13+M23))?
  // Compute directly from exact 16-pair rollout sum at interior point (1/4, 1/4, 1/4)
  const x = [new Rat(1n, 4n), new Rat(1n, 4n), new Rat(1n, 4n)];
  const p = [x[0], x[1], x[2], Rat.ONE.sub(x[0]).sub(x[1]).sub(x[2])];
  const dp = [
    [Rat.ONE, Rat.ZERO, Rat.ZERO],
    [Rat.ZERO, Rat.ONE, Rat.ZERO],
    [Rat.ZERO, Rat.ZERO, Rat.ONE],
    [Rat.ONE.neg(), Rat.ONE.neg(), Rat.ONE.neg()],
  ];
  const two = new Rat(2n, 1n);
  const omega = [Rat.ZERO, Rat.ZERO, Rat.ZERO];
  const jac = [
    [Rat.ZERO, Rat.ZERO, Rat.ZERO],
    [Rat.ZERO, Rat.ZERO, Rat.ZERO],
    [Rat.ZERO, Rat.ZERO, Rat.ZERO],
  ];
  for (let a = 0; a < 4; a++) {
    for (let b = 0; b < 4; b++) {
      for (let v = 0; v < 3; v++) {
        omega[v] = omega[v].add(M[a][b].mul(p[b]).mul(dp[a][v]).add(M[b][a].mul(p[a]).mul(dp[b][v])).div(two));
        for (let u = 0; u < 3; u++) {
          jac[u][v] = jac[u][v].add(
            M[a][b].mul(dp[b][u]).mul(dp[a][v]).add(M[b][a].mul(dp[a][u]).mul(dp[b][v])).div(two)
          );
        }
      }
    }
  }
  const c01 = jac[0][1].sub(jac[1][0]);
  const c02 = jac[0][2].sub(jac[2][0]);
  const c12 = jac[1][2].sub(jac[2][1]);
  const frob = omega[0].mul(c12).add(omega[1].mul(c02.neg())).add(omega[2].mul(c01));
  const pf = pfaffian4Rat(M);

  const maxCurl = Math.max(Math.abs(c01.toNumber()), Math.abs(c02.toNumber()), Math.abs(c12.toNumber()));
  const absFrob = Math.abs(frob.toNumber());
  let level = "L0";
  if (absFrob >= 1e-12) level = "L2";
  else if (maxCurl >= 1e-12) level = "L1";

  return { R, eps, M, pfaffian: pf, omega, curls: [c01, c02, c12], frobenius: frob, level };
}

/**
 * Exact `3^G` Safe-vs-Jackpot Bandit ascent projection `⟨E[U], ∇J⟩ / ‖∇J‖²`
 * comparing GRPO std-norm against Dr. GRPO / Exact LOO.
 */
export function evaluateSafeVsJackpot(rSafe = 0.49, rJackpot = 10.0, pJackpot = 0.05, G = 4, eps = 0.0) {
  const outcomes = [
    { a: 0, r: rSafe, pr: 0.5 },
    { a: 1, r: rJackpot, pr: 0.5 * pJackpot },
    { a: 1, r: 0.0, pr: 0.5 * (1 - pJackpot) },
  ];
  const S = [
    [0.5, -0.5],
    [-0.5, 0.5],
  ];
  let gJ0 = 0, gJ1 = 0;
  for (const o of outcomes) {
    gJ0 += o.pr * o.r * S[o.a][0];
    gJ1 += o.pr * o.r * S[o.a][1];
  }
  const gJNormSq = gJ0 * gJ0 + gJ1 * gJ1;

  let fLoo0 = 0, fLoo1 = 0;
  let fGrpo0 = 0, fGrpo1 = 0;
  const total = Math.pow(3, G);
  const tup = new Array(G);

  for (let idx = 0; idx < total; idx++) {
    let tmp = idx;
    let w = 1.0;
    let sumR = 0.0;
    for (let g = 0; g < G; g++) {
      const oi = tmp % 3;
      tmp = (tmp / 3) | 0;
      tup[g] = outcomes[oi];
      w *= tup[g].pr;
      sumR += tup[g].r;
    }
    const meanR = sumR / G;
    let varR = 0;
    for (let g = 0; g < G; g++) {
      const d = tup[g].r - meanR;
      varR += d * d;
    }
    varR /= G;
    const denom = Math.sqrt(varR) + eps;

    for (let g = 0; g < G; g++) {
      const s = S[tup[g].a];
      const aLoo = tup[g].r - (sumR - tup[g].r) / (G - 1);
      fLoo0 += (w * aLoo * s[0]) / G;
      fLoo1 += (w * aLoo * s[1]) / G;
      if (varR > 0 && denom > 0) {
        const aGrpo = (tup[g].r - meanR) / denom;
        fGrpo0 += (w * aGrpo * s[0]) / G;
        fGrpo1 += (w * aGrpo * s[1]) / G;
      }
    }
  }

  const projLoo = gJNormSq > 1e-18 ? (fLoo0 * gJ0 + fLoo1 * gJ1) / gJNormSq : 0;
  const projGrpo = gJNormSq > 1e-18 ? (fGrpo0 * gJ0 + fGrpo1 * gJ1) / gJNormSq : 0;
  return {
    evSafe: rSafe,
    evJackpot: pJackpot * rJackpot,
    gradJ: [gJ0, gJ1],
    projLoo,
    projGrpo,
  };
}

// ---------------------------------------------------------------------------
// Interactive Widget UI & HiDPI Canvas Renderer
// ---------------------------------------------------------------------------

const PRESETS = {
  canonical: { label: "Graded Canonical (0, 1, 3, 7)", R: [0, 1, 3, 7], eps: 0.5 },
  binary: { label: "Binary Exact (0, 0, 1, 1)", R: [0, 0, 1, 1], eps: 0.5 },
  threeLevel: { label: "3-Level Graded (0, 0.5, 1, 1)", R: [0, 0.5, 1, 1], eps: 0.5 },
  unitRubric: { label: "Unit Rubric (0, 0.1, 0.5, 1)", R: [0, 0.1, 0.5, 1], eps: 0.1 },
  mixedSign: { label: "Mixed Sign (-3, 0, 2, 10)", R: [-3, 0, 2, 10], eps: 0.5 },
};

export function mountContactWidget(container, helpers) {
  const state = {
    R: [0, 1, 3, 7],
    eps: 0.5,
    estimator: "grpo_std", // "grpo_std" | "dr_grpo"
    rSafe: 0.49,
    rJackpot: 10.0,
    pJackpot: 0.05,
    G: 4,
  };

  container.innerHTML = `
    <div class="widget-shell">
      <div class="widget-header">
        <div>
          <div class="eyebrow">WIDGET 2 · LEAN 4.36 <code>Wave4GRPOContact.{W4_2a, W4_2b, W4_2c}</code></div>
          <h2 class="widget-title">Binary-vs-Graded GRPO Contact Cliff &amp; Safe-vs-Jackpot Explorer</h2>
          <p class="widget-subtitle">
            Binary GRPO (<code>R ∈ {0,1}</code>) is <code>L0</code> exact due to binary reward symmetry.
            Move any reward slider off binary to observe <code>ω<sub>ε</sub> ∧ dω<sub>ε</sub> = −2·Pf(M<sub>ε</sub>)</code> become nonzero for <em>every</em> stabilizer <code>ε ≥ 0</code>.
          </p>
        </div>
        <div class="widget-actions">
          <button class="btn btn-secondary" data-action="copy-repro">Copy &lt;1s Reproducer</button>
          <button class="btn btn-secondary" data-action="export-png">Export Watermarked PNG</button>
        </div>
      </div>

      <div class="preset-bar" data-role="presets">
        ${Object.entries(PRESETS)
          .map(([k, p]) => `<button class="pill-btn ${k === "canonical" ? "active" : ""}" data-preset="${k}">${p.label}</button>`)
          .join("")}
      </div>

      <div class="controls-bar controls-grid-2">
        <div class="control-group">
          <label class="control-label">Estimator</label>
          <div class="seg-control" data-role="est-toggle">
            <button class="seg-btn active" data-val="grpo_std">GRPO (std-norm)</button>
            <button class="seg-btn" data-val="dr_grpo">Dr. GRPO / Exact LOO (Fix)</button>
          </div>
        </div>

        <div class="control-group">
          <label class="control-label">Stabilizer <code>ε ≥ 0</code> <span class="val-pill" data-role="eps-val">0.50 (1/2)</span></label>
          <input type="range" min="0" max="2.0" step="0.01" value="0.50" data-role="eps-slider">
          <div class="snap-ticks">
            <button class="tick-btn" data-eps="0">0</button>
            <button class="tick-btn" data-eps="0.01">0.01</button>
            <button class="tick-btn" data-eps="0.1">0.1</button>
            <button class="tick-btn" data-eps="0.5">1/2</button>
            <button class="tick-btn" data-eps="1.0">1.0</button>
            <button class="tick-btn" data-eps="2.0">2.0</button>
          </div>
        </div>
      </div>

      <div class="controls-bar controls-grid-4">
        ${[0, 1, 2, 3]
          .map(
            (i) => `
          <div class="control-group">
            <label class="control-label">Reward <code>R<sub>${i}</sub></code> <span class="val-pill" data-role="r-val-${i}">${state.R[i]}</span></label>
            <input type="range" min="-5" max="15" step="0.25" value="${state.R[i]}" data-role="r-slider-${i}">
          </div>`
          )
          .join("")}
      </div>

      <div class="hud-strip" data-role="hud"></div>

      <div class="viz-grid viz-grid-2">
        <div class="canvas-card">
          <div class="canvas-card-head">
            <span>Universal Contact 3-Form <code>|ω<sub>ε</sub> ∧ dω<sub>ε</sub>| = 2·|Pf(M<sub>ε</sub>)|</code> vs <code>ε ∈ [0, 2]</code></span>
            <span class="hint-text">Never reaches 0 for any finite ε ≥ 0 on 4 distinct rewards</span>
          </div>
          <canvas data-role="pf-canvas"></canvas>
        </div>

        <div class="canvas-card">
          <div class="canvas-card-head">
            <span>Safe-vs-Jackpot Bandit Ascent Projection <code>⟨E[U], ∇J⟩ / ‖∇J‖²</code></span>
            <span class="hint-text" data-role="ev-hint">EV(Jackpot)=0.50 &gt; R_safe=0.49</span>
          </div>
          <canvas data-role="jackpot-canvas"></canvas>
          <div class="mini-sliders">
            <label>R<sub>safe</sub> <span class="mono" data-role="rsafe-val">0.49</span><input type="range" min="0.10" max="0.95" step="0.01" value="0.49" data-role="rsafe-slider"></label>
            <label>R<sub>jackpot</sub> <span class="mono" data-role="rjack-val">10</span><input type="range" min="2" max="20" step="0.5" value="10" data-role="rjack-slider"></label>
            <label>p<sub>jackpot</sub> <span class="mono" data-role="pjack-val">0.05</span><input type="range" min="0.01" max="0.25" step="0.01" value="0.05" data-role="pjack-slider"></label>
            <label>Group G <span class="mono" data-role="g-val">4</span><input type="range" min="2" max="4" step="1" value="4" data-role="g-slider"></label>
          </div>
        </div>
      </div>

      <div class="math-callout" data-role="callout"></div>
    </div>
  `;

  const pfCanvas = container.querySelector('[data-role="pf-canvas"]');
  const jpCanvas = container.querySelector('[data-role="jackpot-canvas"]');
  const hudEl = container.querySelector('[data-role="hud"]');
  const calloutEl = container.querySelector('[data-role="callout"]');
  const epsSlider = container.querySelector('[data-role="eps-slider"]');
  const epsVal = container.querySelector('[data-role="eps-val"]');
  const evHint = container.querySelector('[data-role="ev-hint"]');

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

  function render() {
    const epsRat = Rat.fromDecimal(state.eps, 4);
    const res = evaluateGrpoContactForm(state.R, epsRat, state.estimator);
    const jp = evaluateSafeVsJackpot(state.rSafe, state.rJackpot, state.pJackpot, state.G, 0.0);

    epsVal.textContent = epsRat.d === 1n ? `${state.eps.toFixed(2)}` : `${state.eps.toFixed(2)} (${epsRat.toString()})`;
    for (let i = 0; i < 4; i++) {
      container.querySelector(`[data-role="r-val-${i}"]`).textContent = String(state.R[i]);
    }
    evHint.textContent = `EV(Jackpot) = ${jp.evJackpot.toFixed(2)} vs R_safe = ${jp.evSafe.toFixed(2)}`;

    const badgeClass = res.level === "L0" ? "badge-l0" : (res.level === "L1" ? "badge-l1" : "badge-l2");
    const badgeLabel =
      res.level === "L0" ? "L0 EXACT (dω = 0)" :
      res.level === "L1" ? "L1 CONFORMAL (dω ≠ 0, ω∧dω = 0)" :
      "L2 CONTACT FORM (ω∧dω ≠ 0)";

    hudEl.innerHTML = `
      <div class="hud-item">
        <span class="hud-k">Cohomological Class</span>
        <span class="badge ${badgeClass}">${badgeLabel}</span>
      </div>
      <div class="hud-item">
        <span class="hud-k">Exact Pfaffian Pf(M<sub>ε</sub>)</span>
        <span class="hud-v mono">${res.pfaffian.toString()} (${res.pfaffian.toFixed(5)})</span>
      </div>
      <div class="hud-item">
        <span class="hud-k">Exact Contact 3-Form ω<sub>ε</sub> ∧ dω<sub>ε</sub></span>
        <span class="hud-v mono ${res.level === "L2" ? "txt-crimson" : "txt-emerald"}">${res.frobenius.toString()} (${res.frobenius.toFixed(5)})</span>
      </div>
      <div class="hud-item">
        <span class="hud-k">Jackpot Ascent (GRPO vs Fix)</span>
        <span class="hud-v mono"><span class="${jp.projGrpo < 0 ? "txt-crimson" : "txt-emerald"}">${jp.projGrpo.toFixed(2)}×</span> vs <span class="txt-emerald">${jp.projLoo >= 0 ? "+" : ""}${jp.projLoo.toFixed(2)}×</span></span>
      </div>
    `;

    // Left Canvas: |ω_ε ∧ dω_ε| across ε ∈ [0, 2]
    const wPf = Math.max(280, pfCanvas.parentElement.clientWidth - 28);
    const hPf = 340;
    const ctx = setupCanvas(pfCanvas, wPf, hPf);
    ctx.fillStyle = COLORS.bg;
    ctx.fillRect(0, 0, wPf, hPf);

    const pad = { l: 54, r: 22, t: 24, b: 40 };
    const pw = wPf - pad.l - pad.r, ph = hPf - pad.t - pad.b;

    // Sample curve for GRPO std-norm on current R
    const N = 160;
    const epsMax = 2.0;
    const ys = [];
    let yMax = 2.15;
    for (let i = 0; i <= N; i++) {
      const e = (i / N) * epsMax;
      // Fast float Pfaffian of M_e
      const Mf = (a, b) => {
        if (state.R[a] === state.R[b]) return 0;
        const hd = (state.R[a] - state.R[b]) / 2;
        return hd / (Math.abs(hd) + e);
      };
      const pf = Mf(0, 1) * Mf(2, 3) - Mf(0, 2) * Mf(1, 3) + Mf(0, 3) * Mf(1, 2);
      const val = Math.abs(-2 * pf);
      ys.push(val);
      if (val * 1.12 > yMax) yMax = val * 1.12;
    }

    const toX = (e) => pad.l + (e / epsMax) * pw;
    const toY = (v) => pad.t + ((yMax - v) / yMax) * ph;

    // Grid
    ctx.strokeStyle = COLORS.grid;
    ctx.lineWidth = 1;
    for (let k = 0; k <= 4; k++) {
      const gy = (yMax * k) / 4;
      ctx.beginPath(); ctx.moveTo(pad.l, toY(gy)); ctx.lineTo(pad.l + pw, toY(gy)); ctx.stroke();
      ctx.fillStyle = COLORS.muted;
      ctx.font = "10px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.fillText(gy.toFixed(2), pad.l - 6, toY(gy) + 3);
    }
    ctx.strokeRect(pad.l, pad.t, pw, ph);

    // Emerald baseline at y = 0 (Binary GRPO & Dr. GRPO / Exact LOO)
    ctx.strokeStyle = COLORS.emerald;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(toX(0), toY(0));
    ctx.lineTo(toX(epsMax), toY(0));
    ctx.stroke();

    // Crimson curve for current R under GRPO std-norm
    const isBinary = ys[0] < 1e-12;
    ctx.strokeStyle = state.estimator === "dr_grpo" || isBinary ? COLORS.emerald : COLORS.crimson;
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    for (let i = 0; i <= N; i++) {
      const v = state.estimator === "dr_grpo" ? 0 : ys[i];
      const px = toX((i / N) * epsMax), py = toY(v);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // Glowing pin at current ε
    const curAbs = Math.abs(res.frobenius.toNumber());
    const pxPin = toX(state.eps), pyPin = toY(curAbs);
    ctx.fillStyle = res.level === "L2" ? "rgba(220,38,38,0.18)" : "rgba(5,150,105,0.18)";
    ctx.beginPath(); ctx.arc(pxPin, pyPin, 12, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = res.level === "L2" ? COLORS.crimson : COLORS.emerald;
    ctx.beginPath(); ctx.arc(pxPin, pyPin, 5.5, 0, Math.PI * 2); ctx.fill();

    ctx.fillStyle = COLORS.slate;
    ctx.font = "600 11px ui-monospace, monospace";
    ctx.textAlign = state.eps > 1.2 ? "right" : "left";
    const lblOff = state.eps > 1.2 ? -10 : 10;
    ctx.fillText(`ω∧dω = ${res.frobenius.toString()}`, pxPin + lblOff, Math.max(pad.t + 16, pyPin - 10));

    // X ticks
    ctx.fillStyle = COLORS.muted;
    ctx.font = "10px ui-monospace, monospace";
    ctx.textAlign = "center";
    for (const e of [0, 0.5, 1.0, 1.5, 2.0]) {
      ctx.fillText(e.toFixed(1), toX(e), pad.t + ph + 16);
    }
    ctx.fillStyle = COLORS.slate;
    ctx.font = "600 11.5px Inter, system-ui, sans-serif";
    ctx.fillText("Stabilizer ε", pad.l + pw / 2, hPf - 8);

    // Right Canvas: Safe-vs-Jackpot Horizontal Symlog Bar Chart
    const wJp = Math.max(280, jpCanvas.parentElement.clientWidth - 28);
    const hJp = 264;
    const jctx = setupCanvas(jpCanvas, wJp, hJp);
    jctx.fillStyle = COLORS.bg;
    jctx.fillRect(0, 0, wJp, hJp);

    const bars = [
      { label: "Dr. GRPO / Exact LOO", val: jp.projLoo, col: COLORS.emerald, tag: "L0 Exact Fix" },
      { label: "THM-E13 budget_gate", val: 0.99, col: "#10B981", tag: "Ascent Guard" },
      { label: "AR3PO (graded ref)", val: -5.664, col: COLORS.amber, tag: "Reversal" },
      { label: "Clip-Cov (ref)", val: -10.458, col: "#EA580C", tag: "Reversal" },
      { label: `GRPO std-norm (live G=${state.G})`, val: jp.projGrpo, col: jp.projGrpo < 0 ? COLORS.crimson : COLORS.emerald, tag: "Live" },
    ];
    // Symlog transform: sign(x) * log10(1 + |x|)
    const sym = (v) => Math.sign(v) * Math.log10(1 + Math.abs(v));
    const maxS = Math.max(2.3, ...bars.map((b) => Math.abs(sym(b.val)) * 1.15));
    const jpPad = { l: 158, r: 64, t: 22, b: 34 };
    const jw = wJp - jpPad.l - jpPad.r;
    const jh = hJp - jpPad.t - jpPad.b;
    const zeroX = jpPad.l + (maxS / (2 * maxS)) * jw;
    const valX = (v) => jpPad.l + ((sym(v) + maxS) / (2 * maxS)) * jw;

    // Shade downhill half
    jctx.fillStyle = "rgba(220, 38, 38, 0.05)";
    jctx.fillRect(jpPad.l, jpPad.t, zeroX - jpPad.l, jh);
    jctx.fillStyle = "rgba(5, 150, 105, 0.05)";
    jctx.fillRect(zeroX, jpPad.t, jpPad.l + jw - zeroX, jh);

    jctx.strokeStyle = "#94A3B8";
    jctx.lineWidth = 1.4;
    jctx.beginPath();
    jctx.moveTo(zeroX, jpPad.t);
    jctx.lineTo(zeroX, jpPad.t + jh);
    jctx.stroke();

    const rowH = jh / bars.length;
    bars.forEach((b, idx) => {
      const cy = jpPad.t + idx * rowH + rowH * 0.5;
      const xEnd = valX(b.val);
      const xLeft = Math.min(zeroX, xEnd);
      const barW = Math.max(2, Math.abs(xEnd - zeroX));
      jctx.fillStyle = b.col;
      jctx.fillRect(xLeft, cy - 11, barW, 22);

      jctx.fillStyle = COLORS.slate;
      jctx.font = b.tag === "Live" ? "700 11px Inter, system-ui, sans-serif" : "500 11px Inter, system-ui, sans-serif";
      jctx.textAlign = "right";
      jctx.fillText(b.label, jpPad.l - 8, cy + 4);

      jctx.fillStyle = b.col;
      jctx.font = "700 11px ui-monospace, monospace";
      jctx.textAlign = b.val >= 0 ? "left" : "right";
      const tx = b.val >= 0 ? xEnd + 6 : xEnd - 6;
      const clampedTx = Math.max(jpPad.l + 4, Math.min(wJp - 6, tx));
      jctx.fillText(`${b.val >= 0 ? "+" : ""}${b.val.toFixed(2)}×`, clampedTx, cy + 4);
    });

    jctx.fillStyle = COLORS.muted;
    jctx.font = "10.5px Inter, system-ui, sans-serif";
    jctx.textAlign = "left";
    jctx.fillText("← Downhill Reversal (symlog)", jpPad.l + 4, hJp - 10);
    jctx.textAlign = "right";
    jctx.fillText("Exact Ascent (+1.00×) →", jpPad.l + jw - 4, hJp - 10);

    calloutEl.innerHTML = `
      <strong>Universal Pfaffian Contact Theorem (<code>W4_2a</code>):</strong>
      On <code>R = (${state.R.join(", ")})</code> at <code>ε = ${epsRat.toString()}</code>,
      <code>ω<sub>ε</sub> ∧ dω<sub>ε</sub> = −2·Pf(M<sub>ε</sub>) = ${res.frobenius.toString()}</code> identically everywhere on <code>Δ₃°</code>.
      ${res.level === "L0"
        ? "<strong>Certified Valid Scope:</strong> Zero curl (<code>dω = 0</code>) — scalar potential exists."
        : "<strong>No Scalar Potential / Integrating Factor Exists (Non-Integrable Contact Form):</strong> Drop <code>std</code> division (<code>normalize_std=False</code>, Dr. GRPO / Exact LOO) to restore exact <code>+1.00×</code> ascent at zero extra rollouts."}
    `;
  }

  // Wire presets
  container.querySelectorAll('[data-role="presets"] .pill-btn').forEach((btn) => {
    btn.addEventListener("click", () => {
      container.querySelectorAll('[data-role="presets"] .pill-btn').forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const p = PRESETS[btn.dataset.preset];
      state.R = [...p.R];
      state.eps = p.eps;
      epsSlider.value = String(p.eps);
      for (let i = 0; i < 4; i++) {
        container.querySelector(`[data-role="r-slider-${i}"]`).value = String(state.R[i]);
      }
      render();
    });
  });

  container.querySelectorAll('[data-role="est-toggle"] .seg-btn').forEach((btn) => {
    btn.addEventListener("click", () => {
      container.querySelectorAll('[data-role="est-toggle"] .seg-btn').forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.estimator = btn.dataset.val;
      render();
    });
  });

  epsSlider.addEventListener("input", () => { state.eps = parseFloat(epsSlider.value); render(); });
  container.querySelectorAll(".tick-btn").forEach((b) => {
    b.addEventListener("click", () => {
      state.eps = parseFloat(b.dataset.eps);
      epsSlider.value = String(state.eps);
      render();
    });
  });

  for (let i = 0; i < 4; i++) {
    container.querySelector(`[data-role="r-slider-${i}"]`).addEventListener("input", (e) => {
      state.R[i] = parseFloat(e.target.value);
      render();
    });
  }

  const bindMini = (role, key, valRole, fmt = (v) => v.toFixed(2)) => {
    const sl = container.querySelector(`[data-role="${role}"]`);
    const vl = container.querySelector(`[data-role="${valRole}"]`);
    sl.addEventListener("input", () => {
      state[key] = parseFloat(sl.value);
      vl.textContent = fmt(state[key]);
      render();
    });
  };
  bindMini("rsafe-slider", "rSafe", "rsafe-val");
  bindMini("rjack-slider", "rJackpot", "rjack-val", (v) => v.toFixed(1));
  bindMini("pjack-slider", "pJackpot", "pjack-val");
  bindMini("g-slider", "G", "g-val", (v) => String(Math.round(v)));

  container.querySelector('[data-action="export-png"]').addEventListener("click", () => {
    helpers.exportCanvasPng(pfCanvas, "formalrl_w2_contact_cliff.png");
  });
  container.querySelector('[data-action="copy-repro"]').addEventListener("click", () => {
    helpers.copyText(
      `python3 reproducers/02_graded_grpo_contact_form.py`,
      "Copied Reproducer 02 command (<0.5s exact check)."
    );
  });

  window.addEventListener("resize", render);
  render();
  return { render };
}
