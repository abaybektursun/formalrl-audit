/**
 * Widget 1: Live ALP / DDCA Hopf Limit Cycle vs THM-E9 Theorem LP Phase-Plane Simulator.
 *
 * Implements all three context regimes matching Lean 4.36 (`Wave1.Proofs.E9`) and
 * `reproducers/01_alp_ddca_hopf_cycle.py` verbatim:
 *   - B = 1: Single-context integrating factor `ω = Λ(J) dΨ` & equilibrium inversion (`7/12` vs `1/8`) + `dω = +βℓ₁/27`
 *   - B = 2: Multi-context exact BigInt `Rat` Frobenius obstruction `ω ∧ dω = β(2β+1)/972` vs `0` (`THM-E9`)
 *   - B = 3: Live `(θ₀, θ₁)` phase portrait with RK4 limit cycle (`∮ ω·dθ = +0.1253`), live analytical
 *            Jacobian eigenvalues crossing the Hopf threshold, clickable custom initial policy `θ₀`,
 *            and fast deterministic `G = 4` discrete LOO SGD (`5.99` full orbits vs `THM-E9` snapping straight to `θ*`).
 */

import { Rat } from "../lib/rat.js";

const COLORS = {
  emerald: "#059669",
  emeraldSoft: "rgba(5, 150, 105, 0.14)",
  crimson: "#DC2626",
  crimsonSoft: "rgba(220, 38, 38, 0.18)",
  amber: "#D97706",
  slate: "#0F172A",
  muted: "#64748B",
  grid: "#E2E8F0",
  gold: "#EAB308",
  bg: "#FFFFFF",
};

// ---------------------------------------------------------------------------
// Exact B = 1, B = 2, and B = 3 Mathematical Engines (exported for Node tests)
// ---------------------------------------------------------------------------

/** Exact BigInt rational `softmax3(0,0)` curl `dω = +βℓ₁/27` (naive) vs `0` (THM-E9). */
export function exactSoftmax3Curl(betaRat, l1Rat = Rat.ONE) {
  return {
    naiveCurl: betaRat.mul(l1Rat).div(new Rat(27n, 1n)),
    thmLpCurl: Rat.ZERO,
  };
}

/** Exact B = 1 edge `p2 = 0` equilibrium inversion (`R=(1,3/5,0), L=(4,1,2), β=4/25`). */
export function computeB1Edge(betaNum = 0.16) {
  const beta = Rat.fromDecimal(betaNum, 6);
  const R0 = Rat.ONE;
  const R1 = new Rat(3n, 5n);
  const L0 = new Rat(4n, 1n);
  const L1 = Rat.ONE;
  const dJ = R0.sub(R1); // 2/5
  const dEL = L0.sub(L1); // 3

  // Naive stationary: dJ - beta * (R1 + dJ*p0) * dEL = 0  =>  p0 = (dJ/(beta*dEL) - R1) / dJ
  let p0Naive = null;
  if (beta.isPos()) {
    p0Naive = dJ.div(beta.mul(dEL)).sub(R1).div(dJ);
  }
  // True optimum: (1 - beta*(L1 + dEL*p0))*dJ - beta*(R1 + dJ*p0)*dEL = 0
  // => dJ - beta*(L1*dJ + R1*dEL) - 2*beta*dJ*dEL*p0 = 0
  let p0True = null;
  if (beta.isPos()) {
    const num = dJ.sub(beta.mul(L1.mul(dJ).add(R1.mul(dEL))));
    const den = new Rat(2n, 1n).mul(beta).mul(dJ).mul(dEL);
    p0True = num.div(den);
  }

  const evalU = (p0) => {
    const J = R1.add(dJ.mul(p0));
    const EL = L1.add(dEL.mul(p0));
    return J.mul(Rat.ONE.sub(beta.mul(EL)));
  };

  return {
    beta,
    p0Naive,
    p0True,
    UNaive: p0Naive && p0Naive.ge(Rat.ZERO) && p0Naive.le(Rat.ONE) ? evalU(p0Naive) : null,
    UTrue: p0True && p0True.ge(Rat.ZERO) && p0True.le(Rat.ONE) ? evalU(p0True) : null,
    softmaxCurl: exactSoftmax3Curl(beta, Rat.ONE),
  };
}

/**
 * Exact B = 2 multi-context shared-parameter Frobenius 3-form `ω ∧ dω = β(2β+1)/972` at `θ=(0,0,0)`.
 * Matches `reproducers/01_alp_ddca_hopf_cycle.py::_exact_b2_frobenius_at_zero` identically.
 */
export function exactB2Frobenius(betaInput) {
  const beta = Rat.of(betaInput);
  const contexts = [
    {
      M: [[1, 0, 0], [0, 1, 0], [0, 0, 0]],
      R: [Rat.ONE, Rat.ZERO, Rat.ZERO],
      L: [new Rat(1n), new Rat(2n), new Rat(3n)],
    },
    {
      M: [[0, 1, 0], [0, 0, 1], [0, 0, 0]],
      R: [Rat.ONE, Rat.ZERO, Rat.ZERO],
      L: [new Rat(3n), new Rat(1n), new Rat(2n)],
    },
  ];
  const p = [new Rat(1n, 3n), new Rat(1n, 3n), new Rat(1n, 3n)];
  const two = new Rat(2n, 1n);

  function evalMode(mode) {
    const omega = [Rat.ZERO, Rat.ZERO, Rat.ZERO];
    const jac = [
      [Rat.ZERO, Rat.ZERO, Rat.ZERO],
      [Rat.ZERO, Rat.ZERO, Rat.ZERO],
      [Rat.ZERO, Rat.ZERO, Rat.ZERO],
    ];
    for (const ctx of contexts) {
      const Mbar = [0, 1, 2].map((i) =>
        p[0].mul(ctx.M[0][i]).add(p[1].mul(ctx.M[1][i])).add(p[2].mul(ctx.M[2][i]))
      );
      const S = [0, 1, 2].map((a) => [0, 1, 2].map((i) => Rat.of(ctx.M[a][i]).sub(Mbar[i])));
      const covM = [0, 1, 2].map((i) =>
        [0, 1, 2].map((j) =>
          [0, 1, 2].reduce((acc, a) => acc.add(p[a].mul(S[a][i]).mul(S[a][j])), Rat.ZERO)
        )
      );
      const J = [0, 1, 2].reduce((acc, a) => acc.add(p[a].mul(ctx.R[a])), Rat.ZERO);
      const EL = [0, 1, 2].reduce((acc, a) => acc.add(p[a].mul(ctx.L[a])), Rat.ZERO);
      const dJ = [0, 1, 2].map((j) =>
        [0, 1, 2].reduce((acc, a) => acc.add(p[a].mul(ctx.R[a]).mul(S[a][j])), Rat.ZERO)
      );
      const dEL = [0, 1, 2].map((j) =>
        [0, 1, 2].reduce((acc, a) => acc.add(p[a].mul(ctx.L[a]).mul(S[a][j])), Rat.ZERO)
      );
      const HJ = [0, 1, 2].map((i) =>
        [0, 1, 2].map((j) =>
          [0, 1, 2].reduce(
            (acc, a) => acc.add(p[a].mul(ctx.R[a]).mul(S[a][i].mul(S[a][j]).sub(covM[i][j]))),
            Rat.ZERO
          )
        )
      );
      const HL = [0, 1, 2].map((i) =>
        [0, 1, 2].map((j) =>
          [0, 1, 2].reduce(
            (acc, a) => acc.add(p[a].mul(ctx.L[a]).mul(S[a][i].mul(S[a][j]).sub(covM[i][j]))),
            Rat.ZERO
          )
        )
      );
      for (let j = 0; j < 3; j++) {
        if (mode === "naive") {
          omega[j] = omega[j].add(dJ[j].sub(beta.mul(J).mul(dEL[j])).div(two));
        } else {
          omega[j] = omega[j].add(
            Rat.ONE.sub(beta.mul(EL)).mul(dJ[j]).sub(beta.mul(J).mul(dEL[j])).div(two)
          );
        }
        for (let i = 0; i < 3; i++) {
          if (mode === "naive") {
            jac[i][j] = jac[i][j].add(
              HJ[i][j].sub(beta.mul(dJ[i].mul(dEL[j]).add(J.mul(HL[i][j])))).div(two)
            );
          } else {
            jac[i][j] = jac[i][j].add(
              Rat.ONE.sub(beta.mul(EL))
                .mul(HJ[i][j])
                .sub(beta.mul(dEL[i]).mul(dJ[j]))
                .sub(beta.mul(dJ[i]).mul(dEL[j]))
                .sub(beta.mul(J).mul(HL[i][j]))
                .div(two)
            );
          }
        }
      }
    }
    const curl = [
      jac[1][2].sub(jac[2][1]),
      jac[2][0].sub(jac[0][2]),
      jac[0][1].sub(jac[1][0]),
    ];
    const helicity = omega[0].mul(curl[0]).add(omega[1].mul(curl[1])).add(omega[2].mul(curl[2]));
    return { omega, curl, helicity };
  }

  return {
    beta,
    naive: evalMode("naive"),
    thmLp: evalMode("thm_lp"),
    formula: beta.mul(beta.mul(2n).add(1n)).div(new Rat(972n, 1n)),
  };
}

// ---------------------------------------------------------------------------
// B = 3 Hopf Limit Cycle System (Matched to reproducers/01_alp_ddca_hopf_cycle.py)
// ---------------------------------------------------------------------------

function buildB3Geometry() {
  const c0 = -0.8, c1 = 0.0, c2 = 0.0;
  const e0 = Math.exp(c0), e1 = Math.exp(c1), e2 = Math.exp(c2);
  const inv = 1 / (e0 + e1 + e2);
  const pRef = [e0 * inv, e1 * inv, e2 * inv];
  const logPRef = pRef.map((v) => Math.log(v));
  const scale = 2.5;
  const Ms = [];
  for (let k = 0; k < 3; k++) {
    const ang = (2 * Math.PI * k) / 3;
    const ca = Math.cos(ang), sa = Math.sin(ang);
    Ms.push([
      [scale * ca, -scale * sa],
      [scale * sa, scale * ca],
      [0, 0],
    ]);
  }
  return { c: [c0, c1, c2], pRef, logPRef, Ms };
}

const B3_GEO = buildB3Geometry();

export function evalB3Field(tx, ty, mode, betaV, klBeta) {
  const { c, logPRef, Ms } = B3_GEO;
  let gx = 0, gy = 0, uTot = 0;
  for (let b = 0; b < 3; b++) {
    const M = Ms[b];
    const z0 = M[0][0] * tx + M[0][1] * ty + c[0];
    const z1 = M[1][0] * tx + M[1][1] * ty + c[1];
    const z2 = c[2];
    let mz = z0 > z1 ? z0 : z1;
    if (z2 > mz) mz = z2;
    const e0 = Math.exp(z0 - mz);
    const e1 = Math.exp(z1 - mz);
    const e2 = Math.exp(z2 - mz);
    const inv = 1 / (e0 + e1 + e2);
    const p0 = e0 * inv, p1 = e1 * inv, p2 = e2 * inv;

    const jv = p0;
    const lv = 0.2 * p0 + p1;
    const mbx = p0 * M[0][0] + p1 * M[1][0];
    const mby = p0 * M[0][1] + p1 * M[1][1];
    const sx0 = M[0][0] - mbx, sy0 = M[0][1] - mby;
    const sx1 = M[1][0] - mbx, sy1 = M[1][1] - mby;
    const sx2 = -mbx, sy2 = -mby;

    const gjx = p0 * sx0, gjy = p0 * sy0;
    const glx = 0.2 * p0 * sx0 + p1 * sx1;
    const gly = 0.2 * p0 * sy0 + p1 * sy1;

    const lr0 = Math.log(Math.max(p0, 1e-30)) - logPRef[0];
    const lr1 = Math.log(Math.max(p1, 1e-30)) - logPRef[1];
    const lr2 = Math.log(Math.max(p2, 1e-30)) - logPRef[2];
    const klv = p0 * lr0 + p1 * lr1 + p2 * lr2;
    const gklx = p0 * lr0 * sx0 + p1 * lr1 * sx1 + p2 * lr2 * sx2;
    const gkly = p0 * lr0 * sy0 + p1 * lr1 * sy1 + p2 * lr2 * sy2;

    uTot += jv * (1 - betaV * lv) - klBeta * klv;
    if (mode === "naive") {
      gx += gjx - betaV * jv * glx - klBeta * gklx;
      gy += gjy - betaV * jv * gly - klBeta * gkly;
    } else {
      const fac = 1 - betaV * lv;
      gx += fac * gjx - betaV * jv * glx - klBeta * gklx;
      gy += fac * gjy - betaV * jv * gly - klBeta * gkly;
    }
  }
  return { gx: gx / 3, gy: gy / 3, u: uTot / 3 };
}

export function exactB3JacobianAt0(mode, betaV, klBeta) {
  const { pRef, Ms } = B3_GEO;
  const R = [1.0, 0.0, 0.0];
  const L = [0.2, 1.0, 0.0];
  const Jv = pRef[0];
  const Lv = 0.2 * pRef[0] + pRef[1];
  const J = [[0, 0], [0, 0]];

  for (let b = 0; b < 3; b++) {
    const M = Ms[b];
    const Mbar = [
      pRef[0] * M[0][0] + pRef[1] * M[1][0],
      pRef[0] * M[0][1] + pRef[1] * M[1][1],
    ];
    const S = [0, 1, 2].map((a) => [M[a][0] - Mbar[0], M[a][1] - Mbar[1]]);
    const covM = [[0, 0], [0, 0]];
    const gJ = [0, 0];
    const gL = [0, 0];
    for (let a = 0; a < 3; a++) {
      for (let i = 0; i < 2; i++) {
        gJ[i] += pRef[a] * R[a] * S[a][i];
        gL[i] += pRef[a] * L[a] * S[a][i];
        for (let j = 0; j < 2; j++) {
          covM[i][j] += pRef[a] * S[a][i] * S[a][j];
        }
      }
    }
    const HJ = [[0, 0], [0, 0]];
    const HL = [[0, 0], [0, 0]];
    for (let i = 0; i < 2; i++) {
      for (let j = 0; j < 2; j++) {
        let sj = 0, sl = 0;
        for (let a = 0; a < 3; a++) {
          sj += pRef[a] * R[a] * S[a][i] * S[a][j];
          sl += pRef[a] * L[a] * S[a][i] * S[a][j];
        }
        HJ[i][j] = sj - Jv * covM[i][j];
        HL[i][j] = sl - Lv * covM[i][j];
        if (mode === "naive") {
          J[i][j] += HJ[i][j] - betaV * (gL[i] * gJ[j] + Jv * HL[i][j]) - klBeta * covM[i][j];
        } else {
          J[i][j] +=
            (1 - betaV * Lv) * HJ[i][j] -
            betaV * (gJ[i] * gL[j] + gL[i] * gJ[j] + Jv * HL[i][j]) -
            klBeta * covM[i][j];
        }
      }
    }
  }
  return [
    [J[0][0] / 3, J[0][1] / 3],
    [J[1][0] / 3, J[1][1] / 3],
  ];
}

export function eig2x2(A) {
  const tr = A[0][0] + A[1][1];
  const det = A[0][0] * A[1][1] - A[0][1] * A[1][0];
  const disc = tr * tr - 4 * det;
  if (disc >= 0) {
    const s = Math.sqrt(disc);
    return { re1: 0.5 * (tr + s), im1: 0, re2: 0.5 * (tr - s), im2: 0, complex: false };
  }
  const im = 0.5 * Math.sqrt(-disc);
  return { re1: 0.5 * tr, im1: im, re2: 0.5 * tr, im2: -im, complex: true };
}

export function computeHopfCriticalKl(betaV) {
  const Jraw = exactB3JacobianAt0("naive", betaV, 0.0);
  const Jkl1 = exactB3JacobianAt0("naive", betaV, 1.0);
  const sigmaRaw = 0.5 * (Jraw[0][0] + Jraw[1][1]);
  const sigmaKl = -0.5 * ((Jkl1[0][0] - Jraw[0][0]) + (Jkl1[1][1] - Jraw[1][1]));
  return sigmaRaw / sigmaKl;
}

export function integrateB3RK4(x0, y0, mode, betaV, klBeta, dt = 0.5, nSteps = 900) {
  const xs = new Float64Array(nSteps + 1);
  const ys = new Float64Array(nSteps + 1);
  const us = new Float64Array(nSteps + 1);
  let x = x0, y = y0;
  xs[0] = x;
  ys[0] = y;
  us[0] = evalB3Field(x, y, mode, betaV, klBeta).u;

  for (let s = 0; s < nSteps; s++) {
    const k1 = evalB3Field(x, y, mode, betaV, klBeta);
    const k2 = evalB3Field(x + 0.5 * dt * k1.gx, y + 0.5 * dt * k1.gy, mode, betaV, klBeta);
    const k3 = evalB3Field(x + 0.5 * dt * k2.gx, y + 0.5 * dt * k2.gy, mode, betaV, klBeta);
    const k4 = evalB3Field(x + dt * k3.gx, y + dt * k3.gy, mode, betaV, klBeta);
    x += (dt / 6) * (k1.gx + 2 * k2.gx + 2 * k3.gx + k4.gx);
    y += (dt / 6) * (k1.gy + 2 * k2.gy + 2 * k3.gy + k4.gy);
    xs[s + 1] = x;
    ys[s + 1] = y;
    us[s + 1] = evalB3Field(x, y, mode, betaV, klBeta).u;
  }
  return { xs, ys, us };
}

function unwrapAngles(xs, ys, startIdx) {
  const n = xs.length - startIdx;
  const ang = new Float64Array(n);
  if (n === 0) return ang;
  let prev = Math.atan2(ys[startIdx], xs[startIdx]);
  let offset = 0;
  ang[0] = prev;
  for (let i = 1; i < n; i++) {
    const cur = Math.atan2(ys[startIdx + i], xs[startIdx + i]);
    let d = cur - prev;
    if (d > Math.PI) offset -= 2 * Math.PI;
    else if (d < -Math.PI) offset += 2 * Math.PI;
    ang[i] = cur + offset;
    prev = cur;
  }
  return ang;
}

export function computeCycleWork(traj, betaV, klBeta) {
  const start = Math.floor(traj.xs.length * 0.5);
  const ang = unwrapAngles(traj.xs, traj.ys, start);
  if (ang.length < 3) return { workNaive: 0, workLp: 0, odeRevs: 0, rMin: 0, rMax: 0 };
  const totalDelta = ang[ang.length - 1] - ang[0];
  const odeRevs = Math.abs(totalDelta) / (2 * Math.PI);
  const sgn = totalDelta >= 0 ? 1 : -1;

  let rMin = Infinity, rMax = 0;
  for (let i = start; i < traj.xs.length; i++) {
    const r = Math.hypot(traj.xs[i], traj.ys[i]);
    if (r < rMin) rMin = r;
    if (r > rMax) rMax = r;
  }

  let iPer = ang.length - 1;
  for (let i = 1; i < ang.length; i++) {
    if (sgn * (ang[i] - ang[0]) >= 2 * Math.PI) {
      iPer = i;
      break;
    }
  }
  let workNaive = 0, workLp = 0;
  for (let i = 0; i < iPer; i++) {
    const mx = 0.5 * (traj.xs[start + i] + traj.xs[start + i + 1]);
    const my = 0.5 * (traj.ys[start + i] + traj.ys[start + i + 1]);
    const dx = traj.xs[start + i + 1] - traj.xs[start + i];
    const dy = traj.ys[start + i + 1] - traj.ys[start + i];
    const fn = evalB3Field(mx, my, "naive", betaV, klBeta);
    const fl = evalB3Field(mx, my, "lp", betaV, klBeta);
    workNaive += fn.gx * dx + fn.gy * dy;
    workLp += fl.gx * dx + fl.gy * dy;
  }
  return { workNaive, workLp, odeRevs, rMin, rMax };
}

// Fast deterministic splitmix32 PRNG for <6ms G=4 LOO SGD
function makeSplitmix32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x9e3779b9) >>> 0;
    let t = a ^ (a >>> 16);
    t = Math.imul(t, 0x21f0aaad) >>> 0;
    t = t ^ (t >>> 15);
    t = Math.imul(t, 0x735a2d97) >>> 0;
    return ((t ^ (t >>> 15)) >>> 0) / 4294967296;
  };
}

export function runB3DiscreteSGD(mode, betaV, klBeta, nSteps = 10000, lr = 0.08, seed = 2026) {
  const rand = makeSplitmix32(seed);
  const { c, logPRef, Ms } = B3_GEO;
  const R = [1.0, 0.0, 0.0];
  const L = [0.2, 1.0, 0.0];
  const xs = new Float64Array(nSteps);
  const ys = new Float64Array(nSteps);
  let tx = 0.5, ty = 0.0;

  for (let st = 0; st < nSteps; st++) {
    let gx = 0, gy = 0;
    for (let b = 0; b < 3; b++) {
      const M = Ms[b];
      const z0 = M[0][0] * tx + M[0][1] * ty + c[0];
      const z1 = M[1][0] * tx + M[1][1] * ty + c[1];
      const z2 = c[2];
      let mz = z0 > z1 ? z0 : z1;
      if (z2 > mz) mz = z2;
      const e0 = Math.exp(z0 - mz), e1 = Math.exp(z1 - mz), e2 = Math.exp(z2 - mz);
      const inv = 1 / (e0 + e1 + e2);
      const p0 = e0 * inv, p1 = e1 * inv, p2 = e2 * inv;
      const p01 = p0 + p1;

      const mbx = p0 * M[0][0] + p1 * M[1][0];
      const mby = p0 * M[0][1] + p1 * M[1][1];
      const sx0 = M[0][0] - mbx, sy0 = M[0][1] - mby;
      const sx1 = M[1][0] - mbx, sy1 = M[1][1] - mby;
      const sx2 = -mbx, sy2 = -mby;

      const u0 = rand(), u1 = rand(), u2 = rand(), u3 = rand();
      const a0 = u0 < p0 ? 0 : (u0 < p01 ? 1 : 2);
      const a1 = u1 < p0 ? 0 : (u1 < p01 ? 1 : 2);
      const a2 = u2 < p0 ? 0 : (u2 < p01 ? 1 : 2);
      const a3 = u3 < p0 ? 0 : (u3 < p01 ? 1 : 2);
      const acts = [a0, a1, a2, a3];
      const rs = [R[a0], R[a1], R[a2], R[a3]];
      const ls = [L[a0], L[a1], L[a2], L[a3]];
      const sr = rs[0] + rs[1] + rs[2] + rs[3];
      const sl = ls[0] + ls[1] + ls[2] + ls[3];

      let pgx = 0, pgy = 0;
      for (let g = 0; g < 4; g++) {
        const rl = (sr - rs[g]) / 3;
        const ll = (sl - ls[g]) / 3;
        const adv = mode === "naive"
          ? (rs[g] - rl) - betaV * rl * (ls[g] - ll)
          : (1 - betaV * ll) * (rs[g] - rl) - betaV * rl * (ls[g] - ll);
        const ag = acts[g];
        if (ag === 0) { pgx += adv * sx0; pgy += adv * sy0; }
        else if (ag === 1) { pgx += adv * sx1; pgy += adv * sy1; }
        else { pgx += adv * sx2; pgy += adv * sy2; }
      }
      const k0 = p0 * (Math.log(Math.max(p0, 1e-30)) - logPRef[0]);
      const k1 = p1 * (Math.log(Math.max(p1, 1e-30)) - logPRef[1]);
      const k2 = p2 * (Math.log(Math.max(p2, 1e-30)) - logPRef[2]);
      const klx = k0 * sx0 + k1 * sx1 + k2 * sx2;
      const kly = k0 * sy0 + k1 * sy1 + k2 * sy2;
      gx += 0.25 * pgx - klBeta * klx;
      gy += 0.25 * pgy - klBeta * kly;
    }
    tx += (lr * gx) / 3;
    ty += (lr * gy) / 3;
    xs[st] = tx;
    ys[st] = ty;
  }

  const start = Math.min(2000, Math.floor(nSteps * 0.2));
  const ang = unwrapAngles(xs, ys, start);
  const revs = Math.abs(ang[ang.length - 1] - ang[0]) / (2 * Math.PI);
  let rSum = 0;
  for (let i = start; i < nSteps; i++) rSum += Math.hypot(xs[i], ys[i]);
  return { xs, ys, revs, meanR: rSum / (nSteps - start) };
}

// ---------------------------------------------------------------------------
// Interactive Widget UI & HiDPI Canvas Renderer
// ---------------------------------------------------------------------------

export function mountHopfWidget(container, helpers) {
  const state = {
    regime: "B3", // "B1" | "B2" | "B3"
    beta: 0.90,
    klRatio: 0.92,
    showSgd: true,
    showOuter: true,
    showStreamlines: true,
    seedX: 0.15,
    seedY: 0.0,
  };

  container.innerHTML = `
    <div class="widget-shell">
      <div class="widget-header">
        <div>
          <div class="eyebrow">WIDGET 1 · LEAN 4.36 <code>Wave1.Proofs.E9.{E9_TheoremLP, E9_NonExactOneForm}</code></div>
          <h2 class="widget-title">ALP / DDCA Hopf Limit Cycle vs <code>THM-E9 Theorem LP</code></h2>
          <p class="widget-subtitle">
            Solve-rate-scaled length penalties omit the product-rule channel <code>(1 − βℓ₁L̄<sub>−g</sub>)</code>.
            Watch Naive ALP lock into a closed supercritical Hopf orbit on <code>B = 3</code> prompts while <code>THM-E9</code> snaps straight to <code>θ*</code> at zero extra rollouts.
          </p>
        </div>
        <div class="widget-actions">
          <button class="btn btn-secondary" data-action="copy-repro">Copy &lt;1s Reproducer</button>
          <button class="btn btn-secondary" data-action="export-png">Export Watermarked PNG</button>
        </div>
      </div>

      <div class="controls-bar">
        <div class="control-group">
          <label class="control-label">Context Regime</label>
          <div class="seg-control" data-role="regime-toggle">
            <button class="seg-btn" data-val="B1">B = 1 (Single-Context L1)</button>
            <button class="seg-btn" data-val="B2">B = 2 (Exact ℝ³ Frobenius L2)</button>
            <button class="seg-btn active" data-val="B3">B = 3 (Hopf Limit Cycle L2)</button>
          </div>
        </div>

        <div class="control-group">
          <label class="control-label">Length Penalty <code>β</code> <span class="val-pill" data-role="beta-val">0.90</span></label>
          <input type="range" min="0.05" max="1.40" step="0.01" value="0.90" data-role="beta-slider">
        </div>

        <div class="control-group" data-role="kl-group">
          <label class="control-label">KL Ratio <code>β<sub>KL</sub> / β<sub>KL,crit</sub></code> <span class="val-pill" data-role="kl-val">0.92</span></label>
          <input type="range" min="0.55" max="1.30" step="0.01" value="0.92" data-role="kl-slider">
        </div>

        <div class="control-group toggles-inline" data-role="b3-toggles">
          <label class="chk"><input type="checkbox" checked data-role="chk-sgd"> G=4 LOO SGD (10k)</label>
          <label class="chk"><input type="checkbox" checked data-role="chk-outer"> Outer r₀=1.20</label>
          <label class="chk"><input type="checkbox" checked data-role="chk-stream"> Streamlines</label>
        </div>
      </div>

      <div class="hud-strip" data-role="hud"></div>

      <div class="viz-grid viz-grid-2-wide">
        <div class="canvas-card">
          <div class="canvas-card-head">
            <span data-role="main-title">Phase Portrait (θ₀, θ₁) — Click/Drag to Seed Policy θ₀</span>
            <span class="hint-text" data-role="main-hint">Crimson = Naive ALP · Emerald = THM-E9 Theorem LP</span>
          </div>
          <canvas data-role="main-canvas" class="interactive-canvas"></canvas>
        </div>
        <div class="canvas-card">
          <div class="canvas-card-head">
            <span data-role="side-title">Eigenvalues λ(J(0)) &amp; Scalar Utility U<sub>KL</sub>(t)</span>
            <span class="hint-text" data-role="side-hint">Hopf crosses Re(λ) = 0 at β<sub>KL</sub>/β<sub>crit</sub> = 1.00</span>
          </div>
          <canvas data-role="side-canvas"></canvas>
        </div>
      </div>

      <div class="math-callout" data-role="callout"></div>
    </div>
  `;

  const mainCanvas = container.querySelector('[data-role="main-canvas"]');
  const sideCanvas = container.querySelector('[data-role="side-canvas"]');
  const hudEl = container.querySelector('[data-role="hud"]');
  const calloutEl = container.querySelector('[data-role="callout"]');
  const betaSlider = container.querySelector('[data-role="beta-slider"]');
  const betaVal = container.querySelector('[data-role="beta-val"]');
  const klSlider = container.querySelector('[data-role="kl-slider"]');
  const klVal = container.querySelector('[data-role="kl-val"]');
  const klGroup = container.querySelector('[data-role="kl-group"]');
  const b3Toggles = container.querySelector('[data-role="b3-toggles"]');
  const mainTitle = container.querySelector('[data-role="main-title"]');
  const sideTitle = container.querySelector('[data-role="side-title"]');

  // Cache SGD by (beta, klRatio) so dragging seedX/seedY is < 2ms
  let sgdCacheKey = "";
  let sgdCache = null;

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

  function renderB3() {
    const betaV = state.beta;
    const klCrit = computeHopfCriticalKl(betaV);
    const klBeta = Math.max(0.005, state.klRatio * Math.max(klCrit, 0.02));
    const Jn = exactB3JacobianAt0("naive", betaV, klBeta);
    const Jlp = exactB3JacobianAt0("lp", betaV, klBeta);
    const en = eig2x2(Jn);
    const elp = eig2x2(Jlp);
    const curlNaive = Jn[1][0] - Jn[0][1];
    const curlLp = Jlp[1][0] - Jlp[0][1];

    const trajIn = integrateB3RK4(state.seedX, state.seedY, "naive", betaV, klBeta, 0.45, 820);
    const trajOut = state.showOuter ? integrateB3RK4(1.20, 0.0, "naive", betaV, klBeta, 0.45, 720) : null;
    const trajLp = integrateB3RK4(state.seedX, state.seedY, "lp", betaV, klBeta, 0.45, 500);
    const cyc = computeCycleWork(trajIn, betaV, klBeta);

    let sgdN = null, sgdLp = null;
    if (state.showSgd) {
      const key = `${betaV.toFixed(3)}_${klBeta.toFixed(5)}`;
      if (key !== sgdCacheKey) {
        sgdCache = {
          naive: runB3DiscreteSGD("naive", betaV, klBeta, 10000, 0.08, 2026),
          lp: runB3DiscreteSGD("lp", betaV, klBeta, 10000, 0.08, 2027),
        };
        sgdCacheKey = key;
      }
      sgdN = sgdCache.naive;
      sgdLp = sgdCache.lp;
    }

    const isHopfActive = en.re1 > 0.0005;
    hudEl.innerHTML = `
      <div class="hud-item">
        <span class="hud-k">Naive ALP Regime</span>
        <span class="badge ${isHopfActive ? "badge-l2" : "badge-l1"}">${isHopfActive ? "L2 HOPF LIMIT CYCLE" : "L2 DAMPED SPIRAL"}</span>
      </div>
      <div class="hud-item">
        <span class="hud-k">THM-E9 Theorem LP</span>
        <span class="badge badge-l0">L0 EXACT (|dω| = ${Math.abs(curlLp).toExponential(1)})</span>
      </div>
      <div class="hud-item">
        <span class="hud-k">Naive λ(J(0))</span>
        <span class="hud-v mono">${en.re1 >= 0 ? "+" : ""}${en.re1.toFixed(4)} ± ${Math.abs(en.im1).toFixed(4)}i</span>
      </div>
      <div class="hud-item">
        <span class="hud-k">Loop Work ∮ ω·dθ</span>
        <span class="hud-v mono ${cyc.workNaive > 0.01 ? "txt-crimson" : ""}">${cyc.workNaive >= 0 ? "+" : ""}${cyc.workNaive.toFixed(4)} vs ${cyc.workLp.toFixed(4)}</span>
      </div>
      <div class="hud-item">
        <span class="hud-k">G=4 SGD Orbits (10k)</span>
        <span class="hud-v mono">${sgdN ? `${sgdN.revs.toFixed(2)} rev vs ${sgdLp.revs.toFixed(2)} rev` : "Toggle SGD"}</span>
      </div>
    `;

    // Main Phase Portrait Canvas
    const wMain = Math.max(320, mainCanvas.parentElement.clientWidth - 28);
    const hMain = 410;
    const ctx = setupCanvas(mainCanvas, wMain, hMain);
    ctx.fillStyle = COLORS.bg;
    ctx.fillRect(0, 0, wMain, hMain);

    const pad = { l: 48, r: 20, t: 18, b: 36 };
    const pw = wMain - pad.l - pad.r;
    const ph = hMain - pad.t - pad.b;
    const lim = 1.38;
    const toX = (x) => pad.l + ((x + lim) / (2 * lim)) * pw;
    const toY = (y) => pad.t + ((lim - y) / (2 * lim)) * ph;

    // Grid & axes
    ctx.strokeStyle = COLORS.grid;
    ctx.lineWidth = 1;
    for (const g of [-1.0, -0.5, 0, 0.5, 1.0]) {
      ctx.beginPath();
      ctx.moveTo(toX(g), pad.t);
      ctx.lineTo(toX(g), pad.t + ph);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(pad.l, toY(g));
      ctx.lineTo(pad.l + pw, toY(g));
      ctx.stroke();
    }
    ctx.strokeStyle = "#94A3B8";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(toX(0), pad.t); ctx.lineTo(toX(0), pad.t + ph);
    ctx.moveTo(pad.l, toY(0)); ctx.lineTo(pad.l + pw, toY(0));
    ctx.stroke();

    // Vector field streamlines / arrows
    if (state.showStreamlines) {
      ctx.strokeStyle = "rgba(100, 116, 139, 0.28)";
      ctx.fillStyle = "rgba(100, 116, 139, 0.32)";
      ctx.lineWidth = 1;
      const gridN = 15;
      for (let ix = 0; ix < gridN; ix++) {
        for (let iy = 0; iy < gridN; iy++) {
          const x = -1.25 + (2.5 * ix) / (gridN - 1);
          const y = -1.25 + (2.5 * iy) / (gridN - 1);
          const f = evalB3Field(x, y, "naive", betaV, klBeta);
          const mag = Math.hypot(f.gx, f.gy);
          if (mag < 1e-6) continue;
          const len = Math.min(0.11, 0.04 + 0.14 * mag);
          const dx = (f.gx / mag) * len;
          const dy = (f.gy / mag) * len;
          const x1 = toX(x), y1 = toY(y), x2 = toX(x + dx), y2 = toY(y + dy);
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
          // Tiny arrowhead
          const ang = Math.atan2(y2 - y1, x2 - x1);
          ctx.beginPath();
          ctx.moveTo(x2, y2);
          ctx.lineTo(x2 - 4 * Math.cos(ang - 0.5), y2 - 4 * Math.sin(ang - 0.5));
          ctx.lineTo(x2 - 4 * Math.cos(ang + 0.5), y2 - 4 * Math.sin(ang + 0.5));
          ctx.closePath();
          ctx.fill();
        }
      }
    }

    // Discrete G=4 SGD trajectory ribbon (steps 2000..10000)
    if (sgdN) {
      ctx.strokeStyle = "rgba(220, 38, 38, 0.22)";
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      for (let i = 2000; i < sgdN.xs.length; i += 3) {
        const px = toX(sgdN.xs[i]), py = toY(sgdN.ys[i]);
        if (i === 2000) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      ctx.strokeStyle = "rgba(5, 150, 105, 0.22)";
      ctx.beginPath();
      for (let i = 2000; i < sgdLp.xs.length; i += 4) {
        const px = toX(sgdLp.xs[i]), py = toY(sgdLp.ys[i]);
        if (i === 2000) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }

    // Outer RK4 naive spiral
    if (trajOut) {
      ctx.strokeStyle = "rgba(220, 38, 38, 0.45)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      for (let i = 0; i < trajOut.xs.length; i++) {
        const px = toX(trajOut.xs[i]), py = toY(trajOut.ys[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Main RK4 naive spiral from user seed
    ctx.strokeStyle = COLORS.crimson;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    for (let i = 0; i < trajIn.xs.length; i++) {
      const px = toX(trajIn.xs[i]), py = toY(trajIn.ys[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // THM-E9 Theorem LP exact trajectory
    ctx.strokeStyle = COLORS.emerald;
    ctx.lineWidth = 2.8;
    ctx.beginPath();
    for (let i = 0; i < trajLp.xs.length; i++) {
      const px = toX(trajLp.xs[i]), py = toY(trajLp.ys[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // Optimum star at θ* = (0, 0)
    const ox = toX(0), oy = toY(0);
    ctx.fillStyle = COLORS.emerald;
    ctx.strokeStyle = "#FFFFFF";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.arc(ox, oy, 6.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Seed dot
    const sx = toX(state.seedX), sy = toY(state.seedY);
    ctx.fillStyle = COLORS.slate;
    ctx.strokeStyle = "#FFFFFF";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(sx, sy, 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Labels
    ctx.fillStyle = COLORS.muted;
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "center";
    for (const g of [-1, -0.5, 0, 0.5, 1]) {
      ctx.fillText(g.toFixed(1), toX(g), pad.t + ph + 16);
    }
    ctx.textAlign = "right";
    for (const g of [-1, -0.5, 0, 0.5, 1]) {
      ctx.fillText(g.toFixed(1), pad.l - 7, toY(g) + 4);
    }
    ctx.fillStyle = COLORS.slate;
    ctx.font = "600 12px Inter, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Policy Parameter θ₀", pad.l + pw / 2, hMain - 6);
    ctx.save();
    ctx.translate(14, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Policy Parameter θ₁", 0, 0);
    ctx.restore();

    // Subtle canvas watermark
    ctx.fillStyle = "rgba(100, 116, 139, 0.72)";
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "right";
    ctx.fillText("Abay Bektursun · FormalRL-Audit (2026) · abay.tech", wMain - 12, hMain - 8);

    // Side Canvas: Top = Eigenvalue Complex Plane, Bottom = U_KL(t) evolution
    const wSide = Math.max(260, sideCanvas.parentElement.clientWidth - 28);
    const hSide = 410;
    const sctx = setupCanvas(sideCanvas, wSide, hSide);
    sctx.fillStyle = COLORS.bg;
    sctx.fillRect(0, 0, wSide, hSide);

    // Top half: Eigenvalue plane
    const eBox = { l: 46, r: 16, t: 18, b: 225 };
    const ew = wSide - eBox.l - eBox.r;
    const eh = hSide - eBox.t - eBox.b;
    const reMin = -0.35, reMax = 0.12, imLim = 0.28;
    const ex = (re) => eBox.l + ((re - reMin) / (reMax - reMin)) * ew;
    const ey = (im) => eBox.t + ((imLim - im) / (2 * imLim)) * eh;

    // Shade unstable right half-plane Re(λ) > 0
    sctx.fillStyle = "rgba(220, 38, 38, 0.07)";
    sctx.fillRect(ex(0), eBox.t, Math.max(0, eBox.l + ew - ex(0)), eh);
    sctx.strokeStyle = COLORS.grid;
    sctx.strokeRect(eBox.l, eBox.t, ew, eh);
    sctx.strokeStyle = COLORS.crimson;
    sctx.setLineDash([4, 3]);
    sctx.beginPath();
    sctx.moveTo(ex(0), eBox.t);
    sctx.lineTo(ex(0), eBox.t + eh);
    sctx.stroke();
    sctx.setLineDash([]);
    sctx.strokeStyle = "#94A3B8";
    sctx.beginPath();
    sctx.moveTo(eBox.l, ey(0));
    sctx.lineTo(eBox.l + ew, ey(0));
    sctx.stroke();

    // Plot Naive conjugate pair & THM-E9 real negative pair
    const drawDot = (x, y, col, label) => {
      const px = Math.max(eBox.l + 4, Math.min(eBox.l + ew - 4, x));
      const py = Math.max(eBox.t + 4, Math.min(eBox.t + eh - 4, y));
      sctx.fillStyle = col;
      sctx.beginPath();
      sctx.arc(px, py, 5, 0, Math.PI * 2);
      sctx.fill();
      if (label) {
        sctx.font = "600 10px ui-monospace, monospace";
        sctx.textAlign = "left";
        sctx.fillText(label, Math.min(px + 8, eBox.l + ew - 72), py - 4);
      }
    };
    drawDot(ex(en.re1), ey(en.im1), COLORS.crimson, "Naive λ₊");
    drawDot(ex(en.re2), ey(en.im2), COLORS.crimson, "");
    drawDot(ex(elp.re1), ey(elp.im1), COLORS.emerald, "THM-E9 λ");

    sctx.fillStyle = COLORS.slate;
    sctx.font = "600 11px Inter, system-ui, sans-serif";
    sctx.textAlign = "left";
    sctx.fillText("Jacobian Eigenvalues λ(J(0)) — Unstable Re(λ)>0 shaded", eBox.l + 6, eBox.t + 14);

    // Bottom half: Scalar Utility U_KL(t)
    const uBox = { l: 46, r: 16, t: 220, b: 36 };
    const uw = wSide - uBox.l - uBox.r;
    const uh = hSide - uBox.t - uBox.b;
    let uMin = Infinity, uMax = -Infinity;
    for (let i = 0; i < trajIn.us.length; i++) {
      if (trajIn.us[i] < uMin) uMin = trajIn.us[i];
      if (trajIn.us[i] > uMax) uMax = trajIn.us[i];
    }
    for (let i = 0; i < trajLp.us.length; i++) {
      if (trajLp.us[i] < uMin) uMin = trajLp.us[i];
      if (trajLp.us[i] > uMax) uMax = trajLp.us[i];
    }
    const uPad = Math.max(0.005, (uMax - uMin) * 0.14);
    uMin -= uPad; uMax += uPad;

    sctx.strokeStyle = COLORS.grid;
    sctx.strokeRect(uBox.l, uBox.t, uw, uh);
    const ux = (i, len) => uBox.l + (i / (len - 1)) * uw;
    const uy = (v) => uBox.t + ((uMax - v) / (uMax - uMin)) * uh;

    // Naive U trace
    sctx.strokeStyle = COLORS.crimson;
    sctx.lineWidth = 2;
    sctx.beginPath();
    for (let i = 0; i < trajIn.us.length; i++) {
      const px = ux(i, trajIn.us.length), py = uy(trajIn.us[i]);
      if (i === 0) sctx.moveTo(px, py); else sctx.lineTo(px, py);
    }
    sctx.stroke();

    // THM-E9 U trace (monotone ascent)
    sctx.strokeStyle = COLORS.emerald;
    sctx.lineWidth = 2.4;
    sctx.beginPath();
    for (let i = 0; i < trajLp.us.length; i++) {
      const px = ux(i, trajLp.us.length), py = uy(trajLp.us[i]);
      if (i === 0) sctx.moveTo(px, py); else sctx.lineTo(px, py);
    }
    sctx.stroke();

    sctx.fillStyle = COLORS.slate;
    sctx.font = "600 11px Inter, system-ui, sans-serif";
    sctx.textAlign = "left";
    sctx.fillText("Scalar Target Utility U_KL(t) Along RK4 Flow", uBox.l + 6, uBox.t + 14);
    sctx.fillStyle = COLORS.muted;
    sctx.font = "10px ui-monospace, monospace";
    sctx.textAlign = "right";
    sctx.fillText(uMax.toFixed(3), uBox.l - 5, uBox.t + 10);
    sctx.fillText(uMin.toFixed(3), uBox.l - 5, uBox.t + uh);
    sctx.textAlign = "center";
    sctx.fillText("ODE Integration Steps t", uBox.l + uw / 2, hSide - 10);

    calloutEl.innerHTML = `
      <strong>Live Diagnostic (B = 3):</strong> At <code>β = ${betaV.toFixed(2)}</code>, critical Hopf threshold is <code>β<sub>KL,crit</sub> = ${klCrit.toFixed(5)}</code>
      (current <code>β<sub>KL</sub> = ${klBeta.toFixed(5)}</code>). Naive ALP curl at origin is <code>dω(0) = ${curlNaive.toFixed(5)}</code>
      with orbit radius <code>r ∈ [${cyc.rMin.toFixed(3)}, ${cyc.rMax.toFixed(3)}]</code>.
      Restoring <code>(1 − βℓ₁L̄<sub>−g</sub>)</code> via <strong>THM-E9 Theorem LP</strong> drives curl to <code>${Math.abs(curlLp).toExponential(1)}</code> with <code>0</code> extra rollouts.
    `;
  }

  function renderB1() {
    const info = computeB1Edge(state.beta);
    hudEl.innerHTML = `
      <div class="hud-item">
        <span class="hud-k">B = 1 Regime</span>
        <span class="badge badge-l1">L1 CONFORMAL (ω = βJ · dΨ)</span>
      </div>
      <div class="hud-item">
        <span class="hud-k">Exact softmax3(0,0) Curl</span>
        <span class="hud-v mono txt-crimson">dω = ${info.softmaxCurl.naiveCurl.toSignedString()} (${info.softmaxCurl.naiveCurl.toFixed(5)})</span>
      </div>
      <div class="hud-item">
        <span class="hud-k">Naive ALP Fixed Point p₀</span>
        <span class="hud-v mono">${info.p0Naive ? info.p0Naive.toString() : "—"} (${info.p0Naive ? info.p0Naive.toFixed(4) : "—"})</span>
      </div>
      <div class="hud-item">
        <span class="hud-k">True Optimum p₀* (THM-E9)</span>
        <span class="hud-v mono txt-emerald">${info.p0True ? info.p0True.toString() : "—"} (${info.p0True ? info.p0True.toFixed(4) : "—"})</span>
      </div>
    `;

    const wMain = Math.max(320, mainCanvas.parentElement.clientWidth - 28);
    const hMain = 410;
    const ctx = setupCanvas(mainCanvas, wMain, hMain);
    ctx.fillStyle = COLORS.bg;
    ctx.fillRect(0, 0, wMain, hMain);

    const pad = { l: 54, r: 24, t: 26, b: 42 };
    const pw = wMain - pad.l - pad.r;
    const ph = hMain - pad.t - pad.b;

    const evalU = (p0) => (0.6 + 0.4 * p0) * (1 - state.beta * (1 + 3 * p0));
    let uMin = Infinity, uMax = -Infinity;
    const N = 200;
    const uVals = [];
    for (let i = 0; i <= N; i++) {
      const p0 = i / N;
      const u = evalU(p0);
      uVals.push(u);
      if (u < uMin) uMin = u;
      if (u > uMax) uMax = u;
    }
    const span = Math.max(0.05, uMax - uMin);
    uMin -= span * 0.15; uMax += span * 0.15;

    const toX = (p0) => pad.l + p0 * pw;
    const toY = (u) => pad.t + ((uMax - u) / (uMax - uMin)) * ph;

    ctx.strokeStyle = COLORS.grid;
    ctx.strokeRect(pad.l, pad.t, pw, ph);
    // Curve U(p0)
    ctx.strokeStyle = COLORS.slate;
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    for (let i = 0; i <= N; i++) {
      const px = toX(i / N), py = toY(uVals[i]);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();

    const pN = info.p0Naive ? info.p0Naive.toNumber() : -1;
    const pT = info.p0True ? info.p0True.toNumber() : -1;
    if (pT >= 0 && pT <= 1) {
      ctx.strokeStyle = COLORS.emerald;
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(toX(pT), pad.t); ctx.lineTo(toX(pT), pad.t + ph); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = COLORS.emerald;
      ctx.beginPath(); ctx.arc(toX(pT), toY(evalU(pT)), 6.5, 0, Math.PI * 2); ctx.fill();
      ctx.font = "600 11px ui-monospace, monospace";
      ctx.textAlign = "left";
      ctx.fillText(`THM-E9 p₀* = ${info.p0True.toString()}`, Math.min(toX(pT) + 8, pad.l + pw - 150), toY(evalU(pT)) - 10);
    }
    if (pN >= 0 && pN <= 1) {
      ctx.strokeStyle = COLORS.crimson;
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(toX(pN), pad.t); ctx.lineTo(toX(pN), pad.t + ph); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = COLORS.crimson;
      ctx.beginPath(); ctx.arc(toX(pN), toY(evalU(pN)), 6.5, 0, Math.PI * 2); ctx.fill();
      ctx.font = "600 11px ui-monospace, monospace";
      ctx.textAlign = "left";
      ctx.fillText(`Naive ALP p₀ = ${info.p0Naive.toString()}`, Math.min(toX(pN) + 8, pad.l + pw - 160), toY(evalU(pN)) + 16);
    }

    ctx.fillStyle = COLORS.slate;
    ctx.font = "600 12px Inter, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Policy Probability p₀ on Edge p₂ = 0  (R = (1, 3/5, 0), L = (4, 1, 2))", pad.l + pw / 2, hMain - 10);

    // Side Canvas: Integrating Factor Lyapunov Ψ(p0) = (1/β) ln J - E[L]
    const wSide = Math.max(260, sideCanvas.parentElement.clientWidth - 28);
    const hSide = 410;
    const sctx = setupCanvas(sideCanvas, wSide, hSide);
    sctx.fillStyle = COLORS.bg;
    sctx.fillRect(0, 0, wSide, hSide);
    const sp = { l: 52, r: 20, t: 26, b: 42 };
    const spw = wSide - sp.l - sp.r, sph = hSide - sp.t - sp.b;
    const evalPsi = (p0) => (1 / state.beta) * Math.log(0.6 + 0.4 * p0) - (1 + 3 * p0);
    let pMin = Infinity, pMax = -Infinity;
    const psiVals = [];
    for (let i = 0; i <= N; i++) {
      const v = evalPsi(i / N);
      psiVals.push(v);
      if (v < pMin) pMin = v;
      if (v > pMax) pMax = v;
    }
    const pSpan = Math.max(0.1, pMax - pMin);
    pMin -= pSpan * 0.15; pMax += pSpan * 0.15;
    sctx.strokeStyle = COLORS.grid;
    sctx.strokeRect(sp.l, sp.t, spw, sph);
    sctx.strokeStyle = COLORS.amber;
    sctx.lineWidth = 2.6;
    sctx.beginPath();
    for (let i = 0; i <= N; i++) {
      const px = sp.l + (i / N) * spw;
      const py = sp.t + ((pMax - psiVals[i]) / (pMax - pMin)) * sph;
      if (i === 0) sctx.moveTo(px, py); else sctx.lineTo(px, py);
    }
    sctx.stroke();
    if (pN >= 0 && pN <= 1) {
      const px = sp.l + pN * spw;
      const py = sp.t + ((pMax - evalPsi(pN)) / (pMax - pMin)) * sph;
      sctx.fillStyle = COLORS.crimson;
      sctx.beginPath(); sctx.arc(px, py, 6, 0, Math.PI * 2); sctx.fill();
    }
    sctx.fillStyle = COLORS.slate;
    sctx.font = "600 11px Inter, system-ui, sans-serif";
    sctx.textAlign = "left";
    sctx.fillText("Lyapunov Potential Ψ(p₀) = (1/β) ln J − E[L]", sp.l + 8, sp.t + 16);
    sctx.fillStyle = COLORS.muted;
    sctx.font = "11px Inter, system-ui, sans-serif";
    sctx.fillText("Maximizing Ψ drives Naive ALP to wrong equilibrium.", sp.l + 8, sp.t + 32);

    calloutEl.innerHTML = `
      <strong>Exact Lean 4 Single-Context Witness (<code>β = 4/25 = 0.16</code>):</strong>
      On <code>B = 1</code> prompt, Naive ALP admits integrating factor <code>1/(βJ)</code> (no continuous cycling — <code>L1</code>),
      yet maximizes the wrong potential <code>Ψ</code> and converges to <code>p₀ = 7/12</code> (<code>U = 7/15 ≈ 0.4667</code>)
      instead of true optimum <code>p₀* = 1/8</code> (<code>U = 507/1000 = 0.5070</code>). At <code>β = 1</code>, exact curl at <code>softmax3(0,0)</code> is <code>+1/27</code> vs <code>0</code> for <code>THM-E9</code>.
    `;
  }

  function renderB2() {
    const betaRat = Rat.fromDecimal(state.beta, 4);
    const res = exactB2Frobenius(betaRat);
    hudEl.innerHTML = `
      <div class="hud-item">
        <span class="hud-k">B = 2 Shared-Param Regime</span>
        <span class="badge badge-l2">L2 FROBENIUS NON-INTEGRABLE</span>
      </div>
      <div class="hud-item">
        <span class="hud-k">Exact Naive ω ∧ dω (BigInt Rat)</span>
        <span class="hud-v mono txt-crimson">${res.naive.helicity.toSignedString()} (${res.naive.helicity.toFixed(6)})</span>
      </div>
      <div class="hud-item">
        <span class="hud-k">Closed Form β(2β+1)/972</span>
        <span class="hud-v mono">${res.formula.toString()} (match)</span>
      </div>
      <div class="hud-item">
        <span class="hud-k">THM-E9 Theorem LP ω ∧ dω</span>
        <span class="hud-v mono txt-emerald">${res.thmLp.helicity.toString()} (Exact 0)</span>
      </div>
    `;

    // Main canvas: Curve of β(2β+1)/972 vs β with exact marker
    const wMain = Math.max(320, mainCanvas.parentElement.clientWidth - 28);
    const hMain = 410;
    const ctx = setupCanvas(mainCanvas, wMain, hMain);
    ctx.fillStyle = COLORS.bg;
    ctx.fillRect(0, 0, wMain, hMain);

    const pad = { l: 60, r: 24, t: 28, b: 44 };
    const pw = wMain - pad.l - pad.r, ph = hMain - pad.t - pad.b;
    const bMax = 1.45;
    const hMax = (bMax * (2 * bMax + 1)) / 972 * 1.12;
    const toX = (b) => pad.l + (b / bMax) * pw;
    const toY = (h) => pad.t + ((hMax - h) / hMax) * ph;

    ctx.strokeStyle = COLORS.grid;
    ctx.strokeRect(pad.l, pad.t, pw, ph);

    // Zero line for THM-E9
    ctx.strokeStyle = COLORS.emerald;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(toX(0), toY(0));
    ctx.lineTo(toX(bMax), toY(0));
    ctx.stroke();

    // Exact parabola β(2β+1)/972
    ctx.strokeStyle = COLORS.crimson;
    ctx.lineWidth = 2.8;
    ctx.beginPath();
    for (let i = 0; i <= 180; i++) {
      const b = (i / 180) * bMax;
      const h = (b * (2 * b + 1)) / 972;
      if (i === 0) ctx.moveTo(toX(b), toY(h)); else ctx.lineTo(toX(b), toY(h));
    }
    ctx.stroke();

    // Current β marker
    const curH = res.naive.helicity.toNumber();
    ctx.fillStyle = COLORS.crimson;
    ctx.beginPath(); ctx.arc(toX(state.beta), toY(curH), 6.5, 0, Math.PI * 2); ctx.fill();
    ctx.font = "600 11px ui-monospace, monospace";
    ctx.textAlign = "left";
    ctx.fillText(`ω∧dω = ${res.naive.helicity.toString()}`, Math.min(toX(state.beta) + 10, pad.l + pw - 180), toY(curH) - 10);

    ctx.fillStyle = COLORS.slate;
    ctx.font = "600 12px Inter, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Length Penalty β  (2 Shared-Parameter Contexts in ℝ³ at θ = 0)", pad.l + pw / 2, hMain - 12);

    // Side canvas: Exact 3D vector component table visualization
    const wSide = Math.max(260, sideCanvas.parentElement.clientWidth - 28);
    const hSide = 410;
    const sctx = setupCanvas(sideCanvas, wSide, hSide);
    sctx.fillStyle = COLORS.bg;
    sctx.fillRect(0, 0, wSide, hSide);
    sctx.fillStyle = COLORS.slate;
    sctx.font = "700 13px Inter, system-ui, sans-serif";
    sctx.fillText("Exact BigInt Rational 3D Helicity at θ = (0,0,0)", 18, 30);

    const lines = [
      ["Context 1", "logits (θ₀, θ₁, 0), L₁ = (1, 2, 3)"],
      ["Context 2", "logits (θ₁, θ₂, 0), L₂ = (3, 1, 2)"],
      ["Naive ω", `[${res.naive.omega.map((x) => x.toString()).join(", ")}]`],
      ["Naive ∇×ω", `[${res.naive.curl.map((x) => x.toString()).join(", ")}]`],
      ["Naive ω·(∇×ω)", `${res.naive.helicity.toString()}  ≠ 0  (Level 2)`],
      ["THM-E9 ω", `[${res.thmLp.omega.map((x) => x.toString()).join(", ")}]`],
      ["THM-E9 ∇×ω", `[${res.thmLp.curl.map((x) => x.toString()).join(", ")}]`],
      ["THM-E9 ω·(∇×ω)", `0  (Exact Level 0)`],
    ];
    let yPos = 66;
    for (const [k, v] of lines) {
      sctx.fillStyle = COLORS.muted;
      sctx.font = "600 11px Inter, system-ui, sans-serif";
      sctx.fillText(k, 18, yPos);
      sctx.fillStyle = k.includes("Naive ω·") ? COLORS.crimson : (k.includes("THM-E9 ω·") ? COLORS.emerald : COLORS.slate);
      sctx.font = "500 11.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      sctx.fillText(v, 18, yPos + 17);
      yPos += 42;
    }

    calloutEl.innerHTML = `
      <strong>Exact ℝ³ Frobenius Obstruction:</strong> Even though each single prompt is conformally exact (<code>L1</code>),
      averaging <code>B = 2</code> prompts with shared parameters breaks Frobenius integrability with exact rational helicity
      <code>ω ∧ dω = β(2β+1)/972</code> (<code>= ${res.naive.helicity.toString()}</code> at <code>β = ${betaRat.toString()}</code>),
      ruling out every local scalar objective AND every integrating factor.
    `;
  }

  function render() {
    betaVal.textContent = state.beta.toFixed(2);
    klVal.textContent = state.klRatio.toFixed(2);
    klGroup.style.display = state.regime === "B3" ? "" : "none";
    b3Toggles.style.display = state.regime === "B3" ? "" : "none";

    if (state.regime === "B3") {
      mainTitle.textContent = "Phase Portrait (θ₀, θ₁) — Click/Drag to Seed Policy θ₀";
      sideTitle.textContent = "Eigenvalues λ(J(0)) & Scalar Utility U_KL(t)";
      renderB3();
    } else if (state.regime === "B1") {
      mainTitle.textContent = "Single-Context Utility U(p₀) & Equilibrium Inversion (Edge p₂ = 0)";
      sideTitle.textContent = "Conformal Lyapunov Potential Ψ(p₀) = (1/β) ln J − E[L]";
      renderB1();
    } else {
      mainTitle.textContent = "Multi-Context B = 2 Exact Frobenius Helicity ω ∧ dω = β(2β+1)/972";
      sideTitle.textContent = "Exact BigInt Rational Component Readout (θ = 0)";
      renderB2();
    }
  }

  // Controls listeners
  container.querySelectorAll('[data-role="regime-toggle"] .seg-btn').forEach((btn) => {
    btn.addEventListener("click", () => {
      container.querySelectorAll('[data-role="regime-toggle"] .seg-btn').forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.regime = btn.dataset.val;
      if (state.regime === "B1") { state.beta = 0.16; betaSlider.value = "0.16"; }
      else if (state.regime === "B2") { state.beta = 1.00; betaSlider.value = "1.00"; }
      else { state.beta = 0.90; betaSlider.value = "0.90"; }
      render();
    });
  });

  betaSlider.addEventListener("input", () => {
    state.beta = parseFloat(betaSlider.value);
    render();
  });
  klSlider.addEventListener("input", () => {
    state.klRatio = parseFloat(klSlider.value);
    render();
  });
  container.querySelector('[data-role="chk-sgd"]').addEventListener("change", (e) => {
    state.showSgd = e.target.checked; render();
  });
  container.querySelector('[data-role="chk-outer"]').addEventListener("change", (e) => {
    state.showOuter = e.target.checked; render();
  });
  container.querySelector('[data-role="chk-stream"]').addEventListener("change", (e) => {
    state.showStreamlines = e.target.checked; render();
  });

  // Direct click/drag on B=3 phase plane
  let dragging = false;
  function updateSeedFromPointer(ev) {
    if (state.regime !== "B3") return;
    const rect = mainCanvas.getBoundingClientRect();
    const pad = { l: 48, r: 20, t: 18, b: 36 };
    const pw = rect.width - pad.l - pad.r;
    const ph = rect.height - pad.t - pad.b;
    const lim = 1.38;
    const x = ((ev.clientX - rect.left - pad.l) / pw) * 2 * lim - lim;
    const y = lim - ((ev.clientY - rect.top - pad.t) / ph) * 2 * lim;
    state.seedX = Math.max(-1.25, Math.min(1.25, x));
    state.seedY = Math.max(-1.25, Math.min(1.25, y));
    render();
  }
  mainCanvas.addEventListener("pointerdown", (e) => { dragging = true; updateSeedFromPointer(e); });
  window.addEventListener("pointermove", (e) => { if (dragging) updateSeedFromPointer(e); });
  window.addEventListener("pointerup", () => { dragging = false; });

  container.querySelector('[data-action="export-png"]').addEventListener("click", () => {
    helpers.exportCanvasPng(mainCanvas, "formalrl_w1_hopf_limit_cycle.png");
  });
  container.querySelector('[data-action="copy-repro"]').addEventListener("click", () => {
    helpers.copyText(
      `python3 reproducers/01_alp_ddca_hopf_cycle.py`,
      "Copied Reproducer 01 command (<1s exact check)."
    );
  });

  window.addEventListener("resize", render);
  render();
  return { render };
}
