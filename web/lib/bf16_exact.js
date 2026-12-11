/**
 * Exact unbounded dyadic BF16 (`IsRNE8`), IEEE-754 binary32 double-rounding (`Float32Array`),
 * THM-H10 16-bit counter-keyed Stochastic Rounding (`splitmix1`), and exact Lean `Q1` / `W4_1`
 * curl & 42-tie Voronoi engines — 100% client-side in native ES Modules.
 *
 * Matches Lean 4.36 (`Q1_QuantizedTieFlip.lean`, `W4_1a..W4_1d`) and Python (`reproducers/03`, `06`)
 * bit-for-bit and fraction-for-fraction.
 */

import { Rat, bitLengthBigInt } from "./rat.js";

const _f32Buf = new ArrayBuffer(4);
const _f32View = new Float32Array(_f32Buf);
const _u32View = new Uint32Array(_f32Buf);

/** Convert JS number to IEEE-754 binary32 uint32 bit pattern. */
export function fp32ToU32(x) {
  _f32View[0] = x;
  return _u32View[0] >>> 0;
}

/** Convert uint32 bit pattern back to JS number (exact float32 value). */
export function u32ToFp32(u) {
  _u32View[0] = u >>> 0;
  return _f32View[0];
}

/** Round JS number to IEEE-754 binary32. */
export function fp32Round(x) {
  _f32View[0] = x;
  return _f32View[0];
}

/**
 * Exact integer `e` such that `2^e <= x < 2^(e+1)` for strictly positive `Rat` `x`.
 */
export function floorLog2PosRat(x) {
  if (!(x instanceof Rat) || !x.isPos()) {
    throw new RangeError("floorLog2PosRat expects strictly positive Rat");
  }
  let e = bitLengthBigInt(x.n) - bitLengthBigInt(x.d);
  if (e >= 0) {
    if (x.n < (x.d << BigInt(e))) {
      e -= 1;
    } else if (x.n >= (x.d << BigInt(e + 1))) {
      e += 1;
    }
  } else {
    const s = BigInt(-e);
    if ((x.n << s) < x.d) {
      e -= 1;
    } else if ((x.n << (s - 1n)) >= x.d) {
      e += 1;
    }
  }
  return e;
}

/** Exact unbounded dyadic BF16 ULP `U = 2^(e - 7)` for nonzero `Rat`. */
export function bf16UlpExact(x) {
  const r = Rat.of(x).abs();
  if (r.isZero()) return Rat.pow2(-133);
  const e = floorLog2PosRat(r);
  return Rat.pow2(e - 7);
}

/**
 * Exact unbounded dyadic `(1, 8, 7)` BF16 round-to-nearest-even (`IsRNE8` in Lean).
 * @param {Rat|number|string} x
 * @returns {Rat}
 */
export function rnBf16Exact(x) {
  const r = Rat.of(x);
  if (r.isZero()) return Rat.ZERO;
  if (r.isNeg()) return rnBf16Exact(r.neg()).neg();

  const e = floorLog2PosRat(r);
  const shift = 7 - e;
  const scaled = shift >= 0
    ? new Rat(r.n << BigInt(shift), r.d)
    : new Rat(r.n, r.d << BigInt(-shift));

  const kFloor = scaled.n / scaled.d;
  const remNum = scaled.n % scaled.d;
  const twiceRem = remNum * 2n;
  let k;
  if (twiceRem < scaled.d) {
    k = kFloor;
  } else if (twiceRem > scaled.d) {
    k = kFloor + 1n;
  } else {
    k = (kFloor % 2n === 0n) ? kFloor : (kFloor + 1n);
  }
  return shift >= 0
    ? new Rat(k, 1n << BigInt(shift))
    : new Rat(k << BigInt(-shift), 1n);
}

/**
 * Hardware IEEE-754 `float32 -> BF16` round-to-nearest-even via explicit bit arithmetic.
 * Exhibits real PyTorch/CUDA double-rounding (e.g., `fp32(387/256 - 2^-24) === 387/256`).
 */
export function rnBf16ViaFp32(x) {
  const u = fp32ToU32(typeof x === "number" ? x : x.toNumber());
  if ((u & 0x7f800000) === 0x7f800000) {
    const isNan = (u & 0x007fffff) !== 0;
    return u32ToFp32(((u & 0xffff0000) | (isNan ? 0x00400000 : 0)) >>> 0);
  }
  const lsb = (u >>> 16) & 1;
  const rounded = ((u + 0x7fff + lsb) & 0xffff0000) >>> 0;
  return u32ToFp32(rounded);
}

/**
 * Hardware IEEE-754 `float32` sum `(float32(w) + float32(delta)) -> BF16`
 * returning `{ f32Sum, f32Hex, bf16Val, bf16Rat }`.
 */
export function hardwareFp32AddThenBf16(wNum, deltaNum) {
  const wf = fp32Round(wNum);
  const df = fp32Round(deltaNum);
  const sumF32 = fp32Round(wf + df);
  const sumU32 = fp32ToU32(sumF32);
  const bf16Val = rnBf16ViaFp32(sumF32);
  return {
    f32Sum: sumF32,
    f32Hex: "0x" + sumU32.toString(16).toUpperCase().padStart(8, "0"),
    bf16Val,
    bf16Rat: Rat.fromFloatExact(bf16Val),
  };
}

/**
 * Exact rational expectation `E_ξ[SR_k(x)]` over `ξ ~ Unif(Fin (2^k))` (`srGridExp_eq_floor`).
 */
export function srGridExpExact(kBits, gRat, xRat) {
  const N = 1n << BigInt(kBits);
  const y = xRat.div(gRat);
  const q = y.floorBigInt();
  const frac = y.sub(new Rat(q, 1n));
  const r = frac.mul(new Rat(N, 1n)).floorBigInt();
  return new Rat(q * N + r, N).mul(gRat);
}

/** Exact 16-bit THM-H10 SR expectation onto BF16 binade grid for any rational `x`. */
export function sr16Bf16ExpectationRat(x) {
  const r = Rat.of(x);
  if (r.isZero()) return Rat.ZERO;
  const g = bf16UlpExact(r);
  return srGridExpExact(16, g, r);
}

// ---------------------------------------------------------------------------
// THM-H10 `splitmix1` Counter-Keyed 16-bit Stochastic Rounding (BigInt uint64)
// Bit-for-bit identical to `rl_audit/fixes.py::splitmix1_noise_16`
// ---------------------------------------------------------------------------
const MASK64 = 0xffffffffffffffffn;
const GOLDEN = 0x9e3779b97f4a7c15n;
const FMIX_C1 = 0xbf58476d1ce4e5b9n;
const FMIX_C2 = 0x94d049bb133111ebn;

function fmix64(z) {
  z = z & MASK64;
  z = ((z ^ (z >> 30n)) * FMIX_C1) & MASK64;
  z = ((z ^ (z >> 27n)) * FMIX_C2) & MASK64;
  return (z ^ (z >> 31n)) & MASK64;
}

export function splitmix1Noise16(seed, row = 0, depth = 0, col = 0, stream = 0) {
  const s = BigInt(seed) & MASK64;
  const r = BigInt(row);
  const d = BigInt(depth);
  const st = BigInt(stream);
  const c = BigInt(col);
  const blk = c >> 2n;
  const lane = Number(c & 3n);
  const pack = ((r << 32n) | (((d << 3n) | st) << 16n) | blk) & MASK64;
  const seedMix = fmix64(((s * GOLDEN) + GOLDEN) & MASK64);
  const word = fmix64(((pack * GOLDEN) + seedMix) & MASK64);
  return Number((word >> BigInt(16 * lane)) & 0xffffn);
}

export function keyedSrFp32ToBf16(val, seed = 0, row = 0, depth = 0, col = 0, stream = 0) {
  const bits = fp32ToU32(val);
  if ((bits & 0x7f800000) === 0x7f800000) {
    const isNan = (bits & 0x007fffff) !== 0;
    return u32ToFp32(((bits & 0xffff0000) | (isNan ? 0x00400000 : 0)) >>> 0);
  }
  const r16 = splitmix1Noise16(seed, row, depth, col, stream);
  return u32ToFp32(((bits + r16) & 0xffff0000) >>> 0);
}

// ---------------------------------------------------------------------------
// Q1: 128-Significand E2M1 x BF16 Classification (`Q1_BlockScaleRoundingClassification`)
// ---------------------------------------------------------------------------

export function threeTypeResidual(k) {
  if (k <= 170) {
    if (k % 4 === 1) return 1;
    if (k % 4 === 3) return -1;
    return 0;
  }
  if (k % 4 === 1) return 1;
  if (k % 4 === 3) return -1;
  if (k % 8 === 2) return 2;
  if (k % 8 === 6) return -2;
  return 0;
}

export function isThreeTypeTie(k) {
  return (k <= 170 && k % 2 === 1) || (k >= 174 && k % 4 === 2);
}

/**
 * Classify all 128 BF16 significands `k in [128..255]` for E2M1 3-type codes `{±3/2, ±3, ±6}`.
 */
export function classifyE2M1Significands() {
  const rows = [];
  let exactCount = 0;
  let nonTieCount = 0;
  let tieCount = 0;
  let sixBitInexact = 0;
  let maxRelErr = Rat.ZERO;
  let maxRelErrK = 128;

  for (let k = 128; k <= 255; k++) {
    const r = threeTypeResidual(k);
    const isTie = isThreeTypeTie(k);
    const kind = r === 0 ? "exact" : (isTie ? "tie" : "nontie");
    if (kind === "exact") exactCount++;
    else if (kind === "tie") tieCount++;
    else nonTieCount++;
    if (k % 4 === 0 && r !== 0) sixBitInexact++;

    const s = new Rat(BigInt(k), 128n);
    const w = s.mul(new Rat(3n, 2n));
    const rn = rnBf16Exact(w);
    const relErr = rn.sub(w).abs().div(w);
    if (relErr.gt(maxRelErr)) {
      maxRelErr = relErr;
      maxRelErrK = k;
    }
    rows.push({
      k,
      residual: r,
      kind,
      isTie,
      isNvfp4SixBit: k % 4 === 0,
      scale: s,
      w,
      rnW: rn,
      relErr,
    });
  }
  return {
    rows,
    exactCount,
    nonTieCount,
    tieCount,
    sixBitInexact,
    maxRelErr,
    maxRelErrK,
  };
}

// ---------------------------------------------------------------------------
// W4.1: Exact BigInt Rational Quantized LOO Simplex Curl (`Δ₂°`) & Frobenius (`Δ₃°`)
// ---------------------------------------------------------------------------

/**
 * Exact rational `(F0, F1, curl)` on `Δ₂°` for quantized LOO REINFORCE.
 * Matches `reproducers/03_bf16_quant_curl_and_sr.py::_simplex3_curl_quant_loo` exactly.
 */
export function simplex3CurlQuantLOO(Q, R3, G = 4, p0 = new Rat(1n, 3n), p1 = new Rat(1n, 3n)) {
  const R = R3.map((v) => Rat.of(v));
  const p = [Rat.of(p0), Rat.of(p1), Rat.ONE.sub(Rat.of(p0)).sub(Rat.of(p1))];
  const dp = [
    [Rat.ONE, Rat.ZERO],
    [Rat.ZERO, Rat.ONE],
    [Rat.ONE.neg(), Rat.ONE.neg()],
  ];
  const m = G - 1;
  const mRat = new Rat(BigInt(m), 1n);

  const eff = [Rat.ZERO, Rat.ZERO, Rat.ZERO];
  const deff = [
    [Rat.ZERO, Rat.ZERO],
    [Rat.ZERO, Rat.ZERO],
    [Rat.ZERO, Rat.ZERO],
  ];

  const totalTuples = Math.pow(3, m);
  const peers = new Array(m);

  for (let idx = 0; idx < totalTuples; idx++) {
    let tmp = idx;
    let sumR = Rat.ZERO;
    let w = Rat.ONE;
    for (let r = 0; r < m; r++) {
      const a = tmp % 3;
      tmp = (tmp / 3) | 0;
      peers[r] = a;
      sumR = sumR.add(R[a]);
      w = w.mul(p[a]);
    }
    const meanPeers = sumR.div(mRat);

    let dw0 = Rat.ZERO;
    let dw1 = Rat.ZERO;
    for (let r = 0; r < m; r++) {
      let prodOther = Rat.ONE;
      for (let s = 0; s < m; s++) {
        if (s !== r) prodOther = prodOther.mul(p[peers[s]]);
      }
      dw0 = dw0.add(dp[peers[r]][0].mul(prodOther));
      dw1 = dw1.add(dp[peers[r]][1].mul(prodOther));
    }

    for (let a = 0; a < 3; a++) {
      const qVal = Q(R[a].sub(meanPeers));
      eff[a] = eff[a].add(qVal.mul(w));
      deff[a][0] = deff[a][0].add(qVal.mul(dw0));
      deff[a][1] = deff[a][1].add(qVal.mul(dw1));
    }
  }

  const F0 = eff[0].sub(eff[2]);
  const F1 = eff[1].sub(eff[2]);
  const d0F1 = deff[1][0].sub(deff[2][0]);
  const d1F0 = deff[0][1].sub(deff[2][1]);
  const curl = d0F1.sub(d1F0);
  const softmax3PullbackCurl = curl.div(new Rat(27n, 1n));
  return { F0, F1, curl, softmax3PullbackCurl };
}

/**
 * Exact rational `(omega, curls, frobenius)` on `Δ₃°` for quantized LOO REINFORCE.
 * Matches `reproducers/03_bf16_quant_curl_and_sr.py::_simplex4_frobenius_quant_loo` exactly.
 */
export function simplex4FrobeniusQuantLOO(
  Q,
  R4,
  G = 4,
  pCoords = [new Rat(1n, 4n), new Rat(1n, 4n), new Rat(1n, 4n)]
) {
  const R = R4.map((v) => Rat.of(v));
  const pc = pCoords.map((v) => Rat.of(v));
  const p = [pc[0], pc[1], pc[2], Rat.ONE.sub(pc[0]).sub(pc[1]).sub(pc[2])];
  const dp = [
    [Rat.ONE, Rat.ZERO, Rat.ZERO],
    [Rat.ZERO, Rat.ONE, Rat.ZERO],
    [Rat.ZERO, Rat.ZERO, Rat.ONE],
    [Rat.ONE.neg(), Rat.ONE.neg(), Rat.ONE.neg()],
  ];
  const m = G - 1;
  const mRat = new Rat(BigInt(m), 1n);

  const eff = [Rat.ZERO, Rat.ZERO, Rat.ZERO, Rat.ZERO];
  const deff = [
    [Rat.ZERO, Rat.ZERO, Rat.ZERO],
    [Rat.ZERO, Rat.ZERO, Rat.ZERO],
    [Rat.ZERO, Rat.ZERO, Rat.ZERO],
    [Rat.ZERO, Rat.ZERO, Rat.ZERO],
  ];

  const totalTuples = Math.pow(4, m);
  const peers = new Array(m);

  for (let idx = 0; idx < totalTuples; idx++) {
    let tmp = idx;
    let sumR = Rat.ZERO;
    let w = Rat.ONE;
    for (let r = 0; r < m; r++) {
      const a = tmp & 3;
      tmp >>= 2;
      peers[r] = a;
      sumR = sumR.add(R[a]);
      w = w.mul(p[a]);
    }
    const meanPeers = sumR.div(mRat);

    const dw = [Rat.ZERO, Rat.ZERO, Rat.ZERO];
    for (let r = 0; r < m; r++) {
      let prodOther = Rat.ONE;
      for (let s = 0; s < m; s++) {
        if (s !== r) prodOther = prodOther.mul(p[peers[s]]);
      }
      const dpr = dp[peers[r]];
      dw[0] = dw[0].add(dpr[0].mul(prodOther));
      dw[1] = dw[1].add(dpr[1].mul(prodOther));
      dw[2] = dw[2].add(dpr[2].mul(prodOther));
    }

    for (let a = 0; a < 4; a++) {
      const qVal = Q(R[a].sub(meanPeers));
      eff[a] = eff[a].add(qVal.mul(w));
      deff[a][0] = deff[a][0].add(qVal.mul(dw[0]));
      deff[a][1] = deff[a][1].add(qVal.mul(dw[1]));
      deff[a][2] = deff[a][2].add(qVal.mul(dw[2]));
    }
  }

  const omega = [eff[0].sub(eff[3]), eff[1].sub(eff[3]), eff[2].sub(eff[3])];
  const c12 = deff[2][1].sub(deff[3][1]).sub(deff[1][2].sub(deff[3][2]));
  const c20 = deff[0][2].sub(deff[3][2]).sub(deff[2][0].sub(deff[3][0]));
  const c01 = deff[1][0].sub(deff[3][0]).sub(deff[0][1].sub(deff[3][1]));
  const frobenius = omega[0].mul(c12).add(omega[1].mul(c20)).add(omega[2].mul(c01));

  return { omega, curls: [c12, c20, c01], frobenius };
}
