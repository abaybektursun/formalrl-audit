/**
 * Exact arbitrary-precision BigInt rational arithmetic (`Rat`).
 * Mirrors Python `fractions.Fraction` and Lean 4 `ℚ` verbatim so every Lean witness
 * (`1/27`, `-2`, `-143/210`, `+1/256`, `+503637/16777216`, `387/256`, `1/261`, `255/256`)
 * renders as an exact reduced fraction side-by-side with IEEE-754 decimals.
 */

export function absBigInt(x) {
  return x < 0n ? -x : x;
}

export function gcdBigInt(a, b) {
  a = absBigInt(a);
  b = absBigInt(b);
  while (b !== 0n) {
    const t = a % b;
    a = b;
    b = t;
  }
  return a;
}

export function bitLengthBigInt(n) {
  n = absBigInt(n);
  if (n === 0n) return 0;
  return n.toString(2).length;
}

export class Rat {
  /**
   * @param {bigint|number|string|Rat} num
   * @param {bigint|number} [den=1n]
   */
  constructor(num, den = 1n) {
    if (num instanceof Rat) {
      this.n = num.n;
      this.d = num.d;
      return;
    }
    let n = typeof num === "bigint" ? num : BigInt(num);
    let d = typeof den === "bigint" ? den : BigInt(den);
    if (d === 0n) throw new RangeError("Rat division by zero");
    if (d < 0n) {
      n = -n;
      d = -d;
    }
    if (n === 0n) {
      this.n = 0n;
      this.d = 1n;
    } else {
      const g = gcdBigInt(n, d);
      this.n = n / g;
      this.d = d / g;
    }
  }

  static of(v, d = 1n) {
    if (v instanceof Rat && d === 1n) return v;
    if (typeof v === "string") return Rat.parse(v);
    if (typeof v === "number") {
      if (!Number.isFinite(v)) throw new RangeError(`Non-finite Rat input: ${v}`);
      if (Number.isInteger(v) && d === 1n) return new Rat(BigInt(v), 1n);
      if (d !== 1n) return new Rat(BigInt(Math.round(v)), BigInt(d));
      return Rat.fromDecimal(v);
    }
    return new Rat(v, d);
  }

  /**
   * Parse `"a/b"`, decimal `"0.49"`, scientific `"1e-3"`, or integer `"-7"`.
   */
  static parse(raw) {
    const s = String(raw).trim();
    if (!s) throw new SyntaxError("Empty rational string");
    if (s.includes("/")) {
      const parts = s.split("/");
      if (parts.length !== 2) throw new SyntaxError(`Invalid fraction: ${s}`);
      const a = Rat.parse(parts[0]);
      const b = Rat.parse(parts[1]);
      return a.div(b);
    }
    const m = /^([+-]?)(\d+)(?:\.(\d*))?(?:[eE]([+-]?\d+))?$/.exec(s);
    if (!m) {
      const m2 = /^([+-]?)\.(\d+)(?:[eE]([+-]?\d+))?$/.exec(s);
      if (!m2) throw new SyntaxError(`Invalid rational string: ${s}`);
      const sign = m2[1] === "-" ? -1n : 1n;
      const frac = m2[2];
      const exp = m2[3] ? parseInt(m2[3], 10) : 0;
      return Rat._fromSci(sign, BigInt(frac), exp - frac.length);
    }
    const sign = m[1] === "-" ? -1n : 1n;
    const intPart = m[2];
    const fracPart = m[3] || "";
    const exp = m[4] ? parseInt(m[4], 10) : 0;
    return Rat._fromSci(sign, BigInt(intPart + fracPart), exp - fracPart.length);
  }

  static _fromSci(sign, digits, pow10) {
    const n = sign * digits;
    if (pow10 >= 0) {
      return new Rat(n * 10n ** BigInt(pow10), 1n);
    }
    return new Rat(n, 10n ** BigInt(-pow10));
  }

  /**
   * Convert a JS number using clean decimal representation (suitable for UI sliders
   * like `0.25`, `0.5`, `0.49`, avoiding IEEE float64 decimal noise like `0.30000000000000004`).
   */
  static fromDecimal(x, maxDecimals = 10) {
    if (!Number.isFinite(x)) throw new RangeError(`Non-finite number: ${x}`);
    if (Object.is(x, -0) || x === 0) return Rat.ZERO;
    if (Number.isInteger(x)) return new Rat(BigInt(x), 1n);
    const fixed = Number(x.toPrecision(12)).toString();
    if (!fixed.includes("e") && !fixed.includes("E")) {
      const parts = fixed.split(".");
      if (parts.length === 2 && parts[1].length <= maxDecimals) {
        return Rat.parse(fixed);
      }
    }
    return Rat.parse(x.toFixed(maxDecimals).replace(/0+$/, "").replace(/\.$/, ""));
  }

  /**
   * Exact IEEE-754 binary64 value as a dyadic rational (mirrors Python `Fraction(float_val)`).
   */
  static fromFloatExact(x) {
    if (!Number.isFinite(x)) throw new RangeError(`Non-finite float: ${x}`);
    if (x === 0) return Rat.ZERO;
    const buf = new ArrayBuffer(8);
    const dv = new DataView(buf);
    dv.setFloat64(0, x, false);
    const bits = dv.getBigUint64(0, false);
    const sign = (bits >> 63n) !== 0n ? -1n : 1n;
    const expBits = Number((bits >> 52n) & 0x7ffn);
    const fracBits = bits & 0xfffffffffffffn;
    let mantissa;
    let shift;
    if (expBits === 0) {
      mantissa = fracBits;
      shift = -1074;
    } else {
      mantissa = (1n << 52n) | fracBits;
      shift = expBits - 1075;
    }
    if (shift >= 0) {
      return new Rat(sign * (mantissa << BigInt(shift)), 1n);
    }
    return new Rat(sign * mantissa, 1n << BigInt(-shift));
  }

  static pow2(exp) {
    const e = Number(exp);
    if (e >= 0) return new Rat(1n << BigInt(e), 1n);
    return new Rat(1n, 1n << BigInt(-e));
  }

  isZero() { return this.n === 0n; }
  isPos() { return this.n > 0n; }
  isNeg() { return this.n < 0n; }

  neg() { return new Rat(-this.n, this.d); }
  abs() { return this.n < 0n ? new Rat(-this.n, this.d) : this; }

  add(o) {
    const b = o instanceof Rat ? o : Rat.of(o);
    return new Rat(this.n * b.d + b.n * this.d, this.d * b.d);
  }

  sub(o) {
    const b = o instanceof Rat ? o : Rat.of(o);
    return new Rat(this.n * b.d - b.n * this.d, this.d * b.d);
  }

  mul(o) {
    const b = o instanceof Rat ? o : Rat.of(o);
    return new Rat(this.n * b.n, this.d * b.d);
  }

  div(o) {
    const b = o instanceof Rat ? o : Rat.of(o);
    if (b.n === 0n) throw new RangeError("Rat division by zero");
    return new Rat(this.n * b.d, this.d * b.n);
  }

  pow(k) {
    let e = Number(k);
    if (!Number.isInteger(e)) throw new RangeError("Rat.pow expects integer exponent");
    if (e === 0) return Rat.ONE;
    if (e < 0) return new Rat(this.d, this.n).pow(-e);
    let base = this;
    let res = Rat.ONE;
    while (e > 0) {
      if (e & 1) res = res.mul(base);
      base = base.mul(base);
      e >>= 1;
    }
    return res;
  }

  cmp(o) {
    const b = o instanceof Rat ? o : Rat.of(o);
    const lhs = this.n * b.d;
    const rhs = b.n * this.d;
    return lhs < rhs ? -1 : lhs > rhs ? 1 : 0;
  }

  eq(o) { return this.cmp(o) === 0; }
  lt(o) { return this.cmp(o) < 0; }
  le(o) { return this.cmp(o) <= 0; }
  gt(o) { return this.cmp(o) > 0; }
  ge(o) { return this.cmp(o) >= 0; }

  /** Exact mathematical floor `⌊n/d⌋` as BigInt. */
  floorBigInt() {
    if (this.n >= 0n) return this.n / this.d;
    const q = (-this.n) / this.d;
    const r = (-this.n) % this.d;
    return r === 0n ? -q : -(q + 1n);
  }

  /**
   * Accurate float64 conversion even when `n` and `d` exceed 2^1024.
   */
  toNumber() {
    if (this.n === 0n) return 0;
    const sign = this.n < 0n ? -1 : 1;
    const an = absBigInt(this.n);
    const nb = bitLengthBigInt(an);
    const db = bitLengthBigInt(this.d);
    if (nb < 900 && db < 900) {
      return Number(this.n) / Number(this.d);
    }
    const shift = nb - db - 60;
    let q;
    if (shift >= 0) {
      q = Number(an / (this.d << BigInt(shift)));
    } else {
      q = Number((an << BigInt(-shift)) / this.d);
    }
    return sign * q * Math.pow(2, shift);
  }

  toString() {
    return this.d === 1n ? this.n.toString() : `${this.n}/${this.d}`;
  }

  toSignedString() {
    const s = this.toString();
    return this.n > 0n ? `+${s}` : s;
  }

  toFixed(digits = 6) {
    return this.toNumber().toFixed(digits);
  }
}

Rat.ZERO = new Rat(0n, 1n);
Rat.ONE = new Rat(1n, 1n);
Rat.HALF = new Rat(1n, 2n);

export default Rat;
