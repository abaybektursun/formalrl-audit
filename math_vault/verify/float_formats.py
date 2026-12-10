"""
Bit-exact low-mantissa floating-point and block-microscaling arithmetic simulator
in pure NumPy for rigorous numerical error analysis and adjoint verification.

Formats modeled:
- binary64 (IEEE 754 float64, 52-bit mantissa) — exact reference oracle
- binary32 (IEEE 754 float32, 23-bit mantissa) — accumulator format
- fp16_1_8_7 (1 sign, 8 exponent, 7 mantissa bits; round-to-nearest-even)
- fp8_e4m3 (1 sign, 4 exponent, 3 mantissa bits)
- fp4_e2m1_block (block-scaled 4-bit signed grid {0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6})
"""
from __future__ import annotations
import numpy as np


def rn_1_8_7(x: np.ndarray) -> np.ndarray:
    """Bit-exact IEEE round-to-nearest-even from float32/float64 to (1, 8, 7) format, returned as float32."""
    x32 = np.asarray(x, dtype=np.float32)
    bits = x32.view(np.uint32)
    isnan = np.isnan(x32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = (bits + rounding_bias) & np.uint32(0xFFFF0000)
    out = rounded.view(np.float32)
    if np.any(isnan):
        out = np.where(isnan, np.float32(np.nan), out)
    return out


def sr_1_8_7(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Bit-exact unbiased 16-bit stochastic rounding to (1, 8, 7) format, returned as float32."""
    x32 = np.asarray(x, dtype=np.float32)
    bits = x32.view(np.uint32)
    noise = rng.integers(0, 0x10000, size=x32.shape, dtype=np.uint32)
    finite = np.isfinite(x32)
    rounded = np.where(finite, (bits + noise) & np.uint32(0xFFFF0000), bits)
    return rounded.view(np.float32)


def matmul_1_8_7_acc32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Simulates a hardware matrix engine taking (1, 8, 7)-rounded operands with binary32 accumulation."""
    a_q = rn_1_8_7(a).astype(np.float32)
    b_q = rn_1_8_7(b).astype(np.float32)
    return np.matmul(a_q, b_q, dtype=np.float32)


def ozaki_split_2_1_8_7(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2-term error-free-style split X -> (X_hi, X_lo) in (1, 8, 7) format."""
    x32 = np.asarray(x, dtype=np.float32)
    hi = rn_1_8_7(x32)
    lo = rn_1_8_7(x32 - hi)
    return hi, lo


def quantize_fp4_e2m1_block(x: np.ndarray, block_size: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Block-scaled E2M1 quantization over last axis (grid: 0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6)."""
    x32 = np.asarray(x, dtype=np.float32)
    orig_shape = x32.shape
    assert orig_shape[-1] % block_size == 0, "Last dimension must be divisible by block_size"
    blocks = x32.reshape(*orig_shape[:-1], orig_shape[-1] // block_size, block_size)
    amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    scale = np.where(amax > 0, amax / np.float32(6.0), np.float32(1.0))
    # Round scale to (1, 8, 7) or power-of-two/E4M3 style scale
    scale = rn_1_8_7(scale)
    scale = np.where(scale > 0, scale, np.float32(1.0))
    normed = blocks / scale
    grid = np.array([-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
    idx = np.argmin(np.abs(normed[..., None] - grid), axis=-1)
    q = grid[idx].reshape(orig_shape)
    return q, scale.squeeze(-1)
