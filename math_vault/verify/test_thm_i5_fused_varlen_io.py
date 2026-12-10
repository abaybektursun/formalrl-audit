"""Machine verification for THM-I5: impl/i5_fused_varlen_io.py (gather folded into the first projection's row loads,
scatter into the last projection's epilogue) against impl/i2's separate pack/unpack passes (bitwise, fp64 and (1,8,7)),
a binary64 dense oracle, complex-step gradients, padding semantics, index arithmetic, SRAM and the traffic table.
Run:  OMP_NUM_THREADS=1 python -m pytest verify/test_thm_i5_fused_varlen_io.py -q
"""
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "impl"))
sys.path.insert(0, str(ROOT / "verify"))
import i2_varlen_compaction as I2  # noqa: E402
import i5_fused_varlen_io as I5  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402

BENCH = ROOT / "benchmarks" / "i5_fused_varlen"
CASES = {"ragged": ([5, 0, 300, 17, 129], 300), "full_rows": ([64, 64, 64], 64), "tile_edges": ([128, 127, 129, 1], 129),
         "one": ([1], 7)}


def data(L, Tmax, Hin=200, Hout=70, seed=0, rep=True):
    rng = np.random.default_rng(seed)
    f = (lambda a: rn_1_8_7(a).astype(np.float64)) if rep else (lambda a: a)
    xpad = f(rng.normal(0, 1, (len(L), Tmax, Hin)))
    for b, n in enumerate(L):
        xpad[b, n:] = rng.normal(0, 1, (Tmax - n, Hin)) * 1e3        # garbage in padding: must never be read
    return xpad, f(rng.normal(0, 0.1, (Hout, Hin))), f(rng.normal(0, 1, Hout)), f(rng.normal(0, 0.1, (Hin, Hout)))


def test_row_index_arithmetic():
    for L, Tmax in list(CASES.values()) + [([0, 0], 4), ([3, 0, 2], 3)]:
        idx = I5.row_index(L, Tmax)
        ref = np.array([b * Tmax + t for b, n in enumerate(L) for t in range(n)], np.int64)
        assert np.array_equal(idx, ref) and np.all(np.diff(idx) > 0)
    with pytest.raises(ValueError):
        I5.row_index([5, 9], 8)


@pytest.mark.parametrize("eng", ["fp64", "bf16"])
@pytest.mark.parametrize("name", list(CASES))
def test_fused_equals_separate_passes_bitwise(eng, name):
    """gather_linear == pack -> linear and linear_scatter == linear -> unpack, forward and backward, bit for bit."""
    L, Tmax = CASES[name]
    xpad, W, b, Wo = data(L, Tmax)
    xp, cu = I2.pack(xpad, L)
    y = I5.gather_linear(xpad, L, W, b, eng)
    assert np.array_equal(y, I5.separate_linear(xp, W, b, eng))
    z = I5.linear_scatter(y, Wo, None, L, Tmax, eng)
    assert np.array_equal(z, I2.unpack(I5.separate_linear(y, Wo, None, eng), cu, Tmax))
    rng = np.random.default_rng(1)
    dz = rn_1_8_7(rng.normal(0, 1, z.shape)).astype(np.float64)
    dy, dWo, dbo = I5.linear_scatter_bwd(dz, y, Wo, L, eng)
    dzp, _ = I2.pack(dz, L)
    assert np.array_equal(dy, I5.separate_linear(dzp, Wo.T, None, eng))
    dx, dW, db = I5.gather_linear_bwd(dy, xpad, L, W, eng)
    assert np.array_equal(dx, I2.unpack(I5.separate_linear(dy, W.T, None, eng), cu, Tmax))
    for b_, n in enumerate(L):
        assert np.all(dx[b_, n:] == 0)                                   # padding rows: exactly zero cotangent


@pytest.mark.parametrize("name", ["ragged", "tile_edges"])
def test_against_dense_oracle_and_complex_step(name):
    """Composition ypad = scatter(gather(xpad) W^T + b) Wo^T: forward vs a dense binary64 oracle < 1e-11, all four
    cotangents (xpad valid rows, W, b, Wo) vs complex-step of the oracle."""
    L, Tmax = CASES[name]
    xpad, W, b, Wo = data(L, Tmax, rep=False)
    idx = I5.row_index(L, Tmax)

    def oracle(xpad, W, b, Wo):
        flat = xpad.reshape(-1, xpad.shape[2])
        out = np.zeros((flat.shape[0], Wo.shape[0]), dtype=np.result_type(xpad, W, b, Wo))
        out[idx] = (flat[idx] @ W.T + b) @ Wo.T
        return out.reshape(len(L), Tmax, Wo.shape[0])

    y = I5.gather_linear(xpad, L, W, b)
    z = I5.linear_scatter(y, Wo, None, L, Tmax)
    ref = oracle(xpad, W, b, Wo)
    assert np.max(np.abs(z - ref)) < 1e-11 * np.max(np.abs(ref))
    rng = np.random.default_rng(2)
    dz = rng.normal(0, 1, z.shape)
    dy, dWo, _ = I5.linear_scatter_bwd(dz, y, Wo, L)
    dx, dW, db = I5.gather_linear_bwd(dy, xpad, L, W)
    for name_, g, base in (("x", dx, xpad), ("W", dW, W), ("b", db, b), ("Wo", dWo, Wo)):
        V = rng.normal(0, 1, base.shape)
        args = dict(xpad=xpad, W=W, b=b, Wo=Wo)
        args[{"x": "xpad"}.get(name_, name_)] = base + 1e-30j * V
        r = float(np.sum(np.imag(oracle(**args)) / 1e-30 * dz))
        assert abs(float(np.sum(g * V)) - r) <= 1e-11 * max(1, abs(r)), name_


def test_padding_semantics_and_empty():
    """Padding rows of the output are 0 (or untouched with out=), never read on input (garbage 1e3 there), empty segments
    and an all-empty batch produce no rows."""
    L, Tmax = CASES["ragged"]
    xpad, W, b, Wo = data(L, Tmax)
    y = I5.gather_linear(xpad, L, W, b)
    keep = np.full((len(L), Tmax, Wo.shape[0]), 7.0)
    z = I5.linear_scatter(y, Wo, None, L, Tmax, out=keep.copy())
    for b_, n in enumerate(L):
        assert np.all(z[b_, n:] == 7.0)
    with pytest.raises(ValueError):                                     # a non-contiguous out would be silently copied
        I5.linear_scatter(y, Wo, None, L, Tmax, out=np.zeros((len(L), Tmax, 2 * Wo.shape[0]))[:, :, ::2])
    assert I5.gather_linear(np.zeros((2, 4, 200)), [0, 0], W).shape == (0, 70)
    assert I5.linear_scatter(np.zeros((0, 200)), Wo.T, None, [0, 0], 4).shape == (2, 4, 70)


def test_sram_and_traffic_table():
    for H in (2048, 2880, 4096, 6656):
        assert I5.tile_bytes(H) <= I5.SRAM_LIMIT
    rng = np.random.default_rng(0)
    rows = []
    for Tmax in (1024, 2048, 4096, 8192, 16384, 32768):
        for pr in (0.05, 0.1, 0.25, 0.5):
            B = 16
            L = np.clip(np.round(rng.uniform(1 - 2 * pr, 1, B) * Tmax), 1, Tmax).astype(int)
            for H in (2048, 4096, 6656):
                c = I5.cost(L, Tmax, H=H)
                c.update(H=H, target_pad=pr, pad=1 - L.sum() / (B * Tmax))
                rows.append(c)
                assert c["removed_bytes"] == (2 * 4 * c["T_tot"] * H * 2 if c["plan"] == "packed" else 0)   # 4 T H / direction
                assert c["frac_of_stack"] < 0.30 and c["frac_of_first_last"] < 0.30     # the registry's > 30 % fails
    BENCH.mkdir(parents=True, exist_ok=True)
    (BENCH / "thm_i5_traffic.json").write_text(json.dumps(rows, indent=1, default=str))
