"""Test 4: Live CPU Prototype of Proposal #1 — THM-H10 Counter-Keyed SR inside M8-Fast on Inkling-2-Mini [4096, 2048]."""

from __future__ import annotations

import os
import sys
import time

# Read-only access to numpy (halo-cpu-venv) and live vault impl/h10_keyed_sr.py
_CPU_VENV_SITE = os.environ.get("HALO_CPU_VENV_SITE", "")
if _CPU_VENV_SITE and os.path.isdir(_CPU_VENV_SITE) and _CPU_VENV_SITE not in sys.path:
    sys.path.append(_CPU_VENV_SITE)

_VAULT_IMPL_DIR = os.environ.get("HALO_VAULT_IMPL_DIR", "claude-math-vault/snapshot/impl")
if _VAULT_IMPL_DIR and os.path.isdir(_VAULT_IMPL_DIR) and _VAULT_IMPL_DIR not in sys.path:
    sys.path.insert(0, _VAULT_IMPL_DIR)

import numpy as np  # type: ignore  # noqa: E402

import h10_keyed_sr as h10  # type: ignore  # noqa: E402


def _rn_1_8_7_u16(x: np.ndarray) -> np.ndarray:
    """IEEE round-to-nearest-even from float32 to BF16 (1,8,7) uint16 bit patterns."""
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    lsb = (b >> np.uint32(16)) & np.uint32(1)
    rounded = b + np.uint32(0x7FFF) + lsb
    return (rounded >> np.uint32(16)).astype(np.uint16)


def _bf16_ulp(x: np.ndarray) -> np.ndarray:
    """Exact (1,8,7) BF16 ULP spacing at |x| (float32)."""
    ax = np.abs(np.asarray(x, dtype=np.float64))
    _, exp = np.frexp(np.maximum(ax, 2.0 ** -126))
    return np.ldexp(1.0, np.maximum(exp - 1, -126) - 7).astype(np.float32)


def _stateful_rng_sr_u16(x: np.ndarray, seed: int) -> np.ndarray:
    """Conventional stateful/positional RNG stochastic rounding to BF16 uint16 (depends on shard shape & rank)."""
    rng = np.random.default_rng(seed)
    r = rng.integers(0, 65536, size=x.shape, dtype=np.uint32)
    y = h10.round_with_noise(x, r, kbits=16)
    return (y.view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def _make_inkling2_self_attn_projection(rows: int = 4096, cols: int = 2048, delta_ulp: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create realistic Inkling-2-Mini [4096, 2048] self_attn BF16 base weights + ~delta_ulp FP32 soup update."""
    rng = np.random.default_rng(20261209)
    raw = (rng.standard_normal((rows, cols)) * 0.02).astype(np.float32)
    # Place W_base exactly on the (1,8,7) grid (typical BF16 checkpoint weights)
    w_base = h10.u16_to_f32(_rn_1_8_7_u16(raw))
    # Avoid exact zero so ULP is well-scaled around weight magnitude
    w_base = np.where(w_base == 0.0, np.float32(0.015625), w_base)
    ulp = _bf16_ulp(w_base)
    # Signed ~delta_ulp fractional update (mix of sub-ULP and ~1 ULP deltas as in V8.0/M8-Fast self_attn)
    frac = rng.uniform(0.25, 1.0, size=(rows, cols)).astype(np.float32) * np.float32(delta_ulp)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(rows, cols))
    delta = signs * frac * ulp
    w_fp32 = (w_base.astype(np.float64) + delta.astype(np.float64)).astype(np.float32)
    return w_base, delta, w_fp32


def run_h10_m8fast_benchmark() -> dict:
    """Run full empirical CPU validation of THM-H10 inside M8-Fast and return structured metrics."""
    rows, cols = 4096, 2048
    n_elem = rows * cols
    seed = 0xCAFEBABE12345678
    depth = 7
    stream = h10.STREAMS["block_out"]

    w_base, delta, w_fp32 = _make_inkling2_self_attn_projection(rows=rows, cols=cols, delta_ulp=1.0)

    # -------------------------------------------------------------------------
    # (a) Stateful RNG SR diverges across TP=1 vs TP=2 vs TP=4 row/col sharding
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    ref_stateful = _stateful_rng_sr_u16(w_fp32, seed=42)
    stateful_ms = (time.perf_counter() - t0) * 1000.0

    # TP=2 row shard (each rank initializes its own stateful RNG with seed+rank or same seed)
    tp2_row_stateful = np.concatenate(
        [
            _stateful_rng_sr_u16(w_fp32[0:2048, :], seed=42),
            _stateful_rng_sr_u16(w_fp32[2048:4096, :], seed=43),
        ],
        axis=0,
    )
    # TP=4 row shard
    tp4_row_stateful = np.concatenate(
        [_stateful_rng_sr_u16(w_fp32[i * 1024 : (i + 1) * 1024, :], seed=42 + i) for i in range(4)],
        axis=0,
    )
    # TP=2 col shard
    tp2_col_stateful = np.concatenate(
        [
            _stateful_rng_sr_u16(w_fp32[:, 0:1024], seed=42),
            _stateful_rng_sr_u16(w_fp32[:, 1024:2048], seed=43),
        ],
        axis=1,
    )
    # TP=4 col shard
    tp4_col_stateful = np.concatenate(
        [_stateful_rng_sr_u16(w_fp32[:, i * 512 : (i + 1) * 512], seed=42 + i) for i in range(4)],
        axis=1,
    )

    stateful_divergence = {
        "tp2_row_mismatch_pct": round(float(np.mean(tp2_row_stateful != ref_stateful) * 100.0), 4),
        "tp4_row_mismatch_pct": round(float(np.mean(tp4_row_stateful != ref_stateful) * 100.0), 4),
        "tp2_col_mismatch_pct": round(float(np.mean(tp2_col_stateful != ref_stateful) * 100.0), 4),
        "tp4_col_mismatch_pct": round(float(np.mean(tp4_col_stateful != ref_stateful) * 100.0), 4),
        "tp1_cpu_ms": round(stateful_ms, 2),
    }

    # -------------------------------------------------------------------------
    # (b) THM-H10 Counter-Keyed SR (Philox-10 & splitmix1): 0/N bit mismatches
    #     across TP=1, TP=2, TP=4 row/col sharding AND arbitrary compaction!
    # -------------------------------------------------------------------------
    row_ids_full = np.arange(rows, dtype=np.int64)
    rng_perm = np.random.default_rng(777)
    surviving_sorted = np.sort(rng_perm.choice(rows, size=int(rows * 0.6), replace=False))
    compacted_perm = rng_perm.permutation(surviving_sorted)

    h10_results: dict[str, dict] = {}
    for mixer in ("philox", "splitmix1"):
        t_start = time.perf_counter()
        ref_h10 = h10.keyed_sr_1_8_7(
            w_fp32, seed=seed, row_ids=row_ids_full, depth=depth, col_offset=0, kbits=16, stream=stream, out="u16", mixer=mixer
        )
        tp1_ms = (time.perf_counter() - t_start) * 1000.0

        # TP=2 row shard
        tp2_row = np.concatenate(
            [
                h10.keyed_sr_1_8_7(
                    w_fp32[r0:r1, :], seed=seed, row_ids=row_ids_full[r0:r1], depth=depth, col_offset=0, kbits=16, stream=stream, out="u16", mixer=mixer
                )
                for r0, r1 in ((0, 2048), (2048, 4096))
            ],
            axis=0,
        )
        # TP=4 row shard
        tp4_row = np.concatenate(
            [
                h10.keyed_sr_1_8_7(
                    w_fp32[i * 1024 : (i + 1) * 1024, :],
                    seed=seed,
                    row_ids=row_ids_full[i * 1024 : (i + 1) * 1024],
                    depth=depth,
                    col_offset=0,
                    kbits=16,
                    stream=stream,
                    out="u16",
                    mixer=mixer,
                )
                for i in range(4)
            ],
            axis=0,
        )
        # TP=2 col shard
        tp2_col = np.concatenate(
            [
                h10.keyed_sr_1_8_7(
                    w_fp32[:, c0:c1], seed=seed, row_ids=row_ids_full, depth=depth, col_offset=c0, kbits=16, stream=stream, out="u16", mixer=mixer
                )
                for c0, c1 in ((0, 1024), (1024, 2048))
            ],
            axis=1,
        )
        # TP=4 col shard
        tp4_col = np.concatenate(
            [
                h10.keyed_sr_1_8_7(
                    w_fp32[:, i * 512 : (i + 1) * 512],
                    seed=seed,
                    row_ids=row_ids_full,
                    depth=depth,
                    col_offset=i * 512,
                    kbits=16,
                    stream=stream,
                    out="u16",
                    mixer=mixer,
                )
                for i in range(4)
            ],
            axis=1,
        )
        # Arbitrary row-shuffling & compaction (KILL-H9-3 defeat: compact -> keyed SR -> scatter)
        compacted_out = h10.keyed_sr_1_8_7(
            w_fp32[compacted_perm, :],
            seed=seed,
            row_ids=compacted_perm,
            depth=depth,
            col_offset=0,
            kbits=16,
            stream=stream,
            out="u16",
            mixer=mixer,
        )
        scattered = np.zeros((rows, cols), dtype=np.uint16)
        scattered[compacted_perm, :] = compacted_out
        compact_mismatches = int(np.sum(scattered[surviving_sorted, :] != ref_h10[surviving_sorted, :]))

        h10_results[mixer] = {
            "shape": [rows, cols],
            "total_elements": n_elem,
            "tp1_cpu_ms": round(tp1_ms, 2),
            "throughput_melem_per_s": round((n_elem / 1e6) / (tp1_ms / 1000.0), 2),
            "tp2_row_mismatches": int(np.sum(tp2_row != ref_h10)),
            "tp4_row_mismatches": int(np.sum(tp4_row != ref_h10)),
            "tp2_col_mismatches": int(np.sum(tp2_col != ref_h10)),
            "tp4_col_mismatches": int(np.sum(tp4_col != ref_h10)),
            "compaction_shuffle_mismatches": compact_mismatches,
            "compaction_surviving_elements": int(len(surviving_sorted) * cols),
            "bitwise_identical_all": (
                int(np.sum(tp2_row != ref_h10)) == 0
                and int(np.sum(tp4_row != ref_h10)) == 0
                and int(np.sum(tp2_col != ref_h10)) == 0
                and int(np.sum(tp4_col != ref_h10)) == 0
                and compact_mismatches == 0
            ),
        }

    # -------------------------------------------------------------------------
    # (c) Monte Carlo expectation unbiasedness vs BF16 RTN 100% erasure on 0.4 ULP deltas
    #     (Measured strictly in FP64 per THM-H10 kill H10-K3!)
    # -------------------------------------------------------------------------
    mc_rows, mc_cols = 64, 64  # 4,096 elements x 256 seeds = 1,048,576 MC draws
    n_trials = 256
    rng_mc = np.random.default_rng(1337)
    base_raw = (rng_mc.standard_normal((mc_rows, mc_cols)) * 0.02).astype(np.float32)
    base_mc = h10.u16_to_f32(_rn_1_8_7_u16(base_raw))
    base_mc = np.where(base_mc == 0.0, np.float32(0.015625), base_mc)
    ulp_mc = _bf16_ulp(base_mc)
    # Pure 0.4-ULP outward perturbation inside each weight's binade: strictly < 0.5 local ULP so BF16 RTN erases 100.0%!
    delta_04 = np.copysign(0.4 * ulp_mc, base_mc).astype(np.float32)
    target_mc = (base_mc.astype(np.float64) + delta_04.astype(np.float64)).astype(np.float32)
    true_delta_f64 = target_mc.astype(np.float64) - base_mc.astype(np.float64)
    # Signed alignment projection: mean(sign(base) * (y - base)) measures delta retention along update direction
    dir_sign = np.sign(base_mc).astype(np.float64)
    mean_true_delta = float(np.mean(dir_sign * true_delta_f64))

    rtn_out_f64 = h10.u16_to_f32(_rn_1_8_7_u16(target_mc)).astype(np.float64)
    rtn_erased_fraction = float(np.mean(rtn_out_f64 == base_mc.astype(np.float64)))
    rtn_rel_bias = float(np.mean(dir_sign * (rtn_out_f64 - target_mc.astype(np.float64))) / mean_true_delta)

    # Exact closed-form theoretical bias from h10.exact_bias (must be identically 0.0 for fp32, kbits=16)
    exact_bias_max_abs = float(np.max(np.abs(h10.exact_bias(target_mc, kbits=16))))

    mc_rids = np.arange(mc_rows, dtype=np.int64)
    mc_summary: dict[str, dict] = {}
    for mixer in ("philox", "splitmix1"):
        t_mc = time.perf_counter()
        acc_f64 = np.zeros((mc_rows, mc_cols), dtype=np.float64)
        for trial in range(n_trials):
            y = h10.keyed_sr_1_8_7(
                target_mc,
                seed=seed + trial * 0x9E3779B9,
                row_ids=mc_rids,
                depth=depth,
                col_offset=0,
                kbits=16,
                stream=stream,
                out="f32",
                mixer=mixer,
            )
            acc_f64 += y.astype(np.float64)
        mc_ms = (time.perf_counter() - t_mc) * 1000.0
        mc_mean_f64 = acc_f64 / float(n_trials)
        err_f64 = dir_sign * (mc_mean_f64 - target_mc.astype(np.float64))
        mean_bias = float(np.mean(err_f64))
        rel_bias = mean_bias / mean_true_delta
        # Theoretical SE of mean across mc_rows*mc_cols*n_trials independent draws with Var = 0.4*0.6*ulp^2
        theo_var = float(np.mean(0.4 * 0.6 * (ulp_mc.astype(np.float64) ** 2)))
        theo_se = float(np.sqrt(theo_var / (mc_rows * mc_cols * n_trials)))
        z_score = mean_bias / theo_se

        mc_summary[mixer] = {
            "n_elements": mc_rows * mc_cols,
            "n_trials": n_trials,
            "total_mc_draws": mc_rows * mc_cols * n_trials,
            "mean_true_delta": mean_true_delta,
            "mean_empirical_bias": mean_bias,
            "relative_bias_pct": round(rel_bias * 100.0, 4),
            "z_score": round(z_score, 4),
            "mc_cpu_ms": round(mc_ms, 2),
        }

    return {
        "projection_shape": [rows, cols],
        "stateful_rng_divergence": stateful_divergence,
        "h10_keyed_sr": h10_results,
        "monte_carlo_0_4_ulp_unbiasedness": {
            "rtn_erased_fraction": rtn_erased_fraction,
            "rtn_relative_bias_pct": round(rtn_rel_bias * 100.0, 4),
            "h10_exact_bias_max_abs": exact_bias_max_abs,
            "mixers": mc_summary,
        },
        "h10_sram_bytes": int(h10.sram_bytes()),
    }


def test_h10_m8fast_sharding_and_unbiasedness() -> None:
    res = run_h10_m8fast_benchmark()

    # (a) Stateful RNG SR diverges across TP=1 vs TP=2 vs TP=4 row/col sharding (>0% mismatches)
    sd = res["stateful_rng_divergence"]
    assert sd["tp2_row_mismatch_pct"] > 5.0
    assert sd["tp4_row_mismatch_pct"] > 5.0
    assert sd["tp2_col_mismatch_pct"] > 5.0
    assert sd["tp4_col_mismatch_pct"] > 5.0

    # (b) THM-H10 Philox-10 & splitmix1 achieve 0/N bit mismatches across TP=1/2/4 & compaction
    for mixer in ("philox", "splitmix1"):
        mr = res["h10_keyed_sr"][mixer]
        assert mr["tp2_row_mismatches"] == 0
        assert mr["tp4_row_mismatches"] == 0
        assert mr["tp2_col_mismatches"] == 0
        assert mr["tp4_col_mismatches"] == 0
        assert mr["compaction_shuffle_mismatches"] == 0
        assert mr["bitwise_identical_all"] is True

    # (c) Unbiased expectation vs BF16 RTN erasing 100% of ~0.4 ULP deltas
    mc = res["monte_carlo_0_4_ulp_unbiasedness"]
    assert mc["rtn_erased_fraction"] == 1.0
    assert abs(mc["rtn_relative_bias_pct"] + 100.0) < 1e-6
    assert mc["h10_exact_bias_max_abs"] == 0.0
    for mixer in ("philox", "splitmix1"):
        mstat = mc["mixers"][mixer]
        assert abs(mstat["relative_bias_pct"]) < 1.0
        assert abs(mstat["z_score"]) < 3.5


if __name__ == "__main__":
    import json

    out = run_h10_m8fast_benchmark()
    print(json.dumps(out, indent=2))
