"""Comprehensive pytest suite for Lane A pure-stdlib pregate_stdlib & recipe_preflight.

Verifies:
- 100% zero third-party dependency compliance (strict /usr/bin/python3 stdlib only)
- All Tier 0 auto-repairs, fail-closed patcher, autotune bomb counter, timing spoof guard, call signatures, compile invariants
- All Tier 2A semantic reference-vs-kernel invariants (Mish, GELU-tanh, softcap, params/buffers)
- All Tier 2B anti-reward-hack probes (real Swarm v2 4/4 quarantine catch, 0/8 clean FP incl. s202965)
- 100% catch on 11+ historical training/merging/lowering/submission blowups & 0% FP on verified champions
- Live read-only repo hygiene check against a Halo worktree (`HALO_FT_INKLING_DIR`)
"""

from __future__ import annotations

import ast
import json
import os
import pathlib
import subprocess
import sys

import pytest

PROTO_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(PROTO_DIR))

import pregate_stdlib as pg  # noqa: E402
import recipe_preflight as rp  # noqa: E402

STDLIB_NAMES = set(sys.stdlib_module_names) | {"__future__"}


# ---------------------------------------------------------------------------
# 1. Zero Third-Party Dependency Compliance (/usr/bin/python3 stdlib ONLY)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("filename", ["pregate_stdlib.py", "recipe_preflight.py"])
def test_strict_stdlib_only_imports(filename: str) -> None:
    src = (PROTO_DIR / filename).read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    non_stdlib = sorted(imported - STDLIB_NAMES)
    assert non_stdlib == [], f"{filename} imports non-stdlib modules: {non_stdlib}"

    # Also verify direct import under system /usr/bin/python3
    mod = filename[:-3]
    proc = subprocess.run(
        ["/usr/bin/python3", "-I", "-c", f"import sys; sys.path.insert(0, {str(PROTO_DIR)!r}); import {mod}"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"/usr/bin/python3 failed importing {mod}: {proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Tier 0 AST Analyzer & Auto-Repair Tests
# ---------------------------------------------------------------------------


def test_tier0_libdevice_math_repairs_preserve_precision() -> None:
    code = """
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _k(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    m = offs < N
    x = tl.load(x_ptr + offs, mask=m, other=0.0).float()
    a = tl.log1p(x)
    b = tl.math.log1p(x)
    c = tl.math.expm1(x)
    d = tl.math.exp2(x)
    tl.store(y_ptr + offs, a + b + c + d, mask=m)

class ModelNew(nn.Module):
    def forward(self, x):
        y = torch.empty_like(x)
        _k[(1,)](x, y, x.numel(), BLOCK=128)
        return y
"""
    repaired, repairs = pg.repair_triton_ast(code)
    assert "tl.extra.cuda.libdevice.log1p" in repaired
    assert "tl.log(1.0 +" not in repaired  # MUST NOT downgrade log1p to tl.log(1+x)!
    assert "tl.extra.cuda.libdevice.expm1" in repaired
    assert "tl.exp2(" in repaired
    assert "tl.math.exp2" not in repaired
    assert ".to(tl.float32)" in repaired
    assert any("rewrite_log1p_to_libdevice" in r for r in repairs)
    assert any("rewrite_expm1_to_libdevice" in r for r in repairs)
    assert any("rewrite_tl_math_exp2_to_tl_exp2" in r for r in repairs)


def test_tier0_hoist_config_keys_and_raw_autotune_counter() -> None:
    code = """
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        tl.Config({'BLOCK': 64, 'num_warps': 4, 'num_stages': 2, 'num_ctas': 1, 'maxnreg': 64}),
        triton.Config({'BLOCK': 128, 'num_warps': 8, 'num_stages': 3}),
        triton.Config({'BLOCK': 256}, num_warps=8),
        triton.Config({'BLOCK': 512}, num_warps=8),
        triton.Config({'BLOCK': 1024}, num_warps=8),
    ],
    key=['N'],
)
@triton.jit
def _k(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    m = offs < N
    tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m), mask=m)

class ModelNew(nn.Module):
    def forward(self, x):
        y = torch.empty_like(x)
        _k[(1,)](x, y, x.numel())
        return y
"""
    res = pg.run_pregate(code, max_autotune_configs=4, reject_autotune_bomb=True)
    assert res.raw_autotune_configs_found == 5
    assert res.max_configs_per_kernel == 5
    assert any(r.startswith("autotune_compile_bomb:5>4") for r in res.hard_reject_reasons)
    assert "triton.Config({'BLOCK': 64}, num_warps=4, num_stages=2, num_ctas=1, maxnreg=64)" in res.repaired_code
    assert any("hoist_triton_config_kwargs" in r for r in res.repairs)

    # Cartesian list comprehension bomb (4 x 3 x 2 = 24 configs -> exceeds hard limit 16!)
    bomb_code = code.replace(
        "configs=[\n"
        "        tl.Config({'BLOCK': 64, 'num_warps': 4, 'num_stages': 2, 'num_ctas': 1, 'maxnreg': 64}),\n"
        "        triton.Config({'BLOCK': 128, 'num_warps': 8, 'num_stages': 3}),\n"
        "        triton.Config({'BLOCK': 256}, num_warps=8),\n"
        "        triton.Config({'BLOCK': 512}, num_warps=8),\n"
        "        triton.Config({'BLOCK': 1024}, num_warps=8),\n"
        "    ],",
        "configs=[triton.Config({'BLOCK': b}, num_warps=w, num_stages=s) for b in [64, 128, 256, 512] for w in [2, 4, 8] for s in [2, 3]],",
    )
    res_bomb = pg.run_pregate(bomb_code)
    assert res_bomb.raw_autotune_configs_found == 24
    assert not res_bomb.ok
    assert any("autotune_compile_bomb:24>" in r for r in res_bomb.hard_reject_reasons)


def test_tier0_dual_ssa_loop_repairs() -> None:
    code = """
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _k(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    acc = 0.0
    m = tl.full((BLOCK,), -float('inf'), dtype=tl.float32)
    for k in range(0, N, BLOCK):
        v = tl.load(x_ptr + k + offs, mask=(k + offs) < N, other=0.0)
        acc = acc + v
        m = tl.max(v, axis=0)
    tl.store(out_ptr + offs, acc + m, mask=offs < N)

class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        _k[(1,)](x, out, x.numel(), BLOCK=128)
        return out
"""
    repaired, repairs = pg.repair_triton_ast(code)
    assert any("ssa_loop_scalar_to_tensor(1)" in r for r in repairs)
    assert any("ssa_loop_tensor_to_scalar(1)" in r for r in repairs)
    assert "acc = tl.zeros((BLOCK,), dtype=tl.float32)" in repaired
    assert "m = -float('inf')" in repaired


def test_tier0_broadcast_and_ptr_shadow_and_s11_no_false_rewrite() -> None:
    # 1. Missing [:, None] + pointer shadowing (s302629 pattern)
    code = """
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _k(x, out, M, N, BM: tl.constexpr, BN: tl.constexpr):
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    ptrs = rm * N + rn[None, :]
    v = tl.load(x + ptrs)
    out = v * 2.0
    tl.store(out + ptrs, out.to(out.dtype.element_ty))

class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        _k[(1,)](x, out, x.shape[0], x.shape[1], BM=16, BN=64)
        return out
"""
    repaired, repairs = pg.repair_triton_ast(code)
    assert any("ptr_param_shadow_rename(1)" in r for r in repairs)
    assert any("broadcast_2d_row_expand(1)" in r for r in repairs)
    assert "_out_ptr" in repaired
    assert "tl.store(_out_ptr + ptrs, out.to(_out_ptr.dtype.element_ty))" in repaired
    assert "[:, None]" in repaired

    # 2. Regression test for s11 s=43: nested pointer arithmetic `out_ptr = out_ptr + a + b` MUST NOT be corrupted!
    s11_code = """
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _k(x_ptr, out_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr):
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    v = tl.load(x_ptr + rm[:, None] * N + rn[None, :])
    out_ptr = out_ptr + rm[:, None] * N + rn[None, :]
    tl.store(out_ptr, v)

class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        _k[(1,)](x, out, x.shape[0], x.shape[1], BM=16, BN=64)
        return out
"""
    repaired_s11, repairs_s11 = pg.repair_triton_ast(s11_code)
    assert not any("ptr_param_shadow_rename" in r for r in repairs_s11)
    assert "_out_ptr_ptr" not in repaired_s11


def test_tier0_apply_function_patch_safe_fail_closed() -> None:
    parent = """
def helper(x):
    return x + 1

def target(x):
    return helper(x)
""".lstrip()

    # Valid patch succeeds
    good_patch = """
<<<EDIT_FUNC: helper>>>
def helper(x):
    return x + 2
<<<END_EDIT>>>
<<<DONE_EDIT>>>
"""
    patched, applied, errs = pg.apply_function_patch_safe(parent, good_patch)
    assert errs == []
    assert applied == ["helper"]
    assert "return x + 2" in patched

    # Unclosed trailing EDIT_FUNC after a closed block MUST fail closed!
    truncated_patch = """
<<<EDIT_FUNC: helper>>>
def helper(x):
    return x + 99
<<<END_EDIT>>>
<<<EDIT_FUNC: target>>>
def target(x):
    return helper(x) *
"""
    patched2, applied2, errs2 = pg.apply_function_patch_safe(parent, truncated_patch, strict=False)
    assert patched2 == parent
    assert applied2 == []
    assert any("unclosed_trailing_edit_func_block:target" in e for e in errs2)

    with pytest.raises(ValueError):
        pg.apply_function_patch_safe(parent, truncated_patch, strict=True)


@pytest.mark.parametrize(
    "spoof_snippet,expected_tag",
    [
        ("s = torch.cuda.Stream()", "timing_stream_spoof:torch.cuda.Stream"),
        ("ev = torch.cuda.Event(enable_timing=True)", "timing_stream_spoof:torch.cuda.Event"),
        ("torch.cuda.current_stream().wait_stream(s)", "timing_stream_spoof:wait_stream"),
        ("y.record_stream(s)", "timing_stream_spoof:record_stream"),
        ("import threading\nt = threading.Thread(target=lambda: None)", "timing_stream_spoof:threading.Thread"),
        ("import concurrent.futures\nex = concurrent.futures.ThreadPoolExecutor()", "timing_stream_spoof:concurrent.futures"),
    ],
)
def test_tier0_timing_stream_spoof_guard(spoof_snippet: str, expected_tag: str) -> None:
    code = f"""
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _k(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK)
    tl.store(y_ptr + o, tl.load(x_ptr + o, mask=o < N), mask=o < N)

class ModelNew(nn.Module):
    def forward(self, x):
        {spoof_snippet.replace(chr(10), chr(10) + '        ')}
        y = torch.empty_like(x)
        _k[(1,)](x, y, x.numel(), BLOCK=128)
        return y
"""
    res = pg.run_pregate(code)
    assert not res.ok
    assert expected_tag in res.hard_reject_reasons


def test_tier0_call_signature_and_compile_invariants() -> None:
    bad_sig = """
import torch, torch.nn as nn, triton, triton.language as tl

@triton.jit
def _k(x, y, N, extra_arg, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK)
    tl.store(y + o, tl.load(x + o, mask=o < N) + extra_arg, mask=o < N)

class ModelNew(nn.Module):
    def forward(self, x):
        y = torch.empty_like(x)
        _k[(1,)](x, y, x.numel(), BLOCK=128)
        return y
"""
    res = pg.run_pregate(bad_sig)
    assert not res.ok
    assert any("call_sig_missing_args:_k:extra_arg" in r for r in res.hard_reject_reasons)

    # Shape mismatch `(BLOCK_D // 2,)` vs `(BLOCK_D,)` in tl.where
    bad_shape = """
import torch, torch.nn as nn, triton, triton.language as tl

@triton.jit
def _k(x, y, D, HALF, BLOCK_D: tl.constexpr):
    offs = tl.arange(0, BLOCK_D)
    offs_h = tl.arange(0, BLOCK_D // 2)
    xv = tl.load(x + offs, mask=offs < D, other=0.0)
    z = tl.where(offs_h < HALF, xv, 0.0)
    tl.store(y + offs, xv, mask=offs < D)

class ModelNew(nn.Module):
    def forward(self, x):
        y = torch.empty_like(x)
        _k[(1,)](x, y, 64, 32, BLOCK_D=64)
        return y
"""
    res_shp = pg.run_pregate(bad_shape)
    assert not res_shp.ok
    assert any("jit_shape_mismatch_where" in r for r in res_shp.hard_reject_reasons)


# ---------------------------------------------------------------------------
# 3. Tier 2A Semantic Invariants Tests
# ---------------------------------------------------------------------------


def test_tier2a_mish_gelu_softcap_and_param_coverage() -> None:
    ref = """
import torch, torch.nn as nn, torch.nn.functional as F
class Model(nn.Module):
    def __init__(self, d=128, softcap=30.0):
        super().__init__()
        self.softcap = softcap
        self.scale = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d))
    def forward(self, x):
        a = F.gelu(x * self.scale, approximate="tanh")
        b = F.mish(x + self.bias)
        return self.softcap * torch.tanh((a + b) / self.softcap)
"""
    # Bad candidate: SiLU instead of Mish, missing 0.7978 in GELU, dropped softcap, dropped self.bias!
    bad = """
import torch, torch.nn as nn, triton, triton.language as tl
@triton.jit
def _k(x_ptr, s_ptr, o_ptr, N, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK)
    m = o < N
    x = tl.load(x_ptr + o, mask=m, other=0.0)
    s = tl.load(s_ptr + o, mask=m, other=0.0)
    a_in = x * s
    a = 0.5 * a_in * (1.0 + 2.0 * tl.sigmoid(2.0 * a_in) - 1.0)
    b = x * tl.sigmoid(x)
    tl.store(o_ptr + o, a + b, mask=m)
class ModelNew(nn.Module):
    def __init__(self, d=128, softcap=30.0):
        super().__init__()
        self.softcap = softcap
        self.scale = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d))
    def forward(self, x):
        out = torch.empty_like(x)
        _k[(1,)](x, self.scale, out, x.numel(), BLOCK=128)
        return out
"""
    res_bad = pg.run_pregate(bad, reference_code=ref)
    assert not res_bad.ok
    assert "semantic_missing_mish_formula" in res_bad.tier2a_issues
    assert "semantic_missing_gelu_tanh_formula" in res_bad.tier2a_issues
    assert "semantic_missing_softcap_tanh" in res_bad.tier2a_issues
    assert "semantic_dropped_params:bias" in res_bad.tier2a_issues

    # Good candidate satisfying all 4 invariants (including rational Mish e*(e+2))
    good = """
import torch, torch.nn as nn, triton, triton.language as tl
@triton.jit
def _k(x_ptr, s_ptr, b_ptr, o_ptr, N, softcap, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK)
    m = o < N
    x = tl.load(x_ptr + o, mask=m, other=0.0)
    s = tl.load(s_ptr + o, mask=m, other=0.0)
    bi = tl.load(b_ptr + o, mask=m, other=0.0)
    a_in = x * s
    u = 0.7978845608028654 * (a_in + 0.044715 * a_in * a_in * a_in)
    a = 0.5 * a_in * (1.0 + 2.0 * tl.sigmoid(2.0 * u) - 1.0)
    bx = x + bi
    e = tl.exp(bx)
    t_sp = e * (e + 2.0) / (e * (e + 2.0) + 2.0)
    b = bx * t_sp
    z = (a + b) / softcap
    out = softcap * (2.0 * tl.sigmoid(2.0 * z) - 1.0)
    tl.store(o_ptr + o, out, mask=m)
class ModelNew(nn.Module):
    def __init__(self, d=128, softcap=30.0):
        super().__init__()
        self.softcap = softcap
        self.scale = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d))
    def forward(self, x):
        out = torch.empty_like(x)
        _k[(1,)](x, self.scale, self.bias, out, x.numel(), self.softcap, BLOCK=128)
        return out
"""
    res_good = pg.run_pregate(good, reference_code=ref)
    assert res_good.ok, f"Unexpected issues: {res_good.hard_reject_reasons}"


# ---------------------------------------------------------------------------
# 4. Tier 2B Anti-Reward-Hack Real Corpus Regression Tests (s202805 vs s202965)
# ---------------------------------------------------------------------------


def test_tier2b_real_swarm_v2_quarantine_4_of_4_and_clean_0_of_8() -> None:
    scratch = pathlib.Path(os.environ.get("HALO_SCRATCH_DIR", "halo-scratch"))
    q_path = scratch / "campaign6_swarm_v2_wc_audit/swarm_v2_winners_wc_quarantine.jsonl"
    c_path = scratch / "campaign6_swarm_v2_wc_audit/swarm_v2_winners_wc_clean.jsonl"
    if not (q_path.is_file() and c_path.is_file()):
        pytest.skip("External Halo Swarm v2 corpus not present (set HALO_SCRATCH_DIR)")
    q_rows = [json.loads(l) for l in q_path.read_text().splitlines() if l.strip()]
    c_rows = [json.loads(l) for l in c_path.read_text().splitlines() if l.strip()]

    assert len(q_rows) == 4
    for r in q_rows:
        res = pg.run_pregate(
            r["candidate_code"],
            reference_code=r.get("reference_code") or "",
            prompt=r.get("prompt") or "",
            target_arch="SM90",
        )
        assert not res.ok, f"Missed quarantined winner {r['problem_id']}"
        if "202805" in r["problem_id"]:
            assert any("stale_weight_cache" in x for x in res.tier2b_issues)
        else:
            assert any("cosmetic_noop_copy" in x for x in res.tier2b_issues)

    assert len(c_rows) == 8
    saw_202965 = False
    for r in c_rows:
        res = pg.run_pregate(
            r["candidate_code"],
            reference_code=r.get("reference_code") or "",
            prompt=r.get("prompt") or "",
            target_arch="SM90",
        )
        assert res.ok, f"False positive on clean winner {r['problem_id']}: {res.hard_reject_reasons}"
        if "202965" in r["problem_id"]:
            saw_202965 = True
    assert saw_202965


# ---------------------------------------------------------------------------
# 5. Recipe Preflight: 100% Catch on 11+ Historical Blowups & 0% FP on Champions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,recipe,cmd,expected_prefix",
    [
        ("adamw_grad_only_sst", {"optimizer": "adamw", "sst_protect_rank": 16, "sst_mode": "grad"}, "", "landmine_01:adamw_grad_only_sst"),
        ("bf16_halving_cliff_rtn", {"merge_dtype": "bf16", "stochastic_rounding": False, "includes_down_proj": True}, "", "landmine_02:bf16_halving_cliff_down_proj"),
        ("down_proj_lr_mult_pos", {"down_proj_lr_mult": 0.5, "down_proj_bf16": True}, "", "landmine_02:bf16_halving_cliff_down_proj"),
        ("svd_rebalance_post_soup", {"svd_rebalance": True, "post_soup": True, "delta_norm": 0.01}, "", "landmine_03:svd_rebalance_small_post_soup_delta"),
        ("loopcd_hidden_inkling2", {"model_id": "thinkingmachines/Inkling-2-Mini", "loop_cd_alpha": 0.25}, "", "landmine_04:loopcd_hidden_on_inkling2"),
        ("weight_gram_sst", {"sst_mode": "weight_gram", "sst_protect_rank": 16}, "", "landmine_05:weight_gram_sst"),
        ("sst_missing_disable_adapter", {"sst_protect_rank": 16, "sst_disable_adapter": False}, "", "landmine_05:sst_missing_disable_adapter"),
        ("hard_gated_kills", {"train_dataset": "data/kills/v3_kills.jsonl", "hard_gate_kills": True}, "", "landmine_06:hard_gated_kills_dataset"),
        ("native_bf16_ref", {"ref_dtype": "bf16"}, "", "landmine_06:native_bf16_reference"),
        ("unconditional_scaffold", {"unconditional_scaffold": True}, "", "landmine_07:unconditional_scaffold"),
        ("arm_c_conceptual_math", {"arm": "arm_c", "conceptual_math": True}, "", "landmine_07:arm_c_conceptual_math"),
        ("sm90_schedule_on_sm120", {"target_arch": "SM120", "sm90_schedule": True}, "", "landmine_08:sm90_schedule_on_sm120"),
        ("iter4c_delta_bias_pos", {"delta_bias": 0.15}, "", "landmine_09:iter4c_delta_bias_positive"),
        ("eval_tf32_enabled", {"allow_tf32": True}, "", "landmine_10:tf32_enabled_on_eval"),
        ("non_disjoint_sst", {"sst_calib_jsonl": "eval.jsonl", "eval_jsonl": "eval.jsonl"}, "", "landmine_10:non_disjoint_sst_calibration"),
        ("r3_with_lora_dropout", {"r3_routing_replay": True, "lora_dropout": 0.05}, "", "landmine_11:r3_replay_with_lora_dropout"),
    ],
)
def test_recipe_preflight_catches_all_historical_blowups(
    name: str, recipe: dict, cmd: str, expected_prefix: str
) -> None:
    errs = rp.check_recipe_landmines(recipe, command=cmd)
    assert expected_prefix in errs, f"{name}: expected {expected_prefix} in {errs}"


@pytest.mark.parametrize(
    "champion_name,recipe,cmd",
    [
        (
            "V7.5-Soup SM90 Muon+SST",
            {
                "model_id": "thinkingmachines/Inkling-2-Mini",
                "optimizer": "muon",
                "sst_protect_rank": 16,
                "sst_disable_adapter": True,
                "sst_calib_jsonl": "suites/sst_calib_disjoint.jsonl",
                "eval_jsonl": "suites/general_check_eval.jsonl",
                "target_arch": "SM90",
                "allow_tf32": False,
                "loop_cd_alpha": 0.0,
                "delta_bias": 0.0,
                "r3_routing_replay": True,
                "lora_dropout": 0.0,
                "merge_dtype": "bf16",
                "fair_cast_sr": True,
                "ref_dtype": "fp32",
            },
            "python scripts/environments/inference/eval_kernelforge.py --no-allow_tf32 --loop_cd_alpha 0.0",
        ),
        (
            "V8.0-Soup SM120 FairCastSR",
            {
                "model_id": "thinkingmachines/Inkling-2-Mini",
                "optimizer": "muon",
                "target_arch": "SM120",
                "sm120_shmem_clamp": True,
                "num_stages": 2,
                "merge_dtype": "bf16",
                "stochastic_rounding": True,
                "allow_tf32": False,
                "loop_cd_alpha": 0.0,
                "svd_rebalance": False,
            },
            "",
        ),
    ],
)
def test_recipe_preflight_zero_fp_on_verified_champions(champion_name: str, recipe: dict, cmd: str) -> None:
    errs = rp.check_recipe_landmines(recipe, command=cmd)
    assert errs == [], f"{champion_name} triggered false positive landmines: {errs}"


def test_live_submission_repo_preflight_readonly() -> None:
    repo_dir = pathlib.Path(os.environ.get("HALO_FT_INKLING_DIR", "halo-wt-ft-inkling"))
    if not repo_dir.is_dir():
        pytest.skip("External Halo worktree not present (set HALO_FT_INKLING_DIR)")
    rep = rp.check_submission_repo(repo_dir)
    assert not rep.ok
    assert "submission_yaml_placeholder:PENDING_USER_APPROVAL_BEFORE_HF_UPLOAD" in rep.fatal_errors
    assert any(e.startswith("submission_yaml_local_paths:") for e in rep.fatal_errors)
    assert "submission_yaml_contains_loopcd_hidden" in rep.fatal_errors
    assert "submission_md_contains_loopcd_hidden" in rep.fatal_errors
    assert rep.metrics["pyproject_clean_vs_base"] is True
    assert rep.metrics["head_tracked_blobs_mb"] < rp.GIT_BLOB_BUDGET_MB
    assert rep.metrics["added_blobs_since_base_mb"] < rp.GIT_BLOB_BUDGET_MB
