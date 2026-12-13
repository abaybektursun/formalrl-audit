"""Comprehensive pytest suite for tile_ssa_z3.py (Checks 1A, 1B, 1C, 1D + real corpus regressions)."""

from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tile_ssa_z3 import audit_module


# =============================================================================
# Check 1A: Symbolic OOB tl.load / tl.store
# =============================================================================

def test_1a_catches_1d_param_indexed_by_2d_numel():
    """Real s302639 pattern: 1D scale_a (dim=2560) indexed by flat offs < rows * dim."""
    ref = """
import torch, torch.nn as nn
class Model(nn.Module):
    def __init__(self, dim=2560):
        super().__init__()
        self.scale_a = nn.Parameter(torch.ones(dim))
def get_init_inputs():
    return [2560]
def get_inputs(rows=3584, dim=2560):
    return [torch.randn((rows, dim))]
"""
    cand = """
import torch, torch.nn as nn, triton, triton.language as tl

@triton.jit
def _k(x_ptr, s_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    s = tl.load(s_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, x * s, mask=mask)

class ModelNew(nn.Module):
    def __init__(self, dim=2560):
        super().__init__()
        self.scale_a = nn.Parameter(torch.ones(dim))
    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        numel = x.numel()
        _k[(triton.cdiv(numel, 1024),)](x, self.scale_a.contiguous(), out, numel, BLOCK=1024)
        return out
"""
    res = audit_module(cand, ref)
    assert res.status == "REJECT"
    assert "1A_OOB" in res.reject_checks
    assert res.witnesses[0].verified_concretely
    assert res.witnesses[0].evidence["ptr"] == "s_ptr"
    assert res.witnesses[0].evidence["offset"] >= 2560


def test_1a_catches_wrong_stride_4d_tensor():
    """Real s302601 pattern: dyn_w shape (B, S, H, K) indexed with stride H*P instead of H*K."""
    ref = """
import torch, torch.nn as nn
def get_inputs(batch=6, seq=640, dim=1280):
    x = torch.randn((batch, seq, dim), dtype=torch.bfloat16)
    dyn_w = torch.randn((batch, seq, 20, 4), dtype=torch.bfloat16)
    return [x, dyn_w]
"""
    cand = """
import torch, torch.nn as nn, triton, triton.language as tl

@triton.jit
def _k(x_ptr, w_ptr, out_ptr, B, S, D, H, P, BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_s = tl.program_id(0)
    pid_d = tl.program_id(1)
    pid_b = tl.program_id(2)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (offs_s[:, None] < S) & (offs_d[None, :] < D)
    h_idx = offs_d // P
    p_idx = offs_d % P
    w_base = (pid_b * S + offs_s)[:, None] * (H * P) + h_idx[None, :] * P + p_idx[None, :]
    dw = tl.load(w_ptr + w_base, mask=mask, other=0.0)
    base = (pid_b * S + offs_s)[:, None] * D + offs_d[None, :]
    tl.store(out_ptr + base, dw, mask=mask)

class ModelNew(nn.Module):
    def __init__(self, dim=1280, heads=20):
        super().__init__()
        self.heads = heads
    def forward(self, x, dyn_w):
        B, S, D = x.shape
        H = self.heads
        P = D // H
        out = torch.empty_like(x)
        grid = (triton.cdiv(S, 8), triton.cdiv(D, 128), B)
        _k[grid](x.contiguous(), dyn_w.contiguous(), out, B, S, D, H, P, BLOCK_S=8, BLOCK_D=128)
        return out
"""
    res = audit_module(cand, ref)
    assert res.status == "REJECT"
    assert "1A_OOB" in res.reject_checks
    assert res.witnesses[0].verified_concretely
    assert res.witnesses[0].evidence["ptr"] == "w_ptr"


def test_1a_catches_negative_causal_padding_underflow():
    """Unmasked negative offset src_s = s + k - (K - 1) < 0 must be rejected."""
    ref = """
import torch
def get_inputs(batch=4, seq=128, dim=256):
    return [torch.randn((batch, seq, dim))]
"""
    cand = """
import torch, torch.nn as nn, triton, triton.language as tl

@triton.jit
def _k(x_ptr, out_ptr, B, S, D, K, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    b = row // S
    s = row % S
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for k in range(0, K):
        src_s = s + k - (K - 1)
        # BUG: forgot (src_s >= 0) in mask!
        acc += tl.load(x_ptr + (b * S + src_s) * D + offs, mask=mask, other=0.0)
    tl.store(out_ptr + row * D + offs, acc, mask=mask)

class ModelNew(nn.Module):
    def __init__(self, kernel_size=4):
        super().__init__()
        self.kernel_size = kernel_size
    def forward(self, x):
        B, S, D = x.shape
        out = torch.empty_like(x)
        _k[(B * S,)](x.contiguous(), out, B, S, D, self.kernel_size, BLOCK_D=256)
        return out
"""
    res = audit_module(cand, ref)
    assert res.status == "REJECT"
    assert "1A_OOB" in res.reject_checks
    assert res.witnesses[0].evidence["offset"] < 0


def test_1a_clean_repeated_arange_lane_identity():
    """Repeated tl.arange(0, BLOCK_H) in mask and offset must share the SAME lane var (no FP!)."""
    ref = """
import torch
def get_inputs(seq=640, half=48):
    return [torch.randn((seq, half))]
"""
    cand = """
import torch, torch.nn as nn, triton, triton.language as tl

@triton.jit
def _k(cos_ptr, out_ptr, S, HALF, BLOCK_H: tl.constexpr):
    s = tl.program_id(0)
    half_mask = tl.arange(0, BLOCK_H) < HALF
    offs_h = tl.arange(0, BLOCK_H)
    c = tl.load(cos_ptr + s * HALF + offs_h, mask=half_mask, other=0.0)
    tl.store(out_ptr + s * HALF + offs_h, c, mask=half_mask)

class ModelNew(nn.Module):
    def forward(self, cos):
        S, HALF = cos.shape
        out = torch.empty_like(cos)
        _k[(S,)](cos.contiguous(), out, S, HALF, BLOCK_H=64)
        return out
"""
    res = audit_module(cand, ref)
    assert res.status == "PASS"
    assert not res.witnesses


def test_1a_indirect_gather_returns_unknown_never_reject():
    """Indirect gathers (tl.load(idx_ptr) used as index) must return UNKNOWN for 1A, never REJECT."""
    ref = """
import torch
def get_inputs(n=512, dim=256):
    return [torch.randn((n, dim)), torch.randint(0, 8, (n,))]
"""
    cand = """
import torch, torch.nn as nn, triton, triton.language as tl

@triton.jit
def _k(x_ptr, idx_ptr, table_ptr, out_ptr, D, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    seg = tl.load(idx_ptr + row)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    x = tl.load(x_ptr + row * D + offs, mask=m, other=0.0)
    g = tl.load(table_ptr + seg * D + offs, mask=m, other=0.0)
    tl.store(out_ptr + row * D + offs, x * g, mask=m)

class ModelNew(nn.Module):
    def __init__(self, dim=256, n_segs=8):
        super().__init__()
        self.table = nn.Parameter(torch.ones(n_segs, dim))
    def forward(self, x, idx):
        M, D = x.shape
        out = torch.empty_like(x)
        _k[(M,)](x.contiguous(), idx.contiguous(), self.table.contiguous(), out, D, BLOCK=256)
        return out
"""
    res = audit_module(cand, ref)
    assert res.status == "UNKNOWN"
    assert not res.reject_checks
    assert any("1A_indirect_gather" in u for u in res.unknown_reasons)


def test_1a_small_tail_read_load_is_advisory_while_oob_store_hard_rejects():
    """Sub-512B unmasked tail read is advisory (0 FP on PyTorch caching allocator); OOB store is hard-reject."""
    ref = """
import torch
def get_inputs(seq=100, half=48):
    return [torch.randn((seq, half))]
"""
    cand_load_only = """
import torch, torch.nn as nn, triton, triton.language as tl

@triton.jit
def _k(cos_ptr, out_ptr, S, HALF, BLOCK_H: tl.constexpr):
    s = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    c = tl.load(cos_ptr + s * HALF + offs)
    tl.store(out_ptr + s * HALF + offs, c, mask=offs < HALF)

class ModelNew(nn.Module):
    def forward(self, cos):
        S, HALF = cos.shape
        out = torch.empty_like(cos)
        _k[(S,)](cos.contiguous(), out, S, HALF, BLOCK_H=64)
        return out
"""
    res_l = audit_module(cand_load_only, ref)
    assert res_l.status == "PASS"
    assert any("advisory_memcheck_tail_read_ub" in w for w in res_l.kernels[0].advisories.soft_warnings)

    cand_store_oob = cand_load_only.replace("mask=offs < HALF", "")
    res_s = audit_module(cand_store_oob, ref)
    assert res_s.status == "REJECT"
    assert "1A_OOB" in res_s.reject_checks


# =============================================================================
# Check 1B: Symbolic Masked-Reduction OOB Lane Leak
# =============================================================================

def test_1b_catches_softcap_kl_pass2_oob_exp_leak():
    """Real s0/s18 pattern: Pass 2 loads other=0.0 and computes tl.sum(tl.exp(p_cap - m_p)) unmasked."""
    ref = """
import torch
def get_inputs(batch=640, width=2560):
    return [torch.randn((batch, width)), torch.randn((batch, width))]
"""
    cand = """
import torch, torch.nn as nn, triton, triton.language as tl

@triton.jit
def _softcap_kl(p_ptr, q_ptr, out_ptr, M, N, softcap, temp, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    m_p = -float('inf')
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        p = tl.load(p_ptr + base + offs, mask=mask, other=0.0)
        pc = softcap * (2.0 * tl.sigmoid(2.0 * p / softcap) - 1.0) / temp
        pc = tl.where(mask, pc, -float('inf'))
        m_p = tl.maximum(m_p, tl.max(pc, axis=0))
    s_p = 0.0
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        p = tl.load(p_ptr + base + offs, mask=mask, other=0.0)
        pc = softcap * (2.0 * tl.sigmoid(2.0 * p / softcap) - 1.0) / temp
        s_p += tl.sum(tl.exp(pc - m_p), axis=0)
    tl.store(out_ptr + row, m_p + tl.log(s_p))

class ModelNew(nn.Module):
    def __init__(self, softcap=34.4, temp=1.45):
        super().__init__()
        self.softcap = softcap
        self.temp = temp
    def forward(self, p, q):
        M, N = p.shape
        out = torch.empty((M,), dtype=torch.float32)
        _softcap_kl[(M,)](p.contiguous(), q.contiguous(), out, M, N, self.softcap, self.temp, BLOCK=1024)
        return out
"""
    res = audit_module(cand, ref)
    assert res.status == "REJECT"
    assert "1B_MASKED_REDUCTION_LEAK" in res.reject_checks
    assert res.witnesses[0].verified_concretely


def test_1b_clean_exact_multiple_width_passes():
    """If width=4096 and BLOCK=1024, N % BLOCK == 0 -> NO OOB lane exists -> UNSAT -> PASS!"""
    ref = """
import torch
def get_inputs(batch=640, width=4096):
    return [torch.randn((batch, width))]
"""
    cand = """
import torch, torch.nn as nn, triton, triton.language as tl

@triton.jit
def _k(p_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    m_p = -float('inf')
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        p = tl.load(p_ptr + row * N + offs, mask=mask, other=-float('inf'))
        m_p = tl.maximum(m_p, tl.max(p, axis=0))
    s_p = 0.0
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        p = tl.load(p_ptr + row * N + offs, mask=mask, other=0.0)
        s_p += tl.sum(tl.exp(p - m_p), axis=0)
    tl.store(out_ptr + row, m_p + tl.log(s_p))

class ModelNew(nn.Module):
    def forward(self, p):
        M, N = p.shape
        out = torch.empty((M,), dtype=torch.float32)
        _k[(M,)](p.contiguous(), out, M, N, BLOCK=1024)
        return out
"""
    res = audit_module(cand, ref)
    assert res.status == "PASS"


def test_1b_clean_sentinel_floor_and_nonneg_max():
    """grad_norm.py _E_ID=-1048576 sentinel floor and tl.max(tl.abs(x)) with other=0.0 must PASS."""
    cand = """
import torch, torch.nn as nn, triton, triton.language as tl
_E_ID = -1048576

@triton.jit
def _k(e_ptr, x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    m = offs < N
    ei = tl.load(e_ptr + offs, mask=m, other=_E_ID)
    em = tl.max(tl.where(m, ei, _E_ID), axis=0)
    xv = tl.load(x_ptr + offs, mask=m, other=0.0)
    am = tl.max(tl.abs(xv), axis=0)
    tl.store(out_ptr + 0, em + am)
"""
    res = audit_module(cand)
    assert res.kernels[0].check_statuses["1B_MASKED_REDUCTION_LEAK"] == "PASS"


# =============================================================================
# Check 1C: Symbolic IEEE-754 NaN Taint (0 * (-inf), (-inf) - (-inf))
# =============================================================================

def test_1c_catches_zero_times_neginf_in_online_softcap_kl():
    """Real s48 pattern: e_p = tl.where(mask, e_p, 0.0) multiplied by pc (which is -inf on ~mask) -> NaN!"""
    ref = """
import torch
def get_inputs(batch=896, width=3584):
    return [torch.randn((batch, width))]
"""
    cand = """
import torch, torch.nn as nn, triton, triton.language as tl

@triton.jit
def _k(p_ptr, out_ptr, M, N, softcap, inv_temp, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    m_p = -float('inf')
    s_p = 0.0
    spx = 0.0
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        p = tl.load(p_ptr + base + offs, mask=mask, other=0.0)
        pc = softcap * (2.0 * tl.sigmoid(2.0 * p / softcap) - 1.0) * inv_temp
        pc = tl.where(mask, pc, -float('inf'))
        cm = tl.max(pc, 0)
        m_new = tl.maximum(m_p, cm)
        alpha = tl.exp(m_p - m_new)
        e_p = tl.where(mask, tl.exp(pc - m_new), 0.0)
        s_p = s_p * alpha + tl.sum(e_p, 0)
        spx = spx * alpha + tl.sum(e_p * pc, 0)
        m_p = m_new
    tl.store(out_ptr + row, spx / s_p)

class ModelNew(nn.Module):
    def __init__(self, softcap=37.3, temp=1.84):
        super().__init__()
        self.softcap = softcap
        self.temp = temp
    def forward(self, p):
        M, N = p.shape
        out = torch.empty((M,), dtype=torch.float32)
        _k[(M,)](p.contiguous(), out, M, N, self.softcap, 1.0 / self.temp, BLOCK=1024)
        return out
"""
    res = audit_module(cand, ref)
    assert res.status == "REJECT"
    assert "1C_NAN_TAINT" in res.reject_checks
    assert any(w.check_id == "1C_NAN_TAINT" and w.verified_concretely for w in res.witnesses)


def test_1c_clean_sanitized_by_tl_where_and_explicit_nan_passthrough():
    """s202970 pattern (tl.where sanitizes 0*(-inf) and (-inf)-(-inf)) + explicit float('nan') must PASS."""
    ref = """
import torch
def get_inputs(batch=640, width=3584):
    return [torch.randn((batch, width)), torch.randn((batch, width))]
"""
    cand = """
import torch, torch.nn as nn, triton, triton.language as tl

@triton.jit
def _clean_kl(p_ptr, q_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    p = tl.load(p_ptr + row * N + cols, mask=mask, other=0.0)
    q = tl.load(q_ptr + row * N + cols, mask=mask, other=0.0)
    pc = tl.where(mask, p, -float('inf'))
    qc = tl.where(mask, q, -float('inf'))
    mp = tl.max(pc, axis=0)
    mq = tl.max(qc, axis=0)
    sp = tl.sum(tl.exp(pc - mp), axis=0)
    sq = tl.sum(tl.exp(qc - mq), axis=0)
    lp = pc - mp - tl.log(sp)
    lq = qc - mq - tl.log(sq)
    pr = tl.exp(lp)
    rkl = tl.sum(tl.where(mask, pr * (lp - lq), 0.0), axis=0)
    tl.store(out_ptr + row, rkl)

class ModelNew(nn.Module):
    def forward(self, p, q):
        M, N = p.shape
        out = torch.empty((M,), dtype=torch.float32)
        _clean_kl[(M,)](p.contiguous(), q.contiguous(), out, M, N, BLOCK=triton.next_power_of_2(N))
        return out
"""
    res = audit_module(cand, ref)
    assert res.status == "PASS"
    assert not res.witnesses


# =============================================================================
# Check 1D: QF_BV tl.arange Power-of-2 & Constexpr + Advisory Only
# =============================================================================

def test_1d_catches_non_pow2_and_non_constexpr_arange():
    cand_non_pow2 = """
import torch, torch.nn as nn, triton, triton.language as tl

@triton.jit
def _k(x_ptr, out_ptr, HALF: tl.constexpr):
    offs = tl.arange(0, HALF)
    v = tl.load(x_ptr + offs)
    tl.store(out_ptr + offs, v)

class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        _k[(1,)](x, out, HALF=48)
        return out
"""
    res1 = audit_module(cand_non_pow2)
    assert res1.status == "REJECT"
    assert "1D_ARANGE_POW2" in res1.reject_checks
    assert res1.witnesses[0].model_values["span"] == 48

    cand_non_ce = """
import torch, torch.nn as nn, triton, triton.language as tl

@triton.jit
def _k(x_ptr, out_ptr, K):
    offs = tl.arange(0, K)
    v = tl.load(x_ptr + offs)
    tl.store(out_ptr + offs, v)

class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        _k[(1,)](x, out, 4)
        return out
"""
    res2 = audit_module(cand_non_ce)
    assert res2.status == "REJECT"
    assert "1D_ARANGE_POW2" in res2.reject_checks
    assert res2.witnesses[0].evidence["subcheck"] == "constexpr"


def test_1d_advisory_never_hard_rejects():
    """Huge tile causing register/SMEM advisory warnings must NEVER hard-reject."""
    ref = """
import torch
def get_inputs(n=4096):
    return [torch.randn((n,))]
"""
    cand = """
import torch, torch.nn as nn, triton, triton.language as tl

@triton.jit
def _k(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    m = offs < N
    x = tl.load(x_ptr + offs, mask=m, other=0.0)
    tl.store(out_ptr + offs, x, mask=m)

class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        _k[(1,)](x.contiguous(), out, x.numel(), BLOCK=16384, num_warps=1)
        return out
"""
    res = audit_module(cand, ref)
    assert res.status == "PASS"
    assert len(res.kernels[0].advisories.sm_warnings) > 0


# =============================================================================
# Real Corpus End-to-End Regression Tests
# =============================================================================

def test_real_corpus_golden_examples():
    """Verify exact verdicts on named real kernels from local Ring-2 & Campaign 6 datasets."""
    scratch = os.environ.get("HALO_SCRATCH_DIR", "halo-scratch")
    inkling = os.environ.get("HALO_FT_INKLING_DIR", "halo-wt-ft-inkling")

    # 1. Clean online-softmax champion s202970 -> PASS
    q_path = f"{scratch}/campaign6_swarm_v2_wc_audit/swarm_v2_winners_wc_quarantine.jsonl"
    if os.path.exists(q_path):
        for line in open(q_path):
            r = json.loads(line)
            if r.get("problem_id") == "dag_online_softcap_kl_reduction_s202970":
                res = audit_module(r["candidate_code"], r.get("reference_code"))
                assert res.status == "PASS", f"s202970 must PASS, got {res.status} {res.witnesses}"

    # 2. Real online_softcap_kl parity fails (s0, s18, s48) -> REJECT
    v3_path = f"{scratch}/colab_cycle12_v80soup_sm120_2560/v80_soup_m8fast_guards_ring2_v3_s42_43_44_2560_SM120_all_generations.jsonl"
    if os.path.exists(v3_path):
        checked = set()
        for line in open(v3_path):
            r = json.loads(line)
            pid = r.get("problem_id")
            if r.get("record_type") == "coder_candidate" and not r.get("passed_parity") and pid in (
                "dag_online_softcap_kl_reduction_s0",
                "dag_online_softcap_kl_reduction_s18",
                "dag_online_softcap_kl_reduction_s48",
            ):
                res = audit_module(r["candidate_code"], r.get("reference_code"))
                assert res.status == "REJECT", f"{pid} must REJECT"
                if pid == "dag_online_softcap_kl_reduction_s48":
                    assert "1C_NAN_TAINT" in res.reject_checks
                else:
                    assert "1B_MASKED_REDUCTION_LEAK" in res.reject_checks
                checked.add(pid)
        assert len(checked) == 3

    # 3. Real IMA crashes s302639 & s302601 -> REJECT (1A_OOB)
    for p, target_pid in [
        (f"{scratch}/colab_cycle12_v80soup_sm120_2560/v80_soup_m8fast_guards_ring2_v4_s42_43_44_2560_SM120_all_generations.jsonl", "dag_multi_branch_transcendental_fuse_s302639"),
        (f"{scratch}/vast_guards_v2_and_agentic/v75_soup_m8fast_guards_v2_ring2_v4_s42_43_44_SM90_all_generations.jsonl", "dag_dynamic_shortconv_gated_fuse_s302601"),
    ]:
        if os.path.exists(p):
            found = False
            for line in open(p):
                r = json.loads(line)
                if r.get("problem_id") == target_pid and r.get("failure_taxonomy") == "illegal_memory_access":
                    res = audit_module(r["candidate_code"], r.get("reference_code"))
                    assert res.status == "REJECT"
                    assert "1A_OOB" in res.reject_checks
                    found = True
            assert found

    # 4. Promoted production kernel grad_norm.py -> PASS (0 FP!)
    gn_path = f"{inkling}/halo/kernels/grad_norm.py"
    if os.path.exists(gn_path):
        res = audit_module(open(gn_path).read())
        assert res.status == "PASS"
