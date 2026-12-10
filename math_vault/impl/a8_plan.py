"""A8 planner (moved out of impl/a8_tiled_semisep_scan.py, which re-exports it): per-program SRAM bytes of the six
kernels and the engine / retained-state guard. Constants mirror impl/a8 (asserted equal in verify/test_thm_a8)."""
CHUNK, BN_FWD, BN_BWD, BK, SRAM_LIMIT = 128, 32, 16, 32, 192 * 1024


def sram_plan(C=CHUNK, N=128, P=64, Hg=8, bnf=BN_FWD, bnb=BN_BWD, bk=BK):
    """Per-program SRAM bytes of every kernel (bf16 operand = 2 B, binary32 = 4 B; 2-slice operands count twice)."""
    v = 4 * 4 * C
    plan = {"K1_chunk_state": 4 * N * P + 2 * 2 * bk * N + 2 * bk * P + v,
            "K2_state_passing": 2 * 4 * N * P,
            "K3_chunk_scan(q,g)": 4 * C * C + 2 * 2 * C * bk + 4 * C * bnf + 2 * 2 * C * bnf + 2 * bnf * P + 4 * C * P
            + 2 * 2 * bk * P + 2 * C * bk + v,
            "K4_bwd_local": 4 * N * P + 4 * C * N + 2 * bk * N + 2 * 2 * bk * P + 2 * C * P + 2 * 2 * N * P + v,
            "K5_costate_passing": 2 * 4 * N * P,
            "K6_chunk_bwd(q,g)": 2 * C * N + 4 * C * bnb + 2 * bnb * N + 4 * bnb * N + 4 * C * N + 4 * Hg * C
            + 2 * bnb * P + 2 * C * P + 4 * C * bnb + (4 + 2 * 2) * C * bnb + 4 * C * bnb + 4 * bnb * P
            + 2 * 2 * bk * P + 4 * bnb * bk + v}
    assert max(plan.values()) <= SRAM_LIMIT, plan
    return plan


def plan(T, H=64, P=64, G=8, N=128, batch=8, budget_bytes=4 * 2 ** 30, target_rel_err=None, chunk=CHUNK):
    """Guard: 'bf16x1' (reference MACs) unless a rel. error < 4e-3 is requested -> 'bf16x2' (2.4e-6, 1.89x MACs); retain
    boundary states iff batch*ceil(T/C)*H*N*P*4 bytes fit the budget, else recompute K1/K2 in the backward."""
    eng = "bf16x2" if (target_rel_err is not None and target_rel_err < 4e-3) else "bf16x1"
    states = batch * (-(-T // chunk)) * H * N * P * 4
    return dict(eng=eng, retain_states=bool(states <= budget_bytes), chunk=chunk, state_bytes=states)
