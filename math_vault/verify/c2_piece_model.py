"""pytest for the C2 cost-model piece (no compilation, stdlib + numpy only, < 8 s).

Covers: closed-form thresholds, dispatch-rule optimality (vs both pure strategies and vs brute force over all
assignments), zero-regression guard at N = 1024, bandwidth/workspace/wire dominance, knapsack greedy == brute force
== DP for identical item sizes (and a counterexample for unequal sizes), routing profiles, CSR bucketing,
hand-computed table spot checks.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import random
import sys
from dataclasses import replace
from fractions import Fraction as Fr

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import c2_cost_model as cm  # noqa: E402
from c2_cost_model import Params  # noqa: E402

P8, P32 = Params(s=8), Params(s=32)


# ------------------------------------------------------------------------------------------------- thresholds
def test_closed_form_thresholds_default_dims():
    for s, P in ((8, P8), (32, P32)):
        # d = M = 1024, g = 16:  N*_inf = 512 (s+1) / (16 + s);  N*_train(MF vs F) = remat * 512 (s+1) / (32 + s)
        assert cm.threshold(P, "inference", "M", "F") == Fr(512 * (s + 1), 16 + s)
        assert cm.threshold(P, "training", "MF", "F") == Fr(2 * 512 * (s + 1), 32 + s)
        assert cm.threshold(replace(P, remat=1), "training", "MF", "F") == Fr(512 * (s + 1), 32 + s)
        assert cm.threshold(P, "training", "M", "F") == math.inf            # dense cotangent never pays for s <= 160
        assert cm.threshold(P, "inference", "DQ", "F") == 16                # g / c_scale
        assert cm.threshold(P, "training", "DQ", "F") == 16                 # remat * g / (2 c_scale)
        assert cm.threshold(replace(P, remat=1), "training", "DQ", "F") == 8
    assert cm.threshold(P8, "inference") == 192 and cm.threshold(P32, "inference") == 352
    assert cm.threshold(P8, "training", "MF", "F") == Fr(1152, 5) and cm.threshold(P32, "training", "MF", "F") == 528


def test_threshold_formulas_random_dims():
    rng = random.Random(1)
    for _ in range(300):
        P = Params(d=16 * rng.randint(1, 200), M=rng.randint(8, 3000), p=rng.randint(8, 3000), s=rng.randint(1, 64),
                   remat=rng.choice((1, 2)), nu=rng.choice((1, 1, 4)), c_scale=rng.choice((1, 2)), c_dq=rng.choice((1, 2)))
        Md, lr, q = P.Md, P.lr, P.q
        cW = 2 * Md * P.s + P.c_dq * Md
        assert cm.threshold(P, "inference", "M", "F") == Fr(cW, P.nu) / (q * Md + 2 * lr)
        assert cm.threshold(P, "training", "MF", "F") == Fr(P.remat * cW) / (2 * q * Md + 2 * lr)
        den = 6 * lr - (2 - 2 * q) * Md                      # slope_F - slope_M (training)
        t = cm.threshold(P, "training", "M", "F")
        if den <= 0:
            assert t == math.inf
        else:
            assert t == Fr(P.remat * cW + 4 * P.s * Md) / den
        # the threshold really is the break-even point of the affine costs
        for mode, a in (("inference", "M"), ("training", "MF")):
            nstar = cm.threshold(P, mode, a, "F")
            lo, hi = math.floor(nstar), math.floor(nstar) + 1
            if lo >= 1:
                assert cm.flops_matrix(P, a, mode, lo) >= cm.flops_matrix(P, "F", mode, lo)
            assert cm.flops_matrix(P, a, mode, hi) < cm.flops_matrix(P, "F", mode, hi)


def test_training_dense_cotangent_never_wins_in_thin_regime():
    # M beats F in training only if  6 s (M + d) > (2 - 2/g) M d,  i.e. s > 160 for d = M = 1024, g = 16
    assert cm.threshold(Params(s=160), "training", "M", "F") == math.inf
    assert cm.threshold(Params(s=161), "training", "M", "F") != math.inf
    for s in range(1, 161):
        P = Params(s=s)
        for n in (1, 7, 100, 1024, 32768):
            assert cm.flops_matrix(P, "F", "training", n) < cm.flops_matrix(P, "M", "training", n)


def test_lambda_weighted_thresholds():
    for P in (P8, P32):
        n0 = cm.threshold(P, "inference", "M", "F")
        for lam in (1, 4, 16, 64):
            # n*(lam) = n*(0) * (1 + lam * 2 b_w / (2 s + c_dq)): extra bytes of M = write + GEMM read of the dense weight
            assert cm.threshold(P, "inference", "M", "F", lam) == n0 * (1 + Fr(lam * 2 * P.b_w, 2 * P.s + P.c_dq))
            assert cm.threshold(P, "inference", "DQ", "F", lam) == P.g * (1 + lam * 2 * P.b_w)


# ------------------------------------------------------------------------------------------------- dispatch rule
def test_dispatch_rule_equals_argmin_and_is_O1():
    for P in (P8, P32, Params(s=4, M=512, d=2048), Params(s=64, M=256, d=256), Params(s=200)):
        for mode in cm.MODES:
            for n in list(range(0, 700)) + [1023, 1024, 4096, 32768]:
                rule = cm.dispatch_rule_MF(P, mode, n)
                arg = cm.dispatch(P, mode, n, ("M", "F"))
                assert rule == arg
                if n > 0:
                    cM, cF = cm.flops_matrix(P, "M", mode, n), cm.flops_matrix(P, "F", mode, n)
                    assert (rule == "M") == (cM < cF)


def test_hybrid_never_worse_than_either_pure_strategy_random():
    rng = random.Random(7)
    for trial in range(80):
        P = Params(s=rng.choice((1, 4, 8, 16, 32, 64, 200)), M=rng.choice((256, 1024)), d=rng.choice((256, 1024, 4096)),
                   remat=rng.choice((1, 2)))
        E = rng.randint(1, 40)
        sizes = [rng.choice((0, 0, 1, 3, 17)) if rng.random() < 0.3 else rng.randint(1, 5000) for _ in range(E)]
        for mode in cm.MODES:
            hy = cm.config_costs(P, mode, sizes, "Hy")
            m, f = cm.config_costs(P, mode, sizes, "M"), cm.config_costs(P, mode, sizes, "F")
            assert hy["flops"] <= min(m["flops"], f["flops"])
            assert hy["stream_bytes"] <= m["stream_bytes"] + 1e-9
            hp = cm.config_costs(P, mode, sizes, "Hy", menu=cm.EXTENDED)
            assert hp["flops"] <= hy["flops"]


def test_hybrid_is_optimal_over_all_assignments_bruteforce():
    rng = random.Random(11)
    for trial in range(12):
        P = Params(s=rng.choice((8, 32, 200)), remat=rng.choice((1, 2)))
        for mode in cm.MODES:
            for menu, E in ((("M", "F"), 8), (cm.EXTENDED, 4)):
                sizes = [rng.choice((0, 5, 60, 150, 200, 300, 400, 600, 5000)) for _ in range(E)]
                for lam in (0, 4):
                    # per-bucket objective, scaled by g so that everything is an exact integer
                    cost = []
                    for n in sizes:
                        row = {}
                        for st in menu:
                            a_, b_ = cm.objective_coeffs(P, st, mode, lam)
                            c = (a_ + b_ * n) * P.g * 8 if n > 0 else Fr(0)
                            assert c.denominator == 1
                            row[st] = c.numerator
                        cost.append(row)
                    best = min(sum(cost[i][st] for i, st in enumerate(asg)) for asg in itertools.product(menu, repeat=E))
                    hy = [cm.dispatch(P, mode, n, menu, lam) for n in sizes]
                    assert sum(cost[i][st or menu[0]] for i, st in enumerate(hy)) == best


# ------------------------------------------------------------------------------------------------- N = 1024 guard
@pytest.mark.parametrize("s", cm.S_GRID)
@pytest.mark.parametrize("routing", cm.ROUTINGS)
def test_zero_regression_guard_at_N_1024(s, routing):
    P = Params(s=s)
    for E in cm.E_GRID:
        for K in cm.K_GRID:
            sizes = cm.buckets(routing, 1024, K, E)
            assert sum(sizes) == 1024 * K
            for mode in cm.MODES:
                m, f, hy = (cm.config_costs(P, mode, sizes, st) for st in ("M", "F", "Hy"))
                assert hy["flops"] <= m["flops"], (E, K, mode)                 # zero FLOP regression vs baseline (M)
                assert hy["flops"] <= f["flops"]
                assert hy["stream_bytes"] <= m["stream_bytes"]
                assert hy["peak_workspace_bytes"] <= m["peak_workspace_bytes"]
                if mode == "training":
                    assert hy["cotangent_state_bytes"] <= m["cotangent_state_bytes"]
                    for ps in cm.P_SHARD_GRID:
                        assert hy["wire_cotangent_scalars"][str(ps)] <= m["wire_cotangent_scalars"][str(ps)]
                    # saved state: thin strategies add only T = X A^T, a fraction n_mat*s/(2M + d + 2) of the common state
                    assert hy["saved_state_bytes"] <= m["saved_state_bytes"] * (1 + Fr(P.n_mat * s, 2 * P.M + P.d))


def test_hybrid_dominates_on_larger_N_sample():
    for (N, E, K, s, routing) in ((32768, 64, 8, 8, "uniform"), (32768, 256, 2, 32, "zipf"), (8192, 128, 4, 8, "zipf"),
                                  (4096, 64, 8, 32, "uniform"), (16384, 256, 8, 8, "zipf")):
        P = Params(s=s)
        sizes = cm.buckets(routing, N, K, E)
        for mode in cm.MODES:
            m, f, hy = (cm.config_costs(P, mode, sizes, st) for st in ("M", "F", "Hy"))
            assert hy["flops"] <= min(m["flops"], f["flops"])
    # pure F does regress against M in inference FLOPs once buckets exceed N_r* (the reason a guard is needed at all)
    sizes = cm.uniform_buckets(32768, 8, 64)
    assert cm.config_costs(P8, "inference", sizes, "F")["flops"] > cm.config_costs(P8, "inference", sizes, "M")["flops"]


# ------------------------------------------------------------------------------------------------- bytes / workspace / wire
def test_fused_always_streams_fewer_weight_bytes():
    for P in (P8, P32, replace(P8, rfo=1), replace(P32, remat=1)):
        for mode in cm.MODES:
            assert cm.byte_threshold(P, mode) == math.inf
            for tile in (None, 64, 1024):
                for n in (1, 16, 64, 65, 192, 1024, 32768):
                    for st in ("M", "MF", "DQ"):
                        assert cm.stream_bytes_matrix(P, st, mode, n, tile) > cm.stream_bytes_matrix(P, "F", mode, n, tile)
    # frozen-path ratio: (5/8 + 2 + 2) / (5/8) = 7.4 for a single pass, -> 2 / (5/8) = 3.2 for many passes
    assert (P8.code_bytes + 2 * P8.b_w * P8.Md) / P8.code_bytes == Fr(37, 5)
    assert Fr(P8.b_w * P8.Md) / P8.code_bytes == Fr(16, 5)
    assert P8.bits_per_weight == 5
    r = cm.stream_bytes_matrix(P8, "M", "inference", 1 << 20, 64) / cm.stream_bytes_matrix(P8, "F", "inference", 1 << 20, 64)
    assert abs(float(r) - 3.2) < 1e-3
    assert abs(float(cm.stream_bytes_matrix(P8, "M", "inference", 1) / cm.stream_bytes_matrix(P8, "F", "inference", 1)) - 7.095) < 1e-3
    assert cm.stream_bytes_matrix(P32, "M", "inference", 1) / cm.stream_bytes_matrix(P32, "F", "inference", 1) == Fr(19, 3)
    assert cm.stream_bytes_matrix(P32, "M", "training", 1) / cm.stream_bytes_matrix(P32, "F", "training", 1) == Fr(25, 2)


def test_workspace_fused_not_larger_than_materialised():
    for P in (P8, P32):
        for mode in cm.MODES:
            for n in (1, 8, 128, 1024, 4096, 32768):
                assert cm.workspace_bucket(P, "F", mode, n) <= cm.workspace_bucket(P, "M", mode, n)
    # boundary of the claim: n * s * b_x <= M d * b_w  (equality at n = 32768, s = 32 in inference)
    assert cm.workspace_bucket(P32, "F", "inference", 32768) == cm.workspace_bucket(P32, "M", "inference", 32768)
    assert cm.workspace_bucket(P8, "M", "inference", 8) - cm.workspace_bucket(P8, "F", "inference", 8) == 2 * 2 * 2 ** 20 - 2 * 8 * 8 * 2


def test_wire_model():
    for P in (P8, P32):
        assert Fr(cm.wire_cotangent_operator(P, "M", 4), cm.wire_cotangent_operator(P, "F", 4)) == Fr(512, P.s)
    assert cm.wire_activation(P8, 1024, 2, 2, "inference") == 1024 * 2 * 2048 // 2
    assert cm.wire_activation(P8, 1024, 8, 8, "training") == 2 * 1024 * 8 * 7 * 2048 // 8
    assert cm.wire_cotangent_operator(P8, "F", 2) * 64 == 4194304 and cm.wire_cotangent_operator(P8, "M", 2) * 64 == 268435456
    for N, K, E, ps in itertools.product((1024, 32768), cm.K_GRID, cm.E_GRID, cm.P_SHARD_GRID):
        ded, naive = cm.wire_activation_dedup_uniform(P8, N, K, E, ps, "inference"), cm.wire_activation(P8, N, K, ps, "inference")
        assert ded <= naive and ded <= N * min(K, ps - 1) * (P8.d + P8.p)
    # K = 8 on 2 shards: essentially every row touches the other shard once -> ~4x fewer scalars than pair-level shipping
    r = cm.wire_activation(P8, 1024, 8, 2, "inference") / cm.wire_activation_dedup_uniform(P8, 1024, 8, 64, 2, "inference")
    assert 3.9 < float(r) < 4.1


# ------------------------------------------------------------------------------------------------- knapsack
def test_knapsack_greedy_equals_bruteforce_and_dp_for_identical_sizes():
    rng = random.Random(3)
    for trial in range(400):
        E = rng.randint(0, 11)
        vals = [rng.choice((-5, 0, 0, 1, 2, 2, 3, 7, 7, 10, rng.randint(-20, 50))) for _ in range(E)]
        item = rng.choice((1, 3, 4096))
        budget = rng.randint(0, (E + 2) * item)
        chosen, total = cm.knapsack_greedy_equal_size(vals, item, budget)
        _, best = cm.knapsack_bruteforce(vals, [item] * E, budget)
        assert total == best
        assert len(chosen) * item <= budget and len(set(chosen)) == len(chosen)
        assert cm.knapsack_dp(vals, [item] * E, budget) == best
    for trial in range(30):                                  # larger instances: greedy vs DP
        E = rng.randint(30, 80)
        vals = [rng.randint(-100, 1000) for _ in range(E)]
        budget = rng.randint(0, E) * 7 + rng.randint(0, 6)
        assert cm.knapsack_greedy_equal_size(vals, 7, budget)[1] == cm.knapsack_dp(vals, [7] * E, budget)


def test_knapsack_greedy_by_value_fails_for_unequal_sizes():
    # documents why the identical-size hypothesis matters: one big item of value 10 vs two small ones of value 6 each
    vals, sizes, budget = [10, 6, 6], [2, 1, 1], 2
    by_value = max(range(3), key=lambda i: vals[i])
    assert vals[by_value] == 10 and cm.knapsack_dp(vals, sizes, budget) == 12 == cm.knapsack_bruteforce(vals, sizes, budget)[1]
    # ... and greedy by density fails as well: densities 3 > 2.9, but the optimum takes the big item
    vals, sizes, budget = [3, 29], [1, 10], 10
    assert cm.knapsack_dp(vals, sizes, budget) == 29 > 3


def test_hybrid_under_cap_picks_largest_buckets_above_threshold():
    rng = random.Random(5)
    for trial in range(60):
        P = Params(s=rng.choice((8, 32)), remat=1)
        mode = rng.choice(cm.MODES)
        mat = "M" if mode == "inference" else "MF"
        sizes = [rng.randint(0, 3000) for _ in range(rng.randint(1, 12))]
        item = P.n_mat * P.b_w * P.Md
        cap_items = rng.randint(0, len(sizes))
        res = cm.hybrid_under_cap(P, mode, sizes, cap_items * item + rng.randint(0, item - 1), mat)
        nstar = cm.threshold(P, mode, mat, "F")
        eligible = sorted((i for i, n in enumerate(sizes) if n > nstar), key=lambda i: (-sizes[i], i))
        expect = eligible[:cap_items]
        assert sorted(sizes[i] for i in res["materialise"]) == sorted(sizes[i] for i in expect)
        vals = [cm.materialisation_saving(P, mode, n, mat) for n in sizes]
        assert res["saving"] == cm.knapsack_bruteforce(vals, [item] * len(sizes), cap_items * item)[1]


# ------------------------------------------------------------------------------------------------- routing / bucketing
def test_routing_profiles_are_feasible():
    for N in cm.N_GRID:
        for E in cm.E_GRID:
            for K in cm.K_GRID:
                u = cm.uniform_buckets(N, K, E)
                assert set(u) == {N * K // E} and sum(u) == N * K
                z = cm.zipf_buckets(N, K, E)
                assert sum(z) == N * K and max(z) <= N and min(z) >= 0
                assert all(z[i] >= z[i + 1] for i in range(E - 1))            # non-increasing in the rank
    assert cm.zipf_buckets(1024, 2, 256)[:4] == [334, 167, 111, 84]
    assert cm.zipf_buckets(32768, 8, 64)[0] == 32768                           # cap active
    assert cm.uniform_buckets(10, 3, 4) == [8, 8, 7, 7]                        # non-divisible lengths
    loads = cm.shard_loads(cm.zipf_buckets(32768, 8, 64), 4)
    assert sum(loads) == 32768 * 8 and max(loads) / (sum(loads) / 4) < 1.02


def test_counting_sort_csr_and_scatter_equivalence():
    import numpy as np
    rng = random.Random(9)
    nrng = np.random.default_rng(9)
    for N, K, E in ((1, 1, 1), (13, 2, 5), (64, 4, 16), (200, 8, 64)):
        routes = [tuple(rng.sample(range(E), K)) for _ in range(N)]
        offsets, rows, ops = cm.counting_sort_csr(routes, E)
        assert ops == 2 * N * K + E == cm.bucketing_costs(Params(), N, K, E, "sort_csr")["index_ops"]
        assert offsets[0] == 0 and offsets[-1] == N * K
        for r in range(E):
            seg = rows[offsets[r]:offsets[r + 1]]
            assert seg == sorted(i for i in range(N) if r in routes[i])        # stable, rows ascending
        # index scatter-add == one-hot matrix reduction (the reduction the one-hot GEMM would compute)
        p = 3
        Y_tot = nrng.integers(-8, 9, size=(N * K, p)).astype(np.float64)       # integers: sums are exact in any order
        H = np.zeros((N * K, N))
        H[np.arange(N * K), rows] = 1.0
        Y_scatter = np.zeros((N, p))
        np.add.at(Y_scatter, rows, Y_tot)
        assert np.array_equal(Y_scatter, H.T @ Y_tot)
    # a single non-finite routed row poisons EVERY output row of the one-hot GEMM (0 * inf = nan) but only its own
    # destination row in the index scatter-add
    N, K, E = 6, 1, 2
    rows = [0, 2, 4, 1, 3, 5]
    Y_tot = np.ones((6, 1))
    Y_tot[0, 0] = np.inf
    H = np.zeros((6, N))
    H[np.arange(6), rows] = 1.0
    with np.errstate(invalid="ignore"):
        bad = H.T @ Y_tot
    good = np.zeros((N, 1))
    np.add.at(good, rows, Y_tot)
    assert np.isnan(bad).sum() == N - 1 and np.isfinite(good).sum() == N - 1 and np.isinf(good[0, 0])


def test_bucketing_cost_ordering():
    P = Params()
    for N in cm.N_GRID:
        for E in cm.E_GRID:
            for K in cm.K_GRID:
                srt, msk, oh, allE = (cm.bucketing_costs(P, N, K, E, m) for m in ("sort_csr", "mask_gather", "onehot_gemm", "dense_all_E_masked"))
                assert srt["index_ops"] == 2 * N * K + E < msk["index_ops"] == N * E + N * K
                assert srt["flops"] == msk["flops"] == N * K * P.p
                assert oh["flops"] == 2 * N * srt["moved_scalars"]             # 2N FLOPs per scalar the index version just moves
                op = N * K * (P.n_mat * 2 * P.Md + 2 * P.p * P.M)
                assert Fr(oh["flops"], op) == Fr(N * (P.d + P.p), P.n_mat * P.Md + P.p * P.M)   # = N / 1536 here
                assert allE["flops"] > Fr(E, K) * op
                assert srt["temp_bytes"] < oh["temp_bytes"] and srt["temp_bytes"] <= 4 * (N * K + 2 * E + 1)
    assert Fr(cm.bucketing_costs(P, 32768, 8, 256, "onehot_gemm")["flops"], 32768 * 8 * 3 * 2 * 2 ** 20) == Fr(64, 3)


# ------------------------------------------------------------------------------------------------- table spot checks
def test_table_spot_checks_hand_computed():
    Md = 1 << 20
    sizes = cm.uniform_buckets(1024, 2, 64)
    assert sizes == [32] * 64
    m = cm.config_costs(P8, "inference", sizes, "M")
    f = cm.config_costs(P8, "inference", sizes, "F")
    # M: 64 * [ 2 * (2Md(s+1) + 2*32*Md) + 2*32*p*M ];  F: 64 * [ 2 * 32 * ((2 + 1/16) Md + 2 s (M+d)) + 2*32*p*M ]
    assert m["flops"] == 64 * (2 * (18 * Md + 64 * Md) + 64 * Md) == 15300820992
    assert f["flops"] == 64 * (2 * 32 * (2162688 + 32768) + 64 * Md) == 13287555072
    assert m["stream_bytes"] == 64 * (2 * (655360 + 32768 + 2 * 2 * Md) + 2 * Md) == 759169024
    assert f["stream_bytes"] == 64 * (2 * (655360 + 32768) + 2 * Md)
    assert f["peak_workspace_bytes"] == 32 * 5 * 1024 * 2 + 2 * 32 * 8 * 2
    assert m["peak_workspace_bytes"] == 32 * 5 * 1024 * 2 + 2 * 2 * Md
    t_m = cm.config_costs(P8, "training", sizes, "M")
    t_f = cm.config_costs(P8, "training", sizes, "F")
    assert t_m["flops"] == 64 * (2 * (2 * 18 * Md + 32 * Md + 6 * 32 * Md) + 6 * 32 * Md)
    assert t_f["flops"] == 64 * (2 * 32 * ((4 + Fr(1, 8)) * Md + 6 * 16384) + 6 * 32 * Md)
    assert t_m["cotangent_state_bytes"] == 64 * 2 * Md * 4 and t_f["cotangent_state_bytes"] == 64 * 2 * 16384 * 4
    assert t_f["saved_state_bytes"] - t_m["saved_state_bytes"] == 64 * 2 * 32 * 8 * 2
    # Hy at a large uniform configuration materialises everything in inference and nothing in training
    big = cm.uniform_buckets(32768, 8, 64)
    assert cm.config_costs(P8, "inference", big, "Hy")["n_materialised_buckets"] == 64
    assert cm.config_costs(P8, "training", big, "Hy")["n_materialised_buckets"] == 0


def test_tables_json_consistent_if_present():
    path = os.path.join(HERE, "..", "benchmarks", "c2_fused", "tables.json")
    if not os.path.exists(path):
        pytest.skip("tables.json not generated")
    T = json.load(open(path))
    assert len(T["rows"]) == len(cm.S_GRID) * len(cm.ROUTINGS) * len(cm.N_GRID) * len(cm.E_GRID) * len(cm.K_GRID) == 216
    rng = random.Random(0)
    for row in rng.sample(T["rows"], 12) + [r for r in T["rows"] if r["N"] == 1024 and r["s"] == 8 and r["routing"] == "uniform"]:
        P = Params(s=row["s"])
        sizes = cm.buckets(row["routing"], row["N"], row["K"], row["E"])
        for mode in cm.MODES:
            for st in ("M", "F", "Hy"):
                fresh = cm.config_costs(P, mode, sizes, st)
                assert fresh["flops"] == row[mode][st]["flops"]
                assert fresh["peak_workspace_bytes"] == row[mode][st]["peak_workspace_bytes"]
            assert row[mode]["Hy"]["flops"] <= min(row[mode]["M"]["flops"], row[mode]["F"]["flops"])
            assert row[mode]["Hy+"]["flops"] <= row[mode]["Hy"]["flops"]
    for row in T["rows"]:                                   # the guard, over the whole stored table
        for mode in cm.MODES:
            assert row[mode]["Hy"]["flops"] <= row[mode]["M"]["flops"]
            assert row[mode]["Hy"]["flops"] <= row[mode]["F"]["flops"]
            assert row[mode]["Hy"]["stream_bytes"] <= row[mode]["M"]["stream_bytes"]
            assert row[mode]["Hy"]["peak_workspace_bytes"] <= row[mode]["M"]["peak_workspace_bytes"]


def test_kernel_results_if_present():
    path = os.path.join(HERE, "..", "benchmarks", "c2_fused", "results.json")
    if not os.path.exists(path):
        pytest.skip("benchmark results not present")
    R = json.load(open(path))
    assert R["ok"] and R["selftest_simd_vs_scalar_fixed_order"]["selftest"] == "PASS"
    v = R["verification_vs_numpy"]
    assert v["ok"]
    for c in v["cases"]:
        if c["check"] == "fused_vs_references":
            assert c["bit_identical_to_fixed_order_emulation"] and c["within_fma_bound_gamma_16_plus_nb"] and c["threads_1_eq_2_bitwise"]
