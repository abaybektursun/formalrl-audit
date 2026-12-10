"""Independent MILP cross-check for the G1 PC-MCK model (scipy.optimize.milp / HiGHS).

Binary z[i, y] = 1 iff stage i takes choice y.

    min  sum_{i,y} t[i,y] z[i,y]
    s.t. sum_y z[i,y] = 1                                           for every i
         sum_{j<i} sum_y m[j,y] z[j,y] + sum_y a[i,y] z[i,y] <= M_i  for every i
         sum_{i,y} e[i,y] z[i,y] <= E_max

Shares no code with the dynamic programs in g1_remat_ref.py except the Instance container and
`evaluate` (used only to re-check the returned assignment in exact left-to-right arithmetic).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from g1_remat_ref import INF, Instance, evaluate


def solve_milp(inst: Instance, time_limit: float = 30.0) -> dict:
    N, C = inst.N, inst.C
    nv = N * C
    col = lambda i, y: i * C + y
    finite = np.isfinite(inst.a) & np.isfinite(inst.t)
    ub = finite.astype(float).reshape(-1)              # choices with a = inf are fixed to 0
    a = np.where(finite, inst.a, 0.0)
    t = np.where(finite, inst.t, 0.0)
    rows = []; cols = []; vals = []
    lb_c = []; ub_c = []
    r = 0
    for i in range(N):                                 # assignment rows
        for y in range(C):
            rows.append(r); cols.append(col(i, y)); vals.append(1.0)
        lb_c.append(1.0); ub_c.append(1.0); r += 1
    for i in range(N):                                 # prefix memory rows
        if not math.isfinite(inst.M[i]):
            continue
        for j in range(i):
            for y in range(C):
                if inst.m[j, y] != 0.0:
                    rows.append(r); cols.append(col(j, y)); vals.append(float(inst.m[j, y]))
        for y in range(C):
            if a[i, y] != 0.0:
                rows.append(r); cols.append(col(i, y)); vals.append(float(a[i, y]))
        lb_c.append(-np.inf); ub_c.append(float(inst.M[i])); r += 1
    if math.isfinite(inst.E_max):                      # precision budget
        for i in range(N):
            for y in range(C):
                if inst.e[i, y] != 0.0:
                    rows.append(r); cols.append(col(i, y)); vals.append(float(inst.e[i, y]))
        lb_c.append(-np.inf); ub_c.append(float(inst.E_max)); r += 1
    A = sparse.csr_array((vals, (rows, cols)), shape=(r, nv))
    res = milp(c=t.reshape(-1), constraints=[LinearConstraint(A, np.array(lb_c), np.array(ub_c))],
               integrality=np.ones(nv), bounds=Bounds(np.zeros(nv), ub),
               options=dict(mip_rel_gap=0.0, time_limit=time_limit, presolve=True))
    out = dict(milp_status=int(res.status), message=str(res.message))
    if res.status == 2:
        out.update(status="infeasible", cost=INF, y=None)
        return out
    if res.x is None:
        out.update(status="unknown", cost=float("nan"), y=None)
        return out
    z = np.asarray(res.x).reshape(N, C)
    y = np.argmax(z, axis=1).astype(np.int64)
    ev = evaluate(inst, y)
    out.update(status="optimal" if res.status == 0 else "timelimit", cost=float(res.fun), y=y,
               recheck_feasible=bool(ev["feasible"]), recheck_cost=float(ev["cost"]),
               max_frac=float(np.max(np.abs(z - np.rint(z)))),
               dual_bound=float(getattr(res, "mip_dual_bound", float("nan"))),
               nodes=int(getattr(res, "mip_node_count", -1)))
    return out
