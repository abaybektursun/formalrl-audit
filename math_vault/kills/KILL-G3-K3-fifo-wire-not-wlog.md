# KILL-G3-K3: "A FIFO wire is without loss of generality" is false

*Author:* coordinator math-swarm-4-combinatorial-unification (instance first found by g3-ring-dp; this
reproduction is an independent simulator written by the coordinator).
*Definitions:* `theorems/THM-G3-arena-ring-schedule.md` §1, `notes/coord-4/SPEC.md` §G3.

## False statement
For the k-slot arena ring schedule (gather chunks in index order, broadcast each chunk once over one wire,
arena limits of k chunks and M bytes alive), some optimal schedule sends the chunks in gather (FIFO)
order. Equivalently, the earliest-start recurrence of THM-G3 claim 1 computes the optimal makespan over
*all* wire orders.

## Counterexample
Sizes (2, 1, 1, 1), k = 3, M = 3 bytes, alpha_g = 0.625, beta_g = 1, alpha_w = 0, beta_w = 0.5, barrier
release theta = t_q + tau = 5. Over all partitions and all FIFO schedules the optimum is 9.75 (one shard
per chunk). Sending chunk 2 before chunk 1 gives 9.25. Chunk 2 is short (0.5 time units on the wire), so
sending it first frees one byte half a unit earlier, and that byte is exactly what chunk 4 needs to be
admitted.

## Reproduction (self-contained; paste into `python -`)
```python
from itertools import combinations, permutations
def simulate(sizes, cuts, order, a_g, b_g, a_w, b_w, theta, k, M):
    """Earliest-start schedule: gather chunks in index order, send them in `order`; a chunk is alive from
    admission to send completion; at most k chunks / M bytes alive.  Returns makespan or None (deadlock)."""
    bnd = [0, *cuts, len(sizes)]
    B = [sum(sizes[bnd[i]:bnd[i + 1]]) for i in range(len(bnd) - 1)]
    n = [bnd[i + 1] - bnd[i] for i in range(len(B))]
    K = len(B); G, W = {}, {}; i = j = 0; wprev = 0.0
    while j < K:
        if order[j] in G:                                   # next send is ready
            c = order[j]; W[c] = max(wprev, G[c], theta) + a_w + b_w * B[c]; wprev = W[c]; j += 1; continue
        if i >= K: return None
        t0 = G.get(i - 1, 0.0)                              # gatherer free; find earliest admissible time
        cands = sorted({t0} | {W[c] for c in range(i) if c in W and W[c] > t0})
        t = next((t for t in cands if
                  sum(1 for c in range(i) if c not in W or W[c] > t) + 1 <= k and
                  sum(B[c] for c in range(i) if c not in W or W[c] > t) + B[i] <= M), None)
        if t is None: return None                           # waits for a send that cannot happen yet
        G[i] = t + a_g * n[i] + b_g * B[i]; i += 1
    return W[order[-1]]
sizes, k, M = [2, 1, 1, 1], 3, 3
prm = dict(a_g=0.625, b_g=1.0, a_w=0.0, b_w=0.5, theta=5.0)
parts = [list(c) for r in range(len(sizes)) for c in combinations(range(1, len(sizes)), r)]
def best(fifo):
    out = []
    for c in parts:
        K = len(c) + 1
        for o in ([tuple(range(K))] if fifo else permutations(range(K))):
            v = simulate(sizes, c, o, k=k, M=M, **prm)
            if v is not None: out.append((v, c, o))
    return min(out)
f, nf = best(True), best(False)
print(f, nf)
assert f[0] == 9.75 and nf[0] == 9.25
print("KILL reproduced: best FIFO 9.75, best non-FIFO 9.25")
```

## What is true instead
* With the FIFO convention stated as part of the model, the earliest-start recurrence is exact and
  attained (THM-G3 claim 1), and the DP of claim 2 is exact.
* The two orders are a genuine modelling choice. A real broadcast ring that serialises chunks in arena
  order is FIFO. A scheduler allowed to reorder sends faces a strictly larger search space, for which no
  exact polynomial algorithm is claimed (follow-up problem G3-F2).
* The instance needs both a binding byte cap and a barrier (theta > 0). Without an arena (claim 4), FIFO is
  optimal. Gather times are then fixed release dates, and the wire is the single-machine problem
  1|r_j|C_max, which earliest-release-date order solves. FIFO is that order.
