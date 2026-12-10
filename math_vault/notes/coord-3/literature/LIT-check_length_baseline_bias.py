import itertools, numpy as np
rng = np.random.default_rng(0)
K = 4
theta = rng.normal(size=K) * 0.7
p = np.exp(theta) / np.exp(theta).sum()
R = np.array([1.0, 1.0, 0.0, 0.0]); L = np.array([2.0, 3.0, 6.0, 9.0])   # long = wrong
S = np.eye(K) - p            # score of outcome k: e_k - p  (tabular softmax, one-step trajectories)
def grad(f):                 # exact grad of E[f]
    return (p * f) @ S
gJ, gL, gRL = grad(R), grad(L), grad(R * L)
EL, ERL = p @ L, p @ (R * L)
bstar_len = ERL / EL
g_bstar = gRL / EL - ERL * gL / EL**2
def expect(G, est):
    tot = np.zeros(K)
    for tup in itertools.product(range(K), repeat=G):
        w = np.prod(p[list(tup)])
        tot += w * est(np.array(tup))
    return tot
def opo(idx):                # self-inclusive length-weighted baseline (OPO eq. 12)
    b = (L[idx] * R[idx]).sum() / L[idx].sum()
    return ((R[idx] - b)[:, None] * S[idx]).mean(0)
def opo_loo(idx):
    G = len(idx); out = np.zeros(K)
    for i in range(G):
        m = np.arange(G) != i
        b = (L[idx][m] * R[idx][m]).sum() / L[idx][m].sum()
        out += (R[idx[i]] - b) * S[idx[i]]
    return out / G
def vl(idx):                 # VL-Norm alpha=1 weights (M=1) with LOO-mean baseline
    G = len(idx); x = (1 / L[idx]) / (1 / L[idx]).sum(); out = np.zeros(K)
    for i in range(G):
        m = np.arange(G) != i
        out += x[i] * (R[idx[i]] - R[idx][m].mean()) * S[idx[i]]
    return out
def lenreg(idx, beta=0.05):  # fixed-slope baseline using own length: a + beta*L_g
    return ((R[idx] - (0.3 + beta * L[idx]))[:, None] * S[idx]).mean(0)
print("gradJ          ", gJ)
for G in (2, 4, 6, 8):
    e = expect(G, opo)
    r1 = np.linalg.norm(e - gJ); r2 = np.linalg.norm(e - (gJ - g_bstar / G))
    print(f"G={G} OPO self-incl: |E-gJ|={r1:.3e}  |E-(gJ-grad b*/G)|={r2:.3e}  G^2*resid={G*G*r2:.3f}")
for G in (3, 5):
    print(f"G={G} OPO LOO bias  ={np.linalg.norm(expect(G, opo_loo) - gJ):.2e}")
    e = expect(G, vl)
    cos = e @ gJ / np.linalg.norm(e) / np.linalg.norm(gJ)
    print(f"G={G} VL-Norm(a=1): E={e}, cos(E,gJ)={cos:.4f}")
    e = expect(G, lenreg)
    print(f"G={G} own-length baseline: |E-(gJ-0.05*gradE[L])|={np.linalg.norm(e-(gJ-0.05*gL)):.2e}")
# per-sample length normalisation: E[(R/L) S] = grad E[R/L]; baseline term b*grad E[1/L] != 0
print("grad E[R/L]    ", grad(R / L), " grad E[1/L]", grad(1 / L))
