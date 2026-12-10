# coord1 (math-swarm-1-semisep-divergences) — common spec for subagents (problems A1, A2, D1)

## 0. Hygiene (binding)
- Work ONLY under `/workspace/claude-work/scratch/coord1/<your-agent-name>/` (scripts, data) and
  `/workspace/claude-work/notes/coord1/` (your final report as ONE markdown file named in your brief).
- Do NOT touch `REGISTRY.json`, `FRONTIER_QUEUE.md`, `theorems/`, `verify/`, `kills/`, or other coordinators'
  directories (`scratch/coord-4`, `scratch/coord4-lit`, `notes/coord2`, ...). The coordinator integrates results.
- The box has 2 CPU cores shared by ~30 processes. Prefix heavy runs with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`,
  keep every script under ~60 s wall, never run more than one heavy job at a time, no installs.
- Report honestly: mark each statement as PROVED (with proof), VERIFIED NUMERICALLY (say to what precision and
  on what inputs), or CONJECTURED/UNVERIFIED. A found counterexample or a failed bound is a valuable result — report it,
  with the exact reproducing script path and seed. Do not round numbers in your favour.
- `verify/float_formats.py` (read-only) gives `rn_1_8_7` (round-to-nearest-even to 1 sign/8 exp/7 mantissa bits, i.e.
  8 significant bits, bfloat16), `sr_1_8_7`, `matmul_1_8_7_acc32(a,b)` (operands rounded to (1,8,7), binary32 accumulate),
  `ozaki_split_2_1_8_7`. Notation: u8 := 2^-8 (max relative error of rn_1_8_7; the charter's "u=2^-7" is its ulp/eps),
  u32 := 2^-24.

## 1. Track A operator (per head; batch/head/group indices suppressed)
Steps t=1..T. Inputs: a_t <= 0 (log-decay), reset flag r_t in {0,1} (r_t=1: state is zeroed before step t),
b_t in R^n (n=D_s; the step size Delta_t is folded into b_t), c_t in R^n, x_t in R^p (p=D_p), initial state H_0 in R^{n x p}.
    gamma_t = (1-r_t) exp(a_t),   H_t = gamma_t H_{t-1} + b_t x_t^T,   y_t = H_t^T c_t  in R^p.
Equivalently y_i = sum_{j<=i} L_ij <c_i,b_j> x_j + L_i0 H_0^T c_i with L_ij = prod_{r=j+1..i} gamma_r (L_ii = 1).
Without resets L_ij = exp(S_i - S_j), S_i = sum_{r<=i} a_r.
Single-chunk matrix form (C steps, rows of Cmat/Bmat/X are c_i/b_j/x_j):
    G = Cmat Bmat^T (C x C),  M = tril(L o G),  Y = M X  (+ carry-in term).
CLAIMED adjoint (given ybar_t, and final-state cotangent Lam_{T+1}, default 0):
    Lam_t = gamma_{t+1} Lam_{t+1} + c_t ybar_t^T                (costate, n x p, backward recursion)
    cbar_t = H_t ybar_t,  bbar_t = Lam_t x_t,  xbar_t = Lam_t^T b_t,
    abar_t = gamma_t <Lam_t, H_{t-1}>_F   (0 at resets),  Hbar_0 = gamma_1 Lam_1.
CLAIMED single-chunk "rectangle identity" (H_0 = 0, no resets): with Z = Ybar X^T and W = L o G o Z (lower-tri),
    abar_r = sum_{i>=r} sum_{j<r} W_ij,
whereas plain autodiff computes Sbar_i = rowsum_i(W) - colsum_i(W), abar_r = sum_{i>=r} Sbar_i (same value in exact
arithmetic, but the whole triangle {i>=j>=r}, incl. the diagonal W_ii, is added and subtracted).
Cancellation-free O(C^2) evaluation: V = suffix-cumsum of W down each column (V_rj = sum_{i>=r} W_ij), abar_r = sum_{j<r} V_rj.
CLAIMED chunk-boundary decomposition (chunk = steps s..e, carry-in state Hin = H_{s-1}, carry-in costate
Lin = gamma_{e+1} Lam_{e+1}), for r in the chunk, no resets inside:
    abar_r = Rect_r(W) + sum_{i>=r} wH_i + sum_{j<r} wL_j + exp(S_e - S_{s-1}) <Lin, Hin>_F,
    wH_i = exp(S_i - S_{s-1}) c_i^T Hin ybar_i,   wL_j = exp(S_e - S_j) b_j^T Lin x_j   (j, i within the chunk),
with resets handled by replacing every exp(S_i - S_j) by L_ij (zero across a reset).

## 2. Engine model for A1
MM(A,B) := fl32( rn(A) rn(B) ): operands rounded entrywise to (1,8,7); each scalar product of two 8-bit significands is
exact in binary32; accumulation in binary32 in unspecified order. Everything else (exp, Hadamard products, cumsums,
additions of GEMM results) is binary32 elementwise. Cost unit: one dense GEMM of the same shape = 1 "GEMM-equivalent".
Splits: A_h = rn(A), A_l = rn(A - A_h), A_ll = rn(A - A_h - A_l).
Schemes for a product AB: 1-term MM(A,B) [1 GEMM]; asymmetric 2-term MM(A_h,B)+MM(A_l,B) [2];
symmetric 2-term MM(A_h,B_h)+MM(A_h,B_l)+MM(A_l,B_h) [3] ("Ozaki-2").
A1 targets: forward relative L2 error ||Yhat-Y||_F/||Y||_F < 1e-5 and ||abar_hat - abar||_2/||abar||_2 < 5e-5,
with < 3 GEMM-equivalents per contraction on average (pipeline: forward G=C B^T, Y=M X; backward Z=Ybar X^T,
Xbar=M^T Ybar, Cbar=N B, Bbar=N^T C with N = tril(L o Z); abar needs only G, Z, L).
Parameter ranges: C in {64,128,256}, n in {64,128}, p in {64,128}, S_C - S_0 in [-80, 0].

## 3. Track D setting (per row; N rows, M coordinates, M >> everything else)
u^p = W^p h^p + b^p in R^M, W^p = W_0 + alpha B A (B: M x r, A: r x d), x := z^p = tau tanh(u^p / tau),
y := z^q = tau tanh(u^q / tau) (so |x_i|,|y_i| < tau), p = softmax(x), q = softmax(y), Z_p = sum_i e^{x_i}, Z_q likewise.
"Additive monoid of dimension k": statistics Sigma = sum_i T(x_i,y_i) in R^k accumulated blockwise over coordinates
(never materialising an M-vector for more than one block), loss = F(Sigma). Backward pass: g = grad F(Sigma) (k scalars
per row), then streaming again over coordinate blocks: xbar_i = sum_k g_k dT_k/dx(x_i,y_i), ubar_i = xbar_i (1-(x_i/tau)^2),
bbar = sum_rows ubar, hbar = W^T ubar, W0bar = sum_rows ubar h^T, Bbar = alpha W0bar A^T, Abar = alpha B^T W0bar.
Skew JSD: m = lam p + (1-lam) q, JSD_lam = lam KL(p||m) + (1-lam) KL(q||m).
With s := log(Z_p/Z_q), d_i := y_i - x_i, ell(v) := log(lam + (1-lam) e^v):
    KL(p||m) = -(1/Z_p) sum_i e^{x_i} ell(d_i + s),   KL(q||m) = -(1/Z_q) sum_i e^{y_i} [ell(d_i + s) - (d_i + s)].
