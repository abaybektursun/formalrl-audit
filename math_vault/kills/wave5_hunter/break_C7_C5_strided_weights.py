"""C7 (impl/c7_small_bucket_e2m1_adjoint.py) and C5 (impl/c5_fused_e2m1_adjoint.py), wave 5: the packed weight arrays
(codes uint8, sc16 uint16) are handed to the C kernels with c5._p(a) = a.ctypes.data_as(c_void_p) and no contiguity /
dtype check.  A non-contiguous view (e.g. a row-strided slice of a larger bank, codes[:, e, :] of an (M, E, nb) store) or a
Fortran-ordered copy, or sc16 held as int32, gives SILENTLY WRONG gradients (abs error ~ 1e1-1e2 on O(10) outputs) in
c7.small_adjoint, c7.adjoint (dispatch), c7.small_forward, c7.fused_backward and c5.adjoint alike (C7 == C5 bit-identity
still holds -- both read the same wrong memory).  Activations are normalised (_f32 / ascontiguousarray), weights are not.
Exit 0 = BROKEN (some entry point returns a result different from the same call on contiguous arrays, with no error)."""
import os
import sys

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path[:0] = ["/workspace/claude-work/impl", "/workspace/claude-work/verify"]
import numpy as np  # noqa: E402

import c5_fused_e2m1_adjoint as c5  # noqa: E402
import c7_small_bucket_e2m1_adjoint as k  # noqa: E402
from test_thm_c7_small_bucket_e2m1_adjoint import make  # noqa: E402

if __name__ == "__main__":
    if not k.available():
        print("NOT reproduced (C7 kernel unavailable on this CPU)")
        sys.exit(1)
    Z, codes, sc16, What = make(300, 208, 5, seed=1)
    ref64 = Z.astype(np.float64) @ What                              # binary64 oracle of Zbar What
    mag = float(np.max(np.abs(Z.astype(np.float64)) @ np.abs(What)))  # |Zbar||What| scale (oracle error is ~u' of it)
    X0 = c5.adjoint(Z, codes, sc16, 208)                             # contiguous result (within the C2 II.3a bound)
    bank_c = np.zeros((300, 2, codes.shape[1]), np.uint8)           # (M, E, nb) expert bank: expert 0 = our weights
    bank_s = np.zeros((300, 2, sc16.shape[1]), np.uint16)
    bank_c[:, 0], bank_s[:, 0] = codes, sc16
    variants = {"contiguous": (codes, sc16), "bank view [:, 0, :]": (bank_c[:, 0], bank_s[:, 0]),
                "fortran order": (np.asfortranarray(codes), np.asfortranarray(sc16)),
                "sc16 as int32": (codes, sc16.astype(np.int32))}
    bad = 0
    for nm, (cd, sc) in variants.items():
        for fn_name, fn in (("c7.small_adjoint", k.small_adjoint), ("c7.adjoint", k.adjoint), ("c5.adjoint", c5.adjoint)):
            try:
                X = fn(Z, cd, sc, 208)
                err = float(np.max(np.abs(X - ref64))) / mag
                wrong = not np.array_equal(X.view(np.uint32), X0.view(np.uint32))
                bad += wrong
                print("%-20s %-17s max|X - Zbar What| / max(|Zbar||What|) = %.2e %s" % (
                    nm, fn_name, err, "<- SILENTLY WRONG (differs from the contiguous call)" if wrong else "(= contiguous)"))
            except Exception as ex:   # noqa: BLE001
                print("%-20s %-17s raised %r (acceptable)" % (nm, fn_name, ex))
    Xf = c5.rn187(np.random.default_rng(2).standard_normal((3, 208)).astype(np.float32))
    f0 = k.small_forward(Xf, codes, sc16)
    f1 = k.small_forward(Xf, bank_c[:, 0], bank_s[:, 0])
    print("c7.small_forward bank view: max diff vs contiguous %.3e" % float(np.max(np.abs(f1 - f0))))
    bad += bool(np.max(np.abs(f1 - f0)) > 1e-2)
    print("BROKEN (%d silent wrong results)" % bad if bad else "NOT reproduced")
    sys.exit(0 if bad else 1)
