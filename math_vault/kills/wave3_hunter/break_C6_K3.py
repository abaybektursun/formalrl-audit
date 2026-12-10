"""C6-K3: lean16 (state_dtype="bf187") is NOT within 2x of the f32-state engine error, and not < 2u, on G_bar / g_bar
(the gate halves of the packed GU / gu cotangents) when the gate pre-activations sit where |phi'' z / phi'| is large:
  (a) SiLU (beta = 1.3) gates concentrated around the zero of phi' (z0 = -1.27846/beta): relative error of phi'(rn z)
      ~ |phi''(z0)| u |z0| / |phi'(z)| is unbounded as z -> z0, while binary32-state phi' is accurate;
  (b) softcap gates moderately saturated (z/tau ~ 3): relative error of phi' = sech^2 ~ 2 (z/tau) u.
The f32-state engine sees only the rn(dZ) cast before K4 (~u). Also reported: the packed GU / gu keys used by the
sibling test. Exits 0 when the 2x violation reproduces."""
import os, sys
import numpy as np
sys.path[:0] = ["/workspace/claude-work/verify", "/workspace/claude-work/impl"]
import test_thm_c6_lean16_saved_state as T6

U = 2.0 ** -8
rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))


def case(act, gate_bias, gate_scale, E=32, H=512, seed=0):
    rng = np.random.default_rng(seed)
    GU, gu, D, dv, x, rt, ybar = T6.production(rng, E, H, 2)
    d = x.shape[1]
    c = rng.standard_normal(d); c /= np.linalg.norm(c)
    x = c[None, :] + 0.02 * rng.standard_normal(x.shape) / np.sqrt(d)   # rows share a common direction c
    GU = [g.copy() for g in GU]
    for g in GU:                                          # gate rows: G_j c = gate_bias (+ small spread), bias 0
        g[:H] = gate_bias * c[None, :] + gate_scale * rng.standard_normal((H, d)) / np.sqrt(d)
    gu = gu.copy(); gu[:, :H] = 0.0                       # no bias: the bias split cannot absorb the offset
    out = {}
    runs = {k: T6.run(x, rt, GU, gu, D, dv, ybar, act, eng, sd, True)[1]
            for k, eng, sd in (("64", False, "f32"), ("a", True, "f32"), ("b", True, "bf187"))}
    for key, sl in (("G_bar", lambda g: g["GU"][:, :H]), ("g_bar", lambda g: g["gu"][:, :H]),
                    ("GU(packed)", lambda g: g["GU"]), ("gu(packed)", lambda g: g["gu"])):
        out[key] = (rel(sl(runs["a"]), sl(runs["64"])) / U, rel(sl(runs["b"]), sl(runs["64"])) / U)
    return out


if __name__ == "__main__":
    ok = True
    for name, act, b, s in (("SiLU beta=1.3, zg = Gx ~ z0 +- ~0.05, no bias", dict(phi="silu", beta=1.3, tau=1.0), -1.27846 / 1.3, 0.05),
                            ("softcap tau=1.7, zg = Gx ~ 5 (z/tau ~ 3), no bias", dict(phi="softcap", beta=1.0, tau=1.7), 5.0, 0.3)):
        out = case(act, b, s)
        print(name)
        for k, (ea, eb) in out.items():
            flag = "VIOLATES eb<=2ea" if eb > 2 * ea else ""
            flag += (" and eb<2u" if eb >= 2 else "") if flag else ("VIOLATES eb<2u" if eb >= 2 else "")
            print("   %-11s f32-state ea = %.2f u   lean16 eb = %.2f u   eb/ea = %5.2f  %s" % (k, ea, eb, eb / ea, flag))
        ok &= out["G_bar"][1] > 2 * out["G_bar"][0] and out["g_bar"][1] > 2 * out["g_bar"][0]
    print("REPRODUCED" if ok else "NOT reproduced")
    sys.exit(0 if ok else 1)
