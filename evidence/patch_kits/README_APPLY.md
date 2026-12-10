# Clean Ready-to-Apply Patch Kits (`wave2_reconcile/patch_kits/`)

**DO NOT apply these patches while live GPU jobs or `tests/cpu/conventions/` are actively running on `/home/ubuntu/projects/halo-wt-*`.** Wait until live training / verification jobs complete, then inspect and apply each patch kit cleanly using the verified one-liners below.

All three patch kits were verified **read-only** on 2026-12-10 with `git apply --check --verbose` (0 errors, 0 fuzz, 0 offset) and previously verified end-to-end on scratch copies in [`repro_all_live_bugs.py`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/repro_all_live_bugs.py).

---

## Inventory & SHA-256 Checksums

| Patch File | Target Repo (`HEAD` verified) | Files Modified | Diff Stat | `git apply --check` | SHA-256 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| [`01_halo_wt_ft_inkling.diff`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/patch_kits/01_halo_wt_ft_inkling.diff) | `/home/ubuntu/projects/halo-wt-ft-inkling` (`819b62a9`) | `halo/optimizers/spectral_polar.py`, `halo/kernels/distillation_divergences.py`, `halo/environments/tasks/kernelforge/r3_sspo_switcher.py` | `+148 / -77` (3 files) | **CLEAN** | `2b50326c72608152e3b6118673fc278bd5290140a0564f32b2eba0af62de8d10` |
| [`02_halo_wt_nemotron.diff`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/patch_kits/02_halo_wt_nemotron.diff) | `/home/ubuntu/projects/halo-wt-nemotron` (`c57c84e5`) | `halo/kernels/triton_mamba2_ssd.py` | `+7 / -7` (1 file) | **CLEAN** | `fa06cd34a41f47820a0b00abadc626267311e148cc3f2cff10d1c3f970ac8063` |
| [`03_claude_math_vault_optional.diff`](file:///home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/patch_kits/03_claude_math_vault_optional.diff) | `/home/ubuntu/halo-scratch/claude-math-vault` (`c1dea61`) | `snapshot/impl/f6_extrapolation_certificate.py`, `snapshot/verify/test_thm_e9_estimator_toolkit.py`, `vault_daemon.py` | `+70 / -18` (3 files) | **CLEAN** | `ee454607ba10c446b8a3fa3a4164cba6a4e3d5d7dcb2a8da21ec750c086ed647` |

---

## 1. `01_halo_wt_ft_inkling.diff` — Optimizer Spectral Bound, Bregman Distillation & Unbiased LOO (Bugs 1–4)

Fixes:
- **BUG-1 (`spectral_polar.py`):** Replaces unreorthogonalized Lanczos upper bound (96.6× undershoot → `Inf`/`NaN`) with deterministic `THM-B5` Theorem L power-of-2 Schatten-16 squaring ladder + Collatz–Wielandt / `THM-B9` inflation, and ensures `sr_chain_rect` scales `x_bf16.float() / nu`.
- **BUG-2 (`spectral_polar.py`):** Restores `THM-B2` Thm P1 Gram-consistency ($\omega_X = 0$) in `thin_polar_eigh` (`504×` sharper FP32 orthogonality).
- **BUG-3 (`distillation_divergences.py`):** Adds `@triton.jit _triton_phi_bregman` (`THM-D1` Thm 5a) to `_jsd_fwd_kernel` and 2-pass `_rkl_fwd_kernel`, eliminating $p \approx q$ catastrophic cancellation and negative rows.
- **BUG-4 (`r3_sspo_switcher.py`):** Defaults `compute_loo_advantages(..., normalize_std=False)` with `THM-E9` Cor 6 exclusive prefix/suffix sums (zero curl).

```bash
# Inspect stat + dry-run check (read-only):
git -C /home/ubuntu/projects/halo-wt-ft-inkling apply --stat --check /home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/patch_kits/01_halo_wt_ft_inkling.diff

# Apply safely (AFTER live GPU jobs & tests/cpu/conventions finish):
git -C /home/ubuntu/projects/halo-wt-ft-inkling apply /home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/patch_kits/01_halo_wt_ft_inkling.diff

# Revert if needed:
git -C /home/ubuntu/projects/halo-wt-ft-inkling apply -R /home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/patch_kits/01_halo_wt_ft_inkling.diff
```

---

## 2. `02_halo_wt_nemotron.diff` — Mamba2 SSD Backward `0.0 * inf = NaN` Guards (Bug 5)

Fixes:
- **BUG-5 (`triton_mamba2_ssd.py`):** Adds `tl.where(tri_J, ..., 0.0)` and `tl.where(ml_J, ..., 0.0)` select guards across all 7 masked-multiply sites (`L883, L886, L906, L924, L1046, L1052, L1063`) per `THM-A8` item 7.

```bash
# Inspect stat + dry-run check (read-only):
git -C /home/ubuntu/projects/halo-wt-nemotron apply --stat --check /home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/patch_kits/02_halo_wt_nemotron.diff

# Apply safely (AFTER live GPU jobs finish):
git -C /home/ubuntu/projects/halo-wt-nemotron apply /home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/patch_kits/02_halo_wt_nemotron.diff

# Revert if needed:
git -C /home/ubuntu/projects/halo-wt-nemotron apply -R /home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/patch_kits/02_halo_wt_nemotron.diff
```

---

## 3. `03_claude_math_vault_optional.diff` — Vault `F6` Seed, `E9` Oracle & `vault_daemon.py` (Bugs 8–9d, Optional)

> **IMPORTANT:** `/home/ubuntu/halo-scratch/claude-math-vault/snapshot/` is a documented immutable vault snapshot. Apply `03_claude_math_vault_optional.diff` **only** on a dedicated branch / copy or when intentionally unfreezing a new snapshot revision. To apply **only** the `vault_daemon.py` fix without touching `snapshot/`, use `--include=vault_daemon.py`.

Fixes:
- **BUG-8a (`snapshot/impl/f6_extrapolation_certificate.py`):** Defaults `seed=None` (fresh OS entropy) across `m_lanczos`, `kappa_upper`, `certify_postnorm`, `certify_pstep`, `certify` (closing `KILL-F6-fixed-lanczos-probe`).
- **BUG-8b (`snapshot/verify/test_thm_e9_estimator_toolkit.py`):** Upgrades independent oracle `o_ews_v2` to full EWS v2.2 (`split=0.5, c_near=2.0`), matching live `e9_estimator_toolkit.py` to `<= 2.22e-16`.
- **BUG-9d (`vault_daemon.py`):** Mounts `/work_ro:ro` + writable `/tmp/work` (eliminating `EROFS` across 18 suites) and switches `stem_key[:6]` substring match to exact `test_{thm_id}_` token prefix match (11 → 0 theorem-to-test collisions).

```bash
# Inspect stat + dry-run check (read-only):
git -C /home/ubuntu/halo-scratch/claude-math-vault apply --stat --check /home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/patch_kits/03_claude_math_vault_optional.diff

# Option A: Apply ONLY vault_daemon.py (keeps snapshot/ 100% immutable!):
git -C /home/ubuntu/halo-scratch/claude-math-vault apply --include=vault_daemon.py /home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/patch_kits/03_claude_math_vault_optional.diff

# Option B: Apply full patch (only when unfreezing snapshot/ or on a branch):
git -C /home/ubuntu/halo-scratch/claude-math-vault apply /home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/patch_kits/03_claude_math_vault_optional.diff

# Revert if needed:
git -C /home/ubuntu/halo-scratch/claude-math-vault apply -R /home/ubuntu/.gemini/antigravity-cli/brain/428ec3bb-c203-4b40-bd5c-82b526d49757/scratch/math_audit/wave2_reconcile/patch_kits/03_claude_math_vault_optional.diff
```
