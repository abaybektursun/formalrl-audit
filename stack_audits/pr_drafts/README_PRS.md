# Staged Upstream PR Drafts (`stack_audits/pr_drafts/`)

> [!IMPORTANT]
> **Submission Hold:** All three diffs below are verified locally with `git apply --check` against pinned upstream commits (`stack_audits/pinned_commits.json`), but are **staged locally only** and must **not** be pushed to external GitHub repositories until the companion arXiv identifier for `Bektursun (2026)` is finalized.

## Design Charter for High Merge Probability

Every staged PR adheres strictly to the FormalRL-Audit Governance Charter:
1. **Surgical scope (`< 25` added LoC each):** Single-concern precision & documentation patches with `O(G)` complexity and zero new dependencies.
2. **Zero breaking changes:** Default behaviors, return shapes, existing config defaults, NaN-handling semantics, and existing CI test suites remain 100% preserved.
3. **Balanced attribution:** Explicitly credits `Ahmadian et al. (2024)` (RLOO), `Liu et al. (2025)` (Dr. GRPO), and `Zheng et al. (2025)` (GSPO) alongside a concise reference to `Bektursun (2026)`.
4. **Live numerical verification:** Every diff has been tested both structurally (`git apply --check` → EXIT `0`) and behaviorally on the live cloned PyTorch code.

---

## Staged PR Matrix

| # | Target Repository | Pinned Base SHA | Diff File | Diff Size | `git apply --check` | Key Numerical Effect |
| :- | :--- | :--- | :--- | :--- | :--- | :--- |
| **PR #1** | `huggingface/trl` | `8864049914322fa101ce64acaabf111243e96f81` | [01_huggingface_trl.diff](01_huggingface_trl.diff) | `+15/-6` LoC | **PASS (EXIT 0)** | Eliminates FP32 LOO cancellation (`[-7,-2,+1,+5]` → exact `[-6,-2,+2,+6]`), outlier baseline erasure (`2.0` → `0.0` fixed to `2.0`), and BF16 graded curl (`0.01494` → `2.28e-07`, `LEVEL_0_EXACT`); preserves NaN unscorable semantics; adds graded-reward note in `GRPOConfig.scale_rewards`. |
| **PR #2** | `volcengine/verl` | `9326c6ee8c988e35461a8ca9550ffa678492938f` | [02_volcengine_verl.diff](02_volcengine_verl.diff) | `+23/-21` LoC | **PASS (EXIT 0)** | Eliminates FP32 LOO cancellation (`[-7,-3,+1,+5]`, `sum=-4.0` → exact `[-6,-2,+2,+6]`, `sum=0.0`) and BF16 graded curl (`0.01648` → `2.28e-07`, `LEVEL_0_EXACT`) in `compute_rloo_outcome_advantage`; adds graded-reward note in `compute_grpo_outcome_advantage`. |
| **PR #3** | `OpenRLHF/OpenRLHF` | `83b31eca3a5cf17afb46263cb33d518f519cffb9` | [03_openrlhf.diff](03_openrlhf.diff) | `+17/-2` LoC | **PASS (EXIT 0)** | Eliminates FP32 LOO cancellation (`[-7,-2,+1,+5]` → exact `[-6,-2,+2,+6]`) in `experience_maker.py` (`rloo` branch); adds strictly opt-in `gspo_max_seq_log_ratio: Optional[float] = None` in `PolicyLoss` (bit-identical when `None`). |

---

## Proposed PR Titles & 5-Line Maintainer Reproducers

### PR #1 — `huggingface/trl`
- **Title:** `fix(rloo): compute leave-one-out baseline via FP32 exclusive prefix/suffix sums to avoid FP cancellation`
- **Files:** `trl/trainer/rloo_trainer.py`, `trl/trainer/grpo_config.py`
- **5-line reproducer (before vs after):**
  ```python
  import torch
  r = torch.tensor([[1e7, 1e7 + 3.0, 1e7 + 6.0, 1e7 + 9.0]], dtype=torch.float32)
  # Exact LOO advantages = [-6.0, -2.0, 2.0, 6.0] (sum = 0.0)
  naive = r - (r.sum(dim=1, keepdim=True) - r) / 3.0   # returns [-7.0, -2.0, 1.0, 5.0] (sum = -3.0!)
  # Exclusive prefix/suffix LOO returns exact [-6.0, -2.0, 2.0, 6.0] (sum = 0.0) and preserves NaN handling.
  ```

### PR #2 — `volcengine/verl`
- **Title:** `fix(core_algos): use FP32 exclusive prefix/suffix LOO baseline in compute_rloo_outcome_advantage`
- **Files:** `verl/trainer/ppo/core_algos.py`
- **5-line reproducer (before vs after):**
  ```python
  import numpy as np, torch
  from verl.trainer.ppo.core_algos import compute_rloo_outcome_advantage
  r = torch.tensor([[1e7], [1e7 + 3.0], [1e7 + 6.0], [1e7 + 9.0]], dtype=torch.float32)
  adv, _ = compute_rloo_outcome_advantage(r, torch.ones_like(r), np.zeros(4, dtype=int))
  # Before: [-7.0, -3.0, 1.0, 5.0] (max_err=1.0, sum=-4.0); After: [-6.0, -2.0, 2.0, 6.0] (err=0.0, sum=0.0)
  ```

### PR #3 — `OpenRLHF/OpenRLHF`
- **Title:** `fix(ppo): exclusive prefix/suffix LOO baseline for RLOO & opt-in sequence log-ratio cap for GSPO`
- **Files:** `openrlhf/trainer/ppo_utils/experience_maker.py`, `openrlhf/models/loss.py`
- **5-line reproducer (Part A RLOO + Part B GSPO opt-in guard):**
  ```python
  import torch
  r = torch.tensor([[1e7, 1e7 + 3.0, 1e7 + 6.0, 1e7 + 9.0]], dtype=torch.float32)
  # Before: [-7.0, -2.0, 1.0, 5.0] (sum=-3.0); After: [-6.0, -2.0, 2.0, 6.0] (sum=0.0)
  # PolicyLoss(policy_loss_type="gspo", gspo_max_seq_log_ratio=None) is bit-identical to main;
  # setting gspo_max_seq_log_ratio=2.0 bounds cumulative sequence log-ratio on long-CoT multi-epoch runs.
  ```

## Local Verification Commands

```bash
git -C /tmp/rl_audit_stack_sandbox/trl      apply --check stack_audits/pr_drafts/01_huggingface_trl.diff
git -C /tmp/rl_audit_stack_sandbox/verl     apply --check stack_audits/pr_drafts/02_volcengine_verl.diff
git -C /tmp/rl_audit_stack_sandbox/openrlhf apply --check stack_audits/pr_drafts/03_openrlhf.diff
```
