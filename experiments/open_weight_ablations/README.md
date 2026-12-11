# Open-Weight GPU Ablation Harness (`FormalRL-Audit` & Paper `P6` §7)

Zero-waste, 100% CPU-verified, stage-gated ablation suite for controlled open-weight RLVR experiments on **`Qwen/Qwen3-4B-Base`** (`verl` FSDP2 + `vLLM v1`).

> **Zero-Waste Rule:** Never allocate a GPU until `scripts/preflight_cpu_gate.py` exits `0`. Always execute shortest and highest-leverage experiments first (**Stage 0a `$0.90` → Stage 0b `$0.75` → Stage 1 Pilots → Stage 2 3-Seed Lock**), with `EXIT/ERR` log-sync and `--auto-shutdown` armed so an idle VM can never burn budget.

---

## Directory Layout

```text
experiments/open_weight_ablations/
├── README.md                              # Operator's manual & zero-waste quickstart
├── PREREGISTRATION.md                     # Locked hypotheses, shortest-first ladder & stop gates
├── configs/
│   ├── smoke_15step.yaml                  # Stage 0a: 15-min ($0.90) throughput + teardown check
│   ├── stage0_frozen_oracle.yaml          # Stage 0b: 10-min ($0.75) zero-training neural MSE/reversal oracle
│   ├── exp_a1_binary_vs_graded.yaml       # Priority #1: Binary {0,1} vs Heavy-Tailed {0,0.49,2,10}
│   ├── exp_a2_alp_vs_thm_e9.yaml          # Priority #2: Stratified Easy/Med/Hard ALP vs THM-E9 LP
│   ├── exp_a3_bf16_vs_keyed_sr.yaml       # Priority #3: Non-dyadic {0,0.37,1.13,3.71} curl vs SR
│   └── exp_a4_outlier_shrinkage.yaml      # Priority #4 (Optional): 60+4 outlier shrinkage & gates
├── rewards/
│   ├── __init__.py
│   └── graded_verifiers.py                # Deterministic verifiers + verl-compatible advantage hooks
├── scripts/
│   ├── preflight_cpu_gate.py              # Mandatory CPU gate (contracts + curl/torch probes + determinism)
│   ├── frozen_oracle_probe.py             # Stage 0b frozen-checkpoint neural oracle (--cpu-smoke & GPU)
│   └── run_stage_gated.sh                 # Master stage-gated runner with EXIT/ERR trap & --auto-shutdown
└── analysis/
    ├── __init__.py
    └── stats_and_plots.py                 # BCa bootstrap, DiD, Green's theorem, McNemar/CMH, Holm-Bonferroni, P6 LaTeX
```

---

## Step-by-Step Zero-Waste Execution Protocol

### 1. Mandatory CPU Pre-Flight Gate (`$0.00`, `< 10 s`)

Validates all 6 YAML configs and every arm override against `rl_audit.recipe_contracts`, confirms mathematically expected `LEVEL_0_EXACT` vs `LEVEL_2_FROBENIUS_NON_INTEGRABLE` classifications via `rl_audit.curl_probe` and `rl_audit.torch_probe`, verifies `THM-H10` `0`-bit TP invariance, and tests verifier determinism:

```bash
PYTHONPATH=. /home/ubuntu/venv/bin/python \
  experiments/open_weight_ablations/scripts/preflight_cpu_gate.py \
  --json-out /tmp/preflight_receipt.json
```

### 2. CPU Smoke Verification of Stage 0b Oracle & Runner (`$0.00`, `< 5 s`)

```bash
# Test Stage 0b frozen neural oracle on synthetic 2-layer model (real PyTorch autograd)
PYTHONPATH=. /home/ubuntu/venv/bin/python \
  experiments/open_weight_ablations/scripts/frozen_oracle_probe.py \
  --cpu-smoke --output /tmp/stage0b_smoke.json

# Dry-run the full shortest-first stage-gated ladder
bash experiments/open_weight_ablations/scripts/run_stage_gated.sh \
  --stage all --dry-run

# Run full pytest suite
/home/ubuntu/venv/bin/python -m pytest tests/test_ablation_scaffold.py -v
```

### 3. Cloud GPU Launch Ladder (Only After Steps 1–2 Exit `0`)

All cloud runs should enable `--auto-shutdown` and `--sync-uri` so logs upload and the VM powers off immediately on normal completion **or** any crash (`EXIT/ERR/INT/TERM` trap):

```bash
# Stage 0a (~15 min, ~$0.90): 15-step smoke & teardown verification
bash experiments/open_weight_ablations/scripts/run_stage_gated.sh \
  --stage stage0a --sync-uri s3://YOUR_BUCKET/formalrl-ablations --auto-shutdown

# Stage 0b (~10 min, ~$0.75): Frozen Qwen3-4B-Base neural MSE & sign-reversal oracle
# Automatically writes stage0b_decision.trigger_exp_a4 (true/false)
bash experiments/open_weight_ablations/scripts/run_stage_gated.sh \
  --stage stage0b --sync-uri s3://YOUR_BUCKET/formalrl-ablations --auto-shutdown

# Stage 1 (~2.5-3.0 GPU-hrs per experiment, 1-seed pilot seed=42, shortest-first)
bash experiments/open_weight_ablations/scripts/run_stage_gated.sh \
  --stage stage1 --exp a1 --sync-uri s3://YOUR_BUCKET/formalrl-ablations --auto-shutdown

# Stage 2 (Only if Stage 1 pilot clears the PREREGISTRATION.md stop gate: seeds 137, 2027)
bash experiments/open_weight_ablations/scripts/run_stage_gated.sh \
  --stage stage2 --exp a1 --sync-uri s3://YOUR_BUCKET/formalrl-ablations --auto-shutdown
```

### 4. Auto-Shutdown Provider Hooks

When `--auto-shutdown` is passed (without `--dry-run`), `run_stage_gated.sh` checks in order:
1. Explicit `SHUTDOWN_CMD` environment variable (recommended for custom cloud APIs).
2. `RUNPOD_POD_ID` + `runpodctl` (`runpodctl stop pod "$RUNPOD_POD_ID"`).
3. `NEBIUS_INSTANCE_ID` + `nebius` CLI (`nebius compute instance stop --id "$NEBIUS_INSTANCE_ID"`).
4. Explicit `ALLOW_LOCAL_POWEROFF=1` (`sudo -n poweroff || poweroff`).

### 5. Paper `P6` §7 Statistics & LaTeX Table Generation (`$0.00`, CPU)

```bash
PYTHONPATH=. /home/ubuntu/venv/bin/python \
  experiments/open_weight_ablations/analysis/stats_and_plots.py \
  --results-json results/ablation_bundle.json \
  --output-dir results/p6_section7
```

Outputs `p6_section7_summary.json` plus camera-ready `booktabs` tables (`tab_a1_contact.tex`, `tab_a2_length.tex`, `tab_a3_quant.tex`, `tab_a4_gates.tex`) with 95% BCa CIs, exact permutation/McNemar/CMH p-values, Green's-theorem loop areas, and Holm–Bonferroni family-wise error control.
