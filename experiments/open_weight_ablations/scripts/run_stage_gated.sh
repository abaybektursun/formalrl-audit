#!/usr/bin/env bash
# ==============================================================================
# Zero-Waste Stage-Gated Master Runner for Open-Weight GPU Ablations (Paper P6)
#
# Guarantees:
#   1. Mandatory CPU preflight gate (`preflight_cpu_gate.py`) runs BEFORE ANY GPU
#      work; exits 1 immediately on any config, curl-probe, or verifier error.
#   2. Strict shortest-first, highest-leverage ordering:
#        Stage 0a (15m, ~$0.90) -> Stage 0b (10m, ~$0.75) ->
#        Stage 1 Pilot (seed=42, a1 -> a2 -> a3 [-> a4 iff Stage 0b triggers]) ->
#        Stage 2 3-Seed Lock (seeds 137, 2027 — only after quantitative Stop Gate).
#   3. EXIT/ERR/INT/TERM trap writes a teardown receipt, syncs logs if SYNC_URI
#      is set, and invokes provider auto-shutdown when `--auto-shutdown` is armed
#      so an idle GPU VM can NEVER burn money overnight.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ABLATION_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${ABLATION_ROOT}/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/venv/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="$(command -v python3 || command -v python)"
fi

STAGE="all"
EXP="all"
DRY_RUN=0
AUTO_SHUTDOWN=0
YES_STAGE_GATE=0
RESULTS_DIR="${ABLATION_ROOT}/results"
SYNC_URI="${SYNC_URI:-}"
PROMPTS_JSONL="${PROMPTS_JSONL:-}"
START_EPOCH="$(date +%s)"
TRAP_EXECUTED=0

usage() {
  cat <<'EOF'
Usage: run_stage_gated.sh [options]

Options:
  --stage <preflight|stage0a|stage0b|stage1|stage2|all>  Execution stage (default: all)
  --exp <a1|a2|a3|a4|all>                                Experiment filter (default: all, shortest-first)
  --dry-run                                              Run CPU preflight & print commands without launching GPU
  --auto-shutdown                                        Sync logs & stop cloud VM on EXIT/ERR (disabled in --dry-run)
  --yes-stage-gate                                       Non-interactive approval after quantitative stop-gate checks
  --results-dir <dir>                                    Output directory for logs & JSON receipts
  --sync-uri <uri>                                       Optional s3://, gs://, or rsync destination for log upload
  --prompts-jsonl <path>                                 Optional 64-prompt JSONL for GPU Stage 0b frozen oracle
  -h, --help                                             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage)          STAGE="$2"; shift 2 ;;
    --exp)            EXP="$2"; shift 2 ;;
    --dry-run)        DRY_RUN=1; shift ;;
    --auto-shutdown)  AUTO_SHUTDOWN=1; shift ;;
    --yes-stage-gate) YES_STAGE_GATE=1; shift ;;
    --results-dir)    RESULTS_DIR="$2"; shift 2 ;;
    --sync-uri)       SYNC_URI="$2"; shift 2 ;;
    --prompts-jsonl)  PROMPTS_JSONL="$2"; shift 2 ;;
    -h|--help)        usage; exit 0 ;;
    *)                echo "[ERROR] Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

case "${STAGE}" in
  preflight|stage0a|stage0b|stage1|stage2|all) ;;
  *) echo "[ERROR] Invalid --stage '${STAGE}'" >&2; exit 2 ;;
esac

case "${EXP}" in
  a1|a2|a3|a4|all) ;;
  *) echo "[ERROR] Invalid --exp '${EXP}'" >&2; exit 2 ;;
esac

mkdir -p "${RESULTS_DIR}"

log() {
  echo "[$(date -u +"%Y-%m-%dT%H:%M:%SZ")] $*"
}

sync_results() {
  if [[ -z "${SYNC_URI}" ]]; then
    return 0
  fi
  log "Syncing results directory (${RESULTS_DIR}) -> ${SYNC_URI}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    log "[DRY-RUN] Would sync ${RESULTS_DIR} -> ${SYNC_URI}"
    return 0
  fi
  if [[ "${SYNC_URI}" == s3://* ]] && command -v aws >/dev/null 2>&1; then
    aws s3 sync "${RESULTS_DIR}" "${SYNC_URI}" --only-show-errors || true
  elif [[ "${SYNC_URI}" == gs://* ]] && command -v gsutil >/dev/null 2>&1; then
    gsutil -m rsync -r "${RESULTS_DIR}" "${SYNC_URI}" || true
  elif command -v rsync >/dev/null 2>&1; then
    rsync -az "${RESULTS_DIR}/" "${SYNC_URI}" || true
  else
    log "[WARN] No sync tool (aws/gsutil/rsync) available for SYNC_URI=${SYNC_URI}"
  fi
}

trigger_shutdown_hook() {
  if [[ "${AUTO_SHUTDOWN}" -ne 1 ]]; then
    return 0
  fi
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    log "[DRY-RUN] Auto-shutdown armed, skipping actual poweroff in dry-run mode."
    return 0
  fi
  log "Triggering auto-shutdown hook so idle GPU cannot burn budget..."
  if [[ -n "${SHUTDOWN_CMD:-}" ]]; then
    eval "${SHUTDOWN_CMD}" || true
  elif [[ -n "${RUNPOD_POD_ID:-}" ]] && command -v runpodctl >/dev/null 2>&1; then
    runpodctl stop pod "${RUNPOD_POD_ID}" || true
  elif [[ -n "${NEBIUS_INSTANCE_ID:-}" ]] && command -v nebius >/dev/null 2>&1; then
    nebius compute instance stop --id "${NEBIUS_INSTANCE_ID}" || true
  elif [[ "${ALLOW_LOCAL_POWEROFF:-0}" == "1" ]]; then
    sudo -n poweroff || poweroff || true
  else
    log "[SAFE-GUARD] Auto-shutdown requested, but no SHUTDOWN_CMD / RUNPOD_POD_ID / NEBIUS_INSTANCE_ID / ALLOW_LOCAL_POWEROFF=1 set."
  fi
}

cleanup_and_shutdown() {
  local exit_code=$?
  if [[ "${TRAP_EXECUTED}" -eq 1 ]]; then
    return "${exit_code}"
  fi
  TRAP_EXECUTED=1
  local end_epoch elapsed git_sha receipt_path
  end_epoch="$(date +%s)"
  elapsed=$((end_epoch - START_EPOCH))
  git_sha="$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo "unknown")"
  receipt_path="${RESULTS_DIR}/teardown_receipt.json"

  cat > "${receipt_path}" <<EOF
{
  "timestamp_utc": "$(date -u +"%Y-%m-%dT%H:%M:%SZ")",
  "exit_code": ${exit_code},
  "elapsed_seconds": ${elapsed},
  "stage": "${STAGE}",
  "exp": "${EXP}",
  "dry_run": ${DRY_RUN},
  "auto_shutdown_armed": ${AUTO_SHUTDOWN},
  "git_sha": "${git_sha}"
}
EOF
  log "Wrote teardown receipt: ${receipt_path} (exit_code=${exit_code}, elapsed=${elapsed}s)"
  sync_results
  trigger_shutdown_hook
  return "${exit_code}"
}

trap cleanup_and_shutdown EXIT ERR INT TERM

confirm_stage_gate() {
  local gate_name="$1"
  local est_cost="$2"
  log "=== STAGE GATE: ${gate_name} (Estimated GPU cost: ${est_cost}) ==="
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    log "[DRY-RUN] Stage gate '${gate_name}' check passed (simulated)."
    return 0
  fi
  if [[ "${YES_STAGE_GATE}" -eq 1 ]]; then
    log "Stage gate '${gate_name}' auto-approved via --yes-stage-gate."
    return 0
  fi
  if [[ ! -t 0 ]]; then
    log "[BLOCKED] Non-interactive shell reached stage gate '${gate_name}'. Pass --yes-stage-gate to authorize."
    return 1
  fi
  local reply=""
  read -r -p "Proceed past [${gate_name}] (${est_cost})? [y/N]: " reply
  if [[ "${reply}" != "y" && "${reply}" != "Y" ]]; then
    log "Halted cleanly at stage gate '${gate_name}' (zero extra GPU dollars spent)."
    exit 0
  fi
}

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    log "[DRY-RUN] $*"
  else
    log "[EXEC] $*"
    "$@"
  fi
}

# ------------------------------------------------------------------------------
# MANDATORY STEP 0: CPU Pre-Flight Verification Gate ($0.00, < 10 s)
# ------------------------------------------------------------------------------
run_cpu_preflight() {
  log "=== MANDATORY CPU PRE-FLIGHT GATE (\$0.00) ==="
  PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" \
    "${SCRIPT_DIR}/preflight_cpu_gate.py" \
    --configs-dir "${ABLATION_ROOT}/configs" \
    --json-out "${RESULTS_DIR}/preflight_receipt.json" \
    --quiet
}

# ------------------------------------------------------------------------------
# STAGE 0a: 15-Minute ($0.90) Smoke & Auto-Teardown Check
# ------------------------------------------------------------------------------
run_stage0a() {
  log "=== STAGE 0a (15 min, ~\$0.90): Smoke & Auto-Teardown Check ==="
  local cfg="${ABLATION_ROOT}/configs/smoke_15step.yaml"
  run_cmd "${PYTHON_BIN}" -m verl.trainer.main_ppo \
    --config-path "${ABLATION_ROOT}/configs" \
    --config-name "smoke_15step" \
    "trainer.default_local_dir=${RESULTS_DIR}/stage0a_smoke"
  log "Stage 0a config: ${cfg} (verify <=45s/step, 0 OOM, std(R) > 0 before Stage 0b)."
}

# ------------------------------------------------------------------------------
# STAGE 0b: 10-Minute ($0.75) Frozen-Checkpoint Neural MSE & Reversal Oracle
# ------------------------------------------------------------------------------
run_stage0b() {
  log "=== STAGE 0b (10 min, ~\$0.75): Frozen-Checkpoint Neural Oracle (ZERO Training Steps) ==="
  local out_json="${RESULTS_DIR}/stage0b_frozen_oracle.json"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    run_cmd env PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" \
      "${SCRIPT_DIR}/frozen_oracle_probe.py" \
      --model "Qwen/Qwen3-4B-Base" \
      --config "${ABLATION_ROOT}/configs/stage0_frozen_oracle.yaml" \
      --output "${out_json}"
    log "[DRY-RUN] Stage 0b decision gate checks MSE_ratio > 1.5x OR reversal_rate > 2.0% to trigger Exp A4."
    return 0
  fi

  local extra_args=()
  if [[ -n "${PROMPTS_JSONL}" ]]; then
    extra_args+=(--prompts-jsonl "${PROMPTS_JSONL}")
  fi
  PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" \
    "${SCRIPT_DIR}/frozen_oracle_probe.py" \
    --model "Qwen/Qwen3-4B-Base" \
    --config "${ABLATION_ROOT}/configs/stage0_frozen_oracle.yaml" \
    "${extra_args[@]}" \
    --output "${out_json}"
}

check_stage0b_triggers_a4() {
  local out_json="${RESULTS_DIR}/stage0b_frozen_oracle.json"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    log "[DRY-RUN] Priority #4 (Exp A4) is CONDITIONAL on ${out_json} (trigger_exp_a4 == true)."
    return 0
  fi
  if [[ ! -f "${out_json}" ]]; then
    log "[GATE] Stage 0b receipt (${out_json}) missing; skipping optional Exp A4 to save GPU budget."
    return 1
  fi
  "${PYTHON_BIN}" -c "
import json, sys
d = json.loads(open(sys.argv[1]).read())
trig = bool(d.get('stage0b_decision', {}).get('trigger_exp_a4', False))
print(f\"[GATE] Stage 0b recommendation: {d.get('stage0b_decision', {}).get('recommendation')} (trigger_exp_a4={trig})\")
sys.exit(0 if trig else 1)
" "${out_json}"
}

check_pilot_stop_gate() {
  local exp_id="$1"
  local pilot_metrics="${RESULTS_DIR}/${exp_id}_pilot_metrics.json"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    log "[DRY-RUN] Would evaluate quantitative PREREGISTRATION.md stop gate for ${exp_id} from ${pilot_metrics}"
    return 0
  fi
  if [[ ! -f "${pilot_metrics}" ]]; then
    log "[GATE-STOP] Missing pilot metrics ${pilot_metrics}; refusing to burn 3-seed GPU budget on ${exp_id}."
    return 1
  fi
  PYTHONPATH="${REPO_ROOT}:${ABLATION_ROOT}" "${PYTHON_BIN}" -c "
import json, sys
from analysis.stats_and_plots import evaluate_stage_gate
m = json.loads(open(sys.argv[2]).read())
res = evaluate_stage_gate(sys.argv[1], m)
print('[GATE]', json.dumps(res))
sys.exit(0 if res['advance'] else 1)
" "${exp_id}" "${pilot_metrics}"
}

launch_experiment_seeds() {
  local exp_id="$1"
  local cfg_name="$2"
  shift 2
  local seeds=("$@")
  for seed in "${seeds[@]}"; do
    log "Launching ${exp_id} (${cfg_name}) seed=${seed}"
    run_cmd "${PYTHON_BIN}" -m verl.trainer.main_ppo \
      --config-path "${ABLATION_ROOT}/configs" \
      --config-name "${cfg_name}" \
      "trainer.seed=${seed}" \
      "trainer.default_local_dir=${RESULTS_DIR}/${exp_id}_seed${seed}"
  done
}

# ------------------------------------------------------------------------------
# STAGE 1: Shortest-First 1-Seed Pilots (seed=42)
# ------------------------------------------------------------------------------
run_stage1_pilots() {
  log "=== STAGE 1: 1-Seed Pilots (seed=42, Shortest & Highest-Leverage First) ==="
  if [[ "${EXP}" == "all" || "${EXP}" == "a1" ]]; then
    confirm_stage_gate "Priority #1 Exp A1-Fast Pilot (seed=42)" "~2.5 GPU-hrs / ~\$9"
    launch_experiment_seeds "exp_a1" "exp_a1_binary_vs_graded" 42
  fi
  if [[ "${EXP}" == "all" || "${EXP}" == "a2" ]]; then
    confirm_stage_gate "Priority #2 Exp A2-Fast Pilot (seed=42)" "~3.0 GPU-hrs / ~\$11"
    launch_experiment_seeds "exp_a2" "exp_a2_alp_vs_thm_e9" 42
  fi
  if [[ "${EXP}" == "all" || "${EXP}" == "a3" ]]; then
    confirm_stage_gate "Priority #3 Exp A3-Fast Pilot (seed=42)" "~3.0 GPU-hrs / ~\$11"
    launch_experiment_seeds "exp_a3" "exp_a3_bf16_vs_keyed_sr" 42
  fi
  if [[ "${EXP}" == "all" || "${EXP}" == "a4" ]]; then
    if check_stage0b_triggers_a4; then
      confirm_stage_gate "Priority #4 (Conditional) Exp A4-Fast Pilot (seed=42)" "~3.0 GPU-hrs / ~\$11"
      launch_experiment_seeds "exp_a4" "exp_a4_outlier_shrinkage" 42
    else
      log "Skipped Priority #4 Exp A4-Fast (Stage 0b stop gate saved ~\$11-\$32)."
    fi
  fi
}

# ------------------------------------------------------------------------------
# STAGE 2: 3-Seed Lock (seeds 137, 2027) — ONLY for Pilots Clearing Stop Gates
# ------------------------------------------------------------------------------
run_stage2_lock() {
  log "=== STAGE 2: 3-Seed Lock (seeds 137, 2027) — Quantitative Stop-Gate Enforced ==="
  if [[ "${EXP}" == "all" || "${EXP}" == "a1" ]]; then
    if check_pilot_stop_gate "a1"; then
      confirm_stage_gate "Priority #1 Exp A1-Fast 3-Seed Lock (seeds 137, 2027)" "~5.0 add'l GPU-hrs / ~\$18"
      launch_experiment_seeds "exp_a1" "exp_a1_binary_vs_graded" 137 2027
    fi
  fi
  if [[ "${EXP}" == "all" || "${EXP}" == "a2" ]]; then
    if check_pilot_stop_gate "a2"; then
      confirm_stage_gate "Priority #2 Exp A2-Fast 3-Seed Lock (seeds 137, 2027)" "~6.0 add'l GPU-hrs / ~\$21"
      launch_experiment_seeds "exp_a2" "exp_a2_alp_vs_thm_e9" 137 2027
    fi
  fi
  if [[ "${EXP}" == "all" || "${EXP}" == "a3" ]]; then
    if check_pilot_stop_gate "a3"; then
      confirm_stage_gate "Priority #3 Exp A3-Fast 3-Seed Lock (seeds 137, 2027)" "~6.0 add'l GPU-hrs / ~\$21"
      launch_experiment_seeds "exp_a3" "exp_a3_bf16_vs_keyed_sr" 137 2027
    fi
  fi
  if [[ "${EXP}" == "all" || "${EXP}" == "a4" ]]; then
    if check_stage0b_triggers_a4 && check_pilot_stop_gate "a4"; then
      confirm_stage_gate "Priority #4 Exp A4-Fast 3-Seed Lock (seeds 137, 2027)" "~6.0 add'l GPU-hrs / ~\$21"
      launch_experiment_seeds "exp_a4" "exp_a4_outlier_shrinkage" 137 2027
    fi
  fi
}

# ==============================================================================
# Main Dispatch (Mandatory Preflight Always Runs First)
# ==============================================================================
run_cpu_preflight

case "${STAGE}" in
  preflight)
    log "Preflight-only mode complete."
    ;;
  stage0a)
    run_stage0a
    ;;
  stage0b)
    run_stage0b
    ;;
  stage1)
    run_stage1_pilots
    ;;
  stage2)
    run_stage2_lock
    ;;
  all)
    confirm_stage_gate "Stage 0a + Stage 0b Verification" "25 min / ~\$1.65"
    run_stage0a
    run_stage0b
    run_stage1_pilots
    run_stage2_lock
    ;;
esac

log "=== Stage-gated run finished cleanly (stage=${STAGE}, exp=${EXP}, dry_run=${DRY_RUN}) ==="
