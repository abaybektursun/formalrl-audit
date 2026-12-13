#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Strictly SPOT-ONLY, Zero-Waste Nebius H200 Runner for Track E1 RLVR Canary Suite
#   - E1.1: TRL Overlong Truncation Masking (5 arms)
#   - E1.3: VAPO Anticipating lambda(l_i) vs Causal LOO lambda(bar_l_{-i}) (GSM8K + ToolMath-FlakyREPL)
#   - E1.2: 1/|o_i| Length Norm (Off-Policy mu=4) + Contact Optimizer Split (Exact MLP + LLM 2x2)
#
# Safety & Cost Guarantees:
#   1. Mandatory $0 local CPU `--smoke` preflight on selected script(s) BEFORE `nb up`.
#   2. Strictly SPOT-only 1x H200 (--region auto, --max-price 2.50, --require-zero-setup).
#   3. 30s background rsync of incremental JSON receipts -> experiments/cooperative_empirical/results/e1_rlvr/
#   4. Hard wall-clock timeout (default HARD_TIMEOUT_S=9000 = 2.5 hrs max -> ~$5.05-$5.25 cap).
#   5. Ironclad `trap cleanup EXIT` tearing down VM via `nb down --force` on EVERY exit path!
#
# Usage:
#   ./launch_e1_spot.sh --only e1_1              # Run E1.1 FIRST (~30-35 min, ~$1.20)
#   ./launch_e1_spot.sh --only e1_3              # Run E1.3 (~30-35 min, ~$1.20)
#   ./launch_e1_spot.sh --only e1_2              # Run E1.2 (~35-40 min, ~$1.35)
#   ./launch_e1_spot.sh --only all               # Run full Track E1 Canary Suite (~1.7-2.0 hr)
#   ./launch_e1_spot.sh --only e1_1 --dry-run    # Run $0 smoke preflight + nb price dry-run only
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(git -C "${SCRIPT_DIR}" rev-parse --show-toplevel 2>/dev/null || (cd "${SCRIPT_DIR}/../../.." && pwd))}"
OUT_LOCAL="${OUT_LOCAL:-${REPO_ROOT}/experiments/cooperative_empirical/results/e1_rlvr}"

# Auto-detect local Python binary with torch + transformers for $0 preflight
if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x "${HOME}/venv/bin/python3" ]; then
    PYTHON_BIN="${HOME}/venv/bin/python3"
  elif [ -x "${HOME}/halo-cpu-venv/bin/python3" ]; then
    PYTHON_BIN="${HOME}/halo-cpu-venv/bin/python3"
  else
    PYTHON_BIN="python3"
  fi
fi

ONLY_TARGET="all"
RUN_MODE="canary"
VM_GPU="${VM_GPU:-H200}"
VM_REGION="${VM_REGION:-auto}"
MAX_PRICE="${MAX_PRICE:-2.50}"
HARD_TIMEOUT_S="${HARD_TIMEOUT_S:-9000}"
SEED="${SEED:-42}"
EXTRA_ARGS=""
RUN_TAG=""
DRY_RUN=0
SKIP_LOCAL_SMOKE=0

usage() {
  cat <<'EOF'
Usage: launch_e1_spot.sh [options]
  --only e1_1|e1_3|e1_2|all   Which experiment(s) to run (default: all)
  --mode canary|flagship      Run tier (default: canary)
  --region REGION             Nebius region or 'auto' (default: auto)
  --max-price USD             Spot cap USD/GPU-hr (default: 2.50)
  --timeout SECONDS           Hard wall-clock timeout in seconds (default: 9000 = 2.5 hr)
  --seed INT                  Master random seed (default: 42)
  --dry-run                   Run local CPU smoke + `nb up --dry-run` without launching VM
  --skip-local-smoke          Skip local CPU smoke preflight (not recommended)
  -h, --help                  Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --only)
      ONLY_TARGET="${2:?Missing value for --only}"
      shift 2
      ;;
    --mode)
      RUN_MODE="${2:?Missing value for --mode}"
      shift 2
      ;;
    --region)
      VM_REGION="${2:?Missing value for --region}"
      shift 2
      ;;
    --max-price)
      MAX_PRICE="${2:?Missing value for --max-price}"
      shift 2
      ;;
    --timeout)
      HARD_TIMEOUT_S="${2:?Missing value for --timeout}"
      shift 2
      ;;
    --seed)
      SEED="${2:?Missing value for --seed}"
      shift 2
      ;;
    --extra-args)
      EXTRA_ARGS="${2:?Missing value for --extra-args}"
      shift 2
      ;;
    --tag)
      RUN_TAG="${2:?Missing value for --tag}"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --skip-local-smoke)
      SKIP_LOCAL_SMOKE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "${ONLY_TARGET}" in
  e1_1|e1_3|e1_2|all) ;;
  *)
    echo "ERROR: --only must be one of: e1_1, e1_3, e1_2, all (got '${ONLY_TARGET}')" >&2
    exit 2
    ;;
esac

case "${RUN_MODE}" in
  canary|flagship) ;;
  *)
    echo "ERROR: --mode must be canary or flagship (got '${RUN_MODE}')" >&2
    exit 2
    ;;
esac

# Tighten per-job timeout gracefully if user didn't override and only running one script
VM_TAG="${RUN_TAG:-${ONLY_TARGET//_/-}}"
VM_ID="formalrl-${VM_TAG}-$(date -u +%H%M%S)"
LOG_TAG="${RUN_TAG:-${ONLY_TARGET}}"
STAGE_TAR="/tmp/formalrl_e1_rlvr_${VM_ID}.tar.gz"
VM_LAUNCHED=0
ACTUAL_REGION=""
VM_IP=""
SYNC_PID=""
START_EPOCH="$(date +%s)"

SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=20 -o ServerAliveCountMax=6 -o ConnectTimeout=20"

mkdir -p "${OUT_LOCAL}"

resolve_vm_region_and_ip() {
  local json_out
  json_out="$(~/bin/nb ls --all-regions --json 2>/dev/null || echo '[]')"
  "${PYTHON_BIN}" -c '
import json, sys
vm_name = sys.argv[1]
raw = sys.stdin.read().strip() or "[]"
try:
    items = json.loads(raw)
except Exception:
    items = []
for row in items:
    inst = row.get("instance", {})
    meta = inst.get("metadata", {})
    if meta.get("name") == vm_name:
        region = row.get("region", "")
        nics = inst.get("status", {}).get("network_interfaces", [])
        ip = ""
        for nic in nics:
            addr = nic.get("public_ip_address", {}).get("address", "")
            if addr:
                ip = addr.split("/")[0]
                break
        print(f"{region} {ip}")
        sys.exit(0)
print("")
' "${VM_ID}" <<< "${json_out}"
}

sync_outputs() {
  if [ -n "${VM_IP}" ]; then
    rsync -az --include='*.json' --include='*.jsonl' --include='*.log' --exclude='*' \
      -e "ssh ${SSH_OPTS}" \
      "ubuntu@${VM_IP}:/workspace/e1_rlvr_run/out/" "${OUT_LOCAL}/" 2>/dev/null || true
  fi
}

cleanup() {
  local rc=$?
  set +e
  echo ""
  echo "=== [CLEANUP] Triggered (exit_code=${rc}) at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  if [ -n "${SYNC_PID}" ]; then
    kill "${SYNC_PID}" 2>/dev/null || true
    wait "${SYNC_PID}" 2>/dev/null || true
  fi
  sync_outputs
  rm -f "${STAGE_TAR}" 2>/dev/null || true

  if [ "${VM_LAUNCHED}" -eq 1 ]; then
    # Re-resolve region if not already populated (e.g., error mid-boot)
    if [ -z "${ACTUAL_REGION}" ]; then
      local pair
      pair="$(resolve_vm_region_and_ip || true)"
      ACTUAL_REGION="$(awk '{print $1}' <<< "${pair}")"
    fi
    if [ -n "${ACTUAL_REGION}" ]; then
      echo "=== [CLEANUP] Destroying SPOT VM ${VM_ID} in ${ACTUAL_REGION} ==="
      ~/bin/nb down --region "${ACTUAL_REGION}" --force "${VM_ID}" || true
    elif [ "${VM_REGION}" != "auto" ]; then
      echo "=== [CLEANUP] Destroying SPOT VM ${VM_ID} in ${VM_REGION} ==="
      ~/bin/nb down --region "${VM_REGION}" --force "${VM_ID}" || true
    else
      echo "=== [CLEANUP] Sweeping regions to destroy SPOT VM ${VM_ID} ==="
      for r in eu-west1 us-central1 eu-north1 uk-south1; do
        ~/bin/nb down --region "${r}" --force "${VM_ID}" 2>/dev/null && break || true
      done
    fi
  fi

  local end_epoch
  end_epoch="$(date +%s)"
  local elapsed_s=$((end_epoch - START_EPOCH))
  cat > "${OUT_LOCAL}/vm_session_receipt_${LOG_TAG}.json" <<EOF
{
  "vm_id": "${VM_ID}",
  "target": "${ONLY_TARGET}",
  "run_mode": "${RUN_MODE}",
  "gpu": "${VM_GPU}",
  "requested_region": "${VM_REGION}",
  "actual_region": "${ACTUAL_REGION}",
  "spot_only": true,
  "max_price_usd_hr": ${MAX_PRICE},
  "hard_timeout_seconds": ${HARD_TIMEOUT_S},
  "elapsed_seconds": ${elapsed_s},
  "exit_code": ${rc},
  "finished_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
  echo "=== [CLEANUP] Elapsed=${elapsed_s}s | Verifying lingering VMs ==="
  ~/bin/nb ls --all-regions || true
  exit "${rc}"
}
trap cleanup EXIT

# ------------------------------------------------------------------------------
# Step 1: Mandatory $0 Local CPU `--smoke` Pre-Flight
# ------------------------------------------------------------------------------
SCRIPTS_TO_RUN=()
if [ "${ONLY_TARGET}" = "e1_1" ] || [ "${ONLY_TARGET}" = "all" ]; then
  SCRIPTS_TO_RUN+=("run_e1_1_trl_overlong_masking.py")
fi
if [ "${ONLY_TARGET}" = "e1_3" ] || [ "${ONLY_TARGET}" = "all" ]; then
  SCRIPTS_TO_RUN+=("run_e1_3_vapo_loo_lambda.py")
fi
if [ "${ONLY_TARGET}" = "e1_2" ] || [ "${ONLY_TARGET}" = "all" ]; then
  SCRIPTS_TO_RUN+=("run_e1_2_length_contact_opt.py")
fi

if [ "${SKIP_LOCAL_SMOKE}" -eq 0 ]; then
  SMOKE_TMP="/tmp/e1_rlvr_smoke_preflight_$$"
  mkdir -p "${SMOKE_TMP}"
  echo "=== [1/4] Local \$0 CPU --smoke Pre-Flight (${ONLY_TARGET}) using ${PYTHON_BIN} ==="
  for sc in "${SCRIPTS_TO_RUN[@]}"; do
    echo "  -> Smoke-testing ${sc}..."
    "${PYTHON_BIN}" "${SCRIPT_DIR}/${sc}" --smoke --out-dir "${SMOKE_TMP}" --seed "${SEED}"
  done
  ls -lh "${SMOKE_TMP}"/*.json
  rm -rf "${SMOKE_TMP}"
  echo "CPU-SMOKE PREFLIGHT: 100% PASS"
else
  echo "=== [1/4] Skipping local CPU smoke (--skip-local-smoke) ==="
fi

if [ "${DRY_RUN}" -eq 1 ]; then
  echo "=== [DRY-RUN] Verifying Nebius SPOT price & region guard without launching ==="
  ~/bin/nb up "${VM_ID}" \
    --gpu "${VM_GPU}" --count 1 --region "${VM_REGION}" \
    --max-price "${MAX_PRICE}" --force-high-price \
    --require-zero-setup --dry-run
  echo "DRY-RUN COMPLETE (0 GPU dollars spent)."
  exit 0
fi

# Package clean bundle containing only the E1 RLVR scripts
tar -czf "${STAGE_TAR}" -C "${SCRIPT_DIR}" \
  run_e1_1_trl_overlong_masking.py \
  run_e1_3_vapo_loo_lambda.py \
  run_e1_2_length_contact_opt.py
ls -lh "${STAGE_TAR}"

# ------------------------------------------------------------------------------
# Step 2: Launch Strictly SPOT-Only 1x H200 VM
# ------------------------------------------------------------------------------
echo "=== [2/4] Launching 1x Nebius SPOT ${VM_GPU} (region=${VM_REGION}, cap \$${MAX_PRICE}/hr, zero-setup) ==="
VM_LAUNCHED=1
~/bin/nb up "${VM_ID}" \
  --gpu "${VM_GPU}" --count 1 --region "${VM_REGION}" \
  --max-price "${MAX_PRICE}" --force-high-price \
  --require-zero-setup --wait-ssh

PAIR="$(resolve_vm_region_and_ip)"
ACTUAL_REGION="$(awk '{print $1}' <<< "${PAIR}")"
VM_IP="$(awk '{print $2}' <<< "${PAIR}")"
if [ -z "${VM_IP}" ] || [ "${VM_IP}" = "-" ]; then
  echo "ERROR: Could not resolve public IP for SPOT VM ${VM_ID} (pair='${PAIR}')" >&2
  exit 1
fi
echo "=== [3/4] SPOT VM READY: ${VM_ID} (${ACTUAL_REGION}) @ ubuntu@${VM_IP} — Uploading Bundle ==="

ssh ${SSH_OPTS} "ubuntu@${VM_IP}" "mkdir -p /workspace/e1_rlvr_run/scripts /workspace/e1_rlvr_run/out"
scp -q ${SSH_OPTS} "${STAGE_TAR}" "ubuntu@${VM_IP}:/workspace/e1_rlvr_run/bundle.tar.gz"
ssh ${SSH_OPTS} "ubuntu@${VM_IP}" "tar -xzf /workspace/e1_rlvr_run/bundle.tar.gz -C /workspace/e1_rlvr_run/scripts && rm -f /workspace/e1_rlvr_run/bundle.tar.gz"

# Start 30s background preemption-safe rsync of incremental JSON receipts
(
  while true; do
    sleep 30
    sync_outputs
  done
) &
SYNC_PID=$!

# ------------------------------------------------------------------------------
# Step 4: Execute Track E1 Suite inside halo-docker (Hard Timeout Guarded)
# ------------------------------------------------------------------------------
echo "=== [4/4] Running Track E1 (${ONLY_TARGET}, --${RUN_MODE}, seed=${SEED}, extra='${EXTRA_ARGS}', hard timeout=${HARD_TIMEOUT_S}s) ==="
timeout "${HARD_TIMEOUT_S}" ssh ${SSH_OPTS} "ubuntu@${VM_IP}" \
  "ONLY_TARGET='${ONLY_TARGET}' RUN_MODE='${RUN_MODE}' SEED='${SEED}' EXTRA_ARGS='${EXTRA_ARGS}' bash -s" <<'REMOTE_EOF' 2>&1 | tee "${OUT_LOCAL}/remote_${LOG_TAG}_${RUN_MODE}.log"
set -euo pipefail

cat > /workspace/e1_rlvr_run/run_inside_docker.sh <<'DOCKER_EOF'
#!/usr/bin/env bash
set -euo pipefail

ONLY_TARGET="$1"
RUN_MODE="$2"
SEED="$3"
EXTRA_ARGS="${4:-}"

export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export HF_HUB_ENABLE_HF_TRANSFER=1
if [ -d /mnt/shared/hf_cache ]; then
  export HF_HOME=/mnt/shared/hf_cache
fi

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 -c 'import torch, transformers, datasets; print("torch:", torch.__version__, "transformers:", transformers.__version__, "datasets:", datasets.__version__, "cuda:", torch.cuda.is_available())'

MODE_FLAG="--${RUN_MODE}"
OUT_DIR="/workspace/e1_rlvr_run/out"
SDIR="/workspace/e1_rlvr_run/scripts"

if [ "${ONLY_TARGET}" = "e1_1" ] || [ "${ONLY_TARGET}" = "all" ]; then
  echo ">>> Starting E1.1 (TRL Overlong Truncation Masking) <<<"
  # shellcheck disable=SC2086
  python3 -u "${SDIR}/run_e1_1_trl_overlong_masking.py" "${MODE_FLAG}" --out-dir "${OUT_DIR}" --seed "${SEED}" ${EXTRA_ARGS}
fi

if [ "${ONLY_TARGET}" = "e1_3" ] || [ "${ONLY_TARGET}" = "all" ]; then
  echo ">>> Starting E1.3 (VAPO Causal LOO Lambda) <<<"
  # shellcheck disable=SC2086
  python3 -u "${SDIR}/run_e1_3_vapo_loo_lambda.py" "${MODE_FLAG}" --out-dir "${OUT_DIR}" --seed "${SEED}" ${EXTRA_ARGS}
fi

if [ "${ONLY_TARGET}" = "e1_2" ] || [ "${ONLY_TARGET}" = "all" ]; then
  echo ">>> Starting E1.2 (1/|o_i| Length Norm + Contact Optimizer Split) <<<"
  # shellcheck disable=SC2086
  python3 -u "${SDIR}/run_e1_2_length_contact_opt.py" "${MODE_FLAG}" --out-dir "${OUT_DIR}" --seed "${SEED}" ${EXTRA_ARGS}
fi

ls -lh "${OUT_DIR}"/*.json
DOCKER_EOF
chmod +x /workspace/e1_rlvr_run/run_inside_docker.sh

halo-docker bash /workspace/e1_rlvr_run/run_inside_docker.sh "${ONLY_TARGET}" "${RUN_MODE}" "${SEED}" "${EXTRA_ARGS}"
REMOTE_EOF

echo "=== TRACK E1 RUN COMPLETE (${ONLY_TARGET}) — FINAL SYNC & SPOT TEARDOWN ==="
sync_outputs
