#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Strictly SPOT-ONLY, Zero-Waste Nebius 1x H200 Unified Launcher for Wave B v0.9.0
#   - g2_s1  : G2-S1 TRL `scale_rewards='group'` + DAPO Soft Ramp (4-Arm Orthogonal)
#   - g5a_s1 : G5a-S1 Live PairRM-hf + Qwen2.5-1.5B SPPO (E5 PairwiseLOOLowerBound)
#   - g3_s1  : G3-S1 U-Stein RL v2 on Qwen2.5-3B-Instruct (6-Arm + X3 2-Fold Cross-Fit)
#   - g4_s1  : G4-S1 Full-Weight BF16 Qwen2.5-1.5B GradedGRPOFrobenius (G=8 & G=32)
#
# Safety & Cost Guarantees:
#   1. Mandatory $0 local CPU `--smoke` preflight on selected script BEFORE `nb up`.
#   2. Strictly SPOT-only 1x H200 (--region auto, --max-price 2.50, --force-high-price
#      --require-zero-setup).
#   3. 30s background preemption-safe rsync of incremental JSON receipts & logs ->
#      experiments/v090_empirical/results/wave_b/ (or --out-dir).
#   4. Hard wall-clock timeout (default HARD_TIMEOUT_S=9000 = 2.5 hrs).
#   5. Unique `vm_session_receipt_${VM_ID}.json`, ironclad `trap cleanup EXIT`
#      (`~/bin/nb down --force`), and all-region `nb ls` confirmation.
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(git -C "${SCRIPT_DIR}" rev-parse --show-toplevel 2>/dev/null || (cd "${SCRIPT_DIR}/../.." && pwd))}"
TIER2_DIR="${REPO_ROOT}/experiments/cooperative_empirical/tier2_flagships"
OUT_LOCAL="${OUT_LOCAL:-${REPO_ROOT}/experiments/v090_empirical/results/wave_b}"
NB_BIN="${NB_BIN:-${HOME}/bin/nb}"

# Default local PYTHON_BIN: auto-select a Python with torch + transformers for LLM --smoke.
if [ -z "${PYTHON_BIN:-}" ]; then
  _CANDIDATES=(
    "${VIRTUAL_ENV:+${VIRTUAL_ENV}/bin/python}"
    "${HOME}/venv/bin/python3"
    "python3"
  )
  for _py in "${_CANDIDATES[@]}"; do
    [ -n "${_py}" ] || continue
    if command -v "${_py}" >/dev/null 2>&1 || [ -x "${_py}" ]; then
      if "${_py}" -c "import torch, transformers" >/dev/null 2>&1; then
        PYTHON_BIN="${_py}"
        break
      fi
    fi
  done
  if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "${VIRTUAL_ENV}/bin/python" ]; then
      PYTHON_BIN="${VIRTUAL_ENV}/bin/python"
    elif [ -x "${HOME}/venv/bin/python3" ]; then
      PYTHON_BIN="${HOME}/venv/bin/python3"
    else
      PYTHON_BIN="python3"
    fi
  fi
fi

TARGET=""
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
Usage: launch_v090_spot.sh --target <TARGET> [options]
  --target g2_s1|g5a_s1|g3_s1|g4_s1   Wave B GPU experiment target (required)
  --tag TAG                           Optional run tag for VM ID and remote log naming
  --seed INT                          Master random seed (default: 42)
  --extra-args "..."                  Additional CLI flags forwarded to target Python script
  --timeout SECONDS                   Hard wall-clock timeout in seconds (default: 9000)
  --region REGION                     Nebius region or 'auto' (default: auto)
  --max-price USD                     Spot cap USD/GPU-hr (default: 2.50)
  --out-dir DIR                       Local directory for synced JSONs/logs
                                      (default: experiments/v090_empirical/results/wave_b)
  --gpu GPU                           Nebius GPU type override (default: H200)
  --dry-run                           Run $0 local CPU --smoke + `nb up --dry-run` without launching
  --skip-local-smoke                  Skip mandatory $0 local CPU --smoke preflight (not recommended)
  -h, --help                          Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --target)
      TARGET="${2:?Missing value for --target}"
      shift 2
      ;;
    --tag)
      RUN_TAG="${2:?Missing value for --tag}"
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
    --timeout)
      HARD_TIMEOUT_S="${2:?Missing value for --timeout}"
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
    --out-dir)
      OUT_LOCAL="${2:?Missing value for --out-dir}"
      shift 2
      ;;
    --gpu)
      VM_GPU="${2:?Missing value for --gpu}"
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

case "${TARGET}" in
  g2_s1)
    TARGET_SCRIPT="run_g2_s1_trl_group_soft_ramp.py"
    ;;
  g5a_s1)
    TARGET_SCRIPT="run_g5a_s1_pairrm_sppo.py"
    ;;
  g3_s1)
    TARGET_SCRIPT="run_g3_s1_ustein_3b_rlvr.py"
    ;;
  g4_s1)
    TARGET_SCRIPT="run_g4_s1_graded_curl_llm.py"
    ;;
  *)
    echo "ERROR: --target must be one of: g2_s1, g5a_s1, g3_s1, g4_s1 (got '${TARGET}')" >&2
    usage >&2
    exit 2
    ;;
esac

if [ ! -f "${SCRIPT_DIR}/${TARGET_SCRIPT}" ]; then
  echo "ERROR: Target script not found: ${SCRIPT_DIR}/${TARGET_SCRIPT}" >&2
  exit 1
fi

if [ ! -x "${NB_BIN}" ]; then
  echo "ERROR: Nebius CLI binary not found or not executable: ${NB_BIN}" >&2
  exit 1
fi

NB_SPOT_ARGS=()
if "${NB_BIN}" up --help 2>&1 | grep -q -- '--spot'; then
  NB_SPOT_ARGS+=(--spot)
fi

RAW_TAG="${RUN_TAG:-${TARGET}}"
VM_TAG="$(printf '%s' "${RAW_TAG}" | tr '[:upper:]_' '[:lower:]-' | tr -cd 'a-z0-9-')"
VM_ID="formalrl-v090-${VM_TAG}-$(date -u +%H%M%S)"
LOG_TAG="${RUN_TAG:-${TARGET}}"
STAGE_DIR="/tmp/formalrl_v090_stage_${VM_ID}"
STAGE_TAR="/tmp/formalrl_v090_bundle_${VM_ID}.tar.gz"
SMOKE_TMP=""
VM_LAUNCHED=0
ACTUAL_REGION=""
VM_IP=""
SYNC_PID=""
SYNC_IS_PGROUP=0
CLEANUP_DONE=0
START_EPOCH="$(date +%s)"

SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=20 -o ServerAliveCountMax=6 -o ConnectTimeout=20"

mkdir -p "${OUT_LOCAL}"

resolve_vm_region_and_ip() {
  local json_out
  json_out="$("${NB_BIN}" ls --all-regions --json 2>/dev/null || echo '[]')"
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
    rsync -az --include='*.json' --include='*.jsonl' --include='*.log' --include='*.md' --exclude='*' \
      -e "ssh ${SSH_OPTS}" \
      "ubuntu@${VM_IP}:/workspace/v090_empirical_run/out/" "${OUT_LOCAL}/" 2>/dev/null || true
  fi
}

on_signal() {
  local sig_rc="$1"
  exit "${sig_rc}"
}

cleanup() {
  local rc=$?
  if [ "${CLEANUP_DONE}" -eq 1 ]; then
    return "${rc}"
  fi
  CLEANUP_DONE=1
  set +e
  echo ""
  echo "=== [CLEANUP] Triggered (exit_code=${rc}) at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  if [ -n "${SYNC_PID}" ]; then
    if [ "${SYNC_IS_PGROUP:-0}" -eq 1 ]; then
      kill -TERM -- "-${SYNC_PID}" 2>/dev/null || kill -TERM "${SYNC_PID}" 2>/dev/null || true
    else
      pkill -TERM -P "${SYNC_PID}" 2>/dev/null || true
      kill -TERM "${SYNC_PID}" 2>/dev/null || true
    fi
    wait "${SYNC_PID}" 2>/dev/null || true
  fi
  sync_outputs
  rm -rf "${STAGE_DIR}" "${STAGE_TAR}" ${SMOKE_TMP:+"${SMOKE_TMP}"} 2>/dev/null || true

  if [ "${VM_LAUNCHED}" -eq 1 ]; then
    if [ -z "${ACTUAL_REGION}" ]; then
      local pair
      pair="$(resolve_vm_region_and_ip || true)"
      ACTUAL_REGION="$(awk '{print $1}' <<< "${pair}")"
    fi
    if [ -n "${ACTUAL_REGION}" ]; then
      echo "=== [CLEANUP] Destroying SPOT VM ${VM_ID} in ${ACTUAL_REGION} ==="
      "${NB_BIN}" down --region "${ACTUAL_REGION}" --force "${VM_ID}" || true
    elif [ "${VM_REGION}" != "auto" ]; then
      echo "=== [CLEANUP] Destroying SPOT VM ${VM_ID} in ${VM_REGION} ==="
      "${NB_BIN}" down --region "${VM_REGION}" --force "${VM_ID}" || true
    else
      echo "=== [CLEANUP] Sweeping all regions to destroy SPOT VM ${VM_ID} ==="
      for r in eu-west1 us-central1 eu-north1 uk-south1; do
        "${NB_BIN}" down --region "${r}" --force "${VM_ID}" 2>/dev/null || true
      done
    fi
  fi

  local end_epoch
  end_epoch="$(date +%s)"
  local elapsed_s=$((end_epoch - START_EPOCH))
  if [ "${VM_LAUNCHED}" -eq 1 ]; then
    local seed_json
    if [[ "${SEED}" =~ ^-?[0-9]+$ ]]; then
      seed_json="${SEED}"
    else
      seed_json="$("${PYTHON_BIN}" -c 'import json, sys; print(json.dumps(sys.argv[1]))' "${SEED}" 2>/dev/null || printf '"%s"' "${SEED//\"/\\\"}")"
    fi
    cat > "${OUT_LOCAL}/vm_session_receipt_${VM_ID}.json" <<EOF
{
  "suite": "v090_wave_b_empirical",
  "vm_id": "${VM_ID}",
  "target": "${TARGET}",
  "target_script": "${TARGET_SCRIPT}",
  "run_tag": "${LOG_TAG}",
  "seed": ${seed_json},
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
    echo "=== [CLEANUP] Receipt -> ${OUT_LOCAL}/vm_session_receipt_${VM_ID}.json | Elapsed=${elapsed_s}s ==="
  elif [ "${DRY_RUN}" -eq 1 ]; then
    echo "=== [CLEANUP] Dry-run complete | Elapsed=${elapsed_s}s (0 GPU dollars spent) ==="
  else
    echo "=== [CLEANUP] Exited before VM launch (exit_code=${rc}) | Elapsed=${elapsed_s}s (0 GPU dollars spent) ==="
  fi

  if [ "${VM_LAUNCHED}" -eq 1 ]; then
    echo "=== [CLEANUP] Verifying 0 lingering VMs across all regions ==="
    "${NB_BIN}" ls --all-regions || true
  fi
  exit "${rc}"
}
trap 'on_signal 130' INT
trap 'on_signal 143' TERM
trap cleanup EXIT

# ------------------------------------------------------------------------------
# Step 1: Mandatory $0 Local CPU `--smoke` Pre-Flight
# ------------------------------------------------------------------------------
if [ "${SKIP_LOCAL_SMOKE}" -eq 0 ]; then
  SMOKE_TMP="/tmp/v090_wave_b_smoke_preflight_$$"
  mkdir -p "${SMOKE_TMP}"
  echo "=== [1/4] Mandatory \$0 Local CPU --smoke Pre-Flight (${TARGET} -> ${TARGET_SCRIPT}) using ${PYTHON_BIN} ==="
  case "${TARGET}" in
    g2_s1)
      "${PYTHON_BIN}" "${SCRIPT_DIR}/${TARGET_SCRIPT}" --smoke --out-dir "${SMOKE_TMP}" --seeds "${SEED}"
      ;;
    g5a_s1)
      "${PYTHON_BIN}" "${SCRIPT_DIR}/${TARGET_SCRIPT}" --smoke --out-dir "${SMOKE_TMP}" --seed "${SEED}"
      ;;
    g3_s1)
      "${PYTHON_BIN}" "${TIER2_DIR}/ustein_v2.py" >/dev/null
      "${PYTHON_BIN}" "${SCRIPT_DIR}/${TARGET_SCRIPT}" --smoke --out-dir "${SMOKE_TMP}" --seed "${SEED}"
      ;;
    g4_s1)
      "${PYTHON_BIN}" "${SCRIPT_DIR}/${TARGET_SCRIPT}" --smoke --out-dir "${SMOKE_TMP}" --seed "${SEED}"
      ;;
  esac
  ls -lh "${SMOKE_TMP}"/*.json
  rm -rf "${SMOKE_TMP}"
  SMOKE_TMP=""
  echo "CPU-SMOKE PREFLIGHT: 100% PASS"
else
  echo "=== [1/4] Skipping local CPU smoke (--skip-local-smoke) ==="
fi

# Build clean bundle containing tier2_common.py, ustein_v2.py, and all existing run_g*.py scripts
mkdir -p "${STAGE_DIR}"
for _shared in "${TIER2_DIR}/tier2_common.py" "${TIER2_DIR}/ustein_v2.py"; do
  if [ -f "${_shared}" ]; then
    cp "${_shared}" "${STAGE_DIR}/"
  else
    echo "ERROR: Required shared module missing: ${_shared}" >&2
    exit 1
  fi
done
shopt -s nullglob
_RUN_SCRIPTS=("${SCRIPT_DIR}"/run_g*.py)
shopt -u nullglob
if [ "${#_RUN_SCRIPTS[@]}" -eq 0 ]; then
  echo "ERROR: No run_g*.py scripts found in ${SCRIPT_DIR}" >&2
  exit 1
fi
for _sc in "${_RUN_SCRIPTS[@]}"; do
  cp "${_sc}" "${STAGE_DIR}/"
done
tar -czf "${STAGE_TAR}" -C "${STAGE_DIR}" .
rm -rf "${STAGE_DIR}"

if [ "${DRY_RUN}" -eq 1 ]; then
  echo "=== [DRY-RUN] Verified bundle contents (${STAGE_TAR}) ==="
  tar -tzf "${STAGE_TAR}"
  echo "=== [DRY-RUN] Verifying Nebius SPOT price & region guard without launching ==="
  "${NB_BIN}" up "${VM_ID}" \
    ${NB_SPOT_ARGS[@]+"${NB_SPOT_ARGS[@]}"} \
    --gpu "${VM_GPU}" --count 1 --region "${VM_REGION}" \
    --max-price "${MAX_PRICE}" --force-high-price \
    --require-zero-setup --dry-run
  echo "DRY-RUN COMPLETE (0 GPU dollars spent)."
  exit 0
fi

ls -lh "${STAGE_TAR}"

# ------------------------------------------------------------------------------
# Step 2: Launch Strictly SPOT-Only 1x H200 VM
# ------------------------------------------------------------------------------
echo "=== [2/4] Launching 1x Nebius SPOT ${VM_GPU} (region=${VM_REGION}, cap \$${MAX_PRICE}/hr, zero-setup) ==="
VM_LAUNCHED=1
"${NB_BIN}" up "${VM_ID}" \
  ${NB_SPOT_ARGS[@]+"${NB_SPOT_ARGS[@]}"} \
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

ssh ${SSH_OPTS} "ubuntu@${VM_IP}" "mkdir -p /workspace/v090_empirical_run/scripts /workspace/v090_empirical_run/out"
scp -q ${SSH_OPTS} "${STAGE_TAR}" "ubuntu@${VM_IP}:/workspace/v090_empirical_run/bundle.tar.gz"
ssh ${SSH_OPTS} "ubuntu@${VM_IP}" "tar -xzf /workspace/v090_empirical_run/bundle.tar.gz -C /workspace/v090_empirical_run/scripts && rm -f /workspace/v090_empirical_run/bundle.tar.gz"

# Start 30s background preemption-safe rsync of incremental JSON receipts & logs
# in its own process group so cleanup kills sleep/rsync children cleanly.
if command -v setsid >/dev/null 2>&1; then
  setsid bash -c '
    trap "exit 0" TERM INT
    while true; do
      sleep 30 &
      wait $! || exit 0
      rsync -az --include="*.json" --include="*.jsonl" --include="*.log" --include="*.md" --exclude="*" \
        -e "ssh $1" \
        "ubuntu@$2:/workspace/v090_empirical_run/out/" "$3/" 2>/dev/null || true
    done
  ' _ "${SSH_OPTS}" "${VM_IP}" "${OUT_LOCAL}" &
  SYNC_PID=$!
  SYNC_IS_PGROUP=1
else
  (
    trap 'kill 0 2>/dev/null || true; exit 0' TERM INT
    while true; do
      sleep 30 &
      wait $! || exit 0
      sync_outputs
    done
  ) &
  SYNC_PID=$!
  SYNC_IS_PGROUP=0
fi

# ------------------------------------------------------------------------------
# Step 4: Execute Wave B Target inside halo-docker via Script File (Timeout Guarded)
# ------------------------------------------------------------------------------
echo "=== [4/4] Running Wave B Target=${TARGET} (tag=${LOG_TAG}, seed=${SEED}, extra='${EXTRA_ARGS}', timeout=${HARD_TIMEOUT_S}s) ==="
Q_TARGET="$(printf '%q' "${TARGET}")"
Q_TARGET_SCRIPT="$(printf '%q' "${TARGET_SCRIPT}")"
Q_SEED="$(printf '%q' "${SEED}")"
Q_LOG_TAG="$(printf '%q' "${LOG_TAG}")"
Q_EXTRA_ARGS="$(printf '%q' "${EXTRA_ARGS}")"
timeout "${HARD_TIMEOUT_S}" ssh ${SSH_OPTS} "ubuntu@${VM_IP}" \
  "TARGET=${Q_TARGET} TARGET_SCRIPT=${Q_TARGET_SCRIPT} SEED=${Q_SEED} LOG_TAG=${Q_LOG_TAG} EXTRA_ARGS=${Q_EXTRA_ARGS} bash -s" <<'REMOTE_EOF' 2>&1 | tee "${OUT_LOCAL}/remote_${VM_ID}.log"
set -euo pipefail

cat > /workspace/v090_empirical_run/run_inside_docker.sh <<'DOCKER_EOF'
#!/usr/bin/env bash
set -euo pipefail

TARGET="$1"
TARGET_SCRIPT="$2"
SEED="$3"
LOG_TAG="$4"
EXTRA_ARGS="${5:-}"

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

SDIR="/workspace/v090_empirical_run/scripts"
OUT_DIR="/workspace/v090_empirical_run/out"
SAFE_LOG_TAG="$(printf '%s' "${LOG_TAG}" | tr -cd 'A-Za-z0-9._-')"
SAFE_SEED="$(printf '%s' "${SEED}" | tr ',' '_' | tr -cd 'A-Za-z0-9._-')"
if [ -n "${SAFE_LOG_TAG}" ] && [ "${SAFE_LOG_TAG}" != "${TARGET}" ]; then
  LOG_FILE="${OUT_DIR}/${TARGET}_${SAFE_LOG_TAG}_s${SAFE_SEED}.log"
else
  LOG_FILE="${OUT_DIR}/${TARGET}_s${SAFE_SEED}.log"
fi

case "${TARGET}" in
  g2_s1)
    echo ">>> Starting G2-S1: TRL scale_rewards='group' + DAPO Soft Ramp (4-Arm) <<<"
    # shellcheck disable=SC2086
    python3 -u "${SDIR}/${TARGET_SCRIPT}" --out-dir "${OUT_DIR}" --seeds "${SEED}" ${EXTRA_ARGS} \
      2>&1 | tee "${LOG_FILE}"
    ;;
  g5a_s1)
    echo ">>> Starting G5a-S1: Live PairRM-hf + Qwen2.5-1.5B SPPO (E5 PairwiseLOOLowerBound) <<<"
    # shellcheck disable=SC2086
    python3 -u "${SDIR}/${TARGET_SCRIPT}" --out-dir "${OUT_DIR}" --seed "${SEED}" ${EXTRA_ARGS} \
      2>&1 | tee "${LOG_FILE}"
    ;;
  g3_s1)
    echo ">>> Verifying U-Stein RL v2 unit tests on GPU container <<<"
    python3 -u "${SDIR}/ustein_v2.py"
    echo ">>> Starting G3-S1: U-Stein RL v2 3B Head-to-Head + X3 2-Fold Cross-Fit <<<"
    # shellcheck disable=SC2086
    python3 -u "${SDIR}/${TARGET_SCRIPT}" --full --out-dir "${OUT_DIR}" --seed "${SEED}" ${EXTRA_ARGS} \
      2>&1 | tee "${LOG_FILE}"
    ;;
  g4_s1)
    echo ">>> Starting G4-S1: Full-Weight BF16 Qwen2.5-1.5B GradedGRPOFrobenius <<<"
    # shellcheck disable=SC2086
    python3 -u "${SDIR}/${TARGET_SCRIPT}" --out-dir "${OUT_DIR}" --seed "${SEED}" ${EXTRA_ARGS} \
      2>&1 | tee "${LOG_FILE}"
    ;;
  *)
    echo "ERROR: Unexpected target inside docker: ${TARGET}" >&2
    exit 2
    ;;
esac

ls -lh "${OUT_DIR}"/*.json
DOCKER_EOF
chmod +x /workspace/v090_empirical_run/run_inside_docker.sh

halo-docker bash /workspace/v090_empirical_run/run_inside_docker.sh "${TARGET}" "${TARGET_SCRIPT}" "${SEED}" "${LOG_TAG}" "${EXTRA_ARGS}"
REMOTE_EOF

echo "=== WAVE B RUN COMPLETE (${TARGET}) — FINAL SYNC & SPOT TEARDOWN ==="
sync_outputs
