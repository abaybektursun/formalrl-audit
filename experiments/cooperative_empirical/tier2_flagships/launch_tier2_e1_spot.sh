#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Strictly SPOT-ONLY, Zero-Waste Nebius 1x H200 Runner for Tier-2 Flagships F3/F4/F5
#   - f3_e11        : F3 Confound-Free Full-Weight BF16 E1.1 v2 TRL Overlong Masking (7 orthogonal arms)
#   - f4_part_a     : F4 Part A Full-Weight BF16 ExactRLVR Orthogonal Ladder (mu=4 disjoint, 6 arms)
#   - f4_part_b_h10 : F4 Part B Full-Weight BF16 THM-H10 Keyed SR Precision Sub-Ladder (4 arms)
#   - f4_part_c_opt : F4 Part C Real Full-Weight Qwen2.5-1.5B Converged AdamW/RMSProp/Muon Contact Split
#   - f5_kto        : F5 TRL KTOTrainer Micro-Batch Clamp-after-EMA Fix (4 arms x beta in {0.1, 0.5})
#
# Safety & Cost Guarantees:
#   1. Mandatory $0 local CPU `--smoke` preflight on selected script BEFORE `nb up`.
#   2. Strictly SPOT-only 1x H200 (--region auto, --max-price 2.50, --force-high-price --require-zero-setup).
#   3. 30s background rsync of incremental JSON receipts -> experiments/cooperative_empirical/results/tier2_flagships/
#   4. Hard wall-clock timeout (default HARD_TIMEOUT_S=9000 = 2.5 hrs).
#   5. Unique `vm_session_receipt_${VM_ID}.json` & ironclad `trap cleanup EXIT` (`nb down --force`).
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(git -C "${SCRIPT_DIR}" rev-parse --show-toplevel 2>/dev/null || (cd "${SCRIPT_DIR}/../../.." && pwd))}"
OUT_LOCAL="${OUT_LOCAL:-${REPO_ROOT}/experiments/cooperative_empirical/results/tier2_flagships}"
NB_BIN="${NB_BIN:-${HOME}/bin/nb}"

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
Usage: launch_tier2_e1_spot.sh --target <TARGET> [options]
  --target f3_e11|f4_part_a|f4_part_b_h10|f4_part_c_opt|f5_kto  Target flagship run (required)
  --tag TAG                      Optional run tag for VM ID and remote log naming
  --extra-args "..."             Additional CLI flags forwarded to the target Python script
  --timeout SECONDS              Hard wall-clock timeout in seconds (default: 9000)
  --region REGION                Nebius region or 'auto' (default: auto)
  --max-price USD                Spot cap USD/GPU-hr (default: 2.50)
  --seed INT                     Master random seed (default: 42)
  --dry-run                      Run local CPU smoke + `nb up --dry-run` without launching VM
  --skip-local-smoke             Skip mandatory $0 local CPU smoke preflight (not recommended)
  -h, --help                     Show this help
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
    --seed)
      SEED="${2:?Missing value for --seed}"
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
  f3_e11|f4_part_a|f4_part_b_h10|f4_part_c_opt|f5_kto) ;;
  *)
    echo "ERROR: --target must be one of: f3_e11, f4_part_a, f4_part_b_h10, f4_part_c_opt, f5_kto (got '${TARGET}')" >&2
    usage >&2
    exit 2
    ;;
esac

VM_TAG="${RUN_TAG:-${TARGET//_/-}}"
VM_ID="formalrl-t2-${VM_TAG}-$(date -u +%H%M%S)"
LOG_TAG="${RUN_TAG:-${TARGET}}"
STAGE_TAR="/tmp/formalrl_tier2_f345_${VM_ID}.tar.gz"
VM_LAUNCHED=0
ACTUAL_REGION=""
VM_IP=""
SYNC_PID=""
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
    rsync -az --include='*.json' --include='*.jsonl' --include='*.log' --exclude='*' \
      -e "ssh ${SSH_OPTS}" \
      "ubuntu@${VM_IP}:/workspace/tier2_flagships_run/out/" "${OUT_LOCAL}/" 2>/dev/null || true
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
      echo "=== [CLEANUP] Sweeping regions to destroy SPOT VM ${VM_ID} ==="
      for r in eu-west1 us-central1 eu-north1 uk-south1; do
        "${NB_BIN}" down --region "${r}" --force "${VM_ID}" 2>/dev/null && break || true
      done
    fi
  fi

  local end_epoch
  end_epoch="$(date +%s)"
  local elapsed_s=$((end_epoch - START_EPOCH))
  cat > "${OUT_LOCAL}/vm_session_receipt_${VM_ID}.json" <<EOF
{
  "vm_id": "${VM_ID}",
  "target": "${TARGET}",
  "run_tag": "${LOG_TAG}",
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
  if [ "${VM_LAUNCHED}" -eq 1 ]; then
    "${NB_BIN}" ls --all-regions || true
  fi
  exit "${rc}"
}
trap cleanup EXIT

# ------------------------------------------------------------------------------
# Step 1: Mandatory $0 Local CPU `--smoke` Pre-Flight
# ------------------------------------------------------------------------------
if [ "${SKIP_LOCAL_SMOKE}" -eq 0 ]; then
  SMOKE_TMP="/tmp/tier2_f345_smoke_preflight_$$"
  mkdir -p "${SMOKE_TMP}"
  echo "=== [1/4] Mandatory \$0 Local CPU --smoke Pre-Flight (${TARGET}) using ${PYTHON_BIN} ==="
  case "${TARGET}" in
    f3_e11)
      "${PYTHON_BIN}" "${SCRIPT_DIR}/run_f3_e1_1_v2_trl_orthogonal.py" --smoke --out-dir "${SMOKE_TMP}" --seeds "${SEED}"
      ;;
    f4_part_a)
      "${PYTHON_BIN}" "${SCRIPT_DIR}/run_f4_exactrlvr_and_h10.py" --smoke --part part_a --out-dir "${SMOKE_TMP}" --seed "${SEED}"
      ;;
    f4_part_b_h10)
      "${PYTHON_BIN}" "${SCRIPT_DIR}/run_f4_exactrlvr_and_h10.py" --smoke --part part_b_h10 --out-dir "${SMOKE_TMP}" --seed "${SEED}"
      ;;
    f4_part_c_opt)
      "${PYTHON_BIN}" "${SCRIPT_DIR}/run_f4_exactrlvr_and_h10.py" --smoke --part part_c_opt --out-dir "${SMOKE_TMP}" --seed "${SEED}"
      ;;
    f5_kto)
      "${PYTHON_BIN}" "${SCRIPT_DIR}/run_f5_trl_kto_clamp_after_ema.py" --smoke --out-dir "${SMOKE_TMP}" --seed "${SEED}"
      ;;
  esac
  ls -lh "${SMOKE_TMP}"/*.json
  rm -rf "${SMOKE_TMP}"
  echo "CPU-SMOKE PREFLIGHT: 100% PASS"
else
  echo "=== [1/4] Skipping local CPU smoke (--skip-local-smoke) ==="
fi

if [ "${DRY_RUN}" -eq 1 ]; then
  echo "=== [DRY-RUN] Verifying Nebius SPOT price & region guard without launching ==="
  "${NB_BIN}" up "${VM_ID}" \
    --gpu "${VM_GPU}" --count 1 --region "${VM_REGION}" \
    --max-price "${MAX_PRICE}" --force-high-price \
    --require-zero-setup --dry-run
  echo "DRY-RUN COMPLETE (0 GPU dollars spent)."
  exit 0
fi

# Package clean bundle containing shared invariants + all 3 flagship scripts
tar -czf "${STAGE_TAR}" -C "${SCRIPT_DIR}" \
  tier2_common.py \
  run_f3_e1_1_v2_trl_orthogonal.py \
  run_f4_exactrlvr_and_h10.py \
  run_f5_trl_kto_clamp_after_ema.py
ls -lh "${STAGE_TAR}"

# ------------------------------------------------------------------------------
# Step 2: Launch Strictly SPOT-Only 1x H200 VM
# ------------------------------------------------------------------------------
echo "=== [2/4] Launching 1x Nebius SPOT ${VM_GPU} (region=${VM_REGION}, cap \$${MAX_PRICE}/hr, zero-setup) ==="
VM_LAUNCHED=1
"${NB_BIN}" up "${VM_ID}" \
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

ssh ${SSH_OPTS} "ubuntu@${VM_IP}" "mkdir -p /workspace/tier2_flagships_run/scripts /workspace/tier2_flagships_run/out"
scp -q ${SSH_OPTS} "${STAGE_TAR}" "ubuntu@${VM_IP}:/workspace/tier2_flagships_run/bundle.tar.gz"
ssh ${SSH_OPTS} "ubuntu@${VM_IP}" "tar -xzf /workspace/tier2_flagships_run/bundle.tar.gz -C /workspace/tier2_flagships_run/scripts && rm -f /workspace/tier2_flagships_run/bundle.tar.gz"

# Start 30s background preemption-safe rsync of incremental JSON receipts
(
  while true; do
    sleep 30
    sync_outputs
  done
) &
SYNC_PID=$!

# ------------------------------------------------------------------------------
# Step 4: Execute Flagship Target inside halo-docker via Script File (Timeout Guarded)
# ------------------------------------------------------------------------------
echo "=== [4/4] Running Tier-2 Target=${TARGET} (tag=${LOG_TAG}, seed=${SEED}, extra='${EXTRA_ARGS}', timeout=${HARD_TIMEOUT_S}s) ==="
timeout "${HARD_TIMEOUT_S}" ssh ${SSH_OPTS} "ubuntu@${VM_IP}" \
  "TARGET='${TARGET}' SEED='${SEED}' EXTRA_ARGS='${EXTRA_ARGS}' bash -s" <<'REMOTE_EOF' 2>&1 | tee "${OUT_LOCAL}/remote_${VM_ID}.log"
set -euo pipefail

cat > /workspace/tier2_flagships_run/run_inside_docker.sh <<'DOCKER_EOF'
#!/usr/bin/env bash
set -euo pipefail

TARGET="$1"
SEED="$2"
EXTRA_ARGS="${3:-}"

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

OUT_DIR="/workspace/tier2_flagships_run/out"
SDIR="/workspace/tier2_flagships_run/scripts"

case "${TARGET}" in
  f3_e11)
    echo ">>> Starting F3: Confound-Free Full-Weight BF16 E1.1 v2 TRL Overlong Masking <<<"
    # shellcheck disable=SC2086
    python3 -u "${SDIR}/run_f3_e1_1_v2_trl_orthogonal.py" --out-dir "${OUT_DIR}" --seeds "${SEED}" ${EXTRA_ARGS}
    ;;
  f4_part_a)
    echo ">>> Starting F4 Part A: Full-Weight BF16 ExactRLVR Orthogonal Ladder (mu=4 disjoint) <<<"
    # shellcheck disable=SC2086
    python3 -u "${SDIR}/run_f4_exactrlvr_and_h10.py" --part part_a --out-dir "${OUT_DIR}" --seed "${SEED}" ${EXTRA_ARGS}
    ;;
  f4_part_b_h10)
    echo ">>> Starting F4 Part B: Full-Weight BF16 THM-H10 Keyed SR Precision Sub-Ladder <<<"
    # shellcheck disable=SC2086
    python3 -u "${SDIR}/run_f4_exactrlvr_and_h10.py" --part part_b_h10 --out-dir "${OUT_DIR}" --seed "${SEED}" ${EXTRA_ARGS}
    ;;
  f4_part_c_opt)
    echo ">>> Starting F4 Part C: Real Full-Weight Converged AdamW/RMSProp/Muon Contact Split <<<"
    # shellcheck disable=SC2086
    python3 -u "${SDIR}/run_f4_exactrlvr_and_h10.py" --part part_c_opt --out-dir "${OUT_DIR}" --seed "${SEED}" ${EXTRA_ARGS}
    ;;
  f5_kto)
    echo ">>> Starting F5: TRL KTOTrainer Micro-Batch Clamp-after-EMA Fix <<<"
    # shellcheck disable=SC2086
    python3 -u "${SDIR}/run_f5_trl_kto_clamp_after_ema.py" --out-dir "${OUT_DIR}" --seed "${SEED}" ${EXTRA_ARGS}
    ;;
  *)
    echo "ERROR: Unexpected target inside docker: ${TARGET}" >&2
    exit 2
    ;;
esac

ls -lh "${OUT_DIR}"/*.json
DOCKER_EOF
chmod +x /workspace/tier2_flagships_run/run_inside_docker.sh

halo-docker bash /workspace/tier2_flagships_run/run_inside_docker.sh "${TARGET}" "${SEED}" "${EXTRA_ARGS}"
REMOTE_EOF

echo "=== TIER-2 RUN COMPLETE (${TARGET}) — FINAL SYNC & SPOT TEARDOWN ==="
sync_outputs
