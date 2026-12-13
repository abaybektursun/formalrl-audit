#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Strictly SPOT-ONLY, Zero-Waste Nebius GPU Runner for Flagship 2 (`F2`):
#   Bulletproof `U-Stein RL v2` (Cross-Shard Damped P^{-2} James-Stein RL)
#
# Targets (`--only`):
#   - `deeprl`       : 1x H100 (eu-north1, cap $2.20/hr, ~20m) -> 6 arms x 4 envs x 5 seeds
#   - `llm_gsm8k`    : 1x H200 (auto,      cap $2.50/hr, ~25m) -> Qwen2.5 Clean AC GSM8K (6 arms)
#   - `llm_toolmath` : 1x H200 (auto,      cap $2.50/hr, ~25m) -> ToolMath-FlakyREPL v2 (4 arms)
#   - `llm_all`      : 1x H200 (auto,      cap $2.50/hr, ~45m) -> Both GSM8K + ToolMath v2
#
# Safety & Cost Guarantees:
#   1. Mandatory $0 local CPU `--smoke` preflight (ustein_v2.py unit tests + target script(s)) BEFORE `nb up`.
#   2. Strictly SPOT-only allocation with per-target GPU/region/price caps & `--require-zero-setup`.
#   3. Script-file docker invocation (`halo-docker bash /workspace/formalrl_f2/run_inside_docker.sh ...`).
#   4. Preemption-safe 30s background rsync -> experiments/cooperative_empirical/results/tier2_flagships/
#   5. Unique `vm_session_receipt_${VM_ID}.json`, hard wall-clock timeout, and ironclad `EXIT`-trap teardown.
#
# Usage:
#   ./launch_f2_ustein_spot.sh --only deeprl
#   ./launch_f2_ustein_spot.sh --only llm_gsm8k
#   ./launch_f2_ustein_spot.sh --only llm_toolmath
#   ./launch_f2_ustein_spot.sh --only llm_all --model Qwen/Qwen2.5-3B-Instruct
#   ./launch_f2_ustein_spot.sh --only deeprl --dry-run
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(git -C "${SCRIPT_DIR}" rev-parse --show-toplevel 2>/dev/null || (cd "${SCRIPT_DIR}/../../.." && pwd))}"
OUT_LOCAL="${OUT_LOCAL:-${REPO_ROOT}/experiments/cooperative_empirical/results/tier2_flagships}"
NB_BIN="${NB_BIN:-${HOME}/bin/nb}"

# Auto-detect local Python binary with torch + numpy + scipy + transformers for $0 preflight
if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x "${HOME}/venv/bin/python3" ]; then
    PYTHON_BIN="${HOME}/venv/bin/python3"
  elif [ -x "${HOME}/halo-cpu-venv/bin/python3" ]; then
    PYTHON_BIN="${HOME}/halo-cpu-venv/bin/python3"
  else
    PYTHON_BIN="python3"
  fi
fi

ONLY_TARGET=""
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-1.5B-Instruct}"
VM_GPU_OVERRIDE="${VM_GPU_OVERRIDE:-}"
VM_REGION_OVERRIDE=""
MAX_PRICE_OVERRIDE=""
HARD_TIMEOUT_OVERRIDE=""
SEED="${SEED:-42}"
EXTRA_ARGS=""
RUN_TAG=""
DRY_RUN=0
SKIP_LOCAL_SMOKE=0

usage() {
  cat <<'EOF'
Usage: launch_f2_ustein_spot.sh --only <target> [options]
  --only deeprl|llm_gsm8k|llm_toolmath|llm_all   Required experiment target
  --model HF_ID                                   LLM HF model id (default: Qwen/Qwen2.5-1.5B-Instruct)
  --region REGION                                 Override Nebius region (default: eu-north1 for deeprl, auto for llm)
  --max-price USD                                 Override spot cap USD/GPU-hr (default: 2.20 H100, 2.50 H200)
  --timeout SECONDS                               Override hard wall-clock timeout in seconds
  --seed INT                                      Master random seed (default: 42)
  --extra-args "ARGS"                             Extra CLI flags forwarded to Python runner
  --tag TAG                                       Optional short tag for logs/VM name
  --dry-run                                       Run $0 local CPU smoke + `nb up --dry-run` only
  --skip-local-smoke                              Skip local CPU smoke preflight (not recommended)
  -h, --help                                      Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --only)
      ONLY_TARGET="${2:?Missing value for --only}"
      shift 2
      ;;
    --model)
      MODEL_NAME="${2:?Missing value for --model}"
      shift 2
      ;;
    --region)
      VM_REGION_OVERRIDE="${2:?Missing value for --region}"
      shift 2
      ;;
    --max-price)
      MAX_PRICE_OVERRIDE="${2:?Missing value for --max-price}"
      shift 2
      ;;
    --timeout)
      HARD_TIMEOUT_OVERRIDE="${2:?Missing value for --timeout}"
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
  deeprl)
    VM_GPU="${VM_GPU_OVERRIDE:-H100}"
    VM_REGION="${VM_REGION_OVERRIDE:-eu-north1}"
    MAX_PRICE="${MAX_PRICE_OVERRIDE:-2.20}"
    HARD_TIMEOUT_S="${HARD_TIMEOUT_OVERRIDE:-2400}"
    ;;
  llm_gsm8k|llm_toolmath)
    VM_GPU="${VM_GPU_OVERRIDE:-H200}"
    VM_REGION="${VM_REGION_OVERRIDE:-auto}"
    MAX_PRICE="${MAX_PRICE_OVERRIDE:-2.50}"
    HARD_TIMEOUT_S="${HARD_TIMEOUT_OVERRIDE:-3600}"
    ;;
  llm_all)
    VM_GPU="${VM_GPU_OVERRIDE:-H200}"
    VM_REGION="${VM_REGION_OVERRIDE:-auto}"
    MAX_PRICE="${MAX_PRICE_OVERRIDE:-2.50}"
    HARD_TIMEOUT_S="${HARD_TIMEOUT_OVERRIDE:-5400}"
    ;;
  *)
    echo "ERROR: --only must be one of: deeprl, llm_gsm8k, llm_toolmath, llm_all (got '${ONLY_TARGET}')" >&2
    usage >&2
    exit 2
    ;;
esac

VM_TAG="${RUN_TAG:-f2-${ONLY_TARGET//_/-}}"
VM_ID="formalrl-${VM_TAG}-$(date -u +%Y%m%d-%H%M%S)"
STAGE_TAR="/tmp/formalrl_f2_bundle_${VM_ID}.tar.gz"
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
    rsync -az --include='*.json' --include='*.jsonl' --include='*.log' --include='*.md' --exclude='*' \
      -e "ssh ${SSH_OPTS}" \
      "ubuntu@${VM_IP}:/workspace/formalrl_f2/out/" "${OUT_LOCAL}/" 2>/dev/null || true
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
      for r in eu-north1 eu-west1 us-central1 uk-south1; do
        "${NB_BIN}" down --region "${r}" --force "${VM_ID}" 2>/dev/null && break || true
      done
    fi
  fi

  local end_epoch
  end_epoch="$(date +%s)"
  local elapsed_s=$((end_epoch - START_EPOCH))
  cat > "${OUT_LOCAL}/vm_session_receipt_${VM_ID}.json" <<EOF
{
  "suite": "tier2_flagship_f2_ustein_v2",
  "vm_id": "${VM_ID}",
  "target": "${ONLY_TARGET}",
  "model_name": "${MODEL_NAME}",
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
  if [ "${VM_LAUNCHED}" -eq 1 ]; then
    echo "=== [CLEANUP] Elapsed=${elapsed_s}s | Verifying 0 lingering VMs ==="
    "${NB_BIN}" ls --all-regions || true
  fi
  exit "${rc}"
}
trap cleanup EXIT

# ------------------------------------------------------------------------------
# Step 1: Mandatory $0 Local CPU `--smoke` Pre-Flight
# ------------------------------------------------------------------------------
if [ "${SKIP_LOCAL_SMOKE}" -eq 0 ]; then
  SMOKE_TMP="/tmp/smoke_f2_preflight_$$"
  mkdir -p "${SMOKE_TMP}"
  echo "=== [1/4] Local \$0 CPU --smoke Pre-Flight (${ONLY_TARGET}) using ${PYTHON_BIN} ==="
  echo "  -> Unit tests: ustein_v2.py"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/ustein_v2.py" >/dev/null
  if [ "${ONLY_TARGET}" = "deeprl" ]; then
    echo "  -> Smoke-testing run_f2_ustein_v2_deeprl.py"
    "${PYTHON_BIN}" "${SCRIPT_DIR}/run_f2_ustein_v2_deeprl.py" --smoke --out-dir "${SMOKE_TMP}" --seed "${SEED}"
  else
    BENCH_ARG="all"
    [ "${ONLY_TARGET}" = "llm_gsm8k" ] && BENCH_ARG="gsm8k"
    [ "${ONLY_TARGET}" = "llm_toolmath" ] && BENCH_ARG="toolmath"
    echo "  -> Smoke-testing run_f2_ustein_v2_llm.py (--benchmark ${BENCH_ARG})"
    "${PYTHON_BIN}" "${SCRIPT_DIR}/run_f2_ustein_v2_llm.py" --smoke --benchmark "${BENCH_ARG}" --out-dir "${SMOKE_TMP}" --seed "${SEED}"
  fi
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

# Package clean bundle with shared module + both Flagship 2 runners
tar -czf "${STAGE_TAR}" -C "${SCRIPT_DIR}" \
  ustein_v2.py \
  run_f2_ustein_v2_deeprl.py \
  run_f2_ustein_v2_llm.py
ls -lh "${STAGE_TAR}"

# ------------------------------------------------------------------------------
# Step 2: Launch Strictly SPOT-Only Nebius VM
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

ssh ${SSH_OPTS} "ubuntu@${VM_IP}" "mkdir -p /workspace/formalrl_f2/scripts /workspace/formalrl_f2/out"
scp -q ${SSH_OPTS} "${STAGE_TAR}" "ubuntu@${VM_IP}:/workspace/formalrl_f2/bundle.tar.gz"
ssh ${SSH_OPTS} "ubuntu@${VM_IP}" "tar -xzf /workspace/formalrl_f2/bundle.tar.gz -C /workspace/formalrl_f2/scripts && rm -f /workspace/formalrl_f2/bundle.tar.gz"

# Start 30s background preemption-safe rsync of incremental JSON receipts & logs
(
  while true; do
    sleep 30
    sync_outputs
  done
) &
SYNC_PID=$!

# ------------------------------------------------------------------------------
# Step 4: Execute Flagship 2 Inside halo-docker via Script File (Hard Timeout)
# ------------------------------------------------------------------------------
echo "=== [4/4] Running Flagship 2 (${ONLY_TARGET}, model=${MODEL_NAME}, seed=${SEED}, timeout=${HARD_TIMEOUT_S}s) ==="
timeout "${HARD_TIMEOUT_S}" ssh ${SSH_OPTS} "ubuntu@${VM_IP}" \
  "ONLY_TARGET='${ONLY_TARGET}' MODEL_NAME='${MODEL_NAME}' SEED='${SEED}' EXTRA_ARGS='${EXTRA_ARGS}' bash -s" <<'REMOTE_EOF' 2>&1 | tee "${OUT_LOCAL}/remote_${VM_ID}.log"
set -euo pipefail

cat > /workspace/formalrl_f2/run_inside_docker.sh <<'DOCKER_EOF'
#!/usr/bin/env bash
set -euo pipefail

ONLY_TARGET="$1"
MODEL_NAME="$2"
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
python3 -c 'import torch, numpy, scipy; print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), "np:", numpy.__version__, "scipy:", scipy.__version__)'

SDIR="/workspace/formalrl_f2/scripts"
OUT_DIR="/workspace/formalrl_f2/out"

echo ">>> Verifying U-Stein RL v2 unit tests on GPU container <<<"
python3 -u "${SDIR}/ustein_v2.py"

case "${ONLY_TARGET}" in
  deeprl)
    echo ">>> Running Flagship 2 Deep RL (6 arms x 4 envs x 5 seeds) <<<"
    # shellcheck disable=SC2086
    python3 -u "${SDIR}/run_f2_ustein_v2_deeprl.py" --full --out-dir "${OUT_DIR}" --seed "${SEED}" ${EXTRA_ARGS} \
      2>&1 | tee "${OUT_DIR}/f2_ustein_v2_deeprl.log"
    ;;
  llm_gsm8k)
    echo ">>> Running Flagship 2 LLM Benchmark A: gsm8k_clean_ac (${MODEL_NAME}) <<<"
    # shellcheck disable=SC2086
    python3 -u "${SDIR}/run_f2_ustein_v2_llm.py" --full --benchmark gsm8k --model "${MODEL_NAME}" --out-dir "${OUT_DIR}" --seed "${SEED}" ${EXTRA_ARGS} \
      2>&1 | tee "${OUT_DIR}/f2_ustein_v2_llm_gsm8k.log"
    ;;
  llm_toolmath)
    echo ">>> Running Flagship 2 LLM Benchmark B: toolmath_flaky_repl_v2 (${MODEL_NAME}) <<<"
    # shellcheck disable=SC2086
    python3 -u "${SDIR}/run_f2_ustein_v2_llm.py" --full --benchmark toolmath --model "${MODEL_NAME}" --out-dir "${OUT_DIR}" --seed "${SEED}" ${EXTRA_ARGS} \
      2>&1 | tee "${OUT_DIR}/f2_ustein_v2_llm_toolmath.log"
    ;;
  llm_all)
    echo ">>> Running Flagship 2 LLM Benchmarks A + B (${MODEL_NAME}) <<<"
    # shellcheck disable=SC2086
    python3 -u "${SDIR}/run_f2_ustein_v2_llm.py" --full --benchmark all --model "${MODEL_NAME}" --out-dir "${OUT_DIR}" --seed "${SEED}" ${EXTRA_ARGS} \
      2>&1 | tee "${OUT_DIR}/f2_ustein_v2_llm_all.log"
    ;;
  *)
    echo "ERROR: Unexpected ONLY_TARGET=${ONLY_TARGET}" >&2
    exit 2
    ;;
esac

ls -lh "${OUT_DIR}"/*.json
DOCKER_EOF
chmod +x /workspace/formalrl_f2/run_inside_docker.sh

halo-docker bash /workspace/formalrl_f2/run_inside_docker.sh "${ONLY_TARGET}" "${MODEL_NAME}" "${SEED}" "${EXTRA_ARGS}"
REMOTE_EOF

echo "=== FLAGSHIP 2 RUN COMPLETE (${ONLY_TARGET}) — FINAL SYNC & SPOT TEARDOWN ==="
sync_outputs
