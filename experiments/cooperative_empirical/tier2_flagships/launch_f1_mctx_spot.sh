#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Strictly SPOT-ONLY, Zero-Waste Nebius 1x H100 Runner for Flagship 1 (F1):
#   Confound-Free `google-deepmind/mctx` `v_monotone_interior` Evaluation on
#   Official Pretrained `Pgx` AlphaZero Checkpoints:
#     - go_9x9_v0       (max_steps=165 > 162 -> 0.0% fake truncation draws)
#     - othello_v0      (max_steps=66)
#     - gardner_chess_v0 (max_steps=120)
#     - hex_v0          (max_steps=125)
#
# Safety & Cost Guarantees:
#   1. Mandatory $0 local CPU `--smoke` preflight BEFORE touching `nb`.
#   2. Strictly SPOT-only 1x H100 (eu-north1, cap $2.20/hr,
#      --force-high-price --require-zero-setup).
#   3. Installs `jax[cuda12] mctx pgx dm-haiku` once inside `halo-docker`
#      via script file `/workspace/f1_mctx/run_inside_docker.sh` (NEVER stdin!).
#   4. Preemption-safe 30s background rsync of atomic JSON receipts & logs ->
#      experiments/cooperative_empirical/results/tier2_flagships/
#   5. Unique session receipt `vm_session_receipt_${VM_ID}.json`.
#   6. Hard wall-clock timeout (default HARD_TIMEOUT_S=3000s = 50 min).
#   7. Ironclad `trap cleanup EXIT` tearing down VM via `nb down --force`
#      on EVERY exit path (success, error, timeout, Ctrl-C).
#
# Usage:
#   ./launch_f1_mctx_spot.sh
#   ./launch_f1_mctx_spot.sh --games "go_9x9"
#   ./launch_f1_mctx_spot.sh --games "go_9x9 gardner_chess" --n-pairs 512
#   ./launch_f1_mctx_spot.sh --dry-run
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(git -C "${SCRIPT_DIR}" rev-parse --show-toplevel 2>/dev/null || (cd "${SCRIPT_DIR}/../../.." && pwd))}"
OUT_LOCAL="${OUT_LOCAL:-${REPO_ROOT}/experiments/cooperative_empirical/results/tier2_flagships}"
NB_BIN="${NB_BIN:-${HOME}/bin/nb}"

# Auto-detect local Python binary for $0 CPU --smoke preflight
if [ -n "${PYTHON_BIN:-}" ]; then
  PY="${PYTHON_BIN}"
elif [ -x "${HOME}/venv/bin/python3" ]; then
  PY="${HOME}/venv/bin/python3"
elif [ -x "${HOME}/halo-cpu-venv/bin/python3" ]; then
  PY="${HOME}/halo-cpu-venv/bin/python3"
else
  PY="python3"
fi

VM_GPU="${VM_GPU:-H100}"
VM_REGION="${VM_REGION:-eu-north1}"
VM_USER="${VM_USER:-ubuntu}"
MAX_PRICE="${MAX_PRICE:-2.20}"
HARD_TIMEOUT_S="${HARD_TIMEOUT_S:-3000}"
GAMES="${GAMES:-go_9x9 othello gardner_chess hex}"
N_PAIRS="${N_PAIRS:-512}"
CHUNK_PAIRS="${CHUNK_PAIRS:-256}"
PROBE_POSITIONS="${PROBE_POSITIONS:-256}"
SEED="${SEED:-42}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
DRY_RUN=0
SKIP_LOCAL_SMOKE="${SKIP_LOCAL_SMOKE:-0}"

usage() {
  cat <<'EOF'
Usage: launch_f1_mctx_spot.sh [options]
  --games "g1 g2 ..."       Space- or comma-separated games (default: "go_9x9 othello gardner_chess hex")
  --n-pairs INT             Color-paired openings per cell (default: 512 -> N=1024 games)
  --chunk-pairs INT         GPU batch chunk size in pairs (default: 256)
  --probe-positions INT     Real triggering mid-game positions for tactical probe (default: 256)
  --region REGION           Nebius region (default: eu-north1)
  --max-price USD           Spot cap USD/GPU-hr (default: 2.20)
  --timeout SECONDS         Hard wall-clock timeout in seconds (default: 3000)
  --seed INT                Master PRNG seed (default: 42)
  --extra-args "ARGS"       Extra CLI args forwarded to run_f1_mctx_pretrained_pgx.py
  --dry-run                 Run $0 local CPU smoke + `nb up --dry-run` without launching VM
  --skip-local-smoke        Skip local CPU smoke preflight (not recommended)
  -h, --help                Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --games)
      GAMES="${2:?Missing value for --games}"
      shift 2
      ;;
    --n-pairs)
      N_PAIRS="${2:?Missing value for --n-pairs}"
      shift 2
      ;;
    --chunk-pairs)
      CHUNK_PAIRS="${2:?Missing value for --chunk-pairs}"
      shift 2
      ;;
    --probe-positions)
      PROBE_POSITIONS="${2:?Missing value for --probe-positions}"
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

VM_ID="formalrl-f1-mctx-$(date -u +%Y%m%d-%H%M%S)"
STAGE_DIR="/tmp/f1_mctx_stage_${VM_ID}_$$"
STAGE_TAR="/tmp/f1_mctx_bundle_${VM_ID}.tar.gz"
VM_LAUNCHED=0
VM_IP=""
SYNC_PID=""
START_EPOCH="$(date +%s)"

SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=20 -o ServerAliveCountMax=6 -o ConnectTimeout=20"

mkdir -p "${OUT_LOCAL}"

resolve_vm_ip() {
  local json_out ip
  json_out="$("${NB_BIN}" ls --region "${VM_REGION}" --json 2>/dev/null || echo '[]')"
  ip="$("${PY}" -c '
import json, sys
vm_name = sys.argv[1]
raw = sys.stdin.read().strip() or "[]"
try:
    items = json.loads(raw)
except Exception:
    items = []
for row in items:
    inst = row.get("instance", row) if isinstance(row, dict) else {}
    meta = inst.get("metadata", {}) if isinstance(inst, dict) else {}
    if meta.get("name") == vm_name:
        nics = inst.get("status", {}).get("network_interfaces", [])
        for nic in nics:
            addr = nic.get("public_ip_address", {}).get("address", "")
            if addr:
                print(addr.split("/")[0])
                sys.exit(0)
print("")
' "${VM_ID}" <<< "${json_out}")"
  if [ -z "${ip}" ] || [ "${ip}" = "-" ]; then
    ip="$("${NB_BIN}" ls --region "${VM_REGION}" 2>/dev/null | awk -v name="${VM_ID}" '$1 == name {print $5}' | head -n 1 || true)"
  fi
  printf '%s' "${ip}"
}

sync_outputs() {
  if [ -n "${VM_IP}" ]; then
    rsync -az --include='*.json' --include='*.jsonl' --include='*.log' --include='*.md' --exclude='*' \
      -e "ssh ${SSH_OPTS}" \
      "${VM_USER}@${VM_IP}:/workspace/f1_mctx/out/" "${OUT_LOCAL}/" 2>/dev/null || true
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
  rm -rf "${STAGE_DIR}" "${STAGE_TAR}" 2>/dev/null || true

  if [ "${VM_LAUNCHED}" -eq 1 ]; then
    echo "=== [CLEANUP] Destroying SPOT VM ${VM_ID} in ${VM_REGION} ==="
    "${NB_BIN}" down --region "${VM_REGION}" --force "${VM_ID}" || true
  fi

  local end_epoch elapsed_s
  end_epoch="$(date +%s)"
  elapsed_s=$((end_epoch - START_EPOCH))
  if [ "${DRY_RUN}" -eq 0 ]; then
    cat > "${OUT_LOCAL}/vm_session_receipt_${VM_ID}.json" <<EOF
{
  "suite": "flagship_f1_mctx_pretrained_pgx",
  "vm_id": "${VM_ID}",
  "gpu": "${VM_GPU}",
  "count": 1,
  "region": "${VM_REGION}",
  "spot_only": true,
  "max_price_usd_hr": ${MAX_PRICE},
  "games": "${GAMES}",
  "n_pairs": ${N_PAIRS},
  "chunk_pairs": ${CHUNK_PAIRS},
  "probe_positions": ${PROBE_POSITIONS},
  "seed": ${SEED},
  "hard_timeout_seconds": ${HARD_TIMEOUT_S},
  "elapsed_seconds": ${elapsed_s},
  "exit_code": ${rc},
  "finished_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
    echo "=== [CLEANUP] Elapsed=${elapsed_s}s | Receipt=${OUT_LOCAL}/vm_session_receipt_${VM_ID}.json ==="
  else
    echo "=== [CLEANUP] Dry-run finished in ${elapsed_s}s (0 GPU dollars spent) ==="
  fi
  if [ "${VM_LAUNCHED}" -eq 1 ]; then
    echo "=== [CLEANUP] Verifying 0 lingering VMs ==="
    "${NB_BIN}" ls --all-regions || true
  fi
  exit "${rc}"
}
trap cleanup EXIT

# ------------------------------------------------------------------------------
# Step 1: Mandatory $0 Local CPU `--smoke` Pre-Flight
# ------------------------------------------------------------------------------
if [ "${SKIP_LOCAL_SMOKE}" != "1" ]; then
  echo "=== [1/4] Local \$0 CPU --smoke Pre-Flight (using ${PY}) ==="
  SMOKE_DIR="/tmp/smoke_f1_preflight_$$"
  mkdir -p "${SMOKE_DIR}"
  "${PY}" "${SCRIPT_DIR}/run_f1_mctx_pretrained_pgx.py" --smoke --out-dir "${SMOKE_DIR}" --seed "${SEED}"
  ls -lh "${SMOKE_DIR}/f1_mctx_pretrained_pgx_results.json"
  rm -rf "${SMOKE_DIR}"
  echo "LOCAL CPU --smoke PREFLIGHT: 100% PASS"
else
  echo "=== [1/4] Skipping local CPU smoke (SKIP_LOCAL_SMOKE=1) ==="
fi

if [ "${DRY_RUN}" -eq 1 ]; then
  echo "=== [DRY-RUN] Verifying Nebius SPOT price & zero-setup guard without launching ==="
  "${NB_BIN}" up "${VM_ID}" \
    --gpu "${VM_GPU}" --count 1 --region "${VM_REGION}" \
    --max-price "${MAX_PRICE}" --force-high-price \
    --require-zero-setup --dry-run
  echo "DRY-RUN COMPLETE (0 GPU dollars spent)."
  exit 0
fi

# ------------------------------------------------------------------------------
# Package script + in-docker runner script file (NEVER pass stdin to halo-docker)
# ------------------------------------------------------------------------------
mkdir -p "${STAGE_DIR}"
cp "${SCRIPT_DIR}/run_f1_mctx_pretrained_pgx.py" "${STAGE_DIR}/run_f1_mctx_pretrained_pgx.py"

cat > "${STAGE_DIR}/run_inside_docker.sh" <<'DOCKER_EOF'
#!/usr/bin/env bash
set -euo pipefail

GAMES_STR="${1:-go_9x9 othello gardner_chess hex}"
N_PAIRS="${2:-512}"
CHUNK_PAIRS="${3:-256}"
PROBE_POSITIONS="${4:-256}"
SEED="${5:-42}"
EXTRA_ARGS="${6:-}"

export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
export JAX_COMPILATION_CACHE_DIR=/workspace/f1_mctx/jax_cache

WORK_DIR="/workspace/f1_mctx"
OUT_DIR="${WORK_DIR}/out"
BASELINES_DIR="${WORK_DIR}/baselines"
mkdir -p "${OUT_DIR}" "${BASELINES_DIR}" "${JAX_COMPILATION_CACHE_DIR}"

echo "=== [DOCKER] GPU & Python Environment ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "=== [DOCKER] Installing jax[cuda12] mctx pgx dm-haiku once (if absent) ==="
if ! python3 -c "import jax, mctx, pgx, haiku" >/dev/null 2>&1; then
  pip install --no-cache-dir -q "jax[cuda12]" mctx pgx dm-haiku
fi

python3 -c '
import jax, mctx, pgx, haiku
backend = jax.default_backend()
print("[OK] jax:", jax.__version__, "backend:", backend, "devices:", jax.devices())
print("[OK] mctx:", getattr(mctx, "__version__", "unknown"), "pgx:", getattr(pgx, "__version__", "unknown"), "haiku:", getattr(haiku, "__version__", "unknown"))
assert backend == "gpu", f"FATAL: JAX backend is {backend}, expected gpu!"
'

# Split GAMES_STR on spaces or commas into argv array
GAMES_NORM="${GAMES_STR//,/ }"
read -r -a GAMES_ARR <<< "${GAMES_NORM}"

CMD=(
  python3 -u "${WORK_DIR}/run_f1_mctx_pretrained_pgx.py"
  --full
  --games "${GAMES_ARR[@]}"
  --n-pairs "${N_PAIRS}"
  --chunk-pairs "${CHUNK_PAIRS}"
  --probe-positions "${PROBE_POSITIONS}"
  --out-dir "${OUT_DIR}"
  --download-dir "${BASELINES_DIR}"
  --seed "${SEED}"
)
if [ -n "${EXTRA_ARGS}" ]; then
  read -r -a EXTRA_ARR <<< "${EXTRA_ARGS}"
  CMD+=("${EXTRA_ARR[@]}")
fi

echo "=== [DOCKER] Executing Flagship 1 (F1): ${CMD[*]} ==="
"${CMD[@]}" 2>&1 | tee "${OUT_DIR}/f1_mctx_pretrained_pgx.log"

echo "=== [DOCKER] Flagship 1 (F1) Complete ==="
ls -lh "${OUT_DIR}"/*.json
DOCKER_EOF
chmod +x "${STAGE_DIR}/run_inside_docker.sh"

tar -czf "${STAGE_TAR}" -C "${STAGE_DIR}" \
  run_f1_mctx_pretrained_pgx.py \
  run_inside_docker.sh
ls -lh "${STAGE_TAR}"

# ------------------------------------------------------------------------------
# Step 2: Launch Strictly SPOT-Only 1x H100 VM (eu-north1, cap $2.20/hr)
# ------------------------------------------------------------------------------
echo "=== [2/4] Launching 1x Nebius SPOT ${VM_GPU} in ${VM_REGION} (cap \$${MAX_PRICE}/hr, zero-setup) ==="
VM_LAUNCHED=1
"${NB_BIN}" up "${VM_ID}" \
  --gpu "${VM_GPU}" --count 1 --region "${VM_REGION}" \
  --max-price "${MAX_PRICE}" --force-high-price \
  --require-zero-setup --wait-ssh

VM_IP="$(resolve_vm_ip)"
if [ -z "${VM_IP}" ] || [ "${VM_IP}" = "-" ]; then
  echo "ERROR: Could not resolve public IP for SPOT VM ${VM_ID} in ${VM_REGION}" >&2
  exit 1
fi

echo "=== [3/4] SPOT VM READY: ${VM_ID} (${VM_REGION}) @ ${VM_USER}@${VM_IP} — Uploading Bundle & Starting 30s Sync ==="
ssh ${SSH_OPTS} "${VM_USER}@${VM_IP}" "mkdir -p /workspace/f1_mctx/out /workspace/f1_mctx/baselines"
scp -q ${SSH_OPTS} "${STAGE_TAR}" "${VM_USER}@${VM_IP}:/workspace/f1_mctx/bundle.tar.gz"
ssh ${SSH_OPTS} "${VM_USER}@${VM_IP}" \
  "tar -xzf /workspace/f1_mctx/bundle.tar.gz -C /workspace/f1_mctx && rm -f /workspace/f1_mctx/bundle.tar.gz && chmod +x /workspace/f1_mctx/run_inside_docker.sh"

# Start preemption-safe 30s background rsync of atomic JSON receipts & logs
(
  while true; do
    sleep 30
    sync_outputs
  done
) &
SYNC_PID=$!

# ------------------------------------------------------------------------------
# Step 4: Execute Flagship 1 inside `halo-docker` via script file (Hard Timeout)
# ------------------------------------------------------------------------------
echo "=== [4/4] Running Flagship 1 (games='${GAMES}', n_pairs=${N_PAIRS}, hard timeout=${HARD_TIMEOUT_S}s) ==="
timeout "${HARD_TIMEOUT_S}" ssh ${SSH_OPTS} "${VM_USER}@${VM_IP}" \
  "halo-docker bash /workspace/f1_mctx/run_inside_docker.sh '${GAMES}' '${N_PAIRS}' '${CHUNK_PAIRS}' '${PROBE_POSITIONS}' '${SEED}' '${EXTRA_ARGS}'" \
  2>&1 | tee "${OUT_LOCAL}/remote_${VM_ID}.log"

echo "=== FLAGSHIP 1 (F1) RUN COMPLETE — FINAL SYNC & SPOT TEARDOWN ==="
sync_outputs
