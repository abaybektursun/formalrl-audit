#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Strictly SPOT-ONLY, Zero-Waste Nebius H200/H100 Runner for Qwen3-4B-Base Suite
# - Preemption-safe periodic 30s rsync of intermediate JSON receipts
# - Hard 25-minute wall-clock timeout (max ~$1.00 spend even on worst-case stall)
# - Guaranteed `~/bin/nb down --force` on EVERY exit path (success/error/Ctrl-C)
# ==============================================================================

REPO_ROOT="${REPO_ROOT:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
OUT_LOCAL="${REPO_ROOT}/experiments/open_weight_ablations/results/qwen3_4b_spot"
STAGE_TAR="/tmp/formalrl_qwen3_spot_bundle.tar.gz"
VM_GPU="${VM_GPU:-H200}"
VM_REGION="${VM_REGION:-us-central1}"
MAX_PRICE="${MAX_PRICE:-2.60}"
HARD_TIMEOUT_S="${HARD_TIMEOUT_S:-1500}"
VM_ID="formalrl-qwen3-$(date -u +%H%M%S)"
VM_LAUNCHED=0
VM_IP=""
SYNC_PID=""
START_EPOCH="$(date +%s)"

SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=20 -o ServerAliveCountMax=6 -o ConnectTimeout=20"

mkdir -p "${OUT_LOCAL}"

sync_outputs() {
  if [ -n "${VM_IP}" ]; then
    rsync -az --include='*.json' --include='*.jsonl' --include='*.log' --exclude='*' \
      -e "ssh ${SSH_OPTS}" \
      "ubuntu@${VM_IP}:/workspace/formalrl_run/out/" "${OUT_LOCAL}/" 2>/dev/null || true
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
  if [ "${VM_LAUNCHED}" -eq 1 ]; then
    echo "=== [CLEANUP] Destroying SPOT VM ${VM_ID} in ${VM_REGION} ==="
    ~/bin/nb down --region "${VM_REGION}" --force "${VM_ID}" || true
  fi
  local end_epoch
  end_epoch="$(date +%s)"
  local elapsed_s=$((end_epoch - START_EPOCH))
  cat > "${OUT_LOCAL}/vm_session_receipt.json" <<EOF
{
  "vm_id": "${VM_ID}",
  "gpu": "${VM_GPU}",
  "region": "${VM_REGION}",
  "spot_only": true,
  "max_price_usd_hr": ${MAX_PRICE},
  "elapsed_seconds": ${elapsed_s},
  "exit_code": ${rc},
  "finished_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
  echo "=== [CLEANUP] Elapsed=${elapsed_s}s | Verifying 0 lingering VMs ==="
  ~/bin/nb ls --all-regions || true
  exit "${rc}"
}
trap cleanup EXIT

echo "=== [1/4] Local $0 CPU-Smoke Pre-Flight & Bundle Packaging ==="
"${PYTHON_BIN}" "${REPO_ROOT}/experiments/open_weight_ablations/scripts/run_qwen3_4b_gpu_suite.py" \
  --cpu-smoke --out-dir /tmp/smoke_qwen3_preflight >/dev/null
rm -rf /tmp/smoke_qwen3_preflight
echo "CPU-SMOKE PREFLIGHT: PASS"

tar -czf "${STAGE_TAR}" -C "${REPO_ROOT}" \
  rl_audit \
  experiments/open_weight_ablations/rewards \
  experiments/open_weight_ablations/scripts/run_qwen3_4b_gpu_suite.py
ls -lh "${STAGE_TAR}"

echo "=== [2/4] Launching 1x Nebius SPOT ${VM_GPU} in ${VM_REGION} (cap \$${MAX_PRICE}/hr, zero-setup) ==="
~/bin/nb up "${VM_ID}" \
  --gpu "${VM_GPU}" --count 1 --region "${VM_REGION}" \
  --max-price "${MAX_PRICE}" --force-high-price \
  --require-zero-setup --wait-ssh
VM_LAUNCHED=1

VM_IP="$(~/bin/nb ls --region "${VM_REGION}" | awk -v name="${VM_ID}" '$1 == name {print $5}' | head -n 1)"
if [ -z "${VM_IP}" ] || [ "${VM_IP}" = "-" ]; then
  echo "ERROR: Could not resolve IP for ${VM_ID}" >&2
  exit 1
fi
echo "=== [3/4] SPOT VM READY: ${VM_ID} @ ubuntu@${VM_IP} — Uploading & Running ==="
ssh ${SSH_OPTS} "ubuntu@${VM_IP}" "mkdir -p /workspace/formalrl_run/out"
scp -q ${SSH_OPTS} "${STAGE_TAR}" "ubuntu@${VM_IP}:/workspace/formalrl_run/bundle.tar.gz"
ssh ${SSH_OPTS} "ubuntu@${VM_IP}" "tar -xzf /workspace/formalrl_run/bundle.tar.gz -C /workspace/formalrl_run && rm -f /workspace/formalrl_run/bundle.tar.gz"

(
  while true; do
    sleep 30
    sync_outputs
  done
) &
SYNC_PID=$!

echo "=== [4/4] Running 3-Part Qwen/Qwen3-4B-Base Suite (hard timeout ${HARD_TIMEOUT_S}s) ==="
timeout "${HARD_TIMEOUT_S}" ssh ${SSH_OPTS} "ubuntu@${VM_IP}" 'bash -s' <<'REMOTE_EOF' 2>&1 | tee "${OUT_LOCAL}/remote_gpu_run.log"
set -euo pipefail

halo-docker bash -c '
set -euo pipefail
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export HF_HUB_ENABLE_HF_TRANSFER=1
if [ -d /mnt/shared/hf_cache ]; then
  export HF_HOME=/mnt/shared/hf_cache
fi
export PYTHONPATH=/workspace/formalrl_run:/workspace/formalrl_run/experiments/open_weight_ablations:${PYTHONPATH:-}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 -c "import torch, transformers; print(\"torch:\", torch.__version__, \"transformers:\", transformers.__version__, \"cuda:\", torch.cuda.is_available())"

python3 -u /workspace/formalrl_run/experiments/open_weight_ablations/scripts/run_qwen3_4b_gpu_suite.py \
  --model Qwen/Qwen3-4B-Base \
  --out-dir /workspace/formalrl_run/out \
  --seed 42 \
  --p1-prompts 48 \
  --p1-g-oracle 16 \
  --p1-replicates 8 \
  --p3-steps 24

ls -lh /workspace/formalrl_run/out/*.json
'
REMOTE_EOF

echo "=== RUN COMPLETE — FINAL SYNC & SPOT TEARDOWN ==="
sync_outputs
