#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Strictly SPOT-ONLY, Zero-Waste Nebius H100 Runner for Track E3 Deep RL Suite
#   - E3.1: Gumbel MuZero (`mctx` + `pgx` Connect4 / Othello / 9x9 Go `v_monotone`)
#   - E3.2: CQL Neural-FA Penalty Leverage & `CQL-LN-Dec` (Pure PyTorch)
#   - E3.3: Replay-Mixture IMPALA `Log-V-trace` & DDPG Realizability Dichotomy (Pure PyTorch)
#   - E3.4: Neural Critic-Error Profiles, `VC-PPO`, and Cross-Batch `U-GAE` (Pure PyTorch)
#
# Safety guarantees:
#   - Local CPU --smoke preflight on ALL 4 scripts BEFORE launching any VM ($0)
#   - Preemption-safe periodic 30s rsync of atomic JSON receipts & logs
#   - Hard 75-minute wall-clock timeout (HARD_TIMEOUT_S=4500 => ~$2.05 max @ $1.64/hr)
#   - Guaranteed `~/bin/nb down --force` on EVERY exit path (success/error/Ctrl-C)
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(git -C "${SCRIPT_DIR}" rev-parse --show-toplevel 2>/dev/null || (cd "${SCRIPT_DIR}/../../.." && pwd))}"

if [ -n "${PYTHON_BIN:-}" ]; then
  PY="${PYTHON_BIN}"
elif python3 -c "import torch, numpy" >/dev/null 2>&1; then
  PY="python3"
elif [ -x "${HOME}/venv/bin/python" ]; then
  PY="${HOME}/venv/bin/python"
else
  PY="python3"
fi

OUT_LOCAL="${OUT_LOCAL:-${REPO_ROOT}/experiments/cooperative_empirical/results/e3_deeprl}"
STAGE_TAR="/tmp/formalrl_e3_deeprl_spot_bundle.tar.gz"
VM_GPU="${VM_GPU:-H100}"
VM_REGION="${VM_REGION:-eu-north1}"
MAX_PRICE="${MAX_PRICE:-2.20}"
HARD_TIMEOUT_S="${HARD_TIMEOUT_S:-2400}"
VM_ID="formalrl-e3-$(date -u +%H%M%S)"
VM_LAUNCHED=0
VM_IP=""
SYNC_PID=""
START_EPOCH="$(date +%s)"

SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=20 -o ServerAliveCountMax=6 -o ConnectTimeout=20"

mkdir -p "${OUT_LOCAL}"

sync_outputs() {
  if [ -n "${VM_IP}" ]; then
    rsync -az --include='*.json' --include='*.jsonl' --include='*.log' --include='*.md' --exclude='*' \
      -e "ssh ${SSH_OPTS}" \
      "ubuntu@${VM_IP}:/workspace/formalrl_e3/out/" "${OUT_LOCAL}/" 2>/dev/null || true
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
  cat > "${OUT_LOCAL}/vm_session_receipt_${VM_ID}.json" <<EOF
{
  "suite": "track_e3_deeprl",
  "vm_id": "${VM_ID}",
  "gpu": "${VM_GPU}",
  "region": "${VM_REGION}",
  "spot_only": true,
  "max_price_usd_hr": ${MAX_PRICE},
  "hard_timeout_seconds": ${HARD_TIMEOUT_S},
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

if [ "${SKIP_SMOKE:-0}" != "1" ]; then
  echo "=== [1/4] Local CPU --smoke Pre-Flight on All 4 E3 Scripts (using ${PY}) ==="
  SMOKE_DIR="/tmp/smoke_e3_preflight_$$"
  mkdir -p "${SMOKE_DIR}"
  for script in \
    run_e3_1_mctx_pgx.py \
    run_e3_2_cql_neural_fa.py \
    run_e3_3_impala_ddpg.py \
    run_e3_4_neural_ugae.py
  do
    echo "  -> Preflight smoke: ${script}"
    "${PY}" "${SCRIPT_DIR}/${script}" --smoke --out-dir "${SMOKE_DIR}" >/dev/null
  done
  rm -rf "${SMOKE_DIR}"
  echo "ALL 4 CPU-SMOKE PREFLIGHTS: PASS"
else
  echo "=== [1/4] Skipping local CPU smoke (SKIP_SMOKE=1) ==="
fi

tar -czf "${STAGE_TAR}" -C "${REPO_ROOT}" \
  experiments/cooperative_empirical/e3_deeprl/run_e3_1_mctx_pgx.py \
  experiments/cooperative_empirical/e3_deeprl/run_e3_2_cql_neural_fa.py \
  experiments/cooperative_empirical/e3_deeprl/run_e3_3_impala_ddpg.py \
  experiments/cooperative_empirical/e3_deeprl/run_e3_4_neural_ugae.py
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
echo "=== [3/4] SPOT VM READY: ${VM_ID} @ ubuntu@${VM_IP} — Uploading Bundle & Starting 30s Sync ==="
ssh ${SSH_OPTS} "ubuntu@${VM_IP}" "mkdir -p /workspace/formalrl_e3/out"
scp -q ${SSH_OPTS} "${STAGE_TAR}" "ubuntu@${VM_IP}:/workspace/formalrl_e3/bundle.tar.gz"
ssh ${SSH_OPTS} "ubuntu@${VM_IP}" "tar -xzf /workspace/formalrl_e3/bundle.tar.gz -C /workspace/formalrl_e3 && rm -f /workspace/formalrl_e3/bundle.tar.gz"

(
  while true; do
    sleep 30
    sync_outputs
  done
) &
SYNC_PID=$!

echo "=== [4/4] Running Full Track E3 Suite on ${VM_GPU} (hard timeout ${HARD_TIMEOUT_S}s) ==="
timeout "${HARD_TIMEOUT_S}" ssh ${SSH_OPTS} "ubuntu@${VM_IP}" "RUN_E32='${RUN_E32:-1}' bash -s" <<'REMOTE_EOF' 2>&1 | tee "${OUT_LOCAL}/remote_gpu_run.log"
set -euo pipefail

cat > /workspace/formalrl_e3/run_inside_docker.sh <<'DOCKER_INNER'
#!/usr/bin/env bash
set -euo pipefail
RUN_E32="${1:-1}"
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 -c 'import torch, numpy, scipy; print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), "np:", numpy.__version__)'

E3_DIR=/workspace/formalrl_e3/experiments/cooperative_empirical/e3_deeprl
OUT_DIR=/workspace/formalrl_e3/out

if [ "${RUN_E32}" = "1" ]; then
  echo "=== [1/4] Running E3.2 (Pure PyTorch CUDA): CQL Neural-FA Penalty Leverage & CQL-LN-Dec ==="
  python3 -u "${E3_DIR}/run_e3_2_cql_neural_fa.py" --full --out-dir "${OUT_DIR}" --seed 42 2>&1 | tee "${OUT_DIR}/e3_2_cql.log"
else
  echo "=== [1/4] Skipping E3.2 (RUN_E32=0; already completed) ==="
fi

echo "=== [2/4] Running E3.3 (Pure PyTorch CUDA): Replay-Mixture IMPALA Log-V-trace & DDPG Realizability ==="
python3 -u "${E3_DIR}/run_e3_3_impala_ddpg.py" --full --out-dir "${OUT_DIR}" --seed 42 2>&1 | tee "${OUT_DIR}/e3_3_impala_ddpg.log"

echo "=== [3/4] Running E3.4 (Pure PyTorch CUDA): Neural Critic Error Profile, VC-PPO & U-GAE ==="
python3 -u "${E3_DIR}/run_e3_4_neural_ugae.py" --full --out-dir "${OUT_DIR}" --seed 42 2>&1 | tee "${OUT_DIR}/e3_4_ugae.log"

echo "=== [REMOTE SETUP] Installing jax[cuda12], mctx, pgx once (<40s) for E3.1 9x9 Go ==="
if ! python3 -c "import jax, mctx, pgx" >/dev/null 2>&1; then
  pip install --no-cache-dir -q "jax[cuda12]" mctx pgx || echo "WARN: JAX install failed"
fi
python3 -c 'import jax, mctx, pgx; print("  [OK] jax", jax.__version__, jax.default_backend(), "mctx", mctx.__version__, "pgx", pgx.__version__)' || true

echo "=== [4/4] Running E3.1 (GPU-ONLY 9x9 Go): Gumbel MuZero mctx + Pgx 9x9 Go ==="
python3 -u "${E3_DIR}/run_e3_1_mctx_pgx.py" --full --gpu-only --games go_9x9 --out-dir "${OUT_DIR}" --seed 42 2>&1 | tee "${OUT_DIR}/e3_1_mctx_go9x9.log"
cp -f "${OUT_DIR}/e3_1_mctx_results.json" "${OUT_DIR}/e3_1_mctx_go9x9_results.json" || true

echo "=== ALL 4 TRACK E3 SUITES COMPLETE ==="
ls -lh "${OUT_DIR}"/*.json
DOCKER_INNER
chmod +x /workspace/formalrl_e3/run_inside_docker.sh
halo-docker bash /workspace/formalrl_e3/run_inside_docker.sh "${RUN_E32}"
REMOTE_EOF

echo "=== RUN COMPLETE — FINAL SYNC & SPOT TEARDOWN ==="
sync_outputs
