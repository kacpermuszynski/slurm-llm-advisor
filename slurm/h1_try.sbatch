#!/bin/bash
#SBATCH --job-name=h1-try
#SBATCH --output=results/h1_try/slurm_%x_%j.log
#SBATCH --time=00:40:00

MODEL_KEY="${1:?usage: h1_try.sbatch <model_key> <target_key> <setup> [<setup> ...]}"
TARGET="${2:?usage: h1_try.sbatch <model_key> <target_key> <setup> [<setup> ...]}"
shift 2
[ "$#" -gt 0 ] || { echo "[!] no setups given"; exit 1; }
SMOKE="benchmarks/h1_hardware/smoke.py"
MAX_WAIT_S="${H1_TRY_MAX_WAIT_S:-900}"
MEASURE_S=60

cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
[ -f "$SMOKE" ] || { echo "[!] Run from the repository root ($SMOKE not found)"; exit 1; }

source slurm/lib/cuda_env.sh
H1_VENV="${H1_VENV:-$PWD/.venv-vllm032}"
source "$H1_VENV/bin/activate" || { echo "[!] venv not found: $H1_VENV"; exit 1; }

WORKLOAD_ARGS=()
if [ -n "${H1_TRY_WORKLOAD:-}" ]; then
    [ -f "$H1_TRY_WORKLOAD" ] || { echo "[!] workload file not found: $H1_TRY_WORKLOAD"; exit 1; }
    WORKLOAD_ARGS=(--workload "$H1_TRY_WORKLOAD")
    [ -n "${H1_TRY_WORKLOAD_LIMIT:-}" ] && WORKLOAD_ARGS+=(--workload-limit "$H1_TRY_WORKLOAD_LIMIT")
    [ -n "${H1_TRY_CONCURRENCY:-}" ] && WORKLOAD_ARGS+=(--concurrency "$H1_TRY_CONCURRENCY")
fi

JOB="${SLURM_JOB_ID:-local}"
TRY_ROOT="${H1_TRY_OUT_ROOT:-results/h1_try}"
OUT="${TRY_ROOT}/${MODEL_KEY}__${TARGET}__${JOB}"
mkdir -p "$OUT/env"
{
    echo "slurm_job_id=$JOB"; echo "node=$(hostname -s)"; echo "partition=${SLURM_JOB_PARTITION:-}"
    echo "gpus=${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}"; echo "date=$(date -Is)"; echo "setups=$*"
    echo "workload_args=${WORKLOAD_ARGS[*]}"
    echo "venv=$H1_VENV"; echo "vllm=$(python3 -c "import vllm; print(vllm.__version__)" 2>/dev/null)"
    echo "cuda_home=${CUDA_HOME:-}"; echo "nvcc=$(nvcc --version 2>/dev/null | grep -o "release [0-9.]*")"
    echo "git_revision=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
} > "$OUT/env/job.txt"
nvidia-smi -q             > "$OUT/env/nvidia_smi_q.txt"  2>&1 || true
nvidia-smi topo -m        > "$OUT/env/nvidia_topo.txt"   2>&1 || true
lscpu                     > "$OUT/env/lscpu.txt"         2>&1 || true
numactl -H                > "$OUT/env/numactl_H.txt"     2>&1 || true
numactl --show            > "$OUT/env/numactl_show.txt"  2>&1 || true
squeue -w "$(hostname -s)" -h -o "%i %u %P %C %b %M" > "$OUT/env/colocated_jobs.txt" 2>&1 || true
python3 -m pip freeze     > "$OUT/env/pip_freeze.txt"    2>&1 || true
echo "[*] H1 try: model=$MODEL_KEY target=$TARGET node=$(hostname -s) job=$JOB setups=$* -> $OUT"

MODEL_PATH="$(python3 "$SMOKE" resolve "$MODEL_KEY")"
[ -d "$MODEL_PATH" ] || { echo "[!] weights not found locally for $MODEL_KEY ($MODEL_PATH); not downloading inside a job"; exit 1; }
CC=$(python3 -c "import torch; a,b=torch.cuda.get_device_capability(0); print(a*10+b)" 2>/dev/null || echo 0)
DTYPE="auto"
[ "$CC" -gt 0 ] && [ "$CC" -lt 80 ] && DTYPE="float16"
cfgval() { python3 -c "import json; print(json.load(open('benchmarks/h1_hardware/smoke_config.json'))['baseline']['$1'])"; }
GPU_UTIL=$(cfgval gpu_memory_utilization)
MAX_LEN=$(cfgval max_model_len)

VLLM_PID=""
source slurm/lib/gpu_telemetry.sh
h1_start_gpu_telemetry "$OUT/env/gpu_telemetry.csv"
trap '[ -n "$VLLM_PID" ] && kill "$VLLM_PID" 2>/dev/null; kill "$H1_TELEMETRY_PID" 2>/dev/null' EXIT

N=0
for SETUP in "$@"; do
    N=$((N + 1))
    DIR="$OUT/${N}_${SETUP}"
    mkdir -p "$DIR"
    mapfile -t ARGS < <(python3 "$SMOKE" try-args "$TARGET" "$SETUP")
    mapfile -t SETUP_ENV < <(python3 "$SMOKE" try-env "$SETUP")
    for kv in "${SETUP_ENV[@]}"; do export "$kv"; done
    printf '%s\n' "${SETUP_ENV[@]}" > "$DIR/setup_env.txt"
    export VLLM_CACHE_ROOT="$HOME/.cache/vllm_h1_try/${JOB}/${SETUP}"
    mkdir -p "$VLLM_CACHE_ROOT"
    PORT="$(python3 "$SMOKE" free-port)"
    echo "[*] ($N/$#) setup=$SETUP args=${ARGS[*]} env=${SETUP_ENV[*]} cache=$VLLM_CACHE_ROOT"

    START=$(date +%s.%N)
    python3 -m vllm.entrypoints.openai.api_server \
        --model "$MODEL_PATH" --served-model-name "$MODEL_KEY" --dtype "$DTYPE" \
        --gpu-memory-utilization "$GPU_UTIL" --max-model-len "$MAX_LEN" \
        --host 127.0.0.1 --port "$PORT" "${ARGS[@]}" > "$DIR/vllm.log" 2>&1 &
    VLLM_PID=$!
    STATE="timeout"
    for ((waited = 0; waited < MAX_WAIT_S; waited += 5)); do
        if curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null 2>&1; then STATE="up"; break; fi
        if ! kill -0 "$VLLM_PID" 2>/dev/null; then STATE="died"; break; fi
        sleep 5
    done
    STARTUP_S=$(python3 -c "import time; print(round(time.time() - $START, 1))")
    echo "[*]   server state=$STATE after ${STARTUP_S}s"

    python3 "$SMOKE" probe --model-key "$MODEL_KEY" --target "$TARGET" \
        --server-state "$STATE" --startup-s "$STARTUP_S" --server-url "http://127.0.0.1:${PORT}" \
        --vllm-log "$DIR/vllm.log" --model-path "$MODEL_PATH" --dtype "$DTYPE" \
        --setup "$SETUP" --vllm-extra-args="${ARGS[*]}${SETUP_ENV[*]:+ env: ${SETUP_ENV[*]}}" --measure-seconds "$MEASURE_S" \
        "${WORKLOAD_ARGS[@]}" --out "$DIR/result.json"

    kill "$VLLM_PID" 2>/dev/null
    wait "$VLLM_PID" 2>/dev/null
    VLLM_PID=""
    for kv in "${SETUP_ENV[@]}"; do unset "${kv%%=*}"; done
    sleep 5
done

echo
echo "[*] summary ($OUT)"
python3 - "$OUT" <<'EOF'
import glob, json, os, sys
keys = ["setup", "status", "startup_s", "profiling_run_s", "compile_s", "peak_activation_gib", "available_kv_gib",
        "kv_cache_tokens", "running_reqs_median", "throughput_tok_s"]
if os.environ.get("H1_TRY_WORKLOAD"):
    keys += ["generation_s", "completed_requests", "failed_requests", "output_length_mismatches",
             "prompt_token_count_mismatches"]
print(" ".join(f"{k[:18]:>18}" for k in keys))
for path in sorted(glob.glob(os.path.join(sys.argv[1], "*_*", "result.json")), key=lambda p: int(os.path.basename(os.path.dirname(p)).split("_")[0])):
    r = json.load(open(path))
    print(" ".join(f"{str(r.get(k, '-') if r.get(k) is not None else '-')[:18]:>18}" for k in keys))
    if r.get("status") != "ok":
        print("    reason:", (r.get("reason") or "")[:250])
EOF
