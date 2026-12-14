#!/bin/bash
#SBATCH --job-name=h1-smoke
#SBATCH --output=results/h1_smoke/slurm_%x_%j.log
#SBATCH --time=00:40:00

MODEL_KEY="${1:?usage: h1_smoke.sbatch <model_key> <target_key>}"
TARGET="${2:?usage: h1_smoke.sbatch <model_key> <target_key>}"
SMOKE="benchmarks/h1_hardware/smoke.py"
MAX_WAIT_S=1200

cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
[ -f "$SMOKE" ] || { echo "[!] Run from the repository root ($SMOKE not found)"; exit 1; }

source slurm/lib/cuda_env.sh
H1_VENV="${H1_VENV:-$PWD/.venv-vllm032}"
source "$H1_VENV/bin/activate" || { echo "[!] venv not found: $H1_VENV"; exit 1; }

OUT="results/h1_smoke/${MODEL_KEY}__${TARGET}__${SLURM_JOB_ID:-local}"
ENV_DIR="$OUT/env"
mkdir -p "$ENV_DIR"
echo "[*] H1 smoke: model=$MODEL_KEY target=$TARGET node=$(hostname -s) job=${SLURM_JOB_ID:-n/a} -> $OUT"

{
    echo "slurm_job_id=${SLURM_JOB_ID:-}"
    echo "node=$(hostname -s)"
    echo "partition=${SLURM_JOB_PARTITION:-}"
    echo "cpus_per_task=${SLURM_CPUS_PER_TASK:-}"
    echo "gpus=${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}"
    echo "date=$(date -Is)"
    echo "venv=$H1_VENV"; echo "vllm=$(python3 -c "import vllm; print(vllm.__version__)" 2>/dev/null)"
    echo "cuda_home=${CUDA_HOME:-}"; echo "nvcc=$(nvcc --version 2>/dev/null | grep -o "release [0-9.]*")"
    echo "git_revision=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
} > "$ENV_DIR/job.txt"
nvidia-smi -q             > "$ENV_DIR/nvidia_smi_q.txt"  2>&1 || true
nvidia-smi topo -m        > "$ENV_DIR/nvidia_topo.txt"   2>&1 || true
lscpu                     > "$ENV_DIR/lscpu.txt"         2>&1 || true
numactl -H                > "$ENV_DIR/numactl_H.txt"     2>&1 || true
numactl --show            > "$ENV_DIR/numactl_show.txt"  2>&1 || true
squeue -w "$(hostname -s)" -h -o "%i %u %P %C %b %M" > "$ENV_DIR/colocated_jobs.txt" 2>&1 || true
python3 -m pip freeze     > "$ENV_DIR/pip_freeze.txt"    2>&1 || true

MODEL_PATH="$(python3 "$SMOKE" resolve "$MODEL_KEY")"
mapfile -t EXTRA_ARGS < <(python3 "$SMOKE" vllm-args "$MODEL_KEY" --target "$TARGET")
ARGS_HASH=$(printf '%s\n' "${EXTRA_ARGS[@]}" | md5sum | cut -c1-8)
export VLLM_CACHE_ROOT="$HOME/.cache/vllm_h1/${MODEL_KEY}__${TARGET}__${ARGS_HASH}"
mkdir -p "$VLLM_CACHE_ROOT"
CC=$(python3 -c "import torch; a,b=torch.cuda.get_device_capability(0); print(a*10+b)" 2>/dev/null || echo 0)
DTYPE="auto"
[ "$CC" -gt 0 ] && [ "$CC" -lt 80 ] && DTYPE="float16"
GPU_UTIL=$(python3 -c "import json; print(json.load(open('benchmarks/h1_hardware/smoke_config.json'))['baseline']['gpu_memory_utilization'])")
MAX_LEN=$(python3 -c "import json; print(json.load(open('benchmarks/h1_hardware/smoke_config.json'))['baseline']['max_model_len'])")
PORT="$(python3 "$SMOKE" free-port)"
echo "[*] model_path=$MODEL_PATH dtype=$DTYPE (cc=$CC) port=$PORT extra=${EXTRA_ARGS[*]} cache=$VLLM_CACHE_ROOT"
[ "$MODEL_PATH" = "$(python3 -c "import json;print(json.load(open('benchmarks/h1_hardware/smoke_config.json'))['models']['$MODEL_KEY']['repo'])")" ] \
    && echo "[!] Weights not found locally; vLLM will try to download $MODEL_PATH (run 'smoke.py download' on the login node first)"

VLLM_PID=""
source slurm/lib/gpu_telemetry.sh
h1_start_gpu_telemetry "$ENV_DIR/gpu_telemetry.csv"
trap '[ -n "$VLLM_PID" ] && kill "$VLLM_PID" 2>/dev/null; kill "$H1_TELEMETRY_PID" 2>/dev/null' EXIT

start_server() {
    local start
    start=$(date +%s.%N)
    python3 -m vllm.entrypoints.openai.api_server \
        --model "$MODEL_PATH" \
        --served-model-name "$MODEL_KEY" \
        --dtype "$DTYPE" \
        --gpu-memory-utilization "$GPU_UTIL" \
        --max-model-len "$MAX_LEN" \
        --host 127.0.0.1 --port "$PORT" \
        "$@" \
        > "$OUT/vllm.log" 2>&1 &
    VLLM_PID=$!
    STATE="timeout"
    for ((waited = 0; waited < MAX_WAIT_S; waited += 5)); do
        if curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null 2>&1; then STATE="up"; break; fi
        if ! kill -0 "$VLLM_PID" 2>/dev/null; then STATE="died"; break; fi
        sleep 5
    done
    STARTUP_S=$(python3 -c "import time; print(round(time.time() - $start, 1))")
    echo "[*] server state=$STATE after ${STARTUP_S}s (extra args: $*)"
}

SEQ_LIMIT=""
LEN_LIMIT=""
LEN_ESTIMATE=""
FIRST_ATTEMPT_S=""
ATTEMPTS=1
start_server "${EXTRA_ARGS[@]}"
while [ "$STATE" = "died" ] && [ "$ATTEMPTS" -le 3 ]; do
    new_seq=$(grep -oE "exceeds available Mamba cache blocks \([0-9]+\)" "$OUT/vllm.log" | grep -oE "[0-9]+" | tail -1)
    new_len=$(grep -oE "estimated maximum model length is [0-9]+" "$OUT/vllm.log" | grep -oE "[0-9]+$" | tail -1)
    next_len=""
    [ -n "$new_len" ] && next_len=$(python3 "$SMOKE" next-len --estimate "$new_len" --current "$MAX_LEN")
    if [ -n "$new_seq" ] && [ "$new_seq" -gt 1 ] && { [ -z "$SEQ_LIMIT" ] || [ "$new_seq" -le "$SEQ_LIMIT" ]; }; then
        SEQ_LIMIT=$(( new_seq * 95 / 100 ))
        echo "[*] vLLM reports $new_seq sequence states; retrying with --max-num-seqs $SEQ_LIMIT (95%)"
    elif [ -n "$next_len" ]; then
        [ -z "$LEN_ESTIMATE" ] && LEN_ESTIMATE="$new_len"
        LEN_LIMIT="$next_len"
        MAX_LEN="$next_len"
        echo "[*] vLLM estimates at most $new_len tokens per request; retrying with --max-model-len $LEN_LIMIT (90%, multiple of 256)"
    else
        break
    fi
    mv "$OUT/vllm.log" "$OUT/vllm_attempt${ATTEMPTS}.log"
    [ -z "$FIRST_ATTEMPT_S" ] && FIRST_ATTEMPT_S="$STARTUP_S"
    ATTEMPTS=$((ATTEMPTS + 1))
    if [ -n "$SEQ_LIMIT" ]; then
        start_server "${EXTRA_ARGS[@]}" --max-num-seqs "$SEQ_LIMIT"
    else
        start_server "${EXTRA_ARGS[@]}"
    fi
done

python3 "$SMOKE" probe \
    --model-key "$MODEL_KEY" --target "$TARGET" \
    --server-state "$STATE" --startup-s "$STARTUP_S" \
    --server-url "http://127.0.0.1:${PORT}" \
    --vllm-log "$OUT/vllm.log" --model-path "$MODEL_PATH" --dtype "$DTYPE" \
    ${SEQ_LIMIT:+--max-num-seqs-limit "$SEQ_LIMIT"} ${LEN_LIMIT:+--max-model-len-limit "$LEN_LIMIT"} \
    ${LEN_ESTIMATE:+--max-model-len-estimate "$LEN_ESTIMATE"} \
    ${FIRST_ATTEMPT_S:+--first-attempt-s "$FIRST_ATTEMPT_S"} --attempts "$ATTEMPTS" \
    --out "$OUT/result.json"

kill "$VLLM_PID" 2>/dev/null
wait "$VLLM_PID" 2>/dev/null
echo "[*] done: $OUT/result.json"
