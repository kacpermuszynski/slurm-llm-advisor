#!/bin/bash
#SBATCH --job-name=h1-repl
#SBATCH --output=results/h1_replication/slurm_%x_%j.log

MODE="${1:?usage: h1_replication.sbatch sync|peak <model_key> <gpus> <server_cores> <max_model_len>}"
MODEL_KEY="${2:?model key}"
GPUS="${3:?gpus (tensor-parallel size)}"
SERVER_CORES="${4:?server cores}"
MAX_LEN="${5:?max model length}"
CLIENT_CPUS=2
MAX_WAIT_S=2400
REPL="benchmarks/h1_hardware/replication.py"
SMOKE="benchmarks/h1_hardware/smoke.py"

case "$MODE" in sync|peak) ;; *) echo "[!] mode must be sync or peak, not '$MODE'"; exit 1 ;; esac
case "$GPUS" in 1|2) ;; *) echo "[!] R2 uses 1 or 2 GPUs, not '$GPUS'"; exit 1 ;; esac

cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
[ -f "$REPL" ] || { echo "[!] Run from the repository root ($REPL not found)"; exit 1; }
source slurm/lib/cuda_env.sh
H1_VENV="${H1_VENV:-$PWD/.venv}"
source "$H1_VENV/bin/activate" || { echo "[!] venv not found: $H1_VENV"; exit 1; }

JOB="${SLURM_JOB_ID:-local}"
OUT="results/h1_replication/r2-${MODE}__${MODEL_KEY}__tp${GPUS}__c${SERVER_CORES}__${JOB}"
mkdir -p "$OUT/env"
{
    echo "slurm_job_id=$JOB"; echo "node=$(hostname -s)"; echo "partition=${SLURM_JOB_PARTITION:-}"
    echo "claim=R2"; echo "mode=$MODE"; echo "model_key=$MODEL_KEY"; echo "gpus=$GPUS"
    echo "server_cores=$SERVER_CORES"; echo "client_cpus=$CLIENT_CPUS"; echo "max_model_len=$MAX_LEN"
    echo "job_cpus=${SLURM_CPUS_PER_TASK:-}"
    echo "gpu_ids=${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}"; echo "date=$(date -Is)"
    echo "venv=$H1_VENV"; echo "vllm=$(python3 -c "import vllm; print(vllm.__version__)" 2>/dev/null)"
    echo "nvcc=$(nvcc --version 2>/dev/null | grep -o "release [0-9.]*")"
    echo "git_revision=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
} > "$OUT/env/job.txt"
nvidia-smi -q        > "$OUT/env/nvidia_smi_q.txt"  2>&1 || true
nvidia-smi topo -m   > "$OUT/env/nvidia_topo.txt"   2>&1 || true
lscpu                > "$OUT/env/lscpu.txt"         2>&1 || true
numactl -H           > "$OUT/env/numactl_H.txt"     2>&1 || true
squeue -w "$(hostname -s)" -h -o "%i %u %P %C %b %M" > "$OUT/env/colocated_jobs.txt" 2>&1 || true
python3 -m pip freeze > "$OUT/env/pip_freeze.txt"   2>&1 || true

MODEL_PATH="$(python3 "$SMOKE" resolve "$MODEL_KEY")"
[ -f "$MODEL_PATH/config.json" ] || { echo "[!] weights not found for $MODEL_KEY ($MODEL_PATH); not downloading in a job"; exit 1; }

CLIENT_MEM_MB=4096
JOB_MEM_MB="${SLURM_MEM_PER_NODE:?job memory unknown (submit with --mem)}"
SERVER_MEM_MB=$((JOB_MEM_MB - CLIENT_MEM_MB))
echo "job_mem_mb=$JOB_MEM_MB"$'\n'"server_mem_mb=$SERVER_MEM_MB"$'\n'"client_mem_mb=$CLIENT_MEM_MB" >> "$OUT/env/job.txt"
SERVER_STEP=(--exact --ntasks=1 --cpus-per-task="$SERVER_CORES" --mem="${SERVER_MEM_MB}M")
srun "${SERVER_STEP[@]}" --gres=none bash -c 'echo "nproc=$(nproc)"; taskset -cp $$; numactl --show' \
    > "$OUT/env/server_cpuset.txt" 2>&1 || true

source slurm/lib/gpu_telemetry.sh
h1_start_gpu_telemetry "$OUT/env/gpu_telemetry.csv"
SRUN_PID=""
trap '[ -n "$SRUN_PID" ] && kill "$SRUN_PID" 2>/dev/null; kill "$H1_TELEMETRY_PID" 2>/dev/null' EXIT

export VLLM_CACHE_ROOT="$HOME/.cache/vllm_h1_repl/${MODEL_KEY}__tp${GPUS}"
mkdir -p "$VLLM_CACHE_ROOT"
PORT="$(python3 "$SMOKE" free-port)"
START=$(date +%s.%N)
srun "${SERVER_STEP[@]}" --gres="gpu:${GPUS}" python3 -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" --served-model-name "$MODEL_KEY" --tensor-parallel-size "$GPUS" \
    --max-model-len "$MAX_LEN" --gpu-memory-utilization 0.9 \
    --host 127.0.0.1 --port "$PORT" > "$OUT/vllm.log" 2>&1 &
SRUN_PID=$!
STATE="timeout"
for ((waited = 0; waited < MAX_WAIT_S; waited += 10)); do
    if curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null 2>&1; then STATE="up"; break; fi
    if ! kill -0 "$SRUN_PID" 2>/dev/null; then STATE="died"; break; fi
    sleep 10
done
STARTUP_S=$(python3 -c "import time; print(round(time.time() - $START, 1))")
echo "server_state=$STATE" >> "$OUT/env/job.txt"; echo "startup_s=$STARTUP_S" >> "$OUT/env/job.txt"
echo "[*] r2 $MODE $MODEL_KEY tp=$GPUS cores=$SERVER_CORES: server $STATE after ${STARTUP_S}s"
[ "$STATE" = "up" ] || { tail -40 "$OUT/vllm.log"; exit 1; }

CLIENT=(srun --exact --ntasks=1 --cpus-per-task="$CLIENT_CPUS" --mem="${CLIENT_MEM_MB}M" --gres=none python3 "$REPL")
URL="http://127.0.0.1:${PORT}"
mapfile -t SHAPES < <(python3 -c "import sys; sys.path.insert(0,'benchmarks/h1_hardware'); import replication as r
print('\n'.join(sorted(r.R2_SHAPES)))")
for shape in "${SHAPES[@]}"; do
    echo "[*]   r2 $MODE shape=$shape"
    "${CLIENT[@]}" "$MODE" --server "$URL" --model "$MODEL_KEY" --shape "$shape" \
        --out "$OUT/${MODE}_${shape}.json" > /dev/null || echo "[!]   shape failed: $shape"
done
grep -i -E "MarlinLinearKernel|Using .*Kernel|quantization" "$OUT/vllm.log" | head -5 > "$OUT/env/kernel.txt" || true
kill "$SRUN_PID" 2>/dev/null
wait "$SRUN_PID" 2>/dev/null
SRUN_PID=""
echo "[*] done: $OUT"
