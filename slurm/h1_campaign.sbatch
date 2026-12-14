#!/bin/bash
#SBATCH --job-name=h1-campaign
#SBATCH --output=results/h1_campaign/slurm_%x_%j.log

CHUNK="${1:?usage: h1_campaign.sbatch <chunk.json>}"
CAMP="benchmarks/h1_hardware/campaign.py"
SMOKE="benchmarks/h1_hardware/smoke.py"
MAX_WAIT_S=1200

cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
[ -f "$CAMP" ] || { echo "[!] Run from the repository root ($CAMP not found)"; exit 1; }
[ -f "$CHUNK" ] || { echo "[!] chunk file not found: $CHUNK"; exit 1; }

source slurm/lib/cuda_env.sh
H1_VENV="${H1_VENV:-$PWD/.venv-vllm032}"
source "$H1_VENV/bin/activate" || { echo "[!] venv not found: $H1_VENV"; exit 1; }

CHUNK_ID=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['chunk_id'])" "$CHUNK")
TARGET=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['target'])" "$CHUNK")
OUT_ROOT=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('out_root') or 'results/h1_campaign')" "$CHUNK")
OUT="${OUT_ROOT}/${CHUNK_ID}__${SLURM_JOB_ID:-local}"
mkdir -p "$OUT/env" "$OUT/cells" "$OUT/setups"
cp "$CHUNK" "$OUT/chunk.json"
echo "[*] H1 campaign chunk=$CHUNK_ID target=$TARGET node=$(hostname -s) job=${SLURM_JOB_ID:-n/a} -> $OUT"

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
} > "$OUT/env/job.txt"
nvidia-smi -q             > "$OUT/env/nvidia_smi_q.txt"  2>&1 || true
nvidia-smi topo -m        > "$OUT/env/nvidia_topo.txt"   2>&1 || true
lscpu                     > "$OUT/env/lscpu.txt"         2>&1 || true
numactl -H                > "$OUT/env/numactl_H.txt"     2>&1 || true
numactl --show            > "$OUT/env/numactl_show.txt"  2>&1 || true
python3 -m pip freeze     > "$OUT/env/pip_freeze.txt"    2>&1 || true

CC=$(python3 -c "import torch; a,b=torch.cuda.get_device_capability(0); print(a*10+b)" 2>/dev/null || echo 0)
DTYPE="auto"
[ "$CC" -gt 0 ] && [ "$CC" -lt 80 ] && DTYPE="float16"

SRUN_PID=""
source slurm/lib/gpu_telemetry.sh
h1_start_gpu_telemetry "$OUT/env/gpu_telemetry.csv"
H1_JOB_CACHE="$HOME/.cache/vllm_h1/job_${SLURM_JOB_ID:-local_$$}"
trap '[ -n "$SRUN_PID" ] && kill "$SRUN_PID" 2>/dev/null; kill "$H1_TELEMETRY_PID" 2>/dev/null; rm -rf "$H1_JOB_CACHE"' EXIT

N_SETUPS=$(python3 "$CAMP" setup-info "$CHUNK" 0 --field count)
FAILS=0
FAIL_FAST=2
for ((i = 0; i < N_SETUPS; i++)); do
    SDIR="$OUT/setups/$i"
    mkdir -p "$SDIR"
    if [ "$FAILS" -ge "$FAIL_FAST" ]; then
        python3 "$CAMP" measure "$CHUNK" "$i" --server-state skipped \
            --reason "fail-fast: the previous $FAILS server starts in job ${SLURM_JOB_ID:-?} failed" --out-dir "$OUT/cells"
        continue
    fi
    echo "[*] setup $((i + 1))/$N_SETUPS: $(python3 "$CAMP" setup-info "$CHUNK" "$i" --field summary)"
    squeue -w "$(hostname -s)" -h -o "%i %u %P %C %b %M" > "$SDIR/colocated_jobs.txt" 2>&1 || true

    MODEL=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['setups'][int(sys.argv[2])]['model'])" "$CHUNK" "$i")
    MODEL_PATH="$(python3 "$SMOKE" resolve "$MODEL")"
    if [ ! -d "$MODEL_PATH" ]; then
        python3 "$CAMP" measure "$CHUNK" "$i" --server-state died --reason "weights not found" --out-dir "$OUT/cells"
        continue
    fi
    mapfile -t VARGS < <(python3 "$CAMP" setup-info "$CHUNK" "$i" --field vllm)
    mapfile -t SARGS < <(python3 "$CAMP" setup-info "$CHUNK" "$i" --field srun 2> "$SDIR/binding.txt"; echo "rc=$?")
    if [ "${SARGS[-1]}" != "rc=0" ]; then
        python3 "$CAMP" measure "$CHUNK" "$i" --server-state binding_infeasible --reason "$(cat "$SDIR/binding.txt")" \
            --out-dir "$OUT/cells"
        continue
    fi
    unset 'SARGS[-1]'
    export VLLM_CACHE_ROOT="$H1_JOB_CACHE/${MODEL}__${TARGET}__$(python3 "$CAMP" setup-info "$CHUNK" "$i" --field cache)"
    mkdir -p "$VLLM_CACHE_ROOT"
    PORT="$(python3 "$SMOKE" free-port)"
    echo "[*]   srun ${SARGS[*]} | vllm ${VARGS[*]} | cache=$VLLM_CACHE_ROOT"

    srun "${SARGS[@]}" numactl --show > "$SDIR/numactl_show.txt" 2>&1 || true

    START=$(date +%s.%N)
    srun "${SARGS[@]}" python3 -m vllm.entrypoints.openai.api_server \
        --model "$MODEL_PATH" --served-model-name "$MODEL" --dtype "$DTYPE" \
        --host 127.0.0.1 --port "$PORT" "${VARGS[@]}" > "$SDIR/vllm.log" 2>&1 &
    SRUN_PID=$!
    STATE="timeout"
    for ((waited = 0; waited < MAX_WAIT_S; waited += 5)); do
        if curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null 2>&1; then STATE="up"; break; fi
        if ! kill -0 "$SRUN_PID" 2>/dev/null; then STATE="died"; break; fi
        sleep 5
    done
    STARTUP_S=$(python3 -c "import time; print(round(time.time() - $START, 1))")
    echo "[*]   server state=$STATE after ${STARTUP_S}s"
    if [ "$STATE" = "up" ]; then FAILS=0; else FAILS=$((FAILS + 1)); fi

    python3 "$CAMP" measure "$CHUNK" "$i" --server-state "$STATE" --startup-s "$STARTUP_S" \
        --server-url "http://127.0.0.1:${PORT}" --vllm-log "$SDIR/vllm.log" --srun-flags "${SARGS[*]}" \
        --out-dir "$OUT/cells"

    kill "$SRUN_PID" 2>/dev/null
    wait "$SRUN_PID" 2>/dev/null
    SRUN_PID=""
    sleep 10
done

echo "[*] done: $OUT ($(ls "$OUT/cells" | wc -l) cell results)"
