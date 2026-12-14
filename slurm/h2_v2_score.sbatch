#!/bin/bash
#SBATCH --job-name=h2v2-score
#SBATCH --time=01:00:00

USAGE="usage: h2_v2_score.sbatch <outputs.jsonl> <per_doc.jsonl> [extra mt_score.py score arguments]"
OUTPUTS="${1:?$USAGE}"
OUTFILE="${2:?$USAGE}"
shift 2
SRC="${H2_SRC:-$HOME/datasets/wmt20/dev/newsdev2020-plen-src.pl.sgm}"
REF="${H2_REF:-$HOME/datasets/wmt20/dev/newsdev2020-plen-ref.en.sgm}"
ORIGLANG="${H2_ORIGLANG:-pl}"
METRICS="${H2_METRICS:-chrf,comet,metricx,metricx-qe}"
MT="benchmarks/h2_quality/v2/mt_score.py"

cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
[ -f "$MT" ] || { echo "[!] Run from the repository root ($MT not found)"; exit 1; }
[ -f "$OUTPUTS" ] || { echo "[!] no outputs file '$OUTPUTS'"; exit 1; }
[ -f "$SRC" ] || { echo "[!] source file not found: '$SRC'"; exit 1; }
[ -f "$REF" ] || { echo "[!] reference file not found: '$REF'"; exit 1; }

EXTRA=()
case ",$METRICS," in
    *,comet,*)
        [ -f "${H2_COMET_CKPT:-}" ] || { echo "[!] H2_COMET_CKPT must name the local COMET-22 .ckpt file (got '${H2_COMET_CKPT:-}')"; exit 1; }
        EXTRA+=(--comet-checkpoint "$H2_COMET_CKPT");;
esac
case ",$METRICS," in
    *,metricx,*|*,metricx-qe,*)
        [ -f "${METRICX_DIR:-}/metricx24/predict.py" ] || { echo "[!] METRICX_DIR must be the metricx clone holding metricx24/predict.py (got '${METRICX_DIR:-}')"; exit 1; }
        [ -x "${METRICX_PYTHON:-}" ] || { echo "[!] METRICX_PYTHON must be the interpreter of MetricX's venv (got '${METRICX_PYTHON:-}')"; exit 1; }
        EXTRA+=(--metricx-dir "$METRICX_DIR" --metricx-python "$METRICX_PYTHON");;
esac

source slurm/lib/cuda_env.sh
SCORE_VENV="${H2_SCORE_VENV:-$PWD/.venv-score}"
source "$SCORE_VENV/bin/activate" || { echo "[!] venv not found: $SCORE_VENV"; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

JOB="${SLURM_JOB_ID:-local}"
ENVDIR="${OUTFILE%.jsonl}.env"
mkdir -p "$ENVDIR" "$(dirname "$OUTFILE")"
{
    echo "slurm_job_id=$JOB"; echo "node=$(hostname -s)"; echo "partition=${SLURM_JOB_PARTITION:-}"
    echo "gpus=${CUDA_VISIBLE_DEVICES:-}"; echo "date=$(date -Iseconds)"
    echo "outputs=$OUTPUTS"; echo "outputs_sha256=$(sha256sum "$OUTPUTS" | cut -d' ' -f1)"
    echo "src=$SRC"; echo "ref=$REF"; echo "origlang=$ORIGLANG"; echo "metrics=$METRICS"
    echo "comet_ckpt=${H2_COMET_CKPT:-}"; echo "metricx_dir=${METRICX_DIR:-}"; echo "metricx_python=${METRICX_PYTHON:-}"
    echo "venv=$SCORE_VENV"; echo "cuda_home=${CUDA_HOME:-}"
    echo "git_revision=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "git_revision=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
} > "$ENVDIR/job.txt"
FREEZE='import importlib.metadata as m; print("\n".join(sorted(d.metadata["Name"] + "==" + d.version for d in m.distributions())))'
python3 -c "$FREEZE" > "$ENVDIR/pip_freeze.txt" 2>&1
[ -n "${METRICX_PYTHON:-}" ] && [ -x "$METRICX_PYTHON" ] && "$METRICX_PYTHON" -c "$FREEZE" > "$ENVDIR/pip_freeze_metricx.txt" 2>&1
nvidia-smi -q > "$ENVDIR/nvidia_smi_q.txt" 2>&1 || true
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$ENVDIR/gpu.txt" 2>&1 || true

echo "[*] scoring $OUTPUTS -> $OUTFILE (job $JOB; metrics $METRICS)"
python3 "$MT" score --src "$SRC" --ref "$REF" --origlang "$ORIGLANG" --outputs "$OUTPUTS" \
    --metrics "$METRICS" --out "$OUTFILE" --gpus 1 "${EXTRA[@]}" "$@"
RC=$?
echo "[*] done rc=$RC: $OUTFILE (environment record: $ENVDIR)"
exit $RC
