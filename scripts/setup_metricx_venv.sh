#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
METRICX_DIR="${METRICX_DIR:-$HOME/tools/metricx}"
METRICX_COMMIT="fc4978e"
VENV="${METRICX_VENV:-$REPO_ROOT/.venv-metricx}"
TORCH_INDEX="https://download.pytorch.org/whl/cu130"
TORCH_VERSION="${METRICX_TORCH_VERSION:-2.14.1}"
HF_VENV="${HF_VENV:-$REPO_ROOT/.venv}"
MODEL="google/metricx-24-hybrid-xl-v2p6"
TOKENIZER="google/mt5-xl"

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  echo "refusing: run this on the login node (downloads and installs), not inside a job" >&2
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  if type module >/dev/null 2>&1; then module load uv; fi
fi
command -v uv >/dev/null 2>&1 || { echo "uv not found (module load uv in a login shell)" >&2; exit 1; }

echo "== 1. clone google-research/metricx at $METRICX_COMMIT into $METRICX_DIR"
if [[ ! -d "$METRICX_DIR/.git" ]]; then
  mkdir -p "$(dirname "$METRICX_DIR")"
  git clone https://github.com/google-research/metricx "$METRICX_DIR"
fi
git -C "$METRICX_DIR" fetch --quiet origin
git -C "$METRICX_DIR" checkout --quiet "$METRICX_COMMIT"
echo "   at $(git -C "$METRICX_DIR" rev-parse HEAD)"

echo "== 2. venv $VENV (Python 3.11)"
if [[ ! -x "$VENV/bin/python" ]]; then
  uv venv --python 3.11 "$VENV"
fi
"$VENV/bin/python" --version

echo "== 3. torch $TORCH_VERSION from $TORCH_INDEX"
uv pip install --link-mode copy --python "$VENV/bin/python" \
  --index-url "$TORCH_INDEX" "torch==$TORCH_VERSION"

echo "== 4. MetricX requirements (without mt-metrics-eval and torch) + extra pins"
TMP_REQ="$(mktemp)"
CONSTRAINTS="$(mktemp)"
trap 'rm -f "$TMP_REQ" "$CONSTRAINTS"' EXIT
grep -v -i -E '^[[:space:]]*(mt-metrics-eval|mt_metrics_eval|torch)([^a-z_-]|$)|mt-metrics-eval' \
  "$METRICX_DIR/requirements.txt" > "$TMP_REQ" || true
echo "   requirements used:"; sed 's/^/     /' "$TMP_REQ"
cat > "$CONSTRAINTS" <<'EOF'
protobuf==3.20.3
fsspec==2023.6.0
numpy<2
pyarrow<15
EOF
uv pip install --link-mode copy --python "$VENV/bin/python" \
  -r "$TMP_REQ" -c "$CONSTRAINTS" \
  "protobuf==3.20.3" "fsspec==2023.6.0" "numpy<2" "pyarrow<15"

echo "== 5. models into the Hugging Face cache (${HF_HOME:-$HOME/.cache/huggingface})"
"$HF_VENV/bin/hf" download "$MODEL"
"$HF_VENV/bin/hf" download "$TOKENIZER" \
  --include "spiece.model" "tokenizer_config.json" "special_tokens_map.json" "config.json"

echo "== 6. checks (imports only, no model load: the login node does no computing)"
(cd "$METRICX_DIR" && "$VENV/bin/python" -c 'import metricx24.predict, torch, transformers, datasets, fsspec, google.protobuf as pb
print("torch", torch.__version__, "| transformers", transformers.__version__, "| datasets", datasets.__version__,
      "| fsspec", fsspec.__version__, "| protobuf", pb.__version__)')
uv pip freeze --python "$VENV/bin/python" > "$VENV/freeze_$(date +%Y%m%d).txt"
echo "   pip freeze written to $VENV/freeze_$(date +%Y%m%d).txt"
echo "done. Tokenizer and data loading are checked in a short job on the cpu partition (as on 2026-11-28), not here."
