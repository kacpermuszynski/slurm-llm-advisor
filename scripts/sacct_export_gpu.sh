#!/bin/bash
set -euo pipefail

START="${1:-2026-01-01}"
OUT="${SACCT_EXPORT_OUT:-$HOME/slurm_sacct_raw_gpu_$(date +%F).psv}"
FIELDS="JobID,JobIDRaw,Partition,Submit,Eligible,Start,End,Elapsed,State,ReqCPUS,ReqMem,ReqTRES,AllocTRES,Timelimit,NNodes,QOS"
PARTS="gpu-s,gpu-m,gpu-l"

case "$FIELDS" in *User*|*Account*|*JobName*|*WorkDir*|*NodeList*) echo "[!] identifying field in FIELDS; refusing"; exit 1;; esac

TMP=$(mktemp -d)
chmod 700 "$TMP"
trap 'rm -rf "$TMP"' EXIT

sinfo -h -N -p "$PARTS" -o "%N|%G" | sort -u | while IFS='|' read -r node gres; do
    gtype=$(printf '%s\n' "$gres" | sed -nE 's/^gpu:([^:(,]+):.*/\1/p')
    [ -n "$gtype" ] && printf '%s|%s\n' "$node" "$gtype"
done | sort -u > "$TMP/gpumap"
[ -s "$TMP/gpumap" ] || { echo "[!] sinfo gave no GPU nodes; refusing"; exit 1; }
if [ "$(cut -d'|' -f1 "$TMP/gpumap" | sort | uniq -d | wc -l)" -ne 0 ]; then
    echo "[!] a node has more than one GPU type in sinfo; the mapping would be ambiguous; refusing"; exit 1
fi
declare -A NODE_TYPE
while IFS='|' read -r node gtype; do NODE_TYPE["$node"]="$gtype"; done < "$TMP/gpumap"

echo "[*] sacct: all users' jobs (-a), one line per job (-X), partitions $PARTS, $START .. now"
sacct -a -X -P --partition="$PARTS" -S "$START" -E now --format="$FIELDS,NodeList" \
    | sed -E 's/(CANCELLED) by [0-9]+/\1/' > "$TMP/raw.psv"
head -1 "$TMP/raw.psv" | grep -q '|NodeList$' || { echo "[!] unexpected sacct header; refusing"; exit 1; }

tail -n +2 "$TMP/raw.psv" | awk -F'|' '{print $NF}' | sort -u > "$TMP/nodelists"
: > "$TMP/nl2type"
while IFS= read -r nl; do
    gt=""
    if [ -n "$nl" ] && [ "$nl" != "None assigned" ]; then
        types=$(scontrol show hostnames "$nl" 2>/dev/null | while read -r h; do printf '%s\n' "${NODE_TYPE[$h]:-}"; done | sort -u)
        n=$(printf '%s\n' "$types" | grep -c . || true)
        if [ "$n" -eq 1 ]; then gt="$types"; elif [ "$n" -gt 1 ]; then gt="mixed"; fi
    fi
    printf '%s\t%s\n' "$nl" "$gt" >> "$TMP/nl2type"
done < "$TMP/nodelists"

awk -F'|' -v OFS='|' 'NR == FNR { split($0, a, "\t"); m[a[1]] = a[2]; next }
    FNR == 1 { $NF = "GPUType"; print; next }
    { $NF = m[$NF]; print }' "$TMP/nl2type" "$TMP/raw.psv" > "$OUT"
cp "$TMP/gpumap" "$OUT.gpumap"

if head -1 "$OUT" | grep -q NodeList; then echo "[!] NodeList still in the header; not safe to copy"; exit 1; fi
if grep -qE " by [0-9]+" "$OUT"; then echo "[!] user IDs still present in $OUT; not safe to copy"; exit 1; fi
NODES_RE=$(cut -d'|' -f1 "$TMP/gpumap" | paste -sd'|' -)
if tail -n +2 "$OUT" | grep -qwE "$NODES_RE"; then echo "[!] a node name appears in the output; not safe to copy"; exit 1; fi

ROWS=$(($(wc -l < "$OUT") - 1))
echo "[+] $ROWS jobs -> $OUT"
echo "[*] per partition:"
tail -n +2 "$OUT" | cut -d'|' -f3 | sort | uniq -c
echo "[*] per GPUType (empty = never started or not a GPU node):"
tail -n +2 "$OUT" | awk -F'|' '{print ($NF == "" ? "(empty)" : $NF)}' | sort | uniq -c
echo "[*] node -> GPU type used (sinfo now; saved as $OUT.gpumap):"
sed 's/^/    /' "$OUT.gpumap"
echo "[*] time range of Submit: $(tail -n +2 "$OUT" | cut -d'|' -f4 | sort | sed -n '1p;$p' | tr '\n' ' ')"
[ "$ROWS" -lt 1000 ] && echo "[!] fewer than 1000 jobs: a short window, or sacct only shows your own jobs (no permission for -a)"
echo
echo "Next, on the Mac (from the repo folder):"
echo "  scp <user>@<login-node>:$OUT <user>@<login-node>:$OUT.gpumap data/ground_truth/"
