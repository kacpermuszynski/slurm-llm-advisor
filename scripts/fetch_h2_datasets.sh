#!/usr/bin/env bash
set -euo pipefail

ROOT="${H2_DATASETS:-$HOME/datasets}"
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1
TODAY="$(date -u +%Y-%m-%d)"

sha() { sha256sum "$1" | cut -d' ' -f1; }

fetch() {
    local url="$1" dest="$2" want="${3:-}"
    local dir; dir="$(dirname "$dest")"
    if [ "$DRY" = 1 ]; then echo "would fetch $url -> $dest${want:+ (sha256 $want...)}"; return 0; fi
    mkdir -p "$dir"
    if [ -f "$dest" ] && { [ -z "$want" ] || [[ "$(sha "$dest")" == "$want"* ]]; }; then
        echo "[ok]   $dest (present)"
    else
        echo "[get]  $url"
        curl -fL --retry 3 --retry-delay 5 -o "$dest.part" "$url"
        mv "$dest.part" "$dest"
    fi
    local got; got="$(sha "$dest")"
    if [ -n "$want" ] && [[ "$got" != "$want"* ]]; then
        echo "[FAIL] $dest: sha256 $got does not start with $want." >&2
        exit 1
    fi
    printf '%s\t%s\t%s\t%s\n' "$(basename "$dest")" "$got" "$url" "$TODAY" >> "$dir/MANIFEST.txt"
}

check() {
    local f="$1" want="$2"
    [ "$DRY" = 1 ] && { echo "would check $f (sha256 $want...)"; return 0; }
    local got; got="$(sha "$f")"
    [[ "$got" == "$want"* ]] || { echo "[FAIL] $f: sha256 $got does not start with $want." >&2; exit 1; }
    echo "[ok]   $f"
}

echo "== WMT20 Polish-English (T1: test set; dev: newsdev2020)"
fetch https://data.statmt.org/wmt20/translation-task/test.tgz "$ROOT/wmt20/test.tgz" 22b23a6e59d77d09
fetch https://data.statmt.org/wmt20/translation-task/dev.tgz  "$ROOT/wmt20/dev.tgz"  65172cb3d4dd98c6
if [ "$DRY" = 0 ]; then
    (cd "$ROOT/wmt20" && tar -xzf test.tgz sgm/newstest2020-plen-src.pl.sgm sgm/newstest2020-plen-ref.en.sgm \
                      && tar -xzf dev.tgz dev/newsdev2020-plen-src.pl.sgm dev/newsdev2020-plen-ref.en.sgm)
fi
check "$ROOT/wmt20/sgm/newstest2020-plen-src.pl.sgm" d3b1117ce52ec02b
check "$ROOT/wmt20/sgm/newstest2020-plen-ref.en.sgm" 0bc6687f3da4ab6d
check "$ROOT/wmt20/dev/newsdev2020-plen-src.pl.sgm"  fed28502924f77d9
check "$ROOT/wmt20/dev/newsdev2020-plen-ref.en.sgm"  9f6146177c3892c1

echo "== MultiGraSCCo (T2; Zenodo record 18847836)"
fetch "https://zenodo.org/records/18847836/files/MultiGraSCCo_annotations.zip?download=1" \
      "$ROOT/multigrascco/MultiGraSCCo_annotations.zip" bfbd84d32a39dd53
fetch "https://zenodo.org/records/18847836/files/IPI%20-%20Annotation%20Guidelines%20-%20GraSCCo.pdf?download=1" \
      "$ROOT/multigrascco/IPI - Annotation Guidelines - GraSCCo.pdf"

[ "$DRY" = 1 ] && { echo "dry run: nothing downloaded"; exit 0; }
echo
echo "Done. Sizes:"; du -sh "$ROOT"/wmt20 "$ROOT"/multigrascco
