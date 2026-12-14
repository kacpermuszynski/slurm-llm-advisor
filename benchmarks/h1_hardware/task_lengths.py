#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
import re
import sys
import urllib.request
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

DEFAULT_MODELS: Dict[str, str] = {
    "bielik-11b-v3.0": "speakleash/Bielik-11B-v3.0-Instruct-awq",
    "qwen3.5-9b": "Qwen/Qwen3.5-9B",
    "qwen3.5-27b": "Qwen/Qwen3.5-27B",
    "llama-3.1-70b": "RedHatAI/Meta-Llama-3.1-70B-Instruct-quantized.w4a16",
}
DEFAULT_LIMITS = [2800, 8192, 16384, 32768]

FIELDS = ["task", "model", "tokenizer", "units", "in_total", "in_mean", "in_p50", "in_p90", "in_max", "ref_units",
          "ref_total", "ref_mean", "ref_p90", "ref_max"]

Unit = Tuple[str, str, Optional[str]]


_DOC_RE = re.compile(r"<doc\b([^>]*)>(.*?)</doc>", re.S | re.I)
_SEG_RE = re.compile(r"<seg\b[^>]*>(.*?)</seg>", re.S | re.I)
_ATTR_RE = re.compile(r'(\w+)\s*=\s*"([^"]*)"')


def read_wmt_sgm(path: str, origlang: Optional[str] = None) -> Dict[str, str]:
    with open(os.path.expanduser(path), encoding="utf-8") as f:
        raw = f.read()
    docs: Dict[str, str] = {}
    for attrs, body in _DOC_RE.findall(raw):
        a = dict(_ATTR_RE.findall(attrs))
        docid = a.get("docid")
        if not docid:
            raise ValueError(f"{path}: a <doc> without docid")
        if origlang is not None:
            if "origlang" not in a:
                raise ValueError(f"{path}: document {docid} has no origlang attribute")
            if a["origlang"] != origlang:
                continue
        segs = [html.unescape(s).strip() for s in _SEG_RE.findall(body)]
        docs[docid] = "\n".join(segs)
    if not docs:
        raise ValueError(f"{path}: no <doc docid=...> found" + (f" with origlang={origlang}" if origlang else "")
                         + "; is this a WMT SGML/XML file?")
    return docs


def units_wmt(spec: str) -> List[Unit]:
    parts = [p for p in spec.split(",") if p]
    src = read_wmt_sgm(parts[0])
    ref = read_wmt_sgm(parts[1]) if len(parts) > 1 else {}
    if ref and set(ref) != set(src):
        raise ValueError(f"source and reference documents differ: {len(set(src) ^ set(ref))} docids not in both")
    return [(d, t, ref.get(d)) for d, t in src.items()]


def _files(root: str, ext: str) -> List[str]:
    root = os.path.expanduser(root)
    if not os.path.isdir(root):
        raise ValueError(f"not a directory: {root}")
    out = []
    for dirpath, _, names in os.walk(root):
        out += [os.path.join(dirpath, n) for n in names if n.lower().endswith(ext)]
    if not out:
        raise ValueError(f"no {ext} files under {root}")
    return sorted(out)


def units_txt(spec: str) -> List[Unit]:
    root = os.path.expanduser(spec)
    res = []
    for p in _files(root, ".txt"):
        with open(p, encoding="utf-8") as f:
            res.append((os.path.relpath(p, root), f.read(), None))
    return res


def units_json(spec: str) -> List[Unit]:
    root = os.path.expanduser(spec)
    res = []
    for p in _files(root, ".json"):
        with open(p, encoding="utf-8") as f:
            obj = json.load(f)
        res.append((os.path.relpath(p, root), json.dumps(obj, ensure_ascii=False, separators=(",", ":")), None))
    return res


def units_mgs(spec: str) -> List[Unit]:
    with open(os.path.expanduser(spec), encoding="utf-8") as f:
        docs = json.load(f)
    if not isinstance(docs, list) or not all(isinstance(d, dict) and "filename" in d and "text" in d for d in docs):
        raise ValueError(f"{spec}: expected a list of {{filename, text, ...}} letters")
    return [(d["filename"], d["text"], None) for d in sorted(docs, key=lambda d: d["filename"])]


READERS: Dict[str, Callable[[str], List[Unit]]] = {"wmt-sgm": units_wmt, "txt-dir": units_txt, "json-dir": units_json,
                                                   "mgs-json": units_mgs}


def parse_task(arg: str) -> Tuple[str, str, str]:
    name, _, rest = arg.partition(":")
    reader, _, spec = rest.partition(":")
    if not name or reader not in READERS or not spec:
        raise ValueError(f"--task {arg!r}: expected NAME:READER:SPEC with READER one of {sorted(READERS)}")
    return name, reader, spec


class Tokenizer:

    def __init__(self, path: str, label: str):
        try:
            from tokenizers import Tokenizer as _T
        except ImportError as e:
            raise SystemExit("this tool needs the `tokenizers` package: python3 -m venv .venv-tok && "
                             ".venv-tok/bin/pip install tokenizers") from e
        self._tok = _T.from_file(path)
        self.label = label

    def count(self, text: str) -> int:
        return len(self._tok.encode(text, add_special_tokens=False).ids)


def fetch_tokenizer_json(repo_or_path: str, cache_dir: str) -> str:
    p = os.path.expanduser(repo_or_path)
    if os.path.isfile(p):
        return p
    dest = os.path.join(os.path.expanduser(cache_dir), repo_or_path.replace("/", "__"), "tokenizer.json")
    if not os.path.isfile(dest):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        url = f"https://huggingface.co/{repo_or_path}/resolve/main/tokenizer.json"
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(dest + ".part", "wb") as f:
                f.write(r.read())
        except Exception as e:
            raise SystemExit(f"could not download {url}: {e} (gated repo? give a local tokenizer.json instead)") from e
        os.replace(dest + ".part", dest)
    return dest


def percentile(xs: Sequence[int], q: float) -> Optional[float]:
    if not xs:
        return None
    v = sorted(xs)
    k = (len(v) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return float(v[lo]) if lo == hi else v[lo] + (v[hi] - v[lo]) * (k - lo)


def summarise(task: str, model: str, tokenizer_label: str, counts: List[Tuple[str, int, Optional[int]]],
              limits: Sequence[int]) -> Dict[str, object]:
    ins = [c for _, c, _ in counts]
    refs = [r for _, _, r in counts if r is not None]
    row: Dict[str, object] = dict(task=task, model=model, tokenizer=tokenizer_label, units=len(ins), in_total=sum(ins),
                                  in_mean=round(sum(ins) / len(ins), 1) if ins else None, in_p50=percentile(ins, 50),
                                  in_p90=percentile(ins, 90), in_max=max(ins) if ins else None, ref_units=len(refs),
                                  ref_total=sum(refs) if refs else None,
                                  ref_mean=round(sum(refs) / len(refs), 1) if refs else None,
                                  ref_p90=percentile(refs, 90), ref_max=max(refs) if refs else None)
    for lim in limits:
        row[f"over_{lim}"] = sum(1 for _, c, r in counts if c + (r or 0) > lim)
    return row


def measure(tasks: Iterable[Tuple[str, List[Unit]]], tokenizers: Dict[str, object], limits: Sequence[int]):
    rows, per_unit = [], []
    for task, units in tasks:
        for model, tok in tokenizers.items():
            counts = []
            for uid, text, ref in units:
                c = tok.count(text)
                r = tok.count(ref) if ref is not None else None
                counts.append((uid, c, r))
                per_unit.append(dict(task=task, model=model, unit=uid, in_tokens=c, ref_tokens=r))
            rows.append(summarise(task, model, getattr(tok, "label", model), counts, limits))
    return rows, per_unit


def write_csv(path: str, rows: List[Dict[str, object]]) -> None:
    ap = os.path.abspath(os.path.expanduser(path))
    os.makedirs(os.path.dirname(ap) or ".", exist_ok=True)
    fields = list(rows[0]) if rows else FIELDS
    with open(ap, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def print_table(rows: List[Dict[str, object]]) -> None:
    cols = ["task", "model", "units", "in_mean", "in_p90", "in_max", "ref_mean", "ref_max"] + \
           [k for k in (rows[0] if rows else {}) if k.startswith("over_")]
    print("\t".join(cols))
    for r in rows:
        print("\t".join("" if r.get(c) is None else str(r.get(c)) for c in cols))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", action="append", required=True, help="NAME:READER:SPEC (repeatable)")
    ap.add_argument("--model", action="append", default=[], help="NAME=REPO_OR_TOKENIZER_JSON (repeatable)")
    ap.add_argument("--limit", action="append", type=int, default=[], help="context limits to count units over")
    ap.add_argument("--cache-dir", default="~/.cache/llm-hpc-benchmarks/tokenizers")
    ap.add_argument("--out", help="summary CSV")
    ap.add_argument("--per-unit", help="per-unit CSV")
    a = ap.parse_args(argv)
    models = dict(m.split("=", 1) for m in a.model) if a.model else dict(DEFAULT_MODELS)
    tasks = []
    for t in a.task:
        name, reader, spec = parse_task(t)
        tasks.append((name, READERS[reader](spec)))
    toks = {name: Tokenizer(fetch_tokenizer_json(src, a.cache_dir), src) for name, src in models.items()}
    rows, per_unit = measure(tasks, toks, a.limit or DEFAULT_LIMITS)
    print_table(rows)
    if a.out:
        write_csv(a.out, rows)
    if a.per_unit:
        write_csv(a.per_unit, per_unit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
