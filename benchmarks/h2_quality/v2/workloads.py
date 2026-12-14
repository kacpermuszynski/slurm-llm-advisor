#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "h1_hardware"))

REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PLACEHOLDER = "{text}"
NO_THINKING_PREFIXES = ("qwen3",)

Item = Tuple[str, str]


def load_template(path: str) -> Dict[str, str]:
    with open(os.path.expanduser(path), encoding="utf-8") as f:
        t = json.load(f)
    if not isinstance(t, dict) or not isinstance(t.get("user"), str) or t["user"].count(PLACEHOLDER) != 1:
        raise ValueError(f"{path}: needs a 'user' string with exactly one {PLACEHOLDER}")
    if "system" in t and (not isinstance(t["system"], str) or PLACEHOLDER in t["system"]):
        raise ValueError(f"{path}: 'system' must be a string without {PLACEHOLDER}")
    extra = set(t) - {"system", "user", "_note"}
    if extra:
        raise ValueError(f"{path}: unknown fields {sorted(extra)}")
    return t


def model_extra(model_key: str) -> Dict[str, Any]:
    if model_key.lower().startswith(NO_THINKING_PREFIXES):
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return {}


def items_anonymisation(release_dir: str, language: str = "Polish") -> List[Item]:
    sys.path.insert(0, HERE)
    import multigrascco
    with open(multigrascco.release_files(release_dir, language)[0], encoding="utf-8") as f:
        docs = json.load(f)
    return sorted((d["filename"], d["text"]) for d in docs)


def items_translation(source: str, origlang: Optional[str] = None) -> List[Item]:
    import task_lengths
    src = os.path.expanduser(source)
    if os.path.isdir(src):
        if origlang:
            raise ValueError("--origlang applies to WMT SGML files only")
        return [(uid, text) for uid, text, _ in task_lengths.units_txt(src)]
    return list(task_lengths.read_wmt_sgm(src, origlang).items())


def build(items: List[Item], template: Dict[str, str], model_key: str, max_tokens: Optional[int] = None,
          ratio: Optional[float] = None, count: Optional[Callable[[str], int]] = None) -> List[Dict[str, Any]]:
    if (max_tokens is None) == (ratio is None):
        raise ValueError("give exactly one of max_tokens or ratio")
    if ratio is not None and count is None:
        raise ValueError("a ratio needs the model's tokenizer")
    extra = model_extra(model_key)
    out = []
    for uid, text in items:
        msgs = ([{"role": "system", "content": template["system"]}] if template.get("system") else []) + \
               [{"role": "user", "content": template["user"].replace(PLACEHOLDER, text)}]
        mt = max_tokens if max_tokens is not None else max(16, math.ceil(ratio * count(text)))
        rec: Dict[str, Any] = {"id": uid, "messages": msgs, "max_tokens": int(mt)}
        if extra:
            rec["extra"] = extra
        out.append(rec)
    if len({r["id"] for r in out}) != len(out):
        raise ValueError("duplicate item ids")
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--task", required=True, choices=["anonymisation", "translation"])
    b.add_argument("--release", help="anonymisation: the unzipped MultiGraSCCo folder")
    b.add_argument("--language", default="Polish", help="anonymisation: the release's language version (test: Polish)")
    b.add_argument("--source", help="translation: WMT20 source .sgm, or a folder of .txt files")
    b.add_argument("--origlang", help="translation: keep only WMT documents with this origlang (e.g. pl)")
    b.add_argument("--template", required=True)
    b.add_argument("--model-key", required=True, help="smoke_config.json key (decides model-specific request fields)")
    b.add_argument("--max-tokens", type=int)
    b.add_argument("--max-tokens-ratio", type=float)
    b.add_argument("--tokenizer", help="repo or tokenizer.json for --max-tokens-ratio")
    b.add_argument("--cache-dir", default="~/.cache/llm-hpc-benchmarks/tokenizers")
    b.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = os.path.abspath(os.path.expanduser(a.out))
    if a.task == "anonymisation":
        if not a.release:
            raise SystemExit("--release is required for anonymisation")
        items = items_anonymisation(a.release, a.language)
    else:
        if not a.source:
            raise SystemExit("--source is required for translation")
        items = items_translation(a.source, a.origlang)
    count = None
    if a.max_tokens_ratio is not None:
        if not a.tokenizer:
            raise SystemExit("--max-tokens-ratio needs --tokenizer")
        import task_lengths
        tok = task_lengths.Tokenizer(task_lengths.fetch_tokenizer_json(a.tokenizer, a.cache_dir), a.tokenizer)
        count = tok.count
    recs = build(items, load_template(a.template), a.model_key, a.max_tokens, a.max_tokens_ratio, count)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(recs)} requests -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
