#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(os.path.expanduser(path), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def reference_lengths(paths: List[str]) -> Dict[str, Tuple[int, int]]:
    ref: Dict[str, Tuple[int, int]] = {}
    for p in paths:
        for r in read_jsonl(p):
            rid, pt, ct = r.get("id"), r.get("prompt_tokens"), r.get("completion_tokens")
            if not isinstance(pt, int) or not isinstance(ct, int):
                raise ValueError(f"{p}: id {rid}: no integer prompt_tokens / completion_tokens")
            if r.get("finish_reason") != "stop":
                raise ValueError(f"{p}: id {rid}: finish_reason {r.get('finish_reason')!r}, not 'stop'")
            if rid in ref and ref[rid][0] != pt:
                raise ValueError(f"id {rid}: prompt_tokens differ between references ({ref[rid][0]} vs {pt})")
            ref[rid] = (pt, max(ct, ref.get(rid, (pt, 0))[1]))
    return ref


def cap(records: List[Dict[str, Any]], ref: Dict[str, Tuple[int, int]], context: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    out, capped, headroom = [], [], []
    for r in records:
        rid = r.get("id")
        if rid not in ref:
            raise ValueError(f"id {rid}: not in the reference outputs")
        pt, ct = ref[rid]
        limit = min(r["max_tokens"], context - pt)
        if limit < ct:
            raise ValueError(f"id {rid}: the reference answer ({ct} tokens) would not fit under the cap {limit}")
        if limit != r["max_tokens"]:
            capped.append({"id": rid, "max_tokens": r["max_tokens"], "capped": limit})
        headroom.append(limit - ct)
        out.append(dict(r, max_tokens=limit))
    return out, {"records": len(out), "capped": capped, "min_headroom_tokens": min(headroom) if headroom else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", required=True)
    ap.add_argument("--reference", action="append", required=True, help="outputs.jsonl of an earlier cell (repeatable)")
    ap.add_argument("--context", type=int, required=True, help="the server's --max-model-len")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    try:
        recs = read_jsonl(args.workload)
        new, info = cap(recs, reference_lengths(args.reference), args.context)
    except (OSError, ValueError) as e:
        print(f"[!] {e}; nothing written")
        return 1
    if os.path.exists(args.out):
        print(f"[!] {args.out} exists; nothing written")
        return 1
    with open(args.out, "w", encoding="utf-8") as f:
        for r in new:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    info.update(workload=args.workload, workload_sha256=sha(args.workload), out=args.out, out_sha256=sha(args.out),
                context=args.context, references=args.reference)
    with open(args.out + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1, ensure_ascii=False)
    print(f"[+] {args.out}: {info['records']} records, {len(info['capped'])} capped, "
          f"min headroom {info['min_headroom_tokens']} tokens; SHA-256 {info['out_sha256'][:16]}… (meta: .meta.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
