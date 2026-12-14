#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics
import sys
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_v2 as av

FIELDS = ["model", "target", "gpus", "cores", "task", "fits", "repeats_ok", "repeats_total", "max_model_len",
          "kv_cache_tokens", "startup_s", "generation_s", "makespan_s", "makespan_min", "makespan_max", "gpu_hours",
          "tok_s", "requests", "failed_requests", "running_reqs_median", "num_preemptions", "power_capped_share",
          "jobs"]
CAPACITY_STATUSES = {"kv_cache_tokens_too_small", "kv_cache_too_small", "oom", "sequence_state_limit",
                     "requests_failed"}
F7_NOT_PLANNED = [("bielik-11b-v3-awq", "titan2-2080s", 1, ("T2", "T3")),
                  ("bielik-11b-v3-awq", "flip-2080ti", 1, ("T3",))]


def _med(xs) -> Optional[float]:
    v = [x for x in xs if isinstance(x, (int, float)) and not isinstance(x, bool)]
    if not v:
        return None
    m = statistics.median(v)
    return int(m) if isinstance(m, float) and m.is_integer() and all(isinstance(x, int) for x in v) else m


def load_all_cells(results_dir: str) -> List[Dict[str, Any]]:
    out = []
    for p in sorted(glob.glob(os.path.join(results_dir, "**", "cells", "*.json"), recursive=True)):
        with open(p, encoding="utf-8") as f:
            out.append(json.load(f))
    return out


NO_CELL = "no cell written"


def add_planned(cells: List[Dict[str, Any]], manifest: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not manifest:
        return cells
    have = {c.get("cell_id") for c in cells}
    extra = [dict(pc, status=NO_CELL) for pc in manifest.get("cells", []) if pc.get("cell_id") not in have]
    return cells + extra


def load_manifest(results_dir: str) -> Optional[Dict[str, Any]]:
    path = os.path.join(results_dir, "manifest.json")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def is_request_table_cell(c: Dict[str, Any]) -> bool:
    return "request-table" in (c.get("claims") or []) and c.get("prefix_caching", True) is not False


def _round(v: Optional[float], n: int = 1) -> Optional[float]:
    return None if v is None else round(v, n)


def build_rows(cells: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple, List[Dict[str, Any]]] = {}
    for c in cells:
        if is_request_table_cell(c):
            groups.setdefault((c["model"], c["target"], c.get("tp", 1), c.get("cores"), c.get("task")), []).append(c)
    rows = []
    for (model, target, tp, cores, task), cs in groups.items():
        ok = [c for c in cs if c.get("status") == "ok"]
        row: Dict[str, Any] = dict(model=model, target=target, gpus=tp, cores=cores, task=task, repeats_ok=len(ok),
                                   repeats_total=len(cs),
                                   jobs=" ".join(sorted({str(c.get("slurm_job_id")) for c in cs if c.get("slurm_job_id")})),
                                   max_model_len=_med(c.get("max_model_len") for c in cs),
                                   failed_requests=max((c.get("failed_requests") or 0) for c in cs))
        if ok:
            ms = [av.metric(c, "makespan_s") for c in ok]
            ms = [m for m in ms if m is not None]
            row.update(fits="yes", kv_cache_tokens=_med(c.get("kv_cache_tokens") for c in ok),
                       startup_s=_round(_med(c.get("startup_s") for c in ok)),
                       generation_s=_round(_med(c.get("generation_s") for c in ok)),
                       makespan_s=_round(_med(ms)), makespan_min=_round(min(ms)) if ms else None,
                       makespan_max=_round(max(ms)) if ms else None,
                       gpu_hours=_round(_med(ms) * tp / 3600.0, 3) if ms else None,
                       tok_s=_round(_med(c.get("throughput_tok_s") for c in ok)),
                       requests=_med(c.get("completed_requests") for c in ok),
                       running_reqs_median=_med(c.get("running_reqs_median") for c in ok),
                       num_preemptions=_med(c.get("num_preemptions") for c in ok),
                       power_capped_share=_round(_med(c.get(av.CAPPED_KEY) for c in ok), 2))
        else:
            statuses = sorted({str(c.get("status")) for c in cs})
            kind = "does not fit" if set(statuses) <= CAPACITY_STATUSES else "no ok cell"
            row["fits"] = f"{kind} ({', '.join(statuses)})"
        rows.append(row)
    seen = {(r["model"], r["target"], r["gpus"], r["task"]) for r in rows}
    t3_ran = any(c.get("task") == "T3" and c.get("status") != NO_CELL for c in cells)
    for model, target, tp, tasks in F7_NOT_PLANNED:
        tasks = tuple(t for t in tasks if t != "T3" or t3_ran)
        if not any(r["model"] == model and r["target"] == target and r["gpus"] == tp for r in rows):
            continue
        cores = next(r["cores"] for r in rows if r["model"] == model and r["target"] == target and r["gpus"] == tp)
        for t in tasks:
            if (model, target, tp, t) not in seen:
                rows.append(dict(model=model, target=target, gpus=tp, cores=cores, task=t,
                                 fits="does not fit (F7, no cell planned)", repeats_ok=0, repeats_total=0))
    return sorted(rows, key=lambda r: (r["model"], r["target"], r["gpus"], str(r["cores"]), str(r["task"])))


def print_table(rows: List[Dict[str, Any]], out=None) -> None:
    out = out or sys.stdout
    cols = [("model", 20), ("target", 14), ("gpus", 4), ("task", 4), ("fits", 30), ("repeats_ok", 3), ("startup_s", 7),
            ("generation_s", 8), ("makespan_s", 8), ("gpu_hours", 7), ("tok_s", 7), ("kv_cache_tokens", 8)]
    print("  ".join(f"{c[:w]:<{w}}" for c, w in cols), file=out)
    for r in rows:
        cells = []
        for c, w in cols:
            v = r.get(c)
            v = "-" if v is None else (f"{v:g}" if isinstance(v, float) else str(v))
            cells.append(f"{v[:w]:<{w}}" if c in ("model", "target", "fits", "task") else f"{v:>{w}}")
        print("  ".join(cells), file=out)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("results_dir")
    p.add_argument("--out", help="CSV (e.g. data/h1_v2_request_table.csv); default: print only")
    args = p.parse_args(argv)
    cells = load_all_cells(args.results_dir)
    if not cells:
        print(f"[!] no cells under {args.results_dir}", file=sys.stderr)
        return 1
    rows = build_rows(add_planned(cells, load_manifest(args.results_dir)))
    print_table(rows)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"[+] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
