#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_campaign as ac
import campaign
import smoke

SATURATION_GAIN = 0.10
FIELDS = ["model", "target", "tp", "fits", "gres", "max_model_len", "kv_cache_tokens", "tok_s_c1", "tok_s_c8",
          "tok_s_c32", "tok_s_c128", "saturates_at", "startup_cold_s", "startup_warm_s", "min_cpus", "min_cpus_worst_ratio",
          "power_capped_share", "cells", "jobs"]


def _med(xs) -> Optional[float]:
    v = [x for x in xs if isinstance(x, (int, float))]
    return statistics.median(v) if v else None


def saturation(tput: Dict[int, float], gain: float = SATURATION_GAIN) -> Optional[str]:
    cs = sorted(tput)
    if len(cs) < 2:
        return None
    for lo, hi in zip(cs, cs[1:]):
        if tput[hi] / tput[lo] < 1.0 + gain:
            return str(lo)
    return f">{cs[-1]}"


def min_cpus(rows: List[Dict[str, Any]], model: str, target: str) -> Tuple[Optional[int], Optional[float]]:
    c1 = [r for r in rows if r["claim"] == "C1" and not r["comparison"].startswith("TP=2")
          and r["model"] == model and r["target"] == target and r["ratio_median"] is not None]
    if not c1:
        return None, None
    best, worst = ac.BASE_CORES, 1.0
    for k in sorted({r["treatment"] for r in c1 if r["treatment"] < ac.BASE_CORES}, reverse=True):
        sel = [r for r in c1 if r["treatment"] == k]
        if any(r["decision"] == "effect" and r["ratio_median"] < 1.0 for r in sel):
            break
        best, worst = k, min(r["ratio_median"] for r in sel)
    return best, round(worst, 3)


def server_starts(cells: List[Dict[str, Any]]) -> Dict[Tuple[str, str, int], Dict[str, List[float]]]:
    seen = {}
    for c in cells:
        seen[(c.get("slurm_job_id"), c.get("setup_index"))] = c
    out: Dict[Tuple[str, str, int], Dict[str, List[float]]] = {}
    for c in seen.values():
        if not isinstance(c.get("startup_s"), (int, float)):
            continue
        cold = isinstance(c.get("compile_s"), (int, float)) and c["compile_s"] > ac.COLD_COMPILE_S
        out.setdefault((c["model"], c["target"], c.get("tp", 1)), {"cold": [], "warm": []})[
            "cold" if cold else "warm"].append(c["startup_s"])
    return out


def build_table(cells: List[Dict[str, Any]], rows: List[Dict[str, Any]], cfg: Dict[str, Any],
                feas_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    starts = server_starts(cells)
    smoke_status = {}
    for r in sorted(feas_rows, key=lambda r: int(float(r.get("slurm_job_id") or 0))):
        smoke_status[(r["model_key"], r["target"])] = r["status"]
    planned = {(p["model"], p["target"]): p for p in smoke.plan_pairs(cfg)}
    tier = {(t["model"], t["target"]) for t in campaign.TP2_TIER}
    keys = sorted({(c["model"], c["target"], c.get("tp", 1)) for c in cells}
                  | {(m, t, 1) for m, t in planned} | {(m, t, 1) for m, t in smoke_status})
    table = []
    for model, target, tp in keys:
        tput = {k[2]: v for k, v in ac.baseline_throughput(cells, tp).items() if k[0] == model and k[1] == target}
        mine = [c for c in cells if c["model"] == model and c["target"] == target and c.get("tp", 1) == tp]
        base = [c for c in mine if c.get("cores") == ac.BASE_CORES and c.get("binding") == "none"
                and c.get("gmu") == 0.9 and c.get("length") == "medium"
                and set(c.get("kinds") or []) & {"baseline", "profile", "c5", "tp2", "tp2tier"}]
        warm_base = [c for c in base if not (isinstance(c.get("compile_s"), (int, float))
                                             and c["compile_s"] > ac.COLD_COMPILE_S)]
        status = smoke_status.get((model, target))
        if tp > 1:
            fits = "yes (TP=2)"
        elif status == "ok" or (status is None and base):
            fits = "yes"
        elif status:
            fits = f"no ({status})" + ("; TP=2 instead" if (model, target) in tier else "")
        elif planned.get((model, target), {}).get("skip_reason") == "weights_exceed_vram":
            fits = "no (weights >= 95% of VRAM)" + ("; TP=2 instead" if (model, target) in tier else "")
        else:
            continue
        gres = None
        if target in cfg["targets"]:
            gres = campaign.gres_for(cfg["targets"][target], tp)
        st = starts.get((model, target, tp), {"cold": [], "warm": []})
        caps = [c.get("gpu_power_capped_share") for c in base]
        table.append({
            "model": model, "target": target, "tp": tp, "fits": fits, "gres": gres,
            "max_model_len": _med(c.get("max_model_len") for c in base),
            "kv_cache_tokens": _med(c.get("kv_cache_tokens") for c in (warm_base or base)),
            **{f"tok_s_c{k}": (round(tput[k], 1) if k in tput else None) for k in (1, 8, 32, 128)},
            "saturates_at": saturation(tput),
            "startup_cold_s": _med(st["cold"]), "startup_warm_s": _med(st["warm"]),
            **dict(zip(("min_cpus", "min_cpus_worst_ratio"),
                       min_cpus(rows, model, target) if tp == 1 else (None, None))),
            "power_capped_share": (round(_med(caps), 2) if _med(caps) is not None else None),
            "cells": len(mine),
            "jobs": " ".join(sorted({str(c.get("slurm_job_id")) for c in mine})),
        })
    return table


def print_table(table: List[Dict[str, Any]], out=sys.stdout) -> None:
    cols = [("model", 24), ("target", 14), ("tp", 2), ("fits", 10), ("tok_s_c1", 8), ("tok_s_c32", 9),
            ("tok_s_c128", 10), ("saturates_at", 6), ("kv_cache_tokens", 8), ("startup_warm_s", 6),
            ("startup_cold_s", 6), ("min_cpus", 4), ("min_cpus_worst_ratio", 5)]
    heads = {"tok_s_c1": "tok/s@1", "tok_s_c32": "tok/s@32", "tok_s_c128": "tok/s@128", "saturates_at": "sat",
             "kv_cache_tokens": "KV tok", "startup_warm_s": "warm", "startup_cold_s": "cold", "min_cpus": "cpus",
             "min_cpus_worst_ratio": "worst"}
    print("  ".join(f"{heads.get(c, c):<{w}}" for c, w in cols), file=out)
    for r in table:
        cells = []
        if r["fits"].startswith("no"):
            print(f"{r['model'][:24]:<24}  {r['target'][:14]:<14}  {r['tp']:>2}  {r['fits']}", file=out)
            continue
        for c, w in cols:
            v = r.get(c)
            v = "-" if v is None else (f"{v:g}" if isinstance(v, float) else str(v))
            cells.append(f"{v[:w]:<{w}}" if c in ("model", "target", "fits") else f"{v:>{w}}")
        print("  ".join(cells), file=out)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("results_dir")
    p.add_argument("--feasibility", default=campaign.DEFAULT_FEASIBILITY)
    p.add_argument("--config", default=smoke.DEFAULT_CONFIG)
    p.add_argument("--out", help="CSV (e.g. data/h1_request_table.csv); default: print only")
    args = p.parse_args(argv)
    cells = ac.load_cells(args.results_dir)
    if not cells:
        print(f"[!] no ok cells under {args.results_dir}", file=sys.stderr)
        return 1
    feas_rows = []
    if os.path.isfile(args.feasibility):
        with open(args.feasibility, encoding="utf-8") as f:
            feas_rows = [r for r in csv.DictReader(f) if not r.get("excluded")
                         and r.get("vllm_version", campaign.CAMPAIGN_VLLM) == campaign.CAMPAIGN_VLLM]
    rows = ac.analyze(cells, campaign.C5_PAIRS, ac.SEED, campaign.TP2_TIER)
    table = build_table(cells, rows, smoke.load_config(args.config), feas_rows)
    print_table(table)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(table)
        print(f"[+] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
