#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import re
import statistics
import sys
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_campaign as ac

SPEC = os.path.join(HERE, "analysis_v2_spec.json")
SEED = 20261124
CAPPED_KEY = "gpu_power_capped_share"
FIELDS = ["id", "claim", "primary", "kind", "n_pairs", "ratio_median", "ci_low", "ci_high", "decision", "p_boot",
          "p_holm", "holm_reject", "extra", "expect"]


def load_spec(path: str = SPEC) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["comparisons"]


def load_repeat_map(path: str = SPEC) -> Dict[str, int]:
    with open(path, encoding="utf-8") as f:
        return {str(k): int(v) for k, v in json.load(f).get("replication_repeats", {}).items() if not k.startswith("_")}


def load_exclusions(path: str = SPEC) -> Dict[str, str]:
    with open(path, encoding="utf-8") as f:
        return {str(k): v for k, v in json.load(f).get("replication_exclude_jobs", {}).items()}


def metric(c: Dict[str, Any], name: str) -> Optional[float]:
    if name == "makespan_s":
        s, g = c.get("startup_s"), c.get("generation_s")
        return s + g if isinstance(s, (int, float)) and isinstance(g, (int, float)) else None
    v = c.get(name)
    return v if isinstance(v, (int, float)) else None


def load_cells(results_dir: Optional[str]) -> List[Dict[str, Any]]:
    if not results_dir:
        return []
    out = []
    for p in glob.glob(os.path.join(results_dir, "**", "cells", "*.json"), recursive=True):
        with open(p, encoding="utf-8") as f:
            c = json.load(f)
        if c.get("status") == "ok":
            out.append(c)
    return out


_REPL_DIR = re.compile(r"^r2-(sync|peak)__(.+)__tp(\d+)__c(\d+)__(\w+)$")


def load_replication(root: Optional[str], exclude: Iterable[str] = (),
                     repeats: Optional[Dict[str, int]] = None) -> List[Dict[str, Any]]:
    skip = {str(j) for j in exclude}
    if not root:
        return []
    out = []
    for d in sorted(glob.glob(os.path.join(root, "r2-*__*"))):
        m = _REPL_DIR.match(os.path.basename(d))
        if not m:
            continue
        mode, model, gpus, cores, job = m.groups()
        if job in skip:
            continue
        if repeats and job not in repeats:
            print(f"# replication job {job} has no repeat in replication_repeats: left out", file=sys.stderr)
            continue
        for p in sorted(glob.glob(os.path.join(d, f"{mode}_*.json"))):
            with open(p, encoding="utf-8") as f:
                rec = json.load(f)
            rec.setdefault("shape", os.path.basename(p)[len(mode) + 1:-len(".json")])
            rec.update(mode=mode, model=model, gpus=int(gpus), cores=int(cores), job=job)
            if repeats:
                rec["repeat_fixed"] = repeats[job]
            out.append(rec)
    return out


def with_repeats(recs: List[Dict[str, Any]], group: Iterable[str]) -> List[Dict[str, Any]]:
    keys = list(group)
    jobs: Dict[Tuple, List[str]] = defaultdict(list)
    for r in recs:
        k = tuple(r.get(x) for x in keys)
        if r["job"] not in jobs[k]:
            jobs[k].append(r["job"])
    for k in jobs:
        jobs[k].sort(key=lambda j: (len(j), j))
    for r in recs:
        r["repeat"] = (r["repeat_fixed"] if "repeat_fixed" in r
                       else jobs[tuple(r.get(x) for x in keys)].index(r["job"]) + 1)
    return recs


def _match(c: Dict[str, Any], cond: Dict[str, Any]) -> bool:
    return all(c.get(k) == v for k, v in cond.items())


def _by_repeat(cells: List[Dict[str, Any]], cond: Dict[str, Any], name: str) -> Dict[Any, float]:
    vals: Dict[Any, List[float]] = defaultdict(list)
    for c in cells:
        if _match(c, cond):
            v = metric(c, name)
            if v is not None:
                vals[c.get("repeat")].append(v)
    return {r: statistics.median(v) for r, v in vals.items()}


def _pair_by_repeat(cells: List[Dict[str, Any]], pair: Dict[str, Any], name: str) -> Dict[Any, float]:
    t = _by_repeat(cells, {**pair["fixed"], **pair["treat"]}, name)
    b = _by_repeat(cells, {**pair["fixed"], **pair["base"]}, name)
    return {r: t[r] / b[r] for r in set(t) & set(b) if b[r] > 0}


def ratios_simple(cells: List[Dict[str, Any]], spec: Dict[str, Any]) -> List[float]:
    q = _pair_by_repeat(cells, spec, spec["metric"])
    return [q[r] for r in sorted(q, key=str)]


def gain_ratios(cells: List[Dict[str, Any]], spec: Dict[str, Any]) -> List[float]:
    num = _pair_by_repeat(cells, spec["numerator"], spec["metric"])
    den = _pair_by_repeat(cells, spec["denominator"], spec["metric"])
    return [num[r] / den[r] for r in sorted(set(num) & set(den), key=str) if den[r] > 0]


def ratios_of_ratios(cells: List[Dict[str, Any]], spec: Dict[str, Any]) -> List[float]:
    def speedups(task):
        s = _by_repeat(cells, {**spec["fixed"], **spec["slow"], "task": task}, spec["metric"])
        f = _by_repeat(cells, {**spec["fixed"], **spec["fast"], "task": task}, spec["metric"])
        return {r: s[r] / f[r] for r in set(s) & set(f) if f[r] > 0}
    lo, sh = speedups(spec["long_task"]), speedups(spec["short_task"])
    return [lo[r] / sh[r] for r in sorted(set(lo) & set(sh), key=str) if sh[r] > 0]


def _repl_values(repl: List[Dict[str, Any]], mode: str, builds: List[Tuple[str, int]],
                 name: str) -> Dict[Tuple[str, int, int, str], float]:
    recs = [r for r in repl if r.get("mode") == mode and (r["model"], r["gpus"]) in builds]
    with_repeats(recs, ["model", "gpus"])
    out = {}
    for r in recs:
        v = r.get(name)
        if isinstance(v, (int, float)) and v > 0 and r.get("complete") is not False:
            out[(r["model"], r["gpus"], r["repeat"], r.get("shape"))] = float(v)
    return out


def r2_sync(repl: List[Dict[str, Any]], spec: Dict[str, Any]) -> Tuple[List[float], str]:
    b16, b4 = (spec["model16"], spec["gpus16"]), (spec["model4"], spec["gpus4"])
    v = _repl_values(repl, "sync", [b16, b4], spec["metric"])
    reps = sorted({k[2] for k in v})
    shapes = sorted({k[3] for k in v})

    def per_shape(shape: str) -> List[float]:
        return [v[b16 + (r, shape)] / v[b4 + (r, shape)] for r in reps
                if b16 + (r, shape) in v and b4 + (r, shape) in v]

    ratios = per_shape(spec["shape"])
    if not ratios:
        return ratios, ""
    med = statistics.median(ratios)
    gpu_s = [x * spec["gpus16"] / spec["gpus4"] for x in ratios]
    direction = "4-bit faster" if med > 1 else ("16-bit faster" if med < 1 else "equal")
    parts = [f"direction={direction}", f"gpu_seconds_ratio_median={statistics.median(gpu_s):.4g}"]
    refs = spec.get("references", {})
    if refs:
        near = min(refs, key=lambda k: abs(med - refs[k]))
        parts.append(f"closer_to={near} ({refs[near]}x)")
    others = [f"{sh}={statistics.median(per_shape(sh)):.4g}" for sh in shapes
              if sh != spec["shape"] and per_shape(sh)]
    if others:
        parts.append("other_shapes: " + ", ".join(others))
    return ratios, "; ".join(parts)


def r2_peak(repl: List[Dict[str, Any]], spec: Dict[str, Any]) -> Tuple[List[float], str]:
    b16, b4 = (spec["model16"], spec["gpus"]), (spec["model4"], spec["gpus"])
    v = _repl_values(repl, "peak", [b16, b4], spec["metric"])
    out: List[float] = []
    by_shape: Dict[str, List[float]] = defaultdict(list)
    for r in sorted({k[2] for k in v}):
        q = {sh: v[b4 + (r, sh)] / v[b16 + (r, sh)] for sh in spec["shapes"]
             if b16 + (r, sh) in v and b4 + (r, sh) in v}
        if len(q) == len(spec["shapes"]):
            out.append(statistics.mean(q.values()))
            for sh, x in q.items():
                by_shape[sh].append(x)
    extra = ", ".join(f"{sh}={statistics.median(by_shape[sh]):.4g}" for sh in spec["shapes"] if by_shape[sh])
    return out, ("per_shape: " + extra) if extra else ""


def band_verdict(lo: Optional[float], hi: Optional[float], ref: float, band: float) -> Optional[str]:
    if lo is None or hi is None:
        return None
    low, high = ref * (1 - band), ref * (1 + band)
    if lo >= low and hi <= high:
        return "matches reference"
    if hi < low or lo > high:
        return "differs from reference"
    return "inconclusive"


def power_groups(cells: List[Dict[str, Any]], spec: Dict[str, Any], seed: int = SEED):
    sel = [c for c in cells if _match(c, spec["fixed"]) and metric(c, spec["metric"]) is not None
           and isinstance(c.get(CAPPED_KEY), (int, float))]
    keys = spec.get("normalise_by") or []
    norm: Dict[Any, float] = {}
    if keys:
        by: Dict[Any, List[float]] = defaultdict(list)
        for c in sel:
            by[tuple(c.get(k) for k in keys)].append(metric(c, spec["metric"]))
        norm = {k: statistics.median(v) for k, v in by.items()}

    def val(c: Dict[str, Any]) -> float:
        v = metric(c, spec["metric"])
        return v / norm[tuple(c.get(k) for k in keys)] if keys else v

    capped = [val(c) for c in sel if c[CAPPED_KEY] >= spec["capped_min"]]
    free = [val(c) for c in sel if c[CAPPED_KEY] < spec["uncapped_max"]]
    if len(capped) < 2 or len(free) < 2:
        return dict(n_pairs=min(len(capped), len(free)), decision="no data" if not capped or not free
                    else "inconclusive (n < 2)")
    rng = random.Random(seed)
    med = statistics.median(capped) / statistics.median(free)
    boots = sorted(statistics.median(rng.choices(capped, k=len(capped))) /
                   statistics.median(rng.choices(free, k=len(free))) for _ in range(ac.BOOTSTRAP_N))
    lo, hi = boots[int(0.025 * ac.BOOTSTRAP_N)], boots[int(0.975 * ac.BOOTSTRAP_N) - 1]
    return dict(n_pairs=min(len(capped), len(free)), ratio_median=med, ci_low=lo, ci_high=hi,
                decision=_verdict(med, lo, hi), p_boot=_p(boots))


def _verdict(med: float, lo: float, hi: float) -> str:
    if (lo > 1.0 or hi < 1.0) and abs(med - 1.0) >= ac.EFFECT_MIN:
        return "effect"
    if lo >= 1.0 - ac.NO_EFFECT_BAND and hi <= 1.0 + ac.NO_EFFECT_BAND:
        return "no effect"
    return "inconclusive"


def _p(boots: List[float]) -> float:
    below = sum(1 for b in boots if b <= 1.0) / len(boots)
    return min(1.0, 2 * min(below, 1 - below))


def boot_p(ratios: List[float], seed: int) -> Optional[float]:
    if len(ratios) < 2:
        return None
    rng = random.Random(seed + 1)
    return _p([statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(ac.BOOTSTRAP_N)])


def holm(ps: Dict[str, Optional[float]], alpha: float = 0.05) -> Dict[str, Tuple[Optional[float], Optional[bool]]]:
    items = sorted(((k, p) for k, p in ps.items() if p is not None), key=lambda x: x[1])
    m, out, running, stop = len(items), {}, 0.0, False
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        reject = (not stop) and adj <= alpha
        stop = stop or not reject
        out[k] = (adj, reject)
    for k, p in ps.items():
        out.setdefault(k, (None, None))
    return out


def analyze(cells: List[Dict[str, Any]], repl: List[Dict[str, Any]], spec: List[Dict[str, Any]],
            seed: int = SEED) -> List[Dict[str, Any]]:
    rows = []
    for s in spec:
        row: Dict[str, Any] = dict(id=s["id"], claim=s["claim"], primary=s["primary"], kind=s["kind"], expect=s["expect"],
                                   extra="")
        if s["kind"] == "power_groups":
            row.update(power_groups(cells, s, seed))
        else:
            if s["kind"] == "ratio":
                ratios = ratios_simple(cells, s)
            elif s["kind"] == "ratio_of_ratios":
                ratios = ratios_of_ratios(cells, s)
            elif s["kind"] == "gain_ratio":
                ratios = gain_ratios(cells, s)
            elif s["kind"] == "r2_sync_ratio":
                ratios, row["extra"] = r2_sync(repl, s)
            elif s["kind"] == "r2_peak_band":
                ratios, row["extra"] = r2_peak(repl, s)
            else:
                raise ValueError(f"unknown kind {s['kind']!r}")
            med, lo, hi, dec = ac.decide(ratios, random.Random(seed))
            p = boot_p(ratios, seed)
            if s["kind"] == "r2_peak_band":
                dec, p = band_verdict(lo, hi, s["reference"], s["band"]) or dec, None
            row.update(n_pairs=len(ratios), ratio_median=med, ci_low=lo, ci_high=hi, decision=dec, p_boot=p)
        rows.append(row)
    families: Dict[str, Dict[str, Optional[float]]] = {}
    for s, r in zip(spec, rows):
        if not r["primary"]:
            families.setdefault(s.get("holm_family", "main"), {})[r["id"]] = r.get("p_boot")
    for ps in families.values():
        adj = holm(ps)
        for r in rows:
            if r["id"] in ps:
                r["p_holm"], r["holm_reject"] = adj.get(r["id"], (None, None))
    return rows


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return "" if v is None else str(v)


MAIN_REPEATS = 3


def main_repeats(cells: List[Dict[str, Any]], repl: List[Dict[str, Any]],
                   max_repeat: int = MAIN_REPEATS) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    return ([c for c in cells if int(c.get("repeat") or 0) <= max_repeat],
            [r for r in repl if int(r.get("repeat_fixed", 0)) <= max_repeat])


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", help="campaign results directory (chunk__*/cells/*.json)")
    ap.add_argument("--replication", help="results/h1_replication (r2-sync__*/ and r2-peak__*/ job folders)")
    ap.add_argument("--spec", default=SPEC)
    ap.add_argument("--out")
    ap.add_argument("--all-repeats", action="store_true",
                    help="use every repeat (default: repeats 1-3)")
    a = ap.parse_args(argv)
    excluded = load_exclusions(a.spec)
    for job, why in sorted(excluded.items()):
        print(f"# replication job {job} excluded: {why}", file=sys.stderr)
    cells = load_cells(a.cells)
    repl = load_replication(a.replication, excluded, load_repeat_map(a.spec))
    if a.all_repeats:
        print("# all repeats", file=sys.stderr)
    else:
        cells, repl = main_repeats(cells, repl)
    rows = analyze(cells, repl, load_spec(a.spec))
    print("\t".join(FIELDS[:-1]))
    for r in rows:
        print("\t".join(_fmt(r.get(f)) for f in FIELDS[:-1]))
    if a.out:
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
