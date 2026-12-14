#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import anon_score as an
import mt_score as mt
import stats

REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))

VARIANTS = ["bielik-11b-v3", "bielik-11b-v3-awq", "qwen3.5-9b", "qwen3.5-9b-awq-cyankiwi", "qwen3.5-27b",
            "qwen3.5-27b-gptq", "llama-3.1-70b", "llama-3.1-70b-awq"]
PRIMARY = ("bielik-11b-v3", "bielik-11b-v3-awq")
SECONDARY = {"qwen3.5-9b": ("qwen3.5-9b", "qwen3.5-9b-awq-cyankiwi"),
             "qwen3.5-27b": ("qwen3.5-27b", "qwen3.5-27b-gptq"),
             "llama-3.1-70b": ("llama-3.1-70b", "llama-3.1-70b-awq")}
CONTRASTS = {"llama70b_vs_bielik_awq": ("llama-3.1-70b", "bielik-11b-v3-awq"),
             "qwen9b_vs_qwen27b_gptq": ("qwen3.5-9b", "qwen3.5-27b-gptq")}
TASKS = ("T1", "T2")
PRIMARY_LEVEL = stats.LEVEL
SECONDARY_LEVEL = stats.bonferroni_level(len(SECONDARY))
DESCRIPTIVE_LEVEL = 0.95
QUALITY_LEVEL = 0.95

Rows = List[Dict[str, Any]]


def t1_compare(first: Rows, second: Rows, level: float, resamples: int, seed: int) -> Dict[str, Any]:
    res = mt.compare(first, second, resamples=resamples, seed=seed, level=level)
    comet = res.get("deltas", {}).get("comet", {})
    res["p"] = {k: comet.get(k) for k in ("p_equivalent", "p_below_zero")}
    return res


def t2_compare(first: Rows, second: Rows, level: float, resamples: int, seed: int) -> Dict[str, Any]:
    res = an.compare(first, second, resamples=resamples, seed=seed, level=level)
    prim = res["primary_phi_recall_relaxed_points"]
    res["verdict"] = prim["verdict"]
    res["p"] = {"p_noninferior": prim["p_noninferior"]}
    return res


def t1_quality(rows: Rows, level: float, resamples: int, seed: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {"documents": len(rows), "misaligned": sum(1 for r in rows if not r.get("aligned"))}
    out["resegmented_share"] = round(out["misaligned"] / len(rows), 4) if rows else None
    for m in ("comet", "metricx", "metricx-qe", "chrf"):
        xs = [r[m] for r in rows if r.get(m) is not None]
        if xs:
            out[m] = stats.mean_interval(xs, resamples=resamples, seed=seed, level=level)
    return out


def t2_quality(rows: Rows, level: float, resamples: int, seed: int) -> Dict[str, Any]:
    return {"letters": len(rows),
            "phi_recall_relaxed": stats.ratio_interval([r["phi_hit_relaxed"] for r in rows],
                                                       [r["phi_gold"] for r in rows], resamples=resamples, seed=seed,
                                                       scale=100.0, level=level)}


HANDLERS: Dict[str, Dict[str, Callable]] = {
    "T1": {"compare": t1_compare, "quality": t1_quality},
    "T2": {"compare": t2_compare, "quality": t2_quality},
}
VERDICT_KEYS = ("verdict", "metricx_entirely_loss_side", "p", "margin_points", "margin", "p_noninferior",
                "p_equivalent", "p_below_zero")


def descriptive(res: Any) -> Any:
    if isinstance(res, dict):
        return {k: descriptive(v) for k, v in res.items()
                if k not in VERDICT_KEYS and not (k == "comet" and isinstance(v, str))}
    return res


def analyse(scores: Dict[str, Dict[str, Rows]], resamples: int = stats.RESAMPLES,
            seed: int = stats.SEED) -> Dict[str, Any]:
    report: Dict[str, Any] = {"resamples": resamples, "seed": seed,
                              "levels": {"primary": PRIMARY_LEVEL, "secondary": SECONDARY_LEVEL,
                                         "descriptive": DESCRIPTIVE_LEVEL, "quality": QUALITY_LEVEL},
                              "margins": {"T1_comet_points": stats.COMET_MARGIN_POINTS,
                                          "T2_phi_recall_points": stats.ANON_MARGIN_POINTS},
                              "tasks": {}}
    for task in TASKS:
        have = scores.get(task, {})
        h = HANDLERS[task]
        t: Dict[str, Any] = {}

        def pair(first: str, second: str, level: float) -> Dict[str, Any]:
            missing = [v for v in (first, second) if v not in have]
            if missing:
                return {"first": first, "second": second, "missing": missing}
            return dict(h["compare"](have[first], have[second], level, resamples, seed), first=first, second=second)

        t["primary"] = pair(*PRIMARY, PRIMARY_LEVEL)
        sec = {fam: pair(*vs, SECONDARY_LEVEL) for fam, vs in SECONDARY.items()}
        p_keys = sorted({k for r in sec.values() for k in r.get("p", {})})
        for k in p_keys:
            adj = stats.holm([sec[f].get("p", {}).get(k) for f in SECONDARY], n=len(SECONDARY))
            for f, p in zip(SECONDARY, adj):
                if "p" in sec[f]:
                    sec[f].setdefault("p_holm", {})[k] = p
        t["secondary"] = sec
        t["contrasts"] = {name: descriptive(pair(*vs, DESCRIPTIVE_LEVEL)) for name, vs in CONTRASTS.items()}
        t["quality"] = {v: h["quality"](have[v], QUALITY_LEVEL, resamples, seed) if v in have else {"missing": True}
                        for v in VARIANTS}
        report["tasks"][task] = t
    return report


def quality_rows(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for task, t in report["tasks"].items():
        for v, q in t["quality"].items():
            for metric, r in q.items():
                if isinstance(r, dict) and "estimate" in r:
                    out.append({"task": task, "variant": v, "metric": metric, "estimate": round(r["estimate"], 4),
                                "ci_low": round(r["ci_low"], 4), "ci_high": round(r["ci_high"], 4),
                                "level": r["level"], "units": r["units"]})
    return out


def read_jsonl(path: str) -> Rows:
    with open(os.path.expanduser(path), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


AVG_BOOL_ALL = ("aligned",)
AVG_BOOL_ANY = ("resegmented", "empty")


def average_runs(runs: List[Rows], key: str, where: str = "") -> Rows:
    if not runs:
        raise ValueError(f"{where}: no runs")
    maps = [{r[key]: r for r in rows} for rows in runs]
    ids = list(maps[0])
    for i, m in enumerate(maps[1:], 2):
        if set(m) != set(ids):
            raise ValueError(f"{where}: run {i} covers different units ({len(set(m) ^ set(ids))} differ)")
    out: Rows = []
    for u in ids:
        rs = [m[u] for m in maps]
        row: Dict[str, Any] = {}
        for k, v0 in rs[0].items():
            vals = [r.get(k) for r in rs]
            if k in AVG_BOOL_ALL:
                row[k] = all(bool(v) for v in vals)
            elif k in AVG_BOOL_ANY:
                row[k] = any(bool(v) for v in vals)
            elif k == "truncated":
                row[k] = sum(bool(v) for v in vals) / len(vals)
            elif isinstance(v0, bool) or isinstance(v0, (list, dict)):
                row[k] = v0
            elif isinstance(v0, (int, float)) or v0 is None and any(isinstance(v, (int, float)) for v in vals):
                xs = [float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
                row[k] = sum(xs) / len(xs) if xs else None
            else:
                if any(v != v0 for v in vals):
                    raise ValueError(f"{where}: {u}: field {k} differs between runs")
                row[k] = v0
        row["runs"] = len(rs)
        out.append(row)
    return out


def load_manifest(path: str) -> Tuple[Dict[str, Dict[str, Rows]], Dict[str, Dict[str, Dict[str, str]]]]:
    base = os.path.dirname(os.path.abspath(path))
    with open(path, encoding="utf-8") as f:
        man = json.load(f)
    unknown = [t for t in man if t not in TASKS]
    if unknown:
        raise SystemExit(f"unknown tasks in the manifest: {unknown}; known: {list(TASKS)}")
    scores: Dict[str, Dict[str, Rows]] = {}
    inputs: Dict[str, Dict[str, Dict[str, str]]] = {}
    for task, variants in man.items():
        bad = [v for v in variants if v not in VARIANTS]
        if bad:
            raise SystemExit(f"{task}: unknown variants {bad}; known: {VARIANTS}")
        for v, p in variants.items():
            paths = p if isinstance(p, list) else [p]
            fulls = [q if os.path.isabs(q) else os.path.join(base, q) for q in paths]
            runs = [read_jsonl(f) for f in fulls]
            if len(runs) == 1:
                rows = runs[0]
            else:
                rows = average_runs(runs, "doc" if task == "T1" else "id", f"{task}/{v}")
            scores.setdefault(task, {})[v] = rows
            inputs.setdefault(task, {})[v] = ({"path": fulls[0], "sha256": _sha256(fulls[0])} if len(fulls) == 1 else
                                              {"runs": [{"path": f, "sha256": _sha256(f)} for f in fulls]})
    return scores, inputs


def _brief(report: Dict[str, Any]) -> str:
    lines = []
    for task, t in report["tasks"].items():
        for label, r in [("primary", t["primary"])] + [(f"secondary {f}", r) for f, r in t["secondary"].items()]:
            if "missing" in r:
                lines.append(f"{task} {label}: missing {r['missing']}")
            else:
                holm = {k: (None if p is None else round(p, 4)) for k, p in r.get("p_holm", {}).items()}
                lines.append(f"{task} {label}: {r.get('verdict')}" + (f" (Holm-adjusted {holm})" if holm else ""))
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="JSON: task -> variant -> per-unit score file")
    ap.add_argument("--out", required=True, help="the report (JSON)")
    ap.add_argument("--table-out", help="the quality table as CSV")
    ap.add_argument("--resamples", type=int, default=stats.RESAMPLES)
    ap.add_argument("--seed", type=int, default=stats.SEED)
    a = ap.parse_args(argv)
    out = os.path.abspath(os.path.expanduser(a.out))
    table_out = os.path.abspath(os.path.expanduser(a.table_out)) if a.table_out else None
    scores, inputs = load_manifest(a.manifest)
    report = analyse(scores, resamples=a.resamples, seed=a.seed)
    report["inputs"] = inputs
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
        f.write("\n")
    if table_out:
        rows = quality_rows(report)
        os.makedirs(os.path.dirname(table_out) or ".", exist_ok=True)
        with open(table_out, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["task", "variant", "metric", "estimate", "ci_low", "ci_high", "level",
                                              "units"])
            w.writeheader()
            w.writerows(rows)
    print(_brief(report))
    print(f"-> {out}" + (f", {table_out}" if table_out else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
