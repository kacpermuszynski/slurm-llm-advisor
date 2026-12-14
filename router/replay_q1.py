#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import os
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from router import advisor
from router import replay as rp
from router import sacct_trace as st

TASKS = ("T1", "T2")
PREDICTION_TASKS = ("T1",)
GAIN = 0.05
BIG_N = 10000
BP, BR, P4, ORACLE = "Q1_best_performance", "Q1_best_result", "Q1_P4_best_fitting", "Q1_oracle_within_delta"
PRIMARY = "quality_not_met_cannot_win"
SCORINGS = (PRIMARY, "raw", "p4_within_delta_moments_only")
Option = Tuple[str, str]


def load_variant_profiles(path: str) -> Dict[str, Dict[str, rp.Profile]]:
    out: Dict[str, Dict[str, rp.Profile]] = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("tp") != "1" or r.get("fits") != "yes":
                continue
            tok, start = advisor._num(r.get(rp.CONCURRENCY_COL)), advisor._num(r.get("startup_cold_s"))
            if tok is not None and tok > 0 and start is not None:
                out[r["model"]][r["target"]] = rp.Profile(r["target"], tok, start)
    return dict(out)


@dataclass
class TaskSpec:
    task: str
    metric: str
    delta: float
    delta_source: str
    reference: Optional[str]
    reference_estimate: Optional[float]
    quality: Dict[str, float]

    def within(self, variant: str) -> bool:
        return (self.reference_estimate is not None and variant in self.quality
                and advisor.within(self.metric, self.quality[variant], self.reference_estimate, self.delta))

    def threshold(self) -> Optional[float]:
        if self.reference_estimate is None:
            return None
        hi = advisor.HIGHER_IS_BETTER[self.metric]
        return self.reference_estimate - self.delta if hi else self.reference_estimate + self.delta


def task_spec(task: str, quality: Dict[Tuple[str, str, str], advisor.Quality], h2_analysis: Optional[str],
              delta: Optional[float] = None) -> TaskSpec:
    metric = advisor.TASKS[task]["primary"]
    src = "given"
    if delta is None:
        delta, src = advisor.h2_margin(task, h2_analysis)
    ref = advisor.reference(task, metric, quality)
    q = {v: qq.estimate for (t, v, m), qq in quality.items() if t == task and m == metric}
    return TaskSpec(task, metric, float(delta), src, ref[0] if ref else None, ref[1].estimate if ref else None, q)


def best_variant(spec: TaskSpec, variants) -> Optional[str]:
    best = None
    for v in sorted(variants):
        if best is None or advisor.better(spec.metric, spec.quality[v], spec.quality[best]):
            best = v
    return best


@dataclass
class ScenarioOptions:
    options: List[Option]
    within: List[Option]
    p4_variant: Dict[str, Optional[str]]
    p4_within: Dict[str, bool]
    best_result_variant: Optional[str]


def scenario_options(spec: TaskSpec, profiles: Dict[str, Dict[str, rp.Profile]],
                     types: Dict[str, str]) -> ScenarioOptions:
    opts = [(v, p) for v in sorted(spec.quality) for p in rp.PARTITIONS if types[p] in profiles.get(v, {})]
    p4v = {p: best_variant(spec, [v for v, q in opts if q == p]) for p in rp.PARTITIONS}
    return ScenarioOptions(opts, [o for o in opts if spec.within(o[0])], p4v,
                           {p: (v is not None and spec.within(v)) for p, v in p4v.items()},
                           best_variant(spec, {v for v, _ in opts}))


def not_options(spec: TaskSpec, profiles: Dict[str, Dict[str, rp.Profile]], table: str) -> List[Dict[str, Any]]:
    targets = sorted({t for ty in rp.SCENARIOS.values() for t in ty.values()})
    out = []
    for v in sorted(spec.quality):
        have = [t for t in targets if t in profiles.get(v, {})]
        if not have:
            out.append({"variant": v, "within_delta": spec.within(v), "missing_targets": targets,
                        "reason": f"no one-GPU profile (tp 1, fits yes, {rp.CONCURRENCY_COL}, cold start-up) on any "
                                  f"gpu-s/gpu-m GPU of the replay's scenarios in {table}: not an option"})
        elif len(have) < len(targets):
            miss = [t for t in targets if t not in have]
            out.append({"variant": v, "within_delta": spec.within(v), "missing_targets": miss,
                        "reason": f"no one-GPU profile on {', '.join(miss)} in {table}: no option there"})
    for v in sorted(set(profiles) - set(spec.quality)):
        out.append({"variant": v, "within_delta": None, "missing_targets": [],
                    "reason": f"no measured {spec.metric} for {spec.task} in H2's quality table: not an option"})
    return out


def h86_options(spec: TaskSpec, path: str, n_grid: Sequence[int]) -> Dict[str, Any]:
    rows, _ = advisor.load_request_table(path)
    rows = [r for r in advisor.rows_for_task(rows, spec.task)
            if r.target.startswith("h86") and r.gpus == 1 and r.variant in spec.quality]
    variants = []
    for r in sorted(rows, key=lambda r: r.variant):
        prof = rp.Profile(r.target, r.tok_s, r.startup_s)
        variants.append({"variant": r.variant, "target": r.target, "task_row": r.task, "within_delta": spec.within(r.variant),
                         "tok_s": r.tok_s, "startup_s": r.startup_s,
                         "run_s": {str(n): round(sum(rp.run_s(prof, c) for c in rp.chunks(prof, n)), 1) for n in n_grid},
                         "chunks": {str(n): rp.chunks(prof, n) for n in n_grid}})
    inside = [v for v in variants if v["within_delta"]]
    best = {str(n): (min(inside, key=lambda v: (v["run_s"][str(n)], v["variant"]))["variant"] if inside else None)
            for n in n_grid}
    placed = {v["variant"] for v in variants}
    return {"table": path, "output_tokens": rp.OUTPUT_TOKENS, "variants": variants,
            "best_performance_by_n": best,
            "within_delta_without_h86_row": sorted(v for v in spec.quality if spec.within(v) and v not in placed),
            "wait": "not estimated (gpu-l is outside P5's fit)"}


def _stats(vals: Sequence[float]) -> Dict[str, float]:
    return {"mean_tts_s": round(statistics.mean(vals), 1), "median_tts_s": round(rp.pct(vals, 0.5), 1),
            "p90_tts_s": round(rp.pct(vals, 0.9), 1)}


def paired_row(rows: Sequence[Dict[str, Any]], pol_key: str, base_key: str, resamples: int) -> Dict[str, Any]:
    by_week, base_by_week = defaultdict(list), defaultdict(list)
    for r in rows:
        by_week[r["week"]].append(r[pol_key] - r[base_key])
        base_by_week[r["week"]].append(r[base_key])
    diffs = [r[pol_key] - r[base_key] for r in rows]
    lo, hi = rp.block_bootstrap_ci(by_week, resamples)
    rlo, rhi = rp.block_bootstrap_ci(by_week, resamples, denom_by_week=base_by_week)
    base_mean = statistics.mean(r[base_key] for r in rows)
    return {"moments": len(rows), "mean_diff_s": round(statistics.mean(diffs), 1),
            "ci_low_s": round(lo, 1), "ci_high_s": round(hi, 1),
            "rel_diff": round(statistics.mean(diffs) / base_mean, 4) if base_mean else "",
            "rel_ci_low": round(rlo, 4), "rel_ci_high": round(rhi, 4)}


def evaluate(su: rp.Setup, profiles: Dict[str, Dict[str, rp.Profile]], specs: Dict[str, TaskSpec],
             n_grid: Sequence[int] = rp.N_GRID, resamples: int = rp.BOOT_RESAMPLES, protocol: str = "v2",
             p4_tie_to: str = "gpu-m") -> Dict[str, Any]:
    if p4_tie_to not in rp.PARTITIONS:
        raise ValueError(f"p4_tie_to must be one of {rp.PARTITIONS}")
    order = (p4_tie_to,) + tuple(p for p in rp.PARTITIONS if p != p4_tie_to)
    decisions, summary, paired, drops, scen_meta = [], [], [], [], defaultdict(dict)
    for scen, types in rp.SCENARIOS.items():
        sopts = {t: scenario_options(spec, profiles, types) for t, spec in specs.items()}
        for t, so in sopts.items():
            scen_meta[t][scen] = {
                "gpus": dict(types), "options": [f"{v}@{p}" for v, p in so.options],
                "within_delta_options": [f"{v}@{p}" for v, p in so.within],
                "p4_best_fitting": {p: {"variant": so.p4_variant[p], "within_delta": so.p4_within[p]}
                                    for p in rp.PARTITIONS},
                "best_result_variant": so.best_result_variant,
                "no_option_within_delta": not so.within}
        for n in n_grid:
            rows_by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            dropped: Dict[str, int] = defaultdict(int)
            for a in su.arrivals:
                t = a.eligible
                tts_cache: Dict[Option, Any] = {}
                est_cache: Dict[Option, float] = {}

                def tts_of(o: Option):
                    if o not in tts_cache:
                        tts_cache[o] = rp.job_tts(su.matcher, profiles[o[0]][types[o[1]]], o[1], n, t, a, protocol,
                                                  su.index, su.fallback)
                    return tts_cache[o]

                def est_of(o: Option) -> float:
                    if o not in est_cache:
                        est_cache[o] = rp.p5_est_tts(su.index, su.medians, protocol, o[1],
                                                     profiles[o[0]][types[o[1]]], n, t)
                    return est_cache[o]

                week = rp.test_week(a, su.split)
                for task, so in sopts.items():
                    if any(so.p4_variant[p] is None for p in rp.PARTITIONS):
                        continue
                    br_opts = [o for o in so.options if o[0] == so.best_result_variant]
                    needed = set(so.within) | {(so.p4_variant[p], p) for p in rp.PARTITIONS} | set(br_opts)
                    res = {o: tts_of(o) for o in needed}
                    if any(v is None for v in res.values()):
                        dropped[task] += 1
                        continue
                    p4_waits = {p: res[(so.p4_variant[p], p)][2] for p in rp.PARTITIONS}
                    p4_part = min(rp.PARTITIONS, key=lambda p: (p4_waits[p], order.index(p)))
                    p4_opt = (so.p4_variant[p4_part], p4_part)
                    br_o = min(br_opts, key=lambda o: (est_of(o), rp.PARTITIONS.index(o[1])))
                    row = {"task": task, "scenario": scen, "n": n, "unit": a.unit_id, "week": week,
                           P4: res[p4_opt][0], P4 + "_option": f"{p4_opt[0]}@{p4_opt[1]}",
                           P4 + "_within_delta": so.p4_within[p4_part],
                           BR: res[br_o][0], BR + "_option": f"{br_o[0]}@{br_o[1]}"}
                    if so.within:
                        bp_o = min(so.within, key=lambda o: (est_of(o), rp.PARTITIONS.index(o[1]), o[0]))
                        or_o = min(so.within, key=lambda o: (res[o][0], rp.PARTITIONS.index(o[1]), o[0]))
                        bp = res[bp_o][0]
                        row.update({BP: bp, BP + "_option": f"{bp_o[0]}@{bp_o[1]}",
                                    BP + "_est_tts_s": round(est_of(bp_o), 1),
                                    ORACLE: res[or_o][0], ORACLE + "_option": f"{or_o[0]}@{or_o[1]}",
                                    P4 + "_scored": res[p4_opt][0] if so.p4_within[p4_part] else max(res[p4_opt][0], bp)})
                    rows_by_task[task].append(row)
            for task in sopts:
                rows = rows_by_task.get(task, [])
                drops.append({"task": task, "scenario": scen, "n": n, "arrivals": len(su.arrivals),
                              "dropped_no_match": dropped.get(task, 0), "kept": len(rows)})
                decisions += [{k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]
                if not rows:
                    continue
                share = sum(1 for r in rows if r[P4 + "_within_delta"]) / len(rows)
                has_bp = BP in rows[0]
                oracle_mean = statistics.mean(r[ORACLE] for r in rows) if has_bp else None
                br_ok = specs[task].within(sopts[task].best_result_variant)
                for pol in ((BP, BR, P4, P4 + "_scored", ORACLE) if has_bp else (BR, P4)):
                    vals = [r[pol] for r in rows]
                    summary.append({"task": task, "scenario": scen, "n": n, "policy": pol, "arrivals": len(rows),
                                    **_stats(vals),
                                    "rel_mean_regret_vs_oracle_within_delta":
                                        round(statistics.mean(vals) / oracle_mean - 1, 4) if oracle_mean else "",
                                    "share_within_delta": round(share, 4) if pol.startswith(P4) else
                                        (1.0 if pol in (BP, ORACLE) else (1.0 if br_ok else 0.0))})
                if not has_bp:
                    continue
                for scoring in SCORINGS:
                    if scoring == PRIMARY:
                        sub, base = rows, P4 + "_scored"
                    elif scoring == "raw":
                        sub, base = rows, P4
                    else:
                        sub, base = [r for r in rows if r[P4 + "_within_delta"]], P4
                    if not sub:
                        continue
                    paired.append({"task": task, "scenario": scen, "n": n, "policy": BP, "vs": P4, "scoring": scoring,
                                   "share_p4_within_delta": round(share, 4), **paired_row(sub, BP, base, resamples)})
    return {"summary": summary, "paired": paired, "decisions": decisions, "drops": drops, "scenarios": scen_meta}


def verdicts(result: Dict[str, Any], specs: Dict[str, TaskSpec], n_grid: Sequence[int]) -> List[Dict[str, str]]:
    pair = {(r["task"], r["scenario"], r["n"]): r for r in result["paired"] if r["scoring"] == PRIMARY}
    big = [n for n in n_grid if n >= BIG_N]
    out = []
    for task in specs:
        for scen in rp.SCENARIOS:
            sm = result["scenarios"][task][scen]
            if task not in PREDICTION_TASKS:
                note = ("no option within delta on one gpu-s/gpu-m GPU" if sm["no_option_within_delta"]
                        else f"within-delta options: {', '.join(sm['within_delta_options'])}")
                out.append({"task": task, "scenario": scen, "claim": "Q1", "prediction_holds": "descriptive",
                            "status": f"descriptive (no prediction): {note}"})
                continue
            if sm["no_option_within_delta"]:
                out.append({"task": task, "scenario": scen, "claim": "Q1", "prediction_holds": "no",
                            "status": "prediction holds = no (no option within delta on one gpu-s/gpu-m GPU)"})
                continue
            missing = [n for n in big if (task, scen, n) not in pair]
            ok = not missing and all(pair[(task, scen, n)]["rel_diff"] != "" and pair[(task, scen, n)]["rel_diff"] <= -GAIN
                                     and pair[(task, scen, n)]["ci_high_s"] < 0 for n in big)
            out.append({"task": task, "scenario": scen, "claim": "Q1", "prediction_holds": "yes" if ok else "no",
                        "status": f"prediction holds = {'yes' if ok else 'no'}"
                                  + (f" (no kept arrival at N = {', '.join(map(str, missing))})" if missing else "")})
    return out


def run(records: List[st.JobRecord], request_table: str, quality_t1t2: Optional[str],
        h2_analysis: Optional[str], delta_s: float = rp.DELTA_S, test_weeks: int = st.TEST_WEEKS,
        n_grid: Sequence[int] = rp.N_GRID, resamples: int = rp.BOOT_RESAMPLES, protocol: str = "v2",
        p4_tie_to: str = "gpu-m", cancelled_as_lower_bounds: bool = False, every_task: bool = False,
        h86_table: Optional[str] = None, tasks: Sequence[str] = TASKS) -> Dict[str, Any]:
    profiles = load_variant_profiles(request_table)
    quality: Dict[Tuple[str, str, str], advisor.Quality] = {}
    sources = []
    if quality_t1t2 and os.path.isfile(quality_t1t2):
        quality.update(advisor.load_quality(quality_t1t2))
        sources.append(quality_t1t2)
    specs = {t: task_spec(t, quality, h2_analysis) for t in tasks if any(k[0] == t for k in quality)}
    su = rp.prepare(records, delta_s, test_weeks, protocol, cancelled_as_lower_bounds, every_task)
    res = evaluate(su, profiles, specs, n_grid, resamples, protocol, p4_tie_to)
    h86_path = h86_table or request_table
    task_meta = {}
    for t, spec in specs.items():
        task_meta[t] = {
            "metric": spec.metric, "delta": spec.delta, "delta_source": spec.delta_source,
            "reference_variant": spec.reference, "reference_estimate": spec.reference_estimate,
            "within_delta_threshold": spec.threshold(),
            "within_delta_variants": sorted(v for v in spec.quality if spec.within(v)),
            "quality_point_estimates": dict(sorted(spec.quality.items())),
            "carries_prediction": t in PREDICTION_TASKS,
            "not_options": not_options(spec, profiles, request_table),
            "scenarios": res["scenarios"][t],
            "h86": h86_options(spec, h86_path, n_grid)}
    split = su.split
    meta = {"claim": "Q1", "protocol": protocol, "p4_tie_to": p4_tie_to,
            "n_grid": list(n_grid), "output_tokens": rp.OUTPUT_TOKENS, "throughput": rp.CONCURRENCY_COL,
            "request_table": request_table, "quality_tables": sources, "h2_analysis": h2_analysis,
            "delta_s": delta_s, "test_start": split["test_start"].isoformat(), "test_end": split["test_end"].isoformat(),
            "arrivals": len(su.arrivals), "scenarios": rp.SCENARIOS, "resamples": resamples,
            "bootstrap_seed": rp.BOOT_SEED, "tasks": task_meta, "drops": res["drops"],
            "scoring": {PRIMARY: "primary: P4 outside delta scores max(its TTS, best performance's TTS), so it cannot "
                                 "win the moment",
                        "raw": "descriptive: P4's own TTS at every moment, quality ignored",
                        "p4_within_delta_moments_only": "descriptive: only the moments where P4 is within delta"},
            "notes": ["quality: point estimates, as the advisor; " + advisor.WINNERS_CURSE,
                      "quality: " + advisor.GPU_ASSUMPTION,
                      "throughput: H1 profiles (synthetic 512/256 shape, concurrency 32), task-independent",
                      "P4 gets one time limit per partition: a limit that favours P4"]}
    if every_task:
        meta["evaluation_unit"] = "every_task"
    if cancelled_as_lower_bounds:
        meta["sensitivity"] = rp.SENSITIVITY_CANCELLED_LB
        meta["lower_bound_units"] = su.lb_added
    meta["verdicts"] = verdicts(res, specs, n_grid)
    return {"meta": meta, "summary": res["summary"], "paired": res["paired"], "decisions": res["decisions"]}


def write_outputs(result: Dict[str, Any], out_dir: str) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    stem = rp.output_stem(result["meta"]) + "q1_"
    paths = []
    for name in ("summary", "paired", "decisions"):
        rows = result[name]
        p = os.path.join(out_dir, f"{stem}{name}.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            if rows:
                fields = list(dict.fromkeys(k for r in rows for k in r))
                w = csv.DictWriter(f, fieldnames=fields, restval="")
                w.writeheader()
                w.writerows(rows)
        paths.append(p)
    p = os.path.join(out_dir, f"{stem}meta.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(result["meta"], f, indent=2, default=str)
    paths.append(p)
    return paths
