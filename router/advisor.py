#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmarks.h2_quality.v2 import stats as h2stats
from router import breakeven, queue_now, replay

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_REQUEST_TABLE = os.path.join(REPO_ROOT, "data", "h1_v2_request_table.csv")
DEFAULT_QUALITY_TABLE = os.path.join(REPO_ROOT, "data", "h2_t1t2_quality_table.csv")
DEFAULT_CONFIG = os.path.join(REPO_ROOT, queue_now.CONFIG_PATH)
DEFAULT_H2_ANALYSIS = os.path.join(REPO_ROOT, "data", "h2_t1t2_analysis.json")
SMOKE_CONFIG = os.path.join(REPO_ROOT, "benchmarks", "h1_hardware", "smoke_config.json")
LIST_LABELS = {"gpu-m": "geforce_rtx_4090", "gpu-l": "h86-pro6000"}
LIST_EXCLUDE = "h32,h34"
MAX_SHOWN = 4

TASKS = {
    "T1": {"name": "Polish->English translation", "primary": "comet", "margin": h2stats.COMET_MARGIN_POINTS,
           "margin_key": "T1_comet_points"},
    "T2": {"name": "anonymisation of Polish clinical letters", "primary": "phi_recall_relaxed",
           "margin": h2stats.ANON_MARGIN_POINTS, "margin_key": "T2_phi_recall_points"},
}
TASK_ALIASES = {"translation": "T1", "anonymisation": "T2", "anonymization": "T2"}
HIGHER_IS_BETTER = {"comet": True, "chrf": True, "metricx": False, "metricx-qe": False,
                    "phi_recall_relaxed": True}
WINNERS_CURSE = ("'within delta' compares point estimates (interval in brackets); the reference is picked by point "
                 "estimate on the same data, so its lead is overstated (winner's curse); not a paired test")
GPU_ASSUMPTION = ("quality measured on h86 (bfloat16) is assumed to hold on every other GPU, Turing included (float16 "
                  "there; not measured)")
BUSY_CHUNKS = "chunks after the first assume a busy queue"


def h2_margin(task: str, analysis_path: Optional[str]) -> Tuple[float, str]:
    const = float(TASKS[task]["margin"])
    if not analysis_path or not os.path.isfile(analysis_path):
        return const, "benchmarks/h2_quality/v2/stats.py"
    with open(analysis_path, encoding="utf-8") as f:
        margins = json.load(f).get("margins", {})
    if TASKS[task]["margin_key"] not in margins:
        return const, "benchmarks/h2_quality/v2/stats.py"
    m = float(margins[TASKS[task]["margin_key"]])
    if m != const:
        raise SystemExit(f"[!] H2 margin for {task}: {analysis_path} says {m:g}, stats.py says {const:g}; resolve first")
    return m, analysis_path


@dataclass(frozen=True)
class ThroughputRow:
    variant: str
    target: str
    gpus: int
    gres: str
    partition: Optional[str]
    tok_s: float
    startup_s: float
    max_model_len: Optional[int] = None
    min_cpus: Optional[int] = None
    task: Optional[str] = None
    jobs: Tuple[str, ...] = ()


def gres_type(gres: str) -> Optional[str]:
    parts = (gres or "").split(":")
    return parts[1] if len(parts) == 3 and parts[0] == "gpu" else None


def _num(s: Optional[str]) -> Optional[float]:
    try:
        return float(s) if s not in (None, "") else None
    except ValueError:
        return None


V2_COLUMNS = {"model", "target", "gpus", "cores", "task", "fits", "startup_s", "tok_s"}


def _target_specs(path: str = SMOKE_CONFIG) -> Dict[str, Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return json.load(f).get("targets", {})


def load_request_table(path: str) -> Tuple[List[ThroughputRow], List[Dict[str, str]]]:
    with open(path, newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), [])
    if not V2_COLUMNS <= set(header):
        raise SystemExit(f"[!] {path}: not a request table from request_table_v2.py")
    specs = _target_specs()
    rows, skipped = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["fits"] != "yes":
                continue
            gpus = int(float(r["gpus"]))
            tok_s, start = _num(r.get("tok_s")), _num(r.get("startup_s"))
            gtype = gres_type(specs.get(r["target"], {}).get("gres", ""))
            reason = ("no measured tok_s or startup_s" if tok_s is None or start is None or tok_s <= 0 else
                      f"target {r['target']} has no gres in smoke_config.json" if gtype is None else None)
            if reason:
                skipped.append({"variant": r["model"], "target": r["target"], "tp": str(gpus), "reason": reason})
                continue
            mml, cores = _num(r.get("max_model_len")), _num(r.get("cores"))
            rows.append(ThroughputRow(
                variant=r["model"], target=r["target"], gpus=gpus, gres=f"gpu:{gtype}:{gpus}",
                partition=specs[r["target"]].get("partition") or breakeven.partition_of(r["target"]), tok_s=tok_s,
                startup_s=start, max_model_len=int(mml) if mml is not None else None,
                min_cpus=int(cores) if cores is not None else None, task=r["task"] or None,
                jobs=tuple((r.get("jobs") or "").split())))
    return rows, skipped


def measured_output_tokens(path: str, task: str) -> Optional[Tuple[int, str]]:
    vals = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (r.get("task") or "") != task:
                continue
            tok, gen, req = _num(r.get("tok_s")), _num(r.get("generation_s")), _num(r.get("requests"))
            if tok and gen and req:
                vals.append(tok * gen / req)
    if not vals:
        return None
    vals.sort()
    mid = len(vals) // 2
    med = vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2
    return int(round(med)), (f"measured in {os.path.relpath(path, REPO_ROOT) if os.path.isabs(path) else path}: median over "
                             f"{len(vals)} {task} rows of tok_s x generation_s / requests "
                             f"(range {round(vals[0])}-{round(vals[-1])})")


def count_workload(path: str) -> int:
    from benchmarks.h1_hardware import campaign
    return len(campaign.load_workload(path))


def rows_for_task(rows: Sequence[ThroughputRow], task: str) -> List[ThroughputRow]:
    return sorted((r for r in rows if r.task == task), key=lambda r: r.variant)


@dataclass(frozen=True)
class Quality:
    metric: str
    estimate: float
    ci_low: float
    ci_high: float
    level: float
    units: str


def load_quality(path: str) -> Dict[Tuple[str, str, str], Quality]:
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[(r["task"], r["variant"], r["metric"])] = Quality(
                r["metric"], float(r["estimate"]), float(r["ci_low"]), float(r["ci_high"]), float(r["level"]),
                r.get("units", ""))
    return out


def better(metric: str, a: float, b: float) -> bool:
    return a > b if HIGHER_IS_BETTER[metric] else a < b


def within(metric: str, value: float, best: float, delta: float) -> bool:
    return value >= best - delta if HIGHER_IS_BETTER[metric] else value <= best + delta


@dataclass
class Option:
    variant: str
    label: str
    targets: Tuple[str, ...]
    partition: Optional[str]
    gpus: int
    gres: str
    tok_s: float
    startup_s: float
    max_model_len: Optional[int]
    min_cpus: Optional[int]
    nodelist: Optional[str] = None
    rows: Tuple[ThroughputRow, ...] = ()
    estimable: bool = True
    why_not_estimated: str = ""
    chunks: List[int] = field(default_factory=list)
    run_s: float = 0.0
    wait_s: Optional[float] = None
    first_wait_s: Optional[float] = None
    first_class: str = ""
    free_now: Optional[bool] = None
    tts_s: Optional[float] = None
    tts_p10_s: Optional[float] = None
    tts_p90_s: Optional[float] = None
    requested_s: int = 0
    quality: Optional[Quality] = None
    admissible: Optional[bool] = None
    queue_note: str = ""

    @property
    def key(self) -> str:
        return f"{self.variant}@{self.label}"


def _node(target: str) -> str:
    return target.split("-")[0]


def build_options(rows: Sequence[ThroughputRow]) -> Tuple[List[Option], List[str]]:
    opts, notes = [], []
    by_variant: Dict[str, List[ThroughputRow]] = {}
    for r in rows:
        by_variant.setdefault(r.variant, []).append(r)
    for v, rs in sorted(by_variant.items()):
        used = set()
        for gtype, spec in queue_now.GPU_TYPES.items():
            mine = [r for r in rs if r.gpus == 1 and gres_type(r.gres) == gtype and r.target in spec["targets"]]
            if not mine:
                continue
            missing = sorted(set(spec["targets"]) - {r.target for r in mine})
            if missing:
                notes.append(f"{v}: a typed request for {gtype} may land on {', '.join(missing)}, which has no measured "
                             f"row; offered pinned to the measured node instead")
                continue
            used.update(id(r) for r in mine)
            opts.append(Option(
                variant=v, label=gtype, targets=tuple(r.target for r in mine), partition=spec["partition"], gpus=1,
                gres=f"gpu:{gtype}:1", tok_s=min(r.tok_s for r in mine), startup_s=max(r.startup_s for r in mine),
                max_model_len=min((r.max_model_len for r in mine if r.max_model_len), default=None),
                min_cpus=max((r.min_cpus for r in mine if r.min_cpus), default=None), rows=tuple(mine)))
        for r in rs:
            if id(r) in used:
                continue
            if r.gpus > 1:
                why = f"{r.gpus}-GPU job: the P5 fit holds one-GPU submissions only"
            elif r.partition not in queue_now.LIVE_PARTITIONS:
                why = f"{r.partition or 'unknown partition'}: outside the P5 fit"
            else:
                why = "pinned to one node: the P5 fit is per partition and GPU type"
            opts.append(Option(
                variant=v, label=r.target if r.gpus == 1 else f"{r.target} x{r.gpus}", targets=(r.target,),
                partition=r.partition, gpus=r.gpus, gres=r.gres, tok_s=r.tok_s, startup_s=r.startup_s,
                max_model_len=r.max_model_len, min_cpus=r.min_cpus, nodelist=_node(r.target), rows=(r,),
                estimable=False, why_not_estimated=why))
    return opts, notes


def load_fit(config_path: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg["p5_fit"], cfg.get("sources", {})


def busy_waits(fit: Dict[str, Any], partition: str, cls: str) -> List[float]:
    w = fit["busy_waits_s"]
    own = w.get(f"{partition}|{cls}", [])
    if len(own) >= replay.MIN_CLASS_N:
        return list(own)
    return [x for k, v in w.items() if k.startswith(partition + "|") for x in v]


def _p5_wait(fit: Dict[str, Any], opt: Option, free: int, n: int, tok_s_eff: float) -> Tuple[float, str]:
    cfg = {"profiles": {opt.key: {"partition": opt.partition, "tok_s": tok_s_eff, "startup_s": opt.startup_s}},
           "p5_fit": fit}
    est = queue_now.p5_decide(cfg, {opt.key: free}, n)["estimates"][opt.key]
    return float(est["est_wait_s"]), est["class"]


QUEUE_CHECKED_PARTITION = "gpu-l"
NOT_ELIGIBLE_REASONS = ("Dependency", "BeginTime", "JobHeldUser", "JobHeldAdmin")


def pending_jobs(run: Callable, partition: str = QUEUE_CHECKED_PARTITION) -> Optional[int]:
    rc, out, _ = run(["squeue", "-h", "-p", partition, "-t", "PD", "-o", "%i|%r"])
    if rc != 0:
        return None
    return sum(1 for l in out.splitlines() if l.strip() and l.split("|")[-1].strip() not in NOT_ELIGIBLE_REASONS)


def estimate(opt: Option, fit: Dict[str, Any], free_by_type: Optional[Dict[str, int]], n: int,
             output_tokens: int, free_by_node: Optional[Dict[str, Dict[str, Any]]] = None,
             pending: Optional[Dict[str, int]] = None) -> None:
    prof = replay.Profile(opt.label, opt.tok_s * replay.OUTPUT_TOKENS / output_tokens, opt.startup_s)
    opt.chunks = replay.chunks(prof, n)
    opt.run_s = sum(replay.run_s(prof, m) for m in opt.chunks)
    opt.requested_s = replay.requested_s(prof, opt.chunks[0])
    gtype = gres_type(opt.gres)
    if free_by_type is not None and gtype is not None:
        opt.free_now = free_by_type.get(gtype, 0) >= opt.gpus
    if not opt.estimable:
        nd = (free_by_node or {}).get(opt.nodelist) if opt.nodelist else None
        if nd is None:
            return
        cpus_ok = opt.min_cpus is None or nd.get("cpus_free") is None or nd["cpus_free"] >= opt.min_cpus
        opt.free_now = int(nd.get("usable_free_gpus", 0)) >= opt.gpus and cpus_ok
        if opt.free_now and opt.partition == QUEUE_CHECKED_PARTITION:
            waiting = (pending or {}).get(opt.partition)
            if waiting is None:
                opt.queue_note = f"jobs pending in {opt.partition}: not checked"
            elif waiting > 0:
                opt.free_now = False
                opt.queue_note = f"a GPU is free, but {waiting} job(s) already wait in {opt.partition}"
        if opt.free_now:
            opt.first_wait_s = 0.0
            if len(opt.chunks) == 1:
                opt.wait_s = 0.0
                opt.tts_s = opt.tts_p10_s = opt.tts_p90_s = opt.run_s
        return
    eff = opt.tok_s * queue_now.OUTPUT_TOKENS / output_tokens
    free = (free_by_type or {}).get(gtype, 0)
    waits, lo, hi = [], 0.0, 0.0
    for i, m in enumerate(opt.chunks):
        w, cls = _p5_wait(fit, opt, free if i == 0 else 0, m, eff)
        waits.append(w)
        if i == 0:
            opt.first_wait_s, opt.first_class = w, cls
        if w > 0 or i > 0:
            bw = busy_waits(fit, opt.partition, cls)
            lo += replay.pct(bw, 0.10) or 0.0
            hi += replay.pct(bw, 0.90) or 0.0
    opt.wait_s = sum(waits)
    opt.tts_s = opt.wait_s + opt.run_s
    opt.tts_p10_s, opt.tts_p90_s = opt.run_s + lo, opt.run_s + hi


def p_start_within(fit: Dict[str, Any], opt: Option, alt: Optional[Option]) -> Tuple[Optional[float], Optional[float]]:
    if opt.tts_s is None or opt.first_wait_s is None:
        return None, None
    if opt.first_wait_s == 0:
        return 1.0, None
    if alt is None or alt.tts_s is None:
        return None, None
    be = alt.tts_s - (opt.tts_s - opt.first_wait_s)
    waits = busy_waits(fit, opt.partition, opt.first_class)
    return (round(sum(1 for w in waits if w <= be) / len(waits), 3) if waits else None), round(be, 1)


def _by_node(nodes: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {nd["node"]: {"usable_free_gpus": int(nd.get("usable_free_gpus", 0)), "cpus_free": nd.get("cpus_free")}
            for nd in nodes if "node" in nd}


def queue_state(args: argparse.Namespace, run: Callable = queue_now.run_cmd
                ) -> Tuple[Optional[Dict[str, int]], str, Optional[Dict[str, Dict[str, Any]]], Optional[Dict[str, int]]]:
    if args.free:
        free, nodes, pending = {}, {}, {}
        for item in args.free:
            k, sep, v = item.partition("=")
            if not sep:
                raise SystemExit(f"[!] --free wants TYPE=COUNT, node:NAME=COUNT or pending:PARTITION=COUNT, got {item!r}")
            if k.startswith("pending:"):
                pending[k[8:]] = int(v)
            elif k.startswith("node:"):
                nodes[k[5:]] = {"usable_free_gpus": int(v), "cpus_free": None}
            else:
                free[k] = int(v)
        return free, "--free (stated by the user)", nodes or None, pending or None
    if args.live_snapshot:
        seen: Dict[str, str] = {}

        def keep(cmd):
            rc, out, err = run(cmd)
            if cmd[:2] == ["scontrol", "show"]:
                seen["nodes"] = out
            return rc, out, err
        snap = queue_now.snapshot(keep)
        return {k: int(v) for k, v in snap["usable_free_gpus"].items()}, \
            f"live scontrol/squeue at {snap['taken_at']} (usable = {queue_now.JOB_CPUS} CPUs and {queue_now.JOB_MEM} free)", \
            _by_node(queue_now.parse_nodes(seen.get("nodes", ""))) or None, \
            (lambda k: None if k is None else {QUEUE_CHECKED_PARTITION: k})(pending_jobs(run))
    return None, "unknown (no --free or --live-snapshot): every typed option is treated as busy", None, None


def resolve_task(args: argparse.Namespace) -> str:
    t = TASK_ALIASES.get(args.task.lower(), args.task.upper())
    if t not in TASKS:
        raise SystemExit(f"[!] unknown task {args.task!r}; use one of {', '.join(TASKS)}")
    return t


def select_variants(names: Sequence[str], families: Optional[Sequence[str]], variants: Optional[Sequence[str]]
                    ) -> List[str]:
    if not families and not variants:
        return sorted(set(names))
    out = set(variants or [])
    for fam in families or []:
        out |= {n for n in names if n == fam or n.startswith(fam + "-")}
    return sorted(out)


def front(opts: Sequence[Option], metric: str) -> List[Option]:
    cand = [o for o in opts if o.tts_s is not None and o.quality is not None]
    out = []
    for o in cand:
        dominated = any(
            (p.tts_s <= o.tts_s and not better(metric, o.quality.estimate, p.quality.estimate))
            and (p.tts_s < o.tts_s or better(metric, p.quality.estimate, o.quality.estimate))
            for p in cand if p is not o)
        if not dominated:
            out.append(o)
    return sorted(out, key=lambda o: (o.tts_s, o.run_s))


def _fastest(opts: Sequence[Option]) -> Optional[Option]:
    est = [o for o in opts if o.tts_s is not None]
    if est:
        return min(est, key=lambda o: (o.tts_s, o.run_s))
    return min(opts, key=lambda o: o.run_s) if opts else None


def reference(task: str, metric: str, quality: Dict[Tuple[str, str, str], Quality]) -> Optional[Tuple[str, Quality]]:
    ref = None
    for (t, v, m), q in sorted(quality.items()):
        if t == task and m == metric and (ref is None or better(metric, q.estimate, ref[1].estimate)):
            ref = (v, q)
    return ref


def advise(task: str, metric: str, delta: float, opts: List[Option], quality: Dict[Tuple[str, str, str], Quality],
           fit: Dict[str, Any]) -> Dict[str, Any]:
    for o in opts:
        o.quality = quality.get((task, o.variant, metric))
    measured = [o for o in opts if o.quality is not None]
    res: Dict[str, Any] = {"best_quality": None, "reference_variant": None, "reference_placeable": None,
                           "best_placeable_quality": None, "best_performance": None, "best_result": None, "front": [],
                           "partition_list": [],
                           "fastest_any_quality": _fastest(opts)}
    ref = reference(task, metric, quality)
    if not measured or ref is None:
        return res
    best = measured[0]
    for o in measured[1:]:
        if better(metric, o.quality.estimate, best.quality.estimate):
            best = o
    res["best_quality"], res["reference_variant"] = ref[1].estimate, ref[0]
    res["reference_placeable"] = any(o.variant == ref[0] for o in opts)
    res["best_placeable_quality"] = best.quality.estimate
    for o in opts:
        o.admissible = None if o.quality is None else within(metric, o.quality.estimate, ref[1].estimate, delta)
    res["best_result"] = _fastest([o for o in opts if o.variant == best.variant])
    res["best_performance"] = _fastest([o for o in opts if o.admissible])
    res["partition_list"] = partition_list(opts)
    res["front"] = front(opts, metric)
    for mode in ("best_performance", "best_result"):
        o = res[mode]
        if o is None:
            continue
        others = [p for p in opts if p is not o and p.tts_s is not None and (mode == "best_result" or p.admissible)]
        free_alt = [p for p in others if p.first_wait_s == 0]
        alt = min(free_alt or others, key=lambda p: (p.tts_s, p.run_s)) if others else None
        res[mode + "_p_breakeven"], res[mode + "_breakeven_s"] = p_start_within(fit, o, alt)
        res[mode + "_breakeven_vs"] = alt.key if alt else None
    return res


def multi_vs_single(opts: Sequence[Option], variants: Sequence[str], n: int, output_tokens: int) -> List[str]:
    lines = []
    for v in variants:
        mine = [o for o in opts if o.variant == v]
        multi, single = [o for o in mine if o.gpus > 1], [o for o in mine if o.gpus == 1]
        if not mine:
            continue
        if not multi or not single:
            lines.append(f"  {v}: no measured row for a {'multi' if not multi else 'one'}-GPU setup in the request "
                         f"table; no comparison")
            continue
        for m in multi:
            same = [s for s in single if gres_type(s.gres) == gres_type(m.gres)]
            other = [s for s in single if gres_type(s.gres) != gres_type(m.gres)]
            picks = same[:1] + ([min(other, key=lambda o: o.run_s)] if other else [])
            for s in picks:
                lines.append("  " + _pair_line(v, m, s, n, output_tokens))
    return lines


def _pair_line(v: str, m: Option, s: Option, n: int, output_tokens: int) -> str:
    a = {"startup_s": m.startup_s, "tok_s": m.tok_s}
    b = {"startup_s": s.startup_s, "tok_s": s.tok_s}
    multi_slower = breakeven.makespan_s(a, n, output_tokens) > breakeven.makespan_s(b, n, output_tokens)
    slow, fast = (a, b) if multi_slower else (b, a)
    w = breakeven.breakeven_wait_s(slow, fast, n, output_tokens)
    fast_lbl, slow_lbl = (s.label, m.label) if multi_slower else (m.label, s.label)
    wait = f"P5 wait estimate for {s.label}: {_wait(s)}" if s.estimable else f"{s.label}: wait not estimated"
    return (f"{v}: {m.label} ({m.gpus} GPUs, {m.partition}) run {_h(m.run_s)} vs {s.label} (1 GPU, {s.partition}) "
            f"run {_h(s.run_s)}; {fast_lbl} is worth waiting for while it starts less than {_h(w)} after {slow_lbl} "
            f"({wait}; the {m.gpus}-GPU wait is not estimated)")


def _h(s: Optional[float]) -> str:
    return "-" if s is None else f"{s / 3600:.2f} h"


def _qv(q: Quality) -> str:
    return f"{q.estimate:.2f} [{q.ci_low:.2f}, {q.ci_high:.2f}]"


def _q(o: Option) -> str:
    return "not measured" if o.quality is None else _qv(o.quality)


def _wait(o: Option) -> str:
    if not o.estimable:
        if o.first_wait_s == 0:
            return "free now: 0" + ("" if o.wait_s == 0 else "; later chunks not estimated")
        return "not estimated"
    if o.first_wait_s == 0:
        return "free now: 0" + (f" + {_h(o.wait_s)} later chunks" if o.wait_s else "")
    return _h(o.wait_s)


def partition_list(opts: Sequence[Option]) -> List[Option]:
    adm = [o for o in opts if o.admissible and o.gpus == 1]
    if any(o.partition not in LIST_LABELS for o in adm):
        return []
    best = {}
    for o in adm:
        if LIST_LABELS[o.partition] == o.label and len(o.chunks) == 1 and (
                o.partition not in best or (o.run_s, o.variant) < (best[o.partition].run_s, best[o.partition].variant)):
            best[o.partition] = o
    return sorted(best.values(), key=lambda o: o.run_s) if len(best) > 1 else []


def list_flags(lst: Sequence[Option]) -> str:
    f = [f"--partition={','.join(o.partition for o in lst)}", "--gres=gpu:1",
         f"--time={queue_now.slurm_time(max(o.requested_s for o in lst))}", f"--exclude={LIST_EXCLUDE}"]
    cpus = [o.min_cpus for o in lst if o.min_cpus]
    return " ".join(f + ([f"--cpus-per-task={max(cpus)}"] if cpus else []))


def sbatch_flags(o: Option) -> str:
    f = [f"--partition={o.partition}", f"--gres={o.gres}", f"--time={queue_now.slurm_time(o.requested_s)}"]
    if o.nodelist:
        f.append(f"--nodelist={o.nodelist}")
    if o.min_cpus:
        f.append(f"--cpus-per-task={o.min_cpus}")
    return " ".join(f)


_CAMPAIGN_V2: Dict[str, Any] = {}


def h1_v2_setup_args(row: ThroughputRow) -> Optional[List[str]]:
    if "cells" not in _CAMPAIGN_V2:
        from benchmarks.h1_hardware import campaign_v2 as cv2
        conf = cv2.load_cells_config()
        cfg = cv2.smoke.load_config(cv2.smoke.DEFAULT_CONFIG)
        _CAMPAIGN_V2["cells"] = cv2.build_manifest(conf, cfg, cv2.smoke.load_try_setups(cv2.smoke.TRY_SETUPS))["cells"]
    for c in _CAMPAIGN_V2["cells"]:
        if (c["model"], c["target"], c["tp"], c["task"]) == (row.variant, row.target, row.gpus, row.task) \
                and (row.min_cpus is None or c["cores"] == row.min_cpus) and c.get("prefix_caching") \
                and "request-table" in c.get("claims", []):
            return list(c["vllm_args"])
    return None


def _sh(args: Sequence[str]) -> str:
    import shlex
    return " ".join(shlex.quote(a) for a in args)


def job_script(o: Any, task: str, n: int,
               setup_args: Callable[[ThroughputRow], Optional[List[str]]] = h1_v2_setup_args
               ) -> Tuple[Optional[str], str]:
    lst = list(o) if isinstance(o, (list, tuple)) else None
    if lst:
        o = lst[0]
    per_node = []
    for r in (x for opt in (lst or [o]) for x in opt.rows):
        va = setup_args(r)
        if va is None:
            return None, f"no recorded H1 setup for {r.variant} on {r.target} ({r.gpus} GPU(s), task {r.task})"
        per_node.append((_node(r.target), r.target, va, r.variant))
    if not per_node:
        return None, "the option has no measured row"
    cases = "\n".join(f"    {node}) {f'MODEL_KEY={_sh([v])}; ' if lst else ''}TARGET={tgt}; VARGS=({_sh(va)}) ;;"
                      for node, tgt, va, v in per_node)
    conc = f"${{H3_CONCURRENCY:-{n}}}"
    head = [f"#SBATCH --{f[2:]}" for f in (list_flags(lst) if lst else sbatch_flags(o)).split()]
    chunk_note = (f"\n# The batch needs {len(o.chunks)} jobs (> 24 h): split the workload ({', '.join(map(str, o.chunks))} "
                  f"requests) and submit this script once per part; {BUSY_CHUNKS}." if len(o.chunks) > 1 else "")
    what = (f"one job to {' or '.join(f'{x.partition} ({x.variant} on {x.label})' for x in lst)}" if lst
            else f"{o.variant} on {o.label}")
    out_name, key = ("partition_list", "unknown") if lst else (o.variant, o.variant)
    wl_check = '[ -f "$WORKLOAD" ] || { echo "[!] workload file not found: $WORKLOAD"; exit 1; }\n'
    wl_model = 'WORKLOAD="${WORKLOAD//\\{model\\}/$MODEL_KEY}"\n' + wl_check
    text = f"""#!/bin/bash
# ==============================================================================
# Generated by router/advisor.py for task {task}: {what}, {n} requests.
# Run one job on one GPU first.{chunk_note}
# Usage: sbatch <this script> <workload.jsonl> [out_dir]
# ==============================================================================
#SBATCH --job-name=h3adv
#SBATCH --output=results/h3_advisor/slurm_%x_%j.log
{chr(10).join(head)}

WORKLOAD="${{1:?usage: sbatch <script> <workload.jsonl> [out_dir]}}"
OUT="${{2:-results/h3_advisor/{out_name}__${{SLURM_JOB_ID:-local}}}}"
MODEL_KEY={_sh([key])}
SMOKE="benchmarks/h1_hardware/smoke.py"
MAX_WAIT_S=1800
cd "${{SLURM_SUBMIT_DIR:-$PWD}}" || exit 1
[ -f "$SMOKE" ] || {{ echo "[!] Run from the repository root ($SMOKE not found)"; exit 1; }}
{'' if lst else wl_check}
source slurm/lib/cuda_env.sh
H1_VENV="${{H1_VENV:-$PWD/.venv-vllm032}}"
source "$H1_VENV/bin/activate" || {{ echo "[!] venv not found: $H1_VENV"; exit 1; }}

case "$(hostname -s)" in
{cases}
    *) echo "[!] node $(hostname -s) has no measured H1 setup for $MODEL_KEY"; exit 1 ;;
esac
{wl_model if lst else ''}mkdir -p "$OUT"
MODEL_PATH="$(python3 "$SMOKE" resolve "$MODEL_KEY")"
[ -d "$MODEL_PATH" ] || {{ echo "[!] weights not found locally ($MODEL_PATH); not downloading inside a job"; exit 1; }}
CC=$(python3 -c "import torch; a,b=torch.cuda.get_device_capability(0); print(a*10+b)" 2>/dev/null || echo 0)
DTYPE="auto"
[ "$CC" -gt 0 ] && [ "$CC" -lt 80 ] && DTYPE="float16"
export VLLM_CACHE_ROOT="${{TMPDIR:-/tmp}}/vllm_h3adv_${{SLURM_JOB_ID:-local}}"
mkdir -p "$VLLM_CACHE_ROOT"
VLLM_PID=""
trap '[ -n "$VLLM_PID" ] && kill "$VLLM_PID" 2>/dev/null; rm -rf "$VLLM_CACHE_ROOT"' EXIT

PORT="$(python3 "$SMOKE" free-port)"
echo "[*] $MODEL_KEY on $TARGET: vllm ${{VARGS[*]}} dtype=$DTYPE"
START=$(date +%s.%N)
python3 -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" --served-model-name "$MODEL_KEY" --dtype "$DTYPE" \
    --host 127.0.0.1 --port "$PORT" "${{VARGS[@]}}" > "$OUT/vllm.log" 2>&1 &
VLLM_PID=$!
STATE="timeout"
for ((waited = 0; waited < MAX_WAIT_S; waited += 5)); do
    if curl -sf "http://127.0.0.1:${{PORT}}/health" > /dev/null 2>&1; then STATE="up"; break; fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then STATE="died"; break; fi
    sleep 5
done
STARTUP_S=$(python3 -c "import time; print(round(time.time() - $START, 1))")
echo "[*] server state=$STATE after ${{STARTUP_S}}s"

python3 "$SMOKE" probe --model-key "$MODEL_KEY" --target "$TARGET" --server-state "$STATE" \
    --startup-s "$STARTUP_S" --server-url "http://127.0.0.1:${{PORT}}" --vllm-log "$OUT/vllm.log" \
    --model-path "$MODEL_PATH" --dtype "$DTYPE" --vllm-extra-args="${{VARGS[*]}}" \
    --workload "$WORKLOAD" --concurrency "{conc}" --out "$OUT/result.json"
RC=$?
kill "$VLLM_PID" 2>/dev/null
wait "$VLLM_PID" 2>/dev/null
VLLM_PID=""
echo "[*] done: $OUT/result.json (rc=$RC)"
exit $RC
"""
    return text, f"setup from the H1 campaign config for {', '.join(t for _, t, _, _ in per_node)}"


def option_record(o: Option) -> Dict[str, Any]:
    return {"variant": o.variant, "gpu": o.label, "targets": list(o.targets), "partition": o.partition, "gpus": o.gpus,
            "gres": o.gres, "tok_s": o.tok_s, "startup_s": o.startup_s, "max_model_len": o.max_model_len,
            "chunks": o.chunks, "run_s": round(o.run_s, 1), "free_now": o.free_now,
            "wait_s": None if o.wait_s is None else round(o.wait_s, 1),
            "wait_note": o.why_not_estimated or None, "queue_note": o.queue_note or None, "tts_s": None if o.tts_s is None else round(o.tts_s, 1),
            "tts_p10_s": None if o.tts_p10_s is None else round(o.tts_p10_s, 1),
            "tts_p90_s": None if o.tts_p90_s is None else round(o.tts_p90_s, 1),
            "quality": None if o.quality is None else o.quality.__dict__, "admissible": o.admissible,
            "sbatch_flags": sbatch_flags(o)}


def main(argv: Optional[List[str]] = None, run: Callable = queue_now.run_cmd) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, help="T1 (translation) or T2 (anonymisation)")
    ap.add_argument("--workload", metavar="JSONL",
                    help="the batch's request file (the one the job script will send); N = its number of requests")
    ap.add_argument("--n", type=int, help="number of requests in the batch (not needed with --workload)")
    ap.add_argument("--output-tokens", type=int,
                    help="mean output tokens per request (default: the task's measured mean in the request table)")
    ap.add_argument("--max-request-tokens", type=int,
                    help="longest request (prompt + output) the job must serve; options with a shorter context go")
    ap.add_argument("--family", action="append", help="model family, e.g. bielik-11b-v3 (its variants; repeatable)")
    ap.add_argument("--variant", action="append", help="one variant (repeatable)")
    ap.add_argument("--metric", help="quality metric (default: the task's primary metric in H2)")
    ap.add_argument("--delta", type=float,
                    help="quality tolerance delta (default: H2's margin for the task's primary metric)")
    q = ap.add_mutually_exclusive_group()
    q.add_argument("--free", action="append", metavar="GPU_TYPE=COUNT",
                   help="usable free GPUs now (repeatable); node:NAME=COUNT for one node (pinned/multi-GPU options); "
                        "pending:gpu-l=COUNT = jobs already waiting there")
    q.add_argument("--live-snapshot", action="store_true", help="read scontrol/squeue now (cluster login node)")
    ap.add_argument("--request-table", default=DEFAULT_REQUEST_TABLE, help="request_table_v2.py output")
    ap.add_argument("--h2-analysis", default=DEFAULT_H2_ANALYSIS,
                    help="H2's analysis JSON whose margins give the default delta")
    ap.add_argument("--quality-table", default=DEFAULT_QUALITY_TABLE)
    ap.add_argument("--config", default=DEFAULT_CONFIG, help="P5 fit written by router/queue_now.py")
    ap.add_argument("--all", action="store_true", help="also list options without a measured quality")
    ap.add_argument("--out", help="write the full result as JSON")
    ap.add_argument("--job-script", metavar="PATH",
                    help="write a job script for the first recommendation from a template")
    ap.add_argument("--check", action="store_true",
                    help="run `sbatch --test-only` on the written --job-script (cluster login node; submits nothing)")
    args = ap.parse_args(argv)
    if args.check and not args.job_script:
        raise SystemExit("[!] --check needs --job-script")
    n_source = "--n"
    if args.workload:
        n_wl = count_workload(args.workload)
        if args.n is not None and args.n != n_wl:
            raise SystemExit(f"[!] --n {args.n} differs from the {n_wl} requests in {args.workload}")
        args.n, n_source = n_wl, f"counted in {args.workload}"
    if args.n is None:
        raise SystemExit("[!] give --workload (the batch's request file) or --n")
    if args.n <= 0 or (args.output_tokens is not None and args.output_tokens <= 0):
        raise SystemExit("[!] --n and --output-tokens must be positive")

    task = resolve_task(args)
    metric = args.metric or TASKS[task]["primary"]
    if metric not in HIGHER_IS_BETTER:
        raise SystemExit(f"[!] unknown metric {metric!r}; known: {', '.join(HIGHER_IS_BETTER)}")
    delta, delta_source = args.delta, "--delta"
    if delta is None:
        if metric != TASKS[task]["primary"]:
            raise SystemExit(f"[!] {metric} is not {task}'s primary metric: give --delta in its units")
        delta, delta_source = h2_margin(task, args.h2_analysis)
    rows, skipped = load_request_table(args.request_table)
    tokens_source = "--output-tokens"
    if args.output_tokens is None:
        got = measured_output_tokens(args.request_table, task)
        args.output_tokens, tokens_source = got if got else (queue_now.OUTPUT_TOKENS, "default")
    quality = load_quality(args.quality_table)
    fit, fit_sources = load_fit(args.config)
    free, free_source, free_nodes, pending = queue_state(args, run)

    rows = rows_for_task(rows, task)
    q_variants = {v for (t, v, _) in quality if t == task}
    chosen = select_variants({r.variant for r in rows} | q_variants, args.family, args.variant)
    if not chosen:
        raise SystemExit("[!] no variant matches --family/--variant")
    rows = [r for r in rows if r.variant in chosen]
    opts, notes = build_options(rows)
    if args.max_request_tokens:
        short = [o for o in opts if o.max_model_len is not None and o.max_model_len < args.max_request_tokens]
        for o in short:
            notes.append(f"{o.key}: context {o.max_model_len} < {args.max_request_tokens} tokens; dropped")
        opts = [o for o in opts if o not in short]
    for o in opts:
        estimate(o, fit, free, args.n, args.output_tokens, free_nodes, pending)
    res = advise(task, metric, delta, opts, quality, fit)
    no_rows = [v for v in chosen if not any(o.variant == v for o in opts)]

    out = sys.stdout
    print(f"# task {task} ({TASKS[task]['name']})", file=out)
    print(f"# batch: {args.n} requests ({n_source}) x {args.output_tokens} output tokens ({tokens_source})", file=out)
    print(f"# throughput: {args.request_table}", file=out)
    print(f"# quality: {args.quality_table}; metric {metric} "
          f"({'higher' if HIGHER_IS_BETTER[metric] else 'lower'} is better), delta {delta:g}"
          f"{' (H2 margin, ' + delta_source + '; set for a 16-bit vs 4-bit pair, applied across families)' if args.delta is None else ''}",
          file=out)
    print(f"# quality: {GPU_ASSUMPTION}", file=out)
    print(f"# quality: {WINNERS_CURSE}", file=out)
    print(f"# queue: P5 fit from {fit_sources.get('trace', {}).get('path', '?')} ({args.config}); state: {free_source}",
          file=out)
    if not args.max_request_tokens:
        print("# context length per request NOT checked (give --max-request-tokens)", file=out)
    for nt in notes:
        print(f"# note: {nt}", file=out)
    for s in skipped:
        if s["variant"] in chosen:
            print(f"# skipped: {s['variant']} on {s['target']} (TP={s['tp']}): {s['reason']}", file=out)
    for v in no_rows:
        print(f"# no measured row: {v} has no feasible setup in the request table; it cannot be placed", file=out)
    ref_v = res["reference_variant"]
    if ref_v is not None:
        print(f"# reference: best measured {metric} for {task} over all measured variants = {ref_v} "
              f"{_qv(quality[(task, ref_v, metric)])}", file=out)
        if not res["reference_placeable"]:
            why = ("outside the --family/--variant selection" if ref_v not in chosen else
                   "no fitting GPU option (no feasible row in the request table, or dropped above)")
            print(f"# reference NOT placeable: {ref_v} ({why}); every option is compared with it", file=out)

    def line(tag: str, o: Option) -> str:
        return (f"{tag:<18} {o.variant:<26} {o.label:<32} {o.partition or '?':<6} run {_h(o.run_s):>9}  "
                f"wait {_wait(o):<22} TTS {_h(o.tts_s):>9} [{_h(o.tts_p10_s)}, {_h(o.tts_p90_s)}]  "
                f"quality {_q(o)}")

    print("\n## Recommendation (the user chooses)", file=out)
    if res["best_quality"] is None:
        print(f"no measured {metric} for {task} among the chosen variants: no recommendation can be made", file=out)
        f = res["fastest_any_quality"]
        if f is not None:
            print(line("fastest (info)", f) + "  <- quality not measured; not a recommendation", file=out)
    else:
        order = ["best_performance", "best_result"]
        shown = []
        lst = res["partition_list"]
        if lst:
            free_now = [o for o in lst if o.first_wait_s == 0]
            print(f"{'best performance':<18} one job to {len(lst)} partitions, it runs where it starts first: "
                  + "; ".join(f"{o.partition}: {o.variant} on {o.label}, run {_h(o.run_s)}, quality {_q(o)}" for o in lst)
                  + f"; {'free now: ' + ', '.join(o.partition for o in free_now) if free_now else 'queue wait not estimated'}",
                  file=out)
            print(f"{'':<18} sbatch {list_flags(lst)}   (not checked with --test-only)", file=out)
        for mode in order:
            o = res[mode]
            tag = "one partition" if lst and mode == "best_performance" else mode.replace("_", " ")
            if o is None:
                print(f"{tag:<18} none: no placeable option within delta {delta:g} of the reference {ref_v}; the best "
                      f"placeable option is the best result{' (outside delta)' if res['best_result'] else ''}",
                      file=out)
                continue
            p, be, vs = res.get(mode + "_p_breakeven"), res.get(mode + "_breakeven_s"), res.get(mode + "_breakeven_vs")
            extra = ""
            if o.tts_s is None:
                extra = f"  <- queue wait not estimated ({o.why_not_estimated})"
            elif be is not None and be < 0:
                extra = f"  slower than {vs} even if it started now"
            elif p is not None:
                extra = f"  P(start within break-even{'' if be is None else ' ' + _h(be) + ' vs ' + str(vs)}) = {p}"
            print(line(tag, o) + extra, file=out)
            print(f"{'':<18} sbatch {sbatch_flags(o)}   (not checked with --test-only)", file=out)
            if len(o.chunks) > 1:
                print(f"{'':<18} {len(o.chunks)} jobs (> 24 h); {BUSY_CHUNKS}", file=out)
            shown.append(o)
        for o in res["front"]:
            if len(shown) >= MAX_SHOWN:
                break
            if o not in shown:
                print(line("front", o), file=out)
                shown.append(o)

    print("\n## All options (ranked by expected TTS; options without a queue estimate last, by run time)", file=out)
    ranked = sorted(opts, key=lambda o: (o.tts_s is None, o.tts_s if o.tts_s is not None else o.run_s, o.run_s))
    listed = [o for o in ranked if args.all or res["best_quality"] is None or o.quality is not None]
    for i, o in enumerate(listed, 1):
        adm = "" if o.admissible is None else ("  within delta" if o.admissible else "  outside delta")
        note = ""
        if not o.estimable:
            note = (f"  (free-now rule only, not validated: {o.why_not_estimated})" if o.first_wait_s == 0
                    else f"  ({o.why_not_estimated})")
            if o.queue_note:
                note += f"  [{o.queue_note}]"
        chunk = f"  {len(o.chunks)} jobs (> 24 h; {BUSY_CHUNKS})" if len(o.chunks) > 1 else ""
        print(line(f"{i}.", o) + adm + chunk + note, file=out)
    if res["best_quality"] is not None and not args.all:
        hidden = sum(1 for o in opts if o.quality is None)
        if hidden:
            print(f"({hidden} options of variants without measured {metric} hidden; --all shows them)", file=out)

    print("\n## Two GPUs or one (measured rows only)", file=out)
    mv = multi_vs_single(opts, sorted({o.variant for o in opts}), args.n, args.output_tokens)
    print("\n".join(mv) if mv else "  no variant has a measured row", file=out)

    script = {"path": None, "note": None, "checked": None}
    if args.job_script:
        print("\n## Job script", file=out)
        stem, ext = os.path.splitext(args.job_script)
        targets = []
        if res["partition_list"]:
            targets.append(("best performance", res["partition_list"], args.job_script))
        if res.get("best_performance"):
            targets.append(("one partition", res["best_performance"], f"{stem}.one-partition{ext or '.sbatch'}") if targets
                           else ("best performance", res["best_performance"], args.job_script))
        if res.get("best_result") and (not targets or res["best_result"].key != res["best_performance"].key):
            targets.append(("best result", res["best_result"], args.job_script if not targets
                            else f"{stem}.best-result{ext or '.sbatch'}"))
        script["scripts"] = []
        if not targets:
            script["note"] = "no recommendation to write a script for"
            print(f"not written: {script['note']}", file=out)
        for answer, opt, path in targets:
            text, note = job_script(opt, task, args.n)
            rec = {"answer": answer, "path": None, "note": note, "checked": None}
            if text is None:
                print(f"{answer}: not written: {note}", file=out)
            else:
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                with open(path, "w", encoding="utf-8") as f:
                    f.write(text)
                rec["path"] = path
                name = opt.key if isinstance(opt, Option) else " or ".join(x.key for x in opt)
                print(f"{answer}: wrote {path} for {name} ({note}); untested: one job on one GPU first", file=out)
                if args.check:
                    rc, so, se = run(["sbatch", "--test-only", path, "WORKLOAD.jsonl"])
                    rec["checked"] = {"rc": rc, "output": (se or so).strip()}
                    print(f"sbatch --test-only: rc={rc} {(se or so).strip()}", file=out)
                else:
                    print("not checked (give --check to run sbatch --test-only on the login node)", file=out)
            script["scripts"].append(rec)
        if script["scripts"]:
            script.update({k: script["scripts"][0][k] for k in ("path", "note", "checked")})

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        doc = {"task": task, "metric": metric, "delta": delta,
               "delta_source": delta_source, "n": args.n,
               "output_tokens": args.output_tokens, "request_table": args.request_table,
               "quality_table": args.quality_table, "config": args.config, "queue_state": free_source,
               "free_by_type": free, "jobs_pending_eligible": pending, "notes": notes, "no_measured_row": no_rows,
               "best_quality": res["best_quality"], "reference_variant": res["reference_variant"],
               "reference_placeable": res["reference_placeable"],
               "best_placeable_quality": res["best_placeable_quality"],
               "assumptions": [GPU_ASSUMPTION, WINNERS_CURSE, BUSY_CHUNKS], "job_script": script,
               "best_performance": option_record(res["best_performance"]) if res["best_performance"] else None,
               "best_result": option_record(res["best_result"]) if res["best_result"] else None,
               "partition_list": ({"sbatch_flags": list_flags(res["partition_list"]),
                                   "options": [option_record(o) for o in res["partition_list"]]}
                                  if res["partition_list"] else None),
               "p_breakeven": {m: res.get(m + "_p_breakeven") for m in ("best_performance", "best_result")},
               "breakeven": {m: {"wait_s": res.get(m + "_breakeven_s"), "vs": res.get(m + "_breakeven_vs")}
                             for m in ("best_performance", "best_result")},
               "front": [option_record(o) for o in res["front"]], "options": [option_record(o) for o in ranked],
               "two_gpus_or_one": mv}
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
        print(f"\n# wrote {args.out}", file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
