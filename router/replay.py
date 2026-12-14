#!/usr/bin/env python3
import argparse
import bisect
import csv
import dataclasses
import datetime as dt
import json
import math
import os
import random
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from router import sacct_trace as st

MODEL = "bielik-11b-v3-awq"
OUTPUT_TOKENS = 256
N_GRID = (1000, 3000, 10000, 30000, 100000)
CONCURRENCY_COL = "tok_s_c32"
TIME_FACTOR = 1.5
ROUND_S = 900
MAX_JOB_S = 24 * 3600
DELTA_S = 30 * 60
FALLBACK_DELTA_S = 2 * 3600
MIN_CLASS_N = 20
PROTOCOLS = ("v1", "v2")
PARTITIONS = ("gpu-m", "gpu-s")
CAPACITY = {"gpu-s": 8, "gpu-m": 10, "gpu-l": 7}
SCENARIOS = {"fast": {"gpu-s": "flip-2080ti", "gpu-m": "glasser-4090"},
             "slow": {"gpu-s": "titan3-2070s", "gpu-m": "h32-pro6000"}}
FAST_GPU = "glasser-4090"
POLICIES = ("P1_always_gpu-s", "P2_always_gpu-m", "P3_always_fast_gpu", "P4_slurm_earliest_start",
            "P5_queue_now_rule", "P7_oracle")
BOOT_RESAMPLES = 10000
BOOT_SEED = 20261115


@dataclass(frozen=True)
class Profile:
    target: str
    tok_s: float
    startup_s: float


def load_profiles(table_path: str, model: str = MODEL) -> Dict[str, Profile]:
    out = {}
    with open(table_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["model"] == model and r["tp"] == "1" and r["fits"] == "yes":
                out[r["target"]] = Profile(r["target"], float(r[CONCURRENCY_COL]), float(r["startup_cold_s"]))
    return out


def run_s(p: Profile, n: int) -> float:
    return p.startup_s + n * OUTPUT_TOKENS / p.tok_s


def requested_s(p: Profile, n: int) -> int:
    return int(math.ceil(TIME_FACTOR * run_s(p, n) / ROUND_S) * ROUND_S)


def chunks(p: Profile, n: int) -> List[int]:
    if requested_s(p, n) <= MAX_JOB_S:
        return [n]
    lo, hi = 1, n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if requested_s(p, mid) <= MAX_JOB_S:
            lo = mid
        else:
            hi = mid - 1
    if requested_s(p, lo) > MAX_JOB_S:
        raise ValueError(f"{p.target}: even one request exceeds 24 h")
    sizes, left = [], n
    while left > 0:
        sizes.append(min(lo, left))
        left -= sizes[-1]
    return sizes


class StateIndex:

    def __init__(self, records: Sequence[st.JobRecord]):
        ev = defaultdict(list)
        for r in records:
            if r.gpus <= 0:
                continue
            p = r.partition
            if r.start is not None:
                ev[p].append((r.start, r.gpus, 0))
                if r.end is not None:
                    ev[p].append((r.end, -r.gpus, 0))
            pend_from = max(r.submit, r.eligible) if r.eligible else r.submit
            pend_to = r.start if r.start is not None else r.end
            if pend_to is None or pend_to > pend_from:
                ev[p].append((pend_from, 0, 1))
                if pend_to is not None:
                    ev[p].append((pend_to, 0, -1))
        self.times, self.gpus, self.pending = {}, {}, {}
        for p, e in ev.items():
            e.sort(key=lambda x: x[0])
            ts, g, q, cg, cq = [], [], [], 0, 0
            for t, dg, dq in e:
                cg += dg
                cq += dq
                ts.append(t)
                g.append(cg)
                q.append(cq)
            self.times[p], self.gpus[p], self.pending[p] = ts, g, q

    def at(self, partition: str, t: dt.datetime) -> Tuple[int, int]:
        ts = self.times.get(partition)
        if not ts:
            return 0, 0
        i = bisect.bisect_left(ts, t) - 1
        return (self.gpus[partition][i], self.pending[partition][i]) if i >= 0 else (0, 0)

    def free(self, partition: str, t: dt.datetime) -> bool:
        used, pending = self.at(partition, t)
        return used < CAPACITY.get(partition, 0) and pending == 0

    def gpu_free(self, partition: str, t: dt.datetime) -> bool:
        return self.at(partition, t)[0] < CAPACITY.get(partition, 0)


class Matcher:

    def __init__(self, units: Sequence[st.Unit], delta_s: float = DELTA_S):
        self.delta = dt.timedelta(seconds=delta_s)
        pool = defaultdict(list)
        for u in units:
            if u.gpus == 1 and u.wait_s is not None and u.eligible is not None:
                pool[(u.partition, st.timelimit_class(u.timelimit_s))].append(u)
        self.pool = {k: sorted(v, key=lambda u: u.eligible) for k, v in pool.items()}
        self.keys = {k: [u.eligible for u in v] for k, v in self.pool.items()}

    def wait(self, partition: str, cls: str, t: dt.datetime, own: Optional[st.Unit] = None) -> Optional[float]:
        if (own is not None and own.partition == partition and own.gpus == 1 and own.wait_s is not None
                and st.timelimit_class(own.timelimit_s) == cls):
            return own.wait_s
        keys = self.keys.get((partition, cls))
        if not keys:
            return None
        i = bisect.bisect_left(keys, t)
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(keys):
                d = abs(keys[j] - t)
                if d <= self.delta and (best is None or d < best[0]):
                    best = (d, self.pool[(partition, cls)][j].wait_s)
        return best[1] if best else None


def ground_truth_wait(matcher: Matcher, partition: str, cls: str, t: dt.datetime, own: Optional[st.Unit],
                      protocol: str, index: Optional["StateIndex"] = None,
                      fallback: Optional[Matcher] = None) -> Optional[float]:
    w = matcher.wait(partition, cls, t, own)
    if w is not None or protocol != "v2":
        return w
    if index is not None and index.free(partition, t):
        return 0.0
    return fallback.wait(partition, cls, t, own) if fallback is not None else None


def job_tts(matcher: Matcher, prof: Profile, partition: str, n: int, t: dt.datetime,
            own: Optional[st.Unit], protocol: str = "v1", index: Optional["StateIndex"] = None,
            fallback: Optional[Matcher] = None) -> Optional[Tuple[float, float, float]]:
    clock, total_wait, first_wait = t, 0.0, 0.0
    for k, size in enumerate(chunks(prof, n)):
        w = ground_truth_wait(matcher, partition, st.timelimit_class(requested_s(prof, size)), clock,
                              own if k == 0 else None, protocol, index, fallback)
        if w is None:
            return None
        total_wait += w
        if k == 0:
            first_wait = w
        clock = clock + dt.timedelta(seconds=w + run_s(prof, size))
    return (clock - t).total_seconds(), total_wait, first_wait


P5_WAIT_STATS = ("median", "mean")


def busy_medians(train_units: Sequence[st.Unit], index: StateIndex, protocol: str = "v1",
                 stat: str = "median") -> Dict[Tuple[str, str], float]:
    if stat not in P5_WAIT_STATS:
        raise ValueError(f"stat must be one of {P5_WAIT_STATS}")
    agg = statistics.median if stat == "median" else statistics.mean
    acc, pooled = defaultdict(list), defaultdict(list)
    for u in train_units:
        if u.gpus != 1 or u.wait_s is None or u.partition not in PARTITIONS:
            continue
        busy = (not index.gpu_free(u.partition, u.eligible)) if protocol == "v2" else (not index.free(u.partition, u.eligible))
        if busy:
            acc[(u.partition, st.timelimit_class(u.timelimit_s))].append(u.wait_s)
            pooled[u.partition].append(u.wait_s)
    if protocol == "v1":
        return {k: agg(v) for k, v in acc.items()}
    out = {}
    for p in PARTITIONS:
        for cls, _ in st.TIMELIMIT_CLASSES:
            v = acc.get((p, cls), [])
            src = v if len(v) >= MIN_CLASS_N else pooled.get(p, [])
            out[(p, cls)] = agg(src) if src else 0.0
    return out


def training_units(units: Sequence[st.Unit], split: Dict[str, dt.datetime]) -> List[st.Unit]:
    return [u for u in units if st.period_of(u.submit, split) == "train"
            and (u.start is None or u.start < split["test_start"])]


SENSITIVITY_CANCELLED_LB = "cancelled_as_lower_bounds"
SENSITIVITY_PREFIX = "sens_cancelled_lb_"
EVERY_TASK_PREFIX = "sens_every_task_"
LOWER_BOUND_MIN_S = 10.0


def with_lower_bounds(train_units: Sequence[st.Unit], records: Sequence[st.JobRecord],
                      cut: dt.datetime) -> Tuple[List[st.Unit], int]:
    by_sub = defaultdict(list)
    for r in records:
        by_sub[r.submission_id].append(r)
        if r.job_id != r.submission_id:
            by_sub[r.job_id].append(r)
    out, added = [], 0
    for u in train_units:
        if u.wait_s is None and u.eligible is not None and u.submit < cut:
            ends = [r.end for r in by_sub.get(u.unit_id, [])]
            end = cut if (not ends or any(e is None for e in ends)) else min(max(ends), cut)
            bound = (end - u.eligible).total_seconds()
            if bound >= LOWER_BOUND_MIN_S:
                u = dataclasses.replace(u, wait_s=bound)
                added += 1
        out.append(u)
    return out, added


@dataclass
class Setup:
    split: Dict[str, dt.datetime]
    train: List[st.Unit]
    lb_added: Optional[int]
    arrivals: List[st.Unit]
    index: StateIndex
    matcher: Matcher
    fallback: Optional[Matcher]
    medians: Dict[Tuple[str, str], float]


def prepare(records: List[st.JobRecord], delta_s: float = DELTA_S, test_weeks: int = st.TEST_WEEKS,
            protocol: str = "v2", cancelled_as_lower_bounds: bool = False, every_task: bool = False,
            p5_wait_stat: str = "median") -> Setup:
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {PROTOCOLS}")
    units = st.every_task(records) if every_task else st.submissions(records)
    split = st.split_weeks(max(r.submit for r in records), test_weeks)
    train = training_units(units, split)
    lb_added = None
    if cancelled_as_lower_bounds:
        train, lb_added = with_lower_bounds(train, records, split["test_start"])
    arrivals = [u for u in units if st.period_of(u.submit, split) == "test" and u.partition in PARTITIONS
                and u.eligible is not None]
    index = StateIndex(records)
    return Setup(split, train, lb_added, arrivals, index, Matcher(units, delta_s),
                 Matcher(units, FALLBACK_DELTA_S) if protocol == "v2" else None,
                 busy_medians(train, index, protocol, p5_wait_stat))


def p5_est_tts(index: StateIndex, medians: Dict[Tuple[str, str], float], protocol: str, partition: str,
               prof: Profile, n: int, t: dt.datetime) -> float:
    cs = chunks(prof, n)
    not_busy = index.gpu_free(partition, t) if protocol == "v2" else index.free(partition, t)
    w_est = 0.0 if not_busy else medians.get((partition, st.timelimit_class(requested_s(prof, cs[0]))), 0.0)
    return w_est * len(cs) + sum(run_s(prof, s) for s in cs)


def test_week(a: st.Unit, split: Dict[str, dt.datetime]) -> int:
    return (a.submit.astimezone(st.TZ).date() - split["test_start"].astimezone(st.TZ).date()).days // 7


def decide(policy: str, tts: Dict[str, float], waits: Dict[str, float], est_tts: Dict[str, float],
           p4_tie_to: str = "gpu-m") -> str:
    if policy == "P1_always_gpu-s":
        return "gpu-s"
    if policy in ("P2_always_gpu-m", "P3_always_fast_gpu"):
        return "gpu-m"
    if policy == "P4_slurm_earliest_start":
        order = (p4_tie_to,) + tuple(p for p in PARTITIONS if p != p4_tie_to)
        return min(PARTITIONS, key=lambda p: (waits[p], order.index(p)))
    if policy == "P5_queue_now_rule":
        return min(PARTITIONS, key=lambda p: (est_tts[p], PARTITIONS.index(p)))
    if policy == "P7_oracle":
        return min(PARTITIONS, key=lambda p: (tts[p], PARTITIONS.index(p)))
    raise ValueError(policy)


def block_bootstrap_ci(by_week: Dict[str, List[float]], resamples: int = BOOT_RESAMPLES, seed: int = BOOT_SEED,
                       denom_by_week: Optional[Dict[str, List[float]]] = None) -> Tuple[Optional[float], Optional[float]]:
    weeks = sorted(by_week)
    if not weeks:
        return None, None
    s = [sum(by_week[w]) for w in weeks]
    c = [len(by_week[w]) for w in weeks]
    ds = [sum(denom_by_week[w]) for w in weeks] if denom_by_week is not None else None
    rng = random.Random(seed)
    k, stats = len(weeks), []
    for _ in range(resamples):
        idx = [rng.randrange(k) for _ in range(k)]
        cnt = sum(c[i] for i in idx)
        if cnt == 0:
            continue
        m = sum(s[i] for i in idx) / cnt
        if ds is not None:
            m = m / (sum(ds[i] for i in idx) / cnt)
        stats.append(m)
    stats.sort()
    return stats[int(0.025 * len(stats))], stats[min(len(stats) - 1, int(0.975 * len(stats)))]


def pct(vals: Sequence[float], q: float) -> Optional[float]:
    return st.quantile(sorted(vals), q) if vals else None


def replay(records: List[st.JobRecord], profiles: Dict[str, Profile], delta_s: float = DELTA_S,
           test_weeks: int = st.TEST_WEEKS, n_grid: Sequence[int] = N_GRID,
           resamples: int = BOOT_RESAMPLES, protocol: str = "v2", estimator=None,
           p4_tie_to: str = "gpu-m", cancelled_as_lower_bounds: bool = False,
           every_task: bool = False, p5_wait_stat: str = "median") -> Dict[str, object]:
    if p4_tie_to not in PARTITIONS:
        raise ValueError(f"p4_tie_to must be one of {PARTITIONS}")
    su = prepare(records, delta_s, test_weeks, protocol, cancelled_as_lower_bounds, every_task, p5_wait_stat)
    split, train, lb_added, arrivals = su.split, su.train, su.lb_added, su.arrivals
    index, matcher, fallback, medians = su.index, su.matcher, su.fallback, su.medians
    policies = POLICIES + (("P6_learned_predictor",) if estimator is not None else ())
    decisions, summary, paired, drops = [], [], [], []
    for scen, types in SCENARIOS.items():
        prof = {p: profiles[types[p]] for p in PARTITIONS}
        fast = profiles[FAST_GPU]
        for n in n_grid:
            rows, dropped = [], 0
            for a in arrivals:
                t = a.eligible
                res = {p: job_tts(matcher, prof[p], p, n, t, a, protocol, index, fallback) for p in PARTITIONS}
                res_fast = job_tts(matcher, fast, "gpu-m", n, t, a, protocol, index, fallback)
                if any(v is None for v in res.values()) or res_fast is None:
                    dropped += 1
                    continue
                tts = {p: res[p][0] for p in PARTITIONS}
                waits = {p: res[p][2] for p in PARTITIONS}
                est = {p: p5_est_tts(index, medians, protocol, p, prof[p], n, t) for p in PARTITIONS}
                if estimator is not None:
                    est6 = {}
                    for p in PARTITIONS:
                        pr = prof[p]
                        cs = chunks(pr, n)
                        est6[p] = (estimator.estimate(p, t, requested_s(pr, cs[0])) * len(cs)
                                   + sum(run_s(pr, s) for s in cs))
                week = test_week(a, split)
                row = {"scenario": scen, "n": n, "unit": a.unit_id, "week": week}
                for pol in policies:
                    if pol == "P3_always_fast_gpu":
                        row[pol], row[pol + "_target"] = res_fast[0], "gpu-m(glasser)"
                    elif pol == "P6_learned_predictor":
                        tgt = min(PARTITIONS, key=lambda p: (est6[p], PARTITIONS.index(p)))
                        row[pol], row[pol + "_target"] = tts[tgt], tgt
                    else:
                        tgt = decide(pol, tts, waits, est, p4_tie_to)
                        row[pol], row[pol + "_target"] = tts[tgt], tgt
                rows.append(row)
            drops.append({"scenario": scen, "n": n, "arrivals": len(arrivals), "dropped_no_match": dropped,
                          "kept": len(rows)})
            decisions += rows
            if not rows:
                continue
            oracle_mean = statistics.mean(r["P7_oracle"] for r in rows)
            for pol in policies:
                vals = [r[pol] for r in rows]
                same = (sum(1 for r in rows if r[pol + "_target"] == r["P7_oracle_target"]) / len(rows)
                        if pol != "P3_always_fast_gpu" else None)
                summary.append({"scenario": scen, "n": n, "policy": pol, "arrivals": len(rows),
                                "mean_tts_s": round(statistics.mean(vals), 1),
                                "median_tts_s": round(pct(vals, 0.5), 1), "p90_tts_s": round(pct(vals, 0.9), 1),
                                "rel_mean_regret": round(statistics.mean(vals) / oracle_mean - 1, 4),
                                "share_equal_to_oracle": round(same, 4) if same is not None else ""})
            pairs_to_do = [(pol, "P4_slurm_earliest_start") for pol in policies if pol != "P4_slurm_earliest_start"]
            if estimator is not None:
                pairs_to_do.append(("P6_learned_predictor", "P5_queue_now_rule"))
            for pol, base in pairs_to_do:
                by_week, base_by_week = defaultdict(list), defaultdict(list)
                for r in rows:
                    by_week[r["week"]].append(r[pol] - r[base])
                    base_by_week[r["week"]].append(r[base])
                diffs = [r[pol] - r[base] for r in rows]
                lo, hi = block_bootstrap_ci(by_week, resamples)
                rlo, rhi = block_bootstrap_ci(by_week, resamples, denom_by_week=base_by_week)
                base_mean = statistics.mean(r[base] for r in rows)
                paired.append({"scenario": scen, "n": n, "policy": pol, "vs": base,
                               "mean_diff_s": round(statistics.mean(diffs), 1),
                               "ci_low_s": round(lo, 1), "ci_high_s": round(hi, 1),
                               "rel_diff": round(statistics.mean(diffs) / base_mean, 4),
                               "rel_ci_low": round(rlo, 4), "rel_ci_high": round(rhi, 4)})
    meta = {"protocol": protocol, "p4_tie_to": p4_tie_to, "model": MODEL, "n_grid": list(n_grid), "output_tokens": OUTPUT_TOKENS, "throughput": CONCURRENCY_COL, "time_factor": TIME_FACTOR,
            "delta_s": delta_s, "test_start": split["test_start"].isoformat(), "test_end": split["test_end"].isoformat(),
            "arrivals": len(arrivals), "train_submissions": len(train), "scenarios": SCENARIOS,
            "busy_medians_s": {f"{k[0]}|{k[1]}": v for k, v in sorted(medians.items())},
            "p5_wait_stat": p5_wait_stat,
            "chunks": {f"{s}|{p}|{n}": chunks(profiles[t], n) for s, ty in SCENARIOS.items() for p, t in ty.items()
                       for n in n_grid},
            "drops": drops, "resamples": resamples, "bootstrap_seed": BOOT_SEED}
    if every_task:
        meta["evaluation_unit"] = "every_task"
        meta["evaluation_unit_note"] = "every array task is a unit in the arrivals, the match pool and P5's fit"
    if cancelled_as_lower_bounds:
        meta["sensitivity"] = SENSITIVITY_CANCELLED_LB
        meta["sensitivity_note"] = ("never-started training units enter P5 "
                                    "(and P6, if fitted with the same flag) as lower bounds of their wait, cut at "
                                    "test_start; the match pool is unchanged")
        meta["lower_bound_units"] = lb_added
        meta["lower_bound_cut"] = split["test_start"].isoformat()
        for rows in (summary, paired):
            for r in rows:
                r["sensitivity"] = SENSITIVITY_CANCELLED_LB
    return {"meta": meta, "summary": summary, "paired": paired, "decisions": decisions}


def verdicts(result: Dict[str, object], n_grid: Optional[Sequence[int]] = None) -> List[Dict[str, str]]:
    n_grid = n_grid or result["meta"]["n_grid"]
    out = []
    summ = {(r["scenario"], r["n"], r["policy"]): r for r in result["summary"]}
    pair = {(r["scenario"], r["n"], r["policy"]): r for r in result["paired"] if r["vs"] == "P4_slurm_earliest_start"}
    big = [n for n in n_grid if n >= 10000]
    for scen in SCENARIOS:
        get = lambda n, p: summ.get((scen, n, p))
        r1 = all(get(n, p) and get(n, p)["rel_mean_regret"] > 0.10 for n in big
                 for p in ("P1_always_gpu-s", "P2_always_gpu-m", "P3_always_fast_gpu"))
        p4 = lambda n: get(n, "P4_slurm_earliest_start")
        r2 = bool(p4(1000) and p4(1000)["rel_mean_regret"] <= 0.05
                  and all(p4(n) and p4(n)["rel_mean_regret"] > 0.10 for n in big))
        pr = lambda n: pair.get((scen, n, "P5_queue_now_rule"))
        r3_big = all(pr(n) and pr(n)["rel_diff"] <= -0.05 and pr(n)["ci_high_s"] < 0 for n in big)
        r3_small = pr(1000) and pr(1000)["rel_ci_low"] >= -0.05 and pr(1000)["rel_ci_high"] <= 0.05
        red = [-pr(n)["rel_diff"] for n in (1000, 10000, 30000) if pr(n)]
        r5 = len(red) == 3 and red[0] < red[1] < red[2]
        results = [("R1", r1), ("R2", r2), ("R3", bool(r3_big and r3_small)), ("R5", r5)]
        p65 = lambda n: next((r for r in result["paired"] if r["scenario"] == scen and r["n"] == n
                              and r["policy"] == "P6_learned_predictor" and r["vs"] == "P5_queue_now_rule"), None)
        if any(p65(n) for n in n_grid):
            results.append(("R4", all(p65(n) and (-p65(n)["rel_diff"] < 0.05
                                                  or p65(n)["ci_low_s"] <= 0 <= p65(n)["ci_high_s"]) for n in n_grid)))
        for cid, ok in results:
            out.append({"scenario": scen, "claim": cid, "prediction_holds": "yes" if ok else "no"})
    return out


def output_stem(meta: Dict[str, object]) -> str:
    return ("replay_" + (EVERY_TASK_PREFIX if meta.get("evaluation_unit") == "every_task" else "")
            + (SENSITIVITY_PREFIX if meta.get("sensitivity") == SENSITIVITY_CANCELLED_LB else ""))


def write_outputs(result: Dict[str, object], out_dir: str) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    stem = output_stem(result["meta"])
    for name in ("summary", "paired", "decisions"):
        rows = result[name]
        p = os.path.join(out_dir, f"{stem}{name}.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            if rows:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        paths.append(p)
    p = os.path.join(out_dir, f"{stem}meta.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump({**result["meta"], "verdicts_preliminary": verdicts(result)}, f, indent=2, default=str)
    paths.append(p)
    return paths


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--request-table", default="data/h1_request_table.csv")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--delta-min", type=float, default=DELTA_S / 60, help="match window in minutes")
    ap.add_argument("--test-weeks", type=int, default=st.TEST_WEEKS)
    ap.add_argument("--resamples", type=int, default=BOOT_RESAMPLES)
    ap.add_argument("--protocol", choices=PROTOCOLS, default="v2",
                    help="v1: wait only from a matched job; busy = any pending GPU job")
    ap.add_argument("--with-predictor", choices=("p50", "p90"), default=None,
                    help="add P6, the learned predictor (router/wait_predictor.py), deciding on its P50 (or P90)")
    ap.add_argument("--p4-tie-to", choices=PARTITIONS, default="gpu-m",
                    help="P4's partition when both waits are equal")
    ap.add_argument("--train-only", action="store_true",
                    help="drop the test weeks; the last training weeks become the test weeks")
    ap.add_argument("--cancelled-as-lower-bounds", action="store_true",
                    help="never-started training jobs enter P5 (and P6) as lower bounds of their wait")
    ap.add_argument("--every-task", action="store_true",
                    help="each array task is a unit (default: one unit per submission)")
    ap.add_argument("--p5-wait-stat", choices=P5_WAIT_STATS, default="median",
                    help="P5's estimate of the wait when the partition is busy. Not with --q1")
    ap.add_argument("--q1", action="store_true",
                    help="also run Q1: variant x partition within the quality margin")
    ap.add_argument("--q1-quality-t1t2", default="data/h2_t1t2_quality_table.csv")
    ap.add_argument("--q1-h2-analysis", default="data/h2_t1t2_analysis.json",
                    help="H2 analysis JSON whose margins give delta")
    ap.add_argument("--q1-h86-table", default=None,
                    help="request_table_v2.py output for the h86 option")
    args = ap.parse_args(argv)
    if args.p5_wait_stat != "median" and args.q1:
        ap.error("--p5-wait-stat mean cannot be combined with --q1")
    records = st.load_trace(args.trace)
    if args.train_only:
        cut = st.split_weeks(max(r.submit for r in records), args.test_weeks)["test_start"]
        records = [r for r in records if r.submit < cut]
        print(f"    --train-only: {len(records)} records submitted before {cut.isoformat()}")
    estimator = None
    if args.with_predictor:
        from router import wait_predictor as wp
        fit = wp.fit_chronological(records, args.test_weeks,
                                   cancelled_as_lower_bounds=args.cancelled_as_lower_bounds)
        estimator = wp.LearnedWaitEstimator(fit, 1 if args.with_predictor == "p50" else 2)
        print(f"    P6 fitted on {fit['n_train']} training submissions, parameters {fit['params']}")
    result = replay(records, load_profiles(args.request_table), args.delta_min * 60,
                    args.test_weeks, resamples=args.resamples, protocol=args.protocol, estimator=estimator,
                    p4_tie_to=args.p4_tie_to, cancelled_as_lower_bounds=args.cancelled_as_lower_bounds,
                    every_task=args.every_task, p5_wait_stat=args.p5_wait_stat)
    if estimator is not None:
        result["meta"]["p6"] = {"decides_on": args.with_predictor, "params": fit["params"], "n_train": fit["n_train"],
                                "n_inner_train": fit["n_inner_train"], "n_validation": fit["n_validation"],
                                "grid": fit["tried"],
                                **({"sensitivity": fit["sensitivity"], "lower_bound_units": fit["lower_bound_units"]}
                                   if "sensitivity" in fit else {})}
    if args.cancelled_as_lower_bounds:
        print(f"    {result['meta']['lower_bound_units']} never-started training units as "
              f"lower bounds, cut at {result['meta']['lower_bound_cut']}")
    for p in write_outputs(result, args.out):
        print(f"[+] {p}")
    for v in verdicts(result):
        print(f"    {v['scenario']:5} {v['claim']}: prediction holds = {v['prediction_holds']}")
    if args.q1:
        from router import replay_q1 as q1
        qres = q1.run(records, args.request_table, args.q1_quality_t1t2, args.q1_h2_analysis,
                      delta_s=args.delta_min * 60, test_weeks=args.test_weeks, resamples=args.resamples,
                      protocol=args.protocol, p4_tie_to=args.p4_tie_to,
                      cancelled_as_lower_bounds=args.cancelled_as_lower_bounds, every_task=args.every_task,
                      h86_table=args.q1_h86_table)
        for p in q1.write_outputs(qres, args.out):
            print(f"[+] {p}")
        for v in qres["meta"]["verdicts"]:
            print(f"    Q1 {v['task']} {v['scenario']:5}: {v['status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
