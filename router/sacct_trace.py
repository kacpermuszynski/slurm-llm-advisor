#!/usr/bin/env python3
import argparse
import csv
import datetime as dt
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Europe/Warsaw")
REQUIRED_COLUMNS = ("JobID", "JobIDRaw", "Partition", "Submit", "Eligible", "Start", "End", "State", "ReqCPUS",
                    "ReqTRES", "AllocTRES", "Timelimit")
GPU_PARTITIONS = ("gpu-s", "gpu-m", "gpu-l")
TEST_WEEKS = 6
TIMELIMIT_CLASSES = (("<=2h", 2 * 3600), ("2-8h", 8 * 3600), (">8h", None))


def parse_time(s: str) -> Optional[dt.datetime]:
    s = (s or "").strip()
    if not s or s in ("None", "Unknown"):
        return None
    return dt.datetime.fromisoformat(s).replace(tzinfo=TZ, fold=0).astimezone(dt.timezone.utc)


def second_pass(s: str) -> Optional[dt.datetime]:
    s = (s or "").strip()
    if not s or s in ("None", "Unknown"):
        return None
    return dt.datetime.fromisoformat(s).replace(tzinfo=TZ, fold=1).astimezone(dt.timezone.utc)


def parse_timelimit(s: str) -> Optional[int]:
    s = (s or "").strip()
    m = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)", s)
    if not m:
        return None
    d, h, mi, se = (int(x) if x else 0 for x in m.groups())
    return ((d * 24 + h) * 60 + mi) * 60 + se


def parse_gpus(tres: str) -> Tuple[int, Optional[str]]:
    count, gtype = 0, None
    for part in (tres or "").split(","):
        k, _, v = part.partition("=")
        if k == "gres/gpu" and v.isdigit():
            count = max(count, int(v))
        elif k.startswith("gres/gpu:") and v.isdigit():
            gtype = k.split(":", 1)[1]
            count = max(count, int(v))
    return count, gtype


@dataclass(frozen=True)
class JobRecord:
    job_id: str
    raw_id: int
    submission_id: str
    array_task: Optional[str]
    partition: str
    submit: dt.datetime
    eligible: Optional[dt.datetime]
    start: Optional[dt.datetime]
    end: Optional[dt.datetime]
    state: str
    gpus: int
    gpu_type: Optional[str]
    timelimit_s: Optional[int]
    req_cpus: int

    @property
    def started(self) -> bool:
        return self.start is not None

    @property
    def wait_s(self) -> Optional[float]:
        if self.start is None or self.eligible is None:
            return None
        return (self.start - self.eligible).total_seconds()


def load_trace(path: str) -> List[JobRecord]:
    out: List[JobRecord] = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="|")
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        for n, r in enumerate(reader, start=2):
            if None in r:
                raise ValueError(f"{path}: line {n} has more fields than the header")
            job_id = r["JobID"].strip()
            base, sep, task = job_id.partition("_")
            submit = parse_time(r["Submit"])
            if submit is None:
                raise ValueError(f"{path}: line {n} has no Submit time")
            gpus, gtype = parse_gpus(r.get("AllocTRES") or "")
            if gpus == 0:
                gpus, gtype2 = parse_gpus(r["ReqTRES"])
                gtype = gtype or gtype2
            gtype = (r.get("GPUType") or "").strip() or gtype
            eligible, start, end = parse_time(r["Eligible"]), parse_time(r["Start"]), parse_time(r["End"])
            if start is not None and eligible is not None and start < eligible:
                start = second_pass(r["Start"])
            if end is not None and start is not None and end < start:
                end = second_pass(r["End"])
            out.append(JobRecord(
                job_id=job_id, raw_id=int(r["JobIDRaw"]), submission_id=base, array_task=task if sep else None,
                partition=r["Partition"].strip(), submit=submit, eligible=eligible,
                start=start, end=end, state=(r["State"].split() or [""])[0],
                gpus=gpus, gpu_type=gtype, timelimit_s=parse_timelimit(r["Timelimit"]),
                req_cpus=int(r["ReqCPUS"]) if r["ReqCPUS"].strip().isdigit() else 0))
    return out


@dataclass(frozen=True)
class Unit:
    unit_id: str
    partition: str
    submit: dt.datetime
    eligible: Optional[dt.datetime]
    start: Optional[dt.datetime]
    wait_s: Optional[float]
    gpus: int
    gpu_type: Optional[str]
    timelimit_s: Optional[int]
    n_records: int
    is_array: bool

    @property
    def started(self) -> bool:
        return self.wait_s is not None


def _unit(uid: str, rep: JobRecord, recs: Sequence[JobRecord]) -> Unit:
    return Unit(unit_id=uid, partition=rep.partition, submit=min(r.submit for r in recs), eligible=rep.eligible,
                start=rep.start, wait_s=rep.wait_s, gpus=rep.gpus, gpu_type=rep.gpu_type,
                timelimit_s=rep.timelimit_s, n_records=len(recs), is_array=rep.array_task is not None)


def submissions(records: Iterable[JobRecord]) -> List[Unit]:
    groups: Dict[str, List[JobRecord]] = defaultdict(list)
    for r in records:
        groups[r.submission_id].append(r)
    units = []
    for sid, recs in groups.items():
        started = [r for r in recs if r.wait_s is not None]
        if started:
            rep = min(started, key=lambda r: (r.start, r.raw_id))
        else:
            rep = min(recs, key=lambda r: (r.eligible or r.submit, r.raw_id))
        units.append(_unit(sid, rep, recs))
    return sorted(units, key=lambda u: (u.submit, u.unit_id))


def every_task(records: Iterable[JobRecord]) -> List[Unit]:
    return sorted((_unit(r.job_id, r, [r]) for r in records), key=lambda u: (u.submit, u.unit_id))


def timelimit_class(seconds: Optional[int]) -> str:
    if seconds is None:
        return "unknown"
    for name, upper in TIMELIMIT_CLASSES:
        if upper is None or seconds <= upper:
            return name
    return "unknown"


def split_weeks(last_submit: dt.datetime, test_weeks: int = TEST_WEEKS) -> Dict[str, dt.datetime]:
    local = last_submit.astimezone(TZ)
    monday = (local - dt.timedelta(days=local.weekday())).date()
    test_end = dt.datetime.combine(monday, dt.time(0), tzinfo=TZ)
    test_start = dt.datetime.combine(monday - dt.timedelta(weeks=test_weeks), dt.time(0), tzinfo=TZ)
    return {"test_start": test_start, "test_end": test_end}


def period_of(t: dt.datetime, split: Dict[str, dt.datetime]) -> str:
    if t < split["test_start"]:
        return "train"
    if t < split["test_end"]:
        return "test"
    return "after"


def quantile(sorted_vals: Sequence[float], q: float) -> Optional[float]:
    if not sorted_vals:
        return None
    k = max(0, min(len(sorted_vals) - 1, int(-(-q * len(sorted_vals) // 1)) - 1))
    return sorted_vals[k]


def describe_units(units: Sequence[Unit]) -> Dict[str, object]:
    waits = sorted(u.wait_s for u in units if u.wait_s is not None)
    n = len(waits)
    by_day: Dict[dt.date, List[float]] = defaultdict(list)
    for u in units:
        if u.wait_s is not None:
            by_day[u.eligible.astimezone(TZ).date()].append(u.wait_s)
    days_p90_over_1h = sum(1 for v in by_day.values() if quantile(sorted(v), 0.9) > 3600)
    share = lambda pred: round(sum(1 for w in waits if pred(w)) / n, 4) if n else None
    q = lambda p: round(quantile(waits, p), 1) if n else None
    return {"units": len(units), "started": n, "never_started": len(units) - n,
            "share_within_10min": share(lambda w: w <= 600), "share_over_1h": share(lambda w: w > 3600),
            "share_over_6h": share(lambda w: w > 6 * 3600), "p50_s": q(0.5), "p90_s": q(0.9), "p99_s": q(0.99),
            "days_with_p90_over_1h": days_p90_over_1h, "days_with_starts": len(by_day)}


def describe(records: List[JobRecord], test_weeks: int = TEST_WEEKS) -> Dict[str, object]:
    split = split_weeks(max(r.submit for r in records), test_weeks)
    rows, class_rows = [], []
    for unit_name, units in (("submission", submissions(records)), ("task", every_task(records))):
        for period in ("all", "train", "test"):
            sel = [u for u in units if period == "all" or period_of(u.submit, split) == period]
            for part in GPU_PARTITIONS:
                d = describe_units([u for u in sel if u.partition == part])
                rows.append({"unit": unit_name, "period": period, "partition": part, **d})
                if unit_name != "submission":
                    continue
                for cls, _ in TIMELIMIT_CLASSES:
                    one_gpu = [u for u in sel if u.partition == part and u.gpus == 1
                               and timelimit_class(u.timelimit_s) == cls]
                    dd = describe_units(one_gpu)
                    class_rows.append({"period": period, "partition": part, "timelimit_class": cls,
                                       "one_gpu_submissions": dd["units"], "started": dd["started"],
                                       "p50_s": dd["p50_s"], "p90_s": dd["p90_s"],
                                       "share_over_1h": dd["share_over_1h"]})
    subs = submissions(records)
    meta = {
        "records": len(records), "submissions": len(subs),
        "array_submissions": sum(1 for u in subs if u.is_array),
        "records_in_arrays": sum(1 for r in records if r.array_task is not None),
        "first_submit": min(r.submit for r in records).isoformat(),
        "last_submit": max(r.submit for r in records).isoformat(),
        "test_start": split["test_start"].isoformat(), "test_end": split["test_end"].isoformat(),
        "test_weeks": test_weeks,
        "submissions_by_period": {p: sum(1 for u in subs if period_of(u.submit, split) == p)
                                  for p in ("train", "test", "after")},
        "records_without_gpu": sum(1 for r in records if r.gpus == 0),
        "records_never_started": sum(1 for r in records if not r.started),
        "negative_waits": sum(1 for r in records if r.wait_s is not None and r.wait_s < 0),
        "partitions": sorted({r.partition for r in records}),
        "timezone": "Europe/Warsaw (local timestamps; repeated hour of 2026-10-25: first occurrence, second when needed for order)",
    }
    return {"meta": meta, "summary": rows, "by_class": class_rows}


def write_outputs(result: Dict[str, object], out_dir: str, trace_path: str) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for name, rows in (("h3_wait_summary.csv", result["summary"]), ("h3_wait_by_class.csv", result["by_class"])):
        p = os.path.join(out_dir, name)
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        paths.append(p)
    p = os.path.join(out_dir, "h3_trace_split.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"trace": trace_path, **result["meta"]}, f, indent=2)
    paths.append(p)
    return paths


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="H3: load the sacct export and describe queue waits (Start - Eligible)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("describe")
    d.add_argument("--trace", required=True, help="pipe-separated sacct export with a header line")
    d.add_argument("--out", required=True, help="output folder")
    d.add_argument("--test-weeks", type=int, default=TEST_WEEKS)
    args = ap.parse_args(argv)
    records = load_trace(args.trace)
    result = describe(records, args.test_weeks)
    for p in write_outputs(result, args.out, args.trace):
        print(f"[+] {p}")
    m = result["meta"]
    print(f"    {m['records']} records, {m['submissions']} submissions ({m['array_submissions']} arrays); "
          f"test {m['test_start'][:10]} .. {m['test_end'][:10]}; by period {m['submissions_by_period']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
