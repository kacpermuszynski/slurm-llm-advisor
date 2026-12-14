#!/usr/bin/env python3
import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from router import sacct_trace as st

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join("router", "h3_config.json")

MODEL = "bielik-11b-v3-awq"
PROMPT_TOKENS, OUTPUT_TOKENS, CONCURRENCY = 512, 256, 32
THROUGHPUT_COL = "tok_s_c32"
TIME_FACTOR, ROUND_S = 1.5, 900
JOB_CPUS, JOB_MEM = 4, "32G"
JOB_MEM_MB = 32 * 1024
LIVE_PARTITIONS = ("gpu-m", "gpu-s")
GPU_TYPES = {
    "geforce_rtx_4090": {"partition": "gpu-m", "targets": ["glasser-4090"]},
    "rtx_pro_6000_blackwell_max_1g": {"partition": "gpu-m", "targets": ["h32-pro6000"]},
    "rtx_2080_ti": {"partition": "gpu-s", "targets": ["flip-2080ti"]},
    "rtx_2080_super": {"partition": "gpu-s", "targets": ["titan2-2080s"]},
    "rtx_2070_super": {"partition": "gpu-s", "targets": ["falcon2-2070s", "titan3-2070s"]},
}


def requested_s(tok_s: float, startup_s: float, n: int) -> int:
    return int(math.ceil(TIME_FACTOR * (startup_s + n * OUTPUT_TOKENS / tok_s) / ROUND_S) * ROUND_S)


def slurm_time(seconds: int) -> str:
    h, m = divmod(int(seconds) // 60, 60)
    return f"{h:02d}:{m:02d}:00"


def type_profiles(table_path: str, model: str = MODEL) -> Dict[str, Dict[str, Any]]:
    rows = {}
    with open(table_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["model"] == model and r["tp"] == "1" and r["fits"] == "yes":
                rows[r["target"]] = r
    out = {}
    for gtype, spec in GPU_TYPES.items():
        rs = [rows[t] for t in spec["targets"] if t in rows]
        if len(rs) != len(spec["targets"]):
            raise ValueError(f"{gtype}: no measured row for {set(spec['targets']) - set(rows)} in {table_path}")
        out[gtype] = {"partition": spec["partition"], "targets": spec["targets"],
                      "tok_s": min(float(r[THROUGHPUT_COL]) for r in rs),
                      "startup_s": max(float(r["startup_cold_s"]) for r in rs),
                      "max_model_len": {r["target"]: int(float(r["max_model_len"])) for r in rs},
                      "jobs": sorted({j for r in rs for j in r["jobs"].split()})}
    return out


def run_s(prof: Dict[str, Any], n: int) -> float:
    return prof["startup_s"] + n * OUTPUT_TOKENS / prof["tok_s"]


def arm_time_s(cfg: Dict[str, Any], gtype: Optional[str], n: int) -> int:
    profs = cfg["profiles"]
    if gtype is not None:
        p = profs[gtype]
        return requested_s(p["tok_s"], p["startup_s"], n)
    return max(requested_s(p["tok_s"], p["startup_s"], n) for p in profs.values()
               if p["partition"] in LIVE_PARTITIONS)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_config(trace_path: str, table_path: str, smoke_config_path: str) -> Dict[str, Any]:
    from router import replay as rp
    records = st.load_trace(trace_path)
    units = st.submissions(records)
    last = max(r.submit for r in records)
    fit_units = [u for u in units if u.start is None or u.start <= last]
    index = rp.StateIndex(records)
    medians = rp.busy_medians(fit_units, index, "v2")
    busy = defaultdict(list)
    for u in fit_units:
        if u.gpus == 1 and u.wait_s is not None and u.partition in LIVE_PARTITIONS and not index.gpu_free(u.partition,
                                                                                                         u.eligible):
            busy[f"{u.partition}|{st.timelimit_class(u.timelimit_s)}"].append(round(u.wait_s, 1))
    with open(smoke_config_path, encoding="utf-8") as f:
        scfg = json.load(f)
    profiles = type_profiles(table_path)
    vllm = {}
    node_target = {}
    for gtype, p in profiles.items():
        for t in p["targets"]:
            args = list(scfg["models"][MODEL].get("extra_vllm_args", [])) + list(
                scfg["targets"][t].get("extra_vllm_args", []))
            args += ["--gpu-memory-utilization", str(scfg["baseline"]["gpu_memory_utilization"]),
                     "--max-model-len", str(p["max_model_len"][t])]
            vllm[t] = args
            node_target[scfg["targets"][t]["nodelist"]] = t
    return {"schema_version": 1, "created": dt.datetime.now(st.TZ).isoformat(timespec="seconds"),
            "model": MODEL, "prompt_tokens": PROMPT_TOKENS, "output_tokens": OUTPUT_TOKENS,
            "concurrency": CONCURRENCY, "throughput_column": THROUGHPUT_COL,
            "job_cpus": JOB_CPUS, "job_mem": JOB_MEM, "time_factor": TIME_FACTOR,
            "sources": {"request_table": {"path": table_path, "sha256": sha256(table_path)},
                        "trace": {"path": trace_path, "sha256": sha256(trace_path), "records": len(records),
                                  "last_submit": last.isoformat()},
                        "smoke_config": {"path": smoke_config_path, "sha256": sha256(smoke_config_path)}},
            "p5_fit": {"rule": "router/replay.py busy_medians on all started submissions of the trace",
                       "submissions": len(fit_units),
                       "busy_medians_s": {f"{k[0]}|{k[1]}": v for k, v in sorted(medians.items())},
                       "busy_waits_s": {k: sorted(v) for k, v in sorted(busy.items())}},
            "profiles": profiles, "vllm_args": vllm, "node_target": node_target}


def load_config(path: str = CONFIG_PATH) -> Dict[str, Any]:
    with open(os.path.join(REPO_ROOT, path) if not os.path.isabs(path) else path, encoding="utf-8") as f:
        return json.load(f)


Runner = Callable[[List[str]], Tuple[int, str, str]]


def run_cmd(cmd: List[str]) -> Tuple[int, str, str]:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    return p.returncode, p.stdout, p.stderr


def _kv(line: str) -> Dict[str, str]:
    out = {}
    for tok in line.split():
        k, sep, v = tok.partition("=")
        if sep:
            out[k] = v
    return out


def _tres(s: str) -> Dict[str, str]:
    return dict(p.partition("=")[::2] for p in (s or "").split(",") if "=" in p)


def _mem_mb(s: Optional[str]) -> int:
    m = re.fullmatch(r"([\d.]+)([KMGT]?)", s or "")
    if not m:
        return 0
    return int(float(m.group(1)) * {"K": 1 / 1024, "": 1, "M": 1, "G": 1024, "T": 1024 ** 2}[m.group(2)])


BAD_NODE_STATES = ("DOWN", "DRAIN", "FAIL", "NOT_RESPONDING", "MAINT", "RESERVED", "POWER", "REBOOT", "UNKNOWN")


def parse_nodes(text: str) -> List[Dict[str, Any]]:
    nodes = []
    for line in text.splitlines():
        if not line.startswith("NodeName="):
            continue
        kv = _kv(line)
        m = re.match(r"gpu:([^:(]+):(\d+)", kv.get("Gres", ""))
        if not m:
            continue
        cfg, alloc = _tres(kv.get("CfgTRES", "")), _tres(kv.get("AllocTRES", ""))
        gpus, used = int(m.group(2)), int(alloc.get("gres/gpu", "0") or 0)
        cpus, cpus_used = int(cfg.get("cpu", kv.get("CPUTot", "0")) or 0), int(alloc.get("cpu", "0") or 0)
        mem, mem_used = _mem_mb(cfg.get("mem")), _mem_mb(alloc.get("mem"))
        state = kv.get("State", "")
        bad = any(b in state for b in BAD_NODE_STATES)
        nodes.append({"node": kv["NodeName"], "partitions": kv.get("Partitions", "").split(","), "gpu_type": m.group(1),
                      "gpus": gpus, "gpus_used": used, "cpus_free": cpus - cpus_used, "mem_free_mb": mem - mem_used,
                      "state": state,
                      "usable_free_gpus": 0 if bad or cpus - cpus_used < JOB_CPUS or mem - mem_used < JOB_MEM_MB
                      else max(0, gpus - used)})
    return nodes


def snapshot(run: Runner, clock: Callable[[], dt.datetime] = None) -> Dict[str, Any]:
    parts = ",".join(LIVE_PARTITIONS)
    _, nodes_txt, _ = run(["scontrol", "show", "node", "-o"])
    fmt = "%i|%P|%T|%b|%C|%m|%l|%M|%V|%S|%r|%N"
    _, sq_txt, _ = run(["squeue", "-h", "-p", parts, "-t", "PD,R", "-o", fmt])
    _, own_txt, _ = run(["squeue", "--me", "-h", "-o", "%i|%j|%P|%T|%b|%N"])
    nodes = [n for n in parse_nodes(nodes_txt) if set(n["partitions"]) & set(LIVE_PARTITIONS)]
    jobs = [dict(zip(("job", "partition", "state", "tres", "cpus", "mem", "timelimit", "time_used", "submit",
                      "start", "reason", "nodes"), l.split("|"))) for l in sq_txt.splitlines() if l.strip()]
    free = defaultdict(int)
    for nd in nodes:
        free[nd["gpu_type"]] += nd["usable_free_gpus"]
    pending = defaultdict(int)
    running = defaultdict(int)
    for j in jobs:
        if "gpu" not in j.get("tres", ""):
            continue
        for p in j["partition"].split(","):
            (pending if j["state"] == "PENDING" else running)[p] += 1
    own = [l.split("|") for l in own_txt.splitlines() if l.strip()]
    return {"taken_at": (clock or now)().isoformat(timespec="seconds"), "nodes": nodes, "usable_free_gpus": dict(free),
            "gpu_jobs_pending": dict(pending), "gpu_jobs_running": dict(running),
            "own_live_jobs": [o for o in own if len(o) > 1 and o[1].startswith("h3live_") and "decide" not in o[1]],
            "raw": {"squeue": sq_txt}}


def now() -> dt.datetime:
    return dt.datetime.now(st.TZ)


def p5_decide(cfg: Dict[str, Any], free: Dict[str, int], n: int) -> Dict[str, Any]:
    profs, med = cfg["profiles"], cfg["p5_fit"]["busy_medians_s"]
    est = {}
    for i, (gtype, p) in enumerate(profs.items()):
        cls = st.timelimit_class(arm_time_s(cfg, gtype, n))
        w = 0.0 if free.get(gtype, 0) > 0 else float(med.get(f"{p['partition']}|{cls}", 0.0))
        est[gtype] = {"partition": p["partition"], "class": cls, "free": free.get(gtype, 0) > 0, "est_wait_s": w,
                      "run_s": round(run_s(p, n), 1), "est_tts_s": round(w + run_s(p, n), 1), "order": i}
    choice = min(est, key=lambda g: (est[g]["est_tts_s"], est[g]["order"]))
    c = est[choice]
    others = [g for g in est if g != choice]
    free_alt = [g for g in others if est[g]["free"]]
    alt = min(free_alt or others, key=lambda g: (est[g]["est_tts_s"], est[g]["order"])) if others else None
    if c["free"]:
        p_be, be = 1.0, None
    else:
        be = est[alt]["est_tts_s"] - c["run_s"] if alt else None
        waits = cfg["p5_fit"]["busy_waits_s"].get(f"{c['partition']}|{c['class']}") or [
            w for k, v in cfg["p5_fit"]["busy_waits_s"].items() if k.startswith(c["partition"] + "|") for w in v]
        p_be = round(sum(1 for w in waits if w <= be) / len(waits), 3) if waits and be is not None else None
    return {"choice": choice, "partition": c["partition"], "estimates": est, "breakeven_vs": alt,
            "breakeven_wait_s": round(be, 1) if be is not None else None, "p_start_within_breakeven": p_be}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="P5 configuration: per-GPU-type profiles, busy-state waits and vLLM args")
    ap.add_argument("--trace", required=True)
    ap.add_argument("--request-table", default="data/h1_request_table.csv")
    ap.add_argument("--smoke-config", default="benchmarks/h1_hardware/smoke_config.json")
    ap.add_argument("--out", default=CONFIG_PATH)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    if os.path.exists(args.out) and not args.force:
        raise SystemExit(f"[!] {args.out} exists (--force)")
    cfg = build_config(args.trace, args.request_table, args.smoke_config)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    print(f"[+] {args.out}: P5 busy medians (min) " + ", ".join(
        f"{k} {v / 60:.0f}" for k, v in cfg["p5_fit"]["busy_medians_s"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
