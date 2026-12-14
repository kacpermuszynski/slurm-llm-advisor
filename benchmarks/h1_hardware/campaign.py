#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import node_order
import smoke

REPO_ROOT = smoke.REPO_ROOT
CAMPAIGN_DIR = os.path.join("results", "h1_campaign")
MANIFEST = os.path.join(CAMPAIGN_DIR, "manifest.json")
CHUNKS_DIR = os.path.join(CAMPAIGN_DIR, "chunks")
LEDGER = os.path.join(CAMPAIGN_DIR, "submitted.tsv")
DEFAULT_FEASIBILITY = os.path.join(REPO_ROOT, "data", "h1_smoke_feasibility.csv")
SCHEMA_VERSION = 1

CAMPAIGN_SEED = 20261109
CORE_PAIRS = [
    ("bielik-11b-v3-awq", "flip-2080ti"),
    ("bielik-11b-v3-awq", "glasser-4090"),
    ("bielik-11b-v3-awq", "h32-pro6000"),
]
C5_PAIRS = [
    {"id": "c5-bielik", "models": ["bielik-11b-v3", "bielik-11b-v3-awq"], "target": "h86-pro6000"},
    {"id": "c5-qwen4b-glasser", "models": ["qwen3.5-4b", "qwen3.5-4b-awq"], "target": "glasser-4090"},
    {"id": "c5-qwen4b-h32", "models": ["qwen3.5-4b", "qwen3.5-4b-awq"], "target": "h32-pro6000"},
    {"id": "c5-qwen9b-glasser", "models": ["qwen3.5-9b", "qwen3.5-9b-awq-cyankiwi"], "target": "glasser-4090"},
]
CORE_REPEATS = 3
C5_REPEATS = 3
PROFILE_REPEATS = 1

BASE_CORES = 8
CORES_GRID = [1, 2, 4, 8, 16]
CONCURRENCIES = [1, 8, 32, 128]
BASE_CONCURRENCY = 32
LENGTHS = {"short": (256, 128), "medium": (512, 256), "long": (2048, 512)}
BASE_LENGTH = "medium"
GMU_SWEEP = [0.80, 0.95]
MAX_LEN_SWEEP = [2048, 8192]
MEMORY_CONCURRENCIES = [32, 128]
BINDING_TARGETS = {"flip-2080ti", "h32-pro6000"}
BINDINGS = ["local", "remote"]
BINDING_CORES = [2, 8]
BINDING_CONCURRENCIES = [1, 32]
BINDING_ALLOC_CPUS = 16
TP2_TARGETS = {"glasser-4090"}
TP2_CORES = [2, 8, 16]
TP2_CONCURRENCIES = [1, 32]
TP2_TIER = [
    {"model": "qwen3.5-4b", "target": "titan2-2080s", "max_num_seqs": 64,
     "compare": ["glasser-4090", "h32-pro6000"]},
    {"model": "qwen3.5-9b-awq-cyankiwi", "target": "titan2-2080s", "max_num_seqs": 64,
     "compare": ["glasser-4090", "h32-pro6000"]},
    {"model": "bielik-11b-v3", "target": "glasser-4090", "max_num_seqs": None,
     "compare": ["h86-pro6000"]},
]
TP2_TIER_REPEATS = 1
EST_RESTART_TP2_MIN = 10.0
MAKESPAN_BATCH_N = 1000
MAKESPAN_REPEATS = (1,)

MEASURE_S = 180
MIN_COMPLETED = 30
MAX_MEASURE_S = 600
P95_MIN_REQUESTS = 200
WARMUP_REQUESTS = 4

EST_RESTART_MIN = 4.0
EST_CELL_OVERHEAD_MIN = 0.25
EST_BATCH_MIN = 10.0
CHUNK_MAX_MIN = 180
JOB_TIME_FACTOR = 1.5
JOB_TIME_MARGIN_MIN = 10

KIND_CLAIMS = {
    "baseline": ["C1", "C2", "C4", "H3"], "length": ["H3"], "memory": ["C4"], "grid": ["C1", "C2"],
    "binding": ["C3"], "tp2": ["C1"], "makespan": ["makespan"], "c5": ["C5"], "profile": ["H3"],
    "tp2tier": ["D10", "H3"],
}

FACTOR_KEYS = ["model", "target", "tp", "cores", "binding", "gmu", "max_model_len", "max_num_seqs",
               "concurrency", "length", "n_requests"]
SETUP_KEYS = ["model", "target", "tp", "cores", "binding", "gmu", "max_model_len", "max_num_seqs"]
V2_FACTOR_KEYS = ["prefix_caching", "workload"]
V2_SETUP_KEYS = ["prefix_caching"]


CAMPAIGN_VLLM = "0.32.0"


def load_feasibility(path: Optional[str], vllm_version: str = CAMPAIGN_VLLM) -> Dict[Tuple[str, str], Dict[str, Any]]:
    if not path or not os.path.isfile(path):
        return {}
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("status") == "ok" and not r.get("excluded")
                and r.get("vllm_version", vllm_version) == vllm_version]
    for r in sorted(rows, key=lambda r: _int_or_none(r.get("slurm_job_id")) or 0):
        out[(r["model_key"], r["target"])] = r
    return out


def _int_or_none(v: Any) -> Optional[int]:
    try:
        return int(float(v)) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def pair_overrides(feas: Dict[Tuple[str, str], Dict[str, Any]], model: str, target: str, base_len: int) -> Dict[str, Any]:
    r = feas.get((model, target), {})
    return {"max_model_len": _int_or_none(r.get("max_model_len_limit")) or base_len,
            "max_num_seqs": _int_or_none(r.get("max_num_seqs_limit"))}


def cell_id(cell: Dict[str, Any]) -> str:
    factors = {k: cell.get(k) for k in FACTOR_KEYS + ["repeat"]}
    factors.update({k: cell[k] for k in V2_FACTOR_KEYS if k in cell})
    key = json.dumps(factors, sort_keys=True)
    return f"{cell['model']}__{cell['target']}__r{cell['repeat']}__{hashlib.sha1(key.encode()).hexdigest()[:8]}"


def setup_key(cell: Dict[str, Any]) -> str:
    return "|".join([f"{k}={cell.get(k)}" for k in SETUP_KEYS] + [f"{k}={cell[k]}" for k in V2_SETUP_KEYS if k in cell])


def build_manifest(cfg: Dict[str, Any], feas: Dict[Tuple[str, str], Dict[str, Any]],
                   seed: int = CAMPAIGN_SEED) -> Dict[str, Any]:
    base = cfg["baseline"]
    cells: Dict[str, Dict[str, Any]] = {}

    def add(kind: str, group: str, model: str, target: str, repeat: int, **f):
        ov = pair_overrides(feas, model, target, base["max_model_len"])
        c = {"model": model, "target": target, "repeat": repeat, "group": group,
             "tp": f.get("tp", 1), "cores": f.get("cores", BASE_CORES), "binding": f.get("binding", "none"),
             "gmu": f.get("gmu", base["gpu_memory_utilization"]),
             "max_model_len": f.get("max_model_len", ov["max_model_len"]),
             "max_num_seqs": f["max_num_seqs"] if f.get("max_num_seqs") else ov["max_num_seqs"],
             "concurrency": f.get("concurrency", BASE_CONCURRENCY), "length": f.get("length", BASE_LENGTH),
             "n_requests": f.get("n_requests")}
        c["prompt_tokens"], c["output_tokens"] = LENGTHS[c["length"]]
        cid = cell_id(c)
        if cid in cells:
            cells[cid]["kinds"] = sorted(set(cells[cid]["kinds"]) | {kind})
            return
        c["cell_id"], c["kinds"], c["setup_key"] = cid, [kind], setup_key(c)
        cells[cid] = c

    for model, target in CORE_PAIRS:
        g = f"core-{model}-{target}"
        for r in range(1, CORE_REPEATS + 1):
            for conc in CONCURRENCIES:
                add("baseline", g, model, target, r, concurrency=conc)
            for ln in LENGTHS:
                if ln != BASE_LENGTH:
                    add("length", g, model, target, r, length=ln)
            for conc in MEMORY_CONCURRENCIES:
                for gmu in GMU_SWEEP:
                    add("memory", g, model, target, r, gmu=gmu, concurrency=conc)
                for ml in MAX_LEN_SWEEP:
                    add("memory", g, model, target, r, max_model_len=ml, concurrency=conc)
            for cores in CORES_GRID:
                for conc in CONCURRENCIES:
                    add("grid", g, model, target, r, cores=cores, concurrency=conc)
            if target in BINDING_TARGETS:
                for b in BINDINGS:
                    for cores in BINDING_CORES:
                        for conc in BINDING_CONCURRENCIES:
                            add("binding", g, model, target, r, binding=b, cores=cores, concurrency=conc)
            if target in TP2_TARGETS:
                for cores in TP2_CORES:
                    for conc in TP2_CONCURRENCIES:
                        add("tp2", g, model, target, r, tp=2, cores=cores, concurrency=conc)
            if r in MAKESPAN_REPEATS:
                add("makespan", g, model, target, r, n_requests=MAKESPAN_BATCH_N)

    for pair in C5_PAIRS:
        for r in range(1, C5_REPEATS + 1):
            for model in pair["models"]:
                for conc in CONCURRENCIES:
                    add("c5", pair["id"], model, pair["target"], r, concurrency=conc)

    for t2 in TP2_TIER:
        for r in range(1, TP2_TIER_REPEATS + 1):
            for conc in CONCURRENCIES:
                add("tp2tier", f"d10-{t2['model']}-{t2['target']}", t2["model"], t2["target"], r, tp=2,
                    concurrency=conc, max_num_seqs=t2["max_num_seqs"])

    core = set(CORE_PAIRS)
    if feas:
        profile_pairs = sorted(k for k in feas if k not in core and k[0] in cfg["models"] and k[1] in cfg["targets"])
        source = "smoke feasibility CSV (status ok)"
    else:
        profile_pairs = sorted((p["model"], p["target"]) for p in smoke.plan_pairs(cfg)
                               if p["attempt"] and (p["model"], p["target"]) not in core)
        source = "smoke plan (NOT confirmed feasible: run smoke.py collect first)"
    c5_group = {(m, pr["target"]): pr["id"] for pr in C5_PAIRS for m in pr["models"]}
    for model, target in profile_pairs:
        g = c5_group.get((model, target), f"profile-{model}-{target}")
        for r in range(1, PROFILE_REPEATS + 1):
            for conc in CONCURRENCIES:
                add("profile", g, model, target, r, concurrency=conc)
            for ln in LENGTHS:
                if ln != BASE_LENGTH:
                    add("profile", g, model, target, r, length=ln)

    out = sorted(cells.values(), key=lambda c: c["cell_id"])
    for c in out:
        c["claims"] = sorted({cl for k in c["kinds"] for cl in KIND_CLAIMS[k]})
    return {"schema_version": SCHEMA_VERSION, "seed": seed, "created": dt.datetime.now().isoformat(timespec="seconds"),
            "profile_source": source, "feasibility_rows": len(feas), "cells": out}


def restart_min(feas: Dict[Tuple[str, str], Dict[str, Any]], model: str, target: str) -> float:
    s = feas.get((model, target), {}).get("startup_s")
    try:
        return max(float(s) / 60.0, 1.0) if s not in (None, "") else EST_RESTART_MIN
    except ValueError:
        return EST_RESTART_MIN


def cell_min(cell: Dict[str, Any], feas: Dict[Tuple[str, str], Dict[str, Any]]) -> float:
    if cell.get("n_requests"):
        tput = feas.get((cell["model"], cell["target"]), {}).get("throughput_tok_s")
        try:
            return cell["n_requests"] * cell["output_tokens"] / float(tput) / 60.0 + EST_CELL_OVERHEAD_MIN
        except (TypeError, ValueError, ZeroDivisionError):
            return EST_BATCH_MIN
    return MEASURE_S / 60.0 + EST_CELL_OVERHEAD_MIN


def _rng(seed: int, *parts: Any) -> random.Random:
    return random.Random(int(hashlib.sha1(f"{seed}|{'|'.join(map(str, parts))}".encode()).hexdigest()[:12], 16))


def build_chunks(manifest: Dict[str, Any], cfg: Dict[str, Any], feas: Dict[Tuple[str, str], Dict[str, Any]],
                 max_min: float = CHUNK_MAX_MIN) -> List[Dict[str, Any]]:
    seed = manifest["seed"]
    groups: Dict[Tuple[str, str, int, int], List[Dict[str, Any]]] = {}
    for c in manifest["cells"]:
        groups.setdefault((c["group"], c["target"], c["repeat"], c["tp"]), []).append(c)
    chunks = []
    for (group, target, repeat, tp), cells in sorted(groups.items()):
        by_setup: Dict[str, List[Dict[str, Any]]] = {}
        for c in cells:
            by_setup.setdefault(c["setup_key"], []).append(c)
        rng = _rng(seed, group, target, repeat, tp)
        keys = sorted(by_setup)
        rng.shuffle(keys)
        starts = []
        for k in keys:
            sc = sorted(by_setup[k], key=lambda c: c["cell_id"])
            rng.shuffle(sc)
            rs = restart_min(feas, sc[0]["model"], target)
            if tp > 1 and (sc[0]["model"], target) not in feas:
                rs = max(rs, EST_RESTART_TP2_MIN)
            part: List[Dict[str, Any]] = []
            for c in sc:
                if part and rs + sum(cell_min(x, feas) for x in part) + cell_min(c, feas) > max_min:
                    starts.append((k, part, rs + sum(cell_min(x, feas) for x in part)))
                    part = []
                part.append(c)
            starts.append((k, part, rs + sum(cell_min(x, feas) for x in part)))
        packed: List[List[Tuple[str, List[Dict[str, Any]], float]]] = [[]]
        for st in starts:
            if packed[-1] and sum(s[2] for s in packed[-1]) + st[2] > max_min:
                packed.append([])
            packed[-1].append(st)
        for i, job in enumerate(packed, 1):
            chunks.append(make_chunk(cfg, group, target, repeat, tp, i, job, seed))
    return chunks


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", s)


def make_chunk(cfg: Dict[str, Any], group: str, target: str, repeat: int, tp: int, idx: int,
               starts: List[Tuple[str, List[Dict[str, Any]], float]], seed: int, suffix: str = "") -> Dict[str, Any]:
    est = sum(s[2] for s in starts)
    setups = []
    for k, cells, m in starts:
        c0 = cells[0]
        setups.append({"setup_key": k, "model": c0["model"], "tp": c0["tp"], "cores": c0["cores"],
                       "binding": c0["binding"], "gmu": c0["gmu"], "max_model_len": c0["max_model_len"],
                       "max_num_seqs": c0["max_num_seqs"],
                       "vllm_args": vllm_args(cfg, c0), "est_min": round(m, 1), "cells": cells})
    alloc = max([s["cores"] for s in setups] + [BINDING_ALLOC_CPUS if any(s["binding"] != "none" for s in setups) else 0])
    spread = any(s["binding"] != "none" for s in setups)
    return {"chunk_id": _safe(f"{group}__r{repeat}__tp{tp}__{idx:02d}{suffix}"), "group": group, "target": target,
            "repeat": repeat, "tp": tp, "alloc_cpus": alloc, "spread_sockets": spread, "est_min": round(est, 1),
            "time_limit": slurm_time(est), "seed": seed, "setups": setups}


def vllm_args(cfg: Dict[str, Any], c: Dict[str, Any]) -> List[str]:
    args = smoke.vllm_args_for(cfg, c["model"], c["target"])
    args += ["--gpu-memory-utilization", str(c["gmu"]), "--max-model-len", str(c["max_model_len"])]
    if c.get("max_num_seqs") and "--max-num-seqs" not in args:
        args += ["--max-num-seqs", str(c["max_num_seqs"])]
    elif c.get("max_num_seqs") and c["tp"] > 1:
        args[args.index("--max-num-seqs") + 1] = str(c["max_num_seqs"])
    if c["tp"] > 1:
        args += ["--tensor-parallel-size", str(c["tp"])]
    if c.get("prefix_caching") is False:
        args += ["--no-enable-prefix-caching"]
    return args


def slurm_time(est_min: float) -> str:
    total = int(est_min * JOB_TIME_FACTOR + JOB_TIME_MARGIN_MIN + 0.999)
    return f"{total // 60:02d}:{total % 60:02d}:00"


def gres_for(target: Dict[str, Any], tp: int) -> str:
    return re.sub(r":\d+$", f":{tp}", target["gres"])


def estimate(chunks: List[Dict[str, Any]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for ch in chunks:
        out[ch["target"]] = out.get(ch["target"], 0.0) + ch["est_min"] * ch["tp"] / 60.0
    return out


def alloc_flags(chunk: Dict[str, Any]) -> List[str]:
    if chunk.get("spread_sockets"):
        return ["--ntasks=2", "--ntasks-per-socket=1", f"--cpus-per-task={chunk['alloc_cpus'] // 2}"]
    return [f"--cpus-per-task={chunk['alloc_cpus']}"]


def sbatch_command(cfg: Dict[str, Any], chunk: Dict[str, Any], chunk_path: str,
                   after: Optional[List[str]] = None) -> List[str]:
    t = cfg["targets"][chunk["target"]]
    dep = [f"--dependency=afterany:{':'.join(after)}"] if after else []
    return ["sbatch", *dep, f"--partition={t['partition']}", f"--nodelist={t['nodelist']}", f"--gres={gres_for(t, chunk['tp'])}",
            f"--mem={t['mem']}", *alloc_flags(chunk), f"--time={chunk['time_limit']}",
            f"--job-name=h1camp_{chunk['chunk_id']}", "slurm/h1_campaign.sbatch", chunk_path]


def write_chunks(chunks: List[Dict[str, Any]], out_dir: str) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for ch in chunks:
        p = os.path.join(out_dir, ch["chunk_id"] + ".json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(ch, f, indent=1)
        paths.append(p)
    return paths


def load_chunks(chunks_dir: str) -> List[Tuple[str, Dict[str, Any]]]:
    out = []
    if os.path.isdir(chunks_dir):
        for name in sorted(os.listdir(chunks_dir)):
            if name.endswith(".json"):
                p = os.path.join(chunks_dir, name)
                with open(p, encoding="utf-8") as f:
                    out.append((p, json.load(f)))
    return out


def squeue_names() -> Optional[List[str]]:
    try:
        res = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-O", "Name:200"],
                             capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return [l.strip() for l in res.stdout.splitlines() if l.strip()] if res.returncode == 0 else None


def submit_problems(cfg: Dict[str, Any], chunk: Dict[str, Any], active: Optional[List[str]]) -> List[str]:
    p = []
    if active is None:
        p.append("cannot read squeue (refusing, to avoid duplicates)")
    elif f"h1camp_{chunk['chunk_id']}" in active:
        p.append("already queued/running")
    for m in sorted({s["model"] for s in chunk["setups"]}):
        if not os.path.isdir(smoke.resolve_model(cfg, m)):
            p.append(f"weights of {m} not downloaded (smoke.py download {m})")
    if chunk["target"] not in cfg["targets"] or not cfg["targets"][chunk["target"]].get("enabled", True):
        p.append(f"target {chunk['target']} disabled")
    return p


def _filter(chunks: List[Tuple[str, Dict[str, Any]]], args) -> List[Tuple[str, Dict[str, Any]]]:
    out = []
    for p, ch in chunks:
        models = {s["model"] for s in ch["setups"]}
        if args.repeat and ch["repeat"] not in args.repeat:
            continue
        if args.targets and ch["target"] not in args.targets:
            continue
        if args.models and not models & set(args.models):
            continue
        if args.chunks and ch["chunk_id"] not in args.chunks:
            continue
        out.append((p, ch))
    return out


def do_submit(cfg: Dict[str, Any], selected: List[Tuple[str, Dict[str, Any]]], manifest: Dict[str, Any], args,
              run=subprocess.run) -> int:
    live = bool(args.yes) and not args.test_only
    active = squeue_names() if (live or args.test_only) else []
    queue: Optional[List[node_order.Job]] = None
    if (live or args.test_only) and not getattr(args, "no_node_order", False):
        queue = node_order.squeue_jobs()
        if queue is None:
            print("[!] cannot read squeue: refusing (node order); --no-node-order to skip it")
            return 1
    n = 0
    for path, ch in selected:
        node = cfg["targets"][ch["target"]]["nodelist"]
        by_node = node_order.wait_for(node, int(ch.get("tp", 1)), queue) if queue is not None else []
        cmd = sbatch_command(cfg, ch, path, by_node or None)
        problems = submit_problems(cfg, ch, active) if live or args.test_only else []
        if problems:
            print(f"[skip] {ch['chunk_id']}: " + "; ".join(problems))
            continue
        if args.test_only:
            res = run(smoke.with_test_only(cmd), capture_output=True, text=True)
            print(f"{ch['chunk_id']:<60} {smoke.test_only_estimate(res.stderr + res.stdout)}")
            continue
        if not live:
            print(" ".join(cmd))
            n += 1
            continue
        res = run(cmd, capture_output=True, text=True)
        out = (res.stdout or res.stderr).strip()
        print(f"{ch['chunk_id']:<60} {out}")
        job = out.split()[-1] if res.returncode == 0 and out else ""
        if queue is not None and job:
            node_order.record(queue, job, node, int(ch.get("tp", 1)))
        os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
        with open(LEDGER, "a", encoding="utf-8") as f:
            f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\t{job}\t{ch['chunk_id']}\t{res.returncode}\n")
        n += 1
    if not live:
        print(f"\n({'test only' if args.test_only else 'dry run'}: {len(selected)} chunks; nothing submitted. Add --yes to submit)")
    return 0


def load_results(campaign_dir: str) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    if not os.path.isdir(campaign_dir):
        return out
    for run_dir in sorted(os.listdir(campaign_dir)):
        cdir = os.path.join(campaign_dir, run_dir, "cells")
        if not os.path.isdir(cdir):
            continue
        for name in sorted(os.listdir(cdir)):
            if name.endswith(".json"):
                with open(os.path.join(cdir, name), encoding="utf-8") as f:
                    r = json.load(f)
                out.setdefault(r.get("cell_id", name[:-5]), []).append(r)
    return out


def submitted_chunks(ledger: str) -> set:
    s = set()
    if os.path.isfile(ledger):
        with open(ledger, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 4 and parts[3] == "0":
                    s.add(parts[2])
    return s


def cell_states(manifest: Dict[str, Any], chunks: List[Tuple[str, Dict[str, Any]]],
                results: Dict[str, List[Dict[str, Any]]], submitted: set, active: List[str]) -> Dict[str, str]:
    chunks_of: Dict[str, List[str]] = {}
    for _, ch in chunks:
        for st in ch["setups"]:
            for c in st["cells"]:
                chunks_of.setdefault(c["cell_id"], []).append(ch["chunk_id"])
    act = {n[len("h1camp_"):] for n in active if n.startswith("h1camp_")}
    out = {}
    for c in manifest["cells"]:
        cid = c["cell_id"]
        rs, chs = results.get(cid, []), chunks_of.get(cid, [])
        if any(r.get("status") == "ok" for r in rs):
            out[cid] = "ok"
        elif any(ch in act for ch in chs):
            out[cid] = "queued"
        elif rs:
            out[cid] = "failed"
        elif any(ch in submitted for ch in chs):
            out[cid] = "missing"
        else:
            out[cid] = "pending"
    return out


def binding_srun_flags(binding: str, cores: int, allowed: Iterable[int], node_cpus: Dict[int, List[int]],
                       gpu_node: Optional[int], siblings: Optional[Dict[int, List[int]]] = None) -> Tuple[List[str], str]:
    if binding == "none":
        return [], ""
    if gpu_node is None or len(node_cpus) < 2:
        return [], f"binding {binding} needs >= 2 NUMA nodes and a known GPU NUMA node"
    nodes = sorted(node_cpus)
    want = gpu_node if binding == "local" else next(n for n in nodes if n != gpu_node)
    mine = [c for c in sorted(allowed) if c in set(node_cpus[want])]
    if len(mine) < cores:
        return [], f"allocation has {len(mine)} CPUs on NUMA node {want}, {cores} needed"
    chosen: List[int] = []
    for c in mine:
        if c in chosen:
            continue
        group = [x for x in (siblings or {}).get(c, [c]) if x in mine and x not in chosen] or [c]
        chosen += group[: cores - len(chosen)]
        if len(chosen) >= cores:
            break
    mask = sum(1 << c for c in chosen)
    return [f"--cpu-bind=mask_cpu:{mask:#x}", f"--mem-bind=map_mem:{want}"], ""


def server_srun_args(setup: Dict[str, Any], allowed: List[int], node_cpus: Dict[int, List[int]],
                     gpu_node: Optional[int], siblings: Optional[Dict[int, List[int]]] = None) -> Tuple[List[str], str]:
    common = ["--ntasks=1", f"--gres=gpu:{setup['tp']}", "--mem=0"]
    if setup["binding"] == "none":
        return ["--exact", f"--cpus-per-task={setup['cores']}"] + common, ""
    flags, problem = binding_srun_flags(setup["binding"], setup["cores"], allowed, node_cpus, gpu_node, siblings)
    if problem:
        return [], problem
    return [f"--cpus-per-task={len(allowed)}"] + common + flags, ""


def cpu_siblings() -> Dict[int, List[int]]:
    out: Dict[int, List[int]] = {}
    base = "/sys/devices/system/cpu"
    for d in os.listdir(base) if os.path.isdir(base) else []:
        path = os.path.join(base, d, "topology", "thread_siblings_list")
        if re.fullmatch(r"cpu\d+", d) and os.path.isfile(path):
            with open(path) as f:
                out[int(d[3:])] = _cpulist(f.read())
    return out


def _cpulist(s: str) -> List[int]:
    out: List[int] = []
    for part in s.strip().split(","):
        if "-" in part:
            a, b = part.split("-")
            out += range(int(a), int(b) + 1)
        elif part:
            out.append(int(part))
    return out


def numa_topology() -> Tuple[Dict[int, List[int]], Optional[int]]:
    nodes: Dict[int, List[int]] = {}
    base = "/sys/devices/system/node"
    if os.path.isdir(base):
        for d in os.listdir(base):
            if re.fullmatch(r"node\d+", d):
                with open(os.path.join(base, d, "cpulist")) as f:
                    nodes[int(d[4:])] = _cpulist(f.read())
    gpu_node = None
    try:
        bus = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader", "-i", "0"],
                             capture_output=True, text=True, timeout=30).stdout.strip().lower()
        bus = re.sub(r"^0000(\w{4}):", r"\1:", bus)
        with open(f"/sys/bus/pci/devices/{bus}/numa_node") as f:
            v = int(f.read().strip())
            gpu_node = v if v >= 0 else None
    except Exception:
        pass
    return nodes, gpu_node


def _chunk_text(ch: Dict[str, Any]) -> str:
    return ch.get("text") or (ch.get("delta") or {}).get("content") or ""


def parse_sse(lines: Iterable[bytes], t_start: float, clock=time.monotonic, keep_text: bool = False) -> Dict[str, Any]:
    ttft, usage, parts, finish = None, {}, [], None
    for raw in lines:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        obj = json.loads(data)
        texts = [_chunk_text(ch) for ch in obj.get("choices", [])]
        if ttft is None and any(texts):
            ttft = clock() - t_start
        if keep_text:
            parts += texts
            finish = next((ch.get("finish_reason") for ch in obj.get("choices", []) if ch.get("finish_reason")), finish)
        if obj.get("usage"):
            usage = obj["usage"]
    out = {"ttft_s": ttft, "end": clock(), "prompt_tokens": usage.get("prompt_tokens", 0),
           "completion_tokens": usage.get("completion_tokens", 0)}
    if keep_text:
        out.update(text="".join(parts), finish_reason=finish)
    return out


def _stream_request(url: str, payload: Dict[str, Any], timeout: float, keep_text: bool = False) -> Dict[str, Any]:
    import urllib.request
    body = dict(payload, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = parse_sse(r, t0, keep_text=keep_text)
    out["start"] = t0
    return out


def _pct(xs: List[float], q: float) -> Optional[float]:
    if not xs:
        return None
    s = sorted(xs)
    return round(s[min(len(s) - 1, int(q * len(s)))], 4)


def summarize(done: List[Dict[str, Any]], errors: List[str], t0: float) -> Dict[str, Any]:
    if not done:
        return {"completed_requests": 0, "failed_requests": len(errors), "errors_sample": errors[:5]}
    t_end = max(d["end"] for d in done)
    ttft = [d["ttft_s"] for d in done if d["ttft_s"] is not None]
    tpot = [(d["end"] - d["start"] - d["ttft_s"]) / (d["completion_tokens"] - 1)
            for d in done if d["ttft_s"] is not None and d["completion_tokens"] > 1]
    n = len(done)
    return {
        "throughput_tok_s": round(sum(d["completion_tokens"] for d in done) / (t_end - t0), 2),
        "measured_s": round(t_end - t0, 2), "completed_requests": n, "failed_requests": len(errors),
        "mean_prompt_tokens": round(sum(d["prompt_tokens"] for d in done) / n, 1),
        "mean_completion_tokens": round(sum(d["completion_tokens"] for d in done) / n, 1),
        "ttft_median_s": _pct(ttft, 0.5), "tpot_median_s": _pct(tpot, 0.5),
        "ttft_p95_s": _pct(ttft, 0.95) if n >= P95_MIN_REQUESTS else None,
        "tpot_p95_s": _pct(tpot, 0.95) if n >= P95_MIN_REQUESTS else None,
        "errors_sample": errors[:5],
    }


def load_workload(path: str) -> List[Dict[str, Any]]:
    recs = []
    with open(os.path.expanduser(path), encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue
            r = json.loads(line)
            if ("prompt" in r) == ("messages" in r) or not isinstance(r.get("max_tokens"), int):
                raise ValueError(f"{path}:{n}: needs exactly one of prompt / messages, and an integer max_tokens")
            r.setdefault("id", str(n))
            recs.append(r)
    if not recs:
        raise ValueError(f"{path}: empty workload")
    if len({r["id"] for r in recs}) != len(recs):
        raise ValueError(f"{path}: duplicate ids")
    return recs


def workload_payload(model: str, rec: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    body: Dict[str, Any] = {"model": model, "max_tokens": rec["max_tokens"], "temperature": 0.0}
    if "messages" in rec:
        body["messages"] = rec["messages"]
        path = "/v1/chat/completions"
    else:
        body["prompt"] = rec["prompt"]
        path = "/v1/completions"
    body.update(rec.get("extra", {}))
    return path, body


def measure_workload(server_url: str, model: str, cell: Dict[str, Any], request=_stream_request,
                     outputs_path: Optional[str] = None) -> Dict[str, Any]:
    recs = load_workload(cell["workload"])
    base = server_url.rstrip("/")
    done: List[Dict[str, Any]] = []
    errors: List[str] = []
    lock = threading.Lock()
    queue = list(enumerate(recs))
    timeout_s = float(cell.get("request_timeout_s") or 3600)
    t0 = time.monotonic()

    def worker():
        while True:
            with lock:
                if not queue:
                    return
                i, rec = queue.pop(0)
            path, body = workload_payload(model, rec)
            try:
                d = request(base + path, body, timeout_s, keep_text=True)
                d.update(id=rec["id"], order=i)
                with lock:
                    done.append(d)
            except Exception as e:
                with lock:
                    errors.append(f"{rec['id']}: {type(e).__name__}: {e}"[:200])

    workers = cell.get("concurrency") or len(recs)
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    out = summarize(done, errors, t0)
    out.update(batch_wall_s=round(time.monotonic() - t0, 2), workload_records=len(recs), client_workers=workers,
               truncated_outputs=sum(1 for d in done if d.get("finish_reason") == "length"))
    out["generation_s"] = out["batch_wall_s"]
    if outputs_path:
        with open(outputs_path, "w", encoding="utf-8") as f:
            for d in sorted(done, key=lambda x: x["order"]):
                f.write(json.dumps({k: d.get(k) for k in ("id", "text", "finish_reason", "prompt_tokens",
                                                          "completion_tokens", "ttft_s")}, ensure_ascii=False) + "\n")
    return out


def quant_kernel(log_text: str) -> Optional[str]:
    m = re.search(r"Using (\w*(?:Linear)?Kernel\w*)", log_text or "")
    return m.group(1) if m else None


def measure_cell(server_url: str, model: str, cell: Dict[str, Any], request=_stream_request) -> Dict[str, Any]:
    url = server_url.rstrip("/") + "/v1/completions"

    def payload() -> Dict[str, Any]:
        return {"model": model, "prompt": smoke.make_prompt(cell["prompt_tokens"]), "max_tokens": cell["output_tokens"],
                "temperature": 0.0, "ignore_eos": True}

    for _ in range(WARMUP_REQUESTS):
        request(url, payload(), 900)
    done: List[Dict[str, Any]] = []
    errors: List[str] = []
    lock = threading.Lock()
    n_total = cell.get("n_requests")
    issued = [0]
    t0 = time.monotonic()

    def more() -> bool:
        with lock:
            if n_total:
                if issued[0] >= n_total:
                    return False
                issued[0] += 1
                return True
            el = time.monotonic() - t0
            return el < MAX_MEASURE_S and (el < MEASURE_S or len(done) < MIN_COMPLETED)

    def worker():
        while more():
            try:
                d = request(url, payload(), 900)
                with lock:
                    done.append(d)
            except Exception as e:
                with lock:
                    errors.append(f"{type(e).__name__}: {e}"[:200])

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(cell["concurrency"])]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    out = summarize(done, errors, t0)
    if n_total:
        out["batch_wall_s"] = round(time.monotonic() - t0, 2)
    return out


def parse_preemptions(metrics_text: str) -> Optional[int]:
    values = [float(v) for v in re.findall(r"^vllm:num_preemptions_total(?:\{[^}]*\})?\s+(\S+)", metrics_text, flags=re.M)]
    return int(sum(values)) if values else None


def preemption_count(server_url: str) -> Optional[int]:
    import urllib.request
    try:
        with urllib.request.urlopen(server_url.rstrip("/") + "/metrics", timeout=30) as r:
            return parse_preemptions(r.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def _segment_stats(log_path: str, offset: int) -> Dict[str, Any]:
    if not log_path or not os.path.isfile(log_path):
        return {}
    with open(log_path, encoding="utf-8", errors="replace") as f:
        f.seek(offset)
        seg = f.read()
    p = smoke.parse_vllm_log(seg)
    out = {k: p[k] for k in ("running_reqs_median", "running_reqs_max") if k in p}
    out["preemption_log_lines"] = len(re.findall(r"preempt", seg, flags=re.I))
    return out


def cmd_setup_info(args) -> int:
    with open(args.chunk, encoding="utf-8") as f:
        ch = json.load(f)
    s = ch["setups"][args.index]
    if args.field == "srun":
        args_, problem = server_srun_args(s, sorted(os.sched_getaffinity(0)), *numa_topology(), cpu_siblings())
        if problem:
            print(f"BINDING_INFEASIBLE: {problem}", file=sys.stderr)
            return 3
        for a in args_:
            print(a)
        return 0
    if args.field == "count":
        print(len(ch["setups"]))
    elif args.field == "vllm":
        for a in s["vllm_args"]:
            print(a)
    elif args.field == "cache":
        print(hashlib.md5("\n".join(s["vllm_args"]).encode()).hexdigest()[:8])
    elif args.field == "summary":
        print(f"{s['model']} cores={s['cores']} binding={s['binding']} tp={s['tp']} gmu={s['gmu']} "
              f"len={s['max_model_len']} cells={len(s['cells'])}")
    return 0


def cmd_measure(args) -> int:
    with open(args.chunk, encoding="utf-8") as f:
        ch = json.load(f)
    s = ch["setups"][args.index]
    cfg = smoke.load_config(args.config)
    log_text = ""
    if args.vllm_log and os.path.isfile(args.vllm_log):
        with open(args.vllm_log, encoding="utf-8", errors="replace") as f:
            log_text = f.read()
    common = {"schema_version": SCHEMA_VERSION, "chunk_id": ch["chunk_id"], "setup_index": args.index,
              "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""), "node": os.uname().nodename.split(".")[0],
              "startup_s": args.startup_s, "server_state": args.server_state, "vllm_args": " ".join(s["vllm_args"]),
              "srun_flags": args.srun_flags, "deployed_revision": smoke._deployed_revision(),
              "repo": cfg["models"][s["model"]].get("repo", ""), "precision": cfg["models"][s["model"]].get("precision", "")}
    common.update(smoke._versions())
    common.update(smoke.parse_vllm_log(log_text))
    kernel = quant_kernel(log_text)
    if kernel:
        common["quant_kernel"] = kernel
    os.makedirs(args.out_dir, exist_ok=True)
    for c in s["cells"]:
        r = dict(common, **{k: v for k, v in c.items() if k != "setup_key"},
                 timestamp=dt.datetime.now().isoformat(timespec="seconds"))
        if args.server_state != "up":
            status, reason = smoke.classify_failure(log_text) if log_text else ("error", "no vLLM log")
            if args.server_state == "binding_infeasible":
                status, reason = "binding_infeasible", args.reason or ""
            elif args.server_state == "skipped":
                status, reason = "skipped", args.reason or "fail-fast: earlier server starts in this job failed"
            elif args.server_state == "timeout" and status == "error":
                status, reason = "start_timeout", f"server not healthy after {args.startup_s}s"
            r.update(status=status, reason=reason)
        else:
            offset = os.path.getsize(args.vllm_log) if args.vllm_log and os.path.isfile(args.vllm_log) else 0
            preempted_before = preemption_count(args.server_url)
            t_start = dt.datetime.now()
            try:
                if c.get("workload"):
                    m = measure_workload(args.server_url, s["model"], c,
                                         outputs_path=os.path.join(args.out_dir, c["cell_id"] + ".outputs.jsonl"))
                    if args.startup_s is not None and m.get("generation_s"):
                        m["startup_share"] = round(args.startup_s / (args.startup_s + m["generation_s"]), 4)
                else:
                    m = measure_cell(args.server_url, s["model"], c)
                ok = m.get("completed_requests", 0) >= (1 if c.get("n_requests") or c.get("workload") else MIN_COMPLETED) \
                    and m.get("failed_requests", 0) == 0
                r.update(m, status="ok" if ok else "requests_failed",
                         reason="" if ok else "; ".join(m.get("errors_sample", []))[:300])
                if not ok:
                    r.update(smoke.load_failure(args.vllm_log))
            except Exception as e:
                r.update(status="requests_failed", reason=f"{type(e).__name__}: {e}"[:300])
            r.update(_segment_stats(args.vllm_log, offset))
            t_end = dt.datetime.now()
            preempted_after = preemption_count(args.server_url)
            if preempted_before is not None and preempted_after is not None:
                r["num_preemptions"] = preempted_after - preempted_before
            r.update(measure_start=t_start.isoformat(timespec="seconds"), measure_end=t_end.isoformat(timespec="seconds"))
            try:
                r.update(smoke.summarize_gpu_telemetry(
                    os.path.join(os.path.dirname(os.path.abspath(args.out_dir)), "env", "gpu_telemetry.csv"), t_start, t_end))
            except Exception as e:
                r["gpu_telemetry_error"] = f"{type(e).__name__}: {e}"[:200]
        with open(os.path.join(args.out_dir, c["cell_id"] + ".json"), "w", encoding="utf-8") as f:
            json.dump(r, f, indent=1)
        print(f"  {c['cell_id']}: {r['status']} conc={c.get('concurrency')} {c.get('task') or c.get('length')} "
              f"tok/s={r.get('throughput_tok_s', '-')}")
    return 0


def _load_manifest(path: str) -> Dict[str, Any]:
    if not os.path.isfile(path):
        raise SystemExit(f"[!] {path} not found: run 'campaign.py manifest' first")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cmd_manifest(args) -> int:
    cfg = smoke.load_config(args.config)
    feas = load_feasibility(args.feasibility)
    man = build_manifest(cfg, feas, args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1)
    chunks = build_chunks(man, cfg, feas)
    print_estimate(man, chunks)
    print(f"\n[+] {len(man['cells'])} cells -> {args.out} (seed {man['seed']}); profile pairs from: {man['profile_source']}")
    return 0


def print_estimate(man: Dict[str, Any], chunks: List[Dict[str, Any]]) -> None:
    kinds: Dict[str, int] = {}
    for c in man["cells"]:
        for k in c["kinds"]:
            kinds[k] = kinds.get(k, 0) + 1
    print("cells per kind: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))
    est = estimate(chunks)
    starts = sum(len(ch["setups"]) for ch in chunks)
    print(f"{len(chunks)} jobs, {starts} vLLM starts")
    print(f"{'target':<16} {'GPU-hours':>9}")
    for t, h in sorted(est.items()):
        print(f"{t:<16} {h:>9.1f}")
    print(f"{'total':<16} {sum(est.values()):>9.1f}")
    by: Dict[str, float] = {}
    for ch in chunks:
        k = ch["group"].split("-")[0]
        by[k] = by.get(k, 0.0) + ch["est_min"] * ch["tp"] / 60.0
    print("by tier: " + ", ".join(f"{k} {v:.1f} h" for k, v in sorted(by.items())) +
          f"  (assumes {EST_RESTART_MIN:g} min per start unless smoke startup_s is known, "
          f"{MEASURE_S / 60 + EST_CELL_OVERHEAD_MIN:g} min per cell)")


def cmd_chunks(args) -> int:
    cfg = smoke.load_config(args.config)
    man = _load_manifest(args.manifest)
    feas = load_feasibility(args.feasibility)
    chunks = build_chunks(man, cfg, feas, args.max_min)
    if os.path.isdir(args.out_dir) and os.listdir(args.out_dir) and not args.force:
        print(f"[!] {args.out_dir} already has chunk files; --force to rewrite")
        return 1
    paths = write_chunks(chunks, args.out_dir)
    print_estimate(man, chunks)
    print(f"\n[+] {len(paths)} chunk files -> {args.out_dir}")
    return 0


def new_chunks(chunks: List[Dict[str, Any]], existing: List[Tuple[str, Dict[str, Any]]]
               ) -> Tuple[List[Dict[str, Any]], List[str]]:
    norm = lambda ch: json.dumps(json.loads(json.dumps(ch)), sort_keys=True)
    have = {ch["chunk_id"]: ch for _, ch in existing}
    new = [ch for ch in chunks if ch["chunk_id"] not in have]
    changed = [ch["chunk_id"] for ch in chunks if ch["chunk_id"] in have and norm(ch) != norm(have[ch["chunk_id"]])]
    return new, changed


def cmd_submit(args) -> int:
    cfg = smoke.load_config(args.config)
    man = _load_manifest(args.manifest)
    selected = _filter(load_chunks(args.chunks_dir), args)
    if not selected:
        print("[!] no chunk files match (run 'campaign.py chunks' first, or check the filters)")
        return 1
    return do_submit(cfg, selected, man, args)


def cmd_status(args) -> int:
    man = _load_manifest(args.manifest)
    chunks = load_chunks(args.chunks_dir)
    active = squeue_names() or []
    states = cell_states(man, chunks, load_results(args.campaign_dir), submitted_chunks(args.ledger), active)
    table: Dict[Tuple[str, int], Dict[str, int]] = {}
    for c in man["cells"]:
        row = table.setdefault((c["target"], c["repeat"]), {})
        row[states[c["cell_id"]]] = row.get(states[c["cell_id"]], 0) + 1
    cols = ["ok", "failed", "missing", "queued", "pending"]
    print(f"{'target':<16} {'rep':>3} " + " ".join(f"{c:>8}" for c in cols))
    for (t, r), row in sorted(table.items()):
        print(f"{t:<16} {r:>3} " + " ".join(f"{row.get(c, 0):>8}" for c in cols))
    if args.list:
        for c in man["cells"]:
            if states[c["cell_id"]] in ("failed", "missing"):
                print(f"  {states[c['cell_id']]:<8} {c['cell_id']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=smoke.DEFAULT_CONFIG)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(s, feas=True):
        s.add_argument("--manifest", default=MANIFEST)
        s.add_argument("--chunks-dir", default=CHUNKS_DIR)
        s.add_argument("--campaign-dir", default=CAMPAIGN_DIR)
        s.add_argument("--ledger", default=LEDGER)
        if feas:
            s.add_argument("--feasibility", default=DEFAULT_FEASIBILITY)

    def filters(s):
        s.add_argument("--repeat", type=int, nargs="*")
        s.add_argument("--targets", nargs="*")
        s.add_argument("--models", nargs="*")
        s.add_argument("--chunks", nargs="*")
        s.add_argument("--yes", action="store_true", help="really submit (default: dry run)")
        s.add_argument("--test-only", action="store_true", help="sbatch --test-only: start estimates, submits nothing")
        s.add_argument("--no-node-order", action="store_true",
                       help="do not wait for our other jobs on the same node")

    s = sub.add_parser("manifest")
    s.add_argument("--feasibility", default=DEFAULT_FEASIBILITY)
    s.add_argument("--seed", type=int, default=CAMPAIGN_SEED)
    s.add_argument("--out", default=MANIFEST)
    s.set_defaults(func=cmd_manifest)

    s = sub.add_parser("chunks")
    common(s)
    s.add_argument("--max-min", type=float, default=CHUNK_MAX_MIN)
    s.add_argument("--out-dir", default=CHUNKS_DIR)
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_chunks)

    s = sub.add_parser("submit")
    common(s, feas=False)
    filters(s)
    s.set_defaults(func=cmd_submit)

    s = sub.add_parser("status")
    common(s, feas=False)
    s.add_argument("--list", action="store_true", help="list failed and missing cells")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("setup-info", help="(used by h1_campaign.sbatch)")
    s.add_argument("chunk")
    s.add_argument("index", type=int, nargs="?", default=0)
    s.add_argument("--field", choices=["count", "vllm", "srun", "cache", "summary"], required=True)
    s.set_defaults(func=cmd_setup_info)

    s = sub.add_parser("measure", help="(used by h1_campaign.sbatch)")
    s.add_argument("chunk")
    s.add_argument("index", type=int)
    s.add_argument("--server-state", choices=["up", "died", "timeout", "binding_infeasible", "skipped"], required=True)
    s.add_argument("--startup-s", type=float, default=None)
    s.add_argument("--server-url", default="")
    s.add_argument("--vllm-log", default="")
    s.add_argument("--srun-flags", default="")
    s.add_argument("--reason", default="")
    s.add_argument("--out-dir", required=True)
    s.set_defaults(func=cmd_measure)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
