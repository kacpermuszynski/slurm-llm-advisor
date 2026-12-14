#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import campaign
import node_order
import smoke

REPO_ROOT = smoke.REPO_ROOT
DEFAULT_CELLS = os.path.join(REPO_ROOT, "benchmarks", "h1_hardware", "campaign_v2_cells.json")
DEFAULT_SPEC = os.path.join(REPO_ROOT, "benchmarks", "h1_hardware", "analysis_v2_spec.json")
JOB_PREFIX = "h1v2_"
SCHEMA = "h1-v2-campaign-1"
CELL_FIELDS = ["model", "target", "tp", "cores", "gmu", "max_model_len", "prefix_caching", "task", "setup", "repeat"]
CELL_OPTIONS = ("--max-model-len", "--gpu-memory-utilization")


def file_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_cells_config(path: str = DEFAULT_CELLS) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def out_root_problem(path: str) -> Optional[str]:
    probs = smoke.check_out_root(path)
    return probs[0] if probs else None


def entries(conf: Dict[str, Any]) -> List[Dict[str, Any]]:
    base = {c["id"]: c for c in conf.get("configs", [])}
    out = [dict(c, kind="config") for c in conf.get("configs", [])]
    for fc in conf.get("factor_cells", []):
        b = base.get(fc.get("base"))
        if b is None:
            raise ValueError(f"factor cell {fc.get('id')}: unknown base {fc.get('base')!r}")
        merged = {k: v for k, v in b.items() if k not in ("id", "claims", "note")}
        merged.update(fc)
        merged["kind"] = "factor"
        out.append(merged)
    ids = [e.get("id") for e in out]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ValueError(f"duplicate entry ids: {', '.join(dup)}")
    return out


def normalize_args(args: List[str]) -> List[str]:
    items: List[Tuple[str, Optional[str]]] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a.startswith("-") and i + 1 < len(args) and not args[i + 1].startswith("-"):
            items.append((a, args[i + 1]))
            i += 2
        else:
            items.append((a, None))
            i += 1
    last = {name: n for n, (name, _) in enumerate(items)}
    out: List[str] = []
    for n, (name, val) in enumerate(items):
        if last[name] == n:
            out += [name] + ([val] if val is not None else [])
    return out


def option_value(args: List[str], name: str) -> Optional[str]:
    for i, a in enumerate(args):
        if a == name and i + 1 < len(args):
            return args[i + 1]
    return None


def cell_vllm_args(cfg: Dict[str, Any], setups: Dict[str, List[str]], e: Dict[str, Any], task: str,
                   max_model_len: int, gmu: float, prefix_caching: bool) -> List[str]:
    args = smoke.vllm_args_for(cfg, e["model"], e["target"]) + list(setups[e["setup"]])
    args = [a for a in normalize_args(args)]
    for opt in CELL_OPTIONS:
        while opt in args:
            i = args.index(opt)
            del args[i:i + 2]
    args += ["--gpu-memory-utilization", str(gmu), "--max-model-len", str(max_model_len)]
    if not prefix_caching:
        args.append("--no-enable-prefix-caching")
    return normalize_args(args)


def validate(conf: Dict[str, Any], cfg: Dict[str, Any], setups: Dict[str, List[str]],
             setup_env: Dict[str, Dict[str, str]]) -> Tuple[List[str], List[str]]:
    problems: List[str] = []
    warns: List[str] = []
    p = out_root_problem(conf.get("out_root", ""))
    if p or not conf.get("out_root"):
        problems.append(p or "out_root missing")
    tasks = conf.get("tasks", {})
    try:
        ents = entries(conf)
    except ValueError as ex:
        return problems + [str(ex)], warns
    for e in ents:
        eid = e.get("id")
        m, t, s = e.get("model"), e.get("target"), e.get("setup")
        if m not in cfg["models"]:
            problems.append(f"{eid}: unknown model {m!r}")
            continue
        if t not in cfg["targets"]:
            problems.append(f"{eid}: unknown target {t!r}")
            continue
        if s not in setups:
            problems.append(f"{eid}: unknown try setup {s!r}")
            continue
        if setup_env.get(s):
            problems.append(f"{eid}: setup {s!r} sets environment variables, which h1_campaign.sbatch does not export")
        gpus = int(e.get("gpus", 1))
        tp = smoke.setup_tp(normalize_args(smoke.vllm_args_for(cfg, m, t) + list(setups[s])))
        if tp != gpus:
            problems.append(f"{eid}: setup {s!r} gives tensor-parallel size {tp}, entry asks for {gpus} GPU(s)")
        tgt = cfg["targets"][t]
        if gpus > 1 and "_1g" in tgt.get("gres", ""):
            problems.append(f"{eid}: {t} hands out MIG slices; they cannot be combined")
        if gpus > int(tgt.get("gpus_per_node", 2)):
            problems.append(f"{eid}: {t} has {tgt.get('gpus_per_node', 2)} GPUs per node")
        if not tgt.get("enabled", True) or not cfg["models"][m].get("enabled", True):
            problems.append(f"{eid}: model or target disabled in smoke_config.json")
        allowed = tgt.get("only_models_v2")
        if allowed and m not in allowed:
            warns.append(f"{eid}: {m} is not in {t}'s only_models_v2 (smoke_config.json)")
        sgmu = option_value(setups[s], "--gpu-memory-utilization")
        if sgmu is not None and float(sgmu) != float(e.get("gmu", conf["defaults"]["gmu"])):
            problems.append(f"{eid}: setup {s!r} sets memory share {sgmu} but the entry uses "
                            f"{e.get('gmu', conf['defaults']['gmu'])}; set `gmu` to match")
        if "--no-enable-prefix-caching" in setups[s]:
            problems.append(f"{eid}: use `prefix_caching: false`, not a setup that switches caching off")
        cores = int(e.get("cores", conf["defaults"]["cores"]))
        if cores < gpus + 1:
            problems.append(f"{eid}: {cores} CPUs < #GPUs + 1")
        for task in e.get("tasks", []):
            if task not in tasks:
                problems.append(f"{eid}: unknown task {task!r}")
        for task in (e.get("max_model_len") or {}):
            if task not in e.get("tasks", []):
                problems.append(f"{eid}: max_model_len for {task}, which the entry does not run")
        if not e.get("try"):
            warns.append(f"{eid}: untried model x target x setup ({m}, {t}, {s}): needs a start-up try")
    for name, tk in tasks.items():
        if not tk.get("workload"):
            warns.append(f"task {name}: no workload yet ({tk.get('source', '')}); its cells are left out")
        elif re.search(r"[,\s]", tk["workload"]):
            problems.append(f"task {name}: workload path must not contain commas or spaces")
    return problems, warns


STABILITY_BLOCKS = ("stability_repeats",)


def cell_id(c: Dict[str, Any]) -> str:
    key = json.dumps({**{k: c.get(k) for k in CELL_FIELDS}, "vllm_args": c.get("vllm_args")}, sort_keys=True)
    h = hashlib.sha1(key.encode()).hexdigest()[:8]
    return f"{c['model']}__{c['target']}__tp{c['tp']}__{c['task']}__r{c['repeat']}__{h}"


def build_manifest(conf: Dict[str, Any], cfg: Dict[str, Any], setups: Dict[str, List[str]],
                   config_sha: str = "") -> Dict[str, Any]:
    d = conf["defaults"]
    stabs = {k: conf.get(k) or {} for k in STABILITY_BLOCKS}
    for k, stab in stabs.items():
        unknown = set(stab.get("entries", {})) - {e["id"] for e in entries(conf)}
        if unknown:
            raise ValueError(f"{k} names unknown entries: {sorted(unknown)}")
    cells: Dict[str, Dict[str, Any]] = {}
    skipped: List[str] = []
    for e in entries(conf):
        for task in e.get("tasks", []):
            tk = conf["tasks"][task]
            if not tk.get("workload"):
                skipped.append(f"{e['id']}:{task}")
                continue
            n_rep = int((e.get("repeats_by_task") or {}).get(task, e.get("repeats", d["repeats"])))
            reps = list(range(1, n_rep + 1))
            for stab in stabs.values():
                if task in stab.get("entries", {}).get(e["id"], []):
                    reps += [r for r in stab.get("repeats", []) if r not in reps]
            mml = int((e.get("max_model_len") or {}).get(task, tk["max_model_len"]))
            gmu = float(e.get("gmu", d["gmu"]))
            pc = bool(e.get("prefix_caching", d["prefix_caching"]))
            va = cell_vllm_args(cfg, setups, e, task, mml, gmu, pc)
            ms = option_value(va, "--max-num-seqs")
            for r in reps:
                c = {"campaign": "h1-v2", "model": e["model"], "target": e["target"], "tp": int(e.get("gpus", 1)),
                     "cores": int(e.get("cores", d["cores"])), "binding": "none", "gmu": gmu, "max_model_len": mml,
                     "max_num_seqs": int(ms) if ms else None, "prefix_caching": pc, "task": task,
                     "workload": tk["workload"].format(model=e["model"], task=task), "concurrency": None,
                     "length": None, "n_requests": None, "setup": e["setup"], "repeat": r, "vllm_args": va,
                     "est_min": round(float(e.get("startup_min", d["startup_min"]))
                                      + float((e.get("est_gen_min") or {}).get(task, tk["est_gen_min"])), 1)}
                if tk.get("request_timeout_s"):
                    c["request_timeout_s"] = int(tk["request_timeout_s"])
                cid = cell_id(c)
                if cid in cells:
                    cells[cid]["entries"] = sorted(set(cells[cid]["entries"]) | {e["id"]})
                    cells[cid]["claims"] = sorted(set(cells[cid]["claims"]) | set(e.get("claims", [])))
                    continue
                c.update(cell_id=cid, entries=[e["id"]], claims=sorted(set(e.get("claims", []))),
                         setup_key="|".join(f"{k}={c[k]}" for k in CELL_FIELDS if k != "repeat"))
                cells[cid] = c
    return {"schema": SCHEMA, "seed": conf["seed"],
            "config_sha256": config_sha, "out_root": conf["out_root"],
            "created": dt.datetime.now().isoformat(timespec="seconds"), "skipped_no_workload": skipped,
            "cells": sorted(cells.values(), key=lambda c: c["cell_id"])}


def build_chunks(man: Dict[str, Any], conf: Dict[str, Any], cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    ch_cfg = conf.get("chunking", {})
    per_job = max(1, int(ch_cfg.get("max_cells_per_job", 1)))
    max_min = float(ch_cfg.get("max_job_min", campaign.CHUNK_MAX_MIN))
    seed = man["seed"]
    groups: Dict[Tuple[str, int, int, int], List[Dict[str, Any]]] = {}
    for c in man["cells"]:
        groups.setdefault((c["target"], c["repeat"], c["tp"], c["cores"]), []).append(c)
    chunks: List[Dict[str, Any]] = []
    for (target, repeat, tp, cores), cells in sorted(groups.items()):
        cells = sorted(cells, key=lambda c: c["cell_id"])
        campaign._rng(seed, "v2", target, repeat, tp, cores).shuffle(cells)
        jobs: List[List[Dict[str, Any]]] = [[]]
        for c in cells:
            cur = jobs[-1]
            if cur and (len(cur) >= per_job or sum(x["est_min"] for x in cur) + c["est_min"] > max_min):
                jobs.append([])
            jobs[-1].append(c)
        for idx, job in enumerate(jobs, 1):
            cid = (job[0]["cell_id"] if per_job == 1 else
                   campaign._safe(f"{target}__tp{tp}__c{cores}__r{repeat}__{idx:02d}"))
            chunks.append(make_chunk(man, conf, target, repeat, tp, cores, job, cid))
    by_node: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for ch in chunks:
        by_node.setdefault((cfg["targets"][ch["target"]]["nodelist"], ch["repeat"]), []).append(ch)
    for (node, repeat), chs in sorted(by_node.items()):
        chs.sort(key=lambda ch: ch["chunk_id"])
        campaign._rng(seed, "order", node, repeat).shuffle(chs)
        for i, ch in enumerate(chs):
            ch["order"] = i
    return sorted(chunks, key=lambda ch: (ch["repeat"], cfg["targets"][ch["target"]]["nodelist"], ch["order"]))


def make_chunk(man: Dict[str, Any], conf: Dict[str, Any], target: str, repeat: int, tp: int, cores: int,
               cells: List[Dict[str, Any]], cid: str) -> Dict[str, Any]:
    setups = []
    for c in cells:
        setups.append({"setup_key": c["setup_key"], "model": c["model"], "tp": tp, "cores": cores, "binding": "none",
                       "gmu": c["gmu"], "max_model_len": c["max_model_len"], "max_num_seqs": c["max_num_seqs"],
                       "vllm_args": c["vllm_args"], "est_min": c["est_min"],
                       "cells": [{k: v for k, v in c.items() if k != "vllm_args"}]})
    est = sum(c["est_min"] for c in cells)
    return {"schema": SCHEMA, "chunk_id": cid, "group": "v2", "target": target, "repeat": repeat, "tp": tp,
            "alloc_cpus": cores, "spread_sockets": False, "est_min": round(est, 1),
            "time_limit": campaign.slurm_time(est), "seed": man["seed"], "out_root": man["out_root"],
            "venv": conf.get("venv"), "config_sha256": man["config_sha256"], "setups": setups}


def estimate(chunks: List[Dict[str, Any]]) -> Dict[str, float]:
    return campaign.estimate(chunks)


def sbatch_command(cfg: Dict[str, Any], chunk: Dict[str, Any], chunk_path: str, after: Optional[List[str]] = None,
                   begin: Optional[str] = None) -> List[str]:
    t = cfg["targets"][chunk["target"]]
    env = [f"--export=ALL,H1_VENV={chunk['venv']}"] if chunk.get("venv") else []
    return ["sbatch", *env, *node_order.dependency_args(after or []), *([f"--begin={begin}"] if begin else []),
            f"--output={chunk['out_root']}/slurm_%x_%j.log",
            f"--partition={t['partition']}", f"--nodelist={t['nodelist']}",
            f"--gres={smoke.gres_with_count(t['gres'], chunk['tp'])}", f"--mem={smoke.mem_for(t, chunk['tp'])}",
            f"--cpus-per-task={chunk['alloc_cpus']}", f"--time={chunk['time_limit']}",
            f"--job-name={JOB_PREFIX}{chunk['chunk_id']}", "slurm/h1_campaign.sbatch", chunk_path]


def _show(path: str) -> str:
    full = os.path.abspath(path)
    return os.path.relpath(full, REPO_ROOT) if full.startswith(REPO_ROOT + os.sep) else path


def submit_problems(cfg: Dict[str, Any], ch: Dict[str, Any], queued_names: set, root: str = REPO_ROOT) -> List[str]:
    p = []
    if JOB_PREFIX + ch["chunk_id"] in queued_names:
        p.append("already queued/running")
    for s in ch["setups"]:
        w = smoke.weights_problem(cfg, s["model"])
        if w:
            p.append(f"{s['model']}: {w}")
        for c in s["cells"]:
            if not os.path.isfile(os.path.join(root, c["workload"])):
                p.append(f"workload not found: {c['workload']}")
    return sorted(set(p))


def do_submit(cfg: Dict[str, Any], current_ids: set, selected: List[Tuple[str, Dict[str, Any]]], args,
              run: Callable = subprocess.run, queue_fn: Callable = node_order.squeue_jobs,
              root: str = REPO_ROOT) -> int:
    live = bool(args.yes) and not args.test_only
    if live:
        stale = sorted({ch["chunk_id"] for _, ch in selected
                        if any(c["cell_id"] not in current_ids for s in ch["setups"] for c in s["cells"])})
        if stale:
            print(f"[!] {len(stale)} chunk(s) hold cells the current config no longer has: run `build` again; "
                  f"e.g. {stale[0]}")
            return 1
    queue: Optional[List[node_order.Job]] = None
    if live or args.test_only:
        queue = queue_fn()
        if queue is None:
            print("[!] cannot read squeue: refusing (duplicates, node order, the per-node chain)")
            return 1
    serial = bool(args.serial_per_node)
    if not live and not args.test_only:
        print("# dry run: dependencies (node order" + (", per-node chain" if serial else "") +
              ") are read from squeue when submitting; commands below are without them")
    names = {j.name for j in queue} if queue is not None else set()
    n = 0
    for path, ch in selected:
        node = cfg["targets"][ch["target"]]["nodelist"]
        after: List[str] = []
        if queue is not None:
            same_node = [] if args.no_node_order else node_order.wait_for(node, int(ch["tp"]), queue)
            chain = [j.id for j in queue if node in j.nodes and j.name.startswith(JOB_PREFIX)] if serial else []
            after = node_order.merge(same_node, chain)
        cmd = sbatch_command(cfg, ch, _show(path), after, args.begin)
        if live or args.test_only:
            problems = submit_problems(cfg, ch, names, root)
            if problems:
                print(f"[skip] {ch['chunk_id']}: " + "; ".join(problems))
                continue
        if args.test_only:
            res = run(smoke.with_test_only(cmd), capture_output=True, text=True)
            print(f"{ch['chunk_id']:<90} {smoke.test_only_estimate((res.stderr or '') + (res.stdout or ''))}")
            continue
        if not live:
            print(" ".join(cmd))
            n += 1
            continue
        os.makedirs(os.path.join(root, ch["out_root"]), exist_ok=True)
        res = run(cmd, capture_output=True, text=True)
        out = ((res.stdout or "") + (res.stderr or "")).strip()
        job = node_order.job_id_from_sbatch(out) if res.returncode == 0 else ""
        print(f"{ch['chunk_id']:<90} {out.splitlines()[-1] if out else ''}  {('after ' + ':'.join(after)) if after else ''}")
        if job:
            node_order.record(queue, job, node, int(ch["tp"]), JOB_PREFIX + ch["chunk_id"])
            names.add(JOB_PREFIX + ch["chunk_id"])
        os.makedirs(os.path.dirname(os.path.abspath(args.ledger)), exist_ok=True)
        with open(args.ledger, "a", encoding="utf-8") as f:
            f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\t{job}\t{ch['chunk_id']}\t{res.returncode}"
                    f"\t{ch['repeat']}\t{ch['target']}\n")
        n += 1
    if not live:
        print(f"\n({'test only' if args.test_only else 'dry run'}: {len(selected)} chunks; nothing submitted)")
    return 0


def spec_conditions(spec: List[Dict[str, Any]]) -> List[Tuple[str, bool, str, Dict[str, Any]]]:
    out = []
    for s in spec:
        k = s["kind"]
        if k == "ratio":
            out += [(s["id"], s["primary"], side, {**s["fixed"], **s[side]}) for side in ("treat", "base")]
        elif k == "ratio_of_ratios":
            for side in ("slow", "fast"):
                for task in (s["long_task"], s["short_task"]):
                    out.append((s["id"], s["primary"], f"{side}/{task}", {**s["fixed"], **s[side], "task": task}))
        elif k == "gain_ratio":
            for part in ("numerator", "denominator"):
                for side in ("treat", "base"):
                    out.append((s["id"], s["primary"], f"{part}/{side}", {**s[part]["fixed"], **s[part][side]}))
    return out


def spec_coverage(man: Dict[str, Any], spec: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for cid, primary, side, cond in spec_conditions(spec):
        match = [c for c in man["cells"] if all(c.get(k) == v for k, v in cond.items())]
        variants = sorted({c["setup_key"] for c in match})
        rows.append({"id": cid, "primary": primary, "side": side, "cond": cond, "cells": len(match),
                     "repeats": len({c["repeat"] for c in match}), "variants": len(variants)})
    return rows


def _paths(conf: Dict[str, Any], args) -> Tuple[str, str, str]:
    root = os.path.join(REPO_ROOT, conf["out_root"])
    return (args.manifest or os.path.join(root, "manifest.json"), args.chunks_dir or os.path.join(root, "chunks"),
            os.path.join(root, "submitted.tsv"))


def _prepare(args) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, List[str]], str]:
    cfg = smoke.load_config(args.config)
    conf = load_cells_config(args.cells)
    setups = smoke.load_try_setups(args.setups_file)
    problems, warns = validate(conf, cfg, setups, smoke.load_try_env(args.setups_file))
    if problems:
        for p in problems:
            print(f"[!] {p}", file=sys.stderr)
        raise SystemExit(1)
    args._warnings = warns
    return cfg, conf, setups, file_sha256(args.cells)


def print_plan(man: Dict[str, Any], chunks: List[Dict[str, Any]], cfg: Dict[str, Any], spec_path: Optional[str]) -> None:
    by_task: Dict[str, int] = {}
    by_rep: Dict[int, int] = {}
    claims: Dict[str, int] = {}
    for c in man["cells"]:
        by_task[c["task"]] = by_task.get(c["task"], 0) + 1
        by_rep[c["repeat"]] = by_rep.get(c["repeat"], 0) + 1
        for cl in c["claims"]:
            claims[cl] = claims.get(cl, 0) + 1
    print(f"{len(man['cells'])} cells, {len(chunks)} jobs; per task: " +
          ", ".join(f"{k} {v}" for k, v in sorted(by_task.items())) + "; per repeat: " +
          ", ".join(f"r{k} {v}" for k, v in sorted(by_rep.items())))
    print("cells per claim: " + ", ".join(f"{k} {v}" for k, v in sorted(claims.items())))
    if man["skipped_no_workload"]:
        print(f"left out (task without workload): {len(man['skipped_no_workload'])} config x task pairs")
    est = estimate(chunks)
    hours: Dict[str, float] = {}
    for ch in chunks:
        node = cfg["targets"][ch["target"]]["nodelist"]
        hours[node] = hours.get(node, 0.0) + ch["est_min"] / 60.0
    print(f"{'target':<16} {'GPU-hours':>9}")
    for t, h in sorted(est.items()):
        print(f"{t:<16} {h:>9.1f}")
    print(f"{'total':<16} {sum(est.values()):>9.1f}   (rough: startup_min + est_gen_min per cell)")
    print("serial wall-clock per node (h): " + ", ".join(f"{n} {h:.1f}" for n, h in sorted(hours.items())))
    if spec_path and os.path.isfile(spec_path):
        with open(spec_path, encoding="utf-8") as f:
            spec = json.load(f)["comparisons"]
        print("\nanalysis_v2_spec.json coverage (campaign cells; R2 and K7 are not matched by fixed conditions):")
        for r in spec_coverage(man, spec):
            flag = ""
            if r["cells"] == 0:
                flag = "  <- NO CELL"
            elif r["primary"] and r["repeats"] < 3:
                flag = f"  <- primary with {r['repeats']} repeat(s)"
            if r["variants"] > 1:
                flag += f"  <- {r['variants']} different setups match (analysis would pool them)"
            print(f"  {r['id']:<10} {r['side']:<20} {r['cells']:>3} cells {r['repeats']} rep{flag}")


def cmd_plan(args) -> int:
    cfg, conf, setups, sha = _prepare(args)
    man = build_manifest(conf, cfg, setups, sha)
    chunks = build_chunks(man, conf, cfg)
    for w in args._warnings:
        print(f"[warn] {w}")
    print_plan(man, chunks, cfg, args.spec)
    if args.list:
        for ch in chunks:
            s = ch["setups"][0]
            print(f"  r{ch['repeat']} {cfg['targets'][ch['target']]['nodelist']:<8} #{ch['order']:<3} {ch['chunk_id']:<90} "
                  f"{ch['est_min']:>5.1f} min  {' '.join(s['vllm_args'])}")
    print("\n(plan: nothing written)")
    return 0


def cmd_build(args) -> int:
    cfg, conf, setups, sha = _prepare(args)
    man = build_manifest(conf, cfg, setups, sha)
    chunks = build_chunks(man, conf, cfg)
    mpath, cdir, ledger = _paths(conf, args)
    new, rewrite, kept = chunks_to_write(chunks, campaign.load_chunks(cdir), campaign.submitted_chunks(ledger))
    for cid in kept:
        print(f"[keep] {cid}: already submitted, its file stays as it ran (the current config differs)")
    os.makedirs(os.path.dirname(os.path.abspath(mpath)), exist_ok=True)
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1)
    campaign.write_chunks(new + rewrite, cdir)
    print_plan(man, chunks, cfg, None)
    print(f"\n[+] manifest -> {_show(mpath)}; {len(new)} new and {len(rewrite)} rewritten chunk files -> {_show(cdir)}")
    return 0


def chunks_to_write(chunks: List[Dict[str, Any]], existing: List[Tuple[str, Dict[str, Any]]], submitted: set
                    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    new, changed = campaign.new_chunks(chunks, existing)
    by_id = {ch["chunk_id"]: ch for ch in chunks}
    rewrite = [by_id[c] for c in changed if c not in submitted]
    return new, rewrite, [c for c in changed if c in submitted]


def _select(chunks: List[Tuple[str, Dict[str, Any]]], args) -> List[Tuple[str, Dict[str, Any]]]:
    out = []
    for p, ch in chunks:
        if ch.get("schema") != SCHEMA:
            continue
        cells = [c for s in ch["setups"] for c in s["cells"]]
        if args.repeat and ch["repeat"] not in args.repeat:
            continue
        if args.targets and ch["target"] not in args.targets:
            continue
        if args.models and not {c["model"] for c in cells} & set(args.models):
            continue
        if args.tasks and not {c["task"] for c in cells} & set(args.tasks):
            continue
        if args.chunks and ch["chunk_id"] not in args.chunks:
            continue
        out.append((p, ch))
    return sorted(out, key=lambda x: (x[1]["repeat"], x[1]["target"], x[1].get("order", 0), x[1]["chunk_id"]))


def cmd_submit(args) -> int:
    cfg, conf, setups, sha = _prepare(args)
    mpath, cdir, ledger = _paths(conf, args)
    args.ledger = args.ledger or ledger
    current = {c["cell_id"] for c in build_manifest(conf, cfg, setups, sha)["cells"]}
    if args.serial_per_node is None:
        args.serial_per_node = bool(conf.get("chunking", {}).get("serial_per_node", True))
    selected = _select(campaign.load_chunks(cdir), args)
    if not selected:
        print("[!] no chunk files match (run `campaign_v2.py build` first, or check the filters)")
        return 1
    return do_submit(cfg, current, selected, args)


def cell_states(chunks: List[Tuple[str, Dict[str, Any]]], results: Dict[str, List[Dict[str, Any]]],
                submitted: set, queued: set) -> Dict[str, Tuple[str, Dict[str, Any]]]:
    out: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    chunks_of: Dict[str, List[str]] = {}
    cell_of: Dict[str, Dict[str, Any]] = {}
    for _, ch in chunks:
        for s in ch["setups"]:
            for c in s["cells"]:
                chunks_of.setdefault(c["cell_id"], []).append(ch["chunk_id"])
                cell_of.setdefault(c["cell_id"], dict(c, _vllm_args=s["vllm_args"]))
    for cid, chs in chunks_of.items():
        rs = results.get(cid, [])
        if any(r.get("status") == "ok" for r in rs):
            st = "ok"
        elif any(ch in queued for ch in chs):
            st = "queued"
        elif rs:
            st = "failed"
        elif any(ch in submitted for ch in chs):
            st = "missing"
        else:
            st = "pending"
        out[cid] = (st, cell_of[cid])
    return out


def _queued_chunk_ids() -> set:
    names = campaign.squeue_names() or []
    return {n[len(JOB_PREFIX):] for n in names if n.startswith(JOB_PREFIX)}


def cmd_status(args) -> int:
    _, conf, _, _ = _prepare(args)
    _, cdir, ledger = _paths(conf, args)
    chunks = [(p, ch) for p, ch in campaign.load_chunks(cdir) if ch.get("schema") == SCHEMA]
    results = campaign.load_results(args.results or os.path.join(REPO_ROOT, conf["out_root"]))
    states = cell_states(chunks, results, campaign.submitted_chunks(ledger), _queued_chunk_ids())
    table: Dict[Tuple[str, int], Dict[str, int]] = {}
    for st, c in states.values():
        row = table.setdefault((c["target"], c["repeat"]), {})
        row[st] = row.get(st, 0) + 1
    cols = ["ok", "failed", "missing", "queued", "pending"]
    print(f"{'target':<16} {'rep':>3} " + " ".join(f"{c:>8}" for c in cols))
    for (t, r), row in sorted(table.items()):
        print(f"{t:<16} {r:>3} " + " ".join(f"{row.get(c, 0):>8}" for c in cols))
    if args.list:
        for cid, (st, _) in sorted(states.items()):
            if st in ("failed", "missing"):
                last = (results.get(cid) or [{}])[-1]
                print(f"  {st:<8} {cid}  {last.get('status', '')} {str(last.get('reason', ''))[:80]}")
    return 0


def cmd_retry(args) -> int:
    _, conf, _, _ = _prepare(args)
    _, cdir, ledger = _paths(conf, args)
    chunks = [(p, ch) for p, ch in campaign.load_chunks(cdir) if ch.get("schema") == SCHEMA]
    results = campaign.load_results(args.results or os.path.join(REPO_ROOT, conf["out_root"]))
    states = cell_states(chunks, results, campaign.submitted_chunks(ledger), _queued_chunk_ids())
    redo = {cid for cid, (st, _) in states.items() if st in ("failed", "missing")}
    if args.retry_cells:
        unknown = set(args.retry_cells) - redo
        if unknown:
            print(f"[!] not failed or missing (or unknown): {', '.join(sorted(unknown))}")
            return 1
        redo = set(args.retry_cells)
    if args.workload and not args.retry_cells:
        print("[!] --workload replaces a cell's workload: name the cells with --cells")
        return 1
    if not redo:
        print("nothing to retry")
        return 0
    n_retry = 1 + max([int(m.group(1)) for _, ch in chunks for m in [re.search(r"__retry(\d+)$", ch["chunk_id"])] if m]
                      or [0])
    new = []
    seen = set()
    for _, ch in chunks:
        if re.search(r"__retry\d+$", ch["chunk_id"]):
            continue
        cids = {c["cell_id"] for s in ch["setups"] for c in s["cells"]}
        if cids & redo and ch["chunk_id"] not in seen:
            seen.add(ch["chunk_id"])
            keep = [dict(s, cells=[c for c in s["cells"] if c["cell_id"] in redo]) for s in ch["setups"]]
            keep = [s for s in keep if s["cells"]]
            if args.workload:
                keep = [dict(s, cells=[dict(c, workload=args.workload, workload_original=c.get("workload"))
                                       for c in s["cells"]]) for s in keep]
            est = sum(s["est_min"] for s in keep)
            new.append(dict(ch, chunk_id=f"{ch['chunk_id']}__retry{n_retry}", setups=keep, est_min=round(est, 1),
                            time_limit=args.time_limit or campaign.slurm_time(est)))
    for ch in new:
        print(f"  {ch['chunk_id']}")
    if not args.write:
        print(f"\n({len(redo)} cells -> {len(new)} retry chunks; nothing written. --write, then "
              f"`submit --chunks <ids>`)")
        return 0
    campaign.write_chunks(new, cdir)
    print(f"\n[+] {len(new)} retry chunk files -> {_show(cdir)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=smoke.DEFAULT_CONFIG, help="smoke_config.json (models, targets)")
    p.add_argument("--cells", default=DEFAULT_CELLS, help="cell config (campaign_v2_cells.json)")
    p.add_argument("--setups-file", default=smoke.TRY_SETUPS)
    p.add_argument("--manifest", default=None, help="default <out_root>/manifest.json")
    p.add_argument("--chunks-dir", default=None, help="default <out_root>/chunks")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("plan", help="check the config; print cells, jobs, GPU-hours and the analysis spec's coverage")
    s.add_argument("--spec", default=DEFAULT_SPEC)
    s.add_argument("--list", action="store_true", help="also list every job with its vLLM args")
    sub.add_parser("build", help="write the manifest and the chunk files (a submitted chunk's file is never rewritten)")
    s = sub.add_parser("submit", help="dry run by default")
    s.add_argument("--repeat", type=int, nargs="*")
    s.add_argument("--targets", nargs="*")
    s.add_argument("--models", nargs="*")
    s.add_argument("--tasks", nargs="*")
    s.add_argument("--chunks", nargs="*")
    s.add_argument("--yes", action="store_true", help="really submit")
    s.add_argument("--test-only", action="store_true", help="sbatch --test-only: start estimates, submits nothing")
    s.add_argument("--begin", default=None, help="sbatch --begin for every chunk")
    s.add_argument("--no-node-order", action="store_true", help="do not wait for our other jobs on the same node")
    s.add_argument("--serial-per-node", dest="serial_per_node", action="store_true", default=None)
    s.add_argument("--no-serial-per-node", dest="serial_per_node", action="store_false")
    s.add_argument("--ledger", default=None, help="default <out_root>/submitted.tsv")
    s = sub.add_parser("status")
    s.add_argument("--results", default=None, help="results folder (default <out_root>)")
    s.add_argument("--list", action="store_true", help="list failed and missing cells")
    s = sub.add_parser("retry", help="new chunks for failed or missing cells")
    s.add_argument("--results", default=None, help="results folder (default <out_root>)")
    s.add_argument("--write", action="store_true", help="write the retry chunk files")
    s.add_argument("--cells", dest="retry_cells", nargs="*", default=None, help="retry only these cell ids")
    s.add_argument("--workload", default=None,
                   help="replace the named cells' workload (e.g. from cap_workload.py); the original path is kept")
    s.add_argument("--time-limit", dest="time_limit", default=None, help="SLURM time limit (default: from the estimate)")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return {"plan": cmd_plan, "build": cmd_build, "submit": cmd_submit, "status": cmd_status,
            "retry": cmd_retry}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
