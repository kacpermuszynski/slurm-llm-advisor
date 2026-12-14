#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign
import node_order
import smoke

REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

R2_SHAPES: Dict[str, tuple] = {
    "code_completion": (256, 1024), "docstring_generation": (768, 128), "code_fixing": (1024, 1024),
    "rag": (1024, 128), "instruction_following": (256, 128), "multi_turn_chat": (512, 256),
    "summarization": (4096, 512),
}
R2_JOBS: List[tuple] = [
    ("llama-3.1-70b", 2, "sync"),
    ("llama-3.1-70b-w4a16", 1, "sync"),
    ("llama-3.1-8b", 1, "peak"),
    ("llama-3.1-8b-w4a16", 1, "peak"),
]
MODES = ("sync", "peak")
MAX_GPUS = 2
TARGET = "h86-pro6000"
CLIENT_CPUS = 2
SERVER_CORES_PER_GPU = 8
MAX_LEN = 8192
TIME = {"sync": "02:30:00", "peak": "06:00:00"}

SYNC_WARMUP = 2
SYNC_QUERIES = 10
SYNC_TIMEOUT_S = 900.0

PEAK_TIMEOUT_S = 200.0
RATE_START = 0.25
RATE_STEP = 1.5
STEP_S = 120.0
PLATEAU_GAIN = 0.05
MAX_STEPS = 20

APPROX_CHARS_PER_TOKEN = 4.0
FILLER = ("Batch jobs on a shared cluster process many records: survey answers, clinical letters, news documents and "
          "case reports, each handled by a language model on a GPU node that other users share. ")

Request = Callable[[str, Dict[str, Any], float], Dict[str, Any]]
Counter = Callable[[str], Optional[int]]


def filler_chars(chars: int, tag: str = "") -> str:
    body = (FILLER * (chars // len(FILLER) + 1))[:max(1, chars)]
    return f"[{tag}] {body}" if tag else body


def plan() -> List[Dict[str, Any]]:
    out = []
    for key, gpus, mode in R2_JOBS:
        for s, (pf, dc) in R2_SHAPES.items():
            out.append(dict(claim="R2", mode=mode, build=key, gpus=gpus, tp=gpus, shape=s, prefill=pf, decode=dc,
                            **({"warmup": SYNC_WARMUP, "queries": SYNC_QUERIES} if mode == "sync" else {})))
    return out


def tokenize_counter(server: str, model: str) -> Counter:
    import urllib.request

    def count(text: str) -> Optional[int]:
        body = json.dumps({"model": model, "prompt": text}).encode()
        req = urllib.request.Request(server.rstrip("/") + "/tokenize", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                d = json.loads(r.read().decode("utf-8"))
            n = d.get("count", len(d.get("tokens") or []))
            return int(n) if n else None
        except Exception:
            return None
    return count


def fit_chars(prefill: int, count: Optional[Counter]) -> Dict[str, Any]:
    tag = uuid.uuid4().hex
    chars = int(round(prefill * APPROX_CHARS_PER_TOKEN))
    if count is None:
        return dict(chars=chars, fit="approx-4-chars", fitted_tokens=None)
    n = count(filler_chars(chars, tag))
    if not n:
        return dict(chars=chars, fit="approx-4-chars (tokenize failed)", fitted_tokens=None)
    chars = max(1, int(round(chars * prefill / n)))
    n2 = count(filler_chars(chars, tag))
    return dict(chars=chars, fit="tokenize", fitted_tokens=n2)


def _payload(model: str, chars: int, decode: int) -> Dict[str, Any]:
    return {"model": model, "prompt": filler_chars(chars, uuid.uuid4().hex), "max_tokens": decode,
            "temperature": 0.0, "ignore_eos": True}


def run_sync_shape(server: str, model: str, prefill: int, decode: int, request: Request = campaign._stream_request,
                   warmup: int = SYNC_WARMUP, queries: int = SYNC_QUERIES, timeout: float = SYNC_TIMEOUT_S,
                   count: Optional[Counter] = None) -> Dict[str, Any]:
    url = server.rstrip("/") + "/v1/completions"
    fit = fit_chars(prefill, count)
    done, errors = [], []
    for k in range(warmup + queries):
        try:
            d = request(url, _payload(model, fit["chars"], decode), timeout)
        except Exception as e:
            if k >= warmup:
                errors.append(f"{type(e).__name__}: {e}"[:200])
            continue
        if k >= warmup:
            done.append(d)
    lat = [d["end"] - d["start"] for d in done]
    ttft = [d["ttft_s"] for d in done if d.get("ttft_s") is not None]
    comp = [d.get("completion_tokens") for d in done]
    return dict(claim="R2", mode="sync", model=model, prefill=prefill, decode=decode, warmup=warmup,
                queries=queries, completed=len(done), failed=len(errors), errors=errors[:5],
                complete=len(done) == queries,
                latency_mean_s=round(statistics.mean(lat), 4) if lat else None,
                latency_median_s=round(statistics.median(lat), 4) if lat else None,
                latency_s=[round(x, 4) for x in lat],
                ttft_mean_s=round(statistics.mean(ttft), 4) if ttft else None,
                prompt_tokens=[d.get("prompt_tokens") for d in done], completion_tokens=comp,
                decode_exact=bool(comp) and all(c == decode for c in comp), prompt_fit=fit)


class OpenLoop:

    def __init__(self, url: str, make_payload: Callable[[int], Dict[str, Any]], rate: float, request: Request,
                 timeout: float = PEAK_TIMEOUT_S, limit_s: Optional[float] = None, clock=time.monotonic,
                 sleep=time.sleep):
        self.url, self.make_payload, self.rate, self.request = url, make_payload, rate, request
        self.timeout, self.limit_s, self.clock, self.sleep = timeout, limit_s, clock, sleep
        self.done: List[Dict[str, Any]] = []
        self.errors: List[str] = []
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._threads: List[threading.Thread] = []
        self.sent = 0

    def _one(self, i: int) -> None:
        t_sched = self.clock()
        try:
            d = self.request(self.url, self.make_payload(i), self.timeout)
            d["sent_at"] = t_sched
            with self._lock:
                self.done.append(d)
        except Exception as e:
            with self._lock:
                self.errors.append(f"{type(e).__name__}: {e}"[:200])

    def _run(self) -> None:
        t0 = self.clock()
        while not self._stop.is_set():
            due = t0 + self.sent / self.rate
            if self.limit_s is not None and due - t0 >= self.limit_s:
                break
            wait = due - self.clock()
            if wait > 0:
                self.sleep(min(wait, 0.05))
                continue
            th = threading.Thread(target=self._one, args=(self.sent,), daemon=True)
            th.start()
            self._threads.append(th)
            self.sent += 1

    def start(self) -> "OpenLoop":
        self.t0 = self.clock()
        self._runner = threading.Thread(target=self._run, daemon=True)
        self._runner.start()
        return self

    def stop(self, wait: bool = True) -> None:
        self._stop.set()
        self._runner.join()
        if wait:
            for th in self._threads:
                th.join(self.timeout)


def completed_rate(done: List[Dict[str, Any]], t_from: float, t_to: float) -> float:
    n = sum(1 for d in done if t_from <= d.get("end", -1) < t_to)
    return n / (t_to - t_from) if t_to > t_from else 0.0


def run_peak_shape(server: str, model: str, prefill: int, decode: int, request: Request = campaign._stream_request,
                   rate_start: float = RATE_START, step: float = RATE_STEP, step_s: float = STEP_S,
                   gain: float = PLATEAU_GAIN, max_steps: int = MAX_STEPS, clock=time.monotonic,
                   sleep=time.sleep, count: Optional[Counter] = None) -> Dict[str, Any]:
    url = server.rstrip("/") + "/v1/completions"
    fit = fit_chars(prefill, count)

    def payload(_: int) -> Dict[str, Any]:
        return _payload(model, fit["chars"], decode)

    steps, rate, best = [], rate_start, 0.0
    for _ in range(max_steps):
        loop = OpenLoop(url, payload, rate, request, limit_s=step_s, clock=clock, sleep=sleep)
        t0 = clock()
        loop.start()
        loop._runner.join()
        t1 = clock()
        loop.stop(wait=True)
        qps = completed_rate(loop.done, t0, t1 + 1e-9)
        steps.append(dict(rate=round(rate, 4), sent=loop.sent, completed=len(loop.done), failed=len(loop.errors),
                          completed_qps=round(qps, 4)))
        if qps < best * (1 + gain):
            break
        best = max(best, qps)
        rate *= step
    peak = max(s["completed_qps"] for s in steps)
    return dict(claim="R2", mode="peak", model=model, prefill=prefill, decode=decode, peak_qps=peak, steps=steps,
                prompt_fit=fit)


R2_DEFAULT_VENV = ".venv"


def job_venv() -> str:
    return os.environ.get("H1_VENV") or R2_DEFAULT_VENV


def jobs(cfg: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    cfg = cfg or smoke.load_config(smoke.DEFAULT_CONFIG)
    t = cfg["targets"][TARGET]
    out = []
    for key, g, mode in R2_JOBS:
        if g > MAX_GPUS:
            raise ValueError(f"{key}: {g} GPUs, more than the {MAX_GPUS} R2 may use")
        cores = SERVER_CORES_PER_GPU * g
        out.append(dict(mode=mode, model=key, gpus=g, server_cores=cores, cpus=cores + CLIENT_CPUS, max_len=MAX_LEN,
                        time=TIME[mode], venv=job_venv(), partition=t["partition"], nodelist=t["nodelist"],
                        gres=smoke.gres_with_count(t["gres"], g), mem=smoke.mem_for(t, g)))
    return out


def sbatch_command(job: Dict[str, Any], after: Optional[List[str]] = None) -> List[str]:
    return ["sbatch", *node_order.dependency_args(after or []), f"--partition={job['partition']}", f"--nodelist={job['nodelist']}", f"--gres={job['gres']}",
            f"--cpus-per-task={job['cpus']}", f"--mem={job['mem']}", f"--time={job['time']}",
            f"--job-name=h1r2{job['mode']}_{job['model']}",
            "slurm/h1_replication.sbatch", job["mode"], job["model"], str(job["gpus"]), str(job["server_cores"]),
            str(job["max_len"])]


def check_models(selected: List[Dict[str, Any]], cfg: Dict[str, Any]) -> List[str]:
    problems = []
    for key in sorted({j["model"] for j in selected}):
        problem = smoke.weights_problem(cfg, key)
        if problem:
            problems.append(f"{key}: {problem}")
    return problems


def _emit(obj: Any, out: Optional[str]) -> None:
    text = json.dumps(obj, indent=1)
    if out:
        p = os.path.abspath(os.path.expanduser(out))
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="R2's cells (model build x shape), nothing run")
    p.add_argument("--out")
    for mode in MODES:
        q = sub.add_parser(mode, help="Table 5: one query at a time, latency per query" if mode == "sync"
                           else "Table 6's 8B row: peak queries per second (rising open-loop rate)")
        q.add_argument("--server", required=True)
        q.add_argument("--model", required=True)
        q.add_argument("--shape", required=True, choices=sorted(R2_SHAPES))
        q.add_argument("--no-tokenize", action="store_true", help="size prompts at ~4 characters per token")
        if mode == "sync":
            q.add_argument("--warmup", type=int, default=SYNC_WARMUP)
            q.add_argument("--queries", type=int, default=SYNC_QUERIES)
        else:
            q.add_argument("--step-s", type=float, default=STEP_S)
        q.add_argument("--out")
    p3 = sub.add_parser("submit", help="sbatch commands for the R2 jobs; a dry run unless --yes or --test-only")
    p3.add_argument("--model", help="only this model key")
    p3.add_argument("--yes", action="store_true", help="submit (only after a one-job try)")
    p3.add_argument("--test-only", action="store_true", help="sbatch --test-only: when would it start")
    p3.add_argument("--no-node-order", action="store_true",
                    help="do not wait for our other jobs on h86 (default: a 2-GPU job waits for all our jobs "
                         "there, a 1-GPU job for our multi-GPU jobs there; jobs of this call see each other)")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        cells = plan()
        _emit({"cells": len(cells), "plan": cells}, a.out)
    elif a.cmd == "submit":
        cfg = smoke.load_config(smoke.DEFAULT_CONFIG)
        sel = [j for j in jobs(cfg) if not a.model or j["model"] == a.model]
        if not sel:
            print("[!] no job matches", file=sys.stderr)
            return 1
        if a.yes or a.test_only:
            problems = check_models(sel, cfg)
            if problems:
                for p_ in problems:
                    print(f"[!] {p_}", file=sys.stderr)
                return 1
        queue: Optional[List[node_order.Job]] = None
        if (a.yes or a.test_only) and not a.no_node_order:
            queue = node_order.squeue_jobs()
            if queue is None:
                print("[!] cannot read squeue: refusing (node order); --no-node-order to skip it",
                      file=sys.stderr)
                return 1
        for j in sel:
            after = node_order.wait_for(j["nodelist"], j["gpus"], queue) if queue is not None else []
            cmd = sbatch_command(j, after)
            print(f"# {j['model']} ({j['mode']}): venv {j['venv']}")
            if queue is not None:
                print("# " + node_order.describe(j["nodelist"], j["gpus"], after))
            elif not (a.yes or a.test_only):
                print(f"# node order: read from squeue when submitting ({j['nodelist']}, {j['gpus']} GPU(s))")
            if a.test_only:
                res = subprocess.run(smoke.with_test_only(cmd), capture_output=True, text=True)
                print(smoke.test_only_estimate(res.stderr + res.stdout))
            elif a.yes:
                os.makedirs(os.path.join(REPO_ROOT, "results", "h1_replication"), exist_ok=True)
                res = subprocess.run(cmd, capture_output=True, text=True)
                out = (res.stdout or res.stderr).strip()
                print(out)
                if queue is not None and res.returncode == 0:
                    node_order.record(queue, node_order.job_id_from_sbatch(out), j["nodelist"], j["gpus"])
            else:
                print(" ".join(cmd))
        if not (a.yes or a.test_only):
            print(f"(dry run: {len(sel)} job(s), nothing submitted)")
    else:
        pf, dc = R2_SHAPES[a.shape]
        count = None if a.no_tokenize else tokenize_counter(a.server, a.model)
        if a.cmd == "sync":
            rec = run_sync_shape(a.server, a.model, pf, dc, warmup=a.warmup, queries=a.queries, count=count)
        else:
            rec = run_peak_shape(a.server, a.model, pf, dc, step_s=a.step_s, count=count)
        _emit(dict(rec, shape=a.shape), a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
