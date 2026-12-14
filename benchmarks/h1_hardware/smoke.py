#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import hashlib
import json
import os
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import node_order

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_CONFIG = os.path.join(REPO_ROOT, "benchmarks", "h1_hardware", "smoke_config.json")
RESULTS_DIR = os.path.join("results", "h1_smoke")
TRY_RESULTS_DIR = os.path.join("results", "h1_try")
TRY_SETUPS = os.path.join(REPO_ROOT, "benchmarks", "h1_hardware", "try_setups.json")
EXCLUSIONS = os.path.join(REPO_ROOT, "benchmarks", "h1_hardware", "smoke_exclusions.json")
SOURCE_FILE = ".h1_source.json"
SCHEMA_VERSION = 1

CSV_FIELDS = [
    "model_key", "repo", "revision", "precision", "target", "node", "gpu_name", "compute_cap", "gpu_total_gib",
    "status", "reason", "status_at_run", "reason_at_run", "startup_s", "kv_cache_tokens", "max_concurrency_at_max_len", "max_model_len",
    "model_load_gib", "quantization", "dtype", "throughput_tok_s", "completed_requests", "failed_requests",
    "mean_prompt_tokens", "mean_completion_tokens", "median_request_latency_s", "concurrency",
    "max_num_seqs_limit", "max_model_len_limit", "max_model_len_estimate", "attempts", "first_attempt_s",
    "vllm_extra_args", "load_failure_cause",
    "available_kv_gib", "cuda_graph_gib", "compile_s", "running_reqs_median", "running_reqs_max",
    "consumed_gib", "peak_activation_gib", "profiling_run_s", "setup", "excluded", "note",
    "gpu_power_mean_w", "gpu_power_max_w", "gpu_power_capped_share", "gpu_sm_clock_mean_mhz", "gpu_telemetry_samples",
    "measure_seconds", "vllm_version", "torch_version", "cuda_version", "slurm_job_id",
    "deployed_revision", "timestamp",
]


def load_config(path: str = DEFAULT_CONFIG) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def models_dir(cfg: Dict[str, Any]) -> str:
    return os.path.expanduser(os.environ.get("H1_MODELS_DIR") or cfg.get("models_dir_default", "~/models/h1"))


def plan_pairs(cfg: Dict[str, Any], allow_unverified: bool = False) -> List[Dict[str, Any]]:
    pairs = []
    for mkey, m in cfg["models"].items():
        if int(m.get("version", 1)) > 1:
            continue
        for tkey, t in cfg["targets"].items():
            attempt, why, notes = True, "", []
            if not t.get("enabled", True):
                attempt, why = False, "target_disabled"
            elif t.get("only_models") and mkey not in t["only_models"]:
                attempt, why = False, "not_planned_for_target"
            elif not m.get("enabled", True):
                attempt, why = False, "disabled"
            elif not m.get("repo"):
                attempt, why = False, "no_repo"
            elif not m.get("verified", False) and not allow_unverified:
                attempt, why = False, "repo_unverified"
            elif m["est_weights_gb"] >= t["vram_gb"] * 0.95:
                attempt, why = False, "weights_exceed_vram"
            cc = t.get("compute_cap")
            if attempt and cc is not None and cc < 8.0 and m.get("known_issue_turing"):
                notes.append("known Turing issue: attempt to confirm")
            if attempt and m["est_weights_gb"] >= t["vram_gb"] * 0.8:
                notes.append("borderline: little room for KV cache")
            pairs.append({"model": mkey, "target": tkey, "attempt": attempt, "skip_reason": why,
                          "notes": "; ".join(notes)})
    return pairs


def cmd_plan(args) -> int:
    cfg = load_config(args.config)
    pairs = plan_pairs(cfg, args.allow_unverified)
    width = max(len(p["model"]) for p in pairs)
    for p in pairs:
        state = "ATTEMPT" if p["attempt"] else f"skip ({p['skip_reason']})"
        extra = f"  [{p['notes']}]" if p["notes"] else ""
        print(f"{p['model']:<{width}}  {p['target']:<14}  {state}{extra}")
    print(f"\n{sum(p['attempt'] for p in pairs)} of {len(pairs)} pairs will be attempted.")
    return 0


REVISIONS_FILE = "revisions.json"


def load_revisions(mdir: str) -> Dict[str, Any]:
    path = os.path.join(mdir, REVISIONS_FILE)
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def pinned_revision(model: Dict[str, Any], key: str, revisions: Dict[str, Any]) -> Optional[str]:
    if model.get("revision"):
        return model["revision"]
    if key in revisions and revisions[key].get("repo") == model.get("repo"):
        return revisions[key]["revision"]
    return None


def home_copy_reason(model: Dict[str, Any]) -> Tuple[bool, str]:
    lp = local_path(model)
    if "$" in lp:
        return False, f"local copy {lp}: variable not set, cannot check it; not downloaded"
    if os.path.isfile(os.path.join(lp, "config.json")):
        return False, f"uses its local copy {lp}; not downloaded"
    return True, f"local copy {lp} has no config.json: downloading into the models dir instead"


def cmd_download(args) -> int:
    cfg = load_config(args.config)
    keys = args.models or [k for k, m in cfg["models"].items()
                           if m.get("enabled", True) and m.get("repo") and (m.get("verified") or args.allow_unverified)]
    mdir = models_dir(cfg)
    revisions = load_revisions(mdir)
    api = snapshot_download = None
    if not args.dry_run:
        from huggingface_hub import HfApi, snapshot_download
        os.makedirs(mdir, exist_ok=True)
        api = HfApi()
    for key in keys:
        m = cfg["models"][key]
        extra: Dict[str, Any] = {}
        if m.get("local_path"):
            fetch, why = home_copy_reason(m)
            print(f"[*] {key}: {why}")
            if not fetch:
                continue
            extra["ignore_patterns"] = ["original/*"]
        target_dir = os.path.join(mdir, key)
        pin = pinned_revision(m, key, revisions)
        print(f"[*] {key}: {m['repo']} @ {pin or 'latest'} -> {target_dir}")
        size = f"about {m['est_weights_gb']} GB of weights" if m.get("est_weights_gb") else "size unknown"
        print(f"    {size}; check free space first: df -h ~ and quota -s")
        if args.dry_run:
            skip = f", skipping {' '.join(extra['ignore_patterns'])}" if extra else ""
            print(f"    dry run: nothing fetched{skip}")
            continue
        try:
            sha = api.model_info(m["repo"], revision=pin).sha
            snapshot_download(m["repo"], revision=sha, local_dir=target_dir, **extra)
        except Exception as e:
            print(f"[!] {key}: download failed: {e}", file=sys.stderr)
            continue
        entry = {"repo": m["repo"], "revision": sha, "downloaded": dt.datetime.now().isoformat(timespec="seconds")}
        with open(os.path.join(target_dir, SOURCE_FILE), "w", encoding="utf-8") as f:
            json.dump(entry, f, indent=2)
        if key in revisions and revisions[key].get("revision") != sha:
            print(f"[!] {key}: revision changed from {revisions[key]['revision']} to {sha}")
        revisions[key] = entry
        with open(os.path.join(mdir, REVISIONS_FILE), "w", encoding="utf-8") as f:
            json.dump(revisions, f, indent=2)
        print(f"[+] {key}: revision {sha}")
    return 0


def local_path(model: Dict[str, Any]) -> Optional[str]:
    p = model.get("local_path")
    return os.path.expanduser(os.path.expandvars(p)) if p else None


def resolve_model(cfg: Dict[str, Any], key: str) -> str:
    lp = local_path(cfg["models"][key])
    if lp and os.path.isfile(os.path.join(lp, "config.json")):
        return lp
    local = os.path.join(models_dir(cfg), key)
    if os.path.isfile(os.path.join(local, "config.json")):
        return local
    return cfg["models"][key]["repo"]


def weights_problem(cfg: Dict[str, Any], key: str) -> Optional[str]:
    path = resolve_model(cfg, key)
    lp = local_path(cfg["models"][key])
    if lp and path != lp and not os.path.isfile(os.path.join(path, SOURCE_FILE)):
        return (f"local copy {lp} has no config.json (not in Hugging Face format, or the path is wrong) and there is "
                f"no finished download (smoke.py download {key} --missing-local-copy)")
    if not os.path.isdir(path):
        return f"weights not downloaded; run 'smoke.py download {key}' first"
    return None


def cmd_resolve(args) -> int:
    print(resolve_model(load_config(args.config), args.model_key))
    return 0


def vllm_args_for(cfg: Dict[str, Any], model_key: str, target_key: Optional[str] = None) -> List[str]:
    out = list(cfg["models"][model_key].get("extra_vllm_args", []))
    if target_key:
        out += cfg["targets"].get(target_key, {}).get("extra_vllm_args", [])
    return out


def cmd_vllm_args(args) -> int:
    for a in vllm_args_for(load_config(args.config), args.model_key, getattr(args, "target", None)):
        print(a)
    return 0


def next_max_model_len(estimate: int, current: int, min_len: int = 1024, margin: float = 0.9, step: int = 256):
    candidate = int(estimate * margin) // step * step
    if candidate >= current or candidate < min_len:
        return None
    return candidate


def cmd_next_len(args) -> int:
    n = next_max_model_len(args.estimate, args.current)
    if n:
        print(n)
    return 0


def cmd_free_port(args) -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        print(s.getsockname()[1])
    return 0


def _num(s: str) -> float:
    return float(s.replace(",", "").replace("_", ""))


def parse_vllm_log(text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    m = re.search(r"GPU KV cache size:\s*([\d,_.]+)\s*tokens", text)
    if m:
        out["kv_cache_tokens"] = int(_num(m.group(1)))
    m = re.search(r"Maximum concurrency for ([\d,_]+) tokens per request:\s*([\d.,]+)x", text)
    if m:
        out["max_model_len"] = int(_num(m.group(1)))
        out["max_concurrency_at_max_len"] = _num(m.group(2))
    m = re.search(r"# GPU blocks:\s*(\d+)", text)
    if m and "kv_cache_tokens" not in out:
        out["gpu_blocks"] = int(m.group(1))
    m = re.search(r"Model loading took\s*([\d.]+)\s*GiB", text)
    if m:
        out["model_load_gib"] = float(m.group(1))
    m = re.search(r"quantization=([A-Za-z0-9_\-]+)", text)
    if m and m.group(1) != "None":
        out["quantization"] = m.group(1)
    m = re.search(r"Available KV cache memory:\s*([\d.]+)\s*GiB", text)
    if m:
        out["available_kv_gib"] = float(m.group(1))
    m = re.search(r"Graph capturing finished in \d+ secs?, took\s*(-?[\d.]+)\s*GiB", text)
    if m:
        out["cuda_graph_gib"] = float(m.group(1))
    m = re.search(r"Actual usage is\s*([\d.]+)\s*GiB for consumed memory.*?([\d.]+)\s*GiB for peak activation", text)
    if m:
        out["consumed_gib"], out["peak_activation_gib"] = float(m.group(1)), float(m.group(2))
    m = re.search(r"Initial profiling/warmup run took\s*([\d.]+)\s*s", text)
    if m:
        out["profiling_run_s"] = float(m.group(1))
    compiles = [float(x) for x in re.findall(r"torch\.compile took\s*([\d.]+)\s*s", text)]
    if compiles:
        out["compile_s"] = round(sum(compiles), 2)
    running = sorted(int(x) for x in re.findall(r"Running:\s*(\d+)\s*reqs", text) if int(x) > 0)
    if running:
        out["running_reqs_median"] = running[len(running) // 2]
        out["running_reqs_max"] = running[-1]
    m = re.search(r"vLLM API server version\s*([0-9][^\s,]*)", text) or re.search(r"\bvLLM version\s*([0-9][^\s,]*)", text)
    if m:
        out["vllm_version_log"] = m.group(1)
    return out


FAILURE_PATTERNS: List[Tuple[str, str]] = [
    ("access_denied", r"(GatedRepoError|401 Client Error|Cannot access gated repo|Access to model .* is restricted)"),
    ("shm_lost", r"(has no attribute 'shared_memory'|FileNotFoundError: .*psm_)"),
    ("kernel_shared_memory", r"(OutOfResources|out of resource: shared memory|shared memory \(\d+ > \d+\))"),
    ("unsupported_dtype", r"(Bfloat16 is only supported|bfloat16 is not supported)"),
    ("unsupported_gpu", r"(no kernel image is available|requires (a )?(GPU with )?compute capability|compute capability [\d.]+ is not supported|is not supported on (this|your) GPU|requires .*(sm_?8|Ampere))"),
    ("kv_cache_too_small", r"(larger than the maximum number of tokens that can be stored in KV cache|No available memory for the cache blocks|KV cache is needed, which is larger than)"),
    ("oom", r"(CUDA out of memory|OutOfMemoryError|torch\.OutOfMemoryError|allocation failed with OOM)"),
    ("sequence_state_limit", r"exceeds available Mamba cache blocks"),
    ("unsupported_architecture", r"(Model architectures? \[.*\] (are|is) not supported|not supported for now|Unrecognized model)"),
    ("model_not_found", r"(RepositoryNotFoundError|404 Client Error|does not appear to have a file named config\.json)"),
]


_NON_FATAL = re.compile(r"\b(INFO|WARNING|DEBUG)\b|UserWarning|FutureWarning|DeprecationWarning")
_EXCEPTION = re.compile(r"\b[A-Za-z_][\w.]*(Error|Exception|OutOfResources)\b: ")
REASON_MAX = 800
_GENERIC = re.compile(r"(Engine core initialization failed|See root cause above|EngineDeadError|EngineCore encountered an issue)")


def classify_failure(text: str) -> Tuple[str, str]:
    candidates = [l.strip() for l in text.splitlines() if l.strip() and not _NON_FATAL.search(l)]
    exceptions = [l for l in candidates if _EXCEPTION.search(l) and not _GENERIC.search(l)]
    if exceptions:
        root = exceptions[-1]
        for status, pattern in FAILURE_PATTERNS:
            if re.search(pattern, root):
                return status, root[:REASON_MAX]
        return "error", root[:REASON_MAX]
    for status, pattern in FAILURE_PATTERNS:
        for line in reversed(candidates):
            if re.search(pattern, line):
                return status, line[:REASON_MAX]
    errors = [l for l in candidates if re.search(r"(Error|Exception|ERROR|Traceback|error:)", l)]
    specific = [l for l in errors if not re.search(r"(Engine core initialization failed|See root cause above|Traceback \(most recent)", l)]
    if specific or errors:
        return "error", (specific or errors)[-1][:REASON_MAX]
    tail = [l.strip() for l in text.splitlines() if l.strip()][-1:]
    return "error", (tail[0][:REASON_MAX] if tail else "empty log")


FILLER = (
    "Batch inference on a shared research cluster processes many independent records, such as clinical notes, "
    "survey answers or scientific abstracts. Each record is anonymised, translated or summarised by a language "
    "model running on a single GPU node that other users share. "
)


def make_prompt(approx_tokens: int) -> str:
    body = (FILLER * (approx_tokens * 4 // len(FILLER) + 1))[: approx_tokens * 4]
    return f"[{uuid.uuid4().hex}] {body}\n\nSummarise the text above in detail."


def _post(url: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def measure_throughput(server_url: str, model: str, concurrency: int, prompt_tokens: int,
                       output_tokens: int, measure_seconds: float, warmup_requests: int = 4) -> Dict[str, Any]:
    url = server_url.rstrip("/") + "/v1/completions"

    def payload() -> Dict[str, Any]:
        return {"model": model, "prompt": make_prompt(prompt_tokens), "max_tokens": output_tokens,
                "temperature": 0.0, "ignore_eos": True}

    for _ in range(warmup_requests):
        _post(url, payload(), timeout=600)

    done: List[Tuple[float, float, int, int]] = []
    errors: List[str] = []
    lock = threading.Lock()
    t0 = time.monotonic()
    deadline = t0 + measure_seconds

    def worker():
        while time.monotonic() < deadline:
            start = time.monotonic()
            try:
                usage = _post(url, payload(), timeout=900).get("usage", {})
                with lock:
                    done.append((start, time.monotonic(), usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)))
            except Exception as e:
                with lock:
                    errors.append(f"{type(e).__name__}: {e}"[:200])

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if not done:
        return {"completed_requests": 0, "failed_requests": len(errors), "errors_sample": errors[:5]}
    t_end = max(d[1] for d in done)
    return {
        "throughput_tok_s": round(sum(d[3] for d in done) / (t_end - t0), 2),
        "completed_requests": len(done),
        "failed_requests": len(errors),
        "mean_prompt_tokens": round(statistics.mean(d[2] for d in done), 1),
        "mean_completion_tokens": round(statistics.mean(d[3] for d in done), 1),
        "median_request_latency_s": round(statistics.median(d[1] - d[0] for d in done), 3),
        "errors_sample": errors[:5],
    }


def _versions() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    try:
        import torch
        out["torch_version"] = torch.__version__
        out["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            out["gpu_name"] = torch.cuda.get_device_name(0)
            major, minor = torch.cuda.get_device_capability(0)
            out["compute_cap"] = f"{major}.{minor}"
            out["gpu_total_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
    except Exception:
        pass
    try:
        import vllm
        out["vllm_version"] = vllm.__version__
    except Exception:
        pass
    return out


def _deployed_revision() -> str:
    try:
        res = subprocess.run(["git", "-C", REPO_ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    except OSError:
        return "unknown"
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def load_failure(vllm_log_path: str) -> Dict[str, Any]:
    if not vllm_log_path or not os.path.isfile(vllm_log_path):
        return {}
    with open(vllm_log_path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    if "EngineDeadError" not in text and "EngineCore encountered an issue" not in text:
        return {}
    cause, line = classify_failure(text)
    return {"status": "died_under_load", "load_failure_cause": cause, "reason": line}


def _campaign():
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import campaign
    return campaign


def run_workload(server_url: str, model: str, workload: str, limit: Optional[int], concurrency: int,
                 out_dir: str, request=None) -> Dict[str, Any]:
    campaign = _campaign()
    request = request or campaign._stream_request
    recs = campaign.load_workload(workload)
    with open(os.path.expanduser(workload), "rb") as f:
        info: Dict[str, Any] = {"workload": workload, "workload_sha256": hashlib.sha256(f.read()).hexdigest(),
                                "workload_file_records": len(recs), "workload_limit": limit}
    os.makedirs(out_dir, exist_ok=True)
    path = workload
    if limit and limit < len(recs):
        recs = recs[:limit]
        path = os.path.join(out_dir, "workload_used.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)

    failures: List[Dict[str, Any]] = []
    lock = threading.Lock()

    def recording(url, body, timeout, keep_text=False):
        try:
            return request(url, body, timeout, keep_text=keep_text)
        except Exception as e:
            message = ""
            if isinstance(e, urllib.error.HTTPError):
                try:
                    message = e.read().decode("utf-8", "replace")
                except Exception:
                    pass
                finally:
                    e.close()
            with lock:
                if len(failures) < 5:
                    failures.append({"endpoint": url.split("/v1/")[-1], "http_status": getattr(e, "code", None),
                                     "error": f"{type(e).__name__}: {e}"[:300], "server_message": message[:REASON_MAX]})
            raise

    outputs = os.path.join(out_dir, "outputs.jsonl")
    m = campaign.measure_workload(server_url, model, {"workload": path, "concurrency": concurrency},
                                  request=recording, outputs_path=outputs)
    with open(outputs, encoding="utf-8") as f:
        done = {r["id"]: r for r in map(json.loads, f)}
    forced = [r for r in recs if r.get("extra", {}).get("ignore_eos") and r["id"] in done]
    token_ids = [r for r in recs if isinstance(r.get("prompt"), list)]
    answered = [r for r in token_ids if r["id"] in done]
    m.update(info, failures_first=failures, token_id_prompt_records=len(token_ids),
             token_id_prompt_completed=len(answered),
             prompt_token_count_mismatches=sum(done[r["id"]]["prompt_tokens"] != len(r["prompt"]) for r in answered),
             ignore_eos_completed=len(forced),
             output_length_mismatches=sum(done[r["id"]]["completion_tokens"] != r["max_tokens"] for r in forced))
    if m.get("failed_requests", 0) or m.get("completed_requests", 0) < len(recs):
        first = failures[0] if failures else {}
        reason = (f"HTTP {first['http_status']}: {first['server_message'] or first['error']}" if first
                  else "; ".join(m.get("errors_sample", [])))
        m.update(status="requests_failed", reason=reason[:REASON_MAX])
    elif m["output_length_mismatches"]:
        m.update(status="output_length_mismatch",
                 reason=f"{m['output_length_mismatches']} of {len(forced)} ignore_eos requests did not "
                        "generate exactly max_tokens tokens")
    else:
        m.update(status="ok", reason="")
    return m


def cmd_probe(args) -> int:
    cfg = load_config(args.config)
    m = cfg["models"][args.model_key]
    base = cfg["baseline"]
    concurrency = base["concurrency"]
    measure_s = getattr(args, "measure_seconds", None) or base["measure_seconds"]
    if args.max_num_seqs_limit and args.max_num_seqs_limit < concurrency:
        concurrency = args.max_num_seqs_limit
    workload = getattr(args, "workload", None)
    if workload:
        concurrency, measure_s = args.concurrency or base["concurrency"], None
    result: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "model_key": args.model_key, "repo": m.get("repo", ""),
        "precision": m.get("precision", ""), "target": args.target, "node": socket.gethostname().split(".")[0],
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""), "dtype": args.dtype, "startup_s": args.startup_s,
        "concurrency": concurrency, "measure_seconds": measure_s,
        "max_num_seqs_limit": args.max_num_seqs_limit, "first_attempt_s": args.first_attempt_s,
        "max_model_len_limit": getattr(args, "max_model_len_limit", None), "attempts": getattr(args, "attempts", 1),
        "max_model_len_estimate": getattr(args, "max_model_len_estimate", None),
        "vllm_extra_args": (args.vllm_extra_args if getattr(args, "vllm_extra_args", None) is not None
                            else " ".join(vllm_args_for(cfg, args.model_key, args.target))),
        "setup": getattr(args, "setup", None) or "",
        "deployed_revision": _deployed_revision(), "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
    }
    src = os.path.join(args.model_path, SOURCE_FILE) if args.model_path else ""
    if src and os.path.isfile(src):
        with open(src, encoding="utf-8") as f:
            result["revision"] = json.load(f).get("revision", "")
    result.update(_versions())

    log_text = ""
    if args.vllm_log and os.path.isfile(args.vllm_log):
        with open(args.vllm_log, encoding="utf-8", errors="replace") as f:
            log_text = f.read()
    result.update(parse_vllm_log(log_text))

    if args.server_state != "up":
        status, reason = classify_failure(log_text)
        if args.server_state == "timeout" and status == "error":
            status, reason = "start_timeout", f"server not healthy after {args.startup_s}s"
        result.update({"status": status, "reason": reason})
    elif workload:
        try:
            result.update(run_workload(args.server_url, args.model_key, workload, args.workload_limit, concurrency,
                                       os.path.dirname(os.path.abspath(args.out))))
            if result["status"] != "ok":
                result.update(load_failure(args.vllm_log))
        except Exception as e:
            result.update({"status": "requests_failed", "reason": f"{type(e).__name__}: {e}"[:300]})
    else:
        try:
            result.update(measure_throughput(args.server_url, args.model_key, concurrency,
                                             base["prompt_tokens"], base["output_tokens"], measure_s))
            if args.vllm_log and os.path.isfile(args.vllm_log):
                with open(args.vllm_log, encoding="utf-8", errors="replace") as f:
                    after = parse_vllm_log(f.read())
                result.update({k: after[k] for k in ("running_reqs_median", "running_reqs_max") if k in after})
            ok = result.get("completed_requests", 0) > 0 and result.get("failed_requests", 0) == 0
            result.update({"status": "ok" if ok else "requests_failed",
                           "reason": "" if ok else "; ".join(result.get("errors_sample", []))[:300]})
            if not ok:
                result.update(load_failure(args.vllm_log))
        except Exception as e:
            result.update({"status": "requests_failed", "reason": f"{type(e).__name__}: {e}"[:300]})

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: result.get(k) for k in ("model_key", "target", "status", "reason", "startup_s",
                                                   "kv_cache_tokens", "throughput_tok_s")}, indent=2))
    return 0


def reclassify(result: Dict[str, Any], vllm_log_path: str) -> Dict[str, Any]:
    out = dict(result)
    if result.get("status") == "requests_failed":
        died = load_failure(vllm_log_path)
        if died:
            out["status_at_run"], out["reason_at_run"] = result.get("status"), result.get("reason")
            out.update(died)
        return out
    if result.get("status") == "ok" or not os.path.isfile(vllm_log_path):
        return out
    with open(vllm_log_path, encoding="utf-8", errors="replace") as f:
        status, reason = classify_failure(f.read())
    if status == "error" and result.get("status") == "start_timeout":
        return out
    out["status_at_run"], out["reason_at_run"] = result.get("status"), result.get("reason")
    out["status"], out["reason"] = status, reason
    return out


def summarize_gpu_telemetry(csv_path: str, start: Optional[dt.datetime] = None,
                            end: Optional[dt.datetime] = None) -> Dict[str, Any]:
    if not csv_path or not os.path.isfile(csv_path):
        return {}
    power, clocks, capped, n = [], [], 0, 0
    with open(csv_path, encoding="utf-8", errors="replace") as f:
        rows = list(csv.reader(f, skipinitialspace=True))
    if not rows or not rows[0] or not rows[0][0].startswith("timestamp"):
        return {}
    head = [h.split(" [")[0].strip() for h in rows[0]]
    col = {h: i for i, h in enumerate(head)}

    def num(v: str) -> Optional[float]:
        m = re.match(r"\s*(-?[\d.]+)", v or "")
        return float(m.group(1)) if m else None

    for r in rows[1:]:
        if len(r) != len(head):
            continue
        try:
            t = dt.datetime.strptime(r[col["timestamp"]].strip(), "%Y/%m/%d %H:%M:%S.%f")
        except ValueError:
            continue
        if (start and t < start) or (end and t > end):
            continue
        n += 1
        if "power.draw" in col and num(r[col["power.draw"]]) is not None:
            power.append(num(r[col["power.draw"]]))
        sm_col = col.get("clocks.sm", col.get("clocks.current.sm"))
        if sm_col is not None and num(r[sm_col]) is not None:
            clocks.append(num(r[sm_col]))
        cap_col = col.get("clocks_event_reasons.sw_power_cap")
        if cap_col is not None and r[cap_col].strip() == "Active":
            capped += 1
    if not n:
        return {}
    out: Dict[str, Any] = {"gpu_telemetry_samples": n}
    if power:
        out.update(gpu_power_mean_w=round(sum(power) / len(power), 1), gpu_power_max_w=round(max(power), 1))
    if clocks:
        out["gpu_sm_clock_mean_mhz"] = round(sum(clocks) / len(clocks))
    if "clocks_event_reasons.sw_power_cap" in col:
        out["gpu_power_capped_share"] = round(capped / n, 3)
    return out


def enrich_from_log(result: Dict[str, Any], vllm_log_path: str) -> Dict[str, Any]:
    out = dict(result)
    if not os.path.isfile(vllm_log_path):
        return out
    with open(vllm_log_path, encoding="utf-8", errors="replace") as f:
        for k, v in parse_vllm_log(f.read()).items():
            if out.get(k) in (None, ""):
                out[k] = v
    return out


def mark_exclusions(result: Dict[str, Any], exclusions: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(result)
    job = str(result.get("slurm_job_id", ""))
    out["excluded"] = exclusions.get("jobs", {}).get(job, "")
    notes = [n for lo, hi, n in exclusions.get("note_ranges", []) if job.isdigit() and lo <= int(job) <= hi]
    out["note"] = "" if out["excluded"] else "; ".join(notes)
    return out


def load_exclusions(path: str = EXCLUSIONS) -> Dict[str, Any]:
    if not path or not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cmd_collect(args) -> int:
    exclusions = load_exclusions(getattr(args, "exclusions", EXCLUSIONS))
    rows = []
    for path in sorted(glob.glob(os.path.join(args.results_dir, "**", "result.json"), recursive=True)):
        with open(path, encoding="utf-8") as f:
            log = os.path.join(os.path.dirname(path), "vllm.log")
            row = mark_exclusions(enrich_from_log(reclassify(json.load(f), log), log), exclusions)
            row.update(summarize_gpu_telemetry(os.path.join(os.path.dirname(path), "env", "gpu_telemetry.csv")))
            rows.append(row)
    if not rows:
        print(f"[!] No result.json files under {args.results_dir}", file=sys.stderr)
        return 1
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CSV_FIELDS})
    print(f"[+] {len(rows)} results -> {args.out}")
    return 0


def sbatch_command(cfg: Dict[str, Any], model_key: str, target_key: str) -> List[str]:
    t = cfg["targets"][target_key]
    return [
        "sbatch",
        f"--partition={t['partition']}", f"--nodelist={t['nodelist']}", f"--gres={t['gres']}",
        f"--mem={t['mem']}", f"--cpus-per-task={cfg['cpus_per_task']}", f"--time={cfg['job_time']}",
        f"--job-name=h1smoke_{model_key}_{target_key}",
        "slurm/h1_smoke.sbatch", model_key, target_key,
    ]


def test_only_estimate(output: str) -> str:
    for line in output.splitlines():
        m = re.search(r"(Job \d+ to start at .*)", line)
        if m:
            return m.group(1).strip()
    lines = [l.strip() for l in output.splitlines()
             if l.strip() and not re.match(r"^sbatch:\s*(=+|\[|HPC |>>>|UWAGA|Strona|\s*$)", l.strip())]
    return (lines[-1] if lines else "no estimate in sbatch output")[:300]


def with_test_only(cmd: List[str]) -> List[str]:
    return cmd[:1] + ["--test-only"] + cmd[1:]


def cmd_submit(args) -> int:
    cfg = load_config(args.config)
    pairs = [p for p in plan_pairs(cfg, args.allow_unverified) if p["attempt"]]
    if args.models:
        pairs = [p for p in pairs if p["model"] in args.models]
    if args.targets:
        pairs = [p for p in pairs if p["target"] in args.targets]
    if not args.dry_run:
        os.makedirs(RESULTS_DIR, exist_ok=True)
    ledger = os.path.join(RESULTS_DIR, "submitted.tsv")
    for p in pairs:
        cmd = sbatch_command(cfg, p["model"], p["target"])
        if args.dry_run:
            print(" ".join(cmd))
            continue
        if args.test_only:
            res = subprocess.run(with_test_only(cmd), capture_output=True, text=True)
            print(f"{p['model']:<24} {p['target']:<14} {test_only_estimate(res.stderr + res.stdout)}")
            continue
        res = subprocess.run(cmd, capture_output=True, text=True)
        out = (res.stdout or res.stderr).strip()
        print(f"{p['model']:<20} {p['target']:<14} {out}")
        job_id = out.split()[-1] if res.returncode == 0 and out else ""
        with open(ledger, "a", encoding="utf-8") as f:
            f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\t{job_id}\t{p['model']}\t{p['target']}\t{res.returncode}\n")
    if args.dry_run or args.test_only:
        print(f"\n({'dry run' if args.dry_run else 'test only'}: {len(pairs)} jobs; nothing submitted)")
    return 0


def _raw_try_setups(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


def load_try_setups(path: str = TRY_SETUPS) -> Dict[str, List[str]]:
    return {k: (v.get("args", []) if isinstance(v, dict) else v) for k, v in _raw_try_setups(path).items()}


TRY_ENV_PREFIXES = ("VLLM_", "FLASHINFER_", "NCCL_", "TORCH_", "PYTORCH_", "TRITON_")


def load_try_env(path: str = TRY_SETUPS) -> Dict[str, Dict[str, str]]:
    out = {}
    for k, v in _raw_try_setups(path).items():
        env = v.get("env", {}) if isinstance(v, dict) else {}
        for name, val in env.items():
            if not re.fullmatch(r"[A-Z_][A-Z0-9_]*", name) or not name.startswith(TRY_ENV_PREFIXES):
                raise ValueError(f"setup '{k}': environment variable {name!r} not allowed (prefixes {TRY_ENV_PREFIXES})")
            if "\n" in str(val):
                raise ValueError(f"setup '{k}': value of {name} contains a newline")
        out[k] = {n: str(x) for n, x in env.items()}
    return out


def gres_with_count(gres: str, gpus: int) -> str:
    parts = gres.split(":")
    if parts[-1].isdigit():
        parts[-1] = str(gpus)
    else:
        parts.append(str(gpus))
    return ":".join(parts)


def setup_tp(setup_args: List[str]) -> int:
    for i, a in enumerate(setup_args):
        if a in ("--tensor-parallel-size", "-tp") and i + 1 < len(setup_args):
            return int(setup_args[i + 1])
    return 1


def try_command(cfg: Dict[str, Any], model_key: str, target_key: str, setups: List[str],
                time_limit: str = "00:40:00", gpus: int = 1, venv: Optional[str] = None,
                workload: Optional[str] = None, workload_limit: Optional[int] = None,
                concurrency: Optional[int] = None, out_root: Optional[str] = None,
                after: Optional[List[str]] = None) -> List[str]:
    t = cfg["targets"][target_key]
    env = [f"{n}={v}" for n, v in (("H1_VENV", venv), ("H1_TRY_WORKLOAD", workload),
                                   ("H1_TRY_WORKLOAD_LIMIT", workload_limit), ("H1_TRY_CONCURRENCY", concurrency),
                                   ("H1_TRY_OUT_ROOT", out_root)) if v]
    return [
        "sbatch", *([",".join(["--export=ALL", *env])] if env else []),
        *node_order.dependency_args(after or []),
        *([f"--output={out_root}/slurm_%x_%j.log"] if out_root else []),
        f"--partition={t['partition']}", f"--nodelist={t['nodelist']}", f"--gres={gres_with_count(t['gres'], gpus)}",
        f"--mem={mem_for(t, gpus)}", f"--cpus-per-task={cpus_for(cfg, gpus)}", f"--time={time_limit}",
        f"--job-name=h1try_{model_key}_{target_key}",
        "slurm/h1_try.sbatch", model_key, target_key, *setups,
    ]


def mem_for(target: Dict[str, Any], gpus: int) -> str:
    if target.get("mem_per_gpu"):
        return f"{int(target['mem_per_gpu']) * gpus}G"
    return target["mem"]


def cpus_for(cfg: Dict[str, Any], gpus: int) -> int:
    return max(int(cfg["cpus_per_task"]), gpus + 2)


def validate_try(cfg: Dict[str, Any], model_key: str, target_key: str, setups: List[str],
                 known: Dict[str, List[str]], gpus: int = 1) -> List[str]:
    problems = []
    if model_key not in cfg["models"]:
        problems.append(f"unknown model '{model_key}'")
    if target_key not in cfg["targets"]:
        problems.append(f"unknown target '{target_key}'")
    if not setups:
        problems.append("no setups given")
    problems += [f"unknown setup '{x}' (known: {', '.join(known)})" for x in setups if x not in known]
    for x in setups:
        if x in known and setup_tp(known[x]) != gpus:
            problems.append(f"setup '{x}' uses tensor-parallel size {setup_tp(known[x])} but the job requests {gpus} GPU(s) (--gpus)")
    t = cfg["targets"].get(target_key, {})
    if gpus > 1 and "_1g" in t.get("gres", ""):
        problems.append(f"{target_key} hands out MIG slices; slices cannot be combined for tensor parallelism")
    if gpus > int(t.get("gpus_per_node", 2)):
        problems.append(f"{target_key} has {t.get('gpus_per_node', 2)} GPUs per node; --gpus {gpus} cannot be satisfied")
    return problems


def check_try_workload(path: Optional[str], limit: Optional[int], concurrency: Optional[int],
                       dry_run: bool) -> Tuple[List[str], List[str]]:
    given = [(n, v) for n, v in (("--workload-limit", limit), ("--concurrency", concurrency)) if v is not None]
    if path is None:
        return [f"{n} needs --workload" for n, _ in given], []
    problems = [f"{n} must be >= 1" for n, v in given if v < 1]
    if re.search(r"[,\s]", path):
        problems.append(f"workload path must not contain commas or spaces (sbatch --export): {path!r}")
    full = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(full):
        cluster_only = full.startswith(os.path.abspath("results") + os.sep)
        if dry_run and cluster_only:
            return problems, [f"{path}: not here (results/ is not deployed); NOT checked, it must exist on the cluster"]
        return problems + [f"workload file not found: {path}"], []
    try:
        recs = _campaign().load_workload(full)
    except (ValueError, KeyError, TypeError) as e:
        return problems + [f"bad workload file: {e}"], []
    notes = [f"{path}: {len(recs)} requests"]
    if limit and limit < len(recs):
        notes.append(f"only the first {limit} are sent (a shuffled shared-prefix workload then shares less)")
    return problems, notes


def check_out_root(out_root: Optional[str]) -> List[str]:
    if out_root is None:
        return []
    if re.search(r"[,\s]", out_root):
        return [f"--out-root must not contain commas or spaces (sbatch --export): {out_root!r}"]
    if os.path.isabs(out_root) or ".." in out_root.split("/"):
        return [f"--out-root must be a relative path inside the repository: {out_root!r}"]
    return []


def cmd_try(args) -> int:
    cfg = load_config(args.config)
    known = load_try_setups(args.setups_file)
    problems = validate_try(cfg, args.model_key, args.target, args.setups, known, args.gpus)
    problems += check_out_root(args.out_root)
    wl_problems, wl_notes = check_try_workload(args.workload, args.workload_limit, args.concurrency, args.dry_run)
    problems += wl_problems
    venv = os.path.abspath(os.path.expanduser(args.venv)) if args.venv else None
    if venv and not os.path.isfile(os.path.join(venv, "bin", "activate")) and not args.dry_run:
        problems.append(f"venv not found: {venv}")
    if not problems and not args.dry_run:
        problem = weights_problem(cfg, args.model_key)
        if problem:
            problems.append(problem)
    if problems:
        for p_ in problems:
            print(f"[!] {p_}", file=sys.stderr)
        return 1
    after: List[str] = []
    node = cfg["targets"][args.target]["nodelist"]
    if args.dry_run:
        print(f"  node order: read from squeue when submitting ({node}, {args.gpus} GPU(s))")
    elif not args.no_node_order:
        jobs = node_order.squeue_jobs()
        if jobs is None:
            print("[!] cannot read squeue: refusing (node order); --no-node-order to skip it", file=sys.stderr)
            return 1
        after = node_order.wait_for(node, args.gpus, jobs)
        print("  " + node_order.describe(node, args.gpus, after))
    cmd = try_command(cfg, args.model_key, args.target, args.setups, args.time, args.gpus, venv,
                      args.workload, args.workload_limit, args.concurrency, args.out_root, after)
    if args.workload:
        print(f"  workload (concurrency {args.concurrency or cfg['baseline']['concurrency']}): " + "; ".join(wl_notes))
    envs = load_try_env(args.setups_file)
    for x in args.setups:
        env = " ".join(f"{n}={v}" for n, v in envs.get(x, {}).items())
        print(f"  {x:<20} {' '.join(known[x]) or '(vLLM defaults)'}{'  env: ' + env if env else ''}")
    if args.dry_run:
        files = [args.config, args.setups_file, "slurm/h1_try.sbatch", *([args.workload] if args.workload else [])]
        print("  reads: " + " ".join(os.path.relpath(f, REPO_ROOT) if os.path.isabs(f) else f for f in files))
        print(" ".join(cmd) + "\n(dry run: nothing submitted)")
        return 0
    if args.test_only:
        res = subprocess.run(with_test_only(cmd), capture_output=True, text=True)
        print(test_only_estimate(res.stderr + res.stdout))
        return 0
    os.makedirs(args.out_root or TRY_RESULTS_DIR, exist_ok=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    print((res.stdout or res.stderr).strip())
    return res.returncode


def cmd_try_env(args) -> int:
    for name, val in load_try_env(args.setups_file).get(args.setup, {}).items():
        print(f"{name}={val}")
    return 0


def cmd_try_args(args) -> int:
    cfg = load_config(args.config)
    out = list(cfg["targets"][args.target].get("extra_vllm_args", [])) + load_try_setups(args.setups_file)[args.setup]
    for a in out:
        print(a)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=DEFAULT_CONFIG)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("plan")
    s.add_argument("--allow-unverified", action="store_true")
    s.set_defaults(func=cmd_plan)

    s = sub.add_parser("download")
    s.add_argument("models", nargs="*", help="model keys (default: all enabled, verified)")
    s.add_argument("--allow-unverified", action="store_true")
    s.add_argument("--dry-run", action="store_true", help="print what would be fetched; fetch nothing")
    s.set_defaults(func=cmd_download)

    s = sub.add_parser("submit")
    s.add_argument("--dry-run", action="store_true", help="print the sbatch commands only")
    s.add_argument("--test-only", action="store_true",
                   help="ask SLURM for each job's estimated start time (sbatch --test-only); submits nothing")
    s.add_argument("--allow-unverified", action="store_true")
    s.add_argument("--models", nargs="*")
    s.add_argument("--targets", nargs="*")
    s.set_defaults(func=cmd_submit)

    s = sub.add_parser("resolve")
    s.add_argument("model_key")
    s.set_defaults(func=cmd_resolve)

    s = sub.add_parser("vllm-args")
    s.add_argument("model_key")
    s.add_argument("--target", default=None, help="also append the target's extra_vllm_args")
    s.set_defaults(func=cmd_vllm_args)

    s = sub.add_parser("next-len", help="context length to retry with (prints nothing if no retry makes sense)")
    s.add_argument("--estimate", type=int, required=True)
    s.add_argument("--current", type=int, required=True)
    s.set_defaults(func=cmd_next_len)

    s = sub.add_parser("free-port")
    s.set_defaults(func=cmd_free_port)

    s = sub.add_parser("try", help="ONE job on ONE GPU that tries several named setups in a row (try_setups.json)")
    s.add_argument("model_key")
    s.add_argument("target")
    s.add_argument("setups", nargs="+", help="setup names; repeat a name to rerun it with a warm compile cache")
    s.add_argument("--setups-file", default=TRY_SETUPS)
    s.add_argument("--time", default="00:40:00")
    s.add_argument("--gpus", type=int, default=1, help="GPUs to request (= tensor-parallel size of the setups)")
    s.add_argument("--venv", default=None, help="run in another Python environment (default: the campaign .venv)")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--test-only", action="store_true")
    s.add_argument("--no-node-order", action="store_true",
                   help="do not wait for our other jobs on the node (default: a multi-GPU job waits for all our "
                        "jobs on its node, any job waits for our multi-GPU jobs there)")
    s.add_argument("--workload", default=None,
                   help="JSONL workload (campaign.load_workload format) sent once per setup instead of synthetic requests")
    s.add_argument("--workload-limit", type=int, default=None, help="send only the first K records of --workload")
    s.add_argument("--out-root", default=None, metavar="DIR",
                   help="output folder relative to the repository root (default results/h1_try)")
    s.add_argument("--concurrency", type=int, default=None,
                   help="requests in flight for --workload (default: the baseline's concurrency)")
    s.set_defaults(func=cmd_try)

    s = sub.add_parser("try-env", help="(used by h1_try.sbatch) a setup's environment variables, NAME=VALUE per line")
    s.add_argument("setup")
    s.add_argument("--setups-file", default=TRY_SETUPS)
    s.set_defaults(func=cmd_try_env)

    s = sub.add_parser("try-args", help="(used by h1_try.sbatch) target args + setup args, one per line")
    s.add_argument("target")
    s.add_argument("setup")
    s.add_argument("--setups-file", default=TRY_SETUPS)
    s.set_defaults(func=cmd_try_args)

    s = sub.add_parser("probe")
    s.add_argument("--model-key", required=True)
    s.add_argument("--target", required=True)
    s.add_argument("--server-state", choices=["up", "died", "timeout"], required=True)
    s.add_argument("--startup-s", type=float, default=None)
    s.add_argument("--server-url", default="")
    s.add_argument("--vllm-log", default="")
    s.add_argument("--model-path", default="")
    s.add_argument("--dtype", default="")
    s.add_argument("--max-num-seqs-limit", type=int, default=None,
                   help="per-sequence state limit reported by vLLM for hybrid models (server restarted with it)")
    s.add_argument("--first-attempt-s", type=float, default=None, help="duration of the failed first start, if any")
    s.add_argument("--max-model-len-limit", type=int, default=None,
                   help="largest context that fits the KV cache, as reported by vLLM (server restarted with it)")
    s.add_argument("--attempts", type=int, default=1, help="number of server starts in this job")
    s.add_argument("--max-model-len-estimate", type=int, default=None,
                   help="vLLM's first estimate of the largest context that fits (optimistic; the limit actually used is lower)")
    s.add_argument("--vllm-extra-args", default=None,
                   help="the extra vLLM args actually used, if not the configured ones (h1_try.sbatch)")
    s.add_argument("--setup", default=None, help="name of the setup tried (h1_try.sbatch)")
    s.add_argument("--measure-seconds", type=float, default=None,
                   help="override the baseline's measurement time (h1_try.sbatch uses a shorter one)")
    s.add_argument("--workload", default=None, help="run this workload file instead of the synthetic requests")
    s.add_argument("--workload-limit", type=int, default=None)
    s.add_argument("--concurrency", type=int, default=None, help="for --workload")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_probe)

    s = sub.add_parser("collect")
    s.add_argument("results_dir")
    s.add_argument("--out", required=True, help="feasibility CSV path (e.g. data/h1_smoke_feasibility.csv)")
    s.add_argument("--exclusions", default=EXCLUSIONS, help="documented setup failures to mark (excluded/note columns)")
    s.set_defaults(func=cmd_collect)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
