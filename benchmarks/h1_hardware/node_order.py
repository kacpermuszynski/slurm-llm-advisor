#!/usr/bin/env python3
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Optional, Sequence, Set

PARTITION_NODES = {"gpu-l": ("h86",)}
SQUEUE_FORMAT = "%i|%j|%T|%P|%n|%N|%b"
MULTI_GPU = 2


@dataclass
class Job:
    id: str
    name: str = ""
    state: str = ""
    partition: str = ""
    nodes: Set[str] = field(default_factory=set)
    gpus: int = 0


def gpu_count(gres: str) -> int:
    total = 0
    for part in re.split(r"[,\s]+", gres or ""):
        if "gpu" not in part:
            continue
        m = re.search(r":(\d+)(?:\(|$)", part)
        total += int(m.group(1)) if m else 1
    return total


def expand_nodes(spec: str) -> Set[str]:
    spec = (spec or "").strip()
    if not spec or spec.startswith("(") or spec.upper() in ("N/A", "NONE"):
        return set()
    out: Set[str] = set()
    for m in re.finditer(r"([^,\[]+)(?:\[([^\]]*)\])?", spec):
        stem, ranges = m.group(1).strip(), m.group(2)
        if not stem:
            continue
        if ranges is None:
            out.add(stem)
            continue
        for r in ranges.split(","):
            if "-" in r:
                a, b = r.split("-", 1)
                width = len(a)
                out.update(f"{stem}{i:0{width}d}" for i in range(int(a), int(b) + 1))
            elif r:
                out.add(f"{stem}{r}")
    return out


def parse_squeue(text: str) -> List[Job]:
    jobs = []
    for line in text.splitlines():
        cols = line.strip().split("|")
        if len(cols) < 7 or not cols[0]:
            continue
        jid, name, state, part, req, alloc, gres = cols[:7]
        nodes = expand_nodes(alloc) or expand_nodes(req) or set(PARTITION_NODES.get(part, ()))
        jobs.append(Job(jid, name, state, part, nodes, gpu_count(gres)))
    return jobs


def squeue_jobs(run: Callable = subprocess.run, user: Optional[str] = None) -> Optional[List[Job]]:
    try:
        res = run(["squeue", "-u", user or os.environ.get("USER", ""), "-h", "-o", SQUEUE_FORMAT],
                  capture_output=True, text=True)
    except (OSError, FileNotFoundError):
        return None
    if res.returncode != 0:
        return None
    return parse_squeue(res.stdout)


def wait_for(node: str, gpus: int, jobs: Iterable[Job]) -> List[str]:
    on_node = [j for j in jobs if node in j.nodes]
    if gpus >= MULTI_GPU:
        ids = [j.id for j in on_node]
    else:
        ids = [j.id for j in on_node if j.gpus >= MULTI_GPU]
    return sorted(set(ids), key=lambda x: (len(x), x))


def merge(*lists: Optional[Sequence[str]]) -> List[str]:
    seen: List[str] = []
    for ids in lists:
        for x in ids or []:
            if x not in seen:
                seen.append(x)
    return seen


def dependency_args(ids: Sequence[str]) -> List[str]:
    return [f"--dependency=afterany:{':'.join(ids)}"] if ids else []


def record(jobs: List[Job], job_id: str, node: str, gpus: int, name: str = "") -> None:
    if job_id:
        jobs.append(Job(job_id, name, "PENDING", "", {node}, gpus))


def job_id_from_sbatch(out: str) -> str:
    m = re.search(r"Submitted batch job (\d+)", out or "")
    return m.group(1) if m else ""


def describe(node: str, gpus: int, ids: Sequence[str]) -> str:
    if not ids:
        return f"node order: {node}, {gpus} GPU(s): nothing to wait for"
    why = "all our jobs on the node" if gpus >= MULTI_GPU else "our multi-GPU jobs on the node"
    return f"node order: {node}, {gpus} GPU(s): waits for {why}: {', '.join(ids)}"
