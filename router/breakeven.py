#!/usr/bin/env python3
from __future__ import annotations

import csv
import os
from typing import Dict, Iterable, List, Optional, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NODE_PARTITION = {
    "flip": "gpu-s", "falcon2": "gpu-s", "titan2": "gpu-s", "titan3": "gpu-s",
    "glasser": "gpu-m", "h32": "gpu-m",
    "h86": "gpu-l",
}
PARTITION_RANK = {"gpu-s": 0, "gpu-m": 1, "gpu-l": 2}


def partition_of(target: str) -> Optional[str]:
    return NODE_PARTITION.get(target.split("-")[0])


def load_profiles(table_path: str, concurrency: int, startup: str) -> List[dict]:
    out = []
    with open(table_path, newline="") as f:
        for r in csv.DictReader(f):
            if not r["fits"].startswith("yes"):
                continue
            tok_s = r.get(f"tok_s_c{concurrency}", "")
            start = r.get(f"startup_{startup}_s", "") or r.get("startup_cold_s", "")
            if not tok_s or not start:
                continue
            out.append({
                "model": r["model"], "target": r["target"], "tp": int(float(r["tp"])),
                "partition": partition_of(r["target"]), "tok_s": float(tok_s), "startup_s": float(start),
            })
    return out


def makespan_s(profile: dict, n_requests: int, output_tokens: int) -> float:
    return profile["startup_s"] + n_requests * output_tokens / profile["tok_s"]


def breakeven_wait_s(slow: dict, fast: dict, n_requests: int, output_tokens: int) -> float:
    return makespan_s(slow, n_requests, output_tokens) - makespan_s(fast, n_requests, output_tokens)


def pairs(profiles: Iterable[dict]) -> List[Tuple[dict, dict]]:
    by_model: Dict[str, List[dict]] = {}
    for p in profiles:
        if p["partition"] is not None:
            by_model.setdefault(p["model"], []).append(p)
    out = []
    for rows in by_model.values():
        for a in rows:
            for b in rows:
                if PARTITION_RANK[a["partition"]] < PARTITION_RANK[b["partition"]] and b["tok_s"] > a["tok_s"]:
                    out.append((a, b))
    return sorted(out, key=lambda ab: (ab[0]["model"], ab[0]["target"], ab[0]["tp"], ab[1]["target"], ab[1]["tp"]))

