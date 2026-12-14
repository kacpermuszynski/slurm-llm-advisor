#!/usr/bin/env python3
from __future__ import annotations

import glob
import json
import os
import random
import statistics
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

BOOTSTRAP_N = 2000
SEED = 20261109
EFFECT_MIN = 0.10
NO_EFFECT_BAND = 0.05
BASE_CORES = 8
FIELDS = ["claim", "comparison", "model", "target", "concurrency", "length", "factor", "base", "treatment", "n_pairs",
          "ratio_median", "ci_low", "ci_high", "decision", "base_tok_s_median", "treat_tok_s_median",
          "running_reqs_base", "running_reqs_treat", "power_capped_share", "cold_start_share", "repeats"]
COLD_COMPILE_S = 5.0
KEYS = ["model", "target", "tp", "cores", "binding", "gmu", "max_model_len", "concurrency", "length"]


def load_cells(results_dir: str) -> List[Dict[str, Any]]:
    out = []
    for path in sorted(glob.glob(os.path.join(results_dir, "**", "cells", "*.json"), recursive=True)):
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        if r.get("status") != "ok" or str(r.get("chunk_id", "")).startswith("mechtest"):
            continue
        if "makespan" in (r.get("kinds") or []) and r.get("n_requests"):
            continue
        r["_path"] = path
        out.append(r)
    return out


def baseline_throughput(cells: List[Dict[str, Any]], tp: int = 1) -> Dict[Tuple[str, str, int], float]:
    vals: Dict[Tuple[str, str, int], List[float]] = {}
    for c in cells:
        if (c.get("tp") == tp and c.get("cores") == BASE_CORES and c.get("binding") == "none"
                and c.get("gmu") == 0.9 and c.get("length") == "medium"
                and set(c.get("kinds") or []) & {"baseline", "profile", "c5", "tp2", "tp2tier"}):
            vals.setdefault((c["model"], c["target"], c["concurrency"]), []).append(c["throughput_tok_s"])
    return {k: statistics.median(v) for k, v in vals.items()}


def decide(ratios: List[float], rng: random.Random) -> Tuple[Optional[float], Optional[float], Optional[float], str]:
    if not ratios:
        return None, None, None, "no data"
    med = statistics.median(ratios)
    if len(ratios) < 2:
        return med, None, None, "inconclusive (n < 2)"
    boots = sorted(statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(BOOTSTRAP_N))
    lo, hi = boots[int(0.025 * BOOTSTRAP_N)], boots[int(0.975 * BOOTSTRAP_N) - 1]
    if (lo > 1.0 or hi < 1.0) and abs(med - 1.0) >= EFFECT_MIN:
        verdict = "effect"
    elif lo >= 1.0 - NO_EFFECT_BAND and hi <= 1.0 + NO_EFFECT_BAND:
        verdict = "no effect"
    else:
        verdict = "inconclusive"
    return med, lo, hi, verdict


def _key(c: Dict[str, Any], without: Iterable[str]) -> Tuple:
    skip = set(without)
    return tuple(c.get(k) for k in KEYS if k not in skip) + (c.get("repeat"),)


def paired(cells: List[Dict[str, Any]], factor: str, base: Any, treat: Any,
           where: Callable[[Dict[str, Any]], bool] = lambda c: True,
           also_vary: Iterable[str] = ()) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    ignore = [factor, *also_vary]
    by_key = {}
    for c in cells:
        if where(c) and c.get(factor) == base:
            by_key.setdefault(_key(c, ignore), c)
    out = []
    for c in cells:
        if where(c) and c.get(factor) == treat:
            b = by_key.get(_key(c, ignore))
            if b is not None:
                out.append((b, c))
    return out


def summarize_pairs(claim: str, comparison: str, factor: str, base: Any, treat: Any,
                    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]], rng: random.Random,
                    group_by: Tuple[str, ...] = ("model", "target", "concurrency", "length")) -> List[Dict[str, Any]]:
    groups: Dict[Tuple, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
    for b, t in pairs:
        groups.setdefault(tuple(t.get(k) for k in group_by), []).append((b, t))
    rows = []
    for g, ps in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        ratios = [t["throughput_tok_s"] / b["throughput_tok_s"] for b, t in ps if b.get("throughput_tok_s")]
        med, lo, hi, verdict = decide(ratios, rng)
        caps = [x.get("gpu_power_capped_share") for p in ps for x in p if x.get("gpu_power_capped_share") is not None]
        comp = [x["compile_s"] for p in ps for x in p if isinstance(x.get("compile_s"), (int, float))]
        row = dict(zip(group_by, g))
        row.update(claim=claim, comparison=comparison, factor=factor, base=base, treatment=treat, n_pairs=len(ratios),
                   ratio_median=_r(med), ci_low=_r(lo), ci_high=_r(hi), decision=verdict,
                   base_tok_s_median=_r(statistics.median(b["throughput_tok_s"] for b, _ in ps), 1),
                   treat_tok_s_median=_r(statistics.median(t["throughput_tok_s"] for _, t in ps), 1),
                   running_reqs_base=_med(b.get("running_reqs_median") for b, _ in ps),
                   running_reqs_treat=_med(t.get("running_reqs_median") for _, t in ps),
                   power_capped_share=_r(statistics.mean(caps), 2) if caps else None,
                   cold_start_share=_r(sum(c > COLD_COMPILE_S for c in comp) / len(comp), 2) if comp else None,
                   repeats=" ".join(str(t.get("repeat")) for _, t in ps))
        rows.append(row)
    return rows


def _r(x: Optional[float], nd: int = 3) -> Optional[float]:
    return None if x is None else round(x, nd)


def _med(xs: Iterable[Any]) -> Optional[float]:
    v = [x for x in xs if isinstance(x, (int, float))]
    return statistics.median(v) if v else None


def analyze(cells: List[Dict[str, Any]], c5_pairs: List[Dict[str, Any]], seed: int = SEED,
            tp2_tier: Iterable[Dict[str, Any]] = ()) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    unbound_tp1 = lambda c: c.get("binding") == "none" and c.get("tp") == 1
    for k in (1, 2, 4, 16):
        rows += summarize_pairs("C1", f"cores {k} vs {BASE_CORES}", "cores", BASE_CORES, k,
                                paired(cells, "cores", BASE_CORES, k, unbound_tp1), rng)
    for k in (2, 16):
        rows += summarize_pairs("C1", f"TP=2: cores {k} vs {BASE_CORES}", "cores", BASE_CORES, k,
                                paired(cells, "cores", BASE_CORES, k, lambda c: c.get("tp") == 2), rng)
    rows += summarize_pairs("C3", "local vs none (memory binding)", "binding", "none", "local",
                            paired(cells, "binding", "none", "local", lambda c: c.get("tp") == 1), rng,
                            ("model", "target", "cores", "concurrency"))
    rows += summarize_pairs("C3", "remote vs local (far NUMA node)", "binding", "local", "remote",
                            paired(cells, "binding", "local", "remote", lambda c: c.get("tp") == 1), rng,
                            ("model", "target", "cores", "concurrency"))
    concs = sorted({c["concurrency"] for c in cells if isinstance(c.get("concurrency"), int)})
    base_setup = lambda c: unbound_tp1(c) and c.get("cores") == BASE_CORES and c.get("length") == "medium"
    for lo_c, hi_c in zip(concs, concs[1:]):
        rows += summarize_pairs("C4", f"concurrency {hi_c} vs {lo_c}", "concurrency", lo_c, hi_c,
                                paired(cells, "concurrency", lo_c, hi_c,
                                       lambda c: base_setup(c) and c.get("gmu") == 0.9), rng,
                                ("model", "target", "length"))
    for pr in c5_pairs:
        full, quant = pr["models"]
        sel = lambda c, t=pr["target"], m=(full, quant): c.get("target") == t and c.get("model") in m and base_setup(c)
        rows += summarize_pairs("C5", f"{quant} vs {full}", "model", full, quant,
                                paired(cells, "model", full, quant, sel, also_vary=("max_model_len",)), rng,
                                ("target", "concurrency", "length"))
    for t2 in tp2_tier:
        for big in t2["compare"]:
            sel = lambda c, m=t2["model"]: (c.get("model") == m and c.get("cores") == BASE_CORES
                                            and c.get("binding") == "none" and c.get("length") == "medium"
                                            and c.get("gmu") == 0.9)
            rows += summarize_pairs("D10", f"TP=2 {t2['target']} vs TP=1 {big}", "target", big, t2["target"],
                                    paired(cells, "target", big, t2["target"], sel, also_vary=("tp", "max_model_len")),
                                    rng, ("model", "concurrency", "length"))
    return rows


