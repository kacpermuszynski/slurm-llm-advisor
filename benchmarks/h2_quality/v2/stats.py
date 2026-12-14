#!/usr/bin/env python3
from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

RESAMPLES = 10_000
SEED = 20261124
LEVEL = 0.95
FAMILY_ALPHA = 0.05
ANON_MARGIN_POINTS = 3.0
COMET_MARGIN_POINTS = 1.0



def bonferroni_level(k: int, alpha: float = FAMILY_ALPHA) -> float:
    if k < 1:
        raise ValueError("k must be >= 1")
    return 1.0 - alpha / k


SECONDARY_LEVEL = bonferroni_level(3)


def _check_level(level: float) -> None:
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must lie in (0, 1), got {level}")


def _percentile(sorted_xs: List[float], q: float) -> float:
    k = (len(sorted_xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(sorted_xs) - 1)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (k - lo)


def _resample_indices(n: int, resamples: int, seed: int):
    rng = random.Random(seed)
    for _ in range(resamples):
        yield [rng.randrange(n) for _ in range(n)]


def _p(count: int, resamples: int) -> float:
    return min(1.0, 2.0 * (count + 1) / (resamples + 1))


def p_values(boot: Sequence[float], margin: float) -> Dict[str, float]:
    r = len(boot)
    lo = sum(1 for x in boot if x <= -margin)
    hi = sum(1 for x in boot if x >= margin)
    below = sum(1 for x in boot if x >= 0)
    return {"p_noninferior": _p(lo, r), "p_equivalent": max(_p(lo, r), _p(hi, r)), "p_below_zero": _p(below, r)}


def _summary(point: float, boot: List[float], n: int, resamples: int, seed: int, level: float,
             margin: Optional[float]) -> Dict[str, float]:
    boot = sorted(boot)
    a = (1.0 - level) / 2.0
    out: Dict[str, float] = {"difference": point, "ci_low": _percentile(boot, a), "ci_high": _percentile(boot, 1.0 - a),
                             "level": level, "units": n, "resamples": resamples, "seed": seed}
    if margin is not None:
        out["margin"] = margin
        out.update(p_values(boot, margin))
    return out


def mean_difference(first: Sequence[float], second: Sequence[float], resamples: int = RESAMPLES,
                    seed: int = SEED, level: float = LEVEL, margin: Optional[float] = None) -> Dict[str, float]:
    _check_level(level)
    if len(first) != len(second) or not first:
        raise ValueError("paired samples must have the same, non-zero length")
    d = [b - a for a, b in zip(first, second)]
    n = len(d)
    boot = [sum(d[i] for i in idx) / n for idx in _resample_indices(n, resamples, seed)]
    return _summary(sum(d) / n, boot, n, resamples, seed, level, margin)


def ratio_difference(num_first: Sequence[float], den_first: Sequence[float], num_second: Sequence[float],
                     den_second: Sequence[float], resamples: int = RESAMPLES, seed: int = SEED,
                     scale: float = 1.0, level: float = LEVEL, margin: Optional[float] = None) -> Dict[str, float]:
    _check_level(level)
    n = len(num_first)
    if not n or any(len(x) != n for x in (den_first, num_second, den_second)):
        raise ValueError("paired samples must have the same, non-zero length")

    def diff(idx) -> float:
        d1 = sum(den_first[i] for i in idx)
        d2 = sum(den_second[i] for i in idx)
        r1 = sum(num_first[i] for i in idx) / d1 if d1 else 0.0
        r2 = sum(num_second[i] for i in idx) / d2 if d2 else 0.0
        return (r2 - r1) * scale

    boot = [diff(idx) for idx in _resample_indices(n, resamples, seed)]
    return _summary(diff(range(n)), boot, n, resamples, seed, level, margin)


def mean_interval(xs: Sequence[float], resamples: int = RESAMPLES, seed: int = SEED,
                  level: float = LEVEL) -> Dict[str, float]:
    _check_level(level)
    n = len(xs)
    if not n:
        raise ValueError("no units")
    boot = [sum(xs[i] for i in idx) / n for idx in _resample_indices(n, resamples, seed)]
    res = _summary(sum(xs) / n, boot, n, resamples, seed, level, None)
    res["estimate"] = res.pop("difference")
    return res


def ratio_interval(num: Sequence[float], den: Sequence[float], resamples: int = RESAMPLES, seed: int = SEED,
                   scale: float = 1.0, level: float = LEVEL) -> Dict[str, float]:
    _check_level(level)
    n = len(num)
    if not n or len(den) != n:
        raise ValueError("num and den need the same, non-zero length")

    def ratio(idx) -> float:
        d = sum(den[i] for i in idx)
        return sum(num[i] for i in idx) / d * scale if d else 0.0

    boot = [ratio(idx) for idx in _resample_indices(n, resamples, seed)]
    res = _summary(ratio(range(n)), boot, n, resamples, seed, level, None)
    res["estimate"] = res.pop("difference")
    return res


def holm(pvals: Sequence[Optional[float]], n: Optional[int] = None) -> List[Optional[float]]:
    idx = [i for i, p in enumerate(pvals) if p is not None]
    m = len(idx) if n is None else n
    if m < len(idx):
        raise ValueError("n is smaller than the number of p-values")
    out: List[Optional[float]] = [None] * len(pvals)
    running = 0.0
    for rank, i in enumerate(sorted(idx, key=lambda j: pvals[j])):
        p = pvals[i]
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p-value out of range: {p}")
        running = max(running, (m - rank) * p)
        out[i] = min(1.0, running)
    return out


def noninferiority(ci_low: float, ci_high: float, margin: float = ANON_MARGIN_POINTS) -> str:
    if ci_low > -margin:
        return "non-inferior"
    if ci_high < -margin:
        return "worse"
    return "inconclusive"


def comet_verdict(ci_low: float, ci_high: float, margin: float = COMET_MARGIN_POINTS) -> str:
    if ci_low >= -margin and ci_high <= margin:
        return "equivalent"
    if ci_high < 0:
        return "loss"
    return "inconclusive"


def translation_verdict(comet_ci: Tuple[float, float], metricx_ci: Tuple[float, float],
                        margin: float = COMET_MARGIN_POINTS) -> Dict[str, str]:
    c = comet_verdict(*comet_ci, margin=margin)
    mx_loss_side = metricx_ci[1] < 0
    if c == "loss" and not mx_loss_side:
        final = "inconclusive: the metrics disagree"
    elif c == "equivalent" and mx_loss_side:
        final = "inconclusive: the metrics disagree"
    else:
        final = c
    return {"comet": c, "metricx_entirely_loss_side": str(mx_loss_side).lower(), "verdict": final}


def flip_metricx(scores: Sequence[float]) -> List[float]:
    return [-s for s in scores]
