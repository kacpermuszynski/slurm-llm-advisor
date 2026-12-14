#!/usr/bin/env python3
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from router import replay as rp
from router import sacct_trace as st

QUANTILES = (0.1, 0.5, 0.9)
IMMEDIATE_S = 10.0
PARTITIONS = rp.PARTITIONS
VALIDATION_WEEKS = 2
SEED = 20261116
GRID = [{"n_estimators": n, "max_depth": d, "learning_rate": 0.05, "min_samples_leaf": 20}
        for n in (100, 300) for d in (2, 3)]
FEATURES = ["partition_is_gpu_m", "gpus_in_use", "free_gpus", "running_jobs", "running_remaining_gpuh",
            "running_mean_elapsed_h", "pending_jobs", "pending_gpuh", "pending_mean_age_h", "pending_max_age_h",
            "hour", "weekday", "timelimit_h", "timelimit_class"]
CLASS_INDEX = {"<=2h": 0, "2-8h": 1, ">8h": 2, "unknown": 1}


class QueueSnapshot:

    def __init__(self, records: Sequence[st.JobRecord]):
        by_p = defaultdict(list)
        for r in records:
            if r.gpus > 0:
                by_p[r.partition].append(r)
        self.arr = {}
        far = 1e12
        for p, rs in by_p.items():
            ts = lambda x: x.timestamp() if x is not None else far
            start = np.array([ts(r.start) for r in rs])
            end = np.array([ts(r.end) if r.start is not None else far for r in rs])
            pend_from = np.array([max(r.submit, r.eligible).timestamp() if r.eligible else r.submit.timestamp()
                                  for r in rs])
            pend_to = np.array([ts(r.start) if r.start is not None else ts(r.end) for r in rs])
            self.arr[p] = {"start": start, "end": end, "pend_from": pend_from, "pend_to": pend_to,
                           "gpus": np.array([r.gpus for r in rs], dtype=float),
                           "limit": np.array([float(r.timelimit_s or 0) for r in rs])}

    def snapshot(self, partition: str, t) -> Dict[str, float]:
        a = self.arr.get(partition)
        x = t.timestamp()
        if a is None:
            return dict(gpus_in_use=0.0, running_jobs=0.0, running_remaining_gpuh=0.0, running_mean_elapsed_h=0.0,
                        pending_jobs=0.0, pending_gpuh=0.0, pending_mean_age_h=0.0, pending_max_age_h=0.0)
        run = (a["start"] < x) & (a["end"] > x)
        pend = (a["pend_from"] < x) & (a["pend_to"] > x)
        elapsed = x - a["start"][run]
        remaining = np.clip(a["limit"][run] - elapsed, 0, None)
        age = x - a["pend_from"][pend]
        return dict(gpus_in_use=float(a["gpus"][run].sum()), running_jobs=float(run.sum()),
                    running_remaining_gpuh=float((a["gpus"][run] * remaining).sum() / 3600),
                    running_mean_elapsed_h=float(elapsed.mean() / 3600) if elapsed.size else 0.0,
                    pending_jobs=float(pend.sum()),
                    pending_gpuh=float((a["gpus"][pend] * a["limit"][pend]).sum() / 3600),
                    pending_mean_age_h=float(age.mean() / 3600) if age.size else 0.0,
                    pending_max_age_h=float(age.max() / 3600) if age.size else 0.0)

    def features(self, partition: str, t, timelimit_s: Optional[int]) -> List[float]:
        s = self.snapshot(partition, t)
        local = t.astimezone(st.TZ)
        cls = st.timelimit_class(timelimit_s)
        return [1.0 if partition == "gpu-m" else 0.0, s["gpus_in_use"],
                float(rp.CAPACITY.get(partition, 0)) - s["gpus_in_use"], s["running_jobs"],
                s["running_remaining_gpuh"], s["running_mean_elapsed_h"], s["pending_jobs"], s["pending_gpuh"],
                s["pending_mean_age_h"], s["pending_max_age_h"], float(local.hour), float(local.weekday()),
                float(timelimit_s or 0) / 3600, float(CLASS_INDEX[cls])]


def dataset(units: Sequence[st.Unit], snap: QueueSnapshot) -> Tuple[np.ndarray, np.ndarray]:
    sel = [u for u in units if u.gpus == 1 and u.wait_s is not None and u.partition in PARTITIONS]
    X = np.array([snap.features(u.partition, u.eligible, u.timelimit_s) for u in sel]).reshape(-1, len(FEATURES))
    y = np.array([max(0.0, u.wait_s) for u in sel])
    return X, y


class TwoStagePredictor:

    def __init__(self, params: Dict[str, float]):
        self.params = params

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TwoStagePredictor":
        imm = (y <= IMMEDIATE_S).astype(int)
        self.always = None
        if imm.min() == imm.max():
            self.always = int(imm[0])
        else:
            self.clf = GradientBoostingClassifier(random_state=SEED, **self.params).fit(X, imm)
        Xw, yw = X[imm == 0], np.log1p(y[imm == 0])
        self.regs = {}
        for q in QUANTILES:
            if len(yw) >= 2:
                self.regs[q] = GradientBoostingRegressor(loss="quantile", alpha=q, random_state=SEED,
                                                         **self.params).fit(Xw, yw)
        self.fallback = {q: float(np.quantile(yw, q)) if len(yw) else 0.0 for q in QUANTILES}
        return self

    def p_immediate(self, X: np.ndarray) -> np.ndarray:
        if self.always is not None:
            return np.full(len(X), float(self.always))
        return self.clf.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        cond = np.column_stack([self.regs[q].predict(X) if q in self.regs else np.full(len(X), self.fallback[q])
                                for q in QUANTILES])
        cond = np.sort(np.expm1(np.clip(cond, 0, None)), axis=1)
        out = np.where((self.p_immediate(X) >= 0.5)[:, None], 0.0, cond)
        return np.sort(out, axis=1)


def pinball(y: np.ndarray, pred: np.ndarray, q: float) -> float:
    d = y - pred
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def scores(y: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    out = {}
    for i, q in enumerate(QUANTILES):
        out[f"pinball_p{int(q * 100)}_min"] = round(pinball(y, pred[:, i], q) / 60, 3)
        out[f"coverage_p{int(q * 100)}"] = round(float(np.mean(y <= pred[:, i])), 3)
    out["crossings"] = int(np.sum((pred[:, 0] > pred[:, 1]) | (pred[:, 1] > pred[:, 2])))
    return out


def fit_chronological(records: List[st.JobRecord], test_weeks: int = st.TEST_WEEKS,
                      grid: Sequence[Dict] = GRID, cancelled_as_lower_bounds: bool = False) -> Dict[str, object]:
    units = st.submissions(records)
    split = st.split_weeks(max(r.submit for r in records), test_weeks)
    snap = QueueSnapshot(records)
    train = rp.training_units(units, split)
    val_start = split["test_start"] - rp.dt.timedelta(weeks=VALIDATION_WEEKS)
    inner_train = [u for u in train if u.submit < val_start]
    inner_val = [u for u in train if u.submit >= val_start]
    lb_added = None
    if cancelled_as_lower_bounds:
        inner_train, _ = rp.with_lower_bounds(inner_train, records, val_start)
        train, lb_added = rp.with_lower_bounds(train, records, split["test_start"])
    Xt, yt = dataset(inner_train, snap)
    Xv, yv = dataset(inner_val, snap)
    tried = []
    for params in grid:
        pred = TwoStagePredictor(params).fit(Xt, yt).predict(Xv)
        loss = sum(pinball(yv, pred[:, i], q) for i, q in enumerate(QUANTILES))
        tried.append({"params": params, "validation_pinball_sum_min": round(loss / 60, 3)})
    best = min(tried, key=lambda x: x["validation_pinball_sum_min"])["params"]
    X, y = dataset(train, snap)
    model = TwoStagePredictor(best).fit(X, y)
    return {"model": model, "params": best, "tried": tried, "snapshot": snap, "split": split, "units": units,
            "train": train, "n_train": len(y), "n_inner_train": len(yt), "n_validation": len(yv),
            **({"sensitivity": rp.SENSITIVITY_CANCELLED_LB, "lower_bound_units": lb_added}
               if cancelled_as_lower_bounds else {})}


def evaluate(records: List[st.JobRecord], test_weeks: int = st.TEST_WEEKS, grid: Sequence[Dict] = GRID,
             cancelled_as_lower_bounds: bool = False) -> Dict:
    fit = fit_chronological(records, test_weeks, grid, cancelled_as_lower_bounds)
    model, snap, split, units = fit["model"], fit["snapshot"], fit["split"], fit["units"]
    test = [u for u in units if st.period_of(u.submit, split) == "test"]
    Xs, ys = dataset(test, snap)
    test_sel = [u for u in test if u.gpus == 1 and u.wait_s is not None and u.partition in PARTITIONS]
    parts = np.array([u.partition for u in test_sel])
    train_sel = [u for u in fit["train"] if u.gpus == 1 and u.wait_s is not None and u.partition in PARTITIONS]
    q_part = {p: [float(np.quantile([u.wait_s for u in train_sel if u.partition == p], q)) for q in QUANTILES]
              for p in PARTITIONS}
    base1 = np.array([q_part[p] for p in parts]).reshape(-1, 3)
    index = rp.StateIndex(records)
    med = rp.busy_medians(fit["train"], index, "v2")
    p5 = np.array([0.0 if index.gpu_free(u.partition, u.eligible)
                   else med.get((u.partition, st.timelimit_class(u.timelimit_s)), 0.0) for u in test_sel])
    base2 = np.column_stack([p5, p5, p5])
    pred = model.predict(Xs)
    rows = []
    for name, pr in (("P6_learned", pred), ("median_per_partition", base1), ("P5_rule_estimate", base2)):
        for p in ("all",) + PARTITIONS:
            m = np.ones(len(ys), bool) if p == "all" else parts == p
            if m.any():
                rows.append({"predictor": name, "partition": p, "n": int(m.sum()), **scores(ys[m], pr[m])})
    imm_true = ys <= IMMEDIATE_S
    imm_pred = model.p_immediate(Xs) >= 0.5
    meta = {"params": fit["params"], "grid": fit["tried"], "n_train": fit["n_train"],
            "n_inner_train": fit["n_inner_train"], "n_validation": fit["n_validation"], "n_test": int(len(ys)),
            "test_start": split["test_start"].isoformat(), "test_end": split["test_end"].isoformat(),
            "immediate_share_test": round(float(imm_true.mean()), 3),
            "classifier_accuracy_test": round(float((imm_true == imm_pred).mean()), 3),
            "features": FEATURES}
    if cancelled_as_lower_bounds:
        meta.update({"sensitivity": rp.SENSITIVITY_CANCELLED_LB, "lower_bound_units": fit["lower_bound_units"]})
    return {"rows": rows, "meta": meta, "fit": fit}


class LearnedWaitEstimator:

    def __init__(self, fit: Dict[str, object], quantile_index: int = 1):
        self.model, self.snap, self.qi = fit["model"], fit["snapshot"], quantile_index

    def estimate(self, partition: str, t, timelimit_s: int) -> float:
        x = np.array([self.snap.features(partition, t, timelimit_s)])
        return float(self.model.predict(x)[0, self.qi])


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--trace", required=True)
    e.add_argument("--out", required=True, help="output folder")
    e.add_argument("--test-weeks", type=int, default=st.TEST_WEEKS)
    e.add_argument("--cancelled-as-lower-bounds", action="store_true",
                   help="never-started training jobs as lower bounds of their wait")
    e.add_argument("--train-only", action="store_true",
                   help="drop the test weeks; the last training weeks become the test weeks")
    args = ap.parse_args(argv)
    records = st.load_trace(args.trace)
    if args.train_only:
        cut = st.split_weeks(max(r.submit for r in records), args.test_weeks)["test_start"]
        records = [r for r in records if r.submit < cut]
        print(f"    --train-only: {len(records)} records submitted before {cut.isoformat()}")
    res = evaluate(records, args.test_weeks, cancelled_as_lower_bounds=args.cancelled_as_lower_bounds)
    sfx = "_" + rp.SENSITIVITY_PREFIX.rstrip("_") if args.cancelled_as_lower_bounds else ""
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"h3_predictor_eval{sfx}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res["rows"][0].keys()))
        w.writeheader()
        w.writerows(res["rows"])
    with open(os.path.join(args.out, f"h3_predictor_meta{sfx}.json"), "w", encoding="utf-8") as f:
        json.dump(res["meta"], f, indent=2)
    for r in res["rows"]:
        print(r)
    print(json.dumps({k: v for k, v in res["meta"].items() if k not in ("grid", "features")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
