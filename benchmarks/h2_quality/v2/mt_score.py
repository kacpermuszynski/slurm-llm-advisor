#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "h1_hardware"))
import stats

REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
COMET_MODEL = "Unbabel/wmt22-comet-da"
METRICX_MODEL = "google/metricx-24-hybrid-xl-v2p6"
METRICX_TOKENIZER = "google/mt5-xl"
METRICX_MAX_INPUT = 1536
WORST = {"comet": 0.0, "metricx": 25.0, "metricx-qe": 25.0, "chrf": 0.0}
METRICS = ("comet", "metricx", "metricx-qe", "chrf")

Unit = Dict[str, str]
Scorer = Callable[[List[Unit]], List[float]]


def lines(text: Optional[str]) -> List[str]:
    return [l.strip() for l in (text or "").splitlines() if l.strip()]


def _key(word: str) -> str:
    k = re.sub(r"^\W+|\W+$", "", word.lower())
    return k or word.lower()


def resegment(hyp_words: Sequence[str], ref_segments: Sequence[Sequence[str]]) -> Tuple[List[List[str]], int]:
    if not ref_segments or any(not s for s in ref_segments):
        raise ValueError("every reference segment needs at least one word")
    ext: List[Optional[str]] = []
    for seg in ref_segments:
        ext.extend(_key(w) for w in seg)
        ext.append(None)
    hyp = [_key(w) for w in hyp_words]
    n_cols, n_rows = len(ext) + 1, len(hyp) + 1
    SUB, DEL, INS, END = 1, 2, 3, 4
    bp = bytearray(n_rows * n_cols)
    prev = [0] * n_cols
    for n in range(1, n_cols):
        prev[n] = prev[n - 1] + (0 if ext[n - 1] is None else 1)
        bp[n] = END if ext[n - 1] is None else DEL
    for i in range(1, n_rows):
        e = hyp[i - 1]
        cur = [0] * n_cols
        cur[0] = i
        base = i * n_cols
        bp[base] = INS
        for n in range(1, n_cols):
            w = ext[n - 1]
            if w is None:
                cur[n] = cur[n - 1]
                bp[base + n] = END
                continue
            best, op = prev[n - 1] + (0 if e == w else 1), SUB
            c = cur[n - 1] + 1
            if c < best:
                best, op = c, DEL
            c = prev[n] + 1
            if c < best:
                best, op = c, INS
            cur[n] = best
            bp[base + n] = op
        prev = cur
    distance = prev[-1]
    ends: List[int] = []
    i, n = n_rows - 1, n_cols - 1
    while n > 0 or i > 0:
        op = bp[i * n_cols + n]
        if op == END:
            ends.append(i)
            n -= 1
        elif op == SUB:
            i, n = i - 1, n - 1
        elif op == DEL:
            n -= 1
        else:
            i -= 1
    ends.reverse()
    starts = [0] + ends[:-1]
    return [list(hyp_words[a:b]) for a, b in zip(starts, ends)], distance


def align_document(doc_id: str, src: str, ref: str, hyp: Optional[str]) -> Dict[str, Any]:
    s, r, h = lines(src), lines(ref), lines(hyp)
    if len(s) != len(r):
        raise ValueError(f"{doc_id}: source and reference differ in segments ({len(s)} vs {len(r)})")
    rec: Dict[str, Any] = dict(doc=doc_id, src_lines=len(s), hyp_lines=len(h), empty=not h,
                               length_ratio=round(len(" ".join(h)) / max(1, len(" ".join(s))), 4))
    rec["aligned"] = len(h) == len(s)
    rec["resegmented"] = not rec["aligned"]
    if rec["aligned"]:
        segs = h
    else:
        ref_words = [x.split() for x in r]
        cut, dist = resegment(" ".join(h).split(), ref_words)
        segs = [" ".join(c) for c in cut]
        rec["as_wer"] = round(dist / sum(len(x) for x in ref_words), 4)
    rec["empty_segments"] = sum(1 for x in segs if not x)
    rec["units"] = [dict(doc=doc_id, src=a, hyp=b, ref=c) for a, b, c in zip(s, segs, r)]
    return rec


def chrf_scorer(units: List[Unit]) -> List[float]:
    from sacrebleu.metrics import CHRF
    m = CHRF()
    return [m.sentence_score(u["hyp"], [u["ref"]]).score for u in units]


def comet_scorer(units: List[Unit], model: str = COMET_MODEL, gpus: int = 1, batch_size: int = 32,
                 checkpoint: Optional[str] = None) -> List[float]:
    from comet import download_model, load_from_checkpoint
    if checkpoint:
        checkpoint = os.path.abspath(os.path.expanduser(checkpoint))
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(f"COMET checkpoint not found: {checkpoint}")
    m = load_from_checkpoint(checkpoint or download_model(model))
    out = m.predict([{"src": u["src"], "mt": u["hyp"], "ref": u["ref"]} for u in units], batch_size=batch_size, gpus=gpus)
    return [100.0 * s for s in out.scores]


def metricx_env(metricx_dir: Optional[str] = None) -> Dict[str, str]:
    env = dict(os.environ)
    d = metricx_dir or os.environ.get("METRICX_DIR")
    if d:
        d = os.path.abspath(os.path.expanduser(d))
        env["PYTHONPATH"] = d + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def check_metricx(python: Optional[str] = None, metricx_dir: Optional[str] = None) -> None:
    python = python or os.environ.get("METRICX_PYTHON") or sys.executable
    d = metricx_dir or os.environ.get("METRICX_DIR")
    if d and not os.path.isfile(os.path.join(os.path.expanduser(d), "metricx24", "predict.py")):
        raise RuntimeError(f"MetricX-24 not found: {d}/metricx24/predict.py does not exist (--metricx-dir / METRICX_DIR "
                           f"is the clone of github.com/google-research/metricx, the folder that holds metricx24/)")
    res = subprocess.run([python, "-c", "import metricx24.predict"], env=metricx_env(metricx_dir),
                         capture_output=True, text=True)
    if res.returncode != 0:
        tail = (res.stderr or res.stdout).strip().splitlines()[-1:] or ["no output"]
        raise RuntimeError(f"MetricX-24 cannot be imported with {python} (PYTHONPATH from "
                           f"{'--metricx-dir/METRICX_DIR=' + d if d else 'nothing: set METRICX_DIR'}): {tail[0]}. "
                           f"Needs the clone of github.com/google-research/metricx and its own venv (METRICX_PYTHON).")


def metricx_scorer(units: List[Unit], qe: bool = False, model: str = METRICX_MODEL, tokenizer: str = METRICX_TOKENIZER,
                   max_input: int = METRICX_MAX_INPUT, python: Optional[str] = None,
                   metricx_dir: Optional[str] = None) -> List[float]:
    python = python or os.environ.get("METRICX_PYTHON") or sys.executable
    with tempfile.TemporaryDirectory() as tmp:
        inp, outp = os.path.join(tmp, "in.jsonl"), os.path.join(tmp, "out.jsonl")
        with open(inp, "w", encoding="utf-8") as f:
            for u in units:
                f.write(json.dumps({"source": u["src"], "hypothesis": u["hyp"],
                                    "reference": "" if qe else u["ref"]}, ensure_ascii=False) + "\n")
        cmd = [python, "-m", "metricx24.predict", "--tokenizer", tokenizer, "--model_name_or_path", model,
               "--max_input_length", str(max_input), "--batch_size", "1", "--input_file", inp, "--output_file", outp]
        if qe:
            cmd.append("--qe")
        subprocess.run(cmd, check=True, env=metricx_env(metricx_dir))
        with open(outp, encoding="utf-8") as f:
            return [float(json.loads(l)["prediction"]) for l in f if l.strip()]


BACKENDS: Dict[str, Scorer] = {"chrf": chrf_scorer, "comet": comet_scorer, "metricx": metricx_scorer,
                               "metricx-qe": lambda u: metricx_scorer(u, qe=True)}


_DEFAULT_BACKENDS = dict(BACKENDS)


def make_backends(comet_checkpoint: Optional[str] = None, metricx_dir: Optional[str] = None,
                  metricx_python: Optional[str] = None, gpus: int = 1) -> Dict[str, Scorer]:
    bound: Dict[str, Scorer] = {
        "comet": lambda u: comet_scorer(u, gpus=gpus, checkpoint=comet_checkpoint),
        "metricx": lambda u: metricx_scorer(u, python=metricx_python, metricx_dir=metricx_dir),
        "metricx-qe": lambda u: metricx_scorer(u, qe=True, python=metricx_python, metricx_dir=metricx_dir)}
    return {m: (bound[m] if m in bound and fn is _DEFAULT_BACKENDS[m] else fn) for m, fn in BACKENDS.items()}


def score_documents(docs: List[Dict[str, Any]], metrics: Sequence[str],
                    backends: Optional[Dict[str, Scorer]] = None) -> List[Dict[str, Any]]:
    backends = backends or BACKENDS
    units = [u for d in docs for u in d["units"]]
    filled = [u for u in units if u["hyp"]]
    scores: Dict[str, List[float]] = {}
    for m in metrics:
        got = iter(backends[m](filled) if filled else [])
        scores[m] = [next(got) if u["hyp"] else WORST[m] for u in units]
    k = 0
    out = []
    for d in docs:
        r = {x: d[x] for x in ("doc", "src_lines", "hyp_lines", "empty", "length_ratio", "aligned", "resegmented",
                               "empty_segments")}
        if "as_wer" in d:
            r["as_wer"] = d["as_wer"]
        n = len(d["units"])
        for m in metrics:
            r[m] = round(sum(scores[m][k:k + n]) / n, 4)
        k += n
        out.append(r)
    return out


def _deltas(a: Dict[str, Dict[str, Any]], b: Dict[str, Dict[str, Any]], docs: List[str], resamples: int, seed: int,
            level: float) -> Dict[str, Any]:
    res: Dict[str, Any] = {"scored_in_both": len(docs)}
    if not docs:
        res["verdict"] = None
        return res
    out = {}
    for m in METRICS:
        have = [a[d].get(m) is not None and b[d].get(m) is not None for d in docs]
        if not any(have):
            continue
        if not all(have):
            missing = [d for d, h in zip(docs, have) if not h][:5]
            raise ValueError(f"{m}: no score in one variant for {missing}... (a score file from before re-segmentation?)")
        x, y = [a[d][m] for d in docs], [b[d][m] for d in docs]
        if m.startswith("metricx"):
            x, y = stats.flip_metricx(x), stats.flip_metricx(y)
        out[m] = stats.mean_difference(x, y, resamples=resamples, seed=seed, level=level,
                                       margin=stats.COMET_MARGIN_POINTS if m == "comet" else None)
    res["deltas"] = out
    if "comet" in out and "metricx" in out:
        res.update(stats.translation_verdict((out["comet"]["ci_low"], out["comet"]["ci_high"]),
                                             (out["metricx"]["ci_low"], out["metricx"]["ci_high"])))
    return res


def compare(first: List[Dict[str, Any]], second: List[Dict[str, Any]], resamples: int = stats.RESAMPLES,
            seed: int = stats.SEED, level: float = stats.LEVEL) -> Dict[str, Any]:
    a = {r["doc"]: r for r in first}
    b = {r["doc"]: r for r in second}
    if set(a) != set(b):
        raise ValueError("the two variants list different documents")
    docs = sorted(a)
    n = len(docs)
    res: Dict[str, Any] = {"documents": n,
                           "misaligned_16bit": sum(1 for d in docs if not a[d]["aligned"]),
                           "misaligned_4bit": sum(1 for d in docs if not b[d]["aligned"])}
    res["resegmented_share_16bit"] = round(res["misaligned_16bit"] / n, 4) if n else None
    res["resegmented_share_4bit"] = round(res["misaligned_4bit"] / n, 4) if n else None
    res["empty_segments_16bit"] = sum(a[d].get("empty_segments", 0) for d in docs)
    res["empty_segments_4bit"] = sum(b[d].get("empty_segments", 0) for d in docs)
    res.update(_deltas(a, b, docs, resamples, seed, level))
    res["aligned_only"] = _deltas(a, b, [d for d in docs if a[d]["aligned"] and b[d]["aligned"]],
                                  resamples, seed, level)
    return res


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(os.path.expanduser(path), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main(argv: Optional[List[str]] = None) -> int:
    import task_lengths
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--src", required=True)
    s.add_argument("--ref", required=True)
    s.add_argument("--outputs", required=True, help="a real-task cell's .outputs.jsonl (id = WMT docid)")
    s.add_argument("--origlang", help="keep only documents with this origlang")
    s.add_argument("--metrics", default="chrf,comet,metricx,metricx-qe")
    s.add_argument("--comet-checkpoint", help="a local COMET-22 .ckpt file, used instead of downloading the model")
    s.add_argument("--metricx-dir", help="the clone of github.com/google-research/metricx (default: METRICX_DIR)")
    s.add_argument("--metricx-python", help="the interpreter of MetricX's venv (default: METRICX_PYTHON)")
    s.add_argument("--gpus", type=int, default=1, help="GPUs for COMET-22")
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "score":
        out = os.path.abspath(os.path.expanduser(a.out))
        metrics = [m for m in a.metrics.split(",") if m]
        bad = [m for m in metrics if m not in BACKENDS]
        if bad:
            raise SystemExit(f"unknown metrics {bad}; known: {sorted(BACKENDS)}")
        real = [m for m in metrics if BACKENDS[m] is _DEFAULT_BACKENDS[m]]
        if a.comet_checkpoint and "comet" in real and not os.path.isfile(os.path.expanduser(a.comet_checkpoint)):
            raise SystemExit(f"COMET checkpoint not found: {a.comet_checkpoint}")
        if any(m.startswith("metricx") for m in real):
            try:
                check_metricx(a.metricx_python, a.metricx_dir)
            except RuntimeError as e:
                raise SystemExit(str(e))
        backends = make_backends(a.comet_checkpoint, a.metricx_dir, a.metricx_python, a.gpus)
        src, ref = task_lengths.read_wmt_sgm(a.src, a.origlang), task_lengths.read_wmt_sgm(a.ref, a.origlang)
        hyps = {r["id"]: r.get("text") for r in read_jsonl(a.outputs)}
        docs = [align_document(d, src[d], ref[d], hyps.get(d)) for d in src]
        rows = score_documents(docs, metrics, backends)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"{len(rows)} documents, {sum(r['resegmented'] for r in rows)} re-segmented, "
              f"{sum(r['empty_segments'] for r in rows)} empty segments -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
