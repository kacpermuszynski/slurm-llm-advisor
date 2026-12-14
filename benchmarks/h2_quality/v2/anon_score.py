#!/usr/bin/env python3
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multigrascco as mg
import stats

REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TAG_RE = re.compile(r"<(/?)([A-Z][A-Z0-9_]*)(?:\s[^<>]*)?>")

PredSpan = Tuple[int, int, str]
CHAR_RULE = "char-coverage-v1"
SPAN_RULE = "H2-t(a)"
MappedSpan = Tuple[int, int, str, Set[int]]


def parse_tags(output: str) -> Tuple[str, List[PredSpan], int]:
    plain: List[str] = []
    pos = 0
    stack: List[Tuple[str, int]] = []
    spans: List[PredSpan] = []
    malformed = 0
    last = 0
    for m in TAG_RE.finditer(output):
        chunk = output[last:m.start()]
        plain.append(chunk)
        pos += len(chunk)
        last = m.end()
        closing, name = m.group(1) == "/", m.group(2)
        if not closing:
            stack.append((name, pos))
        elif stack and stack[-1][0] == name:
            _, start = stack.pop()
            if pos > start:
                spans.append((start, pos, name))
        else:
            malformed += 1
    plain.append(output[last:])
    malformed += len(stack)
    return "".join(plain), sorted(spans), malformed


def _ws(s: str) -> str:
    return " ".join(s.split())


def char_map(copy: str, original: str) -> Dict[int, int]:
    sm = difflib.SequenceMatcher(None, copy, original, autojunk=False)
    out: Dict[int, int] = {}
    for tag, i1, i2, j1, _ in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                out[i1 + k] = j1 + k
    return out


def map_spans(spans: List[PredSpan], copy: str, original: str) -> Tuple[List[MappedSpan], int, Set[int]]:
    if copy == original:
        return [(s, e, n, set(range(s, e))) for s, e, n in spans], 0, {i for s, e, _ in spans for i in range(s, e)}
    cmap = char_map(copy, original)
    out, unmapped = [], 0
    covered: Set[int] = set()
    for s, e, name in spans:
        idx = [cmap[i] for i in range(s, e) if i in cmap]
        if not idx:
            unmapped += 1
            continue
        out.append((min(idx), max(idx) + 1, name, set(idx)))
        covered.update(idx)
    return out, unmapped, covered


def _trim(text: str, s: int, e: int) -> Tuple[int, int]:
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def score_letter(letter: mg.Letter, output: Optional[str], finish_reason: Optional[str] = None) -> Dict[str, Any]:
    out = output or ""
    copy, spans, malformed = parse_tags(out)
    pred, unmapped, covered = map_spans(spans, copy, letter.text)
    pred = [(*_trim(letter.text, s, e), n, a) for s, e, n, a in pred]
    pred = [p for p in pred if p[1] > p[0]]
    gold = letter.spans

    def nonws(g) -> Set[int]:
        return {i for i in range(g.start, g.end) if not letter.text[i].isspace()}

    pred_chars: Set[int] = set().union(*(p[3] for p in pred))

    def hit_relaxed(g) -> bool:
        return bool(nonws(g) & pred_chars)

    def hit_strict(g, p) -> bool:
        return (p[0], p[1]) == (g.start, g.end) and nonws(g) <= p[3]

    row: Dict[str, Any] = dict(id=letter.id, empty=not out.strip(),
                               truncated=finish_reason == "length", faithful_exact=copy == letter.text,
                               faithful_ws=_ws(copy) == _ws(letter.text), malformed_tags=malformed,
                               pred_spans=len(pred), unmapped_spans=unmapped)
    by_type: Dict[str, List[int]] = {}
    for label in ("PHI", "IPI"):
        g = [s for s in gold if s.label == label]
        hit_r = [s for s in g if hit_relaxed(s)]
        hit_s = [s for s in g if any(hit_strict(s, p) for p in pred)]
        row.update({f"{label.lower()}_gold": len(g), f"{label.lower()}_hit_relaxed": len(hit_r),
                    f"{label.lower()}_hit_strict": len(hit_s)})
        hits = {id(s) for s in hit_r}
        if label == "PHI":
            row["phi_hits"] = [[s.start, s.end, int(id(s) in hits)] for s in g]
        for s in g:
            t = by_type.setdefault(f"{label}:{s.type}", [0, 0])
            t[0] += 1
            t[1] += id(s) in hits
    g_phi = [s for s in gold if s.label == "PHI"]
    fill_r = [s for s in g_phi if any(s.start < p[1] and p[0] < s.end for p in pred)]
    fill_s = [s for s in g_phi if any((p[0], p[1]) == (s.start, s.end) for p in pred)]
    row["phi_lost_vs_fill_relaxed"] = sum(1 for s in fill_r if not hit_relaxed(s))
    row["phi_lost_vs_fill_strict"] = sum(1 for s in fill_s if not any(hit_strict(s, p) for p in pred))
    row["phi_leaks"] = row["phi_gold"] - row["phi_hit_relaxed"]
    phi_chars = {i for s in gold if s.label == "PHI" for i in range(s.start, s.end) if not letter.text[i].isspace()}
    missed = len(phi_chars - covered)
    row.update(span_rule=SPAN_RULE, phi_chars_rule=CHAR_RULE, phi_chars=len(phi_chars), phi_chars_missed=missed,
               phi_char_miss_rate=_ratio(missed, len(phi_chars)))
    gold_chars = set().union(*(nonws(s) for s in gold))
    row["pred_hit_relaxed"] = sum(1 for p in pred if p[3] & gold_chars)
    row["pred_hit_strict"] = sum(1 for p in pred if any(hit_strict(s, p) for s in gold))
    row["by_type"] = by_type
    return row


def _ratio(n: float, d: float) -> Optional[float]:
    return round(n / d, 4) if d else None


def summarise(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    tot = {k: sum(r[k] for r in rows) for k in ("phi_gold", "phi_hit_relaxed", "phi_hit_strict", "ipi_gold",
                                                "ipi_hit_relaxed", "ipi_hit_strict", "pred_spans", "pred_hit_relaxed",
                                                "pred_hit_strict", "phi_leaks", "unmapped_spans", "malformed_tags")}
    p_r = _ratio(tot["pred_hit_relaxed"], tot["pred_spans"])
    rec_all = _ratio(tot["phi_hit_relaxed"] + tot["ipi_hit_relaxed"], tot["phi_gold"] + tot["ipi_gold"])
    by_type: Dict[str, List[int]] = {}
    for r in rows:
        for k, (g, h) in r["by_type"].items():
            t = by_type.setdefault(k, [0, 0])
            t[0] += g
            t[1] += h
    n = len(rows)
    with_phi = [r for r in rows if r["phi_chars"]]
    return {
        "letters": n,
        "phi_recall_relaxed": _ratio(tot["phi_hit_relaxed"], tot["phi_gold"]),
        "phi_recall_strict": _ratio(tot["phi_hit_strict"], tot["phi_gold"]),
        "ipi_recall_relaxed": _ratio(tot["ipi_hit_relaxed"], tot["ipi_gold"]),
        "ipi_recall_strict": _ratio(tot["ipi_hit_strict"], tot["ipi_gold"]),
        "precision_relaxed": p_r, "precision_strict": _ratio(tot["pred_hit_strict"], tot["pred_spans"]),
        "f1_all_relaxed": round(2 * p_r * rec_all / (p_r + rec_all), 4) if p_r and rec_all else None,
        "phi_leaks_per_letter": round(tot["phi_leaks"] / n, 3) if n else None,
        "phi_char_miss_rate_macro": _ratio(sum(r["phi_chars_missed"] / r["phi_chars"] for r in with_phi),
                                           len(with_phi)),
        "phi_char_miss_rate_micro": _ratio(sum(r["phi_chars_missed"] for r in with_phi),
                                           sum(r["phi_chars"] for r in with_phi)),
        "fidelity_exact": _ratio(sum(r["faithful_exact"] for r in rows), n),
        "fidelity_whitespace": _ratio(sum(r["faithful_ws"] for r in rows), n),
        "truncated_share": _ratio(sum(r["truncated"] for r in rows), n),
        "truncated_answers": sum(r["truncated"] for r in rows),
        "empty_answers": sum(r["empty"] for r in rows), "unmapped_spans": tot["unmapped_spans"],
        "malformed_tags": tot["malformed_tags"],
        "recall_by_type": {k: dict(gold=g, recall=_ratio(h, g)) for k, (g, h) in sorted(by_type.items())},
        "phi_lost_vs_fill_relaxed": sum(r.get("phi_lost_vs_fill_relaxed", 0) for r in rows),
        "phi_lost_vs_fill_strict": sum(r.get("phi_lost_vs_fill_strict", 0) for r in rows),
    }


def compare(first: List[Dict[str, Any]], second: List[Dict[str, Any]], resamples: int = stats.RESAMPLES,
            seed: int = stats.SEED, level: float = stats.LEVEL) -> Dict[str, Any]:
    a = {r["id"]: r for r in first}
    b = {r["id"]: r for r in second}
    if set(a) != set(b):
        raise ValueError(f"the two variants were scored on different letters ({len(set(a) ^ set(b))} differ)")
    ids = sorted(a)
    if any(r.get("span_rule") != SPAN_RULE for r in (*first, *second)):
        raise ValueError(f"per-letter rows without span_rule = {SPAN_RULE} (rescore with the current anon_score.py)")
    if any("phi_chars" not in r or r.get("phi_chars_rule") != CHAR_RULE for r in (*first, *second)):
        raise ValueError(f"per-letter rows without phi_chars_rule = {CHAR_RULE} (rescore with the current anon_score.py)")
    if any("truncated" not in r for r in (*first, *second)):
        raise ValueError("per-letter rows without truncated (rescore with the current anon_score.py)")
    if any(a[i]["phi_chars"] != b[i]["phi_chars"] for i in ids):
        raise ValueError("the two variants were scored on different gold PHI characters (same --policy for both?)")
    rec = stats.ratio_difference([a[i]["phi_hit_relaxed"] for i in ids], [a[i]["phi_gold"] for i in ids],
                                 [b[i]["phi_hit_relaxed"] for i in ids], [b[i]["phi_gold"] for i in ids],
                                 resamples=resamples, seed=seed, scale=100.0, level=level,
                                 margin=stats.ANON_MARGIN_POINTS)
    rec["verdict"] = stats.noninferiority(rec["ci_low"], rec["ci_high"], stats.ANON_MARGIN_POINTS)
    rec["margin_points"] = stats.ANON_MARGIN_POINTS
    leaks = stats.mean_difference([a[i]["phi_leaks"] for i in ids], [b[i]["phi_leaks"] for i in ids],
                                  resamples=resamples, seed=seed, level=level)
    with_phi = [i for i in ids if a[i]["phi_chars"]]
    macro = stats.mean_difference([100.0 * a[i]["phi_chars_missed"] / a[i]["phi_chars"] for i in with_phi],
                                  [100.0 * b[i]["phi_chars_missed"] / b[i]["phi_chars"] for i in with_phi],
                                  resamples=resamples, seed=seed, level=level)
    micro = stats.ratio_difference([a[i]["phi_chars_missed"] for i in with_phi], [a[i]["phi_chars"] for i in with_phi],
                                   [b[i]["phi_chars_missed"] for i in with_phi], [b[i]["phi_chars"] for i in with_phi],
                                   resamples=resamples, seed=seed, scale=100.0, level=level)
    truncated = {name: _ratio(sum(v[i]["truncated"] for i in ids), len(ids))
                 for name, v in (("first", a), ("second", b))}
    return {"primary_phi_recall_relaxed_points": rec, "truncated_share": truncated, "phi_leaks_per_letter": leaks,
            "phi_char_miss_rate_macro_points": macro, "phi_char_miss_rate_micro_points": micro}


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(os.path.expanduser(path), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--release", required=True, help="the unzipped MultiGraSCCo folder (Polish_PHI.json, Polish_IPI.json)")
    s.add_argument("--policy", required=True, choices=mg.POLICIES, help="gold spans with bad offsets")
    s.add_argument("--language", default=mg.TEST_LANGUAGE, choices=mg.LANGUAGES,
                   help="the release's language version")
    s.add_argument("--outputs", required=True, help="a real-task cell's .outputs.jsonl (id = letter filename)")
    s.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "score":
        out_dir = os.path.abspath(os.path.expanduser(a.out_dir))
        letters = mg.load_letters(a.release, a.policy, a.language)
        records = read_jsonl(a.outputs)
        if any("finish_reason" not in r for r in records):
            raise SystemExit(f"{a.outputs}: records without finish_reason (not a real-task cell's .outputs.jsonl)")
        outputs = {r["id"]: r for r in records}
        missing = [l.id for l in letters if l.id not in outputs]
        rows = [score_letter(l, outputs.get(l.id, {}).get("text"), outputs.get(l.id, {}).get("finish_reason"))
                for l in letters]
        summ = dict(summarise(rows), policy=a.policy, language=a.language, missing_outputs=missing,
                    gold=mg.summary(letters))
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "per_letter.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summ, f, indent=1, ensure_ascii=False)
        print(json.dumps({k: v for k, v in summ.items() if k != "recall_by_type"}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
