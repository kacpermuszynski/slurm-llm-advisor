#!/usr/bin/env python3
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

POLICIES = ("exclude", "reanchor", "as-is")
LANGUAGES = ("Arabic", "English", "French", "German", "Italian", "Persian", "Polish", "Russian", "Turkish", "Ukrainian")
TEST_LANGUAGE = "Polish"


@dataclass
class Span:
    start: int
    end: int
    label: str
    type: str
    text: str


@dataclass
class Letter:
    id: str
    text: str
    spans: List[Span]
    problems: List[str] = field(default_factory=list)

    def gold(self, label: str) -> List[Span]:
        return [s for s in self.spans if s.label == label]


def _read(path: str) -> Dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        docs = json.load(f)
    return {d["filename"]: d for d in docs}


def bad_offsets(text: str, entities: List[dict]) -> List[int]:
    return [i for i, e in enumerate(entities) if text[e["start"]:e["end"]] != e["text"]]


def _occurrences(text: str, needle: str) -> List[int]:
    out, i = [], text.find(needle)
    while i >= 0:
        out.append(i)
        i = text.find(needle, i + 1)
    return out


def reanchor(text: str, entities: List[dict]) -> Tuple[List[dict], List[str]]:
    ents = sorted((dict(e) for e in entities), key=lambda e: (e["start"], e["end"]))
    ok = [text[e["start"]:e["end"]] == e["text"] for e in ents]
    problems = []
    for i, e in enumerate(ents):
        if ok[i]:
            continue
        lo = max([ents[j]["end"] for j in range(i) if ok[j]] or [0])
        hi = min([ents[j]["start"] for j in range(i + 1, len(ents)) if ok[j]] or [len(text)])
        taken = [(x["start"], x["end"]) for j, x in enumerate(ents) if ok[j] and j != i]
        free = [p for p in _occurrences(text, e["text"])
                if not any(p < b and a < p + len(e["text"]) for a, b in taken)]
        cands = [p for p in free if p >= lo and p + len(e["text"]) <= hi] or free
        if not cands:
            problems.append(f"{e['type']} {e['text']!r}: text not in letter, dropped")
            e["_drop"] = True
            continue
        best = min(cands, key=lambda p: abs(p - e["start"]))
        if sum(1 for p in cands if abs(p - e["start"]) == abs(best - e["start"])) > 1:
            problems.append(f"{e['type']} {e['text']!r}: ambiguous, dropped")
            e["_drop"] = True
            continue
        e["start"], e["end"] = best, best + len(e["text"])
        ok[i] = True
        problems.append(f"{e['type']} {e['text']!r}: re-anchored")
    return [e for e in ents if not e.get("_drop")], problems


def release_files(release_dir: str, language: str = TEST_LANGUAGE) -> Tuple[str, str]:
    if language not in LANGUAGES:
        raise ValueError(f"unknown language {language!r}; the release holds {LANGUAGES}")
    root = os.path.expanduser(release_dir)
    return os.path.join(root, f"{language}_PHI.json"), os.path.join(root, f"{language}_IPI.json")


def load_letters(release_dir: str, policy: str, language: str = TEST_LANGUAGE) -> List[Letter]:
    if policy not in POLICIES:
        raise ValueError(f"gold policy must be one of {POLICIES}")
    phi_path, ipi_path = release_files(release_dir, language)
    phi, ipi = _read(phi_path), _read(ipi_path)
    if set(phi) != set(ipi):
        raise ValueError(f"{language}_PHI.json and {language}_IPI.json list different letters")
    letters = []
    for name in sorted(phi):
        text = phi[name]["text"]
        if ipi[name]["text"] != text:
            raise ValueError(f"{name}: PHI and IPI texts differ")
        spans, problems = [], []
        for label, src in (("PHI", phi[name]), ("IPI", ipi[name])):
            ents = src["entities"]
            bad = bad_offsets(text, ents)
            if bad and policy == "exclude":
                problems.append(f"{label}: {len(bad)} bad offsets, letter excluded")
            elif bad and policy == "reanchor":
                ents, p = reanchor(text, ents)
                problems += [f"{label}: {x}" for x in p]
            elif bad:
                problems.append(f"{label}: {len(bad)} bad offsets kept as given")
            spans += [Span(e["start"], e["end"], label, e["type"], e["text"]) for e in ents]
        if policy == "exclude" and problems:
            continue
        letters.append(Letter(id=name, text=text, spans=sorted(spans, key=lambda s: (s.start, s.end)),
                              problems=problems))
    return letters


def summary(letters: List[Letter]) -> Dict[str, object]:
    return {"letters": len(letters), "phi": sum(len(l.gold("PHI")) for l in letters),
            "ipi": sum(len(l.gold("IPI")) for l in letters),
            "letters_with_problems": sorted(l.id for l in letters if l.problems)}
