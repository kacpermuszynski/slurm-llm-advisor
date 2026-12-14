#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ID_LOW, ID_HIGH = 1000, 31000
SEED = 20261125


def build(prefix: int, distinct: int, gen: int, share_degree: int, groups: int,
          seed: int = SEED) -> List[Dict[str, Any]]:
    if min(prefix, distinct, gen, share_degree, groups) < 1:
        raise ValueError("all lengths and counts must be >= 1")
    rng = random.Random(seed)
    recs = []
    for g in range(groups):
        shared = [rng.randrange(ID_LOW, ID_HIGH) for _ in range(prefix)]
        for k in range(share_degree):
            own = [rng.randrange(ID_LOW, ID_HIGH) for _ in range(distinct)]
            recs.append({"id": f"g{g:03d}r{k:02d}", "group": g, "prompt": shared + own, "max_tokens": gen,
                         "extra": {"ignore_eos": True}})
    rng.shuffle(recs)
    return recs


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", type=int, default=2000, help="shared prefix tokens (BatchLLM: 2000 or 1000)")
    ap.add_argument("--distinct", type=int, default=200, help="distinct tokens per request (BatchLLM: 200 or 1000)")
    ap.add_argument("--gen", type=int, default=100, help="generated tokens per request (BatchLLM: 100)")
    ap.add_argument("--share-degree", type=int, default=8, help="requests per prefix (BatchLLM: 2-16)")
    ap.add_argument("--groups", type=int, default=64, help="number of distinct prefixes")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    recs = build(args.prefix, args.distinct, args.gen, args.share_degree, args.groups, args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(f"{len(recs)} requests ({args.groups} prefixes x {args.share_degree}), "
          f"{args.prefix}/{args.distinct}/{args.gen} tokens -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
