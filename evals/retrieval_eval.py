"""Retrieval-only check: are the expected pages in the top k? No API key needed.

Usage:  python evals/retrieval_eval.py --k 4 6
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from policy_qa.config import Settings  # noqa: E402
from policy_qa.retrieve import Retriever  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="+", default=[4])
    args = ap.parse_args()
    retriever = Retriever.from_settings(Settings())
    qs = [json.loads(x) for x in (ROOT / "evals" / "questions.jsonl").read_text().splitlines() if x]
    qs = [q for q in qs if q["expected_pages"]]
    for k in args.k:
        full = partial = 0
        misses = []
        for q in qs:
            got = {(h.file, h.page) for h in retriever.retrieve(q["question"], k=k)}
            want = {(p["file"], p["page"]) for p in q["expected_pages"]}
            found = len(want & got)
            full += found == len(want)
            partial += found > 0
            if found < len(want):
                misses.append(f'{q["id"]} missing {sorted(want - got)}')
        print(f"k={k}: all expected pages retrieved {full}/{len(qs)}, "
              f"at least one {partial}/{len(qs)}")
        for m in misses:
            print("   ", m)


if __name__ == "__main__":
    main()
