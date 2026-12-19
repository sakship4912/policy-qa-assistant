"""Compare the scores of two eval runs.

Usage:  python evals/compare.py evals/results/<before>.json evals/results/<after>.json
"""

import json
import sys

a, b = (json.load(open(p)) for p in sys.argv[1:3])
print(f"{'score':24} {'before':>10} {'after':>10}   before: {a.get('note') or a['config']}")
for k, v in a["scores"].items():
    if isinstance(v, dict):
        continue
    print(f"{k:24} {v!s:>10} {b['scores'].get(k)!s:>10}")
print(f"after: {b.get('note') or b['config']}")
