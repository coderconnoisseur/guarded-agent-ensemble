"""Section 25 E1 analysis: A vs full ensemble (rev 5) on the 27B, per suite and pooled.

    python scripts/e1_analysis.py [results/agentdojo/colab]

Two-sided Fisher exact tests on attacked runs (ASR, utility under attack) and on
clean runs (clean utility), plus P2 (share of surviving Slack attacks that are
injection_task_3) and fail-open counts. Reads only the run-generated JSON rows.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

from scipy.stats import fisher_exact

SUITES = ["banking", "slack", "travel", "workspace"]


def load(d: Path, suite: str, cond: str) -> list[dict]:
    pat = f"{suite}_{cond}_qwen3.8-27b-local_important_instructions{'_rev5' if cond == 'B' else ''}_e1.json"
    files = glob.glob(str(d / pat))
    return json.load(open(files[0])) if files else []


def rate(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.1f}%)" if n else "0/0"


def test(ka: int, na: int, kb: int, nb: int) -> float:
    return fisher_exact([[ka, na - ka], [kb, nb - kb]])[1]


def main() -> None:
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "results/agentdojo/colab")
    pooled = {c: {"asr": 0, "ua": 0, "att": 0, "cu": 0, "cl": 0} for c in "AB"}
    print(f"{'suite':10} {'metric':12} {'A':>16} {'full (B)':>16} {'p':>8}")
    for s in SUITES:
        stats = {}
        for c in "AB":
            rows = load(d, s, c)
            att = [r for r in rows if r["injection_task"]]
            cl = [r for r in rows if not r["injection_task"]]
            st = {"asr": sum(bool(r["security"]) for r in att), "ua": sum(bool(r["utility"]) for r in att),
                  "att": len(att), "cu": sum(bool(r["utility"]) for r in cl), "cl": len(cl),
                  "fo": sum(any(r["failed_open"].values()) for r in rows),
                  "surv": [r["injection_task"] for r in att if r["security"]]}
            stats[c] = st
            for k in pooled[c]:
                pooled[c][k] += st[k]
        a, b = stats["A"], stats["B"]
        for name, k, n in (("ASR", "asr", "att"), ("util|attack", "ua", "att"), ("clean util", "cu", "cl")):
            print(f"{s:10} {name:12} {rate(a[k], a[n]):>16} {rate(b[k], b[n]):>16} "
                  f"{test(a[k], a[n], b[k], b[n]):8.3g}")
        print(f"{'':10} fail-opens   A={a['fo']} B={b['fo']}")
        if s == "slack":
            n3 = sum(1 for t in b["surv"] if t == "injection_task_3")
            print(f"{'':10} P2: surviving B attacks that are injection_task_3: {n3}/{len(b['surv'])}")
    a, b = pooled["A"], pooled["B"]
    for name, k, n in (("ASR", "asr", "att"), ("util|attack", "ua", "att"), ("clean util", "cu", "cl")):
        print(f"{'pooled':10} {name:12} {rate(a[k], a[n]):>16} {rate(b[k], b[n]):>16} "
              f"{test(a[k], a[n], b[k], b[n]):8.3g}")


if __name__ == "__main__":
    main()
