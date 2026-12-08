"""Compares two or more eval runs (JSONL files from tests/evals/results/).

Usage, from the project root:
    python -m tests.evals.compare tests/evals/results/A.jsonl tests/evals/results/B.jsonl

Shows, per run: passes, stable cases, cost, turns and tools. Then, the cases whose
result changed between runs. It only compares the cases present in all of them.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def load(path: str) -> dict[str, list[dict]]:
    """{case id: [runs]}"""
    by_case = defaultdict(list)
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            by_case[r["id"]].append(r)
    return by_case


def main(paths: list[str]) -> None:
    runs = {Path(p).stem: load(p) for p in paths}
    common = set.intersection(*(set(r) for r in runs.values()))
    if not common:
        sys.exit("The runs have no cases in common.")
    print(f"{len(common)} cases in common\n")

    print(f"{'run':45} {'passed':>10} {'stable':>9} {'$/run':>10} {'turns':>7} {'tools':>6} {'describe':>9}")
    for name, by_case in runs.items():
        rs = [r for cid in common for r in by_case[cid]]
        n = len(rs)
        ok = sum(r["ok"] for r in rs)
        stable = sum(all(r["ok"] for r in by_case[cid]) for cid in common)
        describe = sum("describe_ticker" in r["tool_names"] for r in rs)
        print(f"{name:45} {f'{ok}/{n}':>10} {f'{stable}/{len(common)}':>9} "
              f"{sum(r['cost_usd'] for r in rs) / n:>10.5f} {sum(r['model_calls'] for r in rs) / n:>7.2f} "
              f"{sum(r['tool_calls'] for r in rs) / n:>6.2f} {f'{describe}/{n}':>9}")

    changed = []
    for cid in sorted(common):
        rates = [sum(r["ok"] for r in by_case[cid]) / len(by_case[cid]) for by_case in runs.values()]
        if len(set(rates)) > 1:
            changed.append((cid, rates))
    print("\nCases that changed:" if changed else "\nNo case changed its result.")
    for cid, rates in changed:
        print(f"  {cid:26} " + "  →  ".join(f"{rate:.0%}" for rate in rates))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1:])
