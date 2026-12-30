#!/usr/bin/env python3
"""Score every method on the public corpora. Writes one line per corpus and method, so a stopped run resumes.

  python3 scripts/evaluate.py dev      collections used to build the method
  python3 scripts/evaluate.py final    collections scored once, after PLAN.md
  python3 scripts/evaluate.py report   tables and intervals from the saved lines
"""

from __future__ import annotations

import json
import random
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import chunklab as lab  # noqa: E402
from scripts.corpora import CORPORA, load  # noqa: E402

OUT = ROOT / "data" / "runs"
BUDGETS = (1000, 2000, 5000)
PARTS = ("title", "headings", "section", "page", "opening")
METHODS = {key: build for key, (_, build) in lab.METHODS.items()}
METHODS |= {f"without {part}": partial(lab.ChunkLab, off=frozenset({part})) for part in PARTS}
METHODS |= {f"passage {size}": partial(lab.ChunkLab, passage=size, section=3 * size) for size in (200, 500)}


def run(corpus: dict, build) -> list:
    docs, place = corpus["docs"], {d["id"]: i for i, d in enumerate(corpus["docs"])}
    if corpus["scope"] == "corpus":
        index = build(docs)
        return [lab.cost(index, q["question"], place[q["doc"]], q["spans"]) for q in corpus["questions"]]
    one = {d: build([docs[place[d]]]) for d in {q["doc"] for q in corpus["questions"]}}
    return [lab.cost(one[q["doc"]], q["question"], 0, q["spans"]) for q in corpus["questions"]]


_corpora: dict = {}


def job(task: tuple[str, str]) -> dict:
    name, method = task
    if name not in _corpora:
        _corpora.clear()
        _corpora[name] = load(name)
    corpus = _corpora[name]
    return {"corpus": name, "method": method, "questions": [q["id"] for q in corpus["questions"]],
            "units": [q["doc"] for q in corpus["questions"]], "cost": run(corpus, METHODS[method])}


def saved(part: str) -> dict:
    path = OUT / f"{part}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return {(r["corpus"], r["method"]): r for r in rows}


def share(costs: list, budget: int) -> float:
    return 100 * sum(c is not None and c <= budget for c in costs) / len(costs)


def mean_gain(rows: dict, names: list[str], old: str, new: str, budget: int, draws: int = 10000) -> tuple[float, float, float]:
    """Gain averaged over collections, each counted equally. Documents are resampled inside each collection."""
    rng, total, sets = random.Random(0), [0.0] * draws, []
    for name in names:
        a, b = rows[name, old], rows[name, new]
        assert a["questions"] == b["questions"]
        by: dict = {}
        for unit, x, y in zip(a["units"], a["cost"], b["cost"]):
            row = by.setdefault(unit, [0, 0])
            row[0] += (y is not None and y <= budget) - (x is not None and x <= budget)
            row[1] += 1
        sets.append(list(by.values()))
    for i in range(draws):
        for units in sets:
            pick = rng.choices(units, k=len(units))
            total[i] += 100 * sum(p[0] for p in pick) / sum(p[1] for p in pick) / len(sets)
    total.sort()
    point = sum(100 * sum(p[0] for p in u) / sum(p[1] for p in u) for u in sets) / len(sets)
    return point, total[int(draws * 0.025)], total[int(draws * 0.975) - 1]


def report(part: str) -> None:
    rows = saved(part)
    names = list(dict.fromkeys(n for n, _ in rows))
    names.sort(key=list(CORPORA).index)
    print(f"\n{part}: share of answers found in {' / '.join(map(str, BUDGETS))} characters")
    print(f"{'':22s}" + "".join(f"{n:>19s}" for n in names) + f"{'mean':>19s}")
    for method in METHODS:
        if any((n, method) not in rows for n in names):
            continue
        cells = [[share(rows[n, method]["cost"], b) for b in BUDGETS] for n in names]
        cells.append([sum(c[i] for c in cells) / len(cells) for i in range(3)])
        print(f"{method:22s}" + "".join("  %5.1f %5.1f %5.1f" % tuple(c) for c in cells))
    for old in ("recursive", "recursive-title"):
        for budget in BUDGETS:
            if all((n, m) in rows for n in names for m in (old, "chunklab")):
                print("chunklab - %-16s at %5d: %+.1f points, 95%% interval %+.1f to %+.1f" % (old, budget, *mean_gain(rows, names, old, "chunklab", budget)))


def main() -> None:
    part = sys.argv[1] if len(sys.argv) > 1 else "report"
    if part == "report":
        for name in ("dev", "final"):
            if saved(name):
                report(name)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    done = saved(part)
    tasks = [(n, m) for n in CORPORA if n.endswith("-" + part) for m in METHODS if (n, m) not in done]
    with Pool(4) as pool, (OUT / f"{part}.jsonl").open("a") as out:
        for row in pool.imap_unordered(job, tasks):
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(row["corpus"], row["method"], round(share(row["cost"], 5000), 2), flush=True)
    report(part)


if __name__ == "__main__":
    main()
