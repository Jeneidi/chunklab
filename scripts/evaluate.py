#!/usr/bin/env python3
"""Score every method on the public corpora. Writes one line per corpus and method, so a stopped run resumes.

  python3 scripts/evaluate.py dev      collections used to build the method
  python3 scripts/evaluate.py final    collections scored once, after PLAN.md
  python3 scripts/evaluate.py check    the fast scorer gives the same results as chunklab.py
  python3 scripts/evaluate.py overlap  find final pages that are also development pages
  python3 scripts/evaluate.py report   tables and intervals from the saved lines
  python3 scripts/evaluate.py depth    is the gain only near the top of a page? (added after the final test)
  python3 scripts/evaluate.py anywhere count the answer's words anywhere in the returned text (added after the final test)
"""

from __future__ import annotations

import json
import math
import random
import re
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
OVERLAP = OUT / "final-overlap.json"
PARTS = ("title", "headings", "section", "page", "opening")
RIVALS = ("recursive", "recursive-title", "recursive-page")
METHODS = {key: build for key, (_, build) in lab.METHODS.items()}
METHODS |= {f"without {part}": partial(lab.ChunkLab, off=frozenset({part})) for part in PARTS}
METHODS["blocks + fading page"] = lambda docs: lab.Blocks(docs, lab.structural_chunks, True, 1, True)  # weight 1 did best on development
METHODS |= {f"passage {size}": partial(lab.ChunkLab, passage=size, section=3 * size) for size in (200, 500)}


class FastBM25(lab.BM25):
    """The same sums in numpy. `check` proves that every result is identical to the plain version."""

    def __init__(self, texts):
        super().__init__(texts)
        self.postings = {t: (np.array([i for i, _ in p]), np.array([w for _, w in p])) for t, p in self.postings.items()}

    def scores(self, query):
        out = np.zeros(self.size)
        for term in dict.fromkeys(lab.tokenize(query)):
            if term in self.postings:
                where, weight = self.postings[term]
                out[where] += math.log1p((self.size - len(where) + 0.5) / (len(where) + 0.5)) * weight
        return out


def top(scores: np.ndarray, limit: int) -> list[int]:
    order = np.argsort(-scores, kind="stable")[:limit]
    return order[scores[order] > 0].tolist()


def fast_rank(self, query: str, limit: int = 600) -> list[int]:
    if isinstance(self, lab.Blocks):
        score = self.index.scores(query)
        if self.page:
            if not hasattr(self, "arrays"):
                self.arrays = np.array([p[0] for p in self.pieces]), np.array([1 / (1 + p[1] / lab.OPENING_CHARS) if self.fade else 1 for p in self.pieces])
            score = score + self.weight * self.arrays[1] * self.page.scores(query)[self.arrays[0]]
        return top(score, limit)
    if not hasattr(self, "arrays"):
        self.arrays = (*np.array(self.groups).T, np.array([1 / (1 + p[1] / lab.OPENING_CHARS) for p in self.pieces]))
    group, doc, fade = self.arrays
    score = self.small.scores(query)
    if "section" not in self.off:
        score = score + lab.SECTION_WEIGHT * self.middle.scores(query)[group]
    if self.page and "page" not in self.off:
        score = score + lab.PAGE_WEIGHT * (1 if "opening" in self.off else fade) * self.page.scores(query)[doc]
    return top(score, limit)


def speed_up() -> None:
    global np  # only this fast path needs numpy
    import numpy as np
    lab.BM25, lab.ChunkLab.rank, lab.Blocks.rank = FastBM25, fast_rank, fast_rank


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


def overlap() -> None:
    """List every final page that shares at least half of its 8-word sequences with one development page, or the other way round."""
    def grams(doc: dict) -> set:
        words = lab.tokenize(doc["text"])
        return {hash(tuple(words[i:i + 8])) for i in range(len(words) - 7)}

    size, where, out = [], {}, {}
    for name in [n for n in CORPORA if n.endswith("-dev")]:
        for doc in load(name)["docs"]:
            for g in (found := grams(doc)):
                where.setdefault(g, []).append(len(size))
            size.append(len(found))
    for name in [n for n in CORPORA if n.endswith("-final")]:
        corpus, out[name] = load(name), {}
        for doc in corpus["docs"]:
            mine, shared = grams(doc), {}
            for g in mine:
                for i in where.get(g, ()):
                    shared[i] = shared.get(i, 0) + 1
            most = max((n / min(len(mine), size[i]) for i, n in shared.items()), default=0)
            if most >= 0.5:
                out[name][doc["id"]] = round(most, 2)
        asked = sum(q["doc"] in out[name] for q in corpus["questions"])
        print(f"{name}: {len(out[name])} of {len(corpus['docs'])} pages, {asked} of {len(corpus['questions'])} questions")
    OVERLAP.write_text(json.dumps(out, indent=1) + "\n")


def seen_pages(name: str) -> dict:
    return json.loads(OVERLAP.read_text()).get(name, {}) if OVERLAP.exists() else {}


def saved(part: str, everything: bool = False) -> dict:
    """The saved lines. Questions on final pages that are also development pages are not counted."""
    path, out = OUT / f"{part}.jsonl", {}
    for line in path.read_text().splitlines() if path.exists() else ():
        r = json.loads(line)
        skip = {} if everything else seen_pages(r["corpus"])
        keep = [i for i, unit in enumerate(r["units"]) if unit not in skip]
        out[r["corpus"], r["method"]] = r | {k: [r[k][i] for i in keep] for k in ("questions", "units", "cost")}
    return out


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


def chooser(rows: dict, name: str, labelled: int, repeats: int = 200) -> float:
    """Pick the best method from a few labelled questions, then score it on the rest. Gain over always using ChunkLab."""
    methods = [m for m in METHODS if (name, m) in rows]
    by: dict = {}
    for i, unit in enumerate(rows[name, "chunklab"]["units"]):
        by.setdefault(unit, []).append(i)

    def found(method: str, where: list[int]) -> float:
        return share([rows[name, method]["cost"][i] for i in where], lab.BUDGET)

    total = 0.0
    for repeat in range(repeats):
        units, sample = random.Random(repeat).sample(sorted(by), len(by)), []
        while len(sample) < labelled and len(units) > 5:
            sample += by[units.pop()]
        rest = [i for unit in units for i in by[unit]]
        pick = max(methods, key=lambda m: (found(m, sample), m == "chunklab"))
        total += found(pick, rest) - found("chunklab", rest)
    return total / repeats


def mean_share(rows: dict, names: list[str], method: str, budget: int = lab.BUDGET) -> float:
    return sum(share(rows[n, method]["cost"], budget) for n in names) / len(names)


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
    for old in RIVALS:
        for budget in BUDGETS:
            if all((n, m) in rows for n in names for m in (old, "chunklab")):
                print("chunklab - %-16s at %5d: %+.1f points, 95%% interval %+.1f to %+.1f" % (old, budget, *mean_gain(rows, names, old, "chunklab", budget)))
    for off in [m for m in METHODS if m.startswith("without")] + ["blocks + fading page"]:
        print("chunklab - %-16s at  5000: %+.1f points, 95%% interval %+.1f to %+.1f" % (off, *mean_gain(rows, names, off, "chunklab", 5000)))
    for labelled in (30, 100):
        gains = [chooser(rows, n, labelled) for n in names if (n, "chunklab") in rows]
        print(f"chooser with {labelled} labelled questions - chunklab:", *(f"{g:+.1f}" for g in gains), f"mean {sum(gains) / len(gains):+.1f}")
    rows = saved(part + "-embeddings")
    names = [n for n in names if (n, "hybrid chunklab") in rows]
    print(f"\n{part}, 100 documents per collection, {sum(len(rows[n, 'hybrid chunklab']['cost']) for n in names)} questions: mean share found")
    for method in dict.fromkeys(m for _, m in rows):
        print(f"{method:24s}" + "".join(f"{mean_share(rows, names, method, b):7.1f}" for b in BUDGETS))
    for old in ("hybrid recursive-page", "hybrid recursive-title", "dense recursive-title", "dense recursive", "bm25 chunklab"):
        for budget in BUDGETS:
            print("hybrid chunklab - %-22s at %5d: %+.1f points, 95%% interval %+.1f to %+.1f" % (old, budget, *mean_gain(rows, names, old, "hybrid chunklab", budget)))


class PageStart(lab.Blocks):
    """The laziest rival: rank whole pages and read the best ones from the top."""

    def __init__(self, docs, size):
        self.docs, self.page, self.pieces = docs, None, [(d, 0, min(size, len(doc["text"]))) for d, doc in enumerate(docs)]
        self.index = lab.BM25([doc["title"] + "\n" + doc["text"] for doc in docs])


def depth() -> None:
    speed_up()
    rows, names, parts = saved("final"), [n for n in CORPORA if n.endswith("-final")], ({}, {})
    sizes = (500, 1000, 2500, 5000)
    for name in names:
        corpus = load(name)
        corpus["questions"] = [q for q in corpus["questions"] if q["doc"] not in seen_pages(name)]
        for size in sizes:
            rows[name, f"page start {size}"] = {"cost": run(corpus, partial(PageStart, size=size))}
        assert [q["id"] for q in corpus["questions"]] == rows[name, "chunklab"]["questions"]
        deep = [min(s for s, _ in q["spans"]) >= 2000 for q in corpus["questions"]]
        for part, wanted in zip(parts, (False, True)):
            for method in (*RIVALS, "chunklab"):
                row = rows[name, method]
                part[name, method] = {k: [v for v, d in zip(row[k], deep) if d == wanted] for k in ("questions", "units", "cost")}
    for size in sizes:
        print(f"whole pages, first {size} characters of each: {mean_share(rows, names, f'page start {size}'):.1f}%")
    for label, part in zip(("answer in the first 2,000 characters", "answer deeper in the document"), parts):
        print(f"{label}: chunklab {mean_share(part, names, 'chunklab'):.1f}%")
        for old in RIVALS:
            print("  against %-16s %+.1f points, 95%% interval %+.1f to %+.1f" % (old, *mean_gain(part, names, old, "chunklab", 5000)))


def anywhere() -> None:
    """A softer count: the answer may stand in another place than the marked one, on any page."""
    speed_up()
    rows, names = {}, [n for n in CORPORA if n.endswith("-final")]
    for name in names:
        corpus = load(name)
        docs, place = corpus["docs"], {d["id"]: i for i, d in enumerate(corpus["docs"])}
        questions = [q for q in corpus["questions"] if q["doc"] not in seen_pages(name)]
        for method in (*RIVALS, "chunklab"):
            whole = METHODS[method](docs) if corpus["scope"] == "corpus" else None
            costs = {b: [] for b in BUDGETS}
            for q in questions:
                index = whole or METHODS[method]([docs[place[q["doc"]]]])
                wanted = [re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, a.split())) + r"(?!\w)", re.I) for a in q["answers"]]
                for budget in BUDGETS:
                    seen: dict = {}
                    for d, s, e in lab.read(index, q["question"], budget):
                        seen[d] = lab.merge(seen.get(d, []) + [(s, e)])
                    texts = [index.docs[d]["text"][s:e] for d, spans in seen.items() for s, e in spans]
                    costs[budget].append(0 if any(w.search(t) for w in wanted for t in texts) else None)
            for budget in BUDGETS:
                rows[name, (method, budget)] = {"questions": [q["id"] for q in questions], "units": [q["doc"] for q in questions], "cost": costs[budget]}
    for budget in BUDGETS:
        print(f"answer anywhere in {budget} characters:", *(f"{m} {mean_share(rows, names, (m, budget)):.1f}%" for m in (*RIVALS, "chunklab")))
        for old in RIVALS:
            print("  against %-16s %+.1f points, 95%% interval %+.1f to %+.1f" % (old, *mean_gain(rows, names, (old, budget), ("chunklab", budget), 5000)))


def main() -> None:
    part = sys.argv[1] if len(sys.argv) > 1 else "report"
    if part == "report":
        for name in ("dev", "final"):
            if saved(name):
                report(name)
        rows = saved("final", everything=True)
        names = [n for n in CORPORA if (n, "chunklab") in rows]
        print("\nwith the pages that are also in development:", *(f"{m} {mean_share(rows, names, m):.1f}%" for m in (*RIVALS, "chunklab")))
        for old in RIVALS:
            print("chunklab - %-16s at  5000: %+.1f points, 95%% interval %+.1f to %+.1f" % (old, *mean_gain(rows, names, old, "chunklab", 5000)))
        return
    if part == "overlap":
        return overlap()
    if part == "depth":
        return depth()
    if part == "anywhere":
        return anywhere()
    if part == "check":
        corpus = load("doc2dial-dev")
        plain = {m: run(corpus, build) for m, build in METHODS.items()}
        speed_up()
        assert all(run(corpus, build) == plain[m] for m, build in METHODS.items())
        return print("numpy and plain Python agree on every question")
    OUT.mkdir(parents=True, exist_ok=True)
    if part not in ("dev", "final"):
        raise SystemExit(__doc__)
    done = saved(part)
    tasks = [(n, m) for n in CORPORA if n.endswith("-" + part) for m in METHODS if (n, m) not in done]
    with Pool(2, speed_up) as pool, (OUT / f"{part}.jsonl").open("a") as out:
        for row in pool.imap_unordered(job, tasks):
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(row["corpus"], row["method"], round(share(row["cost"], 5000), 2), flush=True)
    report(part)


if __name__ == "__main__":
    main()
