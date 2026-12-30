#!/usr/bin/env python3
"""ChunkLab: find more answers in your documents with the same amount of text.

  python3 chunklab.py search DOCS "your question"     search a folder of .md and .txt files
  python3 chunklab.py test   DOCS questions.jsonl     compare the methods on your own questions
  python3 chunklab.py split  DOCS > passages.jsonl    write the passages for another search engine

Standard library only. No key, no model, nothing leaves your computer.
`search --embed` and `test --embed` add a local embedding model (pip install -r requirements-benchmark.txt).
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import random
import re
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

from scripts.build_benchmark import BM25_B, BM25_K1, fixed_chunks, structural_chunks, tokenize

PASSAGE, SECTION = 300, 900        # characters
SECTION_WEIGHT, PAGE_WEIGHT, OPENING_CHARS = 0.7, 1.5, 1000
RIVAL_PAGE_WEIGHT = 0.5            # best of 0.25 to 2 on the development collections
BUDGET = 5000
FENCE = re.compile(r"(?ms)^ {0,3}(```|~~~).*?(?:^ {0,3}\1[^\n]*$|\Z)")


def headings(text: str) -> list[tuple[int, tuple[str, ...]]]:
    """(position, heading path) for each Markdown heading outside code blocks."""
    code = [m.span() for m in FENCE.finditer(text)]
    starts = [s for s, _ in code]
    out, path = [], []
    for m in re.finditer(r"(?m)^(#{1,6})[ \t]+(\S.*?)[ \t#]*$", text):
        i = bisect_right(starts, m.start()) - 1
        if i >= 0 and m.start() < code[i][1]:
            continue
        level = len(m[1])
        path = [p for p in path if p[0] < level] + [(level, m[2])]
        out.append((m.start(), tuple(name for _, name in path)))
    return out


def cut(text: str, start: int, end: int, size: int):
    """Cut a long block at a sentence or line end, else at a space, else hard."""
    while end - start > size:
        window, floor = text[start:start + size], size // 2
        at = max((window.rfind(sep, floor) + len(sep) for sep in (". ", "? ", "! ", "\n") if window.rfind(sep, floor) >= 0),
                 default=0) or window.rfind(" ", floor) + 1 or size
        yield start, start + at
        start += at
    yield start, end


def pack(text: str, start: int, end: int, size: int, breaks: set[int] = frozenset()) -> list[tuple[int, int]]:
    """Pack whole paragraphs into pieces of at most `size`. A heading starts a new piece, unless the piece is still tiny."""
    out, s, e = [], None, None
    for block in re.finditer(r"\S(?:.|\n(?!\s*\n))*", text[start:end]):
        a0, b0 = start + block.start(), start + block.end()
        for a, b in cut(text, a0, b0, size):
            if s is not None and (b - s > size or a in breaks and e - s > size // 4):
                out.append((s, e))
                s = None
            s, e = a if s is None else s, b
    return out + [(s, e)] if s is not None else out


def split(text: str, title: str = "", passage: int = PASSAGE, section: int = SECTION) -> list[dict]:
    """Small passages inside larger sections. `label` is searched with the passage but never shown."""
    heads = headings(text)
    starts = [at for at, _ in heads]
    out = []
    for number, (s, e) in enumerate(pack(text, 0, len(text), section, set(starts))):
        for a, b in pack(text, s, e, passage, set(starts)):
            i = bisect_right(starts, a + (b - a) // 4) - 1
            path = heads[i][1] if i >= 0 else ()
            out.append({"start": a, "end": b, "section": number, "section_start": s, "section_end": e,
                        "label": "\n".join(x for x in (title, " ".join(path)) if x)})
    return out


class BM25:
    """Same formula and settings as the original benchmark."""

    def __init__(self, texts: list[str]):
        rows = [Counter(tokenize(t)) for t in texts]
        lengths = [sum(r.values()) for r in rows]
        mean = sum(lengths) / max(1, len(lengths)) or 1.0
        postings = defaultdict(list)
        for i, row in enumerate(rows):
            norm = BM25_K1 * (1 - BM25_B + BM25_B * lengths[i] / mean)
            for term, f in row.items():
                postings[term].append((i, f * (BM25_K1 + 1) / (f + norm)))
        self.size, self.postings = len(rows), postings

    def scores(self, query: str) -> dict[int, float]:
        out = defaultdict(float)
        for term in dict.fromkeys(tokenize(query)):
            hits = self.postings.get(term, ())
            idf = math.log1p((self.size - len(hits) + 0.5) / (len(hits) + 0.5))
            for i, weight in hits:
                out[i] += idf * weight
        return out


class ChunkLab:
    """Search passages, their sections and their pages with BM25, then add the scores."""

    def __init__(self, docs: list[dict], passage: int = PASSAGE, section: int = SECTION, off: frozenset = frozenset()):
        self.docs, self.off, self.pieces, self.groups = docs, off, [], []
        texts, sections, group = [], [], {}
        for d, doc in enumerate(docs):
            text, title = doc["text"], "" if "title" in off else doc["title"]
            for p in split(text, title, passage, section):
                if "headings" in off:
                    p["label"] = title
                key = (d, p["section"])
                if key not in group:
                    group[key] = len(sections)
                    sections.append(p["label"] + "\n" + text[p["section_start"]:p["section_end"]])
                self.pieces.append((d, p["start"], p["end"]))
                self.groups.append((group[key], d))
                texts.append(p["label"] + "\n" + text[p["start"]:p["end"]])
        self.small, self.middle = BM25(texts), BM25(sections)
        self.page = BM25([doc["title"] + "\n" + doc["text"] for doc in docs]) if len(docs) > 1 else None

    def rank(self, query: str, limit: int = 600) -> list[int]:
        small, middle = self.small.scores(query), self.middle.scores(query)
        page = self.page.scores(query) if self.page else {}
        scores = {}
        for i, (group, doc) in enumerate(self.groups):
            score = small.get(i, 0.0)
            if "section" not in self.off:
                score += SECTION_WEIGHT * middle.get(group, 0.0)
            if doc in page and "page" not in self.off:
                # The start of a page says what the page is about, so a good page lifts its opening most.
                fade = 1 if "opening" in self.off else 1 / (1 + self.pieces[i][1] / OPENING_CHARS)
                score += PAGE_WEIGHT * fade * page[doc]
            if score > 0:
                scores[i] = score
        return heapq.nsmallest(limit, scores, key=lambda i: (-scores[i], i))


class Blocks:
    """The usual way: cut every document into blocks and rank the blocks with BM25, plus the score of the whole page if asked."""

    def __init__(self, docs: list[dict], cutter, title: bool = False, page: float = 0, fade: bool = False):
        self.docs, self.weight, self.fade = docs, page, fade
        self.page = BM25([doc["title"] + "\n" + doc["text"] for doc in docs]) if page and len(docs) > 1 else None
        self.pieces = [(d, c["start"], c["end"]) for d, doc in enumerate(docs) for c in cutter(doc["text"])]
        self.index = BM25([(docs[d]["title"] + "\n" if title else "") + docs[d]["text"][s:e] for d, s, e in self.pieces])

    def rank(self, query: str, limit: int = 600) -> list[int]:
        scores, page = self.index.scores(query), self.page.scores(query) if self.page else {}
        if page:
            for i, (doc, start, _) in enumerate(self.pieces):
                if doc in page:
                    scores[i] += self.weight * page[doc] * (1 / (1 + start / OPENING_CHARS) if self.fade else 1)
        return heapq.nsmallest(limit, scores, key=lambda i: (-scores[i], i))


METHODS = {
    "fixed": ("Fixed 500 characters", lambda docs: Blocks(docs, lambda t: fixed_chunks(t, 500))),
    "fixed-25": ("Fixed 500, 25% overlap", lambda docs: Blocks(docs, lambda t: fixed_chunks(t, 500, 125))),
    "fixed-1000": ("Fixed 1,000 characters", lambda docs: Blocks(docs, lambda t: fixed_chunks(t, 1000))),
    "recursive": ("Paragraph-first 500", lambda docs: Blocks(docs, structural_chunks)),
    "recursive-title": ("Paragraph-first 500 + page title", lambda docs: Blocks(docs, structural_chunks, True)),
    "recursive-page": ("Paragraph-first 500 + title + page score", lambda docs: Blocks(docs, structural_chunks, True, RIVAL_PAGE_WEIGHT)),
    "chunklab": ("ChunkLab", ChunkLab),
}


def merge(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(e, out[-1][1]))
        else:
            out.append((s, e))
    return out


def unseen(seen: list[tuple[int, int]], start: int, end: int) -> list[tuple[int, int]]:
    out, at = [], start
    for s, e in seen:
        if e <= at or s >= end:
            continue
        if s > at:
            out.append((at, s))
        at = max(at, e)
    return out + [(at, end)] if at < end else out


def read(index, query: str, budget: int = BUDGET):
    """Walk the ranking until the budget is used. Text already shown is not shown or charged again."""
    seen, left = defaultdict(list), budget
    for i in index.rank(query):
        doc, start, end = index.pieces[i]
        for s, e in unseen(seen[doc], start, end):
            e = min(e, s + left)
            left -= e - s
            seen[doc] = merge(seen[doc] + [(s, e)])
            yield doc, s, e
            if not left:
                return


def cost(index, query: str, doc: int, spans, budget: int = BUDGET) -> int | None:
    """Characters read when the first complete answer is on the page, or None within the budget."""
    used, seen = 0, []
    for d, s, e in read(index, query, budget):
        if d == doc:
            whole = merge(seen + [(s, e)])
            ends = [min(b, e) for a, b in spans if any(x <= a and b <= y for x, y in whole)]
            if ends:
                return used + max(0, min(ends) - s)
            seen = whole
        used += e - s
    return None


def gain_interval(old: list[bool], new: list[bool], units: list, draws: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """Paired gain in points, with a 95% interval that resamples whole documents."""
    by = defaultdict(lambda: [0, 0])
    for a, b, unit in zip(old, new, units):
        by[unit][0] += b - a
        by[unit][1] += 1
    rows, rng = list(by.values()), random.Random(seed)
    stats = []
    for _ in range(draws):
        pick = rng.choices(rows, k=len(rows))
        stats.append(100 * sum(p[0] for p in pick) / sum(p[1] for p in pick))
    stats.sort()
    return 100 * sum(r[0] for r in rows) / sum(r[1] for r in rows), stats[int(draws * 0.025)], stats[int(draws * 0.975) - 1]


def printable(text: str) -> str:
    """Documents can hold terminal control codes. Show them, never send them."""
    return "".join(c if c.isprintable() or c in "\n\t" else " " if c.isspace() else ascii(c)[1:-1] for c in text)


def load_docs(folder: str) -> list[dict]:
    root = Path(folder)
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".markdown", ".txt"})
    docs = []
    for path in files:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        if text.strip():
            first = next((names[-1] for _, names in headings(text)[:1]), "")
            docs.append({"id": path.name if root.is_file() else str(path.relative_to(root)), "title": first or path.stem.replace("-", " ").replace("_", " "), "text": text})
    if not docs:
        raise SystemExit(f"No .md or .txt text found in {folder}")
    return docs


def load_questions(path: str, docs: list[dict]) -> list[dict]:
    """One JSON object per line: {"question": ..., "answer": exact text from the document, "doc": file name (optional)}."""
    out = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            question, answer = row["question"].strip(), row["answer"].strip()
        except (ValueError, KeyError, TypeError, AttributeError):
            raise SystemExit(f'{path} line {number}: expected {{"question": "...", "answer": "..."}}')
        places = [(d, m.start(), m.end()) for d, doc in enumerate(docs) if row.get("doc") in (None, doc["id"])
                  for m in re.finditer(re.escape(answer), doc["text"])] if answer else []
        if not places or len({d for d, _, _ in places}) > 1:
            why = "is in several documents, so add \"doc\"" if places else "is not in the documents word for word"
            print(f"skipped line {number}: the answer {why}", file=sys.stderr)
            continue
        out.append({"question": question, "doc": places[0][0], "spans": [(s, e) for _, s, e in places]})
    if not out:
        raise SystemExit("No usable questions.")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("search", "test", "split"))
    parser.add_argument("docs")
    parser.add_argument("query", nargs="?", help="a question for search, a .jsonl file for test")
    parser.add_argument("--chars", type=int, default=BUDGET, help="how much text to return per question (default 5000)")
    parser.add_argument("--embed", action="store_true", help="search by meaning too, with a model on this computer")
    args = parser.parse_args()
    if args.chars < 1 or args.command != "split" and not args.query:
        parser.error("search needs a question, test needs a questions file, and --chars must be positive")
    if args.embed and args.command == "split":
        parser.error("--embed works with search and test")
    docs = load_docs(args.docs)
    if args.embed:
        try:
            from scripts.embeddings import Embedder, hybrid, hybrid_rival
        except ModuleNotFoundError as missing:
            raise SystemExit(f"--embed needs {missing.name}: pip install -r requirements-benchmark.txt")
    if args.command == "split":
        for doc in docs:
            for p in split(doc["text"], doc["title"]):
                print(json.dumps({"doc": doc["id"], **p, "text": doc["text"][p["start"]:p["end"]]}))
    elif args.command == "search":
        shown = 0
        for shown, (d, s, e) in enumerate(read((hybrid if args.embed else ChunkLab)(docs), args.query, args.chars), 1):
            print(printable(f"--- {docs[d]['id']} [{s}-{e}]\n{docs[d]['text'][s:e].strip()}\n"))
        if not shown:
            print("No match.", file=sys.stderr)
            raise SystemExit(1)  # like grep
    else:
        questions = load_questions(args.query, docs)
        found, methods, ours = {}, dict(METHODS), "chunklab"
        if args.embed:
            embed, ours = Embedder(), "hybrid"
            methods["hybrid-rival"] = "Paragraph-first + title + page score, embeddings and keywords", lambda docs: hybrid_rival(docs, embed)
            methods["hybrid"] = "ChunkLab, embeddings and keywords", lambda docs: hybrid(docs, embed)
        for key, (name, build) in methods.items():
            index = build(docs)
            found[key] = [cost(index, q["question"], q["doc"], q["spans"], args.chars) is not None for q in questions]
            print(f"{name:{62 if args.embed else 41}s} {sum(found[key]):5d} of {len(questions)}  {100 * sum(found[key]) / len(questions):5.1f}%")
        best = max((k for k in methods if k not in ("chunklab", "hybrid")), key=lambda k: sum(found[k]))
        units = [q["doc"] for q in questions]
        if len(set(units)) < 10:
            units = range(len(questions))
        gain, low, high = gain_interval(found[best], found[ours], units)
        verdict = "a clear gain" if low > 0 else "a clear loss: use the other method" if high < 0 else "too close to call with these questions"
        print(f"\n{methods[ours][0]} against {methods[best][0]}: {gain:+.1f} points (95% range {low:+.1f} to {high:+.1f}), {verdict}.")


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.stderr.close()
    except OSError as error:  # a missing or unreadable file
        raise SystemExit(f"chunklab: {error}")
