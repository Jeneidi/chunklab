#!/usr/bin/env python3
"""Compare with embedding search: plain blocks, semantic splitting, late chunking and hybrids.

Needs `pip install -r requirements-benchmark.txt`. Uses nomic-embed-text-v1.5 on this computer.
Each collection is cut to 100 documents, and every method (BM25 too) searches the same 100.

  python3 scripts/embeddings.py dev | final
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chunklab as lab  # noqa: E402
from scripts.build_benchmark import chunk, percentile, sentence_ranges, structural_chunks  # noqa: E402
from scripts.corpora import CORPORA, load  # noqa: E402
from scripts.evaluate import OUT, share  # noqa: E402

MODEL, REVISION, DOCS, WINDOW = "nomic-ai/nomic-embed-text-v1.5", "e9b6763023c676ca8431644204f50c2b100d9aab", 100, 2000  # the model was trained on 2,048 tokens


class Embedder:
    def __init__(self):
        self.device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = AutoModel.from_pretrained(MODEL, revision=REVISION).to(self.device).eval()
        if self.device != "cpu":
            self.model.half()

    @torch.no_grad()
    def __call__(self, texts: list[str], prefix: str = "search_document: ") -> np.ndarray:
        order, out = sorted(range(len(texts)), key=lambda i: len(texts[i])), np.zeros((len(texts), 768), np.float32)
        for a in range(0, len(order), 64):
            batch = order[a:a + 64]
            enc = self.tokenizer([prefix + texts[i] for i in batch], padding=True, truncation=True, max_length=2048, return_tensors="pt").to(self.device)
            mask = enc["attention_mask"][..., None]
            hidden = self.model(**enc).last_hidden_state.float()
            out[batch] = ((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy()
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    @torch.no_grad()
    def late(self, text: str, spans: list[tuple[int, int]]) -> np.ndarray:
        """Late chunking: read the whole document first, then average the token vectors of each block."""
        enc = self.tokenizer("search_document: " + text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
        ids, shift = enc["input_ids"], len("search_document: ")
        hidden = np.concatenate([self.model(input_ids=(x := torch.tensor([ids[a:a + WINDOW]], device=self.device)),
                                            attention_mask=torch.ones_like(x)).last_hidden_state[0].float().cpu().numpy()
                                 for a in range(0, len(ids), WINDOW)])
        starts = np.array([s for s, _ in enc["offset_mapping"]]) - shift
        out = np.stack([hidden[min(i := int(np.searchsorted(starts, s)), len(ids) - 1):max(i + 1, int(np.searchsorted(starts, e)))].mean(0) for s, e in spans])
        return out / np.linalg.norm(out, axis=1, keepdims=True)


class Dense:
    def __init__(self, docs, pieces, vectors, embed):
        self.docs, self.pieces, self.vectors, self.embed, self.cache = docs, pieces, vectors, embed, {}

    def rank(self, query: str, limit: int = 600) -> list[int]:
        if query not in self.cache:
            self.cache[query] = self.embed([query], "search_query: ")[0]
        return [int(i) for i in np.argsort(-(self.vectors @ self.cache[query]), kind="stable")[:limit]]


class Hybrid:
    """Reciprocal rank fusion of two rankings over the same pieces."""

    def __init__(self, a, b):
        assert a.pieces == b.pieces
        self.a, self.b, self.pieces = a, b, a.pieces

    def rank(self, query: str, limit: int = 600) -> list[int]:
        scores: dict[int, float] = {}
        for index in (self.a, self.b):
            for place, i in enumerate(index.rank(query)):
                scores[i] = scores.get(i, 0) + 1 / (60 + place)
        return sorted(scores, key=lambda i: (-scores[i], i))[:limit]


def semantic(text: str, embed: Embedder, size: int = 500) -> list[dict]:
    """Break where neighbouring sentences are least alike (top 20% of distances), at most `size` characters."""
    sentences = [(a, b) for s, e in sentence_ranges(text) for a, b in lab.cut(text, s, e, size) if text[a:b].strip()]
    if len(sentences) < 2:
        return structural_chunks(text)
    vectors = embed([text[s:e] for s, e in sentences])
    distance = 1 - (vectors[:-1] * vectors[1:]).sum(1)
    limit, out, start = percentile(list(distance), 0.8), [], sentences[0][0]
    for i, (s, e) in enumerate(sentences):
        if s > start and e - start > size:
            out.append(chunk(start, s, text))
            start = s
        if i == len(sentences) - 1 or distance[i] >= limit:
            out.append(chunk(start, e, text))
            start = e
    return out


def by_meaning(docs: list[dict], ours, embed: Embedder) -> Dense:
    """ChunkLab passages, each embedded with its page title and heading path."""
    labels = [p["label"] + "\n" + doc["text"][p["start"]:p["end"]] for doc in docs for p in lab.split(doc["text"], doc["title"])]
    return Dense(docs, ours.pieces, embed(labels), embed)


def titled_blocks(docs: list[dict], blocks, embed: Embedder) -> Dense:
    """Ordinary blocks, each embedded with its page title."""
    return Dense(docs, blocks.pieces, embed([docs[d]["title"] + "\n" + docs[d]["text"][s:e] for d, s, e in blocks.pieces]), embed)


def hybrid(docs: list[dict], embed: Embedder | None = None) -> Hybrid:
    """What `chunklab.py search --embed` uses: the "hybrid chunklab" row."""
    ours = lab.ChunkLab(docs)
    return Hybrid(ours, by_meaning(docs, ours, embed or Embedder()))


def hybrid_rival(docs: list[dict], embed: Embedder) -> Hybrid:
    """The "hybrid recursive-page" row, for `chunklab.py test --embed`."""
    blocks = lab.METHODS["recursive-page"][1](docs)
    return Hybrid(blocks, titled_blocks(docs, blocks, embed))


def indexes(docs: list[dict], embed: Embedder):
    """Yield (name, index). Vectors for one method are freed before the next."""
    text = [d["text"] for d in docs]
    plain, titled, ours = (lab.METHODS[k][1](docs) for k in ("recursive", "recursive-title", "chunklab"))
    yield "bm25 recursive", plain
    yield "bm25 recursive-title", titled
    yield "bm25 chunklab", ours
    body = [text[d][s:e] for d, s, e in plain.pieces]
    yield "dense recursive", Dense(docs, plain.pieces, embed(body), embed)
    dense = titled_blocks(docs, titled, embed)
    yield "dense recursive-title", dense
    yield "hybrid recursive-title", Hybrid(titled, dense)
    yield "hybrid recursive-page", Hybrid(lab.METHODS["recursive-page"][1](docs), dense)
    cuts = [(d, c["start"], c["end"]) for d in range(len(docs)) for c in semantic(text[d], embed)]
    yield "dense semantic", Dense(docs, cuts, embed([text[d][s:e] for d, s, e in cuts]), embed)
    by: dict = {}
    for d, s, e in plain.pieces:
        by.setdefault(d, []).append((s, e))
    yield "dense late chunking", Dense(docs, plain.pieces, np.concatenate([embed.late(text[d], by[d]) for d in sorted(by)]), embed)
    dense = by_meaning(docs, ours, embed)
    yield "dense chunklab", dense
    yield "hybrid chunklab", Hybrid(ours, dense)


def main() -> None:
    part = sys.argv[1]
    path = OUT / f"{part}-embeddings.jsonl"
    done = {json.loads(line)["corpus"] for line in path.read_text().splitlines()} if path.exists() else set()
    embed = Embedder()
    for name in CORPORA:
        if not name.endswith("-" + part) or name in done:
            continue
        corpus = load(name, DOCS)
        docs, questions, rows = corpus["docs"], corpus["questions"], {}
        place = {d["id"]: i for i, d in enumerate(docs)}
        whole = corpus["scope"] == "corpus"
        for index_docs in ([docs] if whole else [[d] for d in docs]):
            here = {d["id"] for d in index_docs}
            asked = [q for q in questions if q["doc"] in here]
            for method, index in indexes(index_docs, embed) if asked else ():
                for q in asked:
                    rows.setdefault(method, {})[q["id"]] = lab.cost(index, q["question"], place[q["doc"]] if whole else 0, q["spans"])
        with path.open("a") as out:
            for method, costs in rows.items():
                row = {"corpus": name, "method": method, "questions": [q["id"] for q in questions],
                       "units": [q["doc"] for q in questions], "cost": [costs[q["id"]] for q in questions]}
                out.write(json.dumps(row) + "\n")
                print(name, len(docs), len(questions), method, *(round(share(row["cost"], b), 1) for b in (1000, 2000, 5000)), flush=True)


if __name__ == "__main__":
    main()
