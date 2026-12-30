#!/usr/bin/env python3
"""Public document and question sets, turned into one shape.

Every corpus is {"docs": [{"id", "title", "text"}], "questions": [{"id", "question",
"doc", "spans": [[start, end], ...], "answers": [...]}], "scope": "corpus" | "document"}.
A span is where a human annotator marked the answer. Any one span is enough.
Headings are written as Markdown (#). Text and spans always agree: load() checks it.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import tarfile
import urllib.request
import zipfile
from pathlib import Path

CACHE = Path(os.environ.get("CHUNKLAB_CACHE", Path(__file__).resolve().parents[1] / "data" / "cache"))
HF = "https://huggingface.co/datasets/google-research-datasets/"
FILES = {
    "squad-dev.json": "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json",
    "squad-train.json": "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json",
    "nq0.parquet": HF + "natural_questions/resolve/main/default/train-00000-of-00287.parquet",
    "nq200.parquet": HF + "natural_questions/resolve/main/default/train-00200-of-00287.parquet",
    "tydi3.parquet": HF + "tydiqa/resolve/main/primary_task/train-00003-of-00012.parquet",
    "d2d.zip": "https://doc2dial.github.io/file/doc2dial_v1.0.1.zip",
    "qasper.tgz": "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
    "qasper-test.tgz": "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz",
    "covid.json": "https://raw.githubusercontent.com/deepset-ai/COVID-QA/master/data/question-answering/COVID-QA.json",
}

SHA256 = {
    "squad-dev.json": "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9",
    "squad-train.json": "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955",
    "nq0.parquet": "54d085c361f96b3f0cf13f1192d99bb332942e747ccc629bf96240a10e4fee76",
    "nq200.parquet": "77725adb57da635cc324487bfd74f7bf5319d777d8ac1c5e3f53405d72607639",
    "tydi3.parquet": "1a0ab58b585872d023beb40b31c24a042674ccb138fb89553a7b6a58e71c99c1",
    "d2d.zip": "94499fa5259f69018d2458cb948552e7a05f424711a95a562bb9e816a515dc23",
    "qasper.tgz": "a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a",
    "qasper-test.tgz": "72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72",
    "covid.json": "291abf17f4bc2bd343838fd8ef5debb6278bbbb61b262db1f1bd58048fff76b9",
}


def fetch(name: str) -> Path:
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        print("downloading", name, flush=True)
        request = urllib.request.Request(FILES[name], headers={"User-Agent": "chunklab-benchmark"})
        part, seen = path.with_suffix(".part"), hashlib.sha256()
        with urllib.request.urlopen(request) as response, part.open("wb") as out:
            while block := response.read(1 << 20):
                seen.update(block)
                out.write(block)
        if seen.hexdigest() != SHA256[name]:
            raise SystemExit(f"{name} is not the file this benchmark was scored on")
        part.rename(path)
    return path


def half(doc_id: str) -> int:
    """0 = development, 1 = final. Fixed by the document name alone."""
    return hashlib.sha1(doc_id.encode()).digest()[0] % 2


def squad(name: str) -> dict:
    docs, questions = [], []
    for article in json.loads(fetch(name).read_text())["data"]:
        parts, offset = [], 0
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]
            for qa in paragraph["qas"]:
                spans = sorted({(offset + a["answer_start"], offset + a["answer_start"] + len(a["text"]))
                                for a in qa["answers"] if a["text"].strip()})
                questions.append({"id": qa["id"], "question": qa["question"].strip(), "doc": article["title"], "spans": spans})
            parts.append(context)
            offset += len(context) + 2
        docs.append({"id": article["title"], "title": article["title"].replace("_", " "), "text": "\n\n".join(parts)})
    return {"docs": docs, "questions": questions, "scope": "corpus"}


BLOCK = {"<P>", "</P>", "<Ul>", "<Ol>", "<Dl>", "<Table>", "</Table>", "</Ul>", "</Ol>", "</Dl>"}
LINE = {"<Tr>": "\n", "<Li>": "\n- ", "<Dd>": "\n", "<Dt>": "\n", "<Br>": "\n", "<Td>": " | ", "<Th>": " | "}


def natural_questions(name: str) -> dict:
    """Real Google queries. Whole Wikipedia pages, with headings, lists and tables."""
    import pyarrow.parquet as pq
    docs, questions = {}, []
    columns = ["id", "document.title", "document.url", "document.tokens", "question.text", "annotations"]
    for batch in pq.ParquetFile(fetch(name)).iter_batches(batch_size=32, columns=columns):
        for row in batch.to_pylist():
            notes = row["annotations"]
            answers = [(s, e) for note in notes["short_answers"] for s, e in zip(note["start_token"], note["end_token"])]
            doc_id = row["document"]["url"]
            if not answers or doc_id in docs:
                continue
            tokens, flags = row["document"]["tokens"]["token"], row["document"]["tokens"]["is_html"]
            text, size, begin, finish = [], 0, {}, {}
            for i, (token, html) in enumerate(zip(tokens, flags)):
                if html:
                    level = re.fullmatch(r"<H([1-6])>", token)
                    piece = f"\n\n{'#' * int(level[1])} " if level else "\n\n" if token in BLOCK or re.fullmatch(r"</H[1-6]>", token) \
                        else LINE.get(token, "")
                else:
                    glue = not text or text[-1][-1:] in "\n (" or re.fullmatch(r"[.,;:!?)%]|'s|n't", token)
                    piece = token if glue else " " + token
                    begin[i] = size + len(piece) - len(token)
                    finish[i] = size + len(piece)
                if piece:
                    text.append(piece)
                    size += len(piece)
            spans = sorted({(begin[s], finish[e - 1]) for s, e in answers if s in begin and e - 1 in finish})
            if not spans:
                continue
            docs[doc_id] = {"id": doc_id, "title": row["document"]["title"], "text": "".join(text)}
            questions.append({"id": str(row["id"]), "question": row["question"]["text"], "doc": doc_id, "spans": spans})
    return {"docs": list(docs.values()), "questions": questions, "scope": "corpus"}


def doc2dial(part: int) -> dict:
    """Government web pages (benefits, licences, veterans, student aid) and what people asked."""
    docs, maps, questions = [], {}, []
    with zipfile.ZipFile(fetch("d2d.zip")) as archive:
        pages = json.loads(archive.read("doc2dial_doc.json"))["doc_data"]
        talks = [json.loads(archive.read(f"doc2dial_dial_{s}.json"))["dial_data"] for s in ("train", "validation")]
    for domain in pages.values():
        for doc_id, page in domain.items():
            if half(doc_id) != part:
                continue
            old, out, last, shift, starts = page["doc_text"], [], 0, 0, {}
            for sp in sorted(page["spans"].values(), key=lambda s: s["start_sp"]):
                if re.fullmatch(r"h[1-6]", sp["tag"]) and sp["id_sec"].startswith("t_") and sp["start_sp"] >= last:
                    at = sp["start_sp"] + len(old[sp["start_sp"]:sp["end_sp"]]) - len(old[sp["start_sp"]:sp["end_sp"]].lstrip())
                    mark = "#" * int(sp["tag"][1]) + " "
                    out += [old[last:at], mark]
                    last, shift = at, shift + len(mark)
                starts[sp["id_sp"]] = (sp["start_sp"] + shift, sp["end_sp"] + shift)
            text = "".join(out) + old[last:]
            docs.append({"id": doc_id, "title": page["title"].split("#")[0].strip(), "text": text})
            maps[doc_id] = (text, starts)
    for split in talks:
        for domain in split.values():
            for doc_id, dialogs in domain.items():
                if doc_id not in maps:
                    continue
                text, starts = maps[doc_id]
                for dialog in dialogs:
                    ask, reply = dialog["turns"][:2]
                    # Only openings that the page answers straight away: later turns need the chat history.
                    if ask["role"] != "user" or reply["da"] != "respond_solution":
                        continue
                    found = [starts[r["sp_id"]] for r in reply["references"] if r["sp_id"] in starts]
                    if not found:
                        continue
                    s, e = min(f[0] for f in found), max(f[1] for f in found)
                    s += len(text[s:e]) - len(text[s:e].lstrip())
                    e = s + len(text[s:e].rstrip())
                    if 0 < e - s <= 1000:
                        questions.append({"id": dialog["dial_id"], "question": ask["utterance"], "doc": doc_id, "spans": [(s, e)]})
    return {"docs": docs, "questions": questions, "scope": "corpus"}


def qasper(name: str, members: tuple[str, ...]) -> dict:
    """NLP papers. The questions say "the model" or "they", so each one searches its own paper."""
    docs, questions = [], []
    with tarfile.open(fetch(name)) as archive:
        for member in members:
            for paper_id, paper in json.load(archive.extractfile(member)).items():
                parts, offset, where = [], 0, {}
                blocks = ["# " + paper["title"], paper["abstract"]]
                for section in paper["full_text"]:
                    if section["section_name"]:
                        path = section["section_name"].split(" ::: ")
                        blocks.append("#" * min(6, len(path) + 1) + " " + path[-1])
                    blocks += section["paragraphs"]
                for block in blocks:
                    if not block.strip():
                        continue
                    where.setdefault(block, offset)
                    parts.append(block)
                    offset += len(block) + 2
                docs.append({"id": paper_id, "title": paper["title"], "text": "\n\n".join(parts)})
                for qa in paper["qas"]:
                    spans = set()
                    for note in qa["answers"]:
                        for want in note["answer"]["extractive_spans"]:
                            for evidence in note["answer"]["evidence"]:
                                at = evidence.find(want) if want.strip() else -1
                                if at >= 0 and evidence in where:
                                    spans.add((where[evidence] + at, where[evidence] + at + len(want)))
                    if spans:
                        questions.append({"id": qa["question_id"], "question": qa["question"], "doc": paper_id, "spans": sorted(spans)})
    return {"docs": docs, "questions": questions, "scope": "document"}


def covid_qa() -> dict:
    """Research papers on coronaviruses, with questions and answers by biomedical experts."""
    docs, questions = {}, []
    for item in json.loads(fetch("covid.json").read_text())["data"]:
        for paragraph in item["paragraphs"]:
            text = paragraph["context"]
            doc_id = hashlib.sha1(text.encode()).hexdigest()[:12]
            title = next(line for line in text.splitlines() if line.strip()).strip()
            docs[doc_id] = {"id": doc_id, "title": title[:200], "text": text}
            for qa in paragraph["qas"]:
                spans = [(a["answer_start"], a["answer_start"] + len(a["text"])) for a in qa["answers"] if a["text"].strip()]
                if spans:
                    questions.append({"id": str(qa["id"]), "question": qa["question"], "doc": doc_id, "spans": spans})
    return {"docs": list(docs.values()), "questions": questions, "scope": "corpus"}


def tydi_english(name: str) -> dict:
    """English part of TyDi QA: people wrote what they wanted to know before seeing any answer."""
    import pyarrow.parquet as pq
    docs, questions = {}, []
    columns = ["document_title", "document_url", "document_plaintext", "question_text", "language", "annotations"]
    for batch in pq.ParquetFile(fetch(name)).iter_batches(batch_size=64, columns=columns):
        for i, row in enumerate(batch.to_pylist()):
            if row["language"] != "english":
                continue
            raw, notes = row["document_plaintext"].encode(), row["annotations"]
            spans = set()
            for s, e in zip(notes["minimal_answers_start_byte"], notes["minimal_answers_end_byte"]):
                if 0 <= s < e:
                    left = len(raw[:s].decode(errors="ignore"))
                    spans.add((left, left + len(raw[s:e].decode(errors="ignore"))))
            doc_id = row["document_url"]
            if spans and doc_id not in docs:
                docs[doc_id] = {"id": doc_id, "title": row["document_title"], "text": row["document_plaintext"]}
                questions.append({"id": hashlib.sha1((doc_id + row["question_text"]).encode()).hexdigest()[:12],
                                  "question": row["question_text"], "doc": doc_id, "spans": sorted(spans)})
    return {"docs": list(docs.values()), "questions": questions, "scope": "corpus"}


# name: (loader, licence). The -final sets were not scored before PLAN.md was committed.
CORPORA = {
    "squad-dev": lambda: squad("squad-dev.json"),
    "nq-dev": lambda: natural_questions("nq0.parquet"),
    "doc2dial-dev": lambda: doc2dial(0),
    "qasper-dev": lambda: qasper("qasper.tgz", ("qasper-dev-v0.3.json",)),
    "squad-final": lambda: squad("squad-train.json"),
    "nq-final": lambda: natural_questions("nq200.parquet"),
    "doc2dial-final": lambda: doc2dial(1),
    "qasper-final": lambda: qasper("qasper-test.tgz", ("qasper-test-v0.3.json",)),
    "covidqa-final": covid_qa,
    "tydi-final": lambda: tydi_english("tydi3.parquet"),
}
MAX_QUESTIONS, MAX_DOCS = 800, 400


def load(name: str, max_docs: int = MAX_DOCS) -> dict:
    """Load one corpus, cap it with a fixed seed, and check that every span is real text."""
    corpus = CORPORA[name]()
    rng = random.Random(name)
    docs = sorted(corpus["docs"], key=lambda d: d["id"])
    rng.shuffle(docs)
    corpus["docs"] = docs[:max_docs]
    texts = {d["id"]: d["text"] for d in corpus["docs"]}
    questions = sorted((q for q in corpus["questions"] if q["doc"] in texts), key=lambda q: q["id"])
    rng.shuffle(questions)
    corpus["questions"] = questions[:MAX_QUESTIONS]
    for q in corpus["questions"]:
        q["answers"] = [texts[q["doc"]][s:e] for s, e in q["spans"]]
        assert all(a.strip() for a in q["answers"]), (name, q["id"])
    return {"name": name, **corpus}
