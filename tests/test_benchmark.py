import json
import statistics
import unittest

from scripts import build_benchmark as bench


class BenchmarkTest(unittest.TestCase):
    def test_source_span(self):
        paragraphs = [{"context": "Paris", "qas": []}, {
            "context": "In Paris", "qas": [{"id": "q", "question": "Where?",
                "answers": [{"text": "Paris", "answer_start": 3}]}]}]
        _, questions = bench.sample_corpus({"data": [{"title": "A", "paragraphs": paragraphs}]})
        q = questions[0]
        self.assertEqual(q["spans"], [(10, 15)])
        self.assertFalse(bench.contains_answer(q, "B", 10, 15))
        self.assertFalse(bench.contains_answer(q, "A", 0, 5))
        self.assertFalse(bench.contains_answer(q, "A", 11, 15))
        self.assertTrue(bench.contains_answer(q, "A", 10, 15))
        rank = bench.bm25_ranker(["Madrid", "Paris"])
        self.assertEqual(rank("Paris"), [1])
        self.assertEqual(rank("Where?"), [])
        docs = [{"title": "B", "text": "Where? Paris"}, {"title": "A", "text": "Paris\n\nIn Paris"}]
        metrics = bench.score_strategy(bench.STRATEGIES[0], docs, questions, len, True)[0]["metrics"]
        self.assertEqual(metrics["recall_at_10"], 0)
        paragraphs[1]["qas"][0]["answers"][0]["answer_start"] = 0
        with self.assertRaises(ValueError):
            bench.sample_corpus({"data": [{"title": "A", "paragraphs": paragraphs}]})

    def test_budget(self):
        docs = [{"title": "A", "text": "word " * 1200}]
        questions = [{"id": "q", "question": "word", "answers": ["word"],
                      "document_title": "A", "spans": [(5000, 5004)]}]
        result = bench.score_strategy(bench.STRATEGIES[-1], docs, questions, len, True)[0]
        self.assertEqual(result["metrics"]["recall_at_10"], 1)
        self.assertEqual(result["metrics"]["recall_at_budget"], 0)
        # Six 900-character chunks: the answer straddles the budget inside the sixth.
        docs = [{"title": str(i), "text": "word " * 180} for i in range(6)]
        questions[0].update(document_title="5", spans=[(495, 504)])
        result = bench.score_strategy(bench.STRATEGIES[-1], docs, questions, len, True)[0]
        self.assertEqual(result["metrics"]["recall_at_budget"], 0)

    def test_boundaries(self):
        text = "U.S. sales grew 3.5 percent. End!"
        for strategy in bench.STRATEGIES:
            if strategy["id"] in ("fixed-10", "fixed-25"):
                continue
            chunks = bench.build_chunks(strategy["id"], {"text": text})
            self.assertEqual("".join(c["index_text"] for c in chunks), text)
        self.assertEqual(bench.structural_chunks("abcde\n\nx y z", 10)[0]["end"], 7)

    def test_threshold(self):
        rows = [{"relevances": [1, 0, 0], "total_relevant": 1, "context_tokens": [1, 2, 3]}] * 9
        miss = {"relevances": [0, 0, 0], "total_relevant": 1, "context_tokens": [1, 2, 3]}
        self.assertIsNone(bench.aggregate_metrics(rows + [miss])["context_tokens_to_90"])
        miss["relevances"][2] = 1
        self.assertEqual(bench.aggregate_metrics(rows + [miss])["context_tokens_to_90"], 6)

    def test_published_scores(self):
        raw = json.loads((bench.DATA / "rankings.json").read_text())
        results = json.loads((bench.DATA / "results.json").read_text())
        meta = json.loads((bench.DATA / "meta.json").read_text())
        readme = (bench.ROOT / "README.md").read_text()
        self.assertEqual(meta["parameters"]["context_budget_chars"], bench.CHAR_BUDGET)
        self.assertEqual(len(set(raw["documents"])), 40)
        self.assertEqual(len({q["id"] for q in raw["questions"]}), 800)
        self.assertEqual(len(raw["questions"]), 800)
        self.assertEqual({s["id"] for s in bench.STRATEGIES}, set(raw["strategies"]))
        self.assertEqual(len(results["strategies"]), 8)
        for key in ("question_count", "article_count", "seed", "retriever"):
            self.assertEqual(results[key], meta[key])
        for strategy in results["strategies"]:
            data = raw["strategies"][strategy["id"]]
            chunks = data["chunks"]
            m = strategy["metrics"]
            counts = [c[3] for c in chunks]
            self.assertEqual(m["chunks_per_document"], len(chunks) / 40)
            self.assertEqual(m["mean_chunk_tokens"], statistics.fmean(counts))
            self.assertEqual(m["median_chunk_tokens"], statistics.median(counts))
            by_doc = [set() for _ in raw["documents"]]
            for doc, start, end, tokens in chunks:
                by_doc[doc].add((doc, start, end))
            hits, rows = 0, []
            for q, order in zip(raw["questions"], data["orders"], strict=True):
                doc = raw["documents"].index(q["document_title"])
                gold = {c for c in by_doc[doc] if any(c[1] <= a < b <= c[2] for a, b in q["spans"])}
                ranked = [tuple(chunks[i][:3]) for i in order]
                self.assertEqual(len(set(ranked)), len(ranked))
                self.assertGreaterEqual(len(order), 10)
                used = 0
                found = False
                for c in ranked:
                    if c in gold and any(c[1] <= a < b <= c[2] and used + b - c[1] <= 5000
                                         for a, b in q["spans"]):
                        found = True
                    used += c[2] - c[1]
                self.assertGreaterEqual(used, 5000)
                hits += found
                rows.append({"relevances": [int(c in gold) for c in ranked[:10]],
                             "context_tokens": [counts[i] for i in order[:10]], "total_relevant": len(gold)})
            self.assertEqual(m["recall_at_budget"], hits / 800)
            for key, value in bench.aggregate_metrics(rows).items():
                self.assertAlmostEqual(m[key], value)
            self.assertEqual(m["mean_tokens_at_10"], statistics.fmean(sum(r["context_tokens"]) for r in rows))
            cost = m["context_tokens_to_90"]
            cells = [strategy["name"], hits, *[m[f"recall_at_{k}"] for k in bench.KS],
                     round(m["mrr_at_10"], 4), round(m["ndcg_at_10"], 4),
                     round(m["mean_tokens_at_10"]), round(cost) if cost else "n/a"]
            self.assertIn("| " + " | ".join(map(str, cells)) + " |", readme)
        best, second = sorted(results["strategies"], key=lambda s: s["metrics"]["recall_at_budget"], reverse=True)[:2]
        self.assertEqual(results["winner"], best["id"])
        summary = results["summary"]
        scores = {s["id"]: s["metrics"]["recall_at_10"] for s in results["strategies"]}
        for label, select in (("best", max), ("worst", min)):
            field = label + "_recall_at_10"
            self.assertEqual(summary[field], select(scores.values()))
            self.assertEqual(summary[field], scores[summary[field + "_strategy"]])
        spread = (max(scores.values()) - min(scores.values())) * 100
        self.assertAlmostEqual(summary["recall_at_10_spread_percentage_points"], spread)
        for s in (best, second):
            self.assertIn(str(round(800 * s["metrics"]["recall_at_budget"])), readme.splitlines()[3])
