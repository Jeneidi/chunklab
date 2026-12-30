import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import chunklab as lab
from scripts import evaluate, reader

ROOT = Path(__file__).resolve().parents[1]
TEXT = "# Leave\n\nEveryone gets paid leave.\n\n## Carry over\n\nUp to five days move to next year.\n\n```sh\n# not a heading\n```\n"


class SplitTest(unittest.TestCase):
    def test_pieces_cover_the_text_in_order(self):
        text = "# A\n\n" + "One sentence here. " * 90 + "\n\n## B\n\n" + "x" * 2000 + "\n\nEnd."
        pieces = lab.split(text, "Title")
        kept = "".join(text[p["start"]:p["end"]] for p in pieces)
        self.assertEqual("".join(kept.split()), "".join(text.split()))
        self.assertTrue(all(0 < p["end"] - p["start"] <= lab.PASSAGE for p in pieces))
        self.assertTrue(all(p["section_start"] <= p["start"] and p["end"] <= p["section_end"] for p in pieces))
        self.assertTrue(all(a["end"] <= b["start"] for a, b in zip(pieces, pieces[1:])))
        self.assertEqual(lab.split("  \n\n ", "Empty"), [])

    def test_headings(self):
        self.assertEqual([path for _, path in lab.headings(TEXT)], [("Leave",), ("Leave", "Carry over")])
        self.assertEqual(lab.headings("# A\n## B\n# C\n")[-1][1], ("C",))


class ReadTest(unittest.TestCase):
    class Fixed:
        def __init__(self, pieces):
            self.pieces = pieces

        def rank(self, query):
            return range(len(self.pieces))

    def test_repeated_text_is_free_and_neighbours_join(self):
        index = self.Fixed([(0, 0, 10), (0, 5, 20), (1, 0, 10), (0, 0, 20)])
        self.assertEqual(list(lab.read(index, "")), [(0, 0, 10), (0, 10, 20), (1, 0, 10)])
        self.assertEqual(lab.cost(index, "", 0, [(8, 15)]), 15)
        self.assertEqual(lab.cost(index, "", 1, [(2, 4)]), 24)
        self.assertIsNone(lab.cost(index, "", 1, [(2, 4)], 23))
        self.assertIsNone(lab.cost(index, "", 1, [(8, 11)]))

    def test_budget_cuts_the_last_piece(self):
        self.assertEqual(sum(e - s for _, s, e in lab.read(self.Fixed([(0, 0, 90), (1, 0, 90)]), "", 100)), 100)


class SearchTest(unittest.TestCase):
    def test_page_title_finds_a_passage_that_never_names_its_subject(self):
        docs = [{"title": "Kestrel", "text": "It nests on ledges in April.\n\n" + "Filler text about hunting. " * 30},
                {"title": "Heron", "text": "It nests in tall trees in March.\n\n" + "Filler text about fishing. " * 30}]
        index = lab.ChunkLab(docs)
        self.assertEqual(index.pieces[index.rank("when does the heron nest in")[0]][:2], (1, 0))
        self.assertEqual(index.rank("zzz"), [])
        blocks = lab.METHODS["recursive-page"][1](docs)
        self.assertEqual(blocks.pieces[blocks.rank("when does the heron nest in")[0]][:2], (1, 0))
        plain, scored = (lab.Blocks(docs, lab.structural_chunks, page=w) for w in (0, 1))
        self.assertEqual(plain.rank("heron"), [])  # no block says it, only the page title
        self.assertEqual({scored.pieces[i][0] for i in scored.rank("heron")}, {1})
        self.assertEqual(lab.ChunkLab(docs[:1]).rank("hunting")[0] > -1, True)

    def test_bm25_matches_the_first_benchmark(self):
        from scripts.build_benchmark import bm25_ranker
        texts = ["alpha beta beta", "beta gamma", "alpha alpha gamma delta", "omega"]
        scores = lab.BM25(texts).scores("alpha beta gamma")
        self.assertEqual(sorted(scores, key=lambda i: (-scores[i], i)), bm25_ranker(texts)("alpha beta gamma"))

    def test_interval(self):
        gain, low, high = lab.gain_interval([False] * 20, [True] * 10 + [False] * 10, list(range(20)), 2000)
        self.assertEqual(gain, 50)
        self.assertTrue(20 < low < 50 < high < 80)


class CommandTest(unittest.TestCase):
    def call(self, *args):
        return subprocess.run([sys.executable, "-B", str(ROOT / "chunklab.py"), *map(str, args)], capture_output=True, text=True)

    def test_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            docs, asks = Path(tmp) / "docs", Path(tmp) / "q.jsonl"
            docs.mkdir()
            (docs / "leave.md").write_text(TEXT)
            (docs / "travel.txt").write_text("Second class trains only.\x1b[31m\u202e")
            asks.write_text('{"question": "carry over leave?", "answer": "five days"}\n{"question": "x", "answer": "nowhere"}\n')
            self.assertIn("five days", self.call("search", docs, "carry over leave").stdout)
            shown = self.call("search", docs, "second class trains").stdout
            self.assertIn("\\x1b[31m\\u202e", shown)
            self.assertNotIn("\x1b", shown)
            nothing = self.call("search", docs, "zzzzqq")
            self.assertEqual((nothing.returncode, nothing.stdout, nothing.stderr), (1, "", "No match.\n"))
            self.assertNotEqual(self.call("split", docs, "--embed").returncode, 0)
            self.assertEqual({json.loads(line)["doc"] for line in self.call("split", docs).stdout.splitlines()}, {"leave.md", "travel.txt"})
            done = self.call("test", docs, asks)
            self.assertIn("1 of 1", done.stdout)
            self.assertIn("skipped line 2", done.stderr)
            asks.write_text('{"question": 5}\n')
            self.assertIn("line 1: expected", self.call("test", docs, asks).stderr)
            self.assertNotEqual(self.call("search", docs).returncode, 0)
            missing = self.call("test", docs, Path(tmp) / "none.jsonl")
            self.assertEqual((missing.returncode, missing.stdout, len(missing.stderr.splitlines())), (1, "", 1))
            asks.write_bytes(b"\xff\xfe\x00")
            self.assertIn("line 1: expected", self.call("test", docs, asks).stderr)


class PublishedTest(unittest.TestCase):
    def test_readme_and_site_match_the_saved_runs(self):
        rows = evaluate.saved("final")
        names = [n for n in evaluate.CORPORA if (n, "chunklab") in rows]
        self.assertEqual(len(names), 6)
        readme, site = (ROOT / "README.md").read_text(), (ROOT / "index.html").read_text()
        self.assertEqual(sum(len(rows[n, "chunklab"]["units"]) for n in names), 3734)
        self.assertFalse([u for n in names for u in rows[n, "chunklab"]["units"] if u in evaluate.seen_pages(n)])
        for method in ("recursive", "recursive-title", "recursive-page", "chunklab"):
            for value in [evaluate.mean_share(rows, names, method)] + [evaluate.share(rows[n, method]["cost"], 5000) for n in names]:
                self.assertIn(f"{value:.1f}%", readme)
                self.assertIn(f"{value:.1f}%", site)
        fading = [evaluate.mean_share(rows, names, "blocks + fading page")] + [evaluate.share(rows[n, "blocks + fading page"]["cost"], 5000) for n in names]
        self.assertIn(f"{fading[0]:.1f}%", readme)
        for value in fading:
            self.assertIn(f"<td>{value:.1f}%</td>", site)
        for old in evaluate.RIVALS:
            gain = "%+.1f points (95%% range %+.1f to %+.1f)" % evaluate.mean_gain(rows, names, old, "chunklab", 5000, 10000)
            self.assertIn(gain, readme)
        rows = evaluate.saved("final-embeddings")
        for method in {m for _, m in rows} - {"dense chunklab", "bm25 recursive"}:
            for budget in (1000, 5000):
                self.assertIn(f"{evaluate.mean_share(rows, names, method, budget):.1f}%", readme)
                self.assertIn(f"{evaluate.mean_share(rows, names, method, budget):.1f}%", site)

    def test_reading_test_matches_the_saved_replies(self):
        rows = [json.loads(line) for line in (evaluate.OUT / "final-reader.jsonl").read_text().splitlines()]
        new, readme, site = reader.result("final", rows, False), (ROOT / "README.md").read_text(), (ROOT / "index.html").read_text()
        self.assertEqual((new["declined"], new["ungraded"]), (0, 1))
        for page in (readme, site):
            self.assertIn(f"{new['questions']} ", page)
            self.assertIn("(%+.1f to %+.1f)" % new["gain"]["recursive-page"][1:], page)
            for value in new["right"].values():
                self.assertIn(f"{value:.1f}%", page)
        first = reader.result("final", rows, True)
        self.assertEqual((first["declined"], first["ungraded"]), (1, 0))
        for gain in first["gain"].values():
            self.assertIn("%+.1f points (%+.1f to %+.1f)" % gain, readme)


if __name__ == "__main__":
    unittest.main()
