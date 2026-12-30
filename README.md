# ChunkLab

Search a folder of documents and get more of the answers in the same amount of text. One command, standard library only, no key and no model.

**On 3,734 questions from six public collections, ChunkLab put the marked answer inside the first 5,000 characters 81.1% of the time.** The strongest simple keyword rival we tested (paragraph-first blocks with the page title and a page score) reached 73.1%. The same blocks with ChunkLab's own page score, which fades with distance from the top, reach 78.4%: that score brings most of the gain. The winner of this project's first version reached 69.3%. So the gain is on answers near the top of a page. For deeper answers ChunkLab and the rival are level. When a model then answers from the 5,000 characters, the gain in right answers is small and [not clear](#do-better-passages-give-better-answers).

Plain embedding search needs a model. It is 2.3 points ahead of ChunkLab alone, not a clear lead. [Both together](#with-embeddings) do best, at 90.6%.

```bash
python3 chunklab.py search my-docs "how many holidays carry over?"
python3 chunklab.py test   my-docs questions.jsonl      # is it better on YOUR documents?
python3 chunklab.py test   my-docs questions.jsonl --embed   # the same with a local model
python3 chunklab.py split  my-docs > passages.jsonl     # use the passages in another search engine
```

`my-docs` holds `.md` and `.txt` files. `questions.jsonl` has one `{"question": "...", "answer": "exact words from the document"}` per line. `test` compares seven methods on your files and says when the result is too close to call.

## Results

Share of questions whose full marked answer is in the first 5,000 characters returned. Every method uses the same BM25 formula, the same questions and the same reading rule. The method was fixed and [the plan](PLAN.md) committed before these collections were scored. The rival is paragraph-first blocks, searched with the page title, plus 0.5 x the BM25 score of the whole page. The gain column has a 95% range that resamples whole documents.

| Collection | Pages searched / questions | Fixed 500 | Paragraph-first | Paragraph-first + title | Rival: + title + page score | ChunkLab | Gain over the rival |
|---|---:|---:|---:|---:|---:|---:|---:|
| SQuAD: Wikipedia articles | 400 / 798 | 79.6% | 82.5% | 84.3% | 87.1% | **88.0%** | +0.9 (-0.9 to +2.6) |
| Natural Questions: Google searches, Wikipedia pages | 379 / 370 | 45.7% | 53.2% | 60.3% | 61.1% | **79.2%** | +18.1 (+13.8 to +22.7) |
| Doc2Dial: US government web pages | 247 / 646 | 64.6% | 70.0% | 72.3% | 73.2% | **82.4%** | +9.1 (+5.2 to +13.2) |
| Qasper: language research papers | 400 / 800 | 62.6% | 67.6% | 66.9% | 66.9% | **71.0%** | +4.1 (+1.5 to +6.8) |
| COVID-QA: coronavirus papers, new source | 147 / 800 | 63.4% | 74.6% | 75.4% | **77.0%** | 76.6% | -0.4 (-2.9 to +2.2) |
| TyDi QA: Wikipedia pages, new source | 320 / 320 | 65.9% | 68.1% | 70.6% | 73.1% | **89.4%** | +16.2 (+11.6 to +20.9) |
| **Mean of the six** | 1,893 / 3,734 | 63.6% | 69.3% | 71.6% | 73.1% | **81.1%** | **+8.0 (+6.5 to +9.4)** |

- Against the rival with title and page score: +8.0 points (95% range +6.5 to +9.4).
- Against the rival's blocks with ChunkLab's fading page score (78.4%): +2.6 points (95% range +1.7 to +3.6). This is what the small passages and sections add.
- Against paragraph-first + title: +9.5 points (95% range +8.0 to +10.9).
- Against paragraph-first, the old winner: +11.7 points (95% range +10.2 to +13.3).
- With only 1,000 characters: ChunkLab 57.6%, the rival 47.2%, paragraph-first 44.6%.

**Where the gain comes from.** When the answer starts in the first 2,000 characters of a page, ChunkLab leads the rival by 14.9 points (11.7 to 18.1). Deeper in the document the two are level: 0.0 points (-2.4 to +2.3). On SQuAD and COVID-QA there is no clear gain either. Just reading the best pages from the top is not enough: that finds 42.5%. We added this breakdown after seeing the final results.

**Repeated pages.** Of the 1,893 final pages, 59 share at least half of their text with a page used to build the method. We found this after the first scoring. Their 165 questions are not counted above. With them the numbers are 80.4% for ChunkLab and 72.6% for the rival, a gain of 7.8 points (6.4 to 9.2). `evaluate.py overlap` finds these pages.

### With embeddings

If you can run a small model, use both. `search --embed` joins ChunkLab with [nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) on your computer. Tested on the same six sources, 100 documents each, 2,367 questions:

| Method | 1,000 characters | 5,000 characters |
|---|---:|---:|
| Late chunking | 42.2% | 69.4% |
| Paragraph-first + title, BM25 | 48.9% | 74.5% |
| Semantic splitting | 61.0% | 82.3% |
| ChunkLab, BM25 only | 59.2% | 83.6% |
| Paragraph-first, embeddings | 63.4% | 84.8% |
| Paragraph-first + title, embeddings and BM25 | 58.9% | 85.6% |
| Paragraph-first + title, embeddings | 60.9% | 85.9% |
| Paragraph-first + title + page score, embeddings and BM25 | 59.0% | 86.0% |
| **ChunkLab, embeddings and BM25** (`--embed`) | **68.8%** | **90.6%** |

The last row beats the row above it by 4.6 points (2.7 to 6.6). Plain embedding search with titles leads ChunkLab without a model by 2.3 points at 5,000 characters, which is not clear (-0.1 to +4.8). Late chunking averages word vectors after the model reads up to 2,000 tokens at once. It did badly on long pages with this model.

### Do better passages give better answers?

Not clearly, at this length. Claude Haiku 5.5 answered 772 questions from the 5,000 characters of each method, at most 150 per collection and one per page. It got 76.4% right with ChunkLab and 75.0% with the rival: +1.5 points (-0.6 to +3.5).

The gain here is smaller than in the search test because an answer often stands in more than one place. Counted anywhere in the returned text, ChunkLab returns the answer's words 84.0% of the time and the rival 78.2% (+5.8, 4.5 to 7.1).

An earlier set of 299 questions compared the simpler blocks. ChunkLab got 70.8% right. Against paragraph-first that is +6.3 points (+1.9 to +10.9), a clear gain. Against paragraph-first + title it is +2.2 points (-2.3 to +6.6), not clear.

The same model graded every reply five times, in different random orders and without seeing the method. We average the five marks. The ranges include the grading noise. An older version of this page claimed a clear lead over paragraph-first + title. That came from a single grading and was wrong. Each set leaves out one question. In the first set the model declined to answer it. In the new set two of the five gradings gave no usable mark for the rival's reply.

## How it works

1. **Small passages inside sections.** Whole paragraphs are packed into passages of up to 300 characters, inside sections of up to 900. A heading starts a new piece.
2. **Each passage knows where it came from.** The page title and heading path are searched with it. They are not returned as text.
3. **Three scores are added.** Passage + 0.7 x section + 1.5 x page. The page score fades with distance from the top, because the start of a page says what the page is about.
4. **Nothing is read twice.** Text already returned is not returned or counted again.

What each part adds, measured by taking it out of the full method:

| Removed | Points lost (95% range) |
|---|---:|
| Page score | 7.3 (6.1 to 8.5) |
| Only the fade with distance | 6.2 (4.9 to 7.4) |
| Section score | 3.2 (2.3 to 4.0) |
| Page title | 1.7 (1.2 to 2.3) |
| Headings | 1.0 (0.5 to 1.5) |
| Small passages and sections (500-character blocks with the title and the fading page score instead) | 2.6 (1.7 to 3.6) |

The page score that fades with distance is the main source of the gain.

**What did not work.** Picking the best method per collection from labelled questions was worse than always using ChunkLab: 1.3 points worse with 30 questions, 0.5 worse with 100.

## Limits

- English text only. The keyword search does not match word forms ("holiday" and "holidays"). Adding that is the next thing to try, chosen on the development collections and scored on new final ones, because these final questions are now used.
- An answer counts only where an annotator marked it. Other correct passages get no credit, except in the "anywhere" count above.
- SQuAD, Natural Questions, Doc2Dial and Qasper were also sources for building the method. Questions about pages that appear in both parts are not counted. No choice used COVID-QA or TyDi QA.
- Qasper questions search one paper at a time. The others search the whole collection, at most 400 documents.
- In a folder with one document there is no page score, so expect a smaller gain.

## Reproduce

The checks need Python 3.10+ and Node.js 20+, no packages and no downloads.

```bash
python3 -B -m unittest discover -s tests
python3 scripts/evaluate.py report          # the search tables above, from the saved results
python3 scripts/reader.py report            # the reading test, from the saved replies and marks
node app.js --selftest && node --test tests/live.test.js
```

To score everything again (about 700 MB of public data, checked by SHA-256):

```bash
pip install -r requirements-benchmark.txt
python3 scripts/evaluate.py final           # keeps finished lines in data/runs/final.jsonl
python3 scripts/evaluate.py overlap         # final pages that are also development pages
python3 scripts/evaluate.py depth           # near the top or deeper in the page
python3 scripts/evaluate.py anywhere        # count the answer in any place, not only the marked one
python3 scripts/embeddings.py final
python3 scripts/reader.py final 150         # needs the claude command, about $8 at list price
```

Delete a file in `data/runs/` first to run it from zero.

## The first benchmark

Version one compared eight ways to split the same 40 Wikipedia articles, with 800 questions. Paragraph-first (Recursive) found 733 answers in 5,000 characters. Fixed 500 with 25% overlap came second with 720. The [site](https://chunklab.mjeneidi.com) lets you explore these results. This version counts repeated text again and needs the answer inside one piece, so its numbers are lower than the ones above.

| Strategy | Hits in 5,000 chars | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | Est. tokens at 10 | Est. tokens to >90% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed 500 | 688 | 0.62 | 0.77125 | 0.81 | 0.86 | 0.7048 | 0.7354 | 1249 | n/a |
| Fixed 500 + 10% | 711 | 0.62875 | 0.7925 | 0.84625 | 0.88875 | 0.7193 | 0.7441 | 1250 | n/a |
| Fixed 500 + 25% | 720 | 0.66625 | 0.8175 | 0.85 | 0.9 | 0.749 | 0.7533 | 1250 | n/a |
| Recursive | 733 | 0.68 | 0.8175 | 0.85875 | 0.905 | 0.7581 | 0.7858 | 1018 | 1018 |
| Sentence window | 705 | 0.7 | 0.8225 | 0.865 | 0.90375 | 0.7696 | 0.352 | 1881 | 1881 |
| Parent document | 665 | 0.64375 | 0.79625 | 0.83125 | 0.885 | 0.7258 | 0.7615 | 2496 | n/a |
| Semantic (TF-IDF proxy) | 689 | 0.61 | 0.74625 | 0.8 | 0.84125 | 0.6891 | 0.7167 | 894 | n/a |
| Fixed 1000 | 694 | 0.69 | 0.82875 | 0.8675 | 0.91 | 0.7685 | 0.7999 | 2495 | 2495 |

Rebuild it with `python3 scripts/build_benchmark.py`. R@k is the share of questions answered by the first k pieces. Token counts are estimates (UTF-8 bytes / 4). "n/a" means the method never passed 90% in 1, 3, 5 or 10 pieces. The optional live test on the site sends your text to OpenAI with your own key.

## Data and licences

Code is MIT. [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/) CC BY-SA 4.0. [Natural Questions](https://huggingface.co/datasets/google-research-datasets/natural_questions) CC BY-SA 3.0. [Doc2Dial](https://doc2dial.github.io/) CC BY 3.0. [Qasper](https://huggingface.co/datasets/allenai/qasper) CC BY 4.0. [COVID-QA](https://github.com/deepset-ai/COVID-QA) Apache 2.0. [TyDi QA](https://github.com/google-research-datasets/tydiqa) Apache 2.0. The repo stores question numbers, scores, and short questions and answers from the reading test, not the documents. Those questions and answers keep the licence of their source.
