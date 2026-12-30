# ChunkLab

Search a folder of documents and get more of the answers in the same amount of text. One command, standard library only, no key and no model.

**On 3,899 questions from six public collections, ChunkLab put the marked answer inside the first 5,000 characters 80.4% of the time.** The best simple keyword rival, paragraph-first blocks with the page title added, reached 71.1%. The winner of this project's first version reached 68.9%. Plain embedding search needs a model and is about level with ChunkLab. [Both together](#with-embeddings) do best, at 90.2%.

```bash
python3 chunklab.py search my-docs "how many holidays carry over?"
python3 chunklab.py test   my-docs questions.jsonl      # is it better on YOUR documents?
python3 chunklab.py split  my-docs > passages.jsonl     # use the passages in another search engine
```

`my-docs` holds `.md` and `.txt` files. `questions.jsonl` has one `{"question": "...", "answer": "exact words from the document"}` per line. `test` compares six methods on your files and says when the result is too close to call.

## Results

Share of questions whose full marked answer is in the first 5,000 characters returned. Every method uses the same BM25 formula, the same questions and the same reading rule. The method was fixed and [the plan](PLAN.md) committed before these collections were scored. The gain column has a 95% range that resamples whole documents.

| Collection | Documents / questions | Fixed 500 | Paragraph-first | Paragraph-first + title | ChunkLab | Gain over paragraph-first + title |
|---|---:|---:|---:|---:|---:|---:|
| SQuAD: Wikipedia articles | 400 / 800 | 79.6% | 82.5% | 84.4% | **88.0%** | +3.6 (+1.6 to +5.7) |
| Natural Questions: Google searches, Wikipedia pages | 379 / 379 | 45.4% | 52.8% | 59.9% | **78.9%** | +19.0 (+14.8 to +23.5) |
| Doc2Dial: US government web pages | 247 / 800 | 63.8% | 67.5% | 69.8% | **78.8%** | +9.0 (+5.4 to +12.7) |
| Qasper: language research papers | 400 / 800 | 62.6% | 67.6% | 66.9% | **71.0%** | +4.1 (+1.5 to +6.8) |
| COVID-QA: coronavirus papers, new source | 147 / 800 | 63.4% | 74.6% | 75.4% | **76.6%** | +1.2 (-1.1 to +3.8) |
| TyDi QA: Wikipedia pages, new source | 320 / 320 | 65.9% | 68.1% | 70.6% | **89.4%** | +18.8 (+14.1 to +23.8) |
| **Mean of the six** | 1,893 / 3,899 | 63.4% | 68.9% | 71.1% | **80.4%** | **+9.3 (+7.9 to +10.7)** |

- Against paragraph-first + title: +9.3 points (95% range +7.9 to +10.7).
- Against paragraph-first, the old winner: +11.6 points (95% range +10.1 to +13.1).
- With only 1,000 characters: ChunkLab 57.1%, paragraph-first + title 46.1%, paragraph-first 44.0%.

**Where the gain comes from.** Most of it is on answers near the top of a page. When the answer starts in the first 2,000 characters, ChunkLab leads paragraph-first + title by 17.0 points (13.7 to 20.3). For answers deeper in the document the lead is 1.4 points, and the range (-0.9 to +3.6) includes zero. Just reading the best pages from the top is not enough: that finds 42.0%. On COVID-QA the gain is not clear either. We added this breakdown after seeing the final results.

### With embeddings

If you can run a small model, use both. `search --embed` joins ChunkLab with [nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) on your computer. Tested on the same six sources, 100 documents each, 2,507 questions:

| Method | 1,000 characters | 5,000 characters |
|---|---:|---:|
| Late chunking | 41.7% | 69.4% |
| Paragraph-first + title, BM25 | 48.5% | 74.4% |
| Semantic splitting | 60.3% | 81.9% |
| ChunkLab, BM25 only | 58.6% | 83.3% |
| Paragraph-first, embeddings | 63.0% | 84.2% |
| Paragraph-first + title, embeddings | 60.4% | 85.4% |
| Paragraph-first + title, embeddings and BM25 | 58.9% | 85.6% |
| **ChunkLab, embeddings and BM25** (`--embed`) | **68.7%** | **90.2%** |

The last row beats the row above it by 4.6 points (2.8 to 6.6). Plain embedding search and ChunkLab without a model are about level at 5,000 characters, and plain embeddings are better at 1,000. Late chunking averages word vectors after the model reads up to 2,000 tokens at once. It did badly on long pages with this model.

### Do better passages give better answers?

Claude Haiku 5.5 answered 299 questions from the 5,000 characters of each method. A second pass graded the replies without seeing the method. ChunkLab 73.2% correct, paragraph-first + title 66.9%, paragraph-first 64.6%. The lead over paragraph-first + title is 6.3 points (1.6 to 11.3). One more question is left out because the model declined to answer it.

## How it works

1. **Small passages inside sections.** Whole paragraphs are packed into passages of up to 300 characters, inside sections of up to 900. A heading starts a new piece.
2. **Each passage knows where it came from.** The page title and heading path are searched with it. They are not returned as text.
3. **Three scores are added.** Passage + 0.7 x section + 1.5 x page. The page score fades with distance from the top, because the start of a page says what the page is about.
4. **Nothing is read twice.** Text already returned is not returned or counted again.

What each part adds, measured by taking it out of the full method:

| Removed | Points lost (95% range) |
|---|---:|
| Page score | 7.3 (6.1 to 8.5) |
| Only the fade with distance | 6.1 (5.0 to 7.4) |
| Section score | 3.0 (2.2 to 3.9) |
| Page title | 1.7 (1.2 to 2.3) |
| Headings | 0.8 (0.3 to 1.3) |

**What did not work.** Picking the best method per collection from labelled questions was worse than always using ChunkLab: 1.3 points worse with 30 questions, 0.4 worse with 100.

## Limits

- English text only. The keyword search does not match word forms ("holiday" and "holidays").
- An answer counts only where an annotator marked it. Other correct passages get no credit.
- SQuAD, Natural Questions, Doc2Dial and Qasper were also used to build the method, with different documents. No choice used COVID-QA or TyDi QA.
- Qasper questions search one paper at a time. The others search the whole collection, at most 400 documents.
- In a folder with one document there is no page score, so expect a smaller gain.

## Reproduce

The checks need Python 3.10+ and Node.js 20+, no packages and no downloads.

```bash
python3 -B -m unittest discover -s tests
python3 scripts/evaluate.py report          # every table above, from the saved results
node app.js --selftest && node --test tests/live.test.js
```

To score everything again (about 700 MB of public data, checked by SHA-256):

```bash
pip install -r requirements-benchmark.txt
python3 scripts/evaluate.py final           # keeps finished lines in data/runs/final.jsonl
python3 scripts/evaluate.py depth           # near the top or deeper in the page
python3 scripts/embeddings.py final
python3 scripts/reader.py final 50          # needs the claude command, about $3 at list price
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

Code is MIT. [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/) CC BY-SA 4.0. [Natural Questions](https://huggingface.co/datasets/google-research-datasets/natural_questions) CC BY-SA 3.0. [Doc2Dial](https://doc2dial.github.io/) CC BY 3.0. [Qasper](https://huggingface.co/datasets/allenai/qasper) CC BY 4.0. [COVID-QA](https://github.com/deepset-ai/COVID-QA) Apache 2.0. [TyDi QA](https://github.com/google-research-datasets/tydiqa) Apache 2.0. The repo stores question numbers, scores, and short questions and answers from the reading test, not the documents.
