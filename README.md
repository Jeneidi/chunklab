# ChunkLab

Where should you split a document for keyword search? ChunkLab compares eight methods and checks whether BM25 returns the passage containing each answer.
With 5,000 characters per question, **paragraph-first splitting found 733 of 800 answers**. Fixed 500-character blocks with 25% overlap came second with **720**.
This measures retrieval on one SQuAD sample. It does not test whether a model can answer the questions.

## Results

Each method searched the same 40 Wikipedia articles. The first score counts questions where the returned text included a complete annotated answer at its original position. The other scores use whole chunks at fixed ranks, so the amount of text varies.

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

**Why the limit matters.** At ten chunks, Fixed 1000 led with 91% versus 84.125% for the TF-IDF splitter. It returned about 2,495 estimated tokens per question versus 894. With the same 5,000 characters, the two found 694 and 689 answers respectively. The recursive splitter led under that limit.

The table rounds MRR and nDCG to four decimal places and token estimates to whole numbers. [Full results](data/results.json) include the unrounded scores. Token estimates use `ceil(UTF-8 bytes / 4)` per chunk. Equal character counts do not guarantee equal token counts.

## How it works

Seed `20260729` selects 40 articles and 800 questions from the [SQuAD v1.1 development set](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json). The builder joins paragraphs with two newlines and checks the annotated offsets against the source text. It indexes only article text. BM25 ranks chunks using only the question.

1. Fixed 500 characters, no overlap.
2. Fixed 500 characters, 50-character overlap.
3. Fixed 500 characters, 125-character overlap.
4. Recursive (paragraph-first) searches the second half of each 500-character block for a paragraph break, then a sentence break, then a space or newline. Otherwise it cuts at 500.
5. Sentence window indexes one sentence and returns up to two neighbors on each side.
6. Parent document indexes 250-character blocks and returns their 1,000-character parents.
7. Semantic (TF-IDF proxy) splits at the 80th percentile of adjacent-sentence TF-IDF cosine distance, with a 500-character ceiling.
8. Fixed 1,000 characters, no overlap.

## Scoring

The builder scores each distinct query term once. It lowercases alphanumeric terms without stemming and uses BM25 with `k1=1.2` and `b=0.75`. It drops zero scores and breaks ties by index order.

```text
IDF(t) = log(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
score(q, d) = sum IDF(t) * tf(t,d) * (k1 + 1)
                   / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
```

TF-IDF uses raw term counts and smoothed inverse document frequency within each article. A large change in vocabulary can signal a topic boundary. The sentence rule can split abbreviations. No embeddings are used in this run.

- **Hits in 5,000 characters** determine the highlighted row. Read chunks in rank order, counting overlap again. Clip the last chunk to fit. One chunk must contain an entire annotated span. Identical passages at the same offsets count once. Higher nDCG@10 breaks ties.
- **R@k** is the share of questions with a hit in the first k whole chunks. **MRR@10** averages the reciprocal rank of the first hit, with zero for misses.
- **nDCG@10** rewards early hits relative to an ideal ranking of distinct relevant passages. Overlapping windows can create several relevant passages for one answer, so the ideal ranking varies by method.
- **Tokens to >90%** averages the total tokens returned at the first tested rank (1, 3, 5 or 10) where the hit rate exceeds 90%. A method that never clears it gets `n/a`.

## Reproduce

Run the checks locally with Python 3.10+ and Node.js 20+. They need no dataset download, packages or API key.

```bash
python3 -B scripts/build_benchmark.py --selftest
node app.js --selftest
python3 -B -m unittest discover -s tests
node --test tests/live.test.js
```

To rebuild and view the site, run the following commands and open http://localhost:8000.

```bash
python3 scripts/build_benchmark.py
python3 -m http.server 8000
```

The builder downloads SQuAD into the ignored `data/squad-dev-v1.1.json` cache if absent. It uses the optional tokenizer in `requirements.txt` when installed. Leave it uninstalled to reproduce these estimates.

[Raw rankings](data/rankings.json) store question IDs, answer spans and the returned chunks for each method. Each chunk row holds the zero-based article index, start, exclusive end and token count. Each entry in `orders` lists chunk indices for the corresponding question, through both rank ten and the character limit. [Metadata](data/meta.json) records the settings. [Examples](data/examples.json) include top-five misses and boundaries computed on excerpts.

## Optional live search

The browser sends your document chunks and questions to OpenAI for embeddings. Charges may apply. It keeps the key in tab session storage when available. Use Forget key to clear it.

Live search ranks by embedding similarity and checks normalized answer strings in a single document. Common strings can match unrelated passages. Short documents can fit entirely in ten results. Live scores have no shared character limit and are separate from the BM25 comparison.

## Limits

This is one deterministic sample of English Wikipedia questions. The check can miss valid passages outside the annotations. It does not measure answer generation, other datasets or variation across samples. The offline tests simulate embedding responses.

## License

Code is MIT. SQuAD data is CC BY-SA 4.0.
