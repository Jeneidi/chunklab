# Test plan

Written and committed before any final collection was loaded or scored.

## Baseline

The first version compared eight ways to cut 40 Wikipedia articles. Its winner, paragraph-first blocks of 500 characters, found 733 of 800 answers in 5,000 characters. The best fixed blocks found 720. One collection, easy questions, a small gap.

On four development collections the same winner finds 69.8% on average.

## What we measure

**Primary: share of questions whose full marked answer is inside the first 5,000 characters returned.** Each collection counts equally. The search formula (BM25, k1 1.2, b 0.75) and the word rules are the same for every method.

One reading rule for all methods: text is read in rank order, text already shown is not charged again, and neighbouring pieces join up. This rule is kinder to the old methods than the first version's rule.

Also reported: 1,000 and 2,000 characters.

## Data

| Development (used for all choices) | Final (scored once) |
|---|---|
| SQuAD v1.1 dev, 48 articles | SQuAD v1.1 train, 400 articles |
| Natural Questions, file 0 | Natural Questions, file 200 |
| Doc2Dial, half of the pages by hash of the name | Doc2Dial, the other half |
| Qasper dev papers | Qasper test papers |
| none | COVID-QA: papers on coronaviruses |
| none | TyDi QA English, file 3 |

The first four final sets hold new documents from sources we tuned on. COVID-QA and TyDi QA are new sources: no choice used them. At most 400 documents and 800 questions each, drawn with a fixed seed. Qasper questions say "the model" or "they", so each one searches its own paper.

## Method, now frozen

Passages of up to 300 characters inside sections of up to 900. Each carries its page title and heading path for the search. Score = passage + 0.7 x section + 1.5 x page / (1 + position / 1000), all three from BM25.

Rivals: fixed 500, fixed 500 with 25% overlap, fixed 1,000, paragraph-first 500 (the old winner) and **paragraph-first 500 with the page title in front** (the best simple rival on development).

## A win

The 95% interval of the paired gain over the old winner **and** over the simple rival is above zero. The interval resamples whole documents inside each collection, 10,000 times.

## Side tests, same freeze

1. Remove each part of the method in turn: title, headings, section score, page score, position rule.
2. Embedding search (nomic-embed-text-v1.5) with plain blocks, titles, semantic splitting, late chunking and hybrids. 100 documents per collection. BM25 runs on the same 100.
3. Reading test: Claude Haiku 5.5 answers 50 questions per collection from the 5,000 characters of each method. A second pass grades without seeing the method. Spend cap $8 at list price, $10 for the project.
4. A chooser that picks the best method from 30 or 100 labelled questions of a collection. On development it did worse than always using the frozen method, by 0.2 to 1.8 points.

## Changes after the freeze

The method, the rivals, the data and the win rule did not change.

- `evaluate.py` got a numpy version of the same search, for speed. `evaluate.py check` shows that both give the same result on every question.
- `evaluate.py depth` was added after the final results were seen. It splits the questions by where the answer sits and adds one more rival, whole pages read from the top. It is a look back, not a planned test.
- In the reading test the model declined one COVID-QA question on safety grounds. The question is left out for all three methods, and it was not asked again.
- The embedding settings were checked on SQuAD dev only. The other development sets were not run with embeddings.

## Result

Won. 80.4% against 71.1% for the simple rival (+9.3 points, 95% range +7.9 to +10.7) and 68.9% for the old winner (+11.6, +10.1 to +13.1). Two of the side tests did not go our way: the chooser was worse than the fixed method, and for answers deep in a document the lead over the simple rival is not clear. Model calls cost about $2.90 at list price for the whole project.
