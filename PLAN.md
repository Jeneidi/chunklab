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

The first four final sets come from sources we tuned on. We believed all their pages were new. That was wrong: 59 of them are also development pages, see the second round. COVID-QA and TyDi QA are new sources: no choice used them. At most 400 documents and 800 questions each, drawn with a fixed seed. Qasper questions say "the model" or "they", so each one searches its own paper.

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

## Second round, written and committed before its new measurements

An outside reviewer reproduced the main numbers and found two wrong claims. The method stays exactly as frozen.

1. **Some final pages were also development pages.** `evaluate.py overlap` lists every final page that shares at least half of its 8-word sequences with a development page, in either direction: 59 of 1,893 pages (47 Doc2Dial, 9 Natural Questions, 3 SQuAD), with 165 of 3,899 questions. From now on no published number counts a question about these pages. They stay in the searched collection. The old total, with them, is shown once.
2. **The reading test was graded once, and the grades were noisy.** The reviewer graded the same replies again four times. The lead over paragraph-first + title fell from +6.3 to between +2.0 and +2.6, never clear. New test: up to 150 questions per collection that the first reading test did not ask, one per document, no overlapping pages. Claude Haiku 5.5 answers, then grades each distinct reply five times in different random orders. The score is the average of the five marks. The range resamples questions and grading passes. On 42 development replies the majority of the five marks agreed with Claude Sonnet 5.6 every time. The first 299 questions are graded again the same way and reported apart. **A win is a range above zero on the new questions. Any other result is published as not clear.**
3. **A stronger simple rival.** Paragraph-first + title + the BM25 score of the whole page. Page weight 0.5 was the best of 0.25, 0.5, 0.75, 1, 1.5, 2 and 3 on development (73.3, 73.7, 73.6, 73.6, 73.6, 73.2, 72.7%). The reviewer had already scored this rival on the final sets (72.6% on all questions), so we knew it was stronger before adding it. It is now the rival next to every headline, also in the reading test and, joined with embeddings, in the embedding test.
4. One more part test: ChunkLab's fading page score on ordinary blocks (weight 1, the best of the same list on development). It shows what the small passages and sections add.

Spend cap: $10 at list price for the whole project, running calls included.

## Result

**First round, all 3,899 questions.** 80.4% against 71.1% for paragraph-first + title (+9.3 points, 95% range +7.9 to +10.7) and 68.9% for the old winner (+11.6, +10.1 to +13.1). The first reading test gave 73.2% against 66.9%. We no longer use that number: it came from one noisy grading.

**Second round, 3,734 questions without repeated pages.** Won. 81.1% against 73.1% for the stronger simple rival (+8.0, +6.5 to +9.4) and 69.3% for the old winner (+11.7, +10.2 to +13.3). Not clear on SQuAD and COVID-QA, and level for answers deep in a document. With embeddings: 90.6% against 86.0% for the rival with the same model (+4.6, +2.7 to +6.6). The chooser was still worse than the fixed method.

**The reading test was not a win.** On 772 new questions the model got 76.4% right with ChunkLab and 75.0% with the rival (+1.5, -0.6 to +3.5). The first 299 questions, graded again: 70.8% against 68.6% for paragraph-first + title (+2.2, -2.3 to +6.6) and 64.4% for paragraph-first (+6.3, +1.9 to +10.9).

After this result we added `evaluate.py anywhere`, a look back: how often do the answer's words stand anywhere in the returned text? 84.0% against 78.2% for the rival (+5.8, +4.5 to +7.1). Many answers stand in several places, so the reading gain is smaller than the search gain.

Model calls cost about $8.50 at list price for the whole project.
