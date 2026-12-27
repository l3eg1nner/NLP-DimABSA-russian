# 01. Published answers of nchellwig

nchellwig is the team name of Hellwig et al. (2026), [paper](https://aclanthology.org/2026.semeval-1.6/).

**Goal.** Reproduce the published scores of the starting system and test two ideas on its answers without training: an arousal shift and joint voting of Mistral and Gemma.

**Setup.** Published answers of Mistral-24B and Gemma-27B, 15 per sentence, five inference seeds, trained by their authors on train+dev. Case-sensitive majority vote, official evaluator. The arousal constant of Gemma is estimated on dev; published dev answers exist only for Gemma.

**Result**, Russian test, cF1 × 100, mean of five inference seeds, no shift unless stated:

| System | ST2 | ST3 |
|---|---|---|
| Mistral | 57.45 | 52.87 |
| Gemma | 56.40 | 50.96 |
| Gemma, arousal shift from dev | 57.94 | 52.44 |
| 15 Mistral + 15 Gemma answers | 60.06 | 53.94 |

- The official ST3 score of Gemma is 50.83: the submission used 10 answers per sentence, and the table uses 15 (50.96). With 10 answers the mean of five seeds is also 50.83.
- The published scores and predictions are reproduced exactly: no sentence differs.
- Across eight corpora (`diagnostics.json`) the mixture is better than Mistral on 7 of 8 for ST2 and on 6 of 8 for ST3.
- The arousal shift transfers from dev to test on Russian, Ukrainian and Tatar, but not on every corpus: on English restaurants cF1 falls from 69.85 to 69.36.

**Takeaway.** Both ideas are worth testing with own models. The answers of two different models complement each other, those of one model hardly do.

Files: `run.py` writes `metrics.json`, `predictions/` and the tables in [report.md](report.md); `diagnostics.py` writes `diagnostics.json`. Both need `external/nchellwig-dimabsa`.
