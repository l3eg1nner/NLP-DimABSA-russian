# 08. Span boundaries in voting

**Goal.** Opinions are longer in dev than in train (2.19 against 1.80 words), and the models prefer short spans. The experiment tests whether counting votes differently corrects the boundaries.

**Setup.** The 120 answers of experiment 06, dev only, arousal shift. Rule A: variants of one mention vote together. Rule B: the longest variant with a vote share of at least α is taken. Rule C: adverbs such as "always" are added to the opinion.

**Result**, gain of cF1 over plain voting on dev, points:

| Rule | ST2 | ST3 |
|---|---|---|
| A | +0.9 [−3.0; +5.8] | +1.2 [−2.7; +6.2] |
| A+B, α chosen without the scored review | +3.6 [−1.7; +9.1] | +1.4 [−3.0; +6.5] |
| C, fitted on the same errors | +3.7 [+0.8; +7.7] | +3.7 [+0.8; +7.7] |

- Only 9 of the 34 missed dev pairs are boundary errors, and in five of them the correct variant has at most one vote.
- On a single Mistral A+B loses 1.6 points on average.
- The words of rule C come from the errors on which it is scored; learned without the scored review, it adds one correct pair instead of four.

**Takeaway.** No reliable gain, so the rules were not measured on test and are not used. Voting can only choose among the spans proposed by the models.

Files: `explore_dev.py` prints all tables, figures in [analysis.ipynb](analysis.ipynb).
