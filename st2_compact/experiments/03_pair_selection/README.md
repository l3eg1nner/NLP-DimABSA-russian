# 03. Pair selection

**Goal.** Decide which candidate pairs to return, without changing the network.

**Setup.** Model `rope`, three seeds, five folds. Two changes to the logistic regression: logits instead of probabilities, and no obligation to return the best pair when none passes the threshold of 0.30. The calibrator never sees the outer fold.

**Result**, cF1 × 100 (CSV files store fractions).

| Input | Always return one pair | CV cF1 | Precision | Recall | Folds won |
|---|---|---:|---:|---:|---:|
| Probabilities | Yes | 60.88 | 66.74 | 64.70 | |
| Probabilities | No | 61.08 | 67.55 | 64.30 | 4/5 |
| Logits | Yes | 61.34 | 68.41 | 64.08 | 4/5 |
| **Logits** | **No** | **61.52** | **69.22** | 63.71 | **5/5** |

The paired bootstrap over reviews gives a gain of 0.65, 95% CI [0.28, 1.00].

**Takeaway.** Both changes are kept. The gain costs no parameters. Precision grows and recall falls slightly.
