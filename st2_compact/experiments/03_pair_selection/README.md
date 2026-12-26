# 03. Pair selection

**Goal.** Decide which candidate pairs to return, without changing the network.

**Setup.** Model `rope`, three seeds, five folds. Two changes to the logistic regression: logits instead of probabilities, and no obligation to return the best pair when none passes the threshold of 0.30. The calibrator never sees the outer fold.

**Result.**

| Input | Always return one pair | CV cF1 | Precision | Recall | Folds won |
|---|---|---:|---:|---:|---:|
| Probabilities | Yes | 0.6088 | 0.6674 | 0.6470 | |
| Probabilities | No | 0.6108 | 0.6755 | 0.6430 | 4/5 |
| Logits | Yes | 0.6134 | 0.6841 | 0.6408 | 4/5 |
| **Logits** | **No** | **0.6152** | **0.6922** | 0.6371 | **5/5** |

The paired bootstrap over reviews gives a gain of 0.0065, 95% CI [0.0028, 0.0100].

**Takeaway.** Both changes are kept. The gain costs no parameters. Precision grows and recall falls slightly.
