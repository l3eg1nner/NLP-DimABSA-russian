# 03. Qwen2.5-7B vs. Qwen3-8B

**Goal.** Check whether a newer backbone of similar size reduces the error on Russian with the same recipe.

**Setup.** Five training folds grouped by review, seeds 42 and 43, 20 runs. Training data: the Russian restaurant corpus and its Ukrainian and Tatar translations. The best of 10 epochs is chosen on an inner validation split, the outer fold is scored on Russian pairs only. Rule: Qwen3-8B is accepted if its mean is lower and it wins at least four of five folds. The winner is retrained on all training data for 8 epochs (median best epoch). A100, BF16.

**Result.** Russian outer folds, RMSE_VA:

| Backbone | Mean of 10 runs | Folds won | Runs won |
|---|---:|---:|---:|
| Qwen2.5-7B | 1.0946 | 0 of 5 | 1 of 10 |
| **Qwen3-8B** | **1.0207** | 5 of 5 | 9 of 10 |

![Outer folds](analysis/cv.png)

| Final Qwen3-8B, three corpora | Dev | Test |
|---|---:|---:|
| Raw | 1.2950 | 1.4173 |
| Arousal shift | 1.0551 | 1.2683 |

**Takeaway.** Qwen3-8B is used further. The test values are not comparable with experiment 01, which was trained on ten corpora.

Details: [analysis.ipynb](analysis.ipynb), [metrics.csv](analysis/metrics.csv).
