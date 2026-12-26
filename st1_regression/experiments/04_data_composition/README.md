# 04. Training data composition

**Goal.** Compare training on all ten corpora with training on the three restaurant translations only (Russian, Ukrainian, Tatar).

**Setup.** Qwen3-8B, seed 42, Russian folds 0 and 1 from experiment 03. Both variants see the same number of pairs per epoch (4,109 and 4,191). Rule: the narrow set is accepted only if it wins both folds. The selected set is used in full to train the final model for 7 epochs. A100, BF16.

**Result.** Russian outer folds, RMSE_VA:

| Training data | Fold 0 | Fold 1 | Mean |
|---|---:|---:|---:|
| **Ten corpora** | **0.9373** | **1.0599** | **0.9986** |
| Three translations | 1.0605 | 1.0880 | 1.0742 |

| Final Qwen3-8B, ten corpora | Dev | Test |
|---|---:|---:|
| Raw | 1.1984 | 1.3560 |
| Arousal shift | 0.9972 | 1.2338 |

**Takeaway.** Other languages and domains help even at an equal number of pairs. The comparison is exploratory: two folds, one seed.

Details: [analysis.ipynb](analysis.ipynb), [metrics.csv](analysis/metrics.csv).
