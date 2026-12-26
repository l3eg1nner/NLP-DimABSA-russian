# 06. Depth reduction

**Goal.** Reduce computation by removing upper encoder blocks without retraining the head.

**Setup.** Teacher `rope`, before the changes of experiments 03 and 05. After truncation, the head input is reconstructed from the remaining layers by ridge regression (`kd`); `tail` also moves the weight of the removed layers to the last remaining one. The tolerance is 0.5 points of CV cF1. Speed is measured on CPU, five threads, batch size 32. All values are in [compression.csv](compression.csv); test cF1 includes the arousal shift only.

**Result**, cF1 × 100 (CSV files store fractions).

| Model | Parameters, M | Sentences/s | CV cF1 | Test cF1 |
|---|---:|---:|---:|---:|
| 24 blocks | 354.9 | 106 | 60.88 | 54.79 |
| **14 blocks, `tail`** | **228.9** | **175** | **60.48** | **54.21** |
| 14 blocks, `kd` | 228.9 | | 60.00 | 53.75 |
| 14 blocks, head trained from scratch | 228.9 | | 59.91 | 53.51 |
| 14 blocks, truncation only | 228.9 | | 58.04 | 52.86 |
| ruBERT-base | 178.2 | 282 | 59.71 | 54.01 |
| ruBERT-tiny2 | 29.5 | 1,091 | 52.88 | 45.31 |

At 10 blocks `tail` gives 57.25. Transfer to a different encoder is worse than training on the labels.

**Takeaway.** Ten of 24 blocks can be removed at a cost of 0.4 points on CV and 0.6 on test, with 1.6 times higher speed. The final model keeps all 24 blocks for quality.
