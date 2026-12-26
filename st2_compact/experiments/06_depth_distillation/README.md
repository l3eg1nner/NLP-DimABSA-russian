# 06. Depth reduction

**Goal.** Reduce computation by removing upper encoder blocks without retraining the head.

**Setup.** Teacher `rope`, before the changes of experiments 03 and 05. After truncation, the head input is reconstructed from the remaining layers by ridge regression (`kd`); `tail` also moves the weight of the removed layers to the last remaining one. The tolerance is 0.005 of CV cF1. Speed is measured on CPU, five threads, batch size 32. All values are in [compression.csv](compression.csv); test cF1 includes the arousal shift only.

**Result.**

| Model | Parameters, M | Sentences/s | CV cF1 | Test cF1 |
|---|---:|---:|---:|---:|
| 24 blocks | 354.9 | 106 | 0.6088 | 0.5479 |
| **14 blocks, `tail`** | **228.9** | **175** | **0.6048** | **0.5421** |
| 14 blocks, `kd` | 228.9 | | 0.6000 | 0.5375 |
| 14 blocks, head trained from scratch | 228.9 | | 0.5991 | 0.5351 |
| 14 blocks, truncation only | 228.9 | | 0.5804 | 0.5286 |
| ruBERT-base | 178.2 | 282 | 0.5971 | 0.5401 |
| ruBERT-tiny2 | 29.5 | 1,091 | 0.5288 | 0.4531 |

At 10 blocks `tail` gives 0.5725. Transfer to a different encoder is worse than training on the labels.

**Takeaway.** Ten of 24 blocks can be removed at a cost of 0.004 on CV and 0.006 on test, with 1.6 times higher speed. The final model keeps all 24 blocks for quality.
