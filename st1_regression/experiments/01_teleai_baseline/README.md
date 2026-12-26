# 01. TeleAI-style baseline

**Goal.** Obtain a baseline with a regression head and measure its systematic error on dev and test.

**Setup.** Qwen2.5-7B, LoRA, ten training corpora, seed 42, up to 10 epochs. L4, 4-bit NF4 with BF16 compute, batch 32. Epoch 8 was selected on an internal validation split of the training data (RMSE_VA 0.909 over ten corpora).

This is an adaptation of [TeleAI](https://github.com/yanzhou06/SemEval-2026-Task3-subtask1-code), not an exact reproduction:

- R-Drop and PGD are switched off (both are implemented and available as options);
- the validation split is grouped by review, not by row;
- repeated annotations are averaged, while the original keeps the first one;
- training pairs that overlap with dev or test are removed;
- one 4-bit GPU instead of eight.

**Result.** Russian corpus, RMSE_VA:

| Variant | Dev | Test | Test V | Test A |
|---|---:|---:|---:|---:|
| Raw | 1.2323 | 1.3580 | 0.8124 | 1.0882 |
| Linear calibration (TeleAI) | 1.1978 | 1.3278 | 0.7859 | 1.0703 |
| Arousal shift | 1.0680 | **1.2289** | 0.8124 | 0.9220 |

The arousal bias is +0.592 on dev (165 pairs, SE 0.094) and +0.578 on test. The shift changes test RMSE_VA by −0.129, 95% CI [−0.157, −0.101]. TeleAI reports 1.2456.

**Takeaway.** The largest error that can be removed is a constant arousal offset. Results rest on one seed. Dev values of the shift are optimistic, since the constant is estimated on the same pairs.

Details: [analysis.ipynb](analysis.ipynb), [metrics.csv](analysis/metrics.csv), [bootstrap.csv](analysis/bootstrap.csv).
