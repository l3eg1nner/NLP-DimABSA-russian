# 02. Calibration methods for arousal

**Goal.** Compare the arousal shift with a linear map and with Sinkhorn transport, the calibration used by PAI.

**Setup.** CPU post-processing of the predictions of [experiment 01](../01_teleai_baseline/README.md).

- *Shift*: mean arousal error on both Russian dev sets, applied if it exceeds three standard errors.
- *Linear*: slope and intercept fitted on the internal validation split of the training data.
- *Sinkhorn*: optimal transport of all predictions of a split to the VA distribution of the Russian training data (epsilon 1, at most 10,000 iterations, barycentric projection). The PAI paper does not specify the projection, so this is our implementation.

**Result.** Russian corpus, RMSE_VA:

| Method | Dev | Test | Difference to raw on test, 95% CI |
|---|---:|---:|---:|
| Raw | 1.2323 | 1.3580 | |
| Linear | 1.1978 | 1.3278 | −0.030 [−0.036, −0.024] |
| Arousal shift | 1.0680 | **1.2289** | −0.129 [−0.157, −0.101] |
| Sinkhorn | 1.2272 | 1.3755 | +0.017 [−0.003, +0.038] |

The constant also transfers between the two dev sets, with shared reviews excluded: 1.342 → 1.224 (69 pairs) and 1.230 → 1.038 (66 pairs).

**Takeaway.** Sinkhorn and the linear map align predictions with the training distribution and keep its arousal offset (test bias +0.56 for both). Only the shift estimated on dev removes it.

Details: [analysis.ipynb](analysis.ipynb), [metrics.csv](analysis/metrics.csv), [dev_transfer.csv](analysis/dev_transfer.csv).
