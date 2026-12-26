# 06. Arousal and valence shifts

**Goal.** Measure what a valence shift adds to the arousal shift. This is the final system.

**Setup.** CPU post-processing of the six models and two ensembles of [experiment 05](../05_final_ensemble/README.md). For each system two constants are estimated on 165 Russian dev pairs. Each is applied if it exceeds three standard errors; both pass for all eight systems. Results are clipped to [1, 9].

| Ensemble | Arousal constant ± SE | Valence constant ± SE | Test bias A, raw → shifted | Test bias V, raw → shifted |
|---|---:|---:|---:|---:|
| A | 0.671 ± 0.085 | 0.211 ± 0.052 | +0.582 → −0.089 | +0.198 → −0.013 |
| B | 0.675 ± 0.092 | 0.216 ± 0.059 | +0.581 → −0.094 | +0.201 → −0.015 |

**Result.** Russian test, RMSE_VA:

| Variant | Six single models, mean ± SD | Ensemble A | Ensemble B |
|---|---:|---:|---:|
| Raw | 1.3596 ± 0.0123 | 1.3266 | 1.3325 |
| Valence shift | 1.3450 ± 0.0110 | 1.3118 | 1.3173 |
| Arousal shift | 1.2323 ± 0.0086 | 1.1954 | 1.2026 |
| **Both shifts** | 1.2161 ± 0.0079 | **1.1790** | **1.1858** |

95% CI over reviews: A [1.099, 1.258], B [1.103, 1.265]. Adding the valence shift changes RMSE_VA by −0.016 [−0.024, −0.008] for A and −0.017 [−0.025, −0.008] for B.

![RMSE by shift variant](analysis/variant_comparison.png)

RMSE_VA by gold valence, test:

| Gold valence | Pairs | A, raw | A, both shifts | B, raw | B, both shifts |
|---|---:|---:|---:|---:|---:|
| V < 4 | 291 | **1.537** | 1.679 | **1.573** | 1.719 |
| 4 ≤ V < 6 | 102 | 2.530 | **1.995** | 2.523 | **1.989** |
| V ≥ 6 | 1,244 | 1.113 | **0.918** | 1.112 | **0.914** |

**Takeaway.** The arousal shift gives about nine tenths of the gain. The valence shift is smaller but consistent: it lowers test RMSE_VA for all eight systems. On ST1 dev it changes nothing (0.9460 → 0.9461 for A, 0.9677 → 0.9693 for B). Negative aspects get worse because of the arousal shift alone (A: 1.537 → 1.746); the valence shift alone improves them (1.537 → 1.461). One arousal constant does not fit both polarities.

Details: [analysis.ipynb](analysis.ipynb), [shift_transfer.csv](analysis/shift_transfer.csv), [polarity.csv](analysis/polarity.csv), [bootstrap.csv](analysis/bootstrap.csv).
