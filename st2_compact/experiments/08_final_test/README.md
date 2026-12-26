# 08. Final test

**Goal.** Evaluate the selected model on the official test and analyse its errors.

**Setup.** Model `botheng` in FP32 (best CV) and INT4 with groups of 16 (smallest file within the tolerance), seeds 143, 152 and 167. VA shifts are estimated on dev. The confidence interval comes from 2,000 bootstrap samples of the 192 test reviews. `python -m compact_encoder.recompute` recomputes the tables from [predictions](predictions).

**Result**, cF1 × 100 (CSV files store fractions). Mean of three single models ± SD:

| Language, FP32 | No shift | Arousal | Valence and arousal |
|---|---:|---:|---:|
| **Russian** | 54.26 | 55.94 | **56.93 ± 0.52** |
| Ukrainian | 50.58 | 51.99 | 52.93 ± 1.01 |
| Tatar | 34.72 | 35.63 | 36.25 ± 1.38 |

| Russian, both shifts | Seeds 143 / 152 / 167 | 95% CI of the mean |
|---|---|---|
| FP32 | 56.62 / 56.65 / 57.53 | [54.48, 59.23] |
| INT4 | 56.74 / 56.13 / 57.51 | [54.26, 59.27] |

The control `layereng` reaches 57.52 in FP32, but CV favours `botheng`. The difference between FP32 and INT4 has a CI of [-0.49, 0.73].

**Takeaway.** Unmatched pairs cost about 38 points of cF1 and VA errors about 5. FP32 recall is 70.2%, 60.8% and 22.3% for opinions of one, two, and three or more words. Valence of negative pairs is still too high by 1.14 after the shift (INT4).

**Files.** Prediction files are named `<language>_<seed>_<mode>.jsonl` and contain IDs and predicted triplets only. Modes: `raw` without shift, `dev` with the arousal shift, `dev_va` with both. If the valence shift is zero, `dev_va` equals `dev` and is not stored. [test_scores.csv](test_scores.csv) lists all 663 test scores in three languages. Its 126 `pilot` rows come from early models whose folds shared a duplicate sentence; their CV figures are not used.
