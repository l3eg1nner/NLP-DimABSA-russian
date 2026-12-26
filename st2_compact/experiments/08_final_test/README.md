# 08. Final test

**Goal.** Evaluate the selected model on the official test and analyse its errors.

**Setup.** Model `botheng` in FP32 (best CV) and INT4 with groups of 16 (smallest file within the tolerance), seeds 143, 152 and 167. VA shifts are estimated on dev. The confidence interval comes from 2,000 bootstrap samples of the 192 test reviews. `python -m compact_encoder.recompute` recomputes the tables from [predictions](predictions).

**Result.** Mean cF1 of three single models ± SD:

| Language, FP32 | No shift | Arousal | Valence and arousal |
|---|---:|---:|---:|
| **Russian** | 0.5426 | 0.5594 | **0.5693 ± 0.0052** |
| Ukrainian | 0.5058 | 0.5199 | 0.5293 ± 0.0101 |
| Tatar | 0.3472 | 0.3563 | 0.3625 ± 0.0138 |

| Russian, both shifts | Seeds 143 / 152 / 167 | 95% CI of the mean |
|---|---|---|
| FP32 | 0.5662 / 0.5665 / 0.5753 | [0.5448, 0.5923] |
| INT4 | 0.5674 / 0.5613 / 0.5751 | [0.5426, 0.5927] |

The control `layereng` reaches 0.5752 in FP32, but CV favours `botheng`. The difference between FP32 and INT4 has a CI of [-0.0049, 0.0073].

**Takeaway.** Unmatched pairs cost about 0.38 cF1 and VA errors about 0.05. FP32 recall is 70.2%, 60.8% and 22.3% for opinions of one, two, and three or more words. Valence of negative pairs is still too high by 1.14 after the shift (INT4).

**Files.** Prediction files are named `<language>_<seed>_<mode>.jsonl` and contain IDs and predicted triplets only. Modes: `raw` without shift, `dev` with the arousal shift, `dev_va` with both. If the valence shift is zero, `dev_va` equals `dev` and is not stored. [test_scores.csv](test_scores.csv) lists all 663 test scores in three languages. Its 126 `pilot` rows come from early models whose folds shared a duplicate sentence; their CV figures are not used.
