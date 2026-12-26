# 05. Masking and data transfer

**Goal.** Improve generalisation with masking and additional training data.

**Setup.** Head `rope` with the selection of experiment 03. In training, whole layers are masked with p = 0.25 and whole words with p = 0.1. The English data are 1,243 restaurant sentences. Three seeds, five folds ([transfer.csv](transfer.csv)). The language comparison uses folds 0 and 1 without calibration ([languages.csv](languages.csv)).

**Result**, cF1 × 100 (CSV files store fractions).

| Variant | CV cF1 | Precision | Recall | Folds won against `rope` |
|---|---:|---:|---:|---:|
| `rope` | 61.52 | 69.22 | 63.71 | |
| `layerdrop`: layer masking | 61.68 | 70.47 | 63.08 | 3/5 |
| `mixed`: layer masking, three layer mixtures | 61.51 | 69.31 | 63.55 | 3/5 |
| `combined`: layer and word masking | 61.97 | 70.34 | 63.71 | 4/5 |
| `layereng`: layer masking, English | 62.01 | 70.51 | 63.50 | 4/5 |
| `mixedeng`: `mixed`, English | 62.14 | 68.81 | 65.45 | 4/5 |
| **`botheng`: layer and word masking, English** | **62.42** | **70.86** | 64.19 | **5/5** |

The gain of `botheng` is 0.90, paired 95% CI [0.16, 1.61], without correction for the number of variants.

| Training data, `botheng`, two folds | cF1 |
|---|---:|
| Russian | 57.15 |
| + Ukrainian and Tatar translations | 57.14 |
| + English restaurants | 59.36 |
| + all other corpora (English, Japanese, Chinese) | 58.10 |

**Takeaway.** `botheng` has the highest CV and is the final model. Independent reviews of the same domain help more than other domains and languages.
