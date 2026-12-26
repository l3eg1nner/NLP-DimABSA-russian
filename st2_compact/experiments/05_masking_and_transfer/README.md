# 05. Masking and data transfer

**Goal.** Improve generalisation with masking and additional training data.

**Setup.** Head `rope` with the selection of experiment 03. In training, whole layers are masked with p = 0.25 and whole words with p = 0.1. The English data are 1,243 restaurant sentences. Three seeds, five folds ([transfer.csv](transfer.csv)). The language comparison uses folds 0 and 1 without calibration ([languages.csv](languages.csv)).

**Result.**

| Variant | CV cF1 | Precision | Recall | Folds won against `rope` |
|---|---:|---:|---:|---:|
| `rope` | 0.6152 | 0.6922 | 0.6371 | |
| `layerdrop`: layer masking | 0.6168 | 0.7047 | 0.6308 | 3/5 |
| `mixed`: layer masking, three layer mixtures | 0.6151 | 0.6931 | 0.6355 | 3/5 |
| `combined`: layer and word masking | 0.6197 | 0.7034 | 0.6371 | 4/5 |
| `layereng`: layer masking, English | 0.6201 | 0.7051 | 0.6350 | 4/5 |
| `mixedeng`: `mixed`, English | 0.6214 | 0.6881 | 0.6545 | 4/5 |
| **`botheng`: layer and word masking, English** | **0.6242** | **0.7086** | 0.6419 | **5/5** |

The gain of `botheng` is 0.0090, paired 95% CI [0.0016, 0.0161], without correction for the number of variants.

| Training data, `botheng`, two folds | cF1 |
|---|---:|
| Russian | 0.5715 |
| + Ukrainian and Tatar translations | 0.5714 |
| + English restaurants | 0.5936 |
| + all other corpora (English, Japanese, Chinese) | 0.5810 |

**Takeaway.** `botheng` has the highest CV and is the final model. Independent reviews of the same domain help more than other domains and languages.
