# 02. Encoders and training

**Goal.** Separate the effects of the loss, weight averaging (EMA), translations and rotary positions, and compare encoders.

**Setup.** Frozen encoders, the same head, three seeds, five folds. The encoder and learning rate grid (72 runs, [rates.csv](rates.csv)) uses fold 0 only, without calibration.

**Result**, cF1 × 100 (CSV files store fractions).

| Change | CV before | CV after | Folds won |
|---|---:|---:|---:|
| EMA, with the distance loss | 58.05 | 59.48 | 5/5 |
| MSE replaced by distance, with EMA | 59.17 | 59.48 | 3/5 |
| Ukrainian and Tatar translations | 59.48 | 59.95 | 3/5 |
| Separate scores in pair selection, overlap filter | 59.95 | 60.58 | 5/5 |
| Rotary positions (`rope`) | 60.58 | 60.88 | 3/5 |

| Encoder with translations | CV, five folds | Fold 0, best step |
|---|---:|---:|
| ruRoBERTa-large | 60.88 | 57.49 |
| mDeBERTa-v3-base | 60.66 | 57.61 |
| ruBERT-base | 59.71 | 55.84 |
| XLM-R-large | not measured | 57.08 |

Extra boundary labels, separate layer projections, one translation per epoch and 627 additional sentences gave between 59.92 and 60.79. Three heads on one encoder reached 62.39 on CV but 55.55 on test (seed 143).

**Takeaway.** EMA and the refined pair selection win all five folds; the other changes win three. ruRoBERTa-large and mDeBERTa-v3-base are close; ruRoBERTa-large is kept. One head is kept instead of three.
