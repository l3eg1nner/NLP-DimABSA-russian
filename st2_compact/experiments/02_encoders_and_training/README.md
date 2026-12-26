# 02. Encoders and training

**Goal.** Separate the effects of the loss, weight averaging (EMA), translations and rotary positions, and compare encoders.

**Setup.** Frozen encoders, the same head, three seeds, five folds. The encoder and learning rate grid (72 runs, [rates.csv](rates.csv)) uses fold 0 only, without calibration.

**Result.**

| Change | CV before | CV after | Folds won |
|---|---:|---:|---:|
| EMA, with the distance loss | 0.5805 | 0.5948 | 5/5 |
| MSE replaced by distance, with EMA | 0.5917 | 0.5948 | 3/5 |
| Ukrainian and Tatar translations | 0.5948 | 0.5995 | 3/5 |
| Separate scores in pair selection, overlap filter | 0.5995 | 0.6058 | 5/5 |
| Rotary positions (`rope`) | 0.6058 | 0.6088 | 3/5 |

| Encoder with translations | CV, five folds | Fold 0, best step |
|---|---:|---:|
| ruRoBERTa-large | 0.6088 | 0.5749 |
| mDeBERTa-v3-base | 0.6066 | 0.5761 |
| ruBERT-base | 0.5971 | 0.5584 |
| XLM-R-large | not measured | 0.5708 |

Extra boundary labels, separate layer projections, one translation per epoch and 627 additional sentences gave between 0.5992 and 0.6079. Three heads on one encoder reached 0.6239 on CV but 0.5555 on test (seed 143).

**Takeaway.** EMA and the refined pair selection win all five folds; the other changes win three. ruRoBERTa-large and mDeBERTa-v3-base are close; ruRoBERTa-large is kept. One head is kept instead of three.
