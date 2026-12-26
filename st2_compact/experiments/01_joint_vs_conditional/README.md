# 01. Joint or conditional extraction

**Goal.** Compare two ways of linking opinions to aspects.

**Setup.** One frozen ruRoBERTa-large for all schemes. `bio` tags aspects and opinions, then scores every link. `conditional` tags opinions for a given aspect. `marked` also re-encodes the text with brackets around the aspect. `noise` and `jitter` add false aspects and moved boundaries to the training of `conditional`. Two seeds, five folds; test without the VA shift.

**Result**, cF1 × 100 (CSV files store fractions).

| Scheme | CV cF1, seeds 143 / 152 | Mean CV | Mean test |
|---|---:|---:|---:|
| **`bio`: joint, one pass** | 51.90 / 52.70 | **52.30** | **47.02** |
| `marked`: second encoder pass | 51.29 / 51.03 | 51.16 | 44.63 |
| `conditional` | 47.12 / 49.62 | 48.37 | 41.02 |
| `jitter`: false aspects and moved boundaries | 45.14 / 47.85 | 46.5 | not measured |
| `noise`: false aspects | 44.59 / 46.50 | 45.5 | not measured |

With seed 143, replacing BIO decoding by span matrices raises CV from 51.90 to 55.92. A BiLSTM, EMA, stopping by cF1 and a distance loss raise it to 59.44.

**Takeaway.** Explicit link scoring is better and needs one encoder pass. Long opinions are the weak point: with gold aspects given, the best head reaches F1 79 for one-word opinions and 41 for three or more words.
