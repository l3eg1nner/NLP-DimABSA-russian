# 01. Joint or conditional extraction

**Goal.** Compare two ways of linking opinions to aspects.

**Setup.** One frozen ruRoBERTa-large for all schemes. `bio` tags aspects and opinions, then scores every link. `conditional` tags opinions for a given aspect. `marked` also re-encodes the text with brackets around the aspect. `noise` and `jitter` add false aspects and moved boundaries to the training of `conditional`. Two seeds, five folds; test without the VA shift.

**Result.**

| Scheme | CV cF1, seeds 143 / 152 | Mean CV | Mean test |
|---|---:|---:|---:|
| **`bio`: joint, one pass** | 0.5190 / 0.5270 | **0.5230** | **0.4702** |
| `marked`: second encoder pass | 0.5129 / 0.5103 | 0.5116 | 0.4463 |
| `conditional` | 0.4712 / 0.4962 | 0.4837 | 0.4102 |
| `jitter`: false aspects and moved boundaries | 0.4514 / 0.4785 | 0.465 | not measured |
| `noise`: false aspects | 0.4459 / 0.4650 | 0.455 | not measured |

With seed 143, replacing BIO decoding by span matrices raises CV from 0.5190 to 0.5592. A BiLSTM, EMA, stopping by cF1 and a distance loss raise it to 0.5944.

**Takeaway.** Explicit link scoring is better and needs one encoder pass. Long opinions are the weak point: with gold aspects given, the best head reaches F1 0.79 for one-word opinions and 0.41 for three or more words.
