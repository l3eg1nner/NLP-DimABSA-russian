# 04. Missed spans

**Goal.** Find where correct pairs are lost and try to recover long opinions.

**Setup.** Model `rope` with the selection of experiment 03, three seeds, five folds. Each missed gold pair is assigned to the first stage that lost it. Scores of all selection variants are in [candidates.csv](candidates.csv).

**Result.**

| Opinion length | No aspect | No opinion | Below threshold | Overlap | Found |
|---|---:|---:|---:|---:|---:|
| 1 word | 6.7% | 6.4% | 12.3% | 1.0% | 73.6% |
| 2 words | 8.2% | 10.3% | 15.0% | 0.8% | 65.8% |
| 3+ words | 12.8% | 35.4% | 18.9% | 2.6% | 30.3% |

| Change | CV cF1 |
|---|---:|
| Baseline | 0.6152 |
| Span threshold 0.01 instead of 0.1 | 0.6151 |
| Length and nested-span features | 0.6159, 3/5 folds won |
| Additional loss on the second boundary (`local`) | 0.6126 |
| Averaged weights of `rope` and `local` | 0.6145 |
| Selection threshold tuned on inner folds | 0.6142 |

**Takeaway.** A negative result. The wider search raises recall of long opinions among the candidates from 51.8% to 68.3%, but after selection it falls from 30.3% to 28.6%. The baseline is kept, and experiment 05 changes training instead.
