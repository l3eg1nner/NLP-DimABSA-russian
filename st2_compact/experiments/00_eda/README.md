# 00. Data analysis

**Goal.** Describe the Russian corpus, find differences between train and dev, and define the folds.

**Setup.** Train and dev of subtask 2. One sentence with an invalid score (A = 16.5) is removed. Two translations whose text coincides with a dev or test sentence are excluded from training.

**Result.**

| Split | Reviews | Sentences | Pairs | Multiword opinions | Mean V | Mean A |
|---|---:|---:|---:|---:|---:|---:|
| Train | 199 | 1,239 | 2,486 | 48.6% | 6.58 | 6.86 |
| Dev | 43 | 48 | 102 | 63.7% | 6.73 | 6.29 |

Reviews that share a sentence are merged, which gives 198 groups. Five folds are built over the groups and stratified by the number of pairs. Translations follow the fold of the original.

**Takeaway.** Dev has longer opinions and lower arousal. Span quality is therefore reported by opinion length, and the VA shift is estimated from model errors on dev rather than from the difference of means.
