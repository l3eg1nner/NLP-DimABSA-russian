# 09. A single Mistral with both shifts

**Goal.** Measure how much of the result remains without the ensemble.

**Setup.** One Mistral-24B adapter, 15 answers, threshold 8, valence and arousal shift from dev. All values are means of two training seeds. "Four adapters" are the two ST2 and two ST3 Mistral models voting together.

**Result**, Russian test, cF1 × 100, both shifts:

| System | Trainings | Answers | ST2 | ST3 |
|---|---|---|---|---|
| One Mistral, 5 answers | 1 | 5 | 58.90 | 55.83 |
| **One Mistral** | 1 | 15 | **59.33 [56.57; 62.03]** | **56.88 [54.03; 59.70]** |
| One Mistral, four adapters | 4 | 60 | 61.42 | 56.70 |
| Ensemble (07) | 8 | 120 | 63.05 | 57.38 |
| PAI, best published result | | | 57.93 | 55.99 |

- One Mistral minus the ensemble: −3.71 [−5.40; −2.06] on ST2, −0.50 [−2.11; +1.10] on ST3.
- Four adapters minus one: +2.08 [+1.03; +3.21] on ST2, −0.19 [−1.19; +0.87] on ST3.

**Takeaway.** One model is enough for ST3, where the loss is not distinguishable from zero. For ST2 the ensemble is needed. PAI is within the intervals of the single model on both subtasks.

Files: `run.py`, `decisions.json`, `metrics.json`, `predictions/`, [report.md](report.md), figures in [analysis.ipynb](analysis.ipynb).
