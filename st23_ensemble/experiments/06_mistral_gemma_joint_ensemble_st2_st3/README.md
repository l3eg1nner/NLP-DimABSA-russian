# 06. Joint voting of eight models, ST2 and ST3

**Goal.** Use all eight trainings for both subtasks: an ST3 answer without the category is an ST2 answer.

**Setup.** 120 answers per sentence: 60 from the ST2 models of experiment 03 and 60 from the ST3 models of experiment 05. A pair needs at least 61 votes. The ST3 category is the most frequent one among the ST3 votes. Arousal shift from dev.

**Result**, Russian test, cF1 × 100:

| System | ST2 | ST3 |
|---|---|---|
| Mistral + Gemma pair (04, 05) | 60.84 | 56.21 |
| **All eight, arousal shift** | **61.97 [59.24; 64.63]** | **56.37 [53.56; 59.18]** |
| Gain | +1.13 [+0.30; +1.97] | +0.16 [−0.60; +0.94] |

- The ST2 score grows with the number of trainings and saturates: 60.85 with two models, 61.48 with four, 61.74 with six, 61.97 with eight (averages over all balanced combinations).
- With equal numbers of votes, replacing half of the ST2 models by ST3 models changes nothing: +0.08 [−0.69; +0.87].
- On ST3 the category is correct for 90.9% of the matched pairs. Perfect categories would give 61.92 (63.01 after the valence shift of experiment 07).
- The vote share ranks pairs well: 87% are correct with 111–120 votes, 40% with 61–70.

**Takeaway.** More trainings help on ST2. ST3 is limited by the category.

Files: `run.py`, `decisions.json`, `metrics.json`, `predictions/`, [report.md](report.md), figures in [analysis.ipynb](analysis.ipynb).
