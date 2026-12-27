# 07. Valence and arousal shift, ST2 and ST3: the final system

**Goal.** Correct the constant bias of both valence and arousal in the ensemble of experiment 06.

**Setup.** The votes are those of experiment 06. The mean error of valence and of arousal over matched dev pairs is subtracted from all predictions if it exceeds three standard errors. Constants: valence 0.40, arousal 1.00 (ST2) and 1.05 (ST3).

**Result**, Russian test, cF1 × 100:

| Variant | ST2 | ST3 |
|---|---|---|
| No shift | 60.03 [57.40; 62.60] | 54.61 [51.89; 57.30] |
| Arousal only | 61.97 [59.24; 64.63] | 56.37 [53.56; 59.18] |
| **Valence and arousal** | **63.05 [60.21; 65.77]** | **57.38 [54.47; 60.28]** |
| Gain from the valence shift | +1.08 [+0.79; +1.35] | +1.01 [+0.74; +1.27] |
| PAI, best published result | 57.93 | 55.99 |

- The gain on dev, with the constants estimated without the scored review, is +0.91 and +0.90.
- Gold valence of dev is not lower than that of train (6.73 against 6.58), so the valence constant corrects a bias of the models. On test it also helps because positive aspects are rated lower than in train (mean valence 6.83 against 7.31).
- The VA quality of positive aspects rises from 0.918 to 0.945 and that of negative ones falls from 0.916 to 0.899 (ST2). About 75% of the matched pairs are positive. Dev has only 8 negative matched pairs, too few for a separate constant.
- Perfect categories on the matched pairs would raise ST3 from 57.38 to 63.01 (`upper_bound.json`).

**Takeaway.** On ST2 the whole interval lies above the published result of PAI. On ST3 the estimate is higher, but PAI is within the interval.

Files: `run.py`, `decisions.json`, `metrics.json`, `upper_bound.json`, `predictions/`, [report.md](report.md), figures in [analysis.ipynb](analysis.ipynb).
