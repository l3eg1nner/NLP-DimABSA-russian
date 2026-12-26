# 05. Two three-seed ensembles

**Goal.** Measure the gain from averaging three seeds and check that it repeats on a second, disjoint set of seeds.

**Setup.** Qwen3-8B, ten corpora (27,947 pairs), 7 epochs, A100. Ensemble A averages seeds 42–44, ensemble B seeds 45–47, with equal weights. The arousal shift is estimated on dev for each ensemble. The model of seed 42 is the final model of experiment 04.

**Result.** Russian corpus, RMSE_VA:

| System | Dev, raw | Test, raw | Test, arousal shift |
|---|---:|---:|---:|
| Single model, mean ± SD of six | 1.1868 ± 0.0158 | 1.3596 ± 0.0123 | |
| Ensemble A | 1.1547 | 1.3266 | **1.1954** |
| Ensemble B | 1.1775 | 1.3325 | **1.2026** |

| Test contrast | Difference | 95% CI |
|---|---:|---:|
| A − mean of its members, raw | −0.030 | [−0.036, −0.025] |
| B − mean of its members, raw | −0.030 | [−0.035, −0.025] |
| A, arousal shift − raw | −0.131 | [−0.164, −0.100] |
| B, arousal shift − raw | −0.130 | [−0.164, −0.097] |
| B − A, arousal shift | +0.007 | [−0.020, +0.032] |

Ukrainian and Tatar translations of the test set, raw (no shift was estimated for them):

| Corpus | Ensemble A | Ensemble B | PAI | TeleAI |
|---|---:|---:|---:|---:|
| Ukrainian | 1.3811 | 1.3722 | 1.1888 | 1.3234 |
| Tatar | 1.6804 | 1.6641 | 1.5294 | 1.7662 |

**Takeaway.** The gain from averaging is stable but small next to the shift. Errors of different seeds correlate at 0.94–0.95 for arousal and 0.86–0.90 for valence, which limits it.

![Error correlations between seeds](analysis/error_correlations.png)

Details: [analysis.ipynb](analysis.ipynb), [metrics.csv](analysis/metrics.csv), [bootstrap.csv](analysis/bootstrap.csv).
