# 04. Mistral + Gemma ensemble, ST2

**Goal.** Measure joint voting of two different models and the arousal shift with own models.

**Setup.** Answers of experiment 03. The main system is the mean of the pairs M0+G0 and M1+G1: 15 + 15 answers, threshold 16. The arousal constant is estimated on dev for each system.

**Result**, Russian test, cF1 × 100:

| System | No shift | Arousal shift |
|---|---|---|
| **Main: mean of two pairs** | 58.97 [56.43; 61.50] | **60.84 [58.16; 63.42]** |
| PAI, best published result | 57.93 | |

- Gain over one Mistral without a shift: +2.58 [+1.11; +4.03].
- Gain over two Mistral models with the same number of answers, with the shift: +1.49 [−0.05; +2.99].
- Gain from the arousal shift: +1.87 [+1.56; +2.09].

**Takeaway.** The mixture gains mainly in precision. The whole interval of the main system lies above the published result of PAI.

Files: `run.py` (`dev` writes `decisions.json`, `test` writes `metrics.json`, `predictions/` and [report.md](report.md)), figures in [analysis.ipynb](analysis.ipynb).
