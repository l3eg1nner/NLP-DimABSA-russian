# 03. Mistral and Gemma trained on train only, ST2

**Goal.** Obtain ST2 models that have not seen dev, so that the VA shift can be estimated on it, and measure the variation between training seeds.

**Setup.** Mistral-24B (M0, M1) and Gemma-27B (G0, G1) with training seeds 0 and 1, configuration of experiment 02, train only. Mistral answers 30 times, Gemma 15 times, on dev and test. NVIDIA L4: about 3 h 20 min of training for Mistral (peak 18.4 GiB) and 4 h 28 min for Gemma (20.6 GiB).

**Result**, Russian test, cF1 × 100, 15 answers, case-sensitive vote, no shift:

| Model | Seed 0 | Seed 1 | Mean |
|---|---|---|---|
| Mistral-24B | 57.24 | 55.56 | 56.40 |
| Gemma-27B | 55.86 | 55.49 | 55.68 |

- The two Mistral seeds differ by 1.68 [0.10; 3.26].
- 30 answers of Mistral instead of 15 bring no gain.
- The dev loss is lowest after one or two epochs and then grows. Its effect on cF1 was not measured.
- Dev and test are annotated with lower arousal than train, while the models answer on the scale of train.

**Takeaway.** Differences below 1.5–2 points between single trainings are not treated as improvements. The constant arousal error motivates the shift.

Files: [train_and_generate.ipynb](train_and_generate.ipynb) (GPU), `runs/` (parsed answers, predictions, metrics of every run), `analysis.py` → `analysis.json`, figures in [analysis.ipynb](analysis.ipynb).
