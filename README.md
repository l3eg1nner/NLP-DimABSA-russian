# Dimensional Aspect-Based Sentiment Analysis of Russian Restaurant Reviews

Course project on the Russian corpus of [SemEval-2026 Task 3 (DimABSA)](https://github.com/DimABSA/DimABSA2026). Three systems are studied: an 8B language model that scores given aspects, an ensemble of 24B and 27B models that extracts sentiment tuples, and a frozen 355M encoder with a small trained head for the same extraction task. The first two score higher than the best published results on all three subtasks; the compact encoder is one point below the best published result on ST2.

**Authors:** Ilya Peganov, Dmitry Sorochan, Arnak Hovsepyan

**Report: [report/report.pdf](report/report.pdf)**

**Demo: [dmitrys-01-dimabsa-team-ru.hf.space](https://dmitrys-01-dimabsa-team-ru.hf.space)** (in Russian). The compact ST2 encoder runs live on any review text; for the two large systems, which need a GPU, the demo shows stored predictions for selected test sentences.

**Slides: [report/slides.pdf](report/slides.pdf)** (in Russian)

## Task

DimABSA replaces polarity labels with two scores from 1 to 9: valence (V, negative to positive) and arousal (A, calm to excited).

> Кухня радует, а вот обслуживание не очень хорошее.<br>
> *The food is a delight, but the service is not very good.* (training sentence `18253:1_739`)

| Aspect | Opinion | Category | V#A |
|---|---|---|---|
| Кухня (*food*) | радует (*is a delight*) | `FOOD#QUALITY` | 7.2#7.1 |
| обслуживание (*service*) | не очень хорошее (*not very good*) | `SERVICE#GENERAL` | 3.3#6.4 |

- **ST1**: text and aspects → V and A. Metric: RMSE over both axes, lower is better.
- **ST2**: text → (aspect, opinion, V#A) triplets. Metric: continuous F1 (cF1), higher is better. A tuple counts only if its text fields match exactly; its contribution falls with the V–A distance.
- **ST3**: as ST2, with the category.

## Results

Russian test set, official scorer, 95% bootstrap intervals over reviews in brackets, cF1 × 100.

| System | ST1, RMSE ↓ | ST2, cF1 ↑ | ST3, cF1 ↑ |
|---|---|---|---|
| PAI, best published | 1.219 | 57.93 | 55.99 |
| Qwen3-8B regression, two three-seed ensembles | 1.179 [1.099, 1.258] and 1.186 [1.103, 1.265], mean **1.182** | – | – |
| Mistral-24B + Gemma-27B, eight adapters | – | **63.05** [60.21, 65.77] | **57.38** [54.47, 60.28] |
| Compact encoder, 354.9M parameters (0.55M trained) | – | 56.93 [54.48, 59.23] | – |

On ST2 the whole interval of the ensemble lies above the PAI score. On ST1 and ST3 the PAI score lies within our intervals. The predictions of PAI are not public, so a paired test is not possible. The intervals do not cover the variation between training runs or the choice among experiments scored on test.

## Directions

| Direction | Author | Method | Main finding |
|---|---|---|---|
| [st1_regression](st1_regression/README.md), ST1 | Arnak Hovsepyan | Qwen3-8B with LoRA and a two-output regression head, trained on ten corpora, mean of three seeds | Lower error than the best published system, with a backbone four times smaller (8B against 32B) |
| [st23_ensemble](st23_ensemble/README.md), ST2 and ST3 | Ilya Peganov | LoRA-tuned Mistral-24B and Gemma-27B, 15 sampled answers per adapter, majority vote over 120 answers | Voting across trainings and model families adds 3.6 points on ST2; ST3 is limited by the category |
| [st2_compact](st2_compact/README.md), ST2 | Dmitry Sorochan | Frozen ruRoBERTa-large with a trained span, link and score head, pair selection by logistic regression | One point below PAI with about 70 times fewer parameters than Mistral-24B; long opinions are the main weakness |

**Shared step: VA shift.** All models overestimate valence and arousal on dev, so the mean error per axis, estimated on dev, is subtracted from the predictions if it exceeds three standard errors; this lowers RMSE by 0.15 and adds about 3 points of cF1. Positive aspects gain in every system, while the effect on negative ones differs: the arousal constant hurts them on ST1, the valence constant hurts them in the ST2/ST3 ensemble, and both constants help in the compact encoder.

## Quick start

The final numbers are recomputed from saved predictions, without a GPU. Python 3.12 is needed for `st1_regression` and `st2_compact`, Python 3.10 for `st23_ensemble`. Run everything from the repository root, starting with the official data and scorer:

```bash
[ -d external/DimABSA2026 ] || git clone https://github.com/DimABSA/DimABSA2026 external/DimABSA2026
git -C external/DimABSA2026 checkout --detach bdc93be1224106ae7d3eb95739c02a76ed4ae8a1
```

Then one command per direction, each with its own environment:

```bash
# Direction 1, about two minutes. Expected: ensembles 1.1790 and 1.1858, mean 1.1824
(cd st1_regression && python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt &&
 PYTHONPATH=src .venv/bin/python -m dimabsa.final_table)

# Direction 2, under a minute. Expected: 63.05 on ST2 and 57.38 on ST3
(cd st23_ensemble && python3.10 -m venv .venv && .venv/bin/pip install -r requirements.txt &&
 .venv/bin/python experiments/07_valence_and_arousal_shift_st2_st3/run.py test)

# Direction 3, a few minutes. Expected: fp32, rus dev_va, mean 0.5693. The first pip command selects the CPU build of PyTorch
(cd st2_compact && python3.12 -m venv .venv &&
 .venv/bin/pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu &&
 .venv/bin/pip install -r requirements.txt && PYTHONPATH=src .venv/bin/python -m compact_encoder.recompute)
```

Tests, notebooks and full training are described in the README of each direction.

The report is built with TeX Live: `cd report && latexmk -pdf main.tex` writes `main.pdf`; `report.pdf` is a copy of it.
Figure 2 is redrawn from saved predictions in the environment of direction 1 (the tracked figure files are overwritten): `st1_regression/.venv/bin/python report/figures/va_by_polarity.py st1_regression st23_ensemble st2_compact external/DimABSA2026`.

## Repository structure

```
report/            report (PDF, LaTeX source, figures), slides
st1_regression/    direction 1
st23_ensemble/     direction 2
st2_compact/       direction 3
LICENSE            MIT License, code only
```

Each direction contains `src/`, `tests/`, requirements files and `experiments/NN_name/`, one folder per experiment with a short README, configuration, metrics and predictions. Experiments with negative results are included.

## Data, weights and license

The DimABSA data may be used for research only and must not be redistributed, so the repository contains no corpus files. Prediction files hold sentence ids, extracted spans and scores. Model weights are not stored in git.

The code is released under the [MIT License](LICENSE). The license does not cover the DimABSA data or the corpus excerpts (example sentences, extracted spans, aspect terms) in prediction files, notebooks and documents. These remain under the terms of the DimABSA organizers: research use only, no redistribution. Base models keep their own licenses.

## References

- Task paper: Yu et al. (2026). [SemEval-2026 Task 3: Dimensional Aspect-Based Sentiment Analysis (DimABSA)](https://aclanthology.org/2026.semeval-1.452/).
- Dataset paper: Lee et al. (2026). [DimABSA: Building Multilingual and Multidomain Datasets for Dimensional Aspect-Based Sentiment Analysis](https://aclanthology.org/2026.acl-long.1881/).
- Published systems, including PAI: see the [report](report/report.pdf).
