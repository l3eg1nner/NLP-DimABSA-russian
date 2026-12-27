# ST1: valence-arousal regression with an LLM

## Task and result

Subtask 1 of DimABSA (SemEval-2026 Task 3), Russian restaurant reviews. The input is a sentence and an aspect term, the output is a valence and an arousal score, both from 1 to 9. The metric is RMSE_VA = sqrt(RMSE_V² + RMSE_A²), lower is better.

The system is Qwen3-8B with LoRA and a two-output regression head. Three seeds are averaged and two constants estimated on dev are subtracted. On the Russian test set (1,637 pairs, 201 reviews) two disjoint three-seed ensembles reach **1.1790** and **1.1858**, mean **1.182**. Both values are lower (better) than the best published result, 1.2190 by PAI with Qwen3-32B. The PAI value lies inside the 95% intervals of both ensembles.

## Method

1. **Model.** Input `[ASPECT] … [/ASPECT]\n[TEXT] … [/TEXT]`, at most 128 tokens. Mean pooling over tokens, dropout 0.1, a linear layer with two outputs, `1 + 8 · sigmoid`. LoRA (rank 16, alpha 32) on the attention projections. 15.3M parameters are trained.
2. **Training.** Smooth L1 loss (beta 0.5), AdamW, learning rates 1e-4 (LoRA) and 1e-3 (head), batch 32, 7 epochs. All ten Track A corpora are used.
3. **Data preparation.** Repeated annotations of one (sentence, aspect) pair are averaged. One Russian sentence with an invalid arousal of 16.5 and its translations are removed. Training pairs whose review id or exact text also occurs in dev or test are removed: 34,100 → 27,947 pairs. Most of them come from the Chinese laptop and finance corpora, where review ids recur between splits.
4. **Ensemble.** Predictions of three seeds are averaged. The adapters share one backbone; inference takes three passes.
5. **VA shift.** For each axis the mean error (prediction − gold) on the two Russian dev sets (165 pairs) is subtracted if it exceeds three standard errors, estimated by a bootstrap over reviews. The constants are about 0.67 for arousal and 0.21 for valence. Mean gold arousal is 6.87 in train and 6.23–6.26 in dev, so models trained on train overestimate it. Mean gold valence does not differ (6.58 in train, 6.56 in dev): the valence constant corrects a bias of the models.

The model design follows [TeleAI](https://github.com/yanzhou06/SemEval-2026-Task3-subtask1-code). Backbone and data composition were selected by cross-validation on training folds grouped by review.

## Results

| System, Russian test | Model | RMSE_VA | 95% CI |
|---|---|---:|---:|
| TeleAI (second published) | Qwen2.5-7B | 1.2456 | |
| PAI (best published) | Qwen3-32B | 1.2190 | |
| Single model, mean of six seeds | Qwen3-8B | 1.2161 ± 0.0079 (SD) | |
| **Ensemble A**, seeds 42–44 | 3 × Qwen3-8B | **1.1790** | [1.099, 1.258] |
| **Ensemble B**, seeds 45–47 | 3 × Qwen3-8B | **1.1858** | [1.103, 1.265] |

Contribution of the VA shift:

| | No shift | Arousal | Arousal and valence |
|---|---:|---:|---:|
| Single model, mean of six | 1.3596 | 1.2323 | 1.2161 |
| Ensemble A | 1.3266 | 1.1954 | 1.1790 |
| Ensemble B | 1.3325 | 1.2026 | 1.1858 |

Intervals are percentile intervals over 4,000 resamples of reviews with fixed models and constants. All values are in [final_results.csv](experiments/final_results.csv).

Limitations:

- Without the shift the ensembles score about 1.33, worse than both published systems. The advantage depends on the bias of the models being similar on dev and test.
- The arousal constant hurts negative aspects, the valence constant helps them. For gold valence below 4 (291 pairs), RMSE_VA of ensemble A is 1.537 without a shift, 1.746 with the arousal shift and 1.679 with both. For valence of 6 and above (1,244 pairs) the two shifts together lower it from 1.113 to 0.918.
- The predictions of PAI are not public, so a paired comparison is not possible.
- The gain is specific to Russian. On the Ukrainian and Tatar translations the ensembles, without a shift, score 1.38/1.37 and 1.68/1.66 (A/B). PAI reports 1.189 and 1.529.
- Every variant listed here was scored on the test set. The intervals do not account for this.

## Experiments

| No. | What changed | Outcome (Russian test unless stated) |
|---|---|---|
| [01](experiments/01_teleai_baseline/README.md) | TeleAI-style baseline, Qwen2.5-7B | 1.3580, with arousal shift 1.2289 |
| [02](experiments/02_arousal_calibration/README.md) | Linear map, Sinkhorn transport, arousal shift | Shift is best; Sinkhorn gives no gain |
| [03](experiments/03_backbone_comparison/README.md) | Qwen2.5-7B or Qwen3-8B | Qwen3-8B wins 5 of 5 folds: CV 1.021 against 1.095 |
| [04](experiments/04_data_composition/README.md) | Ten corpora or three restaurant translations | Ten corpora win 2 of 2 folds: CV 0.999 against 1.074 |
| [05](experiments/05_final_ensemble/README.md) | Two three-seed ensembles, arousal shift | 1.1954 and 1.2026 |
| [06](experiments/06_arousal_valence_calibration/README.md) | Valence shift added | **1.1790 and 1.1858** |

## Reproduce

Python 3.12. All commands run from `st1_regression/`. The official data and scorer are expected in `<repo root>/external/DimABSA2026`; the clone command is in the [root README](../README.md#quick-start).

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
```

**Without a GPU, from saved predictions.** One command (about two minutes) recomputes the final table with the official scorer, compares it with the recorded metrics and writes `experiments/final_results.csv`:

```bash
python -m dimabsa.final_table
```

Tests, and the analysis notebook of any experiment:

```bash
python -m pytest tests
jupyter execute --output /tmp/analysis_06.ipynb experiments/06_arousal_valence_calibration/analysis.ipynb
```

The shift constants are read from [selection.json](experiments/06_arousal_valence_calibration/runs/qwen_rus-restaurant_st1_arousal_valence/selection.json) and are not re-estimated: model outputs for the second dev set (84 of the 165 pairs) are not included in the repository, only the constants fitted with them. The bias on the first dev set (81 pairs) can be recomputed from the saved `dev_raw.jsonl` files.

`tests/test_training.py` checks training, resuming and the full protocol on a tiny random model. It is skipped unless `torch` (a CPU build is enough) and `requirements-train.txt` are installed. The full suite takes about 5 minutes. The test of the stage supervisor needs Linux (`/proc`, `prctl`) and is skipped on other systems.

**Full training.** Run `experiments/NN_*/notebook.ipynb` in Google Colab in the order 01–06. Experiments 01 and 03–05 need a GPU, 02 and 06 a CPU. Checkpoints and results are stored on Yandex Disk, which requires the Colab secret `YANDEX_DISK_TOKEN`. Recorded training time: 7.6 h on L4 for experiment 01; 6.3, 2.7 and about 8.7 h on A100 for 03, 04 and 05 (1.5 h per final model).

Adapter weights are not stored in git; their checksums are in [adapters.json](experiments/05_final_ensemble/runs/qwen_rus-restaurant_st1_ensemble_seeds42-47/adapters.json).

## Layout

```
src/dimabsa/
    data.py                 corpora, data preparation, folds
    shift.py                VA shift, linear map, Sinkhorn transport
    evaluate.py             RMSE and the official scorer
    result_analysis.py      tables and figures of the analysis notebooks
    final_table.py          final results from saved predictions
src/llm_sft/                model, training, experiment protocol, Colab runner
src/yadisk_store.py         artifact storage on Yandex Disk
tests/
experiments/NN_name/
    README.md               goal, setup, result, takeaway
    notebook.ipynb          Colab launch notebook
    analysis.ipynb          CPU analysis, writes analysis/
    config.json             stage configuration
    runs/<run id>/          resolved config, selection, metrics, predictions
```

The `artifact` field in `metrics/*.json` points to the prediction file. If two experiments produced identical predictions, the file is stored once. Prediction files contain ids, aspect terms and scores, not the review texts.
