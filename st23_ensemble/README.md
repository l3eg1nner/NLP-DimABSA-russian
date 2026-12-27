# ST2/ST3: ensembles of LoRA-tuned LLMs

## Task and result

SemEval-2026 Task 3 (DimABSA), Russian restaurant reviews. ST2 extracts (aspect, opinion, valence–arousal) triplets, ST3 adds the aspect category. The metric is continuous F1 (cF1): a tuple counts only if its text fields and category match gold, and its contribution decreases with the valence–arousal (VA) distance.

The ensemble reaches **63.05 cF1 on ST2 and 57.38 on ST3**, against 57.93 and 55.99 for the best published system (PAI).

## Method

1. **Models.** Mistral-Small-3.2-24B and Gemma-3-27B in 4 bits.
2. **Training.** LoRA (r = 64, α = 16), 5 epochs, learning rate 2e-4, batch 16, on train only. Two models × two subtasks × two seeds give eight adapters.
3. **Sampling.** Each adapter answers every sentence 15 times at temperature 0.8, 120 answers in total. Tuples whose spans do not occur verbatim in the sentence and repeated tuples are dropped.
4. **Voting.** An (aspect, opinion) pair is kept if at least 61 of the 120 answers contain it; valence and arousal are averaged over these answers. For ST3 the category is the most frequent one among the votes of the four ST3 adapters.
5. **VA shift.** Arousal is annotated lower in dev and test than in train, and on matched dev pairs the models overestimate both arousal and valence. Constant offsets estimated on dev are subtracted: 0.40 for valence, and 1.00 (ST2) or 1.05 (ST3) for arousal. An offset is applied only if it exceeds three standard errors.

## Results

Russian test set, 630 sentences, 1,310 tuples. cF1 × 100, official evaluator, 95% bootstrap intervals over reviews.

| System | ST2 | ST3 |
|---|---|---|
| PAI, best published result | 57.93 | 55.99 |
| PALI, second on ST3 | – | 54.96 |
| nchellwig (Hellwig et al., 2026), Mistral-24B, the starting point | 57.45 | 52.87 |
| One Mistral-24B, both shifts (mean of two seeds) | 59.33 [56.57; 62.03] | 56.88 [54.03; 59.70] |
| Ensemble, arousal shift only | 61.97 [59.24; 64.63] | 56.37 [53.56; 59.18] |
| **Ensemble, both shifts** | **63.05 [60.21; 65.77]** | **57.38 [54.47; 60.28]** |

![Comparison with the best published results](figures/comparison_with_leader.png)

On ST2 the gain comes from voting and from the shifts, on ST3 almost only from the shifts:

![cF1 by assembly step](figures/ablation_steps.png)

**Limitations**

- On ST3 PAI lies within the interval. The predictions of PAI are not public, so no paired comparison is possible. Its models for ST2 and ST3 are not disclosed, so system sizes cannot be compared.
- The intervals do not cover the variation between trainings: two seeds of the same Mistral configuration differ by about 1.7 points on ST2.
- The valence shift improves positive aspects (about 75% of the matched pairs) and hurts negative ones: VA quality (1 − distance / √128) 0.918 → 0.945 and 0.916 → 0.899 on ST2. The arousal shift does not hurt negative aspects (0.911 → 0.916).
- Dev has only 48 sentences. The test labels are public, and every experiment except 08 was scored on test. Thresholds and shift constants were not fitted on test, but Mistral was chosen as the base model from the test results published by nchellwig.

## Experiments

cF1 on test. M is Mistral, G is Gemma.

| No. | What changed | Outcome |
|---|---|---|
| [01](experiments/01_published_outputs/README.md) | Published answers of nchellwig: re-scoring, arousal shift, M + G voting | Published numbers reproduced; M + G 60.06 on ST2 and 53.94 on ST3 without a shift |
| [02](experiments/02_reproduce_mistral_st2/README.md) | Own training of the published Mistral configuration, train+dev | ST2 56.82 against 57.45, within the interval |
| [03](experiments/03_mistral_gemma_train_only_st2/README.md) | M and G on train only, two seeds each | ST2 55.49–57.24; 30 answers are not better than 15 |
| [04](experiments/04_mistral_gemma_ensemble_st2/README.md) | M + G voting and arousal shift, ST2 | 60.84 |
| [05](experiments/05_mistral_gemma_ensemble_st3/README.md) | The same on ST3 with new trainings | 56.21; the second model adds almost nothing |
| [06](experiments/06_mistral_gemma_joint_ensemble_st2_st3/README.md) | Joint voting of the eight ST2 and ST3 models | 61.97 and 56.37 |
| [07](experiments/07_valence_and_arousal_shift_st2_st3/README.md) | Shift of both valence and arousal | **63.05 and 57.38, the final system** |
| [08](experiments/08_span_boundaries_vote_st2_st3/README.md) | Voting rules for span boundaries | No reliable gain on dev, not measured on test |
| [09](experiments/09_single_mistral_st2_st3/README.md) | One Mistral with both shifts | 59.33 and 56.88 |

## Reproduce

Run from `st23_ensemble/` with Python 3.10. The official data and scorer are expected in `<repo root>/external/DimABSA2026`; the clone command is in the [root README](../README.md#quick-start).

```bash
python3.10 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

**Without a GPU**, from the saved answers of the models:

```bash
python experiments/07_valence_and_arousal_shift_st2_st3/run.py dev    # shift constants, decisions.json
python experiments/07_valence_and_arousal_shift_st2_st3/run.py test   # final numbers, metrics.json and report.md
python figures/make_figures.py
python -m pytest tests                                                  # 8 to 15 minutes
```

Both steps of experiment 07 take under a minute. Experiments 04, 05, 06 and 09 are run in the same way; `run.py test` of 06 is the slowest of them, about 13 minutes.

Experiments 01 (`run.py`, about 17 minutes), 02 and 03 (`analysis.py`) and some tests also need the published answers of nchellwig (about 2.3 GB); without them these tests are skipped:

```bash
[ -d ../external/nchellwig-dimabsa ] || git clone https://github.com/NilsHellwig/nchellwig-dimabsa ../external/nchellwig-dimabsa
git -C ../external/nchellwig-dimabsa checkout 069f626bcff409f58dde23fd252237aa9cf27255
```

Tests of training, answer generation and prompts (`tests/llm_sft/`) also need `torch`, `transformers` and `peft`, which are not in `requirements.txt`; without them these tests are skipped. Tests of process supervision need Linux (`/proc`, `prctl`) and are skipped on other systems.

**Full training** runs in Google Colab: `train_and_generate.ipynb` in [02](experiments/02_reproduce_mistral_st2/train_and_generate.ipynb), [03](experiments/03_mistral_gemma_train_only_st2/train_and_generate.ipynb) and [05](experiments/05_mistral_gemma_ensemble_st3/train_and_generate.ipynb). The notebooks install `requirements-train.txt` and save checkpoints to Yandex Disk with the token from the Colab secret `YANDEX_DISK_TOKEN`. The four ST2 trainings took 15.6 h on L4 and the four ST3 trainings 3.9 h on A100 40 GB, sampling not included. The adapters are not stored in git.

## Layout

```
src/dimabsa/      data, voting, VA shift, official evaluator, bootstrap
src/llm_sft/      LoRA training (Unsloth), sampling (vLLM), answer parsing
src/plots.py      figures
experiments/      one folder per experiment: README, code or notebook, configuration, metrics, predictions
figures/          figures of this page and the script that draws them
tests/            tests of the code and of the saved results
```

`runs/` in experiments 03 and 05 hold the parsed answers used for voting; `report.md` files are tables generated by `run.py`.
