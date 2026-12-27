# ST2 with a compact encoder

## Task and result

Subtask 2 of DimABSA (SemEval-2026 Task 3), Russian restaurant reviews. The input is a sentence, the output is a set of triplets: aspect, opinion, and a valence-arousal score (VA, both from 1 to 9). A pair counts only if both spans match exactly; a matched pair contributes `1 - distance(VA) / sqrt(128)`. The metric is continuous F1 (cF1), reported here × 100; CSV files, notebooks and program output store cF1 as a fraction.

This direction tests how far a single frozen encoder with a small trainable head can go. The system has 354.9M parameters, of which 546,291 are trained, and processes a sentence in one pass. On the Russian test (630 sentences, 1,310 pairs) it reaches **56.93 ± 0.52 cF1** (mean ± SD of three single models), 95% CI over reviews [54.48, 59.23]. This is 1 point below the best published result.

**Demo:** [dmitrys-01-dimabsa-team-ru.hf.space](https://dmitrys-01-dimabsa-team-ru.hf.space) (in Russian) runs the compact model on any review text of up to 600 characters.

## Method

1. **Features.** Frozen [ruRoBERTa-large](https://huggingface.co/ai-forever/ruRoberta-large). Subtokens of layers 6, 10, 14, 18, 21 and 24 are averaged into words and combined with trained layer weights.
2. **Head.** Projection to 192 features and a BiLSTM. Two span matrices with rotary positions (RoPE) score all (first word, last word) pairs for aspects and opinions. An MLP scores aspect-opinion links, a linear layer predicts VA. BIO tagging is an auxiliary loss, and the VA loss is the Euclidean distance used by the metric.
3. **Training.** Russian train data, its Ukrainian and Tatar translations (without two that coincide with dev or test sentences), and 1,243 English restaurant sentences. Whole layers (p = 0.25) and whole words (p = 0.1) are masked. Weights are averaged over epochs (EMA). In code this variant is called `botheng`.
4. **Pair selection.** Logistic regression over the logits of the aspect, opinion and link scores, competing spans and distance, fitted on out-of-fold predictions. Threshold 0.30; an empty answer is allowed.
5. **VA shift.** The mean signed error of V and A on exactly matched dev pairs is subtracted if it exceeds three standard errors. It is estimated per seed and language and does not change the spans. For seed 143 on Russian the valence error does not pass this rule, so only arousal is corrected.

Model choices are based on five folds grouped by review, with seeds 143, 152 and 167.

## Results

| System, Russian test | Parameters | cF1 × 100 |
|---|---:|---:|
| PAI (best published) | undisclosed | 57.93 |
| nchellwig, Mistral, 15 samples (post-deadline) | 24B | 57.45 |
| **This work, FP32** | **354.9M** | **56.93 ± 0.52** |
| This work, 4-bit weight file | 354.9M | 56.79 ± 0.69 |
| nchellwig, Gemma-3, 15 samples | 27B | 56.40 |
| Habib, three encoders | not stated | 54.92 |

Contribution of the main steps on cross-validation, without the VA shift:

| Step | CV cF1 × 100 |
|---|---:|
| BIO tagging and link classifier (two seeds) | 52.30 |
| + BiLSTM, span matrices, EMA, translations, RoPE | 60.88 |
| + logits in pair selection, empty answer allowed | 61.52 |
| + layer and word masking, English reviews | 62.42 |

Effect of the VA shift on test: 54.26 without it, 55.94 with the arousal shift only, 56.93 with both. Both constants help positive and negative aspects: the mean VA distance on matched pairs falls from 1.23 to 0.66 for gold valence of 5 and above and from 1.93 to 1.70 below 5.

Limitations:

- The differences from all published systems in the table lie within the confidence interval. A paired comparison would need their predictions.
- Recall is only 22% for opinions of three or more words (70% for one word). Span boundaries are the main source of error.
- The variant without word masking (`layereng`) scores higher on test (57.52) but was not chosen, since CV favours `botheng` (62.42 against 62.01).
- 4-bit storage reduces the file from 1,419.5 to 224.8 MB, not the memory at inference: weights are expanded to FP32 when loaded.
- The test set was scored for many configurations, all listed in [test_scores.csv](experiments/08_final_test/test_scores.csv). The interval does not account for this.

## Experiments

CV is the mean cF1 over five folds without the VA shift.

| No. | What changed | Outcome |
|---|---|---|
| [00](experiments/00_eda/README.md) | Data analysis and folds | Dev has longer opinions and lower arousal than train |
| [01](experiments/01_joint_vs_conditional/README.md) | Joint link scoring or opinion tagging given the aspect | Joint is better: CV 52.30 against 51.16 |
| [02](experiments/02_encoders_and_training/README.md) | Loss, EMA, translations, RoPE, four encoders | EMA wins all folds; CV 60.88 |
| [03](experiments/03_pair_selection/README.md) | Which pairs to return | CV 61.52 with unchanged network weights |
| [04](experiments/04_missed_spans/README.md) | Wider span search, boundary loss | No stable gain |
| [05](experiments/05_masking_and_transfer/README.md) | Masking, more training languages | CV 62.42, final model |
| [06](experiments/06_depth_distillation/README.md) | 14 of 24 encoder blocks | 1.6 times faster, 228.9M parameters, test 54.21 |
| [07](experiments/07_weight_quantization/README.md) | 8-bit and 4-bit weights | File 6.3 times smaller, CV loss 0.31 points |
| [08](experiments/08_final_test/README.md) | Final test, VA shift, errors | 56.93, shift adds 2.7 points |

## Reproduce

Python 3.12 or newer. All commands run from `st2_compact/`. The official data and scorer are expected in `<repo root>/external/DimABSA2026`; the clone command is in the [root README](../README.md#quick-start).

**Without training, from saved predictions.** `setup` verifies the data and the scorer and downloads missing files. `recompute` runs the official scorer on every prediction file and takes a few minutes.

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu  # optional: CPU build, avoids the CUDA packages
pip install -r requirements.txt
export PYTHONPATH=src
python -m compact_encoder.setup
python -m compact_encoder.recompute
python -m unittest discover -s tests
jupyter nbconvert --to notebook --execute --output-dir /tmp experiments/08_final_test/08_final_test.ipynb
```

Notebooks 00, 07 and 08 run without weights. Notebooks 01-06 keep their recorded outputs: running them trains the missing models. Six tests need trained weights and are skipped without them.

**Full training.** The first command trains `botheng` on all folds and on the full train set. The second compares weight formats, estimates the shifts, scores the test and exports the models to `outputs/`. The reported runs used CPU with these thread settings; other settings may move a pair across the threshold.

```bash
pip install -r requirements-train.txt
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -c "from compact_encoder.train import run, SEEDS; run('botheng', SEEDS, final=True, device='cpu')"
OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 python -m compact_encoder.final
python -m compact_encoder.infer outputs/model "Суп холодный, а пирог вкусный." --lang rus
```

Model weights are not stored in git.

## Layout

```
src/compact_encoder/
    data.py, setup.py            corpus, folds, download and hash check
    features.py, spans.py        frozen word features, span matrices
    model.py, conditional.py     joint head, conditional variants of experiment 01
    train.py, validation.py      training, cross-validation, pair selection
    metrics.py                   cF1, VA shift, bootstrap, official scorer
    final.py, infer.py           weight formats, final test, export, inference
    recompute.py                 test results from saved predictions
tests/                           data, training, packing and prediction checks
experiments/NN_name/             README, notebook, scores; predictions in 08
```
