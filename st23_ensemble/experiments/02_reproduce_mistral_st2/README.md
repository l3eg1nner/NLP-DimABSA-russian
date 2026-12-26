# 02. Reproduction of the published Mistral, ST2

**Goal.** Check the training pipeline: repeat the published Mistral-24B configuration and compare the score.

**Setup.** Mistral-Small-3.2-24B, LoRA r = 64, 5 epochs, train+dev, one seed; 15 answers at temperature 0.8, threshold 8. NVIDIA L4, 3 h 28 min of training, 55 min of sampling.

**Result**, Russian test, cF1 × 100:

| System | cF1 |
|---|---|
| Own training | 56.82 [54.05; 59.59] |
| Published, mean of five inference seeds | 57.45 |
| Own Mistral + published Mistral, 30 answers | 58.01 |
| Own Mistral + published Gemma, 30 answers | 58.87 |

The difference from the published model is −0.63 [−2.12; +0.84].

**Takeaway.** The baseline is reproduced within noise. Adding Gemma improves the own Mistral by 2.04 [+0.64; +3.49]. Most of the gain from voting is reached with five answers. Repairing inexact quotes gives only +0.03.

Files: [train_and_generate.ipynb](train_and_generate.ipynb) (GPU), `analysis.py` → `run/analysis.json`, figures in [analysis.ipynb](analysis.ipynb).
