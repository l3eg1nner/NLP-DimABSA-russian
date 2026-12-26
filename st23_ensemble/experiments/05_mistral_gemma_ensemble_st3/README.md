# 05. Mistral + Gemma ensemble, ST3

**Goal.** Apply the system of experiment 04 to ST3, where a tuple also needs the correct category.

**Setup.** Four new trainings on ST3 train (M0, M1, G0, G1), 15 answers each on dev and test. Two pairs, threshold 16, voting for the triple (aspect, category, opinion), arousal shift from dev. NVIDIA A100 40 GB: 51 min of training for Mistral, 67 min for Gemma.

**Result**, Russian test, cF1 × 100:

| System | No shift | Arousal shift |
|---|---|---|
| **Main: mean of two pairs** | 54.38 [51.73; 57.02] | **56.21 [53.42; 58.96]** |
| PAI / PALI, published | 55.99 / 54.96 | |

- Gain over one Mistral without a shift: +0.54 [−0.83; +1.88]. Gain from the arousal shift: +1.83 [+1.50; +2.10].
- Gemma alone is 4 points behind Mistral on ST3: it finds fewer correct pairs and makes more category errors.
- Category errors explain 4.3 of the 4.6 points between the ST2 and ST3 scores. The most frequent one is a drink annotated as FOOD#QUALITY and predicted as DRINKS#QUALITY; part of these errors looks like inconsistent annotation.

**Takeaway.** The second model does not give a proven gain on ST3; the arousal shift does. The system is at the level of the best published result.

Files: [train_and_generate.ipynb](train_and_generate.ipynb) (GPU), `runs/`, `run.py`, [report.md](report.md), figures in [analysis.ipynb](analysis.ipynb).
