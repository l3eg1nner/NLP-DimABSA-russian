# 07. Weight quantization

**Goal.** Reduce the size of the weight file with a CV loss of at most 0.5 points of cF1.

**Setup.** Final model `botheng`. INT8 uses one scale per matrix row, INT4 one scale per group of 64, 32 or 16 weights. The head, biases and LayerNorm stay in FP32. Features are recomputed with the rounded weights. Three seeds, five folds ([formats.csv](formats.csv)). Without weights, the notebook runs from the saved scores.

**Result**, cF1 × 100 (CSV files store fractions).

| Format | File, MB | CV cF1 | Loss |
|---|---:|---:|---:|
| FP32 | 1,419.5 | 62.42 | |
| INT8 | 358.7 | 62.33 | 0.09 |
| INT4, group 64 | 191.7 | 61.54 | 0.88 |
| INT4, group 32 | 202.7 | 61.67 | 0.75 |
| **INT4, group 16** | **224.8** | **62.11** | **0.31** |

On a 14-block model at 165.8 MB, seven blocks were kept in INT8. Choosing them by attention flow gives 60.07, by measured loss 60.20 and by order 59.62. Attention flow does not correlate with the loss from rounding (Spearman -0.02 over 14 blocks, [flow.csv](flow.csv)).

**Takeaway.** INT4 with groups of 16 makes the file 6.3 times smaller. Matrices are expanded to FP32 when loaded, so parameters still take about 1.42 GB of memory and speed does not change.
