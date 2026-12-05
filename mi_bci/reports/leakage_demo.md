# Leakage-inflation demonstration (documentation only)

Model: log-variance (8–30 Hz, causal) + shrinkage LDA, 2 s windows, 0.25 s step (87.5 % overlap). DEV recordings only.

| View | Grouped LORO AUROC | Grouped LORO bal.acc | Random 5-fold AUROC (leaky) | Random 5-fold bal.acc (leaky) |
|---|---|---|---|---|
| within_A | 0.630 | 0.528 | 0.734 | 0.549 |
| within_D | 0.841 | 0.732 | 0.863 | 0.750 |
| pooled | 0.673 | 0.541 | 0.739 | 0.568 |

Random window-level splits put near-duplicate overlapping windows of the same trial into train and test, and let the model exploit recording-specific offsets. All project results use grouped (recording-level) splits.

Runtime 2.4 s
