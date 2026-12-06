# Controlled XGBoost ablation study

Seed 42 is the primary split. Each row below uses its own frozen 5% internal-validation FPR cutoff, except the explicitly identified production ensemble. The binary phishing score of the winning component permits an additional research cutoff for the ensemble. The shipped XGBoost and the newly fitted A baseline are distinct estimators. P is precision and R is phishing recall.

| Model | Configuration | Phresh P | Phresh R | Phresh FPR | Nov P | Nov R | Nov FPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 13, unweighted | 70.26% | 77.57% | 27.24% | 52.28% | 88.06% | 48.31% |
| B | 25, unweighted | 72.81% | 81.26% | 25.17% | 52.35% | 94.94% | 51.92% |
| C | 13, weighted | 68.82% | 75.15% | 28.24% | 54.86% | 87.83% | 43.42% |
| D | 25, weighted | 72.01% | 76.67% | 24.71% | 54.38% | 94.23% | 47.51% |
| E | 24, weighted, no is_https | 69.48% | 79.95% | 29.14% | 57.14% | 94.31% | 42.52% |
| candidate | historical | 72.01% | 76.67% | 24.71% | 54.38% | 94.23% | 47.51% |
| XGBoost | historical | 86.35% | 63.65% | 8.35% | 53.18% | 60.08% | 31.78% |
| SVM | historical | 79.53% | 36.97% | 7.89% | 54.62% | 48.62% | 24.28% |
| LR | historical | 79.53% | 36.32% | 7.75% | 54.44% | 47.98% | 24.13% |
| ensemble | historical | 85.87% | 57.69% | 7.87% | 53.37% | 55.65% | 29.22% |
| ensemble (production) | historical | 84.17% | 61.34% | 9.57% | 52.31% | 60.08% | 32.92% |

### Paired changes at the primary operating point

| Comparison | Cohort | Δ recall [95% CI], pp | Δ FPR [95% CI], pp |
| --- | --- | --- | --- |
| B − A | phresh | +3.69 [+2.56, +4.93] | -2.07 [-2.63, -1.41] |
| B − A | expanded11 | +6.88 [+5.43, +8.39] | +3.61 [+1.21, +6.04] |
| C − A | phresh | -2.42 [-3.17, -1.65] | +1.01 [+0.73, +1.28] |
| C − A | expanded11 | -0.24 [-1.19, +0.72] | -4.89 [-6.24, -3.61] |
| D − B | phresh | -4.60 [-5.26, -3.89] | -0.46 [-0.65, -0.26] |
| D − B | expanded11 | -0.71 [-1.47, +0.00] | -4.42 [-5.77, -3.11] |
| D − C | phresh | +1.52 [+0.47, +2.58] | -3.53 [-4.14, -2.80] |
| D − C | expanded11 | +6.40 [+4.93, +7.91] | +4.09 [+1.60, +6.58] |
| E − D | phresh | +3.28 [+2.73, +3.95] | +4.42 [+2.23, +8.22] |
| E − D | expanded11 | +0.08 [-0.70, +0.87] | -4.99 [-7.07, -3.00] |

The follow-up excludes the explicit flag in E while retaining the remaining 24 production-candidate features. Benign HTTP FPR changed by -28.61 [-33.42, -23.80] points on PhreshPhish and -31.83 [-37.56, -26.15] on expanded November. These denominators differ substantially from the overall benign populations.

| Benchmark | Benign scheme | D false alerts / URLs | E false alerts / URLs |
| --- | --- | --- | --- |
| phresh | http | 244 / 381 | 135 / 381 |
| phresh | https | 12,720 / 52,077 | 15,149 / 52,077 |
| expanded11 | http | 320 / 443 | 179 / 443 |
| expanded11 | https | 680 / 1,662 | 716 / 1,662 |

### Variation across domain splits

Seed 42 retains its historical grouping and weights. For seeds 123 and 2026, backslashes in web URLs are treated as path separators when assigning domains and computing training weights. All three splits were checked for overlap using these canonical domains.

| Model | Cohort | Recall min–max | FPR min–max |
| --- | --- | --- | --- |
| A | expanded11 | 88.06%–90.12% | 46.37%–50.12% |
| A | phresh | 77.57%–80.88% | 26.38%–28.25% |
| B | expanded11 | 94.94%–96.05% | 51.21%–55.96% |
| B | phresh | 81.08%–85.62% | 25.17%–28.25% |
| C | expanded11 | 86.64%–89.41% | 41.52%–46.98% |
| C | phresh | 71.48%–80.10% | 26.70%–29.72% |
| D | expanded11 | 94.23%–94.78% | 47.13%–51.26% |
| D | phresh | 76.67%–78.59% | 24.31%–26.17% |
| E | expanded11 | 94.31%–95.02% | 42.52%–45.94% |
| E | phresh | 78.69%–82.16% | 29.14%–31.23% |

### Secondary comparison using external labels

| Model | Phresh matched recall / FPR | November matched recall / FPR |
| --- | --- | --- |
| A | 52.42% / 9.57% | 79.92% / 32.92% |
| B | 55.69% / 9.57% | 88.85% / 32.92% |
| C | 51.14% / 9.57% | 82.13% / 32.92% |
| D | 55.03% / 9.57% | 87.43% / 32.92% |
| E | 50.76% / 9.57% | 89.25% / 32.92% |
| XGBoost | 66.37% / 9.17% | 61.58% / 32.92% |
| SVM | 41.22% / 9.57% | 61.50% / 32.92% |
| LR | 41.11% / 9.57% | 60.08% / 32.92% |
| candidate | 55.03% / 9.57% | 87.43% / 32.92% |
| ensemble | 61.34% / 9.57% | 60.08% / 32.92% |

Tied scores can leave fewer false positives than the native ensemble budget. The secondary cutoffs are specific to each benchmark. Each primary cutoff used only internal validation labels and scores and was applied unchanged to all five external cohorts. The historical audit had already scored these benchmarks. Full results include confusion matrices, F1, FNR, AP, ROC-AUC and length and path slices for each budget. The membership column identifies internal validation domains held out from each research fit and the saved candidate fit. Internal membership is unknown for the three shipped classifiers and their ensemble. External domains were excluded against all four available source files. [Full metric table](results/ablation_metrics.csv) · [Paired intervals](results/paired_intervals.csv)

### Computation

15 fits used 369.7 cumulative fit-seconds. The training process recorded a high-water resident set of 0.95 GiB on macOS. Timings include model fitting and validation monitoring. They exclude extraction and separate analysis processes. Some analysis ran concurrently. Historical fit times are unavailable. Inference latency is the median of seven warm calls on batches of 1,024 pre-extracted rows. It excludes URL parsing, network and API overhead. [Training and inference costs](results/costs.csv) · [Full recipes](configs/ablation.json) · [Per-fit measurements](artifacts/)
