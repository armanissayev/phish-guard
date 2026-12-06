# Threshold transfer and constraints

The internal freeze precedes development scoring in Git history. T1 pools negatives. T2 assigns equal mass to supported source environments. T3 also constrains the pooled and each supported source FPR. T4 adds HTTP and HTTPS constraints. T5 is exploratory. The preregistration specified cluster-resampling bands. The implementation used analytic cluster-sandwich and effective-sample-size Wilson bounds with a Bonferroni correction. The table reports the cutoffs actually frozen. At each of 41 grid points it takes the larger of the two upper bounds. The Wilson calculation uses the Kish effective number of negative domains. This is an approximate bound under clustered sampling. An environment requires at least 25 distinct negative domains; the absence of negative support for source 3 makes its FPR undefined. A cutoff above one denotes infeasibility or zero attainable recall.

| Strategy | Phresh recall / FPR | November recall / FPR | Phresh overshoot | Nov overshoot |
| --- | --- | --- | --- | --- |
| T1 | 63.67% / 9.74% | 67.11% / 18.00% | 4.74% | 13.00% |
| T2 | 63.24% / 9.44% | 66.56% / 17.39% | 4.44% | 12.39% |
| T3 | 62.73% / 9.16% | 66.17% / 16.53% | 4.16% | 11.53% |
| T4 | 62.73% / 9.16% | 66.17% / 16.53% | 4.16% | 11.53% |
| T5 | 36.73% / 1.32% | 45.61% / 2.19% | 0.00% | 0.00% |

T5 reduced overshoot on the selected classifier at the cost of recall. The candidate and policy used for the primary comparison were chosen on the internal selection domains. The threshold and model-selection splits serve different purposes. Neither constrains unknown external source shifts.

![Recall versus false positives](figures/thresholds.png)

[Threshold partition constraints](thresholds/constraint_reports.csv) · [Independent selection environments](results/selection_environments.csv) · [Thresholds across seeds](thresholds/) · [Complete external outcomes](results/development.csv)
