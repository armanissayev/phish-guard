# PhishGuard Phase 2 — Model interpretability and ablation study

## 1. Abstract

Removing the explicit HTTPS indicator lowered the false-positive rate on benign HTTP URLs by 28.61 percentage points on PhreshPhish and 31.83 points on expanded November. The overall FPR fell from 47.51% to 42.52% in November and rose from 24.71% to 29.14% on PhreshPhish. The cohorts give different answers about the cost of addressing HTTP false alarms. 18 of 18 historical confusion matrices matched exactly. Seed-42 D is byte-identical to the archived candidate. [Full performance table](research/results/ablation_metrics.csv) · [Paired domain intervals](research/results/paired_intervals.csv)

## 2. Research motivation

A detector that flags nearly every benign HTTP homepage can appear acceptable on a benchmark containing very few such URLs. The earlier study also changed URL features and domain weights together. Separating those changes makes the observed trade-offs measurable. [Historical results](research/REPRODUCIBILITY.md)

## 3. Research questions

We tested whether historical measurements reproduce (RQ1), whether protocol dominates model decisions (RQ2), and whether changing just the scheme changes the verdict (RQ3). The controlled training experiment tested whether additional structure improves external generalization (RQ4), whether domain-frequency weighting improves it (RQ5), and whether removing the explicit flag lowers systematic false alarms while preserving recall (RQ6).

## 4. Experimental methodology

The four bundled files were cleaned in their original order. Normalized keys standardize hostnames, default ports and empty paths and ignore fragments. Conflicting keys were removed. The lexical features use the retained original URL string. Candidate labels encode phishing as 1. The shipped models encode phishing as 0. The production ensemble takes the highest-confidence component verdict, breaking ties in XGBoost, SVM and logistic order.

Seed 42 held out 20% of registrable domain groups. Seed 42 retains the original grouping and training weights. Splits 123 and 2026 grouped and weighted backslash URL spellings under their canonical host, with estimator randomness held fixed. Each split was checked for canonical domain overlap. A–E use the same XGBoost parameters, validation monitoring and training budget. Each model's cutoff maximizes recall within 1%, 5% or 10% validation FPR, retaining the highest threshold among equal-recall choices. Each primary cutoff uses internal validation labels and scores only and is applied unchanged to each external cohort. Phase 1 and the historical replay had already examined those cohorts. Descriptive matched comparisons separately cap the number of external false positives at the native ensemble's count, respecting score ties. AP is the stepwise sum of precision weighted by increments in recall. XGBoost's validation aucpr is its separate training-monitor metric. [Training configuration](research/configs/ablation.json) · [Cohort and split manifest](research/reproducibility/manifest.json)

## 5. Reproducibility audit

**RQ1 was supported for historical scoring and candidate reconstruction.** 18 of 18 historical confusion matrices matched exactly. Seed-42 D is byte-identical to the archived candidate. The original ensemble and standalone XGBoost had expanded November recalls of 60.08% and 61.42% when XGBoost used the cutoff selected from October labels. This was a retrospective comparison. The expanded quotas used both months, and the benign-domain exclusions used the full feed snapshot. Their paired recall difference included zero. The original shipped fitting datasets and configurations could only be traced to the available files and binaries. [Full replay and provenance](research/REPRODUCIBILITY.md)

## 6. Dataset distribution analysis

Explicit HTTP occurred in 28.59% of phishing training rows and 2.57% of benign training rows. Schemeless strings accounted for 50.97% of benign training data. Only 0.73% of benign PhreshPhish URLs used HTTP, compared with 21.05% in expanded November. Source and label conventions plausibly contribute to the association. [Source-by-source and class-conditional distributions](research/DATA_ANALYSIS.md)

## 7. Model interpretability

**RQ2 was supported for the shipped tree's global SHAP ranking and contradicted as a universal ranking.** The leading mean absolute phishing-log-odds contributions were is_https (1.447), domain_length (0.967) for shipped XGBoost and longest_path_segment (0.922), is_https (0.714) for the candidate. In the ensemble's seeded permutation experiment the leaders were url_length (0.194), num_special_chars (0.115). Different scores, reference distributions and correlated features change the attribution. These measurements describe model decisions. [Global, subgroup and local explanations](research/INTERPRETABILITY.md)

## 8. Protocol sensitivity analysis

**RQ3 was supported.** The native ensemble changed decisions on 61.07% of 3,000 sampled November strings and 80.00% of 580 observed November capture pairs. The mean HTTPS-minus-HTTP phishing-score change in captured pairs was -0.598. E changed decisions on 0.86% of those same pairs. A held-out diagnostic could still predict protocol from the remaining columns (ROC-AUC 0.942). Synthetic pairs measure score sensitivity. Captures establish that both strings appeared during the same month, with no guarantee of label or content equivalence. [Paired predictions, interventions and flip rates](research/PROTOCOL_SENSITIVITY.md)

## 9. Ablation study

Each row uses the cutoff frozen at 5% internal-validation FPR, except the labeled production rule. P and R denote precision and recall. November denotes the expanded cohort. The historical XGBoost operating point selected using October labels is reported separately in Section 5.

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

**RQ4 received partial support.** Adding 12 structural features increased recall at both weighting settings on both primary external cohorts in seed 42. Without weighting, the recall change was +3.69 [+2.56, +4.93] points on PhreshPhish and +6.88 [+5.43, +8.39] points in November. FPR improved on PhreshPhish and worsened in November. Generalization depends on the operating point and URL mix.

**RQ5 remained inconclusive as a general improvement.** With extended features, weighting changed PhreshPhish recall by -4.60 [-5.26, -3.89] points. Expanded November FPR changed by -4.42 [-5.77, -3.11] points. The weighting benefit for November false alarms did not establish a consistent improvement in recall and FPR across sources.

**RQ6 was supported for HTTP false alarms. Overall benefit and recall noninferiority remain inconclusive.** Removing the explicit flag changed expanded November recall by +0.08 [-0.70, +0.87] points and overall FPR by -4.99 [-7.07, -3.00] points. PhreshPhish recall changed by +3.28 [+2.73, +3.95] points and overall FPR by +4.42 [+2.23, +8.22] points. No recall noninferiority margin was prespecified. [Ablation results, matched comparisons and split ranges](research/ABLATION_STUDY.md)

## 10. Statistical analysis

The table gives seed-42 percentage-point changes and percentile 95% intervals. Each of 10,000 replicates samples whole domains with replacement and keeps both models' URLs and predictions together. Mixed-label domains stay intact. Identical vectors of paired domain counts can be sampled using their empirical multinomial frequencies. Intervals condition on fitted models and frozen thresholds. Secondary matched intervals also condition on the benchmark-selected cutoffs. The historical November replay separately uses its original within-class domain bootstrap. [Paired domain intervals](research/results/paired_intervals.csv)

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

The following ranges describe 3 evaluated domain splits per configuration. A population interval for future splits would require more independent runs. [Full performance table](research/results/ablation_metrics.csv)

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

## 11. Discussion

Eliminating the explicit protocol flag greatly reduced changes caused by rewriting the scheme. A threshold calibrated to the same internal FPR still produced different external false-alarm burdens. On PhreshPhish, E cleared 109 more benign HTTP URLs than D and flagged 2,429 more benign HTTPS URLs. In expanded November, it cleared 141 more HTTP URLs and flagged 36 more HTTPS URLs. The scheme composition and the within-scheme error rates together determine the overall result. The existing data support investigating which groups bear the errors when a model changes.

## 12. Threats to validity

The external cohorts were examined in Phase 1. Ranked crawl domains supply presumed-benign labels, and the phishing feed selects records still online at snapshot time. Pilot and expanded samples share positives. Validation controls both stopping and the internal cutoff. External domains were excluded against the four available source files. Original fitting membership on internal validation is unknown for the shipped classifiers and their ensemble. Multiplicity across models, slices and metrics makes individual intervals exploratory. Subgroup composition, source formatting and sampling dates vary together.

## 13. Limitations

Original shipped training times and full fitting manifests remain unavailable. Batched inference excludes parsing and server overhead. SHAP and permutation results depend on samples and feature dependencies. The indirect score effect is conditional on changing the flag first. Fit timing and peak resident memory describe this host and the measured training process. 15 fits took 369.7 cumulative fit-seconds and reached 0.95 GiB process high-water RSS. [Cost measurements](research/results/costs.csv)

23 automated tests passed. The existing backend prediction check passed. All 256 sampled ensemble verdicts and winning components agreed with the production entry point. [Quality checks](research/reproducibility/qa.json)

## 14. Conclusions

18 of 18 historical confusion matrices matched exactly. Seed-42 D is byte-identical to the archived candidate. Model dependence on the HTTPS flag is observable in both paired strings and saved crawl metadata. Additional structural features improved recall in the primary comparisons. Neither domain weighting nor removing the explicit protocol feature delivered uniform external gains. The shipped ensemble remains in production.

## 15. Proposed next experiments

Before another model decision, define the acceptable HTTP false-alarm rate and recall noninferiority margin, freeze thresholds, and register an independent temporal cohort with adequate benign HTTP and HTTPS strata. Record immutable training memberships and the crawl selection procedure. Evaluate the reviewed operating points on that cohort with paired domain intervals.
