# Reproducibility audit

18 of 18 historical confusion matrices matched exactly. The table gives the measured rates for each available operating point. Four reconstructed October/November cohort hashes match the earlier run. The expanded November paired intervals for XGBoost minus the ensemble, using the October-selected XGBoost cutoff, were [-0.12, +2.05] points for precision, [-0.40, +3.08] for recall and [-1.62, +0.52] for FPR.

| Cohort / classifier / cutoff | TP | FP | TN | FN | Precision | Recall | FPR | Counts match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| validation/candidate/saved | 83710 | 7078 | 134530 | 15544 | 92.20% | 84.34% | 5.00% | yes |
| phresh/ensemble/native | 26690 | 5021 | 47437 | 16821 | 84.17% | 61.34% | 9.57% | yes |
| phresh/candidate/saved | 33359 | 12964 | 39494 | 10152 | 72.01% | 76.67% | 24.71% | yes |
| phresh/candidate/matched | 23942 | 5021 | 47437 | 19569 | 82.66% | 55.03% | 9.57% | yes |
| phresh/XGBoost/matched | 28880 | 4812 | 47646 | 14631 | 85.72% | 66.37% | 9.17% | yes |
| phresh/SVM/matched | 17936 | 5021 | 47437 | 25575 | 78.13% | 41.22% | 9.57% | yes |
| phresh/LR/matched | 17887 | 5021 | 47437 | 25624 | 78.08% | 41.11% | 9.57% | yes |
| pilot10/ensemble/native | 181 | 9 | 65 | 144 | 95.26% | 55.69% | 12.16% | yes |
| pilot10/XGBoost/october | 177 | 9 | 65 | 148 | 95.16% | 54.46% | 12.16% | yes |
| pilot11/ensemble/native | 760 | 12 | 48 | 505 | 98.45% | 60.08% | 20.00% | yes |
| pilot11/XGBoost/october | 750 | 10 | 50 | 515 | 98.68% | 59.29% | 16.67% | yes |
| pilot11/XGBoost/matched | 879 | 12 | 48 | 386 | 98.65% | 69.49% | 20.00% | yes |
| expanded10/ensemble/native | 181 | 705 | 1400 | 144 | 20.43% | 55.69% | 33.49% | yes |
| expanded10/XGBoost/october | 182 | 703 | 1402 | 143 | 20.56% | 56.00% | 33.40% | yes |
| expanded11/ensemble/native | 760 | 693 | 1412 | 505 | 52.31% | 60.08% | 32.92% | yes |
| expanded11/XGBoost/october | 777 | 682 | 1423 | 488 | 53.26% | 61.42% | 32.40% | yes |
| expanded11/XGBoost/matched | 779 | 693 | 1412 | 486 | 52.92% | 61.58% | 32.92% | yes |
| expanded11/XGBoost/pilot_cutoff | 750 | 664 | 1441 | 515 | 53.04% | 59.29% | 31.54% | yes |

The input manifest distinguishes all 344,191 extractable source domains from 344,142 retained domains after cleaning. The former count governs external exclusion. Phase 1's validation split held out 20% of domain groups. The source fingerprint and ordered split-index fingerprints identify membership and ordering. [Manifest](reproducibility/manifest.json) · [Per-source counts](reproducibility/training_sources.json)

Seed-42 D is byte-identical to the archived candidate. The archived candidate cutoff is 0.56279343. Phase 1 used a validation ROC sweep for this cutoff and an integer false-alarm cap for external matched comparisons. In the retrospective monthly replay, each design selected its XGBoost cutoff using October labels and applied it unchanged to November. Benign-domain exclusion used the full feed snapshot, including domains verified after October. The expanded design matched scheme/path quotas across both months. The 2026 datasets are development benchmarks in Phase 2. [Measured baseline metrics](results/baseline_metrics.json)

Tables 3–6 and 9 of the historical report can be inspected in the paired error counts, votes, scheme/path slices and November strata. Original fitting rows, hyperparameters and fit times for the three shipped model binaries remain unavailable. The table records the replay of those archived binaries. Reconstructing their original fits remains unresolved. [Ancillary counts and intervals](reproducibility/phase1_details.json) · [PhreshPhish slices](reproducibility/phase1_strata.csv) · [Source revisions and filtering](reproducibility/SOURCES.md)
