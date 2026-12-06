# Transfer to a held-out collection

All four corrected folds excluded the recoverable domains of every row in the raw held file from fitting, early stopping, calibration, threshold selection and model selection. The smoke fits use the same full-file exclusions. Both held-source and same-source reference scores use the first spelling recorded in that source for each canonical key. For source 4 this changed 25 held-out spellings and 8 reference spellings. Shared records remain eligible for testing and lose all training routes. Fit sizes match the ordinary reference. The same-source ordinary column restricts that reference's independent selection partition to the named source. The held-source test and reference have different domain samples. The differences describe source transfer rather than an isolated causal effect of source identity.

The smoke preparation pass found 15 conflicting canonical URLs across all four raw files. Of these, 1 occurred at a smoke sampling position. After quarantine, 50,554 URLs entered the smoke pool. [Smoke population and input fingerprints](lodo/smoke/population.json)

| Held file | Fit rows | P3-F held-source recall / FPR | Ordinary recall / FPR | Same-source ordinary recall / FPR |
| --- | --- | --- | --- | --- |
| 1 | 100000 | 49.26% / 8.64% | 70.56% / 5.13% | 59.41% / 2.77% |
| 2 | 100000 | 60.48% / 12.44% | 70.56% / 5.13% | 65.98% / 7.30% |
| 3 | 100000 | 61.20% / — | 70.56% / 5.13% | 46.55% / — |
| 4 | 20358 | 78.67% / 81.60% | 70.15% / 5.22% | 75.10% / 7.10% |

Each fold used six controlled configurations, uncalibrated scores, three validation-only cutoffs and seed 42. An exploratory follow-up repeated the already frozen source-weighted recipe in all four folds with fold-local Platt fitting and threshold selection. Its worst held-source recall was 48.30% and its highest estimable held-source FPR was 83.16%. These post-freeze results played no role in candidate selection. [Selected-recipe transfer](lodo/selected_transfer.csv) The source-4 purge left 20,358 fitting rows. Its FPR was especially sensitive to source exclusion. Source 3 measures phishing recall. With positives only, AP is trivially one and precision is one whenever an alert is issued. FPR and ROC-AUC are undefined. Across-file ranges describe four collections, not a confidence interval over future sources.

![Transfer](figures/lodo.png)

[All configurations, subgroups and budgets](lodo/metrics.csv) · [Overlap removals](lodo/overlap.csv) · [Split receipts](lodo/splits.csv) · [Smoke overlap audit](lodo/smoke/overlap.csv) · [Smoke transfer results](lodo/smoke/metrics.csv)
