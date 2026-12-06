# Transfer to a held-out collection

Each held file contributed no domains or keys to fitting, stopping, calibration or threshold selection. Shared records remain eligible for testing and lose all training routes. Fit sizes match the ordinary reference. The same-source ordinary column restricts that reference's independent selection partition to the named source. The held-source test and reference have different domain samples. The differences describe source transfer rather than an isolated causal effect of source identity.

| Held file | Fit rows | P3-F held-source recall / FPR | Ordinary recall / FPR | Same-source ordinary recall / FPR |
| --- | --- | --- | --- | --- |
| 1 | 100000 | 55.46% / 10.39% | 70.56% / 5.13% | 59.41% / 2.77% |
| 2 | 100000 | 60.48% / 12.44% | 70.56% / 5.13% | 65.98% / 7.30% |
| 3 | 100000 | 61.20% / — | 70.56% / 5.13% | 46.55% / — |
| 4 | 20358 | 78.66% / 81.60% | 70.15% / 5.22% | 75.10% / 7.18% |

Each fold used six controlled configurations, uncalibrated scores, three validation-only cutoffs and seed 42. An exploratory follow-up repeated the already frozen source-weighted recipe in all four folds with fold-local Platt fitting and threshold selection. Its worst held-source recall was 49.65% and its highest estimable held-source FPR was 83.16%. These post-freeze results played no role in candidate selection. [Selected-recipe transfer](lodo/selected_transfer.csv) The source-4 purge left 20,358 fitting rows. Its FPR was especially sensitive to source exclusion. Source 3 measures phishing recall. With positives only, AP is trivially one and precision is one whenever an alert is issued. FPR and ROC-AUC are undefined. Across-file ranges describe four collections, not a confidence interval over future sources.

![Transfer](figures/lodo.png)

[All configurations, subgroups and budgets](lodo/metrics.csv) · [Overlap removals](lodo/overlap.csv) · [Split receipts](lodo/splits.csv)
