# Source identity in URL features

Counts include each multi-source key in each contributing file. The diagnostic excludes those ambiguous keys. Each task uses a domain-held-out selection partition and a training-only scaler. Random predictions draw from training source frequencies. Dataset 3 has no benign class. Dataset 2 has very few exclusively attributable observations; its per-source precision and recall are correspondingly uncertain.

| Source | Unique retained rows | Domains | Phishing | HTTP | HTTPS | Schemeless |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 449,345 | 133,347 | 23.09% | 21.66% | 78.34% | 0.00% |
| 2 | 506,441 | 151,062 | 22.44% | 0.02% | 0.00% | 99.98% |
| 3 | 53,451 | 8,932 | 100.00% | 10.73% | 89.27% | 0.00% |
| 4 | 805,571 | 322,858 | 47.00% | 9.61% | 15.02% | 75.37% |

| Target population | Feature set | Diagnostic | Macro-F1 | Balanced accuracy |
| --- | --- | --- | --- | --- |
| all | prior | majority | 0.180 | 0.250 |
| all | prior | random | 0.256 | 0.257 |
| all | original | LR | 0.377 | 0.372 |
| all | original | XGB | 0.605 | 0.562 |
| all | extended | LR | 0.414 | 0.405 |
| all | extended | XGB | 0.615 | 0.565 |
| all | no_flag | LR | 0.400 | 0.399 |
| all | no_flag | XGB | 0.560 | 0.509 |
| all | invariant | LR | 0.378 | 0.385 |
| all | invariant | XGB | 0.451 | 0.439 |
| 0 | prior | random | 0.339 | 0.339 |
| 0 | extended | XGB | 0.671 | 0.620 |
| 0 | invariant | XGB | 0.466 | 0.430 |
| 1 | prior | random | 0.247 | 0.248 |
| 1 | extended | XGB | 0.664 | 0.721 |
| 1 | invariant | XGB | 0.467 | 0.467 |

Source classification remains possible within phishing and benign labels. This establishes an association between features and collection identity. Phishing-model reliance requires additional intervention evidence. Comparisons use training decile edges, two open-ended tail bins, base-two Jensen–Shannon divergence and Wasserstein distances in original feature units. URL-level sampling can overweight large domains.

![Source prediction](figures/source.png)

[Raw source counts](source_bias/raw_source_counts.csv) · [Confusion counts and per-source precision/recall](source_bias/confusion.csv) · [Coefficient magnitudes and tree gain](source_bias/importance.csv) · [Feature profiles](source_bias/profiles.csv) · [Per-source correlations](source_bias/correlations.csv) · [Character frequencies](source_bias/character_frequencies.csv) · [Source divergences](source_bias/divergence.csv) · [Development drift](source_bias/development_divergence.csv)
