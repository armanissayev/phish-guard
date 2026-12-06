# Sensitivity to HTTP and HTTPS

For 3,000 sampled expanded November URLs, changing only the scheme changed the production decision on 61.07%. On 580 same-month November crawl pairs, it changed on 80.00%. The first sample includes originally phishing and presumed-benign records. The second covers presumed-benign resources on eligible ranked domains with both spellings captured.

| Model | Synthetic mean Δ | Synthetic flips | Crawl mean Δ | Crawl flips | Crawl direct / residual Δ |
| --- | --- | --- | --- | --- | --- |
| XGBoost | -0.437 | 58.30% | -0.590 | 79.14% | -0.591 / +0.001 |
| SVM | -0.386 | 57.13% | -0.447 | 76.72% | -0.454 / +0.007 |
| LR | -0.374 | 55.43% | -0.427 | 71.03% | -0.436 / +0.008 |
| ensemble | -0.464 | 61.07% | -0.598 | 80.00% | -0.601 / +0.003 |
| candidate | -0.160 | 18.27% | -0.345 | 37.76% | -0.348 / +0.004 |
| A | -0.283 | 40.50% | -0.488 | 71.90% | -0.486 / -0.001 |
| B | -0.198 | 22.63% | -0.412 | 46.55% | -0.414 / +0.002 |
| C | -0.230 | 26.07% | -0.428 | 43.10% | -0.428 / -0.000 |
| D | -0.160 | 18.27% | -0.345 | 37.76% | -0.348 / +0.004 |
| E | +0.000 | 1.30% | -0.000 | 0.86% | +0.000 / -0.000 |

Δ is HTTPS phishing score minus HTTP phishing score. A source label describes the original observation only. Synthetic spellings were never requested from a server. Crawl pairs require an identical suffix after the scheme and two capture records in the same month. A redirect and HTML response may differ in content or destination. Pairs are correlated within domains. The paired export records hashes, dates, source labels, scores, alerts and capture types. [Summaries by class, path and scheme, including medians and directional flips](protocol_sensitivity/sensitivity.csv) · [Local paired predictions](protocol_sensitivity/paired_predictions.csv.gz)

The direct column first changes only is_https on the HTTP feature vector. The residual then changes all remaining features to their HTTPS values. The order assigns interactions to the second step. URL length, entropy and the digit-to-letter ratio also changed. A standardized logistic diagnostic recovered observed HTTPS from the other 24 columns on 128,883 domain-held-out explicit-scheme rows (ROC-AUC 0.942, AP 0.970, HTTPS prevalence 75.31%). This association can reflect source format. [Changed feature counts](protocol_sensitivity/changed_features.csv) · [Protocol diagnostic](protocol_sensitivity/scheme_probe.json)

![Empirical paired score differences](protocol_sensitivity/score-differences.png)
