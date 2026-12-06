# Calibration under transfer

All calibrators use a distinct internal calibration partition. Select the mapping with minimum log loss on the independent model-selection partition. Platt scaling fits a logistic function of clipped score log-odds. Isotonic regression clips out-of-range values. ECE weights the absolute event-rate gap in ten equal-width bins by the number of observations. Prevalence, source mixture and sparse bins affect these estimates.

| Cohort | Method | Prevalence | Brier | Log loss | ECE |
| --- | --- | --- | --- | --- | --- |
| internal selection | raw | 41.10% | 0.101 | 0.323 | 0.032 |
| internal selection | platt | 41.10% | 0.100 | 0.318 | 0.014 |
| internal selection | isotonic | 41.10% | 0.100 | 0.320 | 0.020 |
| phresh | raw | 45.34% | 0.165 | 0.538 | 0.072 |
| phresh | platt | 45.34% | 0.168 | 0.567 | 0.084 |
| phresh | isotonic | 45.34% | 0.167 | 0.598 | 0.081 |
| expanded11 | raw | 37.54% | 0.170 | 0.516 | 0.118 |
| expanded11 | platt | 37.54% | 0.175 | 0.542 | 0.124 |
| expanded11 | isotonic | 37.54% | 0.177 | 0.577 | 0.118 |

Platt improved the selected model's internal reliability measurements and worsened its two primary external log losses. A strictly monotonic mapping preserves ranking; thresholds can express the same decisions on another scale. Isotonic ties can change ranking and attainable operating points.

![Reliability diagrams](figures/calibration.png)

[Internal source and protocol slices](calibration/internal-42.csv) · [External intercepts, slopes and metrics](calibration/development.csv) · [Reliability bins](calibration/reliability_external.csv) · [Calibration parameters](thresholds/rules-42.json)
