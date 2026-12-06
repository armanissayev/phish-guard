# PhishGuard Phase 3 — Robust learning under distribution shift

## 1. Abstract

The internally selected source-weighted, scheme-invariant classifier detected 63.67% of phishing URLs on PhreshPhish and 67.11% on expanded November. Its false-positive rates were 9.74% and 18.00% against a 5% target. It improved paired recall over the production ensemble in both cohorts and reduced November false alarms. Neither cohort met all operating targets. No production change follows. [Primary measurements](research/phase3/results/model_comparison.csv) · [Target checks](research/phase3/results/target_checks.csv)

## 2. Research motivation

A cutoff can satisfy its training-domain validation budget and still flag too many legitimate URLs from another collection. We studied the contributions of source identity, URL representation, training composition and the cutoff itself. A higher ranking score alone does not establish acceptable false-alarm workload. [Related work](research/phase3/RELATED_WORK.md)

## 3. Phase 2 evidence

All 18 historical confusion matrices matched and seed-42 D reproduced the archived candidate. On the same 580 November crawl pairs, the matched Phase 2 D–E ablation reduced verdict flips from 37.76% to 0.86% when the explicit scheme feature was removed. The production ensemble flipped on 80.00% of pairs. The remaining features still predicted scheme with AUC 0.942. These observations motivated measuring both exact invariance and external operating performance. [Phase 2 study](REPORT_PHASE_2.md) · [Replay verification](research/reproducibility/replay_verification.json)

## 4. Research questions and hypotheses

RQ7 predicts detectable source identity after conditioning on class. RQ8 predicts a transfer penalty when a source is held out. RQ9 predicts scheme invariance and retained discrimination. RQ10 tests whether weighting, balancing and new negatives improve robustness. RQ11 predicts transferable gains from calibration. RQ12 predicts less external budget overshoot with heterogeneous constraints. RQ13 predicts satisfaction of all targets and recall noninferiority over the native ensemble. Each conclusion below is limited to the specified observations. [Registered hypotheses](research/phase3/EXPERIMENTAL_PROTOCOL.md)

## 5. Preregistered experimental protocol

The protocol was committed before training at 37b25a8. At seed 42 the fit, stopping, calibration, threshold and selection partitions contained 100,000, 30,000, 30,000, 30,000, 30,000 sampled rows respectively. Domain assignment preceded sampling. XGBoost fit at most 100 trees with depth 5, patience 12 and fixed estimator randomness. The primary 5% budget and the 1% and 10% secondary budgets were locked at commit 387e50d before external scoring. The five prior benchmarks remained development data. [Protocol](research/phase3/EXPERIMENTAL_PROTOCOL.md) · [Partition fingerprints](research/phase3/results/splits-42.csv) · [Freeze](research/phase3/configs/freeze.json)

## 6. Normalization audit

Combining sources retained 1,297,219 keys, including 517,529 with multiple memberships. 15 contradictory keys were discarded. On the historical population, changing the grouping policy at seed 42 moved 316,362 rows between sets. All five historical recipes were rerun separately at their original budget. The new experiments use one canonical split and weighting rule across seeds. [Migration results](research/phase3/NORMALIZATION_AUDIT.md)

## 7. Dataset-source bias

**RQ7 supported.** On domain-held-out, exclusively attributable URLs, the extended-feature XGBoost source diagnostic achieved macro-F1 0.615 and balanced accuracy 0.565. The training-frequency random baseline had macro-F1 0.256. Conditional experiments also detected collection identity among phishing and benign rows. Only 15 exclusive source-2 examples entered the pooled diagnostic test. Source prediction is evidence of collection fingerprints; this experiment does not identify their causal contribution to phishing scores. [Profiles, classification and divergence](research/phase3/SOURCE_BIAS.md)

## 8. Leave-one-dataset-out evaluation

**RQ8 partially supported.** The invariant weighted model's FPR was 7.10% in the matched-size reference and 81.60% when tested on held-out source 4. Recall sometimes increased. Performance loss therefore depends on the source and error measure. Only four file collections and one leave-one-source-out seed were examined.

| Held file | Fit rows | P3-F held-source recall / FPR | Ordinary recall / FPR | Same-source ordinary recall / FPR |
| --- | --- | --- | --- | --- |
| 1 | 100000 | 49.26% / 8.64% | 70.56% / 5.13% | 59.41% / 2.77% |
| 2 | 100000 | 60.48% / 12.44% | 70.56% / 5.13% | 65.98% / 7.30% |
| 3 | 100000 | 61.20% / — | 70.56% / 5.13% | 46.55% / — |
| 4 | 20358 | 78.67% / 81.60% | 70.15% / 5.22% | 75.10% / 7.10% |

[All six configurations, overlap audits and reference fits](research/phase3/LODO_EVALUATION.md)

## 9. Protocol-invariant representations

**RQ9 partially supported.** All constructed HTTP/HTTPS pairs with the same remaining components have identical invariant features. The frozen model flipped on 0.00% of the 580 observed November pairs. Other URL components still predicted the original scheme (AUC 0.772). With the same domain weighting, F minus C changed recall by -18.18 [-20.59, -15.81] pp on November. Exact invariance reduced scheme sensitivity but did not preserve recall in every comparison. [Definitions and probe](research/phase3/PROTOCOL_INVARIANT_FEATURES.md) · [Paired intervals](research/phase3/results/paired_intervals.csv)

## 10. Training-data interventions

**RQ10 inconclusive for a uniform gain.** The independent June 2023 Debian archive provided 2,421 presumed-benign keys on 1,779 eligible domains. The source-weighted recipe won the internal ranking. The domain-weighted F reference attained November FPR 16.06%, versus 15.39% after mining and 18.00% under the selected policy. These shifts did not give a single improvement across recall, budgets and sources. The catalog supplies no independently verified benign subset. [Matched-size, weighted and combined interventions](research/phase3/DATA_INTERVENTIONS.md)

## 11. Probability calibration

**RQ11 partially supported internally; external improvement contradicted for the frozen model.** Calibration and cutoff selection used separate domains. Platt scaling reduced selection log loss from 0.323 to 0.318. On PhreshPhish it changed log loss from 0.538 to 0.567. November also worsened. The ranking can survive a strictly monotone transformation while absolute probabilities become less reliable under a new prevalence or source mix. [Reliability diagrams and subgroup estimates](research/phase3/CALIBRATION.md)

## 12. Robust threshold selection

**RQ12 partially supported.** T2, T3 and T4 reduced the overshoot on both primary cohorts but exceeded the 5% budget. T5 is exploratory. The preregistration specified cluster-resampling bands. The implementation used analytic cluster-sandwich and effective-sample-size Wilson bounds with a Bonferroni correction. The table reports the cutoffs actually frozen. The conservative cutoff brought this model below 5% external FPR on both primary cohorts. Recall fell to 36.73% and 45.61%. T3 and T4 did not contain the external overshoot. T5 uses an approximate simultaneous cluster bound; sparse environments and unobserved source shifts limit its interpretation.

| Strategy | Phresh recall / FPR | November recall / FPR | Phresh overshoot | Nov overshoot |
| --- | --- | --- | --- | --- |
| T1 | 63.67% / 9.74% | 67.11% / 18.00% | 4.74% | 13.00% |
| T2 | 63.24% / 9.44% | 66.56% / 17.39% | 4.44% | 12.39% |
| T3 | 62.73% / 9.16% | 66.17% / 16.53% | 4.16% | 11.53% |
| T4 | 62.73% / 9.16% | 66.17% / 16.53% | 4.16% | 11.53% |
| T5 | 36.73% / 1.32% | 45.61% / 2.19% | 0.00% | 0.00% |

[Threshold design and constraint reports](research/phase3/ROBUST_THRESHOLDS.md)

## 13. Model comparison

**RQ13 contradicted for the joint operating target.** Across the seed-42 primary-budget model and policy combinations, 0 cohort results met both the 5% FPR and 70% recall targets. No candidate qualified for deployment. The native ensemble is compared at its deployed rule; Phase 2 configurations use their original validation-only cutoffs. Each new classifier below uses T1 at 5% unless another policy is named. The two worst-source columns distinguish internal selection environments from refits with a file held out. Held-source summaries use raw T1 for A–F and fold-local Platt/T1 for the selected recipe. Missing held-source values identify recipes without those refits. Each paired cell orders recall then FPR, or HTTP then HTTPS as labeled. AP is unthresholded. Latency is warm batched prediction on pre-extracted rows. A dash means the relevant training/source or denominator is unavailable.

| Model | Features / intervention | Calibration / rule | Phresh recall / FPR | Nov recall / FPR | Phresh HTTP / HTTPS FPR | Nov HTTP / HTTPS FPR | Worst internal source R / FPR | Worst held source R / FPR | Pair flips | AP Phresh / Nov | µs/row / KiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P3-A | original / uniform | isotonic / T1 | 73.86% / 23.58% | 86.88% / 42.99% | 85.56% / 23.13% | 84.20% / 32.01% | 44.98% / 5.22% | 29.51% / 100.00% | 53.97% | 0.809 / 0.764 | 1.0 / 190 |
| P3-B | extended / uniform | isotonic / T1 | 75.14% / 22.42% | 90.59% / 45.84% | 73.23% / 22.05% | 80.36% / 36.64% | 55.53% / 4.09% | 43.52% / 98.82% | 51.90% | 0.808 / 0.763 | 1.1 / 188 |
| P3-C | extended / domain | isotonic / T1 | 67.07% / 20.67% | 87.75% / 40.29% | 66.14% / 20.34% | 72.91% / 31.59% | 58.08% / 3.88% | 44.72% / 99.30% | 49.83% | 0.811 / 0.776 | 2.1 / 184 |
| P3-D | no_flag / domain | platt / T1 | 75.30% / 26.62% | 90.59% / 39.95% | 35.96% / 26.55% | 38.60% / 40.31% | 61.10% / 6.06% | 62.23% / 99.97% | 0.00% | 0.788 / 0.794 | 1.3 / 190 |
| P3-E | invariant / uniform | platt / T1 | 64.93% / 10.15% | 68.38% / 17.48% | 11.81% / 10.13% | 22.80% / 16.06% | 47.28% / 6.04% | 48.87% / 83.40% | 0.00% | 0.844 / 0.812 | 1.1 / 193 |
| P3-F | invariant / domain | platt / T1 | 65.55% / 10.66% | 69.57% / 16.06% | 11.29% / 10.66% | 21.22% / 14.68% | 46.55% / 7.30% | 49.26% / 81.60% | 0.00% | 0.842 / 0.805 | 0.9 / 208 |
| P3-source | invariant / source | platt / T1 | 63.67% / 9.74% | 67.11% / 18.00% | 11.02% / 9.73% | 22.35% / 16.85% | 53.61% / 4.82% | 48.30% / 83.16% | 0.00% | 0.839 / 0.807 | 0.9 / 198 |
| P3-joint | invariant / joint | platt / T1 | 66.16% / 11.57% | 68.54% / 16.77% | 10.76% / 11.57% | 22.12% / 15.34% | 50.10% / 7.46% | — / — | 0.00% | 0.839 / 0.805 | 0.9 / 208 |
| P3-balance | invariant / balance | platt / T1 | 66.26% / 10.42% | 69.88% / 15.58% | 10.50% / 10.42% | 21.44% / 14.02% | 45.92% / 6.96% | — / — | 0.00% | 0.839 / 0.813 | 0.9 / 204 |
| P3-subsample | invariant / subsample | platt / T1 | 65.75% / 10.10% | 69.64% / 15.87% | 11.55% / 10.09% | 20.32% / 14.68% | 45.82% / 6.99% | — / — | 0.00% | 0.840 / 0.814 | 1.0 / 186 |
| P3-size_control | invariant / size_control | platt / T1 | 63.84% / 10.13% | 69.17% / 17.62% | 11.29% / 10.12% | 22.35% / 16.37% | 49.16% / 6.30% | — / — | 0.00% | 0.842 / 0.809 | 1.0 / 179 |
| P3-mined | invariant / mined | platt / T1 | 64.37% / 10.79% | 68.93% / 15.39% | 9.97% / 10.79% | 19.86% / 14.20% | 46.55% / 7.81% | — / — | 0.00% | 0.825 / 0.801 | 1.1 / 211 |
| P3-combined_source | invariant / combined_source | platt / T1 | 64.88% / 9.67% | 67.51% / 17.10% | 9.97% / 9.67% | 21.90% / 15.82% | 53.45% / 4.85% | — / — | 0.00% | 0.826 / 0.801 | 0.9 / 204 |
| ensemble | original / historical unknown | raw / native | 61.34% / 9.57% | 60.08% / 32.92% | 95.28% / 8.94% | 97.97% / 15.58% | — / — | — / — | 80.00% | 0.792 / 0.596 | 12.0 / 443 |
| XGBoost | original / historical unknown | raw / native | 68.28% / 11.43% | 63.56% / 38.00% | 97.11% / 10.80% | 98.65% / 21.84% | — / — | — / — | 79.14% | 0.832 / 0.654 | 2.0 / 438 |
| P2-A | original / historical uniform | raw / P2-T1 | 77.57% / 27.24% | 88.06% / 48.31% | 92.13% / 26.76% | 95.71% / 35.68% | — / — | — / — | 71.90% | 0.826 / 0.786 | 1.5 / 581 |
| P2-B | extended / historical uniform | raw / P2-T1 | 81.26% / 25.17% | 94.94% / 51.92% | 79.79% / 24.77% | 82.17% / 43.86% | — / — | — / — | 46.55% | 0.834 / 0.811 | 2.8 / 1225 |
| P2-C | original / historical domain | raw / P2-T1 | 75.15% / 28.24% | 87.83% / 43.42% | 77.69% / 27.88% | 74.04% / 35.26% | — / — | — / — | 43.10% | 0.814 / 0.798 | 3.4 / 1223 |
| P2-D | extended / historical domain | raw / P2-T1 | 76.67% / 24.71% | 94.23% / 47.51% | 64.04% / 24.43% | 72.23% / 40.91% | — / — | — / — | 37.76% | 0.831 / 0.829 | 3.0 / 1215 |
| P2-E | no_flag / historical domain | raw / P2-T1 | 79.95% / 29.14% | 94.31% / 42.52% | 35.43% / 29.09% | 40.41% / 43.08% | — / — | — / — | 0.86% | 0.808 / 0.833 | 3.0 / 1216 |
| P3-source T3 | invariant / source | platt / T3 | 62.73% / 9.16% | 66.17% / 16.53% | 10.24% / 9.15% | 20.54% / 15.46% | 52.47% / 4.23% | — / — | 0.00% | 0.839 / 0.807 | 0.9 / 198 |
| P3-source T5 | invariant / source | platt / T5 | 36.73% / 1.32% | 45.61% / 2.19% | 0.26% / 1.33% | 2.26% / 2.17% | 18.10% / 0.09% | — / — | 0.00% | 0.839 / 0.807 | 0.9 / 198 |

| Cohort | Overall FPR ≤5% | Recall ≥70% | HTTP FPR ≤10% | HTTPS change ≤+2 pp | Recall NI |
| --- | --- | --- | --- | --- | --- |
| phresh | missed | missed | missed | met | met |
| expanded11 | missed | missed | missed | met | met |

[Machine-readable model comparison](research/phase3/results/model_comparison.csv) · [All five development cohorts, three budgets and subgroups](research/phase3/results/development.csv)

## 14. Statistical analysis

| Cohort | Native recall / FPR | Candidate recall / FPR | Δ recall, pp [95% CI] | Δ FPR, pp [95% CI] |
| --- | --- | --- | --- | --- |
| phresh | 61.34% / 9.57% | 63.67% / 9.74% | +2.33 [+1.09, +3.52] | +0.17 [-0.36, +0.79] |
| expanded11 | 60.08% / 32.92% | 67.11% / 18.00% | +7.04 [+4.71, +9.40] | -14.92 [-18.15, -11.65] |

| Cohort | Group | TP | FP | TN | FN | Domains |
| --- | --- | --- | --- | --- | --- | --- |
| phresh | all | 27703 | 5111 | 47347 | 15808 | 58952 |
| phresh | http | 5489 | 42 | 339 | 4641 | 6372 |
| phresh | https | 22214 | 5069 | 47008 | 11167 | 54509 |
| expanded11 | all | 849 | 379 | 1726 | 416 | 1920 |
| expanded11 | http | 308 | 99 | 344 | 18 | 524 |
| expanded11 | https | 541 | 280 | 1382 | 398 | 1494 |

| Cohort | Seeds | Recall | FPR | Mapped cutoff |
| --- | --- | --- | --- | --- |
| phresh | 3 | 63.67%–65.65% | 9.74%–10.96% | 0.5716–0.6126 |
| expanded11 | 3 | 67.11%–70.75% | 17.10%–20.10% | 0.5716–0.6126 |

The intervals resample whole canonical domains with paired predictions 10,000 times. They condition on fitted models and cutoffs and retain mixed-label domains. Both lower bounds for the primary recall difference exceeded −2 pp. The intersection rule requires both cohorts to pass; the absolute targets failed. Between-seed ranges describe observed partition sensitivity. They do not quantify the distribution of future training runs. Exploratory source, representation and calibration comparisons carry no family-wide discovery claim. The stress tests hold within-stratum rates fixed while changing benign HTTP/HTTPS composition, phishing prevalence and source-1/source-4 mixture. Those estimates describe hypothetical populations. [Paired intervals](research/phase3/results/paired_intervals.csv) · [Prevalence scenarios](research/phase3/results/stress.csv) · [Source-mixture scenarios](research/phase3/results/source_mixture.csv)

## 15. Computational efficiency

On this Apple Silicon host, 89 controlled, intervention and source-transfer fit receipts account for 39.8 cumulative fit-seconds, excluding extraction, diagnostics and the five full historical migration fits. Maximum recorded fit-process RSS was 1.12 GiB. For the selected model, extraction, calibrated batch prediction and end-to-end time were 27.11, 0.93 and 29.57 µs/row at batch size 512, with five warm measured calls. The ensemble end-to-end time was 35.00 µs/row. OS scheduling and separate timings can change their sum. The frozen binary has 202,734 bytes. [Latency and sizes](research/phase3/results/latency.csv) · [Stage wall times](research/phase3/results/stages.jsonl) · [Model fit evidence](research/phase3/artifacts/) · [Corrected transfer fits](research/phase3/lodo/corrected_fits/artifacts/)

## 16. Threats to validity

The four source files overlap heavily and lack complete upstream sampling histories and per-record timestamps. Source 3 lacks negatives. Historical shipped-model membership remains unknown. Ranked sites and Debian references give presumed-benign labels. For November, separate HTML-200 and redirect analyses estimate sensitivity to evidence type. Temporal cohorts and development labels had been examined in earlier phases. [Benign-label sensitivity](research/phase3/data_interventions/label_quality.csv) · [Historical provenance](research/reproducibility/SOURCES.md)

## 17. Limitations

The bounded training and diagnostic samples, one seed per LODO fold, a fixed feature family, internal reuse for candidate selection, and sparse source-specific diagnostic classes limit interpretation. Class-conditional source prediction and calibration differences are exploratory; their reported values are point estimates. Interval widths in Section 14 refer to evaluation composition, not label error, source construction or threshold-search uncertainty. The original collections cannot establish time-isolated model training. The existing backend prediction check passed alongside 23 historical and 16 Phase 3 tests. [QA evidence](research/phase3/results/qa.json)

## 18. Selected candidate and justification

The frozen identifier is **source-42**, using source-frequency weights, invariant features, Platt scaling and T1. Its cutoff was 0.61262531, with 4.12% pooled selection FPR, 69.91% selection recall and 53.61% worst supported source recall. The frozen selection history used the minimum supported source recall. The corrected internal ranking also includes supported HTTP and HTTPS recall. P3-B/T5 changed from 8.58% to 7.11%. Among 65 options at the primary budget, 0 rank positions changed. The corrected winner is source-42/T1 with worst-environment recall 53.61%. This candidate is registered for independent evaluation. [Corrected selection audit](research/phase3/thresholds/selection_audit.csv) · [Original selection history](research/phase3/thresholds/selection_history.csv) · [Frozen artifact and parameters](research/phase4/candidate.json)

## 19. Independent Phase 4 protocol

A separate custodian must register new acquisition sources, dates, labels and sampling frames after review, exclude every previous source domain, and seal the packet before evaluation. The cluster-adjusted design calls for 1,038 adjudicated benign HTTP, 2,190 benign HTTPS and 4,710 phishing observations. The latter supports a paired −2 pp recall margin under the stated discordance assumption. The independent cohort is unavailable; Phase 3 neither received nor scored its observations. [Registered collection, power and execution protocol](research/phase4/EVALUATION_PROTOCOL.md)

## 20. Conclusions

Source identity remained detectable after conditioning on class. Scheme-independent features prevented flips while source shift still moved both FPR and calibration. Raising the threshold reduced false alarms at a measurable recall cost. The selected model improved recall over the ensemble on both development cohorts, but the fixed 5% budget did not transfer. The archived candidate and protocol are ready for independent review. Production continues to use the historical ensemble.
