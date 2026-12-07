# PhishGuard Phase 4 — Independent temporal validation and scientific verification

## 1. Abstract

**Outcome E — independent evaluation blocked.** The registered collection window begins no earlier than 1 January 2027 UTC. At the December 2026 audit there were no approved independent source frames, adjudicated observations, or sealed holdout. The historical replay reproduced all 48 archived confusion matrices examined, and all 99,339 production verdicts and winning components matched the native API. The freeze, historical replay and evaluation software can be verified now. The candidate’s performance on future traffic remains unknown. [Study status](research/phase4/results/study_status.json) · [Replay receipt](research/phase4/results/replay_log.json)

## 2. Research motivation

Removing the explicit URL scheme reduced one reproducible sensitivity of the classifier. An operator deciding whether to flag an HTTP page also needs to know how often legitimate pages receive an alert and how many phishing URLs escape detection. Those quantities depend on which pages and sources are sampled. Reusing the populations that informed the candidate choice cannot answer the temporal question. [Claim register](research/phase4/results/claims_registry.csv)

## 3. Summary of Phases 1–3

In Phase 1 the fixed candidate raised PhreshPhish recall and false positives. At the ensemble’s false-alert count it detected fewer phishing URLs. Phase 2’s captured scheme pairs and matched ablations showed that scheme sensitivity varied by model and representation. In Phase 3 a domain-held-out source probe identified the contributing collection above its random reference. Source-held-out errors varied across collections. The selected source-weighted candidate improved November recall and FPR, yet missed the overall FPR, recall and HTTP FPR targets on both primary development cohorts. A source fingerprint establishes an association. It does not identify the cause of a particular phishing error. [Phase 1 counts](research/results/baseline_metrics.json) · [Paired scheme results](research/protocol_sensitivity/sensitivity.csv) · [Source probe](research/phase3/source_bias/classifier.csv) · [Development gates](research/phase3/results/target_checks.csv)

## 4. Registered hypotheses

| Question | What the evidence must establish | Audit disposition |
| --- | --- | --- |
| RQ14, temporal generalization | Performance after the registered cutoff | Awaiting prospective observations |
| RQ15, comparative effectiveness | Paired recall noninferiority and comparative FPR | Awaiting both models’ predictions on the same sealed records |
| RQ16, operating-point robustness | Overall error control at the frozen cutoff | Awaiting adjudicated negatives |
| RQ17, protocol robustness | HTTP false alarms and bounded HTTPS deterioration | Awaiting both benign scheme strata |
| RQ18, calibration transfer | Agreement between frozen scores and reference labels | Awaiting verified outcomes |
| RQ19, deployment feasibility | Joint target attainment and resulting alert burden | Awaiting independent rates |
| RQ20, reproducibility | Traceability of claims, decisions and historical results | Historical scoring reproduced. Original shipped training and independent results remain unresolved |

[Claims and supporting artifacts](research/phase4/results/claims_registry.csv)

## 5. Independent evaluation protocol

Compare the native ensemble with source-42/T1 on one fixed case-control cohort. The four point targets are overall FPR ≤5%, recall ≥70%, HTTP FPR ≤10%, and HTTPS FPR at most 2 percentage points above the ensemble. The lower two-sided 95% confidence bound for candidate minus ensemble recall must also strictly exceed −2 points. All five conditions must hold. The evaluator records point attainment, interval support and the joint decision separately. A paired FPR interval wholly below zero supports lower FPR. An interval spanning zero leaves superiority unresolved. Secondary comparisons cannot rescue a failed primary gate. [Original registration](research/phase4/EVALUATION_PROTOCOL.md) · [Prospective clarifications](research/phase4/PROTOCOL_AMENDMENTS.md) · [Machine-readable design](research/phase4/sampling.json)

## 6. Frozen candidate verification

The Phase 3 protocol was committed on 6 December 2026 at 16:16:57 UTC. Commit `387e50d` froze selection at 16:24:52 UTC, before the evaluator registration and external reporting commits. All 93 registered file hashes matched. The selected binary, source-frequency weights, feature implementation, Platt coefficients and full-precision inclusive T1 cutoff of **0.612625312528779** match the archived configuration. The comparator uses the original three shipped binaries, native class orientation and highest-confidence winner. Historical production decisions agreed row by row. For the candidate, the archived evidence permits verification of membership, counts, rankings and intervals. [Freeze manifest and chronology](research/phase4/FROZEN_MODEL_MANIFEST.json) · [Verification commands](research/phase4/results/freeze_verification.json) · [Replay matrices](research/phase4/results/historical_replay.csv)

## 7. Dataset acquisition

The study requires independently controlled, dated metadata. PhishTank, PhreshPhish, Tranco, Common Crawl and the Debian mining inventory were already examined. OpenPhish, a separately contracted abuse intake and owner-controlled page archives are prospective leads. Permission, upstream independence and an eligible release remain unverified for each. No observations were obtained from those leads. [Source investigation](research/phase4/datasets/source_manifest.json)

| Required stratum | Required | Eligible | Outstanding |
| --- | ---: | ---: | ---: |
| Verified phishing | 4,710 | 0 | 4,710 |
| Adjudicated benign HTTP | 1,038 | 0 | 1,038 |
| Adjudicated benign HTTPS | 2,190 | 0 | 2,190 |
| **Total** | **7,938** | **0** | **7,938** |

A future custodian must lock the actual provider releases, observation dates and frame versions. The benign scheme quotas reserve homepages and deep paths. Selection uses a fixed domain-first hash order and at most two observations per domain across classes. The resulting class mix is deliberately enriched. Upstream inclusion probabilities are unknown. [Quota and eligibility record](research/phase4/datasets/eligibility.json) · [Sampling configuration](research/phase4/sampling.json)

## 8. Label adjudication

Two reviewers blinded to model outputs independently assess each source record. Phishing requires dated archive evidence and independent corroboration. A benign judgment requires both organizational control and evidence that the particular page served a legitimate purpose at observation time. A third reviewer adjudicates disagreements. Distinct canonical reviewer accounts submit decisions after the collection window closes. Each binary judgment requires record-specific archive and corroboration entries with distinct documented origins. The custodian signs the evidence catalog digest. The workflow retains original decisions and exclusion reasons for presumed, uncertain, conflicting and invalid labels. With no real reviews, agreement, kappa and the disagreement rate are undefined. [Label policy](research/phase4/LABEL_POLICY.md) · [Label evidence counts](research/phase4/datasets/label_evidence_manifest.json)

## 9. Independence and leakage audit

Reconstruction produced 1,802,332 distinct raw URL strings, 1,797,098 canonical keys and **412,548 recoverable historical domains**. The ordered domain fingerprint matches the registration. The inventory covers known training inputs and development partitions, archived external data, diagnostic captures and mining inputs. Intake checks source lineage and exact URL/instant bindings across all approved frames, even those omitted from the packet. The registry lock covers every approved observation before filtering. Selected frames must match their preregistered provider releases. Unresolved conflicting judgments quarantine every copy of the canonical key. Prospective exclusion and analysis use 1,797,096 URL keys and 412,547 domain clusters. IPv4 and its IPv4-mapped IPv6 spelling share one key for the same URL, one two-row cap across strata and one bootstrap cluster. Both models receive the original URL. Generated-cache fingerprints cover decompressed CSV content. With no incoming observations there is no measurable overlap rate. Original training membership of the shipped models remains unknown. [Exclusion registry](research/phase4/datasets/exclusion_registry.json) · [Eligibility report](research/phase4/datasets/eligibility.json) · [Leakage audit](research/phase4/LEAKAGE_AUDIT.md)

## 10. Primary evaluation results

**The primary independent comparison has no estimate.** No authorized independent scoring invocation occurred. The custodian privately verifies the full intake and signs a receipt. The scoring operator receives the selected rows, limited sensitivity fields and detached signature. Blank estimate, numerator, denominator and interval fields in the results table designate unmeasured endpoints. [Independent results](research/phase4/results/independent_results.csv) · [Holdout state](research/phase4/HOLDOUT_MANIFEST.json)

The following results are an **offline replay of development cohorts**. Numerators and denominators show why the November trade-off differs from PhreshPhish.

| Cohort | Model | Recall, TP / phishing | FPR, FP / benign |
| --- | --- | ---: | ---: |
| PhreshPhish | Native ensemble | 26,690 / 43,511 (61.34%) | 5,021 / 52,458 (9.57%) |
| PhreshPhish | Source-42/T1 | 27,703 / 43,511 (63.67%) | 5,111 / 52,458 (9.74%) |
| Expanded November | Native ensemble | 760 / 1,265 (60.08%) | 693 / 2,105 (32.92%) |
| Expanded November | Source-42/T1 | 849 / 1,265 (67.11%) | 379 / 2,105 (18.00%) |

[Historical confusion matrices and decision fingerprints](research/phase4/results/historical_replay.csv)

## 11. Statistical analysis

The paired bootstrap uses 10,000 draws with seed 42. Each sampled domain contributes all its observations for both models, including both classes when present. Unit weights describe the designed mixture. On PhreshPhish the historical recall difference interval was +1.09 to +3.52 percentage points and the FPR interval was −0.36 to +0.79. On November these were +4.71 to +9.40 and −18.15 to −11.65, respectively. Thus the historical November result supports fewer false alarms on that cohort. The corresponding PhreshPhish evidence is inconclusive. [Historical paired intervals](research/phase4/results/historical_intervals.csv)

Power for the recall margin assumes zero true difference, 20% paired discordance and a design effect of 1.2. The planned 4,710 phishing observations then represent about 3,925 effective observations and at least 2,355 phishing domains. Estimated power falls from 80.0% to 70.7% and 58.3% at design effects of 1.5 and 2.0. The benign design aims for roughly ±2 points at 10% HTTP FPR and ±1 point at 5% HTTPS FPR. The bootstrap quantifies sampled-domain variation conditional on the models and case mix. It cannot correct source selection, label mistakes or future temporal shifts. [Power and precision audit](research/phase4/results/power_audit.csv)

## 12. Subgroup analysis

No prospective subgroup has an evaluable denominator. The evaluator reports schemes, homepage/deep/other paths, short and long URLs, host structure, query presence, authentication terms, source and UTC month. For each observed slice it records row and domain counts and both confusion matrices. Sparse class-specific exploratory intervals are withheld below the prespecified domain count. The archived November HTTP improvement and small HTTPS deterioration illustrate why both scheme gates matter. [Historical slices](research/phase4/results/historical_replay.csv) · [Subgroup definitions](research/phase4/PROTOCOL_AMENDMENTS.md)

## 13. Protocol robustness

On 580 archived November HTTP/HTTPS pairs, the native ensemble changed class on 464 pairs (80.0%) and source-42 on 0 pairs (0.0%). That reproduces a property of the recorded strings and fixed model. Different schemes can serve different content, and invariant features can still encode other differences between HTTP and HTTPS populations. The independent runner matches explicit outer HTTP/HTTPS schemes and their original authority, path and query. It separates observed pairs from synthetic scheme changes and measures feature equality, score differences and flips. No independent pairs were observed. [Pair replay](research/phase4/results/replay_log.json) · [Paired experiment](research/phase3/protocol_invariant/pairs.csv)

## 14. Calibration transferability

Internal calibration gains did not transfer consistently. For source-42 on expanded November, Platt scaling raised historical log loss from 0.516 to 0.542. Future evaluation reports Brier score, log loss, expected calibration error and reliability bins using the frozen scores. Their interpretation depends on the enrolled class mixture. No independent probabilities have been compared with adjudicated outcomes. [Historical calibration](research/phase3/calibration/development.csv) · [Independent status](research/phase4/results/independent_results.csv)

## 15. Frozen operating-point comparison

T1 at the 5% development budget is primary. Only the previously frozen 1% and 10% T1 budgets are secondary. The budget label describes how a cutoff was selected. It provides no guarantee of attaining that FPR after shift. Neither T3 nor standalone XGBoost has a separate registered Phase 4 comparison. Historical T5 reached 1.32% and 2.19% FPR on the two development benchmarks while recall fell to 36.73% and 45.61%, respectively. Its confidence-bound deviation makes this trade-off exploratory. [Registered cutoffs](research/phase4/candidate.json) · [Historical operating points](research/phase3/results/development.csv)

## 16. Operational impact

At hypothetical prevalences of 0.01%, 0.1%, 1% and 5%, the evaluator projects true and false positives, true and false negatives, alerts, precision and false alerts per detection per 100,000 inspected URLs. It propagates paired domain resampling through these calculations. Their use assumes class-conditional performance transfers to the deployment mix. Independent recall and FPR are unavailable, so all four operational scenarios remain unestimated. [Scenario design](research/phase4/sampling.json) · [Results status](research/phase4/results/independent_results.csv)

## 17. Computational efficiency

Historical replay ran in 38.50 seconds with peak process RSS of 349,159,424 bytes on an Apple M3 MacBook Air with 16 GB of memory, macOS arm64 and Python 3.12.6. At a batch size of 512 the native ensemble used 25.55 µs/row for extraction and 12.84 for prediction, totaling 38.39. The candidate used 33.83 and 1.08, totaling 34.91 µs/row. The candidate binary is 202,734 bytes. The three ensemble binaries total 453,863 bytes. These are local batch measurements. Service latency and the duration of a future independent evaluation remain unmeasured. [Replay timings](research/phase4/results/replay_log.json) · [Machine and execution log](research/phase4/results/execution_log.json) · [Artifact sizes](research/phase4/FROZEN_MODEL_MANIFEST.json)

## 18. Scientific claims audit

The register maps 24 propositions to experiments, artifacts, statistical evidence, limitations and permitted interpretations. The historical protocol-flip effect is reproducible. Source predictability is empirically supported on development data. Uniform weighting gains, transferable calibration, independent superiority and a fundamental ceiling for lexical models lack support. All 65 research tests passed (43 prior-phase and 22 Phase 4), and the separate backend prediction check passed. Three regressions cover bidirectional exclusion of mapped IPv4 addresses, the shared cap across strata and clustering in a signed scoring handoff. The regression cases cover the nine review findings, including scoring from the public handoff with the private custody directory unavailable. A fresh replay matched the committed matrices and intervals byte-for-byte. [Repeat replay](research/phase4/results/review_replay.json) Synthetic test records establish software behavior only. [Claims register](research/phase4/results/claims_registry.csv) · [Regression results](research/phase4/results/tests.json)

## 19. Threats to validity

Future provider coverage, evidence loss, survivor selection, incompletely known source lineage and disagreement about page purpose can shift the comparison. A quota-controlled case-control cohort can estimate conditional rates for its enrolled mixture. Unweighted study precision or average precision cannot be transferred directly to general traffic. Whole-domain intervals also condition on the selected sources and months. Planned one-row-per-domain and reviewer-label sensitivity analyses address only part of this uncertainty. [Label policy](research/phase4/LABEL_POLICY.md) · [Sampling amendments](research/phase4/PROTOCOL_AMENDMENTS.md)

## 20. Protocol deviations

Phase 3 used analytic cluster-sandwich and effective-sample-size Wilson bounds for T5 in place of the registered resampling bands. Phase 4 retains its exploratory status. Before independent data access, amendments recorded the full-precision cutoff, sampling allocations, ordering of custody deposits, paired inference, and treatment of sparse subgroups and labels. The original registration is preserved. No independent threshold selection, calibration fitting or evaluation took place. [Amendments](research/phase4/PROTOCOL_AMENDMENTS.md) · [Chronology](research/phase4/FROZEN_MODEL_MANIFEST.json) · [Access record](research/phase4/results/execution_log.json)

## 21. Limitations

Git records establish the order of recorded decisions. They cannot establish human independence or prove unrecorded work never occurred. Historic per-row candidate logs and original fit membership for the shipped models are incomplete. An exact historical matrix cannot establish behavior on a new population. The future custodian must separately authenticate source rights, archive timestamps, reviewers and the authority releasing results. [Freeze verification](research/phase4/FREEZE_VERIFICATION.md) · [Custody protocol](research/phase4/CUSTODY_PROTOCOL.md)

## 22. Deployment decision

The evidence does not justify automated blocking or user-facing warnings. The independent false-alert burden and end-user costs are unknown. Analyst prioritization would require measured precision and workload at the service’s case mix. Preliminary risk scoring would require evidence that score ordering or probabilities transfer. A first-stage classifier with follow-up verification would also require end-to-end evidence on missed cases, downstream capacity and cost. This research provides no basis to change production for any of those uses. [Target checks](research/phase3/results/target_checks.csv) · [Independent operating status](research/phase4/results/independent_results.csv)

## 23. Publication readiness

The retrospective methods, negative findings, frozen artifacts and prospective protocol can support a methods or replication report. Lexical detection, shortcut learning and temporal shift already have substantial prior literature. The possible incremental contribution is an auditable link between source-held-out errors, scheme sensitivity, the frozen decision rule and an independently controlled temporal comparison. That final comparison is pending. The literature audit verifies the cited records and provides a provisional paper outline. [Publication readiness and outline](research/phase4/PUBLICATION_READINESS.md)

## 24. Conclusions

**The freeze, historical replay and reviewed custody safeguards passed their engineering checks. Independent scientific validation is pending.** The research decision is Outcome E. The next step is to appoint an independent custodian and reviewers, secure rights to original provider releases and deposit the acquisition plan before the eligible window opens. After collection and adjudication, the custodian can verify exclusions, seal membership, authorize a single frozen comparison and release its aggregate results. The current record supports reproducibility of the historical comparison and leaves deployment, noninferiority and future false-alert rates open. [Study status](research/phase4/results/study_status.json) · [Executable custody procedure](research/phase4/CUSTODY_PROTOCOL.md)
