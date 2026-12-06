# Independent evaluation registration

**Status.** The Phase 3 candidate and primary comparison are frozen. No independent packet was available or evaluated. A custodian may begin collection only after the Phase 3 review and explicit authorization. Eligible records begin on the later of 1 January 2027 UTC and the preregistered future start date after authorization. The custodian records that date, the end date, the intended sources and immutable sampling-frame hashes before collecting outcomes.

## Sampling and reference labels

Use previously unexamined sources, such as a contracted abuse-intake feed with independently adjudicated phishing and a separately controlled inventory of institutional and commercial web properties. Exclude every registrable domain in the four original files, pinned PhreshPhish metadata, archived PhishTank feed, monthly development cohorts, raw expanded crawl events and the entire Debian mining catalog. Verify the committed [exclusion inventory fingerprint](exclusions.json) and include it in the custody log. One mixed-label domain is one cluster. Deduplicate canonical keys and cap each domain at two observations across all strata. Sample with an outcome-independent deterministic hash within each class, scheme and path stratum. Publish the algorithm and chosen sampling frame before scoring. Record failures to acquire HTTP or deep-path observations.

Build a fixed research case-control population with 1,038 benign HTTP, 2,190 benign HTTPS and 4,710 phishing observations. Allocate half of each benign scheme to homepages and half to non-homepages, with at least one third of each scheme in paths of two or more segments. Preserve the frame's scheme mix within phishing. Sample complete eligible domains first and subsample their URLs using frozen hashes. Include scheme/path strata and acquisition source in the sealed manifest. Unit weights describe this designed mixture. Deployment prevalence and deployment precision are separate estimands. When quotas cannot be filled, defer the primary claim.

Two independent reviewers blinded to model scores assess dated archive evidence. For positives require corroborating abuse or takedown evidence and evidence of deceptive impersonation or credential collection. For negatives require corroborated organizational control and archived evidence consistent with the legitimate resource at observation time. A third reviewer resolves disagreements. Archive timestamps, provenance IDs, confidence, exclusion reasons and discordance. Quarantine uncertain labels; preserve their counts for a contamination analysis. The evaluator receives only adjudicated primary observations. Developers receive no URLs, labels, scores or partial results before lock.

## Power and precision

Planning assumes up to two URLs per domain, intradomain correlation 0.20 and design effect 1.20. For two-sided 95% precision, use z²p(1−p)/h². For the paired recall contrast, assume discordance 0.20, 80% power and a 1.96 critical value. For superiority use a 3-point alternative. For noninferiority use a true difference of zero and an absolute 2-point margin. Inflate each independent requirement by 1.20. Rounded requirements appear in [power.json](power.json). The precision targets are ±1 point at 5% overall and HTTPS FPR, ±2 points at 10% HTTP FPR, and ±3 points at 70% recall. Prespecify a design-effect sensitivity analysis at 1.5 and 2.0. Larger realized clustering, asymmetric discordance, or label disagreement can reduce power. Precision targets for the case-control design condition on the chosen mixture.

## Frozen tests

Use the artifact, feature-code digest, Platt parameters and cutoffs in [candidate.json](candidate.json). The primary comparator is the unchanged production ensemble using its native decision. The primary candidate uses the registered 5% validation operating point. Secondary cutoffs correspond to 1% and 10%. No fitting or threshold search is permitted on the packet. Report all four confusion counts, subgroup denominators and URL-level rates. Use 10,000 paired whole-domain bootstrap draws with seed 42. Estimate recall noninferiority only if the lower bound of the two-sided 95% interval for candidate minus ensemble recall exceeds −2 points. Require all prespecified primary targets jointly: overall FPR ≤5%, recall ≥70%, HTTP FPR ≤10%, HTTPS FPR no more than 2 points above the ensemble and recall noninferiority. Report point estimates and sampling uncertainty separately; failing any gate precludes an overall success claim. Treat all source and path slices as exploratory. Record truth-label sensitivity, including per-adjudicator agreement, and compare the one-row-per-domain analysis.

## Reproduction and custody

The ordered original pool is identified by its normalized-key, membership and source-file hashes. Integer arrays in [partition-42.npz](../phase3/results/partition-42.npz) enumerate the actual fit, stop, calibration, threshold and selection rows for the selected source-weighted model. Its fit includes no mined rows. [Fit receipt](../phase3/artifacts/source-42.json). Keep the package metadata and historical inputs for independently rebuilding the exclusion set. The 203 KB frozen tree file is included so a custodian can verify the exact artifact without retraining.

From the repository root, the first two commands verify the freeze and reproduce planning calculations. Only an authorized independent custodian executes the last command, after closing and hashing the cohort. The packet requires url, y, observed_at, source, source_record, label_quality and sampling_weight columns. The separately registered manifest supplies registered_start, registered_end, registered_sources and packet_sha256. The custodian must check strata, adjudication and acquisition timestamps against the source records before execution. Store hashes, an access log and complete aggregate output in an immutable evaluation record.

```bash
research/.venv/bin/python research/phase4/evaluate.py verify
research/.venv/bin/python research/phase4/evaluate.py plan
research/.venv/bin/python research/phase4/evaluate.py evaluate --packet SEALED.csv --manifest CUSTODIAN.json
```
