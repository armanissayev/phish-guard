# Blinded adjudication policy

Before sampling, the custodian distributes identical offline, access-controlled evidence packets to two independently assigned reviewers. Omit scores, flags, candidate identity, previous verdicts and the other reviewer’s judgment. The source record identifies an exact spelling and dated observation. Retain archive timestamps and an external evidence chain for each record. Never navigate to the candidate URL or render active content. Store inert metadata or safely prepared evidence offline.

| Recorded value | Evidentiary standard |
| --- | --- |
| verified_phishing | Dated archive supports deceptive impersonation or credential solicitation at the observed URL. A separate credible report, incident investigation or takedown confirms the finding. |
| adjudicated_benign | Documentary control by the legitimate organization and dated archived evidence of the specific legitimate resource. Inspect the path and redirect chain where relevant. Ownership alone is insufficient. |
| presumed_benign | Only indirect evidence such as popularity, a crawler response, a software listing, an HTTPS certificate or absence from a feed. Exclude from primary analysis. |
| uncertain | Evidence missing, ambiguous, too late to reconstruct the observation, or insufficient to establish purpose. |
| conflicting | Credible evidence supports incompatible interpretations which the adjudicator cannot resolve. |
| invalid | Malformed observation or failure of a documented eligibility condition. |

For each positive or benign assignment, record two distinct SHA-256 evidence objects, observation/evidence/review times and a rationale. Distinct files do not themselves prove independent origins. Reviewers must document the sources and authenticate them. Treat evidence time as the ascertained time of corroboration and describe the archive's capture time in the evidence dossier. The custodian retains the original provider's submission, observation and verification timestamps separately. Do not restrict positives to sites that are still online.

Submit both reviews before releasing them for comparison. An independently named third reviewer resolves every disagreement, including nonbinary outcomes. Keep all original reviews. Agreed decisions cannot be overridden by an arbiter. The custodian checks distinct canonical account IDs, post-window review times, and each object against its record-specific catalog entry. The capture and verification timestamps, exact URL and observed instant, release, evidence role, origin, rights and deposit reference are part of the audit. Binary reviews require separate archive and corroboration origins. The signed receipt commits to the catalog and original reviews. Human independence and validity require human oversight. [Review form](templates/reviews.csv) · [Evidence manifest](datasets/label_evidence_manifest.json)

Compute unweighted raw agreement and multicategory Cohen’s kappa on the first two decisions, before resolution. Withhold nonbinary outcomes. Quarantine every copy of a canonical key with an explicitly conflicting final judgment or opposite binary outcomes, before deduplication. Missing required arbitration stops sealing. Report category frequencies and arbiter workload. On the final sample, repeat the primary paired comparison under each first-pass reviewer’s binary labels where available and report the denominators. These sensitivity analyses do not quantify selection bias among excluded records.
