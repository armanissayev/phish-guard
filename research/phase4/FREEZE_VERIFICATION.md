# Frozen configurations and historical replay

The protocol was committed at 16:16:57 UTC on 6 December 2026 (`37b25a8`). The selection freeze followed at **16:24:52 UTC** (`387e50d`). Its internal selection history, three threshold files, partition arrays, candidate manifest and binary match the frozen Git objects. The evaluator registration and external reporting commits followed at 16:40:58 and 16:44:05 UTC. Git ancestry and committed stage receipts establish this order in the repository. They cannot attest to unrecorded activity or restore the original training history of the shipped components. [Chronology and hashes](FROZEN_MODEL_MANIFEST.json) · [Stage receipts](../phase3/results/stages.jsonl)

The primary comparator uses the shipped XGBoost, SVM and logistic regression artifacts. Each returns its native class. The ensemble selects the most confident component, with ties in that order. The legacy phishing class is zero. The primary candidate uses source-frequency weighting, seed 42, invariant features and phishing class one. The Platt map applies slope 1.1567952160307962 and intercept 0.06975749818027499 to the clipped raw logit. Apply the registered inclusive threshold of **0.612625312528779**. The registered secondary budgets of 1% and 10% use T1 cutoffs 0.8634899942093032 and 0.47120882826453225. T3, T5 and standalone XGBoost have no separate prospective Phase 4 comparison in this protocol. [Candidate](candidate.json) · [Selection history](../phase3/thresholds/selection_history.csv)

The manifest fingerprints the original 93 registered files and includes model files, extractor, orientation and processing code, calibration/threshold configuration, membership manifests and partitions, original protocol, analysis amendments, evaluation software and dependency locks. The SHA-256 of the 202,734-byte candidate is `9b9e06e271fa2ac2f78f82db92190c01a91bdf1edfcb537a3895ad98e4833341`. The 555 stored operating cutoffs across the development study are historical configurations. Only the registered operating points above enter this evaluation. [Full model manifest](FROZEN_MODEL_MANIFEST.json) · [Phase 3 frozen-cutoff checks](../phase3/results/qa.json)

Offline replay reconstructed PhreshPhish and expanded November membership, rescored both models and compared all originally reported all/scheme/path matrices for these configurations. All 48 confusion matrices, their ranking scores and four primary paired interval endpoints (each with two bounds) matched the published values. All 99,339 production verdicts and winning components matched the native batch API. The native ensemble flipped on 464 of 580 captured pairs and source-42 flipped on zero. Per-row candidate decisions now have ordered fingerprints; the historical comparison checks the archived aggregates and membership where no historical per-row log exists. Prior latency values depend on the original batch and timing method. This replay records fresh elapsed times. [Matrices and decision digests](results/historical_replay.csv) · [Intervals](results/historical_intervals.csv) · [Run log](results/replay_log.json)

The review fixes update the hashes of the prospective evaluator, handoff and exclusion inventory. The candidate binary, native ensemble, Platt parameters, cutoffs and all 93 original registered hashes still match. The repeated historical replay is recorded separately so the original timing run and deterministic tables remain available. [Release verification](results/freeze_verification.json) · [Repeated replay](results/review_replay.json)

## Reproduction

Use Python 3.12.6 and the [resolved dependency lock](requirements-lock.txt) with the archived raw inputs described in the [Phase 3 reproduction instructions](../phase3/README.md). The local scoring code uses the bundled suffix snapshot with networking disabled. Use a clean read-only checkout for independent evaluation. From the repository root:

```bash
research/.venv/bin/python -B research/phase4/verification.py
research/.venv/bin/python -B research/phase4/evaluate.py verify
research/.venv/bin/python -B research/phase3/package.py --verify-registered
research/.venv/bin/python -B research/phase4/replay.py
research/.venv/bin/python -B research/phase4/qa.py
```

Rebuild historical audit outputs in a separate working copy. `inventory.py` derives the exclusion fingerprint from the pinned offline metadata. `verification.py` checks the released manifest against historical Git objects and installed dependencies. Runtime and RSS may vary; class decisions and frozen hashes are deterministic. Test evidence includes the existing Phase 2 and 3 suites, native backend prediction smoke check, and explicitly synthetic Phase 4 fixtures. The backend smoke checks execution; exact agreement with the production API is measured by replay. [Test receipt](results/tests.json)
