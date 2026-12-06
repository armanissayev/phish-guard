# Reproduce Phase 3

The protocol is commit `37b25a8`, followed by the implementation and the selection freeze at `387e50d`. The primary candidate was selected from the four original files. None of the design steps reads a Phase 4 packet. The retained binary, feature hash, calibration parameters and thresholds are in [the evaluator package](../phase4/candidate.json).

## Inputs

Use the pinned Python 3.12 research environment and Phase 2 setup in the [repository instructions](../../README.md#phase-2-research). Full reproduction requires the Phase 2 caches created by prepare/audit, the seed-42 A–E ablation binaries, and the raw archives listed in the Phase 2 manifest. The archived expanded November benign export is needed for the HTML-versus-redirect sensitivity check. These local artifacts were present for the reported runs. Their original upstream collection and the limitations of a later snapshot are documented in [SOURCES.md](../reproducibility/SOURCES.md). The committed tables and figures can be rendered with the report stage independently of the large caches.

The additional inputs are the June 2023 official Debian release manifest and its compressed binary-package index. Download only the catalog bytes. The pipeline never opens listed homepages. SHA-256 of the package index is `5a9cad7ffca4de38fe2a57d51586c2a05c6e57fb688227f1b8e0bd15369c45de`; the release and selected-membership digests are in [mining.json](data_interventions/mining.json).

```bash
mkdir -p research/phase3/work/debian
curl -fL https://snapshot.debian.org/archive/debian/20230612T000000Z/dists/bookworm/Release -o research/phase3/work/debian/Release
curl -fL https://snapshot.debian.org/archive/debian/20230612T000000Z/dists/bookworm/main/binary-amd64/Packages.xz -o research/phase3/work/debian/Packages.xz
```

## Execution

The canonical primary benchmark and candidate freeze are archived at `387e50d`. The corrections use separate transfer-model receipts and score source-local spellings. A full-file exclusion pass runs in both smoke and full mode. The original feature extractor, primary partitions, candidate, selection history, and three threshold files remain available at their registered paths. The selection audit independently recomputes the validation ranking using the frozen cutoffs.

For a checkout with the fitted artifacts and prepared caches, reproduce the review corrections from the repository root:

```bash
research/.venv/bin/python -B research/phase3/run.py all --smoke --seeds 42
research/.venv/bin/python -B research/phase3/run.py lodo transfer selection-audit qa report
research/.venv/bin/python -B research/phase3/package.py --verify-registered
research/.venv/bin/python -B research/phase4/evaluate.py verify
```

Smoke preparation scans all four pinned source files for canonical URLs with conflicting labels. It excludes those URLs before admitting every 37th original row position to the reduced pool. Source masks in this pool describe the sampled files. Each fold also excludes all recoverable domains from its complete held-out file. The first command rebuilds the smoke partitions, fits and smoke-only thresholds. The committed [smoke evidence](lodo/smoke/) contains the population fingerprint and quarantine counts, metrics, overlap checks, split receipts and QA results.

For a full rebuild from raw inputs, generate the historical fitted binaries in a separate checkout at `23ba197` using its documented `prepare migration diagnostics lodo` and `train freeze --seeds 42 123 2026` stages. Preserve its Phase 2 prerequisites and pinned Debian inputs. In the current checkout, run `run.py prepare` using the same raw inputs, and copy only the resulting binary models from the historical checkout’s `research/phase3/artifacts/` to the corresponding directory here. The committed receipts retain the original timings and hashes. Run the corrected full command above. To recompute the external development scoring as well, run `run.py evaluate supplement` before the report. The full training and freeze stages reuse an existing registered freeze and verify its fingerprints. Smoke fits and their own registration stay under `smoke/`.

The report stage regenerates the main and topic reports, model comparison, diagnostics plots and figures. Result rows record their cohort, operating policy, budget and seed. Local elapsed times and CPU timings can vary. Full model binaries are cached under artifacts; only the selected independent-evaluation binary is distributed. Preserve the inputs, the committed freeze, and the research reports when reproducing in a separate checkout. Phase 4 has its own [collection and power protocol](../phase4/EVALUATION_PROTOCOL.md).
