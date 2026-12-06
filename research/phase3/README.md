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

From the repository root, run a smaller isolated smoke pass, then run or resume named stages. The default full seeds are 42, 123 and 2026. Source diagnostics and LODO use seed 42. On fresh inputs, prepare verifies source fingerprints and stores normalized observations, all memberships, the raw domain index, and both feature matrices locally. Each subsequent computational stage validates its input-cache hashes. Each model receipt identifies fit rows, stopping rows, weights, representation and parameters. Exact matching fitted artifacts are reused. Estimator randomness is fixed. Finite historical full-budget fits are separate from the bounded Phase 3 fits.

```bash
research/.venv/bin/python -B research/phase3/run.py all --smoke --seeds 42
research/.venv/bin/python -B research/phase3/run.py prepare migration diagnostics lodo
research/.venv/bin/python -B research/phase3/run.py train freeze --seeds 42 123 2026
research/.venv/bin/python -B research/phase3/run.py evaluate supplement transfer qa report
research/.venv/bin/python -B research/phase3/package.py --verify-registered
research/.venv/bin/python -B research/phase4/evaluate.py verify
```

The report stage regenerates the main and topic reports, model comparison, diagnostics plots and figures. Result rows record their cohort, operating policy, budget and seed. Local elapsed times and CPU timings can vary. Full model binaries are cached under artifacts; only the selected independent-evaluation binary is distributed. Preserve the inputs, the committed freeze, and the research reports when reproducing in a separate checkout. Phase 4 has its own [collection and power protocol](../phase4/EVALUATION_PROTOCOL.md).
