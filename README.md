# PhishGuard

PhishGuard estimates phishing risk from a URL's text. FastAPI serves the scanner and prediction API. The repository includes the trained models, which the server loads before accepting requests.

## Run locally

Use Python 3.12. On macOS, install the OpenMP runtime required by XGBoost with `brew install libomp`.

From the repository root on macOS or Linux, run the following commands.

```bash
python3.12 -m venv backend/venv
source backend/venv/bin/activate
python -m pip install -r backend/requirements.txt
python -m uvicorn --app-dir backend server:app
```

On Windows PowerShell, create and activate the environment with `py -3.12 -m venv backend\venv` and `.\backend\venv\Scripts\Activate.ps1`, then run the same install and Uvicorn commands.

Open [the scanner](http://127.0.0.1:8000/scan). The [API docs](http://127.0.0.1:8000/docs) and [health check](http://127.0.0.1:8000/health) are on the same server. The scanner calls `/predict` on the origin that served the page.

To check the API from another terminal, submit a sample URL.

```bash
curl --fail-with-body http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://example.org/"}'
```

## Optional Node frontend server

With FastAPI running on port `8000`, run `npm ci` and `npm start` from the repository root. Open [the frontend on port 3000](http://127.0.0.1:3000/). The Node server forwards `/predict` to the local API.

## Deploy as one service

On Render, create a Python 3.12 web service with the repository root as the working directory. Use `python -m pip install -r backend/requirements.txt` as the build command and `python backend/server.py` as the start command. The server binds to Render's `PORT` environment variable. Set the health check path to `/health` and link users to `/scan` on the service's HTTPS URL.

For a separately hosted static frontend, set the `phishguard-api-url` meta tag in `frontend/index.html` to the public HTTPS prediction endpoint, such as `https://your-service.onrender.com/predict`.

## Model evaluation

PhishGuard uses the shipped three-model ensemble. On 95,969 PhreshPhish URLs from domains outside the bundled training files, it detected 61.34% of phishing URLs. At the same false-positive rate, the newly trained candidate caught 2,748 fewer phishing URLs.

| Benchmark | Classifier and cutoff | Precision | Recall | False-positive rate |
|---|---|---:|---:|---:|
| PhreshPhish | Shipped ensemble | 84.17% | 61.34% | 9.57% |
| PhreshPhish | New candidate, validation cutoff | 72.01% | 76.67% | 24.71% |
| PhreshPhish | New candidate, matched on test | 82.66% | 55.03% | 9.57% |
| November 2026, expanded | Shipped ensemble | 52.31% | 60.08% | 32.92% |
| November 2026, expanded | Shipped XGBoost alone, October cutoff | 53.26% | 61.42% | 32.40% |
| November 2026, expanded | Shipped XGBoost alone, matched on test | 52.92% | 61.58% | 32.92% |

October validation and November testing shared no domains. With its October cutoff frozen, the shipped XGBoost alone caught 17 more of the 1,265 phishing URLs and flagged 11 fewer of the 2,105 presumed-benign URLs than the ensemble. The 95% confidence intervals for both differences included zero. Both classifiers flagged all 178 presumed-benign HTTP homepages. The benign labels came from crawl records on ranked domains, and precision depends on the phishing prevalence in each sample.

The full report includes cohort construction, confusion matrices, the pilot study, and error counts by URL type. [Read the evaluation report](REPORT.md)

### Reproduce the PhreshPhish evaluation

The pinned test release covers September–December 2025. The evaluator excludes domains found in the four available training files. Historical per-model training manifests are unavailable. [PhreshPhish release](https://huggingface.co/datasets/phreshphish/phreshphish/tree/eca603e0ecd4f698f8d4d226c088659e72681239) · [Pinned URL metadata export](https://github.com/aI-area/PhishDetecting/tree/aedc3dd65fd92a187f5c174cd8a93a89588a98f6/dataset/PhreshPhish)

With the Python environment active, download the pinned metadata and score it locally. The evaluator handles the URLs as strings and reports aggregate counts.

```bash
curl --fail --location --output test_url_metadata.csv.gz \
  https://raw.githubusercontent.com/aI-area/PhishDetecting/aedc3dd65fd92a187f5c174cd8a93a89588a98f6/dataset/PhreshPhish/test_url_metadata.csv.gz
python backend/evaluate.py test_url_metadata.csv.gz --from-date 2025-05-24
```

The metadata archive's SHA-256 is `ecc1efc3a8207f91b3953546011da5f35bc17907e7ae96ada6beb6635efa6dd7`.

## Train candidate models

Training and serving use the same URL features. Training deduplicates HTTP(S) and schemeless URLs, discards normalized URLs with conflicting labels, and holds out 20% of domain groups with a fixed seed. To save candidate artifacts in a separate directory, run `python backend/trainModel.py --output-dir candidate-models` from the repository root.

The four bundled CSVs contain 1,876,339 rows. After cleaning, 1,297,225 URLs remained. The split put 275,313 domain groups in training and 68,829 in the holdout, with zero overlap.

### Domain-weighted XGBoost candidate

The candidate adds URL-structure features and weights each training row by the inverse square root of its domain's training frequency. Training uses the same domain split. The validation set controls early stopping and selects the threshold with the highest recall under a 5% validation false-positive budget. The model file stores that threshold for the external comparison.

The fitted candidate used 1,056,363 training URLs and 240,862 validation URLs. Its stored cutoff of `0.56279343` yielded 84.34% recall and a 5.00% false-positive rate on internal validation.

With the environment active and the pinned PhreshPhish metadata downloaded as above, run these commands from the repository root.

```bash
python backend/candidate.py --output backend/candidates/domain_split_xgboost.ubj
python backend/evaluate.py test_url_metadata.csv.gz --from-date 2025-05-24 \
  --candidate backend/candidates/domain_split_xgboost.ubj
```
