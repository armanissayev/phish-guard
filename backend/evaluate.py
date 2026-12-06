import csv
import gzip
import json
from argparse import ArgumentParser
from collections.abc import Iterator
from datetime import date
from pathlib import Path

from sklearn.metrics import confusion_matrix

from candidate import candidate_predictions, load_candidate
from predict import predict_urls
from training_data import DATA_DIR, deduplicate_urls, training_domains


def benchmark_urls(path: Path, earliest: date) -> Iterator[tuple[str, str]]:
    open_file = gzip.open if path.suffix == ".gz" else open
    labels = {"phish": "phishing", "benign": "legitimate"}
    with open_file(path, "rt", encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"url", "source_label", "collection_date"}.issubset(rows.fieldnames or ()):
            raise ValueError("Benchmark must have url, source_label and collection_date columns")
        for row in rows:
            if date.fromisoformat(row["collection_date"]) >= earliest:
                yield row["url"] or "", labels[row["source_label"]]


def classification_metrics(actual: list[str], predicted: list[str]) -> dict:
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=["legitimate", "phishing"]).ravel().tolist()
    return {
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn),
        "false_positive_rate": fp / (fp + tn),
    }


def evaluate(benchmark: Path, reference_dir: Path, earliest: date, candidate_path: Path | None = None) -> dict:
    seen_domains = training_domains(reference_dir)
    candidates, cleaning = deduplicate_urls(benchmark_urls(benchmark, earliest), require_scheme=True)
    holdout = [sample for sample in candidates if sample.domain not in seen_domains]
    actual = [sample.label for sample in holdout]
    if set(actual) != {"phishing", "legitimate"}:
        raise ValueError("The domain-disjoint benchmark must contain both classes")

    candidate = load_candidate(candidate_path) if candidate_path is not None else None
    shipped_predictions = []
    compared_predictions = []
    for offset in range(0, len(holdout), 4096):
        urls = [sample.url for sample in holdout[offset:offset + 4096]]
        shipped_predictions.extend(result["prediction"] for result in predict_urls(urls))
        if candidate is not None:
            model, threshold = candidate
            compared_predictions.extend(candidate_predictions(model, threshold, urls))

    cohort = {
        "earliest_collection_date": earliest.isoformat(),
        "benchmark_rows_on_or_after_date": cleaning["input"],
        "invalid_or_missing_http_scheme": cleaning["invalid"],
        "repeated_urls_removed": cleaning["duplicates"],
        "conflicting_url_keys_removed": cleaning["conflicting_keys"],
        "reference_domains": len(seen_domains),
        "rows_excluded_by_domain_overlap": len(candidates) - len(holdout),
        "evaluated_urls": len(holdout),
        "evaluated_domains": len({sample.domain for sample in holdout}),
    }
    shipped = classification_metrics(actual, shipped_predictions)
    if candidate is None:
        return {**cohort, **shipped}

    return {
        "benchmark": cohort,
        "shipped": shipped,
        "candidate": {"threshold": candidate[1], **classification_metrics(actual, compared_predictions)},
    }


if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluate the bundled classifier on PhreshPhish URL metadata.")
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--reference-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--from-date", type=date.fromisoformat, required=True)
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.benchmark, args.reference_dir, args.from_date, args.candidate), indent=2))
