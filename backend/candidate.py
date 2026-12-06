from argparse import ArgumentParser
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_score, roc_curve
from xgboost import XGBClassifier

from features import candidate_feature_frame
from training_data import DATA_DIR, deduplicate_urls, domain_split, training_urls


def train_candidate(data_dir: Path, output: Path) -> None:
    samples, _ = deduplicate_urls(training_urls(data_dir))
    groups = [sample.domain for sample in samples]
    train, validation = domain_split(groups)
    assert {groups[i] for i in train}.isdisjoint({groups[i] for i in validation})
    print(f"Training on {len(train):,} URLs, validating on {len(validation):,}", flush=True)

    counts = Counter(groups[index] for index in train)
    weights = np.fromiter((1 / np.sqrt(counts[groups[i]]) for i in train), dtype='float32')
    weights /= weights.mean()
    X_train = candidate_feature_frame(samples[i].url for i in train)
    X_validation = candidate_feature_frame(samples[i].url for i in validation)
    y_train = np.fromiter((samples[i].label == 'phishing' for i in train), dtype='int8')
    y_validation = np.fromiter((samples[i].label == 'phishing' for i in validation), dtype='int8')
    print("Fitting the domain-weighted XGBoost candidate", flush=True)

    model = XGBClassifier(
        n_estimators=400, max_depth=6, min_child_weight=16, learning_rate=0.06,
        subsample=0.85, colsample_bytree=0.9, reg_lambda=4, tree_method='hist',
        eval_metric='aucpr', early_stopping_rounds=35, n_jobs=4, random_state=42,
    )
    model.fit(X_train, y_train, sample_weight=weights, eval_set=[(X_validation, y_validation)], verbose=25)
    scores = model.predict_proba(X_validation)[:, 1]
    fpr, recall, thresholds = roc_curve(y_validation, scores, drop_intermediate=False)
    eligible = np.flatnonzero((fpr <= 0.05) & np.isfinite(thresholds))
    if not eligible.size:
        raise ValueError("No validation threshold meets the 5% false-positive budget")
    choice = eligible[np.argmax(recall[eligible])]
    threshold = float(thresholds[choice])
    precision = precision_score(y_validation, scores >= threshold, zero_division=0)
    print(f"Validation threshold {threshold:.8f}, precision {precision:.4%}, "
          f"recall {recall[choice]:.4%}, false-positive rate {fpr[choice]:.4%}", flush=True)

    model.get_booster().set_attr(phishguard_threshold=repr(threshold))
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(output)
    print(f"Saved candidate to {output}", flush=True)


def load_candidate(path: Path) -> tuple[XGBClassifier, float]:
    model = XGBClassifier(n_jobs=4)
    model.load_model(path)
    threshold = model.get_booster().attr('phishguard_threshold')
    if threshold is None:
        raise ValueError("Candidate model has no saved phishing threshold")
    return model, float(threshold)


def candidate_predictions(model: XGBClassifier, threshold: float, urls: Sequence[str]) -> list[str]:
    scores = model.predict_proba(candidate_feature_frame(urls))[:, 1]
    return ['phishing' if score >= threshold else 'legitimate' for score in scores]


if __name__ == '__main__':
    parser = ArgumentParser(description="Train a separate PhishGuard XGBoost candidate.")
    parser.add_argument('--data-dir', type=Path, default=DATA_DIR)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    train_candidate(args.data_dir, args.output)
