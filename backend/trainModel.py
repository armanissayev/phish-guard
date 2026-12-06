from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from features import feature_frame
from training_data import DATA_DIR, LABELS, deduplicate_urls, domain_split, training_urls


def train_models(data_dir: Path, output_dir: Path) -> None:
    samples, cleaning = deduplicate_urls(training_urls(data_dir))
    groups = np.array([sample.domain for sample in samples])
    labels = np.array([LABELS[sample.label] for sample in samples])
    train, test = domain_split(groups)
    print(f"URL preparation: {dict(cleaning)}, {len(samples)} URLs retained")
    print(f"Training: {dict(Counter(samples[i].label for i in train))}, {len(set(groups[train]))} domains")
    print(f"Holdout: {dict(Counter(samples[i].label for i in test))}, {len(set(groups[test]))} domains")

    X_train = feature_frame(samples[index].url for index in train)
    X_test = feature_frame(samples[index].url for index in test)
    y_train, y_test = labels[train], labels[test]
    calibration = list(GroupKFold(n_splits=3).split(X_train, y_train, groups[train]))
    models = {
        "random_forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "svm": CalibratedClassifierCV(
            LinearSVC(dual="auto", random_state=42, max_iter=1000), cv=calibration
        ),
        "logistic_regression": LogisticRegression(random_state=42, max_iter=1000),
        "xgboost": XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42),
    }
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        print(f"\n{name}")
        print(classification_report(y_test, predictions, labels=[0, 1],
                                    target_names=["phishing", "legitimate"], zero_division=0))
        print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, output_dir / f"{name}_model.pkl")


if __name__ == "__main__":
    parser = ArgumentParser(description="Train PhishGuard models with a domain-disjoint holdout.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR.parent / "models")
    args = parser.parse_args()
    train_models(args.data_dir, args.output_dir)
