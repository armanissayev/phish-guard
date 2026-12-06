from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

import joblib

from features import extract_url_features as extract_url_features
from features import feature_frame


@cache
def load_models() -> tuple[Any, Any, Any]:
    model_dir = Path(__file__).resolve().parent / 'models'
    return (
        joblib.load(model_dir / 'xgboost_model.pkl'),
        joblib.load(model_dir / 'svm_model.pkl'),
        joblib.load(model_dir / 'logistic_regression_model.pkl'),
    )



def predict_urls(urls: Sequence[str]) -> list[dict[str, Any]]:
    """Score URLs with the same model selection and tie order as the API."""
    if not urls:
        return []

    features = feature_frame(urls)
    models = (
        ("xgboost", "XGBoost"),
        ("svm", "SVM"),
        ("logistic_regression", "Logistic Regression"),
    )
    predictions_by_model = []
    for model in load_models():
        labels = model.predict(features)
        probabilities = model.predict_proba(features)
        predictions_by_model.append(zip(labels, probabilities))

    results = []
    for url, model_rows in zip(urls, zip(*predictions_by_model)):
        confidences = {}
        model_predictions = {}
        for (key, name), (label, probabilities) in zip(models, model_rows):
            # The bundled models label phishing as 0 and legitimate as 1.
            confidence = float(probabilities[label])
            confidences[(key, name)] = confidence
            model_predictions[key] = {
                "prediction": "legitimate" if label == 1 else "phishing",
                "confidence": round(confidence, 4),
            }

        best_key, best_model = max(confidences, key=confidences.__getitem__)
        results.append({
            "url": url,
            **model_predictions[best_key],
            "best_model": best_model,
            "model_predictions": model_predictions,
        })
    return results


def predict_url(url: str) -> dict[str, Any]:
    return predict_urls([url])[0]

# For testing
if __name__ == "__main__":
    test_urls = [
        "https://www.google.com",
        "https://secure-banking.login-account.com/verify",
        "https://www.amazon.com/dp/B084DWCZY6/"
    ]

    print("Testing URL prediction with all models:\n")

    for test_url in test_urls:
        result = predict_url(test_url)
        print(f"URL: {result['url']}")
        print(f"Prediction: {result['prediction']} (Confidence: {result['confidence']})")
        print(f"Best model: {result['best_model']}")
        print("\nAll model predictions:")
        for model, data in result['model_predictions'].items():
            print(f"  {model.capitalize()}: {data['prediction']} (Confidence: {data['confidence']})")
        print("\n" + "-"*50 + "\n")
