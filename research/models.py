import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from common import EXTENDED, HISTORICAL, LEGACY, ROOT, SHIPPED
from candidate import load_candidate
from features import feature_frame
from predict import load_models


def original_models():
    candidate, threshold = load_candidate(ROOT/'backend/candidates/domain_split_xgboost.ubj')
    return dict(zip(SHIPPED, load_models(), strict=True), candidate=candidate), threshold


def legacy_predictions(models, frame):
    scores, confidences, predictions = [], [], []
    for name in SHIPPED:
        model = models[name]
        assert list(model.classes_) == [0, 1]
        label = model.predict(frame)
        probability = model.predict_proba(frame)
        predictions.append(label == 0)
        confidences.append(probability[np.arange(len(frame)), label])
        scores.append(probability[:, 0])
    winner = np.argmax(confidences, axis=0)
    index = np.arange(len(frame))
    return (dict(zip(SHIPPED, scores), ensemble=np.array(scores)[winner, index]),
            dict(zip(SHIPPED, predictions), ensemble=np.array(predictions)[winner, index]),
            winner)


def historical_scores(models, meta, x, threshold):
    frames = []
    for start in range(0, len(meta), 8192):
        urls = meta.url.iloc[start:start + 8192]
        scores, decisions, winner = legacy_predictions(models, feature_frame(urls))
        scores['candidate'] = models['candidate'].predict_proba(x.iloc[start:start + 8192])[:, 1]
        decisions['candidate'] = scores['candidate'] >= threshold
        frames.append(pd.DataFrame(dict(scores, winner=winner, **{'pred_' + k: v for k, v in decisions.items()})))
    return pd.concat(frames, ignore_index=True)


def cap(y, scores, allowed):
    """Lowest deterministic threshold excluding the first disallowed negative tie."""
    negatives = np.sort(scores[y == 0])
    if not len(negatives):
        raise ValueError('FPR requires negatives')
    if allowed >= len(negatives):
        return 0.
    return float(np.nextafter(negatives[-allowed-1], scores.dtype.type(np.inf)))


def freeze(y, scores, budget):
    if len(np.unique(y)) != 2:
        raise ValueError('Threshold selection needs both classes')
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    ok = np.flatnonzero((fpr <= budget) & np.isfinite(thresholds))
    if not len(ok):
        return float(np.nextafter(scores.max(), scores.dtype.type(np.inf)))
    return float(thresholds[ok[np.argmax(tpr[ok])]])


def ratio(a, b):
    return float(a / b) if b else None


def metrics(y, step, scores=None):
    y = np.asarray(y, dtype=bool)
    step = np.asarray(step, dtype=bool)
    tp = int(np.sum(y & step))
    fp = int(np.sum(~y & step))
    tn = int(np.sum(~y & ~step))
    fn = int(np.sum(y & ~step))
    result = dict(tp=tp, fp=fp, tn=tn, fn=fn, precision=ratio(tp, tp+fp),
                  recall=ratio(tp, tp+fn), fpr=ratio(fp, fp+tn),
                  fnr=ratio(fn, tp+fn), f1=ratio(2*tp, 2*tp+fp+fn))
    if scores is not None:
        result.update(ranking(y, scores))
    return result


def ranking(y, scores):
    if np.unique(y).size < 2:
        return dict(ap=None, roc_auc=None)
    return dict(ap=float(average_precision_score(y, scores)), roc_auc=float(roc_auc_score(y, scores)))
