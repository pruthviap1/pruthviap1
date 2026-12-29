"""Learn a normal baseline, then calibrate a threshold independently."""
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.pipeline import make_pipeline


@dataclass
class Detector:
    model: object
    threshold: float
    validation_alert_rate: float

    def scores(self, rows):
        return -self.model.score_samples(rows)

    def evaluate(self, rows, labels):
        if len(rows) != len(labels) or set(labels) != {0, 1}:
            raise ValueError("Evaluation needs both classes and one label per row")
        scores = self.scores(rows)
        flagged = scores > self.threshold
        tn, fp, fn, tp = confusion_matrix(labels, flagged, labels=[0, 1]).ravel()
        p, r, f, _ = precision_recall_fscore_support(labels, flagged, average="binary",
                                                      zero_division=0)
        return {"test_rows": len(rows), "threshold": self.threshold,
                "calibration_alert_rate": self.validation_alert_rate,
                "precision": float(p), "recall": float(r), "f1": float(f),
                "average_precision": float(average_precision_score(labels, scores)),
                "roc_auc": float(roc_auc_score(labels, scores)),
                "counts": dict(zip(["tn", "fp", "fn", "tp"], map(int, [tn, fp, fn, tp])))}


def fit(train, calibration, rate=.03):
    if not 0 < rate < .5 or len(train) < 32 or len(calibration) < 20:
        raise ValueError("Use at least 32 training and 20 calibration flows, with 0 < rate < .5")
    model = make_pipeline(DictVectorizer(sparse=False),
                          IsolationForest(n_estimators=160, random_state=17, n_jobs=1))
    model.fit(train)
    scores = -model.score_samples(calibration)
    threshold = float(np.quantile(scores, 1 - rate, method="higher"))
    return Detector(model, threshold, float((scores > threshold).mean()))
