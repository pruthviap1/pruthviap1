"""An English text-screening experiment with an explicit review policy."""
import csv
from pathlib import Path
import re
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"https?://\S+", " link ", text)
    text = re.sub(r"(?<!\w)@\w+", " username ", text)
    return " ".join(text.split())


def load(path):
    groups = {s: ([], []) for s in ("train", "validation", "test")}
    seen = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for line, row in enumerate(csv.DictReader(handle, delimiter="\t"), 2):
            text = normalize(row["text"])
            split = row["split"]
            if not text or text in seen or split not in groups or row["label"] not in {"0", "1"}:
                raise ValueError(f"Invalid or duplicate example at line {line}")
            seen.add(text)
            groups[split][0].append(text)
            groups[split][1].append(int(row["label"]))
    if not all(set(labels) == {0, 1} for texts, labels in groups.values()):
        raise ValueError("Every split needs both labels")
    return groups


def candidates():
    return {
        "word_logistic": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            LogisticRegression(C=4, class_weight="balanced", max_iter=1000, random_state=12)),
        "character_svm": make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
            LinearSVC(C=1, class_weight="balanced", random_state=12)),
    }


def choose(train, validation):
    x, y = train
    vx, vy = validation
    models, rows = candidates(), []
    for name, model in models.items():
        model.fit(x, y)
        scores = model.decision_function(vx)
        for cutoff in (0.0, .15, -.15, .30, -.30):
            predicted = scores >= cutoff
            rows.append({"model": name, "cutoff": cutoff,
                         "validation_f1": float(f1_score(vy, predicted, zero_division=0))})
    winner = max(rows, key=lambda x: (x["validation_f1"], -abs(x["cutoff"])))
    return models[winner["model"]], winner, rows


def evaluate(data):
    model, selected, scores = choose(data["train"], data["validation"])
    text, labels = data["test"]
    y = model.decision_function(text) >= selected["cutoff"]
    tn, fp, fn, tp = confusion_matrix(labels, y, labels=[0, 1]).ravel()
    report = {"sizes": {k: len(v[0]) for k, v in data.items()},
              "selected": selected, "candidates": scores,
              "test": {"precision": float(precision_score(labels, y, zero_division=0)),
                       "recall": float(recall_score(labels, y, zero_division=0)),
                       "f1": float(f1_score(labels, y, zero_division=0)),
                       "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)},
              "review_test_rows": [int(i+1) for i in np.flatnonzero(y != labels)]}
    return model, report


def review(model, cutoff, message):
    value = normalize(message)
    if not value or len(value) > 2000:
        raise ValueError("Use a message of 1 to 2,000 characters")
    if model[0].transform([value]).nnz == 0:
        return {"decision": "review", "reason": "no known features"}
    margin = float(model.decision_function([value])[0] - cutoff)
    if abs(margin) < .15:
        decision = "review"
    else:
        decision = "flag for review" if margin > 0 else "no flag"
    return {"decision": decision, "margin_from_cutoff": round(margin, 4)}
