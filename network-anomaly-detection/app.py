"""Score previously aggregated network flow records for defensive review."""
import argparse
import json
from pathlib import Path

import numpy as np

from detector import fit
from flows import load_csv, synthetic


def ordered_split(rows, labels):
    n = len(rows)
    a, b = int(.6*n), int(.8*n)
    train = [x for x, y in zip(rows[:a], labels[:a]) if y == 0]
    calibration = [x for x, y in zip(rows[a:b], labels[a:b]) if y == 0]
    return train, calibration, rows[b:], labels[b:]


def run(csv=None, rate=.03, score=None):
    if csv:
        train, cal, test, labels = ordered_split(*load_csv(csv))
    else:
        train, _ = synthetic(1000, 11)
        cal, _ = synthetic(400, 12)
        test, labels = synthetic(500, 13, 60)
    detector = fit(train, cal, rate)
    result = {"source": "ordered CSV" if csv else "synthetic",
              "training_normal": len(train), "calibration_normal": len(cal),
              "requested_alert_rate": rate, **detector.evaluate(test, labels)}
    if score:
        if not csv:
            raise ValueError("Supply a labeled historical CSV for the baseline")
        rows, _ = load_csv(score, labeled=False)
        scores = detector.scores(rows)
        result["incoming"] = {"count": len(rows), "alerts": int((scores > detector.threshold).sum()),
                              "top_alerts": [
                                  {"csv_line": int(i)+2, "score": float(scores[i])}
                                  for i in np.argsort(-scores)[:10] if scores[i] > detector.threshold]}
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true")
    group.add_argument("--csv", type=Path)
    cli.add_argument("--score", type=Path, help="An additional unlabeled CSV")
    cli.add_argument("--rate", type=float, default=.03)
    args = cli.parse_args()
    print(json.dumps(run(args.csv, args.rate, args.score), indent=2))
