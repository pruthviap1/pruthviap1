"""Compare two text classifiers and optionally review one message."""
import argparse
import json
from pathlib import Path

from moderation import evaluate, load, review

DATA = Path(__file__).with_name("examples.tsv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true")
    group.add_argument("--text")
    group.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    model, report = evaluate(load(args.data))
    cutoff = report["selected"]["cutoff"]
    if args.demo:
        examples = ["Could you explain your solution?", "Nobody wants you here",
                    "They kept calling me a loser", "🟢🟢"]
        output = {"model": report["selected"], "test": report["test"],
                  "examples": [{"text": t, **review(model, cutoff, t)} for t in examples]}
    elif args.text is not None:
        output = review(model, cutoff, args.text)
    else:
        output = report
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
