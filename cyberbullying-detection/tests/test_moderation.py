from pathlib import Path
import tempfile
import unittest

from app import DATA
from moderation import evaluate, load, normalize, review


class TextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load(DATA)
        cls.model, cls.results = evaluate(cls.data)

    def test_handle_and_link_replacement(self):
        self.assertEqual(normalize("HI @SomeUser  https://example.com"), "hi username link")

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            review(self.model, 0, "    ")

    def test_unknown_input(self):
        result = review(self.model, 0, "🟢🟢")
        self.assertEqual(result["decision"], "review")

    def test_duplicate_normalized_message_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "fixture.tsv"
            target.write_text("split\tlabel\ttext\ntrain\t1\tBAD\ntest\t1\tbad\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load(target)

    def test_holdout_does_not_change_selection(self):
        altered = dict(self.data)
        rows, labels = altered["test"]
        altered["test"] = (rows, [1-y for y in labels])
        self.assertEqual(evaluate(altered)[1]["selected"], self.results["selected"])

    def test_error_review_matches_counts(self):
        metrics = self.results["test"]
        self.assertEqual(len(self.results["review_test_rows"]), metrics["fp"]+metrics["fn"])
        self.assertEqual(sum(metrics[k] for k in ["tp", "tn", "fp", "fn"]),
                         len(self.data["test"][0]))
