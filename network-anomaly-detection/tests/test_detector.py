import tempfile
import unittest
from pathlib import Path
import numpy as np

from app import ordered_split, run
from flows import Flow, load_csv, synthetic
from detector import fit


class FlowTests(unittest.TestCase):
    def test_zero_duration_and_bytes(self):
        x = Flow(0, 2, 0, 0, "udp").features()
        self.assertEqual(x["log_rate"], 0)
        self.assertEqual(x["outgoing_share"], 0)

    def test_bad_record(self):
        for value in [-1, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                Flow(value, 7, 140, 80, "tcp").features()

    def test_csv_parser(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "flows.csv"
            p.write_text("duration_s,packets,bytes_in,bytes_out,protocol,label\n2,5,2,8,TCP,0\n")
            rows, labels = load_csv(p)
            self.assertEqual(rows[0]["outgoing_share"], .8)
            self.assertEqual(labels.tolist(), [0])

    def test_chronology_and_positive_exclusion(self):
        a,b,c,d = ordered_split(list(range(10)), [1,0,0,0,0,0,1,0,0,1])
        self.assertEqual((a,b,c,d), ([1,2,3,4,5], [7], [8,9], [0,1]))

    def test_rate_tradeoff(self):
        tr = synthetic(100, 1)[0]
        cal = synthetic(80, 2)[0]
        self.assertGreaterEqual(fit(tr, cal, .01).threshold, fit(tr, cal, .1).threshold)

    def test_unlabeled_or_one_class_test_rejected(self):
        x, y = synthetic(50, 17)
        with self.assertRaises(ValueError):
            fit(x, synthetic(40, 12)[0]).evaluate(x, y)

    def test_counts_cover_holdout(self):
        r = run()
        self.assertEqual(sum(r["counts"].values()), 500)
        self.assertEqual(r["counts"]["tp"] + r["counts"]["fn"], 60)
        self.assertLessEqual(r["calibration_alert_rate"], .03)
