# Network Anomaly Detection

> This folder preserves the first version. Visit the **[Network Anomaly Detection repository](https://github.com/pruthviap1/network-anomaly-detection)** for the current code, setup instructions and test runs.

An offline scikit-learn pipeline ranks aggregated traffic records for defensive review. It reads summary columns only. It never connects to monitored machines, captures packets or blocks traffic.

## Run the example

Open the `network-anomaly-detection` folder in your terminal. Use Python 3.12 in a fresh virtual environment.

```bash
python -m pip install -r requirements.txt
python app.py --demo
python -m unittest discover -v
```

The [recorded example](demo-metrics.json) uses 1,000 synthetic normal flows for fitting, a separate 400 normal records for threshold calibration and 500 test records with 60 simulated outliers. The synthetic patterns overlap with ordinary activity.

| Calibration target | True alerts | False alerts | Missed outliers | Recall |
| --- | ---: | ---: | ---: | ---: |
| 1% | 5 | 5 | 55 | 8.3% |
| 3% | 11 | 15 | 49 | 18.3% |
| 10% | 33 | 37 | 27 | 55.0% |

These are operating points on the same synthetic test set. The default 3% run had ROC AUC 0.876 but detected just 11 of 60 outliers. A ranking score alone does not say how many cases a reviewer will see. Try `python app.py --demo --rate 0.10` to explore the trade-off. Real performance is unknown.

## Use approved, anonymized records

Supply one row per flow in chronological order. For example, a CSV can begin with these two lines.

```csv
duration_s,packets,bytes_in,bytes_out,protocol,label
1.25,15,8400,1050,tcp,0
```

Use `tcp`, `udp` or `other`. The label is 0 for normal and 1 for anomalous. The oldest 60% supply training data, the next 20% calibrate the cutoff and the final 20% measure performance. The first two subsets exclude positive examples. Use at least 32 eligible training and 20 eligible calibration rows, with both labels in the test split.

```bash
python app.py --csv private/history.csv --rate 0.03
python app.py --csv private/history.csv --score private/new.csv
```

The second command also scores new records with the same columns except the label. It reports the highest scoring alert rows by line number. Keep private telemetry outside Git.

## Method

[Feature engineering](flows.py) validates records and computes log-transformed counts, bytes per packet, volume per second and outbound share. A 10 ms denominator floor handles zero-duration summaries. A dictionary vectorizer encodes protocol categories without test-set fitting.

[Isolation Forest](detector.py) fits the normal baseline. Larger negated scores indicate more unusual records. The calibration quantile sets an alert threshold, and the report includes average precision, ROC AUC, F1 and all four confusion counts. An unusual flow is a reason for human review, never proof of an incident.

The synthetic experiment uses fixed seeds. Small numerical differences across package versions can change a threshold near a tie. A deployment evaluation would require independent time windows and verified labels.
