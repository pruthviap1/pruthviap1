"""Load aggregated, ordered flow summaries. No packet capture or network access."""
import csv
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

FIELDS = ("duration_s", "packets", "bytes_in", "bytes_out", "protocol")


@dataclass(frozen=True)
class Flow:
    duration_s: float
    packets: int
    bytes_in: int
    bytes_out: int
    protocol: str

    def features(self):
        if not math.isfinite(self.duration_s) or self.duration_s < 0:
            raise ValueError("Expected finite nonnegative duration")
        if self.packets < 1 or min(self.bytes_in, self.bytes_out) < 0:
            raise ValueError("Expected positive packets and nonnegative bytes")
        if self.protocol not in {"tcp", "udp", "other"}:
            raise ValueError("Protocol must be tcp, udp or other")
        total = self.bytes_in + self.bytes_out
        return {"protocol": self.protocol, "log_seconds": math.log1p(self.duration_s),
                "log_packets": math.log1p(self.packets), "log_bytes": math.log1p(total),
                "log_bytes_per_packet": math.log1p(total / self.packets),
                "log_rate": math.log1p(total / max(self.duration_s, .01)),
                "outgoing_share": self.bytes_out / max(1, total)}


def load_csv(path, labeled=True):
    rows, labels = [], []
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for index, item in enumerate(csv.DictReader(handle), 2):
            try:
                flow = Flow(float(item["duration_s"]), int(item["packets"]),
                            int(item["bytes_in"]), int(item["bytes_out"]),
                            item["protocol"].strip().lower())
                row = flow.features()
                if labeled:
                    if item["label"] not in {"0", "1"}:
                        raise ValueError("Use label 0 or 1")
                    labels.append(int(item["label"]))
                rows.append(row)
            except (ValueError, TypeError, KeyError, AttributeError) as error:
                raise ValueError(f"Invalid input on CSV line {index}: {error}") from error
    if not rows:
        raise ValueError("The CSV contains no observations")
    return rows, np.array(labels, dtype=int)


def synthetic(n, seed, unusual=0):
    """Fictional telemetry with overlapping activity distributions."""
    if not 0 <= unusual <= n:
        raise ValueError("Check the number of unusual observations")
    rng = np.random.default_rng(seed)
    rows, labels = [], rng.permutation([1]*unusual + [0]*(n-unusual))
    for label in labels:
        proto = str(rng.choice(["tcp", "udp", "other"], p=[.73, .24, .03]))
        seconds = float(rng.lognormal(1.7, 1.1))
        packets = max(1, int(rng.lognormal(3.4, .8)))
        volume = int(packets * rng.uniform(80, 1250))
        share = rng.beta(2, 5)
        if label:
            if rng.random() < .5:
                share = rng.beta(7, 1.4)
                volume = int(volume * rng.uniform(1.3, 3.8))
            else:
                seconds *= .08
                packets *= 6
                volume *= 5
        out = int(volume * share)
        rows.append(Flow(seconds, packets, volume-out, out, proto).features())
    return rows, labels
