"""Counters and timing histograms, written out in the text format Prometheus reads."""

from __future__ import annotations

import threading

BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)


class Metrics:
    def __init__(self, prefix="llm"):
        self.prefix, self.lock = prefix, threading.Lock()
        self.counters, self.histograms, self.gauges = {}, {}, {}

    def add(self, name, amount=1):
        with self.lock:
            self.counters[name] = self.counters.get(name, 0) + amount

    def observe(self, name, seconds):
        """Add one timing to a histogram: a count for every bucket it fits in, plus the sum and the total count."""
        with self.lock:
            counts, total, n = self.histograms.get(name, ([0] * len(BUCKETS), 0.0, 0))
            self.histograms[name] = ([c + (seconds <= b) for c, b in zip(counts, BUCKETS)], total + seconds, n + 1)

    def gauge(self, name, read):
        """A value that is read when the metrics are asked for, such as the length of the waiting line."""
        self.gauges[name] = read

    def count(self, name):
        return self.counters.get(name, 0)

    def render(self):
        lines = []
        with self.lock:
            for name in sorted(self.counters):
                lines += [f"# TYPE {self.prefix}_{name}_total counter", f"{self.prefix}_{name}_total {self.counters[name]}"]
            for name in sorted(self.gauges):
                lines += [f"# TYPE {self.prefix}_{name} gauge", f"{self.prefix}_{name} {self.gauges[name]()}"]
            for name in sorted(self.histograms):
                counts, total, n = self.histograms[name]
                lines.append(f"# TYPE {self.prefix}_{name} histogram")
                lines += [f'{self.prefix}_{name}_bucket{{le="{b}"}} {c}' for b, c in zip(BUCKETS, counts)]
                lines += [f'{self.prefix}_{name}_bucket{{le="+Inf"}} {n}', f"{self.prefix}_{name}_sum {total:.6f}", f"{self.prefix}_{name}_count {n}"]
        return "\n".join(lines) + "\n"
