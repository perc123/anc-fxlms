"""Time the Python streaming reference on the same kind of workload as
cpp/bench/bench_fxlms.cpp, for a like-for-like comparison.

    python experiments/bench_python_streaming.py [--samples N] [--reps R]
"""
from __future__ import annotations

import argparse
import statistics
import time

import numpy as np

from anc.streaming import StreamingFxLMS

SAMPLE_RATE_HZ = 48_000
S_HAT = np.array([0.66, 0.0, 0.23, 0.0, -0.03])
DELAY = 2
MU = 0.001


def make_signals(n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(12345)
    t = np.arange(n) / SAMPLE_RATE_HZ
    x = (0.6 * np.sin(2 * np.pi * 120 * t) + 0.3 * np.sin(2 * np.pi * 310 * t)
         + 0.05 * rng.uniform(-1, 1, n))
    e = 0.05 * rng.uniform(-1, 1, n)
    return x, e


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=20_000)
    parser.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()

    x, e = make_signals(args.samples)
    period_ns = 1e9 / SAMPLE_RATE_HZ

    print(f"{args.samples} samples x {args.reps} reps (float32, as in C++)\n")
    print(" length   ns/sample   load@48k")
    for length in (8, 32, 128):
        controller = StreamingFxLMS(length, MU, S_HAT, DELAY, dtype=np.float32)
        x32, e32 = x.astype(np.float32), e.astype(np.float32)
        for xn, en in zip(x32[:1000], e32[:1000]):   # warm-up
            controller.process(xn, en)

        timings = []
        for _ in range(args.reps):
            controller.reset()
            start = time.perf_counter_ns()
            for xn, en in zip(x32, e32):
                controller.process(xn, en)
            timings.append((time.perf_counter_ns() - start) / args.samples)

        median = statistics.median(timings)
        print(f"{length:7d} {median:11.0f} {100 * median / period_ns:9.1f}%")


if __name__ == "__main__":
    main()