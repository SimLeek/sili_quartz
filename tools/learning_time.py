"""The self-predictor's learning time in a run, and the critic discount that covers it.

    python tools/learning_time.py RUN [--window 50]

bend_proofs/learning_progress: learning progress costs before it pays (new structure raises the predictor's
error, then learning brings it down), so a critic carrying the payoff needs a horizon 1/(1 - gamma) of at
least the learning time. From the run's trainer.jsonl selfpred_err (one value per learner step): a jump is
an error above its trailing median (--window steps) by more than 3 median absolute deviations; its
learning time is the number of steps until the error is back at or below that median. Prints the jumps,
the median learning time L, and gamma = 1 - 1/L (at least the --critic-gamma horizon, 10 steps).
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path


def learning_times(err: list[float], window: int) -> list[int]:
    times, i = [], window
    while i < len(err):
        past = err[i - window:i]
        med = st.median(past)
        mad = st.median([abs(x - med) for x in past]) or 1e-12
        if err[i] > med + 3 * mad:
            j = i + 1
            while j < len(err) and err[j] > med:
                j += 1
            if j < len(err):
                times.append(j - i)
            i = j + 1
        else:
            i += 1
    return times


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--min-horizon", type=int, default=10, help="the base critic's horizon, 1/(1 - 0.9)")
    a = ap.parse_args()
    err = [json.loads(l)["selfpred_err"] for l in open(a.run / "trainer.jsonl") if '"selfpred_err"' in l]
    times = learning_times(err, a.window)
    if not times:
        print(json.dumps({"steps": len(err), "jumps": 0}))
        return
    L = max(a.min_horizon, int(round(st.median(times))))
    print(json.dumps({"steps": len(err), "jumps": len(times), "learning_time_median": st.median(times),
                      "learning_time_p90": sorted(times)[int(0.9 * len(times)) - 1] if len(times) > 1 else times[0],
                      "horizon": L, "progress_gamma": round(1 - 1 / L, 4)}))


if __name__ == "__main__":
    main()
