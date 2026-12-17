"""
Per-day price diagnostics from preprocessed files: RTH drift and 1-second volatility.

Usage:
    python diagnostics.py data/processed
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config import SPLITS

rows = []
for split in ("train", "val", "test"):
    for name in SPLITS[split]:
        z = np.load(Path(sys.argv[1]) / f"{name}.npz")
        mid = (z["best_bid"] + z["best_ask"]) / 2.0          # in ticks
        d = np.diff(mid)
        rows.append({"split": split, "day": name, "open": mid[0] / 4, "close": mid[-1] / 4,
                     "drift_ticks": mid[-1] - mid[0], "drift_pct": 100 * (mid[-1] / mid[0] - 1),
                     "std_1s_ticks": d.std(), "mean_abs_1s": np.abs(d).mean(),
                     "range_ticks": mid.max() - mid.min()})
df = pd.DataFrame(rows)
print(df.round(3).to_string(index=False))
print("\nPer split (drift = sum over days; others = mean):")
print(df.groupby("split", sort=False).agg(days=("day", "count"), drift_ticks=("drift_ticks", "sum"),
                                         drift_pct=("drift_pct", "sum"), std_1s_ticks=("std_1s_ticks", "mean"),
                                         range_ticks=("range_ticks", "mean")).round(3).to_string())
