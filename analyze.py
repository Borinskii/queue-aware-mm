"""
Paired comparison of policies from an evaluate.py CSV (one row per episode).

For each pair A:B the script averages each policy over its seeds per episode, takes the
per-episode difference A - B (same day, same episode) and reports the mean difference
with a 95% bootstrap confidence interval over episodes (decision D-040).

Usage:
    python analyze.py results/eval_test_queue_fee0.02.csv
    python analyze.py results/eval_test_queue_fee0.02.csv --pairs ppo_queue:ppo_naive --metric exec_pnl_ticks
"""

import argparse

import numpy as np
import pandas as pd

TICK_USD = 12.50
DEFAULT_PAIRS = ["ppo_queue:ppo_naive", "ppo_queue:two_ticks_back", "ppo_queue:no_quote",
                 "ppo_naive:no_quote", "two_ticks_back:one_tick_back"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--pairs", nargs="*", default=None, help="comparisons as A:B (difference A - B)")
    ap.add_argument("--metric", default="pnl_ticks", choices=["pnl_ticks", "exec_pnl_ticks", "reward"])
    ap.add_argument("--n_boot", type=int, default=10_000)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    unit = 1.0 if args.metric == "reward" else TICK_USD      # reward stays in ticks
    label = "ticks" if args.metric == "reward" else "USD"
    df["value"] = df[args.metric] * unit

    # Seed-averaged value per (day, episode) for every policy
    ep = df.groupby(["policy", "day", "ep"])["value"].mean().unstack("policy")
    eps_per_day = ep.groupby("day").size().iloc[0]
    n_days = ep.index.get_level_values("day").nunique()
    print(f"{args.csv}: metric={args.metric} ({label}), {n_days} days x {eps_per_day} episodes, "
          f"policies: {', '.join(ep.columns)}")

    per_day = ep.groupby("day").sum()
    per_day.loc["MEAN"] = per_day.mean()
    print(f"\nPer-day totals ({label}, averaged over seeds):")
    print(per_day.round(0).to_string())

    pairs = args.pairs or [p for p in DEFAULT_PAIRS if all(x in ep.columns for x in p.split(":"))]
    rng = np.random.default_rng(0)
    print(f"\nPaired differences A - B ({label} per day; 95% bootstrap CI over {len(ep)} episodes, "
          f"{args.n_boot} resamples):")
    rows = []
    for pair in pairs:
        a, b = pair.split(":")
        d = (ep[a] - ep[b]).to_numpy()
        n = len(d)
        boot = d[rng.integers(0, n, size=(args.n_boot, n))].mean(axis=1) * eps_per_day
        lo, hi = np.percentile(boot, [2.5, 97.5])
        day_diff = (ep[a] - ep[b]).groupby("day").sum()
        rows.append({"A - B": f"{a} - {b}", "mean/day": d.mean() * eps_per_day, "ci_low": lo, "ci_high": hi,
                     "CI excludes 0": "yes" if lo > 0 or hi < 0 else "no",
                     "t": d.mean() / (d.std(ddof=1) / np.sqrt(n)) if d.std(ddof=1) > 0 else np.nan,
                     "episodes A>B": f"{int((d > 0).sum())}/{n}",
                     "days A>B": f"{int((day_diff > 0).sum())}/{len(day_diff)}"})
    out = pd.DataFrame(rows).set_index("A - B")
    print(out.round({"mean/day": 0, "ci_low": 0, "ci_high": 0, "t": 2}).to_string())


if __name__ == "__main__":
    main()
