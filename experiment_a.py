"""
Experiment A: backtest optimism of the naive fill model.

Runs fixed-spread baselines over full trading days under both fill models
(same data, same strategy) and reports the gap.

Usage:
    python experiment_a.py data/processed --out results/experiment_a.csv
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mm_env import MarketMakingEnv, encode_action, load_day

STRATEGIES = {
    "join_best": encode_action(0, 0),     # quote at best bid and best ask
    "one_tick_back": encode_action(1, 1), # quote one tick behind the best
}


def run_day(day, fill_model, action, **env_kwargs):
    env = MarketMakingEnv([day], fill_model=fill_model, episode_len=None, **env_kwargs)
    env.reset(options={"day_index": 0})
    done, info = False, {}
    total_reward = 0.0
    while not done:
        _, r, done, _, info = env.step(action)
        total_reward += r
    info["reward"] = total_reward
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("processed_dir")
    ap.add_argument("--out", default="results/experiment_a.csv")
    ap.add_argument("--fee", type=float, default=0.1, help="fee per contract in ticks")
    ap.add_argument("--max_inv", type=int, default=10)
    args = ap.parse_args()

    files = sorted(Path(args.processed_dir).glob("*.npz"))
    rows = []
    for f in files:
        t0 = time.time()
        day = load_day(f)
        for strat, action in STRATEGIES.items():
            for model in ("naive", "queue"):
                s = run_day(day, model, action, fee_ticks=args.fee, max_inv=args.max_inv)
                rows.append({"day": f.stem, "strategy": strat, "fill_model": model, **s})
        print(f"{f.stem} done in {time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    summary = (df.groupby(["strategy", "fill_model"])
                 .agg(pnl_usd_mean=("pnl_usd", "mean"), pnl_usd_std=("pnl_usd", "std"),
                      fills_per_day=("n_fills", "mean"), edge_ticks=("edge_ticks", "mean"),
                      markout_ticks=("markout_ticks", "mean"))
                 .round(2))
    print("\n=== Daily averages over", df["day"].nunique(), "days ===")
    print(summary.to_string())
    print(f"\nPer-day results saved to {args.out}")


if __name__ == "__main__":
    main()
