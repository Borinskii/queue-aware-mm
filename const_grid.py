"""
Reward landscape over quote offsets: evaluate all 16 constant actions under both fill models.

Shows which fixed quoting rule each fill model makes look best, without any learning.
Days are processed one at a time to keep memory low.

Usage:
    python const_grid.py data/processed --split train
"""

import argparse
from pathlib import Path

import pandas as pd

from config import DEFAULT_FEATURES, DEFAULT_FEE, ENV_KWARGS, SPLITS
from evaluate import ConstantPolicy, action_label, load_days, run_day, summarize
from mm_env import N_ACTIONS, decode_action


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("processed_dir")
    ap.add_argument("--split", choices=list(SPLITS), default="train")
    ap.add_argument("--fee", type=float, default=DEFAULT_FEE)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    feats = tuple(DEFAULT_FEATURES.split(","))
    rows = []
    for name in SPLITS[args.split]:
        day = load_days(args.processed_dir, [name])[0]
        for fm in ("naive", "queue"):
            for k in range(N_ACTIONS):
                policy = ConstantPolicy(*decode_action(k))
                for r in run_day(day, policy, fm, feats, args.fee, **ENV_KWARGS):
                    rows.append({"fill_model": fm, "policy": action_label(k), "run": action_label(k), **r})
        print(f"{name} done", flush=True)
        del day

    df = pd.DataFrame(rows)
    out = args.out or f"results/const_grid_{args.split}_fee{args.fee}.csv"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    cols = ["reward", "pnl_usd", "se_days", "exec_usd", "fills", "markout", "abs_inv"]
    tabs = {fm: summarize(df[df["fill_model"] == fm])[0][cols] for fm in ("naive", "queue")}
    both = pd.concat(tabs, axis=1).sort_values(("queue", "reward"), ascending=False)
    both[("", "naive_rank")] = both[("naive", "reward")].rank(ascending=False).astype(int)
    both[("", "queue_rank")] = both[("queue", "reward")].rank(ascending=False).astype(int)
    both.index.name = "bid/ask"
    print(f"\n=== Constant actions, split={args.split} ({df['day'].nunique()} days), fee={args.fee} ticks, "
          f"env={ENV_KWARGS} ===")
    print("Per-day averages; reward in ticks, pnl/exec in USD; action = bid offset / ask offset, x = no quote.")
    print(both.round({c: 3 if c[1] in ("markout", "abs_inv") else 0 for c in both.columns}).to_string())
    print(f"\nPer-episode rows saved to {out}")


if __name__ == "__main__":
    main()
