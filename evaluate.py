"""
Evaluate policies (PPO checkpoints and rule-based baselines).

Each day is split into consecutive non-overlapping episodes of EPISODE_LEN steps
(13 x 30 min), the same episode format the agents are trained on.

Usage:
    python evaluate.py data/processed --split val --fill_model queue
    python evaluate.py data/processed --split val --fill_model queue --models "runs/*/best_model.zip"
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import DEFAULT_FEATURES, DEFAULT_FEE, ENV_KWARGS, EPISODE_LEN, SPLITS
from mm_env import N_ACTIONS, TICK_USD, MarketMakingEnv, decode_action, encode_action, load_day


def action_label(k):
    b, a = decode_action(k)
    return f"{'x' if b is None else b}/{'x' if a is None else a}"   # bid offset / ask offset, x = no quote


# ---------------------------------------------------------------- policies
class ConstantPolicy:
    def __init__(self, bid_off, ask_off):
        self.action = encode_action(bid_off, ask_off)

    def act(self, obs, env):
        return self.action


class RandomPolicy:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, env):
        return int(self.rng.integers(N_ACTIONS))


class InventorySkewPolicy:
    """Quote one tick back; when inventory is large, stop adding to it and join the best to unwind."""

    def __init__(self, threshold):
        self.threshold = threshold

    def act(self, obs, env):
        if env.q >= self.threshold:
            return encode_action(None, 0)
        if env.q <= -self.threshold:
            return encode_action(0, None)
        return encode_action(1, 1)


class PPOPolicy:
    def __init__(self, model, deterministic=True):
        self.model, self.deterministic = model, deterministic

    def act(self, obs, env):
        action, _ = self.model.predict(obs, deterministic=self.deterministic)
        return int(action)


BASELINES = {
    "join_best": lambda: ConstantPolicy(0, 0),
    "one_tick_back": lambda: ConstantPolicy(1, 1),
    "two_ticks_back": lambda: ConstantPolicy(2, 2),
    "inv_skew": lambda: InventorySkewPolicy(threshold=max(1, (ENV_KWARGS["max_inv"] + 1) // 2)),
    "no_quote": lambda: ConstantPolicy(None, None),
    "random": lambda: RandomPolicy(),
}

BOTH_SIDES = [encode_action(b, a) for b in (0, 1, 2) for a in (0, 1, 2)]


# ---------------------------------------------------------------- evaluation
def run_day(day, policy, fill_model, features, fee, episode_len=EPISODE_LEN, **env_kwargs):
    """Run one policy over all consecutive episodes of one day; return one row per episode."""
    env = MarketMakingEnv([day], fill_model=fill_model, features=features,
                          episode_len=episode_len, fee_ticks=fee, **env_kwargs)
    n_day = len(day["best_bid"]) - 1
    rows = []
    for ep, start in enumerate(range(0, n_day - episode_len + 1, episode_len)):
        obs, _ = env.reset(options={"day_index": 0, "start": start})
        counts = np.zeros(N_ACTIONS, dtype=np.int64)
        sum_abs_inv = sum_inv = n_steps = n_changes = 0
        total_reward, prev, done, info = 0.0, None, False, {}
        while not done:
            a = policy.act(obs, env)
            obs, r, done, _, info = env.step(a)
            counts[a] += 1
            n_changes += int(prev is not None and a != prev)
            prev = a
            if not done:                 # after the final step the position is already flattened
                sum_abs_inv += abs(env.q)
                sum_inv += env.q
            total_reward += r
            n_steps += 1
        row = {"day": day["name"], "ep": ep, "pnl_ticks": info["pnl_ticks"],
               "exec_pnl_ticks": info["exec_pnl_ticks"], "reward": total_reward,
               "n_fills": info["n_fills"], "markout_sum": info["markout_sum"],
               "edge_sum": info["edge_sum"], "sum_abs_inv": sum_abs_inv, "sum_inv": sum_inv,
               "n_steps": n_steps, "n_changes": n_changes}
        row.update({f"a{k}": counts[k] for k in range(N_ACTIONS)})
        rows.append(row)
    return rows


def run_days(days, policy, fill_model, features, fee, **env_kwargs):
    return [r for day in days for r in run_day(day, policy, fill_model, features, fee, **env_kwargs)]


def summarize(df):
    """Episode rows -> one row per policy (daily averages; spread across days and seeds)."""
    a_cols = [f"a{k}" for k in range(N_ACTIONS)]
    sum_cols = ["pnl_ticks", "exec_pnl_ticks", "reward", "n_fills", "markout_sum", "edge_sum",
                "sum_abs_inv", "sum_inv", "n_steps", "n_changes"] + a_cols
    day = df.groupby(["policy", "run", "day"])[sum_cols].sum().reset_index()
    day["pnl_usd"] = day["pnl_ticks"] * TICK_USD
    day["exec_usd"] = day["exec_pnl_ticks"] * TICK_USD

    def per_run(g):
        n = len(g)
        fills, steps = g["n_fills"].sum(), g["n_steps"].sum()
        out = {"pnl_usd": g["pnl_usd"].mean(),
               "se_days": g["pnl_usd"].std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
               "exec_usd": g["exec_usd"].mean(), "reward": g["reward"].mean(),
               "fills": fills / n,
               "edge": g["edge_sum"].sum() / max(fills, 1),
               "markout": g["markout_sum"].sum() / max(fills, 1),
               "abs_inv": g["sum_abs_inv"].sum() / steps, "inv": g["sum_inv"].sum() / steps,
               "both": g[[f"a{k}" for k in BOTH_SIDES]].to_numpy().sum() / steps,
               "chg": g["n_changes"].sum() / steps}
        out.update({c: g[c].sum() / steps for c in a_cols})
        return pd.Series(out)

    run = day.groupby(["policy", "run"])[day.columns.tolist()].apply(per_run).reset_index()
    pol = run.groupby("policy").mean(numeric_only=True)
    pol.insert(0, "seeds", run.groupby("policy").size())
    pol.insert(3, "sd_seeds", run.groupby("policy")["pnl_usd"].std(ddof=1))
    pol["top_actions"] = [" ".join(f"{action_label(k)}:{row[f'a{k}']:.2f}"
                                   for k in np.argsort(-row[a_cols].to_numpy(dtype=float))[:3])
                          for _, row in pol.iterrows()]
    return pol.drop(columns=a_cols), day


def format_summary(pol):
    t = pol.copy()
    for c in ("pnl_usd", "se_days", "sd_seeds", "exec_usd", "fills", "reward"):
        t[c] = t[c].round(0)
    for c in ("edge", "markout", "abs_inv", "inv", "both", "chg"):
        t[c] = t[c].round(3)
    return t.to_string(na_rep="-")


def load_days(processed_dir, names):
    return [load_day(Path(processed_dir) / f"{n}.npz") for n in names]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("processed_dir")
    ap.add_argument("--split", choices=list(SPLITS), default="val")
    ap.add_argument("--fill_model", choices=["naive", "queue"], default="queue")
    ap.add_argument("--models", nargs="*", default=[], help="paths or glob patterns of PPO .zip files")
    ap.add_argument("--fee", type=float, default=DEFAULT_FEE)
    ap.add_argument("--stochastic", action="store_true", help="sample PPO actions instead of argmax")
    ap.add_argument("--no_baselines", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    days = load_days(args.processed_dir, SPLITS[args.split])
    rows = []

    if not args.no_baselines:
        feats = tuple(DEFAULT_FEATURES.split(","))
        for name, make in BASELINES.items():
            for r in run_days(days, make(), args.fill_model, feats, args.fee, **ENV_KWARGS):
                rows.append({"policy": name, "run": name, "seed": -1, **r})
            print(f"{name} done", flush=True)

    paths = sorted(p for pat in args.models for p in glob.glob(pat))
    if paths:
        from stable_baselines3 import PPO
    for p in paths:
        cfg = json.loads((Path(p).parent / "config.json").read_text())
        if cfg.get("env_kwargs") != ENV_KWARGS:
            print(f"WARNING: {p} was trained with env settings {cfg.get('env_kwargs')}, "
                  f"evaluating with {ENV_KWARGS}")
        model = PPO.load(p, device="cpu")
        feats = tuple(cfg["features"].split(","))
        name = f"ppo_{cfg['fill_model']}"
        if cfg["features"] != DEFAULT_FEATURES:
            name += "_" + cfg["features"].replace(",", "+")
        if cfg.get("tag"):
            name += f"_{cfg['tag']}"
        policy = PPOPolicy(model, deterministic=not args.stochastic)
        for r in run_days(days, policy, args.fill_model, feats, args.fee, **ENV_KWARGS):
            rows.append({"policy": name, "run": Path(p).parent.name, "seed": cfg["seed"], **r})
        print(f"{Path(p).parent.name} done", flush=True)

    df = pd.DataFrame(rows)
    out = args.out or f"results/eval_{args.split}_{args.fill_model}_fee{args.fee}.csv"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    pol, _ = summarize(df)
    print(f"\n=== split={args.split} ({len(days)} days x {len(df) // max(df['run'].nunique(), 1) // len(days)} "
          f"episodes), fills={args.fill_model}, fee={args.fee} ticks, env={ENV_KWARGS} ===")
    print("Per-day averages. pnl_usd = total PnL; exec_usd = fills marked 10 s later, net of fees "
          "(low-noise edge estimate);\nse_days = std error of pnl_usd across days; "
          "sd_seeds = std across seeds; actions are bid/ask offsets (x = no quote).")
    print(format_summary(pol))
    print(f"\nPer-episode rows saved to {out}")


if __name__ == "__main__":
    main()