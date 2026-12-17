"""
Train PPO on the market-making environment.

Usage:
    python train_ppo.py data/processed --fill_model queue --seed 0
    python train_ppo.py data/processed --fill_model naive --seed 0

Outputs in runs/<run_name>/:
    config.json      run settings
    progress.csv     SB3 training log (episode reward, losses, entropy)
    val_curve.csv    periodic deterministic evaluation on validation days
    best_model.zip   checkpoint with the best validation reward (in the training fill model)
    final_model.zip
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize

from config import DEFAULT_FEATURES, DEFAULT_FEE, ENV_KWARGS, EPISODE_LEN, TRAIN_DAYS, VAL_DAYS
from evaluate import PPOPolicy, load_days, run_days, summarize
from mm_env import MarketMakingEnv, mirror_day


class ValCallback(BaseCallback):
    """Evaluate on validation days every eval_freq steps and keep the best checkpoint."""

    def __init__(self, val_days, fill_model, features, fee, run_dir, eval_freq):
        super().__init__()
        self.val_days, self.fill_model, self.features, self.fee = val_days, fill_model, features, fee
        self.run_dir, self.eval_freq = Path(run_dir), eval_freq
        self.next_eval, self.best, self.rows = eval_freq, -np.inf, []

    def _evaluate(self):
        rows = run_days(self.val_days, PPOPolicy(self.model), self.fill_model,
                        self.features, self.fee, **ENV_KWARGS)
        df = pd.DataFrame(rows).assign(policy="ppo", run="ppo")
        m = summarize(df)[0].iloc[0]
        self.rows.append({"timesteps": self.num_timesteps, **m.drop("seeds").to_dict()})
        pd.DataFrame(self.rows).to_csv(self.run_dir / "val_curve.csv", index=False)
        flag = ""
        if m["reward"] > self.best:
            self.best = m["reward"]
            self.model.save(self.run_dir / "best_model")
            flag = "  <- best"
        print(f"[val @ {self.num_timesteps:>10,}] reward={m['reward']:8.1f} pnl=${m['pnl_usd']:>8,.0f} "
              f"exec=${m['exec_usd']:>8,.0f} fills={m['fills']:6.0f} markout={m['markout']:+.3f} "
              f"|inv|={m['abs_inv']:.2f} inv={m['inv']:+.2f} both={m['both']:.2f} "
              f"| {m['top_actions']}{flag}", flush=True)

    def _on_step(self):
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.eval_freq
            self._evaluate()
        return True

    def _on_training_end(self):
        self._evaluate()


def print_training_summary(run_dir):
    """Compact view of the SB3 log: is the agent learning, is entropy falling?"""
    p = pd.read_csv(Path(run_dir) / "progress.csv").dropna(subset=["train/entropy_loss"])
    cols = {"time/total_timesteps": "timesteps", "rollout/ep_rew_mean": "ep_rew_mean",
            "train/entropy_loss": "entropy_loss", "train/value_loss": "value_loss",
            "train/explained_variance": "expl_var", "train/approx_kl": "approx_kl"}
    idx = np.unique(np.linspace(0, len(p) - 1, 8).astype(int))
    print("\nTraining log (stochastic policy, normalized-reward losses; max entropy = 2.77):")
    print(p.iloc[idx][list(cols)].rename(columns=cols).round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("processed_dir")
    ap.add_argument("--fill_model", choices=["naive", "queue"], required=True)
    ap.add_argument("--features", default=DEFAULT_FEATURES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=10_000_000)
    ap.add_argument("--fee", type=float, default=DEFAULT_FEE)
    ap.add_argument("--n_envs", type=int, default=16)
    ap.add_argument("--n_steps", type=int, default=2048)
    ap.add_argument("--batch_size", type=int, default=4096)
    ap.add_argument("--n_epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent_coef", type=float, default=0.005)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae_lambda", type=float, default=0.9)
    ap.add_argument("--eval_freq", type=int, default=500_000)
    ap.add_argument("--no_mirror", action="store_true",
                    help="train on real days only (default: real + bid/ask-mirrored days)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--runs_dir", default="runs")
    args = ap.parse_args()

    features = tuple(args.features.split(","))
    name = f"{args.fill_model}_{'+'.join(features)}_fee{args.fee}_s{args.seed}"
    if args.tag:
        name += f"_{args.tag}"
    run_dir = Path(args.runs_dir) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(
        {**vars(args), "env_kwargs": ENV_KWARGS, "episode_len": EPISODE_LEN,
         "train_days": TRAIN_DAYS, "val_days": VAL_DAYS}, indent=2))

    print(f"Run: {name}\nLoading days...", flush=True)
    train_days = load_days(args.processed_dir, TRAIN_DAYS)
    val_days = load_days(args.processed_dir, VAL_DAYS)
    if not args.no_mirror:
        train_days = train_days + [mirror_day(d) for d in train_days]
    print(f"Training on {len(train_days)} day arrays (mirror={'off' if args.no_mirror else 'on'})", flush=True)

    def make_env(i):
        # All envs share the same in-memory day arrays (read-only)
        return lambda: MarketMakingEnv(train_days, fill_model=args.fill_model, features=features,
                                       episode_len=EPISODE_LEN, fee_ticks=args.fee,
                                       seed=args.seed * 1000 + i, **ENV_KWARGS)

    venv = DummyVecEnv([make_env(i) for i in range(args.n_envs)])
    venv = VecMonitor(venv)
    # Reward scaling only; observations are already scaled inside the env
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=args.gamma)

    model = PPO("MlpPolicy", venv, seed=args.seed, device="cpu", verbose=0,
                n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.n_epochs,
                learning_rate=args.lr, gamma=args.gamma, gae_lambda=args.gae_lambda,
                ent_coef=args.ent_coef, clip_range=0.2,
                policy_kwargs=dict(net_arch=[64, 64]))
    model.set_logger(configure(str(run_dir), ["csv"]))

    cb = ValCallback(val_days, args.fill_model, features, args.fee, run_dir, args.eval_freq)
    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, callback=cb, log_interval=1)
    model.save(run_dir / "final_model")
    print_training_summary(run_dir)
    print(f"\nDone: {name} in {(time.time() - t0) / 60:.1f} min. Best val reward: {cb.best:.1f}")


if __name__ == "__main__":
    main()