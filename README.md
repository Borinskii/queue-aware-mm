# Queue-Aware Replay for Reinforcement-Learning Market Making

Final project for ELEN E6885 (Reinforcement Learning), Columbia University, Fall 2026.

**Question.** How much do the results of an RL market maker depend on the fill model of the
simulator? A *naive* simulator fills a resting order as soon as the market trades at its price.
A *queue-aware* simulator makes the order wait behind everything that was already in the queue
(first in, first out). Everything else in this project is the same for both.

**Main results** (CME E-mini S&P 500 futures, contract ESZ6, 20 trading days, 5 held-out test days):

- With naive fills every fixed quoting rule makes money, even random actions. With queue-aware
  fills, on the same data, four of five lose money.
- A PPO agent trained with naive fills earns +$60.1k per day in its own simulator and loses
  $18.9k per day with queue-aware fills. The agent trained with queue-aware fills earns +$10.1k.
  The difference is $29.0k per day (95% bootstrap interval 22.5k to 36.1k).
- With queue-aware fills PPO does not beat the best fixed rule (quote two ticks back).
  Feature ablations and hyperparameter changes do not change this.

All dollar numbers come from a simulator. They are not real trading results.

## Files

| File | What it does |
|---|---|
| `config.py` | Train / validation / test days, fee, environment settings |
| `preprocess.py` | Rebuilds the order book from raw market-by-order data and saves one `.npz` file per day |
| `mm_env.py` | Gymnasium environment with two fill models: `naive` and `queue` |
| `evaluate.py` | Runs PPO checkpoints and fixed rules on a set of days |
| `const_grid.py` | Runs all 16 constant actions under both fill models |
| `train_ppo.py` | Trains PPO (Stable-Baselines3) |
| `analyze.py` | Paired comparison of policies with bootstrap intervals |
| `make_figures.py` | Builds the figures of the report |
| `diagnostics.py` | Price drift and one-second volatility per day |
| `experiment_a.py` | Early pilot comparison of the two fill models (not used for the numbers in the report) |
| `load_files.py` | Downloads finished Databento batch requests into `data/raw/` |
| `data_exploration.py` | First look at one raw file (columns, symbols, message types) |
| `figures/` | Figures built by `make_figures.py` |

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Data

The market data are licensed by Databento and cannot be shared in this repository.
To get the same data, create a Databento account and request a batch download with these settings:

| Setting | Value |
|---|---|
| Dataset | `GLBX.MDP3` (CME Globex MDP 3.0) |
| Product | `ES` (E-mini S&P 500 futures) |
| Schema | `MBO` |
| Dates | 2026-11-09 to 2026-11-25 and 2026-12-01 to 2026-12-09 |
| Encoding / compression | DBN / zstd |
| Split | one file per day |

Put the `.dbn.zst` files anywhere under `data/raw/`. The two requests cost about $48 in total.
`load_files.py` downloads finished requests: put your API key and job IDs into it first.
The code keeps only the contract `ESZ6`.

## How to reproduce the results

Run the steps in this order. The scripts write evaluation files to `results/` and training logs
and models to `runs/`; these folders are not part of the repository. Training uses the CPU; one PPO run takes about 20 to 25 minutes on a
laptop.

```bash
# 1. Order book reconstruction (about 10 minutes)
python preprocess.py data/raw data/processed --workers 2
python diagnostics.py data/processed

# 2. All constant actions on the training days
python const_grid.py data/processed --split train

# 3. Main runs: three seeds per fill model
python train_ppo.py data/processed --fill_model naive --seed 0    # also seeds 1 and 2
python train_ppo.py data/processed --fill_model queue --seed 0    # also seeds 1 and 2

# 4. Feature ablation (seeds 0 and 1) and hyperparameter runs (seed 0)
python train_ppo.py data/processed --fill_model queue --features base --seed 0
python train_ppo.py data/processed --fill_model queue --features "base,queue" --seed 0
python train_ppo.py data/processed --fill_model queue --seed 0 --ent_coef 0.001 --tag ent0.001
python train_ppo.py data/processed --fill_model queue --seed 0 --ent_coef 0.02 --tag ent0.02
python train_ppo.py data/processed --fill_model queue --seed 0 --lr 0.0001 --tag lr1e-4
python train_ppo.py data/processed --fill_model queue --seed 0 --no_mirror --tag nomirror

# 5. Test days
python evaluate.py data/processed --split test --fill_model queue --models "runs/*_s[0-9]/best_model.zip"
python evaluate.py data/processed --split test --fill_model queue --no_baselines --models "runs/*_s[0-9]/final_model.zip" --out results/eval_test_queue_final.csv
python evaluate.py data/processed --split test --fill_model queue --models "runs/*_s[0-9]/best_model.zip" --fee 0.1
python evaluate.py data/processed --split test --fill_model naive --models "runs/*base+queue+flow_fee0.02_s[0-9]/best_model.zip"
python const_grid.py data/processed --split test
python analyze.py results/eval_test_queue_fee0.02.csv

# 6. Fixed rules on all 20 days, both fill models
python evaluate.py data/processed --split all --fill_model naive --out results/expA_all_naive.csv
python evaluate.py data/processed --split all --fill_model queue --out results/expA_all_queue.csv

# 7. Figures
python make_figures.py
```

## Evaluation protocol

- Days are split by time: 13 training days (Nov 9 to 25), 2 validation days (Dec 1 and 2),
  5 test days (Dec 3 to 9).
- Each day is cut into 13 episodes of 30 minutes.
- For each run the saved model is the one with the best validation reward.
- The main comparison (queue-trained agent minus naive-trained agent, PnL per episode with
  queue-aware fills, 95% bootstrap interval over the 65 test episodes) was fixed before the test
  days were used. The test days were evaluated once.

## Limits

The simulator replays past data, so the market does not react to the agent's orders. Orders have
no delay, and the agent acts once per second. The sample is one contract and 20 days. See the
report for the full list.
