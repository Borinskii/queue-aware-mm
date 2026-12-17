"""
Build the report figures from training logs (runs/) and evaluation files (results/).

Usage:
    python make_figures.py                 # reads runs/ and results/, writes figures/*.pdf and *.png
    python make_figures.py --runs runs --results results --out figures

Figures (each is skipped with a message if its input files are missing):
    fig1_landscape      constant-action reward landscape, naive vs queue fills (train days)
    fig2_learning       training curves: episode reward, policy entropy, value loss
    fig3_stability      validation reward of the greedy policy during training (queue agents)
    fig4_test           test-set PnL per day under queue-aware fills, with bootstrap intervals
    fig5_fill_models    fixed strategies under naive vs queue fills, all days
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

TICK_USD = 12.50
MAIN = "base+queue+flow_fee0.02"          # feature set / fee tag of the main runs

# Colours: one fixed colour per fill model everywhere (validated colour-blind-safe set)
C_QUEUE, C_NAIVE, C_ALT, C_CONTEXT = "#257de0", "#f47230", "#00b894", "#a8a8a8"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DIVERGING = LinearSegmentedColormap.from_list("pnl", ["#dc3c3d", "#efefef", "#257de0"])

COL_W, PAGE_W = 3.25, 6.75                 # ICML column / page width in inches

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 0, "legend.frameon": False,
    "lines.linewidth": 1.4, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})

POLICY_LABELS = {
    "ppo_queue": "PPO trained on queue fills", "ppo_naive": "PPO trained on naive fills",
    "two_ticks_back": "Constant: 2 ticks back", "one_tick_back": "Constant: 1 tick back",
    "join_best": "Constant: join best", "inv_skew": "Inventory-skew rule",
    "no_quote": "No quoting", "random": "Random actions",
}


def save(fig, out_dir, name):
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print(f"  wrote {name}.pdf / .png")


def ref_line(ax, y, text, outside=False):
    """Dashed reference line with its name and value: inside at the left end, or in the right margin."""
    ax.axhline(y, color=INK2, linewidth=1.0, dashes=(6, 4), zorder=2)
    if outside:
        ax.annotate(text, xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(4, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=6.5, color=INK2,
                    annotation_clip=False)
    else:
        ax.annotate(text, xy=(0.02, y), xycoords=("axes fraction", "data"), xytext=(0, 2),
                    textcoords="offset points", ha="left", va="bottom", fontsize=6.5, color=INK2)


def offset_label(v):
    return "none" if v == "x" else str(v)


# ---------------------------------------------------------------- figure 1
def fig1_landscape(results, out):
    path = results / "const_grid_train_fee0.02.csv"
    if not path.exists():
        return print(f"  skip fig1: {path} not found")
    df = pd.read_csv(path)
    n_days = df["day"].nunique()
    daily = (df.groupby(["fill_model", "policy"])["pnl_ticks"].sum() * TICK_USD / n_days / 1000.0)
    order = ["0", "1", "2", "x"]
    vmax = float(np.abs(daily).max())
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)

    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.95), sharey=True)
    for ax, fm, title in zip(axes, ("naive", "queue"), ("Naive fills", "Queue-aware fills")):
        grid = np.array([[daily.get((fm, f"{b}/{a}"), np.nan) for a in order] for b in order])
        im = ax.imshow(grid, cmap=DIVERGING, norm=norm, aspect="equal")
        for i in range(4):
            for j in range(4):
                v = grid[i, j]
                shade = abs(v) / vmax if vmax else 0
                ax.text(j, i, f"{v:+.0f}" if abs(v) >= 0.5 else "0", ha="center", va="center",
                        fontsize=6.5, color="#ffffff" if shade > 0.6 else INK)
        # White gaps between cells instead of borders
        ax.set_xticks(np.arange(-0.5, 4), minor=True); ax.set_yticks(np.arange(-0.5, 4), minor=True)
        ax.grid(which="minor", color="#ffffff", linewidth=1.5); ax.grid(which="major", visible=False)
        ax.tick_params(which="both", length=0)
        ax.set_xticks(range(4), [offset_label(o) for o in order])
        ax.set_yticks(range(4), [offset_label(o) for o in order])
        ax.set_title(title, color=INK)
        ax.set_xlabel("Ask offset (ticks)")
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Bid offset (ticks)")
    cb = fig.colorbar(im, ax=axes, fraction=0.045, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=6.5)
    cb.set_label("PnL per day (thousand USD)", fontsize=6.5)
    save(fig, out, "fig1_landscape")


# ---------------------------------------------------------------- figure 2
def load_progress(runs, fill_model):
    """Per-seed SB3 logs of the main runs -> dict of DataFrames indexed by timesteps."""
    frames = {}
    for p in sorted(runs.glob(f"{fill_model}_{MAIN}_s[0-9]/progress.csv")):
        d = pd.read_csv(p).dropna(subset=["train/entropy_loss"]).set_index("time/total_timesteps")
        frames[p.parent.name] = d
    return frames


def mean_band(ax, frames, column, color, label, sign=1.0):
    wide = pd.concat({k: sign * f[column] for k, f in frames.items()}, axis=1).dropna()
    x = wide.index.to_numpy() / 1e6
    m, s = wide.mean(axis=1).to_numpy(), wide.std(axis=1, ddof=0).to_numpy()
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, linewidth=0)
    ax.plot(x, m, color=color, label=label)
    return wide


def fig2_learning(runs, results, out):
    naive, queue = load_progress(runs, "naive"), load_progress(runs, "queue")
    if not naive or not queue:
        return print("  skip fig2: main run logs (runs/*/progress.csv) not found")

    # Best constant action per fill model on train days, as reward per episode
    best_const = {}
    grid = results / "const_grid_train_fee0.02.csv"
    if grid.exists():
        g = pd.read_csv(grid).groupby(["fill_model", "policy"])["reward"].mean()
        for fm in ("naive", "queue"):
            best_const[fm] = (g[fm].idxmax(), float(g[fm].max()))

    fig, axes = plt.subplots(2, 2, figsize=(PAGE_W, 3.3), sharex=True)
    (a, b), (c, d) = axes
    for ax, frames, fm, color, title in ((a, naive, "naive", C_NAIVE, "Episode reward, trained on naive fills"),
                                         (b, queue, "queue", C_QUEUE, "Episode reward, trained on queue-aware fills")):
        mean_band(ax, frames, "rollout/ep_rew_mean", color, None)
        ax.set_title(title, color=INK, loc="left")
        ax.set_ylabel("Reward (ticks / episode)")
        if fm in best_const:
            name, val = best_const[fm]
            ref_line(ax, val, f"best constant action ({name}): {val:.0f}")
        ref_line(ax, 0.0, "no quoting: 0")
        ax.margins(y=0.14)

    for ax, column, sign, title, ylabel in ((c, "train/entropy_loss", -1.0, "Policy entropy", "Entropy (nats)"),
                                            (d, "train/value_loss", 1.0, "Value loss", "Loss (normalized reward)")):
        mean_band(ax, naive, column, C_NAIVE, "naive fills", sign)
        mean_band(ax, queue, column, C_QUEUE, "queue-aware fills", sign)
        ax.set_title(title, color=INK, loc="left")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Training steps (millions)")
    c.axhline(np.log(16), color=INK2, linewidth=1.0, dashes=(6, 4), zorder=2)
    c.annotate("uniform policy: 2.77", xy=(0.98, np.log(16)), xycoords=("axes fraction", "data"), xytext=(0, 2),
               textcoords="offset points", ha="right", va="bottom", fontsize=6.5, color=INK2)
    c.margins(y=0.14)
    c.legend(loc="lower left", handlelength=1.6, ncols=2)
    d.legend(loc="upper right", handlelength=1.6, ncols=2)
    fig.tight_layout(h_pad=1.0, w_pad=1.4)
    save(fig, out, "fig2_learning")


# ---------------------------------------------------------------- figure 3
def fig3_stability(runs, results, out):
    main = sorted(runs.glob(f"queue_{MAIN}_s[0-9]/val_curve.csv"))
    if not main:
        return print("  skip fig3: runs/queue_*/val_curve.csv not found")
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    for i, p in enumerate(main):
        v = pd.read_csv(p)
        ax.plot(v["timesteps"] / 1e6, v["reward"], color=C_QUEUE, linewidth=1.0, alpha=0.85,
                label="entropy coef. 0.005 (3 seeds)" if i == 0 else None)
    alt = runs / f"queue_{MAIN}_s0_ent0.001" / "val_curve.csv"
    if alt.exists():
        v = pd.read_csv(alt)
        ax.plot(v["timesteps"] / 1e6, v["reward"], color=C_ALT, linewidth=1.6,
                label="entropy coef. 0.001 (1 seed)")
    ev = results / "eval_val_queue_fee0.02.csv"
    if ev.exists():
        e = pd.read_csv(ev)
        e = e[e["policy"] == "two_ticks_back"]
        if len(e):
            const = e["reward"].sum() / e["day"].nunique()
            ref_line(ax, const, f"2 ticks back: {const:.0f}", outside=True)
    ref_line(ax, 0.0, "no quoting: 0", outside=True)
    ax.set_xlabel("Training steps (millions)")
    ax.set_ylabel("Validation reward (ticks / day)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), handlelength=1.6, ncols=1, borderaxespad=0.2)
    fig.subplots_adjust(right=0.76)
    save(fig, out, "fig3_stability")


# ---------------------------------------------------------------- figure 4
def episode_table(df):
    """Seed-averaged PnL in USD per (day, episode) for every policy."""
    return (df.assign(usd=df["pnl_ticks"] * TICK_USD)
              .groupby(["policy", "day", "ep"])["usd"].mean().unstack("policy"))


def fig4_test(results, out):
    path = results / "eval_test_queue_fee0.02.csv"
    if not path.exists():
        return print(f"  skip fig4: {path} not found")
    ep = episode_table(pd.read_csv(path))
    eps_per_day = ep.groupby("day").size().iloc[0]
    keep = [p for p in POLICY_LABELS if p in ep.columns and p != "no_quote"]
    rng = np.random.default_rng(0)
    rows = []
    for p in keep:
        x = ep[p].to_numpy()
        boot = x[rng.integers(0, len(x), size=(10_000, len(x)))].mean(axis=1) * eps_per_day / 1000.0
        rows.append((p, x.mean() * eps_per_day / 1000.0, *np.percentile(boot, [2.5, 97.5])))
    rows.sort(key=lambda r: r[1])
    names = [POLICY_LABELS[r[0]] for r in rows]
    mean = np.array([r[1] for r in rows]); lo = np.array([r[2] for r in rows]); hi = np.array([r[3] for r in rows])
    colors = [C_QUEUE if r[0] == "ppo_queue" else C_NAIVE if r[0] == "ppo_naive" else C_CONTEXT for r in rows]

    fig, ax = plt.subplots(figsize=(COL_W, 0.3 * len(rows) + 0.75))
    y = np.arange(len(rows))
    ax.barh(y, mean, height=0.55, color=colors, zorder=3)
    ax.hlines(y, lo, hi, color=INK, linewidth=0.9, zorder=4)
    span = max(hi.max(), 0) - min(lo.min(), 0)
    for yi, m, l, h in zip(y, mean, lo, hi):
        if m >= 0:
            ax.text(h + 0.02 * span, yi, f"{m:+.1f}", va="center", ha="left", fontsize=6.5)
        else:
            ax.text(l - 0.02 * span, yi, f"{m:+.1f}", va="center", ha="right", fontsize=6.5)
    ax.axvline(0, color=AXIS, linewidth=0.8, zorder=2)
    ax.set_yticks(y, names)
    ax.tick_params(axis="y", colors=INK)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(min(lo.min(), 0) - 0.16 * span, max(hi.max(), 0) + 0.16 * span)
    ax.set_xlabel("PnL per day on test days (thousand USD)")
    save(fig, out, "fig4_test")


# ---------------------------------------------------------------- figure 5
def fig5_fill_models(results, out):
    pn, pq = results / "expA_all_naive.csv", results / "expA_all_queue.csv"
    if not (pn.exists() and pq.exists()):
        return print("  skip fig5: results/expA_all_naive.csv / expA_all_queue.csv not found")

    def daily(path):
        d = pd.read_csv(path)
        return d.groupby("policy")["pnl_ticks"].sum() * TICK_USD / d["day"].nunique() / 1000.0

    naive, queue = daily(pn), daily(pq)
    order = [p for p in ("join_best", "one_tick_back", "two_ticks_back", "inv_skew", "random")
             if p in naive.index and p in queue.index]
    fig, ax = plt.subplots(figsize=(COL_W, 0.34 * len(order) + 0.9))
    y = np.arange(len(order))[::-1]
    xn, xq = naive[order].to_numpy(), queue[order].to_numpy()
    span = max(xn.max(), xq.max()) - min(xn.min(), xq.min())
    ax.hlines(y, np.minimum(xn, xq), np.maximum(xn, xq), color=AXIS, linewidth=1.4, zorder=2)
    ax.scatter(xn, y, s=30, color=C_NAIVE, edgecolor="#ffffff", linewidth=1.0, zorder=3, label="naive fills")
    ax.scatter(xq, y, s=30, color=C_QUEUE, edgecolor="#ffffff", linewidth=1.0, zorder=3, label="queue-aware fills")
    for yi, a, b in zip(y, xn, xq):
        right, left = (a, b) if a >= b else (b, a)
        ax.text(right + 0.025 * span, yi, f"{right:+.1f}", va="center", ha="left", fontsize=6.5)
        ax.text(left - 0.025 * span, yi, f"{left:+.1f}", va="center", ha="right", fontsize=6.5)
    ax.axvline(0, color=AXIS, linewidth=0.8, zorder=1)
    ax.set_yticks(y, [POLICY_LABELS[p] for p in order])
    ax.tick_params(axis="y", colors=INK)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(min(xn.min(), xq.min()) - 0.2 * span, max(xn.max(), xq.max()) + 0.2 * span)
    ax.set_xlabel("PnL per day, same strategy and data (thousand USD)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2, handletextpad=0.3, columnspacing=1.5)
    save(fig, out, "fig5_fill_models")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    runs, results, out = Path(args.runs), Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Writing figures to {out}/")
    fig1_landscape(results, out)
    fig2_learning(runs, results, out)
    fig3_stability(runs, results, out)
    fig4_test(results, out)
    fig5_fill_models(results, out)


if __name__ == "__main__":
    main()
