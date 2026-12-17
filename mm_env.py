"""
Market-making environment on replayed ES MBO data (output of preprocess.py).

Two fill models:
  - "naive": a resting quote is filled as soon as a trade prints at or through its price.
  - "queue": the quote joins the back of the FIFO queue at its price and is filled only
             after the volume ahead of it is consumed (exact tracking with MBO priorities).

Prices are in ticks (ES: 1 tick = 0.25 index points = $12.50 per contract).
"""

from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

TICK_USD = 12.50
OFFSETS = (0, 1, 2, None)   # quote offsets from the best price; None = do not quote this side
N_ACTIONS = len(OFFSETS) ** 2
FLOW_WINDOW = 10            # steps used for rolling order-flow features


def decode_action(a):
    """Action index -> (bid_offset, ask_offset)."""
    return OFFSETS[a // len(OFFSETS)], OFFSETS[a % len(OFFSETS)]


def encode_action(bid_off, ask_off):
    return OFFSETS.index(bid_off) * len(OFFSETS) + OFFSETS.index(ask_off)


def load_day(path):
    """Load one preprocessed day (.npz from preprocess.py)."""
    z = np.load(path)
    d = {k: z[k] for k in z.files}
    d["name"] = Path(path).stem
    return prepare_day(d)


def mirror_day(d):
    """
    Bid/ask-mirrored copy of a day: prices negated, sides swapped.

    Training on real + mirrored days makes the price drift of the training sample exactly
    zero on average, so the agent cannot learn a directional (long/short) bias from it.
    Large arrays that do not change are shared with the original day.
    """
    m = dict(d)
    m["best_bid"], m["best_ask"] = -d["best_ask"], -d["best_bid"]
    m["bid_sz"], m["ask_sz"] = d["ask_sz"], d["bid_sz"]
    m["buy_vol"], m["sell_vol"] = d["sell_vol"], d["buy_vol"]
    m["ev_side"] = (1 - d["ev_side"]).astype(np.int8)
    m["ev_px"] = -d["ev_px"]
    m["name"] = d["name"] + "_mirror"
    return prepare_day(m)


def prepare_day(d):
    """Derive per-step helper arrays (mid, flow features) for one day."""
    d["ev_px"] = d["ev_px"].astype(np.int32)
    d.pop("ev_step", None)   # not needed once step_ptr exists; saves memory

    bb, ba = d["best_bid"].astype(np.float64), d["best_ask"].astype(np.float64)
    qb, qa = d["bid_sz"][:, 0].astype(np.float64), d["ask_sz"][:, 0].astype(np.float64)
    d["mid"] = (bb + ba) / 2.0

    # Order-flow imbalance (Cont, Kukanov & Stoikov 2014) between consecutive snapshots
    ofi = np.zeros_like(bb)
    ofi[1:] = ((bb[1:] >= bb[:-1]) * qb[1:] - (bb[1:] <= bb[:-1]) * qb[:-1]
               - (ba[1:] <= ba[:-1]) * qa[1:] + (ba[1:] >= ba[:-1]) * qa[:-1])
    depth = np.maximum((qb + qa) / 2.0, 1.0)
    roll = np.convolve(ofi, np.ones(FLOW_WINDOW), mode="full")[: len(ofi)]
    d["ofi_norm"] = np.clip(roll / (depth * FLOW_WINDOW), -3, 3)

    # L1 imbalance; microprice offset from mid (in ticks) = imbalance * spread / 2
    imb = (qb - qa) / np.maximum(qb + qa, 1.0)
    d["imbalance"] = imb
    d["micro_off"] = imb * (ba - bb) / 2.0

    # Signed aggressor volume per step (aligned to snapshots: entry t = volume in step t-1)
    sv = np.zeros_like(bb)
    sv[1:] = d["buy_vol"].astype(np.float64) - d["sell_vol"].astype(np.float64)
    sv_roll = np.convolve(sv, np.ones(FLOW_WINDOW), mode="full")[: len(sv)]
    d["signed_vol_norm"] = np.clip(sv_roll / (depth * FLOW_WINDOW), -3, 3)
    return d


class Quote:
    """A single resting 1-lot virtual order."""
    __slots__ = ("px", "ahead", "prio")

    def __init__(self, px, ahead, prio):
        self.px, self.ahead, self.prio = px, ahead, prio


class MarketMakingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, day_files, fill_model="queue", features=("base",),
                 episode_len=1800, max_inv=10, fee_ticks=0.1, inv_penalty=0.0005,
                 markout_steps=10, seed=None):
        super().__init__()
        assert fill_model in ("naive", "queue")
        self.days = [p if isinstance(p, dict) and "mid" in p
                     else prepare_day(p) if isinstance(p, dict) else load_day(p)
                     for p in day_files]
        self.fill_model = fill_model
        self.features = tuple(features)
        self.episode_len = episode_len          # None = full trading day
        self.max_inv = max_inv
        self.fee = fee_ticks                    # exchange + clearing fee per contract, in ticks
        self.inv_penalty = inv_penalty          # running penalty per step: inv_penalty * q^2 (ticks)
        self.markout_steps = markout_steps
        self.rng = np.random.default_rng(seed)

        self.action_space = spaces.Discrete(N_ACTIONS)
        n_obs = len(self._obs_names())
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n_obs,), dtype=np.float32)

    # ------------------------------------------------------------------ observation
    def _obs_names(self):
        names = ["inventory", "time_left", "spread", "bid_active", "ask_active"]
        if "queue" in self.features:
            names += ["bid_queue_ahead", "ask_queue_ahead", "log_l1_bid", "log_l1_ask"]
        if "flow" in self.features:
            names += ["ofi", "imbalance", "micro_off", "signed_vol"]
        return names

    def _obs(self):
        d, t = self.day, self.t
        o = [self.q / self.max_inv,
             (self.t_end - t) / max(self.t_end - self.t_start, 1),
             min(d["best_ask"][t] - d["best_bid"][t], 4) - 1.0,
             float(self.bid is not None),
             float(self.ask is not None)]
        if "queue" in self.features:
            l1b, l1a = max(d["bid_sz"][t, 0], 1), max(d["ask_sz"][t, 0], 1)
            o += [np.log1p(self.bid.ahead) / np.log1p(l1b) if self.bid else 1.0,
                  np.log1p(self.ask.ahead) / np.log1p(l1a) if self.ask else 1.0,
                  np.log1p(l1b) / 5.0, np.log1p(l1a) / 5.0]
        if "flow" in self.features:
            o += [d["ofi_norm"][t], d["imbalance"][t], d["micro_off"][t], d["signed_vol_norm"][t]]
        return np.asarray(o, dtype=np.float32)

    # ------------------------------------------------------------------ episode control
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        di = options.get("day_index", self.rng.integers(len(self.days)))
        self.day = self.days[di]
        n_steps = len(self.day["best_bid"]) - 1
        if self.episode_len is None or self.episode_len >= n_steps:
            self.t_start = 0
            self.t_end = n_steps
        else:
            self.t_start = options.get("start", self.rng.integers(0, n_steps - self.episode_len))
            self.t_end = self.t_start + self.episode_len
        self.t = self.t_start
        self.q = 0
        self.cash = 0.0                          # in ticks
        self.bid = self.ask = None
        self.fills = []                          # (t, side, px): side +1 = bought, -1 = sold
        self.n_fees = 0
        return self._obs(), {}

    def _place(self, side, offset):
        """Return a Quote for side (+1 bid / -1 ask) at the given offset, keeping queue place if unchanged."""
        d, t = self.day, self.t
        cur = self.bid if side == 1 else self.ask
        if offset is None:
            return None
        if side == 1:
            if self.q >= self.max_inv:
                return None
            px = d["best_bid"][t] - offset
            if cur is not None and cur.px == px:
                return cur
            ahead = d["bid_sz"][t, offset]
        else:
            if self.q <= -self.max_inv:
                return None
            px = d["best_ask"][t] + offset
            if cur is not None and cur.px == px:
                return cur
            ahead = d["ask_sz"][t, offset]
        # Join the back of the queue: everything resting at px now is ahead of us
        return Quote(int(px), int(ahead), int(d["snap_last_idx"][t]))

    def _check_fill(self, quote, side, lo, hi):
        """Simulate events of the current step for one quote; return True if it gets filled."""
        d = self.day
        book_side = 0 if side == 1 else 1
        ev_side = d["ev_side"][lo:hi]
        ev_px = d["ev_px"][lo:hi]
        ev_fill = d["ev_fill"][lo:hi]
        same_side = ev_side == book_side

        # Trades through our price: the whole level was consumed
        through = (ev_px < quote.px) if side == 1 else (ev_px > quote.px)
        through_idx = np.flatnonzero(same_side & ev_fill & through)
        first_through = through_idx[0] if len(through_idx) else None

        at_px = np.flatnonzero(same_side & (ev_px == quote.px))
        if self.fill_model == "naive":
            touched = np.any(ev_fill[at_px]) if len(at_px) else False
            return bool(touched or first_through is not None)

        # Queue-aware: walk events at our price in time order
        ev_qty = d["ev_qty"][lo:hi]
        ev_prio = d["ev_prio"][lo:hi]
        for j in at_px:
            if first_through is not None and j > first_through:
                return True
            ahead_of_us = ev_prio[j] <= quote.prio
            if ev_fill[j]:
                if quote.ahead <= 0 or not ahead_of_us:
                    return True              # front of queue reached (or an order behind us traded)
                quote.ahead -= ev_qty[j]
                if quote.ahead < 0:
                    return True              # trade volume spilled over to us
            elif ahead_of_us:
                quote.ahead = max(quote.ahead - ev_qty[j], 0)
        return first_through is not None

    def step(self, action):
        d = self.day
        t = self.t
        bid_off, ask_off = decode_action(int(action))
        self.bid = self._place(1, bid_off)
        self.ask = self._place(-1, ask_off)

        value_before = self.cash + self.q * d["mid"][t]
        lo, hi = d["step_ptr"][t], d["step_ptr"][t + 1]
        n_fill = 0
        if self.bid is not None and self._check_fill(self.bid, 1, lo, hi):
            self.q += 1; self.cash -= self.bid.px; n_fill += 1
            self.fills.append((t, 1, self.bid.px)); self.bid = None
        if self.ask is not None and self._check_fill(self.ask, -1, lo, hi):
            self.q -= 1; self.cash += self.ask.px; n_fill += 1
            self.fills.append((t, -1, self.ask.px)); self.ask = None
        # Market moved through a resting quote at the next snapshot (crossing): count as filled
        if self.bid is not None and d["best_ask"][t + 1] <= self.bid.px:
            self.q += 1; self.cash -= self.bid.px; n_fill += 1
            self.fills.append((t, 1, self.bid.px)); self.bid = None
        if self.ask is not None and d["best_bid"][t + 1] >= self.ask.px:
            self.q -= 1; self.cash += self.ask.px; n_fill += 1
            self.fills.append((t, -1, self.ask.px)); self.ask = None

        self.cash -= self.fee * n_fill
        self.n_fees += n_fill
        self.t = t + 1
        value_after = self.cash + self.q * d["mid"][self.t]
        reward = value_after - value_before - self.inv_penalty * self.q ** 2

        terminated = self.t >= self.t_end
        info = {}
        if terminated:
            # Flatten remaining inventory by crossing the spread
            if self.q > 0:
                self.cash += self.q * (d["best_bid"][self.t] - self.fee)
            elif self.q < 0:
                self.cash += self.q * (d["best_ask"][self.t] + self.fee)
            liq_value = self.cash
            reward += liq_value - value_after
            info = self.episode_stats(final_q=self.q)
            self.q = 0
        return self._obs(), float(reward), bool(terminated), False, info

    # ------------------------------------------------------------------ metrics
    def episode_stats(self, final_q=0):
        d = self.day
        fills = np.array(self.fills, dtype=np.float64).reshape(-1, 3)
        stats = {"pnl_ticks": self.cash, "pnl_usd": self.cash * TICK_USD,
                 "n_fills": len(fills), "final_inv_flattened": final_q,
                 "markout_sum": 0.0, "edge_sum": 0.0, "markout_ticks": 0.0, "edge_ticks": 0.0}
        if len(fills):
            t_idx = fills[:, 0].astype(int)
            side, px = fills[:, 1], fills[:, 2]
            t_mark = np.minimum(t_idx + 1 + self.markout_steps, len(d["mid"]) - 1)
            # Markout: mid move after the fill in our favour (negative = adverse selection)
            markout = side * (d["mid"][t_mark] - px)
            # Spread captured vs mid at the time of the fill
            edge = side * (d["mid"][t_idx] - px)
            stats.update(markout_sum=float(markout.sum()), edge_sum=float(edge.sum()),
                         markout_ticks=float(markout.mean()), edge_ticks=float(edge.mean()))
        # Execution PnL: every fill marked at mid `markout_steps` later, net of fees.
        # Low-variance estimate of the trading edge (ignores later inventory drift).
        stats["exec_pnl_ticks"] = stats["markout_sum"] - self.fee * len(fills)
        return stats