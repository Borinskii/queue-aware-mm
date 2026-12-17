"""
Preprocess Databento MBO files (CME ES) into compact per-day arrays for the
queue-aware market-making environment.

For each trading day (RTH 09:30-16:00 New York) it saves an .npz with:
  - a 1-second grid of book snapshots: best bid/ask and sizes at the top N levels
  - per-step aggressor trade volume (buy / sell)
  - a time-ordered list of "queue reduction" events near the top of the book
    (cancels, size decreases, priority losses and fills), each tagged with the
    priority of the affected order. The env uses these to track the queue
    position of a virtual order exactly.

Usage:
    python preprocess.py data/raw data/processed --workers 2
"""

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

TICK = 0.25
SYMBOL = "ESZ6"
N_LEVELS = 5          # book depth stored per side at each grid point
WINDOW = 20           # keep reduction events within +-WINDOW ticks of the last best price
F_LAST = 128          # flag: last record of an event

A_ADD, A_CANCEL, A_MODIFY = ord("A"), ord("C"), ord("M")
A_FILL, A_TRADE, A_CLEAR = ord("F"), ord("T"), ord("R")
S_BID, S_ASK = ord("B"), ord("A")


def rth_grid(date_str):
    """1-second grid boundaries for regular trading hours, in UTC nanoseconds."""
    open_ = pd.Timestamp(f"{date_str} 09:30", tz="America/New_York").tz_convert("UTC")
    close = pd.Timestamp(f"{date_str} 16:00", tz="America/New_York").tz_convert("UTC")
    # pandas >= 3 parses string timestamps at microsecond resolution: force nanoseconds
    return pd.date_range(open_, close, freq="1s").as_unit("ns").asi8


def preprocess_day(ts, action, side, price, size, oid, flags, grid_ns):
    """
    Replay MBO events and build grid snapshots + queue reduction events.

    Step k covers the interval (grid_ns[k], grid_ns[k+1]]. Snapshot g is the
    book state at time grid_ns[g] (after all events with ts <= grid_ns[g]).
    Priority of an order = row index of the event that gave it its queue place.
    """
    n_grid = len(grid_ns)
    n_steps = n_grid - 1
    assert ts[0] < grid_ns[0] < grid_ns[-1] < ts[-1], (
        f"time grid {grid_ns[0]}..{grid_ns[-1]} is outside event times {ts[0]}..{ts[-1]} "
        "(unit mismatch?)")

    best_bid = np.zeros(n_grid, dtype=np.int64)
    best_ask = np.zeros(n_grid, dtype=np.int64)
    bid_sz = np.zeros((n_grid, N_LEVELS), dtype=np.int32)
    ask_sz = np.zeros((n_grid, N_LEVELS), dtype=np.int32)
    snap_last_idx = np.full(n_grid, -1, dtype=np.int64)  # last row processed before snapshot g
    buy_vol = np.zeros(n_steps, dtype=np.int32)          # aggressor buy volume per step
    sell_vol = np.zeros(n_steps, dtype=np.int32)

    ev_step, ev_side, ev_px, ev_qty, ev_prio, ev_fill = [], [], [], [], [], []

    orders = {}                 # oid -> [side(0/1), px, size, prio]
    levels = ({}, {})           # side -> {px: total size}
    pending = {}                # oid -> filled qty in the current event awaiting its C/M
    carry = {}                  # oid -> filled qty from earlier events still awaiting its C/M
    stats = {"unmatched_fill_qty": 0, "late_fill_qty": 0, "matched_fill_qty": 0, "crossed": 0}

    ref_bid, ref_ask = 0, 0     # last snapshot best prices, used for the event window
    g = 0                       # next grid boundary to snapshot

    def level_add(s, px, q):
        lv = levels[s]
        lv[px] = lv.get(px, 0) + q

    def level_sub(s, px, q):
        lv = levels[s]
        v = lv.get(px, 0) - q
        if v > 0:
            lv[px] = v
        else:
            lv.pop(px, None)

    def take_snapshot(gi, last_idx):
        nonlocal ref_bid, ref_ask
        bb = max(levels[0]) if levels[0] else 0
        ba = min(levels[1]) if levels[1] else 0
        best_bid[gi], best_ask[gi] = bb, ba
        for k in range(N_LEVELS):
            bid_sz[gi, k] = levels[0].get(bb - k, 0)
            ask_sz[gi, k] = levels[1].get(ba + k, 0)
        snap_last_idx[gi] = last_idx
        if bb and ba and bb >= ba:
            stats["crossed"] += 1
        ref_bid, ref_ask = bb, ba

    def emit(step, s, px, q, prio, is_fill):
        if q <= 0 or step < 0 or step >= n_steps:
            return
        ref = ref_bid if s == 0 else ref_ask
        if ref and abs(px - ref) > WINDOW:
            return
        ev_step.append(step); ev_side.append(s); ev_px.append(px)
        ev_qty.append(q); ev_prio.append(prio); ev_fill.append(is_fill)

    def end_of_event():
        # Per Databento docs, F never changes the book: the matching C/M does.
        # Fills whose C/M did not arrive within the same event are counted once
        # (diagnostics) and carried over until their C/M arrives.
        for o_id, q in pending.items():
            stats["late_fill_qty"] += q
            carry[o_id] = carry.get(o_id, 0) + q
        pending.clear()

    def take_fill(o_id):
        return pending.pop(o_id, 0) + (carry.pop(o_id, 0) if carry else 0)

    n = len(ts)
    for i in range(n):
        t = ts[i]
        while g < n_grid and grid_ns[g] < t:
            take_snapshot(g, i - 1)
            g += 1
        step = g - 1  # event belongs to step g-1; valid only if 0 <= step < n_steps

        a = action[i]
        sd = side[i]
        s = 0 if sd == S_BID else (1 if sd == S_ASK else -1)
        px, q, o_id = price[i], size[i], oid[i]

        if a == A_ADD:
            if s >= 0:
                orders[o_id] = [s, px, q, i]
                level_add(s, px, q)

        elif a == A_CANCEL:
            o = orders.get(o_id)
            if o is not None:
                fq = take_fill(o_id)
                stats["matched_fill_qty"] += min(fq, q)
                rem = min(q, o[2])
                level_sub(o[0], o[1], rem)
                emit(step, o[0], o[1], rem - min(fq, rem), o[3], False)
                o[2] -= rem
                if o[2] <= 0:
                    del orders[o_id]

        elif a == A_MODIFY:
            o = orders.get(o_id)
            if o is None:
                if s >= 0:
                    orders[o_id] = [s, px, q, i]
                    level_add(s, px, q)
            elif px != o[1] or q > o[2]:
                # Price change or size increase: order loses priority
                fq = take_fill(o_id)
                stats["matched_fill_qty"] += min(fq, o[2])
                level_sub(o[0], o[1], o[2])
                emit(step, o[0], o[1], o[2] - min(fq, o[2]), o[3], False)
                o[1], o[2], o[3] = px, q, i
                level_add(o[0], px, q)
            else:
                # Size decrease at the same price: priority kept
                dec = o[2] - q
                fq = take_fill(o_id)
                stats["matched_fill_qty"] += min(fq, dec)
                level_sub(o[0], o[1], dec)
                emit(step, o[0], o[1], dec - min(fq, dec), o[3], False)
                o[2] = q
                if o[2] <= 0:
                    del orders[o_id]

        elif a == A_FILL:
            o = orders.get(o_id)
            if o is not None:
                emit(step, o[0], o[1], q, o[3], True)
                pending[o_id] = pending.get(o_id, 0) + q

        elif a == A_TRADE:
            if 0 <= step < n_steps:
                if sd == S_BID:
                    buy_vol[step] += q
                elif sd == S_ASK:
                    sell_vol[step] += q

        elif a == A_CLEAR:
            orders.clear(); levels[0].clear(); levels[1].clear(); pending.clear(); carry.clear()

        if flags[i] & F_LAST and pending:
            end_of_event()

    while g < n_grid:
        take_snapshot(g, n - 1)
        g += 1
    stats["unmatched_fill_qty"] = int(sum(pending.values()) + sum(carry.values()))  # never matched

    ev_step = np.asarray(ev_step, dtype=np.int32)
    step_ptr = np.searchsorted(ev_step, np.arange(n_steps + 1)).astype(np.int64)

    out = dict(
        grid_ns=grid_ns, best_bid=best_bid, best_ask=best_ask,
        bid_sz=bid_sz, ask_sz=ask_sz, snap_last_idx=snap_last_idx,
        buy_vol=buy_vol, sell_vol=sell_vol,
        ev_step=ev_step,
        ev_side=np.asarray(ev_side, dtype=np.int8),
        ev_px=np.asarray(ev_px, dtype=np.int64),
        ev_qty=np.asarray(ev_qty, dtype=np.int32),
        ev_prio=np.asarray(ev_prio, dtype=np.int64),
        ev_fill=np.asarray(ev_fill, dtype=bool),
        step_ptr=step_ptr,
    )
    return out, stats


def load_arrays(path, symbol=SYMBOL):
    import databento as db
    df = db.DBNStore.from_file(path).to_df()
    df = df[df["symbol"] == symbol]
    arrays = dict(
        ts=df.index.as_unit("ns").asi8,
        action=df["action"].to_numpy(dtype="S1").view(np.uint8),
        side=df["side"].to_numpy(dtype="S1").view(np.uint8),
        price=np.rint(df["price"].fillna(0).to_numpy() / TICK).astype(np.int64),
        size=df["size"].to_numpy().astype(np.int64),
        oid=df["order_id"].to_numpy(),
        flags=df["flags"].to_numpy(),
    )
    del df
    return arrays


def process_file(args):
    path, out_dir = args
    date_str = pd.to_datetime(path.name.split("-")[2].split(".")[0]).strftime("%Y-%m-%d")
    out_path = out_dir / f"{date_str}.npz"
    if out_path.exists():
        return f"{date_str}: already done"
    t0 = time.time()
    arr = load_arrays(path)
    out, stats = preprocess_day(grid_ns=rth_grid(date_str), **arr)
    if len(out["ev_step"]) == 0 or (out["best_bid"] == 0).mean() > 0.01:
        return f"{date_str}: ERROR empty book or no events - not saved"
    np.savez_compressed(out_path, **out)

    spread = out["best_ask"] - out["best_bid"]
    return (f"{date_str}: rows={len(arr['ts']):,} events={len(out['ev_step']):,} "
            f"time={time.time() - t0:.0f}s | crossed={stats['crossed']} "
            f"spread_1tick={np.mean(spread == 1):.1%} "
            f"median_L1 bid/ask={np.median(out['bid_sz'][:, 0]):.0f}/{np.median(out['ask_sz'][:, 0]):.0f} "
            f"| fills matched={stats['matched_fill_qty']:,} late={stats['late_fill_qty']:,} "
            f"unmatched={stats['unmatched_fill_qty']:,}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.raw_dir).rglob("*.mbo.dbn.zst"))
    # Keep weekdays only (weekend files hold no regular session)
    files = [f for f in files
             if pd.to_datetime(f.name.split("-")[2].split(".")[0]).weekday() < 5]
    print(f"{len(files)} trading-day files")

    with Pool(args.workers) as pool:
        for msg in pool.imap_unordered(process_file, [(f, out_dir) for f in files]):
            print(msg, flush=True)


if __name__ == "__main__":
    main()