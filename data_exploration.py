import time
from pathlib import Path

import databento as db
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

files = sorted(Path("data/raw").rglob("*.mbo.dbn.zst"))
print(f"{len(files)} files:")
for f in files:
    print(f"  {f.name}  {f.stat().st_size / 1e6:.1f} MB")

# Inspect one full trading day
path = [f for f in files if "20261201" in f.name][0]
t0 = time.time()
df = db.DBNStore.from_file(path).to_df()
print(f"\nLoaded {path.name}: {len(df):,} rows in {time.time() - t0:.1f}s")
print(f"Memory: {df.memory_usage(deep=True).sum() / 1e9:.2f} GB")

print("\nColumns / dtypes:")
print(df.dtypes)

print("\nTop symbols:")
print(df["symbol"].value_counts().head(10))

es = df[df["symbol"] == "ESZ6"]
print(f"\nESZ6 rows: {len(es):,}")
print("\nActions:")
print(es["action"].value_counts())
print("\nSides:")
print(es["side"].value_counts())
print("\nFlags:")
print(es["flags"].value_counts().head(10))

# Regular trading hours: 9:30-16:00 New York time
ts_ny = es.index.tz_convert("America/New_York")
rth = es[(ts_ny.time >= pd.Timestamp("09:30").time()) & (ts_ny.time < pd.Timestamp("16:00").time())]
print(f"\nESZ6 rows in RTH: {len(rth):,}")
print(f"Price range in RTH: {rth['price'].min()} - {rth['price'].max()}")

print("\nFirst 20 ESZ6 rows:")
print(es.head(20))

print("\n10 RTH trades/fills:")
print(rth[rth["action"].isin(["T", "F"])].head(10))