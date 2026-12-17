"""Single source of truth for data splits and default environment settings."""

# Chronological split (see docs/DECISIONS.md, D-022). Test days are used once, at the very end.
TRAIN_DAYS = [
    "2026-11-09", "2026-11-10", "2026-11-11", "2026-11-12", "2026-11-13",
    "2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20",
    "2026-11-23", "2026-11-24", "2026-11-25",
]
VAL_DAYS = ["2026-12-01", "2026-12-02"]
TEST_DAYS = ["2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09"]
SPLITS = {"train": TRAIN_DAYS, "val": VAL_DAYS, "test": TEST_DAYS,
          "all": TRAIN_DAYS + VAL_DAYS + TEST_DAYS}

DEFAULT_FEE = 0.02          # fee per contract in ticks (D-027)
DEFAULT_FEATURES = "base,queue,flow"
EPISODE_LEN = 1800          # 30 minutes; used for both training and evaluation (D-033)
# Tight inventory limit and stronger penalty to cut reward variance (D-032)
ENV_KWARGS = dict(max_inv=3, inv_penalty=0.002, markout_steps=10)