"""Point-in-time snapshots: what we knew about each customer on a cutoff date, and what happened next.

The golden rule: features at cutoff T use only purchases strictly before T.
Labels use purchases in [T, T + horizon). `tests/test_features.py` checks both.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from repurchase.transactions import regime_bounds

FEATURES = [
    "days_since_last",   # recency
    "tenure_days",       # days since first purchase
    "n_purchases",       # purchase days, ever
    "n_90", "n_180", "n_365",
    "log_amount_total", "log_amount_365", "log_amount_last", "log_amount_max",
    "gap_mean",          # usual days between purchases
    "gap_cv",            # how regular those gaps are (std / mean)
    "overdue_ratio",     # days_since_last / gap_mean: > 1 means later than usual
    "trend_365",         # log(amount last 365d) - log(amount the 365d before)
    "active_months",     # distinct months with a purchase
    "season_share",      # share of past purchases that fell in the months of the coming window
    "cutoff_month",
]


def snapshot(tx: pd.DataFrame, cutoff, horizon_days: int = 90,
             max_recency_days: int | None = None) -> pd.DataFrame:
    """One row per customer with at least one purchase before `cutoff`."""
    T = pd.Timestamp(cutoff).normalize()
    hist = tx[tx["date"] < T]
    if hist.empty:
        return pd.DataFrame(columns=["customer_id", "cutoff", *FEATURES, "bought", "future_amount"])

    days = (T - hist["date"]).dt.days.to_numpy()
    amt = hist["amount"].to_numpy()
    h = pd.DataFrame({
        "customer_id": hist["customer_id"].to_numpy(),
        "days": days,
        "amount": amt,
        "in90": days <= 90, "in180": days <= 180, "in365": days <= 365,
        "a365": np.where(days <= 365, amt, 0.0),
        "a_prev365": np.where((days > 365) & (days <= 730), amt, 0.0),
        "month": hist["date"].dt.to_period("M").to_numpy(),
        "moy": hist["date"].dt.month.to_numpy(),
    })
    g = h.groupby("customer_id", sort=False)
    f = pd.DataFrame({
        "days_since_last": g["days"].min(),
        "tenure_days": g["days"].max(),
        "n_purchases": g.size(),
        "n_90": g["in90"].sum(), "n_180": g["in180"].sum(), "n_365": g["in365"].sum(),
        "amount_total": g["amount"].sum(),
        "amount_365": g["a365"].sum(),
        "amount_prev_365": g["a_prev365"].sum(),
        "amount_max": g["amount"].max(),
        "active_months": g["month"].nunique(),
    })
    # last purchase amount: rows are sorted by date within customer, so the smallest `days` is last
    f["amount_last"] = h.loc[g["days"].idxmin(), ["customer_id", "amount"]].set_index("customer_id")["amount"]

    # gaps between consecutive purchase days (days decreases as dates increase)
    gaps = -g["days"].diff()
    gs = gaps.groupby(h["customer_id"]).agg(["mean", "std"])
    f["gap_mean"] = gs["mean"]
    f["gap_cv"] = gs["std"] / gs["mean"]
    f["overdue_ratio"] = f["days_since_last"] / f["gap_mean"]
    f["trend_365"] = np.log1p(f["amount_365"]) - np.log1p(f["amount_prev_365"])

    window_months = {(T + pd.Timedelta(days=d)).month for d in range(0, horizon_days, 15)}
    f["season_share"] = h[np.isin(h["moy"], list(window_months))].groupby("customer_id").size()
    f["season_share"] = f["season_share"].fillna(0) / f["n_purchases"]
    f["cutoff_month"] = T.month
    for c in ("total", "365", "last", "max"):
        f[f"log_amount_{c}"] = np.log1p(f[f"amount_{c}"])

    fut = tx[(tx["date"] >= T) & (tx["date"] < T + pd.Timedelta(days=horizon_days))]
    f["future_amount"] = fut.groupby("customer_id")["amount"].sum().reindex(f.index).fillna(0.0)
    f["bought"] = (f["future_amount"] > 0).astype(int)
    f["cutoff"] = T

    if max_recency_days is not None:
        f = f[f["days_since_last"] <= max_recency_days]
    f.index.name = "customer_id"
    return f.reset_index()[["customer_id", "cutoff", *FEATURES, "bought", "future_amount"]]


def snapshots(tx: pd.DataFrame, start, end, horizon_days: int = 90, freq: str = "MS",
              max_recency_days: int | None = None) -> pd.DataFrame:
    """Stack monthly snapshots between `start` and `end`.

    If `tx` has a `regime` column, each regime is snapshotted on its own and a cutoff is
    only used when its whole label window fits inside the regime. That keeps an ERP
    migration from turning every customer into a fake churner.
    """
    out = []
    bounds = regime_bounds(tx)
    for regime, (r_start, r_end) in bounds.iterrows():
        part = tx if regime == "all" else tx[tx["regime"] == regime]
        last_ok = r_end - pd.Timedelta(days=horizon_days - 1)
        for T in pd.date_range(max(pd.Timestamp(start), r_start), min(pd.Timestamp(end), last_ok), freq=freq):
            s = snapshot(part, T, horizon_days, max_recency_days)
            if len(s):
                s.insert(1, "regime", regime)
                out.append(s)
    if not out:
        return pd.DataFrame(columns=["customer_id", "regime", "cutoff", *FEATURES, "bought", "future_amount"])
    return pd.concat(out, ignore_index=True)
