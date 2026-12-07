"""The one data contract: a table of purchases.

Required columns
    customer_id   any hashable id
    date          purchase date
    amount        net amount, in one stable currency (use USD or another hard currency
                  when local inflation is high; otherwise amounts are not comparable over years)

Optional column
    regime        which system / era the row comes from. When a company migrates its ERP,
                  customer ids often do not carry over, so a customer looks "lost" when it
                  simply got a new id. Training snapshots never let a label window cross
                  the end of a regime (see `features.snapshots`).
"""
from __future__ import annotations

import pandas as pd

REQUIRED = ("customer_id", "date", "amount")


def prepare_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize: one row per customer, day (and regime), positive amounts only."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    tx = df.loc[:, [c for c in (*REQUIRED, "regime") if c in df.columns]].copy()
    tx = tx.dropna(subset=list(REQUIRED))
    tx["date"] = pd.to_datetime(tx["date"]).dt.tz_localize(None).dt.normalize()
    tx["amount"] = pd.to_numeric(tx["amount"], errors="coerce")
    tx = tx[tx["amount"] > 0]
    keys = ["customer_id", "date"] + (["regime"] if "regime" in tx.columns else [])
    # several invoices on the same day are one buying decision
    tx = tx.groupby(keys, as_index=False, sort=False)["amount"].sum()
    return tx.sort_values(["customer_id", "date"], ignore_index=True)


def regime_bounds(tx: pd.DataFrame) -> pd.DataFrame:
    """First and last date seen in each regime."""
    if "regime" not in tx.columns:
        return pd.DataFrame({"start": [tx["date"].min()], "end": [tx["date"].max()]}, index=["all"])
    return tx.groupby("regime")["date"].agg(start="min", end="max")
