"""Where transactions come from. Anything that returns the `transactions` contract works.

- `synthetic(...)`  realistic fake B2B customers, for demos, tests and CI
- `from_csv(path)`  a file with customer_id, date, amount[, regime]
- `from_plugin("module:function")`  load a private adapter without this package knowing about it.
  That is how a company plugs its own database in: the adapter lives in the company's repo.
"""
from __future__ import annotations

import importlib
import os

import numpy as np
import pandas as pd

from repurchase.transactions import prepare_transactions

# Customer archetypes of a building-materials-style B2B distributor (all invented).
#   share, purchases per year when active, yearly churn, amount median, amount spread, seasonal
ARCHETYPES = {
    "regular":  dict(share=0.22, per_year=7.0, churn=0.18, median=900,  spread=0.8, seasonal=0.2),
    "seasonal": dict(share=0.13, per_year=4.0, churn=0.20, median=1400, spread=0.9, seasonal=0.8),
    "project":  dict(share=0.50, per_year=2.5, churn=0.85, median=1800, spread=1.1, seasonal=0.3),
    "key":      dict(share=0.05, per_year=16.0, churn=0.08, median=4000, spread=0.9, seasonal=0.2),
    "occasional": dict(share=0.10, per_year=1.0, churn=0.35, median=500, spread=1.0, seasonal=0.3),
}
HIGH_SEASON = (9, 10, 11, 12, 1, 2, 3)  # southern-hemisphere building season


def synthetic(n_customers: int = 1500, start: str = "2014-01-01", end: str = "2026-11-30",
              seed: int = 7, regime_breaks: tuple[str, ...] = (), id_carryover: float = 0.1) -> pd.DataFrame:
    """Generate purchases. With `regime_breaks`, simulate ERP migrations: after each break only
    `id_carryover` of customers keep their id (the rest get a new one), like a real migration."""
    rng = np.random.default_rng(seed)
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
    span = (t1 - t0).days
    names, probs = zip(*[(k, v["share"]) for k, v in ARCHETYPES.items()], strict=True)
    rows = []
    for cid in range(n_customers):
        a = ARCHETYPES[rng.choice(names, p=np.array(probs) / sum(probs))]
        # more customers arrive in later years (the business grows)
        first = t0 + pd.Timedelta(days=int(span * rng.beta(1.6, 1.0)))
        life_days = rng.exponential(365 / a["churn"])
        last_alive = min(first + pd.Timedelta(days=int(life_days)), t1)
        rate = a["per_year"] * rng.lognormal(0, 0.4) / 365
        level = a["median"] * rng.lognormal(0, 0.6)
        day = first
        while day <= last_alive:
            in_season = day.month in HIGH_SEASON
            # thin out off-season purchases for seasonal customers
            if rng.random() < (1 - a["seasonal"] * (0 if in_season else 0.85)):
                rows.append((cid, day, level * rng.lognormal(0, a["spread"])))
            gap = rng.gamma(2.0, 1 / (2.0 * rate))
            # occasional long pause, then a comeback
            if rng.random() < 0.04:
                gap += rng.uniform(200, 700)
            day = day + pd.Timedelta(days=max(1, int(gap)))
    tx = pd.DataFrame(rows, columns=["customer_id", "date", "amount"])
    tx["amount"] = tx["amount"].round(2)

    if regime_breaks:
        cuts = [pd.Timestamp(b) for b in regime_breaks]
        tx["regime"] = np.searchsorted(np.array(cuts, dtype="datetime64[ns]"), tx["date"].to_numpy(), side="right")
        tx["regime"] = tx["regime"].map(lambda i: f"system_{i + 1}")
        new_id = {}
        for r in sorted(tx["regime"].unique())[1:]:
            for cid in tx.loc[tx.regime == r, "customer_id"].unique():
                if rng.random() > id_carryover:
                    new_id[(r, cid)] = f"{r}-{cid}"
        tx["customer_id"] = [new_id.get((r, c), c) for r, c in zip(tx["regime"], tx["customer_id"], strict=True)]
        tx["customer_id"] = tx["customer_id"].astype(str)
    return prepare_transactions(tx)


def from_csv(path: str) -> pd.DataFrame:
    return prepare_transactions(pd.read_csv(path))


def from_plugin(spec: str) -> pd.DataFrame:
    """`spec` = "package.module:function"; the function returns a transactions DataFrame."""
    mod, _, fn = spec.partition(":")
    return prepare_transactions(getattr(importlib.import_module(mod), fn or "load")())


def load(spec: str | None = None) -> pd.DataFrame:
    """Pick a source: explicit spec, else $REPURCHASE_SOURCE, else synthetic.
    Spec forms: "synthetic", "csv:path/to/file.csv", "module:function"."""
    spec = spec or os.getenv("REPURCHASE_SOURCE") or "synthetic"
    if spec == "synthetic":
        return synthetic()
    if spec.startswith("csv:"):
        return from_csv(spec[4:])
    return from_plugin(spec)
