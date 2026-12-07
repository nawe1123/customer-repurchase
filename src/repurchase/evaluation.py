"""Backtesting over time. Never a random split: customers repeat across snapshots, and the
future must not leak into training. Train on cutoffs before a date, test on cutoffs after,
with a gap so training label windows end before the first test cutoff."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from repurchase.model import RepurchaseModel


def ranking_metrics(df: pd.DataFrame, score_col: str, top_frac: float = 0.10) -> dict:
    """Metrics that matter for a call list, computed per cutoff (one list per month)."""
    y, s = df["bought"], df[score_col]
    rank = df.groupby("cutoff")[score_col].rank(ascending=False, pct=True)
    top = df[rank <= top_frac]
    return {
        "auc": roc_auc_score(y, s) if y.nunique() > 1 else np.nan,
        "avg_precision": average_precision_score(y, s) if y.nunique() > 1 else np.nan,
        "base_rate": y.mean(),
        f"buy_rate_top_{int(top_frac * 100)}pct": top["bought"].mean(),
        f"lift_top_{int(top_frac * 100)}pct": top["bought"].mean() / y.mean() if y.mean() else np.nan,
        f"buyers_captured_top_{int(top_frac * 100)}pct": top["bought"].sum() / max(y.sum(), 1),
        f"amount_captured_top_{int(top_frac * 100)}pct": top["future_amount"].sum() / max(df["future_amount"].sum(), 1e-9),
    }


def backtest(train: pd.DataFrame, test: pd.DataFrame, kinds=("boosting", "logistic"),
             horizon_days: int = 90) -> tuple[pd.DataFrame, dict[str, RepurchaseModel], pd.DataFrame]:
    """Compare models against the simplest honest baseline: rank by recency."""
    rows, models = [], {}
    scored = test[["customer_id", "cutoff", "bought", "future_amount", "days_since_last"]].copy()
    scored["recency_only"] = -scored["days_since_last"]
    rows.append({"model": "recency only (baseline)", **ranking_metrics(scored, "recency_only")})
    for kind in kinds:
        m = RepurchaseModel(horizon_days=horizon_days, kind=kind).fit(train)
        scored[kind] = m.predict_proba(test)
        rows.append({"model": kind, **ranking_metrics(scored, kind),
                     "brier": brier_score_loss(test["bought"], scored[kind])})
        models[kind] = m
    return pd.DataFrame(rows), models, scored


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), bins, labels=False) + 1
    return d.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index()
