"""Two models behind one object.

- classifier: P(buys in the next `horizon_days`)
- regressor:  how much, *if* it buys (trained on buyers only, on log amount)
- expected value = P(buy) x amount-if-buy, the number to rank a call list by.

Probabilities learned on one period can drift (a new ERP, a new market). `recalibrate`
fits an isotonic map on recent labeled snapshots without retraining the ranking.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from repurchase.features import FEATURES


def make_classifier(kind: str = "boosting"):
    if kind == "boosting":
        return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300,
                                              l2_regularization=1.0, random_state=0)
    if kind == "logistic":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.5, max_iter=2000))
    raise ValueError(f"unknown model kind: {kind}")


@dataclass
class RepurchaseModel:
    horizon_days: int = 90
    kind: str = "boosting"
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.clf = make_classifier(self.kind)
        self.reg = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0)
        self.calibrator: IsotonicRegression | None = None

    # ---------------------------------------------------------------- training
    def fit(self, snaps: pd.DataFrame) -> RepurchaseModel:
        X, y = snaps[self.features], snaps["bought"]
        if y.nunique() < 2:
            raise ValueError("training snapshots need both buyers and non-buyers")
        self.clf.fit(X, y)
        buyers = snaps[snaps["bought"] == 1]
        self.reg.fit(buyers[self.features], np.log1p(buyers["future_amount"]))
        self.meta.update(trained_rows=int(len(snaps)), trained_buyers=int(len(buyers)),
                         trained_from=str(snaps["cutoff"].min().date()),
                         trained_until=str(snaps["cutoff"].max().date()),
                         base_rate=float(y.mean()))
        return self

    def recalibrate(self, recent: pd.DataFrame) -> RepurchaseModel:
        """Map raw scores to the buy rate seen in `recent` snapshots (labels must be complete)."""
        raw = self._raw(recent)
        self.calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw, recent["bought"])
        self.meta["calibrated_on"] = f"{recent['cutoff'].min().date()}..{recent['cutoff'].max().date()}"
        return self

    # --------------------------------------------------------------- inference
    def _raw(self, snaps: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(snaps[self.features])[:, 1]

    def predict_proba(self, snaps: pd.DataFrame) -> np.ndarray:
        p = self._raw(snaps)
        return self.calibrator.predict(p) if self.calibrator is not None else p

    def predict_amount(self, snaps: pd.DataFrame) -> np.ndarray:
        return np.expm1(self.reg.predict(snaps[self.features]))

    def score(self, snaps: pd.DataFrame) -> pd.DataFrame:
        out = snaps[["customer_id", "cutoff", *self.features]].copy()
        out["p_buy"] = self.predict_proba(snaps)
        out["amount_if_buy"] = self.predict_amount(snaps)
        out["expected_value"] = out["p_buy"] * out["amount_if_buy"]
        return out.sort_values("expected_value", ascending=False, ignore_index=True)

    # ------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        path.with_suffix(".json").write_text(json.dumps(
            {"horizon_days": self.horizon_days, "kind": self.kind, **self.meta}, indent=2))
        return path

    @classmethod
    def train_for_today(cls, tx: pd.DataFrame, horizon_days: int = 90, max_recency_days: int | None = 3 * 365,
                        calib_days: int = 120, min_calib_buyers: int = 10, kind: str = "boosting") -> RepurchaseModel:
        """Train on every complete label window, then recalibrate on the most recent ones.

        Ranking is learned from all the history (regimes respected). Probabilities are then
        mapped to the buy rate of the last `calib_days` of complete windows, built with the full
        cross-regime history — the same way today's list is scored. Skipped, and noted in
        `meta`, when those recent windows have fewer than `min_calib_buyers` buyers.
        """
        from repurchase.features import snapshot, snapshots

        last = tx["date"].max() - pd.Timedelta(days=horizon_days)
        start = tx["date"].min() + pd.Timedelta(days=365)
        m = cls(horizon_days=horizon_days, kind=kind).fit(
            snapshots(tx, start, last, horizon_days, max_recency_days=max_recency_days))
        flat = tx.drop(columns="regime", errors="ignore")
        recent = [snapshot(flat, T, horizon_days, max_recency_days)
                  for T in pd.date_range(last - pd.Timedelta(days=calib_days), last, freq="14D")]
        recent = pd.concat([r for r in recent if len(r)], ignore_index=True) if recent else pd.DataFrame()
        if len(recent) and recent["bought"].sum() >= min_calib_buyers and recent["bought"].nunique() == 2:
            m.recalibrate(recent)
        else:
            m.meta["calibrated_on"] = "not recalibrated: too few recent buyers"
        return m

    @staticmethod
    def load(path: str | Path) -> RepurchaseModel:
        m = joblib.load(path)
        if not isinstance(m, RepurchaseModel):
            raise TypeError(f"{path} is not a RepurchaseModel")
        return m
