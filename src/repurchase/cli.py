"""Command line.

    repurchase backtest --train-until 2021-09-01 --test-from 2022-01-01 --test-until 2024-09-01
    repurchase train --until 2024-09-01 --out models/model.joblib
    repurchase score --model models/model.joblib --out scores.csv
    repurchase synth --out data/synthetic.csv

Data source: --source (or $REPURCHASE_SOURCE): "synthetic", "csv:<path>" or "module:function".
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from repurchase import sources
from repurchase.evaluation import backtest, calibration_table
from repurchase.experiment import min_detectable_effect
from repurchase.features import snapshot, snapshots
from repurchase.model import RepurchaseModel


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="repurchase")
    p.add_argument("--source", default=None)
    p.add_argument("--horizon", type=int, default=90)
    p.add_argument("--max-recency", type=int, default=3 * 365, help="ignore customers dormant longer than this")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("backtest")
    b.add_argument("--train-from", default="2015-01-01")
    b.add_argument("--train-until", default="2021-09-01")
    b.add_argument("--test-from", default="2022-01-01")
    b.add_argument("--test-until", default="2024-09-01")

    t = sub.add_parser("train")
    t.add_argument("--from", dest="since", default="2015-01-01")
    t.add_argument("--until", required=True)
    t.add_argument("--kind", default="boosting", choices=["boosting", "logistic"])
    t.add_argument("--out", default="models/model.joblib")

    s = sub.add_parser("score")
    s.add_argument("--model", required=True)
    s.add_argument("--cutoff", default=None, help="default: today")
    s.add_argument("--out", required=True)

    y = sub.add_parser("synth")
    y.add_argument("--out", required=True)
    y.add_argument("--customers", type=int, default=1500)

    a = p.parse_args(argv)
    if a.cmd == "synth":
        sources.synthetic(n_customers=a.customers).to_csv(a.out, index=False)
        print(f"wrote {a.out}")
        return 0

    tx = sources.load(a.source)
    if a.cmd == "backtest":
        tr = snapshots(tx, a.train_from, a.train_until, a.horizon, max_recency_days=a.max_recency)
        te = snapshots(tx, a.test_from, a.test_until, a.horizon, max_recency_days=a.max_recency)
        print(f"train: {len(tr):,} rows, {tr['cutoff'].nunique()} cutoffs | "
              f"test: {len(te):,} rows, {te['cutoff'].nunique()} cutoffs")
        res, models, scored = backtest(tr, te, horizon_days=a.horizon)
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(res.round(3).to_string(index=False))
            print("\ncalibration (boosting):")
            print(calibration_table(scored["bought"], scored["boosting"]).round(3).to_string(index=False))
        per_month = te.groupby("cutoff").size().mean()
        print(f"\nA contact test on the top 10% (~{per_month * 0.1:.0f} customers/month, half contacted) "
              f"can detect a buy-rate lift of {min_detectable_effect(int(per_month * 0.05), te['bought'].mean()):.1%}"
              " or more in one month.")
        return 0
    if a.cmd == "train":
        tr = snapshots(tx, a.since, a.until, a.horizon, max_recency_days=a.max_recency)
        m = RepurchaseModel(horizon_days=a.horizon, kind=a.kind).fit(tr)
        print(f"saved {m.save(a.out)}  ({m.meta})")
        return 0
    if a.cmd == "score":
        m = RepurchaseModel.load(a.model)
        cutoff = pd.Timestamp(a.cutoff) if a.cutoff else pd.Timestamp.today().normalize()
        snap = snapshot(tx.drop(columns="regime", errors="ignore"), cutoff, m.horizon_days, a.max_recency)
        out = m.score(snap)
        out.to_csv(a.out, index=False)
        print(f"scored {len(out):,} customers at {cutoff.date()} -> {a.out}; "
              f"expected buyers in {m.horizon_days} days: {out['p_buy'].sum():.0f}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
