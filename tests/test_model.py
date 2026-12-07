import pandas as pd
import pytest
from fastapi.testclient import TestClient

from repurchase import RepurchaseModel, snapshots
from repurchase.evaluation import backtest
from repurchase.experiment import assign_groups, evaluate, min_detectable_effect
from repurchase.sources import synthetic


@pytest.fixture(scope="module")
def data():
    tx = synthetic(n_customers=600, start="2016-01-01", end="2024-12-31", seed=3)
    tr = snapshots(tx, "2017-01-01", "2021-06-01", max_recency_days=1095)
    te = snapshots(tx, "2022-01-01", "2024-06-01", max_recency_days=1095)
    return tx, tr, te


def test_model_beats_random_and_saves(data, tmp_path):
    _, tr, te = data
    res, models, _ = backtest(tr, te, kinds=("boosting",))
    assert res.set_index("model").loc["boosting", "auc"] > 0.75
    p = models["boosting"].save(tmp_path / "m.joblib")
    again = RepurchaseModel.load(p)
    assert (again.predict_proba(te.head(50)) == models["boosting"].predict_proba(te.head(50))).all()
    assert p.with_suffix(".json").exists()


def test_recalibration_matches_observed_rate(data):
    _, tr, te = data
    m = RepurchaseModel().fit(tr).recalibrate(te)
    assert abs(m.predict_proba(te).mean() - te["bought"].mean()) < 0.01


def test_experiment_groups_are_balanced(data):
    _, tr, te = data
    scored = RepurchaseModel().fit(tr).score(te[te["cutoff"] == te["cutoff"].max()])
    asg = assign_groups(scored, 200, seed=0)
    counts = asg["group"].value_counts()
    assert counts["contact"] == counts["control"] == 100
    g = asg.groupby("group")["expected_value"].mean()
    assert abs(g["contact"] - g["control"]) / g.mean() < 0.25
    out = te[te["cutoff"] == te["cutoff"].max()][["customer_id", "bought", "future_amount"]]
    r = evaluate(asg, out, n_boot=200)
    assert r["buy_rate_diff_ci95"][0] <= r["buy_rate_diff"] <= r["buy_rate_diff_ci95"][1]


def test_min_detectable_effect_shrinks_with_n():
    assert min_detectable_effect(1000, 0.1) < min_detectable_effect(100, 0.1)


def test_api_scores_customers():
    from api.main import app
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        body = {"cutoff": "2024-06-01", "lang": "es", "customers": [
            {"customer_id": "x", "purchases": [{"date": "2024-01-10", "amount": 500},
                                               {"date": "2024-03-05", "amount": 700}]},
            {"customer_id": "y", "purchases": [{"date": "2021-02-01", "amount": 90}]}]}
        r = client.post("/score", json=body)
        assert r.status_code == 200
        s = {x["customer_id"]: x for x in r.json()["scores"]}
        assert s["x"]["p_buy"] > s["y"]["p_buy"]
        assert client.post("/score", json={"customers": []}).status_code == 422


def test_csv_source_roundtrip(tmp_path):
    from repurchase.sources import from_csv
    df = synthetic(n_customers=20, start="2022-01-01", end="2023-01-01")
    df.to_csv(tmp_path / "t.csv", index=False)
    assert len(from_csv(str(tmp_path / "t.csv"))) == len(df)
    assert isinstance(df["date"].iloc[0], pd.Timestamp)


def test_train_for_today_is_calibrated_to_recent_rate():
    tx = synthetic(n_customers=600, start="2016-01-01", end="2024-12-31", seed=4)
    m = RepurchaseModel.train_for_today(tx)
    assert "not recalibrated" not in m.meta["calibrated_on"]
    last = tx["date"].max() - pd.Timedelta(days=90)
    from repurchase.features import snapshot
    snap = snapshot(tx, last, max_recency_days=1095)
    assert abs(m.predict_proba(snap).mean() - snap["bought"].mean()) < 0.05


def test_reasons_singular_and_currency():
    from repurchase.explain import reasons
    r = {"days_since_last": 1, "gap_mean": float("nan"), "overdue_ratio": float("nan"), "log_amount_max": 9.0}
    es = reasons(r, "es", currency="USD")
    assert es[0] == "Compró hace 1 día" and "USD" in es[1]
    assert reasons({**r, "days_since_last": 5}, "en")[0] == "Bought 5 days ago"
