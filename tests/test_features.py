import pandas as pd
import pytest

from repurchase import FEATURES, prepare_transactions, snapshot, snapshots
from repurchase.sources import synthetic


@pytest.fixture(scope="module")
def tx():
    return synthetic(n_customers=300, start="2018-01-01", end="2024-12-31", seed=1)


def test_no_future_leakage(tx):
    """Adding or changing purchases on/after the cutoff must not change any feature."""
    T = pd.Timestamp("2022-03-01")
    before = snapshot(tx, T)
    future = tx[tx["date"] >= T].copy()
    future["amount"] *= 10  # tamper with the future
    tampered = pd.concat([tx[tx["date"] < T], future, pd.DataFrame(
        {"customer_id": [tx["customer_id"].iloc[0]], "date": [T + pd.Timedelta(days=5)], "amount": [1e6]})])
    after = snapshot(prepare_transactions(tampered), T)
    pd.testing.assert_frame_equal(before[["customer_id", *FEATURES]], after[["customer_id", *FEATURES]])


def test_labels_match_window():
    tx = prepare_transactions(pd.DataFrame({
        "customer_id": ["a", "a", "a", "b", "b"],
        "date": ["2023-01-10", "2023-02-01", "2023-05-15", "2022-12-01", "2023-08-01"],
        "amount": [100, 50, 70, 30, 10]}))
    s = snapshot(tx, "2023-03-01", horizon_days=90).set_index("customer_id")
    assert s.loc["a", "bought"] == 1 and s.loc["a", "future_amount"] == 70  # May 15 is inside 90 days
    assert s.loc["b", "bought"] == 0                                         # Aug 1 is outside
    assert s.loc["a", "n_purchases"] == 2 and s.loc["a", "days_since_last"] == 28
    assert s.loc["a", "gap_mean"] == 22


def test_same_day_invoices_are_one_purchase():
    tx = prepare_transactions(pd.DataFrame({"customer_id": [1, 1], "date": ["2023-01-01"] * 2, "amount": [10, 5]}))
    assert len(tx) == 1 and tx["amount"].iloc[0] == 15


def test_regime_windows_never_cross_a_migration():
    tx = synthetic(n_customers=200, start="2018-01-01", end="2024-12-31", seed=2, regime_breaks=("2022-01-01",))
    s = snapshots(tx, "2018-06-01", "2024-12-31", horizon_days=90)
    bounds = tx.groupby("regime")["date"].max()
    ends = s["cutoff"] + pd.Timedelta(days=89)
    assert (ends <= s["regime"].map(bounds)).all()
