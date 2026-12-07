from datetime import date, datetime

import pandas as pd

from repurchase.calls import CallStore, add_business_days, campaign_outcomes, tel_url, whatsapp_url


def _store(tmp_path):
    s = CallStore(tmp_path / "calls.db")
    asg = pd.DataFrame({"customer_id": ["a", "b", "c", "d"], "group": ["contact", "contact", "control", "contact"],
                        "p_buy": [0.5, 0.4, 0.3, 0.2], "expected_value": [50, 40, 30, 20],
                        "name": ["A", "B", "C", "D"], "phone": ["+541100000000", None, None, None]})
    return s, s.create_campaign("t", asg, "2024-01-01", 90, seed=1)


def test_queue_only_has_contact_group_in_rank_order(tmp_path):
    s, cid = _store(tmp_path)
    assert list(s.queue(cid, date(2024, 1, 2))["customer_id"]) == ["a", "b", "d"]


def test_outcome_rules(tmp_path):
    s, cid = _store(tmp_path)
    mon = datetime(2024, 1, 1, 10)
    s.log(cid, "a", "interested", at=mon)
    r = s.log(cid, "b", "no_answer", at=mon)
    assert r["next_call"] == "2024-01-03"
    q = s.queue(cid, date(2024, 1, 1))
    assert list(q["customer_id"]) == ["d"]                       # a done, b not due yet
    assert "b" in set(s.queue(cid, date(2024, 1, 3))["customer_id"])
    s.log(cid, "b", "no_answer", at=mon)
    s.log(cid, "b", "no_answer", at=mon)
    st = s.status(cid).set_index("customer_id")
    assert st.loc["b", "done"] and st.loc["a", "done"] and not st.loc["d", "done"]
    s.log(cid, "d", "call_back", next_call=date(2024, 2, 1), at=mon)
    assert s.status(cid, date(2024, 1, 31)).set_index("customer_id").loc["d", "due"] == False  # noqa: E712
    p = s.progress(cid)
    assert p["interested"] == 1 and p["calls"] == 5


def test_campaign_outcomes_wait_for_the_window(tmp_path):
    s, cid = _store(tmp_path)
    tx = pd.DataFrame({"customer_id": ["a", "c"], "date": pd.to_datetime(["2024-02-01", "2024-03-01"]), "amount": [10, 5]})
    assert campaign_outcomes(s, cid, tx) is None                 # data ends before the 90-day window closes
    tx2 = pd.concat([tx, pd.DataFrame({"customer_id": ["x"], "date": [pd.Timestamp("2024-06-01")], "amount": [1]})])
    out = campaign_outcomes(s, cid, tx2).set_index("customer_id")
    assert out.loc["a", "bought"] == 1 and out.loc["c", "bought"] == 1 and out.loc["b", "bought"] == 0
    assert len(out) == 4


def test_links_and_business_days():
    assert tel_url("+54 11 0000-0000") == "tel:+541100000000"
    assert whatsapp_url("+541100000000") == "https://wa.me/5491100000000"
    assert add_business_days(date(2024, 1, 5), 1) == date(2024, 1, 8)   # Friday -> Monday
