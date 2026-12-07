"""Call campaigns: turn a ranked list into a queue, log every attempt, measure the result.

A campaign freezes a list on a date: who is in it, their score, and which group they were
randomly assigned to. Only the `contact` group enters the call queue; the `control` group is
left alone so the contact test can measure what the calls added.

Storage is a single SQLite file ($REPURCHASE_DB, default ~/.customer-repurchase/calls.db): outside
any repository on purpose, because it holds names and phones.

Outcomes and what happens next (same logic as a typical CRM follow-up rule):
    interested         -> done (send a quote)
    bought_elsewhere   -> done
    not_interested     -> done
    wrong_number       -> done
    no_answer          -> retry in 2 business days; after the 3rd attempt, done
    call_back          -> retry on the chosen date (default: 2 business days)
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

OUTCOMES = ["interested", "call_back", "no_answer", "bought_elsewhere", "not_interested", "wrong_number"]
FINAL = {"interested", "bought_elsewhere", "not_interested", "wrong_number"}
MAX_ATTEMPTS = 3

LABELS = {
    "en": {"interested": "Interested", "call_back": "Call back", "no_answer": "No answer",
           "bought_elsewhere": "Already bought elsewhere", "not_interested": "Not interested",
           "wrong_number": "Wrong number"},
    "es": {"interested": "Interesado", "call_back": "Volver a llamar", "no_answer": "No atendió",
           "bought_elsewhere": "Ya compró a otro", "not_interested": "No le interesa",
           "wrong_number": "Número equivocado"},
}

SCHEMA = """
create table if not exists campaign (
    id integer primary key autoincrement,
    name text not null,
    created_at text not null,
    cutoff text not null,
    horizon_days integer not null,
    seed integer not null,
    meta text
);
create table if not exists member (
    campaign_id integer not null references campaign(id),
    customer_id text not null,
    grp text not null check (grp in ('contact', 'control')),
    rank integer not null,
    p_buy real, expected_value real,
    name text, phone text, why text,
    primary key (campaign_id, customer_id)
);
create table if not exists call (
    id integer primary key autoincrement,
    campaign_id integer not null,
    customer_id text not null,
    at text not null,
    outcome text not null,
    notes text,
    next_call text,
    caller text,
    foreign key (campaign_id, customer_id) references member(campaign_id, customer_id)
);
"""


def add_business_days(d: date, n: int) -> date:
    while n > 0:
        d += timedelta(days=1)
        if d.weekday() < 5:
            n -= 1
    return d


class CallStore:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or os.getenv("REPURCHASE_DB") or Path.home() / ".customer-repurchase" / "calls.db")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._con()) as c:
            c.executescript(SCHEMA)

    def _con(self):
        c = sqlite3.connect(self.path)
        c.execute("pragma foreign_keys = on")
        return c

    def _df(self, sql: str, params=()) -> pd.DataFrame:
        with closing(self._con()) as c:
            return pd.read_sql_query(sql, c, params=params)

    # ------------------------------------------------------------ campaigns
    def create_campaign(self, name: str, assigned: pd.DataFrame, cutoff, horizon_days: int,
                        seed: int, meta: dict | None = None) -> int:
        """`assigned`: customer_id, group ('contact'/'control'), p_buy, expected_value[, name, phone, why]."""
        a = assigned.reset_index(drop=True)
        with closing(self._con()) as c, c:
            cur = c.execute("insert into campaign (name, created_at, cutoff, horizon_days, seed, meta) values (?,?,?,?,?,?)",
                            (name, datetime.now().isoformat(timespec="seconds"), str(pd.Timestamp(cutoff).date()),
                             horizon_days, seed, json.dumps(meta or {})))
            cid = cur.lastrowid
            c.executemany(
                "insert into member values (?,?,?,?,?,?,?,?,?)",
                [(cid, str(r["customer_id"]), r["group"], i + 1, float(r["p_buy"]), float(r["expected_value"]),
                  r.get("name"), r.get("phone"), r.get("why")) for i, r in enumerate(a.to_dict("records"))])
        return cid

    def campaigns(self) -> pd.DataFrame:
        return self._df("""select c.*, sum(m.grp = 'contact') n_contact, sum(m.grp = 'control') n_control
                           from campaign c join member m on m.campaign_id = c.id group by c.id order by c.id desc""")

    def members(self, campaign_id: int) -> pd.DataFrame:
        return self._df("select * from member where campaign_id = ? order by rank", (campaign_id,))

    def calls(self, campaign_id: int) -> pd.DataFrame:
        return self._df("select * from call where campaign_id = ? order by at", (campaign_id,))

    # ---------------------------------------------------------------- queue
    def status(self, campaign_id: int, today: date | None = None) -> pd.DataFrame:
        """Every contact-group member with attempts, last outcome, next call date and whether it is due."""
        today = today or date.today()
        m = self.members(campaign_id)
        m = m[m["grp"] == "contact"].copy()
        k = self.calls(campaign_id)
        if len(k):
            last = k.groupby("customer_id").tail(1).set_index("customer_id")
            m["attempts"] = m["customer_id"].map(k.groupby("customer_id").size()).fillna(0).astype(int)
            m["last_outcome"] = m["customer_id"].map(last["outcome"])
            m["last_at"] = m["customer_id"].map(last["at"])
            m["next_call"] = m["customer_id"].map(last["next_call"])
        else:
            m["attempts"], m["last_outcome"], m["last_at"], m["next_call"] = 0, None, None, None
        m["done"] = m["last_outcome"].isin(FINAL) | (m["attempts"] >= MAX_ATTEMPTS)
        nxt = pd.to_datetime(m["next_call"], errors="coerce")
        m["due"] = ~m["done"] & (nxt.isna() | (nxt <= pd.Timestamp(today)))
        return m

    def queue(self, campaign_id: int, today: date | None = None) -> pd.DataFrame:
        s = self.status(campaign_id, today)
        # first time calls by rank, then retries due today
        return s[s["due"]].sort_values(["attempts", "rank"], ignore_index=True)

    def log(self, campaign_id: int, customer_id, outcome: str, notes: str = "", next_call: date | None = None,
            caller: str = "", at: datetime | None = None) -> dict:
        if outcome not in OUTCOMES:
            raise ValueError(f"unknown outcome {outcome!r}")
        at = at or datetime.now()
        attempts = int(self._df("select count(*) n from call where campaign_id=? and customer_id=?",
                                (campaign_id, str(customer_id)))["n"].iloc[0]) + 1
        if outcome in FINAL or (outcome == "no_answer" and attempts >= MAX_ATTEMPTS):
            next_call = None
        elif outcome == "no_answer" or next_call is None:
            next_call = add_business_days(at.date(), 2)
        row = dict(campaign_id=campaign_id, customer_id=str(customer_id), at=at.isoformat(timespec="seconds"),
                   outcome=outcome, notes=notes, next_call=str(next_call) if next_call else None, caller=caller)
        with closing(self._con()) as c, c:
            c.execute("insert into call (campaign_id, customer_id, at, outcome, notes, next_call, caller) "
                      "values (:campaign_id, :customer_id, :at, :outcome, :notes, :next_call, :caller)", row)
        return {**row, "attempt": attempts}

    def progress(self, campaign_id: int) -> dict:
        s = self.status(campaign_id)
        reached = s["last_outcome"].isin(FINAL - {"wrong_number"}) | (s["last_outcome"] == "call_back")
        return {"contact": len(s), "done": int(s["done"].sum()), "due_today": int(s["due"].sum()),
                "called_at_least_once": int((s["attempts"] > 0).sum()), "reached": int(reached.sum()),
                "interested": int((s["last_outcome"] == "interested").sum()),
                "calls": int(s["attempts"].sum())}


def campaign_outcomes(store: CallStore, campaign_id: int, tx: pd.DataFrame) -> pd.DataFrame | None:
    """Purchases of every member (both groups) in the campaign window, or None if the window is still open."""
    c = store.campaigns().set_index("id").loc[campaign_id]
    start = pd.Timestamp(c["cutoff"])
    end = start + pd.Timedelta(days=int(c["horizon_days"]))
    if end > tx["date"].max() + pd.Timedelta(days=1):
        return None
    m = store.members(campaign_id)
    w = tx[(tx["date"] >= start) & (tx["date"] < end)].copy()
    w["customer_id"] = w["customer_id"].astype(str)
    fut = w.groupby("customer_id")["amount"].sum()
    m["future_amount"] = m["customer_id"].map(fut).fillna(0.0)
    m["bought"] = (m["future_amount"] > 0).astype(int)
    return m.rename(columns={"grp": "group"})


def tel_url(phone: str) -> str:
    """`tel:` link. On Windows with Phone Link paired to a phone, clicking it dials from the phone."""
    return "tel:" + "".join(ch for ch in str(phone) if ch.isdigit() or ch == "+")


def whatsapp_url(phone: str) -> str:
    digits = "".join(ch for ch in str(phone) if ch.isdigit())
    # Argentine mobiles need a 9 after the country code on WhatsApp (+54 9 11 …)
    if digits.startswith("54") and not digits.startswith("549"):
        digits = "549" + digits[2:]
    return f"https://wa.me/{digits}"


def demo_contacts(customer_ids) -> pd.DataFrame:
    """Fake names and phones for the synthetic demo. 555-01xx numbers are reserved for fiction."""
    ids = pd.Series(list(customer_ids)).astype(str)
    n = np.arange(len(ids))
    return pd.DataFrame({"customer_id": ids, "name": "Customer " + ids,
                         "phone": [f"+1202555{100 + i % 100:04d}" for i in n]})
