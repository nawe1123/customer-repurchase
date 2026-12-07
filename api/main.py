"""Scoring API.

    uvicorn api.main:app --reload

$MODEL_PATH points to a saved model. Without it, the API trains a demo model on synthetic
data at startup, so the repo runs anywhere with zero setup.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from datetime import date

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from repurchase import __version__, sources
from repurchase.explain import reasons
from repurchase.features import snapshot
from repurchase.model import RepurchaseModel
from repurchase.transactions import prepare_transactions

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = os.getenv("MODEL_PATH")
    if path and os.path.exists(path):
        STATE["model"], STATE["origin"] = RepurchaseModel.load(path), path
    else:
        m = RepurchaseModel.train_for_today(sources.synthetic())
        STATE["model"], STATE["origin"] = m, "demo model trained on synthetic data"
    yield
    STATE.clear()


app = FastAPI(title="Customer repurchase", version=__version__, lifespan=lifespan)


class Purchase(BaseModel):
    date: date
    amount: float = Field(gt=0)


class Customer(BaseModel):
    customer_id: str
    purchases: list[Purchase] = Field(min_length=1)


class ScoreRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=50_000)
    cutoff: date | None = None
    lang: str = "en"


class Score(BaseModel):
    customer_id: str
    p_buy: float
    amount_if_buy: float
    expected_value: float
    reasons: list[str]


class ScoreResponse(BaseModel):
    model: dict
    cutoff: date
    horizon_days: int
    scores: list[Score]


@app.get("/health")
def health():
    m: RepurchaseModel = STATE["model"]
    return {"status": "ok", "version": __version__, "model": STATE["origin"], **m.meta}


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest):
    m: RepurchaseModel = STATE["model"]
    cutoff = pd.Timestamp(req.cutoff or date.today())
    tx = prepare_transactions(pd.DataFrame(
        [{"customer_id": c.customer_id, "date": p.date, "amount": p.amount}
         for c in req.customers for p in c.purchases]))
    snap = snapshot(tx, cutoff, m.horizon_days)
    if snap.empty:
        raise HTTPException(422, "no customer has purchases before the cutoff")
    out = m.score(snap)
    return ScoreResponse(
        model={"origin": STATE["origin"], **m.meta}, cutoff=cutoff.date(), horizon_days=m.horizon_days,
        scores=[Score(customer_id=str(r.customer_id), p_buy=r.p_buy, amount_if_buy=r.amount_if_buy,
                      expected_value=r.expected_value, reasons=reasons(r._asdict(), req.lang))
                for r in out.itertuples(index=False)])
