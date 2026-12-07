# Customer repurchase

**Which existing B2B customers will buy again in the next 90 days — and how much?**
A small, production-shaped ML system that closes the loop: point-in-time features, time-based backtesting
against an honest baseline, calibrated probabilities, a scoring API, a call queue for the people who make the
calls (click to dial, log the outcome, automatic retries), and a randomized contact test that measures what
the calls actually added.

> Built for a real distributor and published with **synthetic data only**. The package knows nothing about
> any company: real data plugs in through an adapter that lives in the company's own repository.

## Why this is harder than it looks

| Pitfall | What this repo does |
|-|-|
| **Leakage.** Features computed with data from after the prediction date make any model look great. | Every row is a snapshot at cutoff *T*: features use purchases strictly before *T*, labels the window after. A test tampers with the future and checks that no feature changes. |
| **Random splits.** The same customer appears in many monthly snapshots; a random split tests on the training set. | Train on earlier cutoffs, test on later ones, with a gap so no training label window overlaps the test. |
| **No baseline.** "AUC 0.86" means nothing alone. | Every backtest reports *rank by recency* next to the model. The model has to beat it. |
| **ERP migrations.** Customer ids rarely survive a system change, so every customer looks churned at the boundary. | An optional `regime` column: label windows never cross the end of a regime. The synthetic generator can simulate migrations. |
| **Drifting probabilities.** A model trained on one period is miscalibrated on another. | `recalibrate()` fits an isotonic map on recent labeled snapshots without retraining the ranking. |
| **Propensity ≠ impact.** The customers most likely to buy would often buy anyway. | A built-in contact test: stratified random split of the list, bootstrap confidence intervals, and a minimum-detectable-effect check *before* running it. |

## Results on synthetic data

`repurchase backtest` — trained on monthly cutoffs 2015–2021-09, tested on 33 cutoffs 2022–2024:

| Model | AUC | Avg. precision | Buy rate in top 10% | Lift | Brier |
|-|-|-|-|-|-|
| Recency only (baseline) | 0.845 | 0.596 | 67.2% | 2.6× | — |
| Gradient boosting | **0.860** | **0.692** | **80.3%** | **3.1×** | 0.126 |
| Logistic regression | 0.860 | 0.684 | 79.3% | 3.1× | 0.128 |

Calibration by decile stays within a few points of the observed rate. Most of the signal is recency and
purchase frequency — which is exactly why the baseline is there.

## Quick start

```bash
pip install -e ".[api,app,dev]"
pytest -q
repurchase backtest                       # synthetic data, prints the table above
uvicorn api.main:app --reload             # http://localhost:8000/docs
streamlit run app/streamlit_app.py        # http://localhost:8501
```

or `docker compose up`.

`streamlit run app/demo_bot.py` opens a separate mock-up (in Spanish, invented data): open quotes followed up
by a voice bot, with a three-arm test. It is a design sketch: no model is trained and nobody is called.

## How it fits together

```
 your data ──► TransactionSource ──► snapshots(T) ──► RepurchaseModel ──► score ──► API / app
 (adapter)     customer_id, date,    features < T     P(buy), amount      ranked     call list,
               amount[, regime]      labels ≥ T       if it buys          list       contact test
```

| Path | What |
|-|-|
| `src/repurchase/transactions.py` | the data contract and its validation |
| `src/repurchase/features.py` | point-in-time snapshots |
| `src/repurchase/model.py` | classifier + amount regressor, recalibration, save/load |
| `src/repurchase/evaluation.py` | time-based backtest, ranking metrics, calibration |
| `src/repurchase/experiment.py` | randomized contact test and power check |
| `src/repurchase/calls.py` | call campaigns: queue, outcomes, retries, and campaign results |
| `src/repurchase/explain.py` | plain-language reasons per customer (EN/ES) |
| `src/repurchase/sources.py` | synthetic generator, CSV, and plugin loader |
| `api/` · `app/` | FastAPI scoring service · Streamlit front end |

### Plugging in real data

Write a function in *your* repository that returns a DataFrame with `customer_id, date, amount`
(optionally `regime`), then:

```bash
REPURCHASE_SOURCE="my_company.adapter:load" \
REPURCHASE_CONTACTS="my_company.adapter:contacts" \
REPURCHASE_DB=~/private/calls.db \
streamlit run app/streamlit_app.py
```

Campaigns and call logs live in a SQLite file outside the repository (default `~/.customer-repurchase/calls.db`).

The data never enters this repository. A pre-commit hook blocks data files, tax-id-like numbers and a
private word list kept outside version control.

## Model card

- **Predicts:** probability that a customer with at least one past purchase buys in the next 90 days,
  and the amount if they do. Expected value = both multiplied, used to rank.
- **Population:** customers active in the last 3 years. New customers are out of scope (no history).
- **Validated:** time-based backtest and calibration by decile. The randomized contact test is built in
  but has not been run on real customers yet, so the impact of the calls is still unknown.
- **Known limits:** the amount model is a ranking aid, not a forecast (typical error is a multiple, not a
  percentage). Probabilities must be recalibrated after a regime change. A high score means *likely to
  buy*, not *worth calling*: only the contact test answers that.
