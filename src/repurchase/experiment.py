"""Does contacting customers *cause* more sales?

A propensity model finds the customers who will buy; many of them would buy anyway.
The only clean way to know what the calls add is to randomize: from the ranked list,
contact one group and leave a similar group alone, then compare.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def assign_groups(scored: pd.DataFrame, n: int, treat_share: float = 0.5, seed: int = 0,
                  rank_col: str = "expected_value") -> pd.DataFrame:
    """Take the top `n` customers and split them at random, within score bands, so both
    groups have the same mix of high and low scores."""
    top = scored.nlargest(n, rank_col).copy()
    rng = np.random.default_rng(seed)
    top["band"] = pd.qcut(top[rank_col].rank(method="first"), min(10, max(1, n // 10)), labels=False)
    top["group"] = "control"
    for _, idx in top.groupby("band").groups.items():
        idx = rng.permutation(np.asarray(idx))
        k = int(round(len(idx) * treat_share))
        top.loc[idx[:k], "group"] = "contact"
    return top.drop(columns="band")


def evaluate(assigned: pd.DataFrame, outcomes: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """`outcomes`: customer_id, bought (0/1), future_amount — what happened in the window."""
    d = assigned[["customer_id", "group"]].merge(outcomes[["customer_id", "bought", "future_amount"]],
                                                 on="customer_id", how="left").fillna({"bought": 0, "future_amount": 0})
    c, t = d[d.group == "control"], d[d.group == "contact"]
    rng = np.random.default_rng(seed)

    def boot(stat):
        vals = []
        for _ in range(n_boot):
            vals.append(stat(t.sample(len(t), replace=True, random_state=rng.integers(1e9)))
                        - stat(c.sample(len(c), replace=True, random_state=rng.integers(1e9))))
        return np.percentile(vals, [2.5, 97.5])

    conv = lambda x: x["bought"].mean()  # noqa: E731
    amt = lambda x: x["future_amount"].mean()  # noqa: E731
    return {
        "n_contact": len(t), "n_control": len(c),
        "buy_rate_contact": conv(t), "buy_rate_control": conv(c),
        "buy_rate_diff": conv(t) - conv(c), "buy_rate_diff_ci95": boot(conv),
        "amount_per_customer_contact": amt(t), "amount_per_customer_control": amt(c),
        "amount_per_customer_diff": amt(t) - amt(c), "amount_per_customer_diff_ci95": boot(amt),
        "incremental_amount_total": (amt(t) - amt(c)) * len(t),
    }


def min_detectable_effect(n_per_group: int, base_rate: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest difference in buy rate the test can reliably see (two-sided, normal approximation).
    Run this *before* the test: if the answer is larger than any plausible effect, the test
    cannot tell you anything and needs more customers or more time."""
    z = {0.05: 1.96, 0.10: 1.645}[alpha] + {0.8: 0.8416, 0.9: 1.2816}[power]
    return z * math.sqrt(2 * base_rate * (1 - base_rate) / n_per_group)
