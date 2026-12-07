"""Plain-language reasons, so the person making the call knows why the customer is on the list."""
from __future__ import annotations

import math

TEXT = {
    "en": {
        "overdue": "Usually buys every {g}; last purchase {d} ago",
        "recent": "Bought {d} ago",
        "loyal": "Bought in {months:.0f} different months",
        "season": "{share:.0%} of past purchases fell in these months",
        "growing": "Spending more than the year before",
        "big": "Large account: up to {amount} in a single purchase",
        "dormant": "Dormant: {d} without buying",
        "day": ("day", "days"),
    },
    "es": {
        "overdue": "Suele comprar cada {g}; la última fue hace {d}",
        "recent": "Compró hace {d}",
        "loyal": "Compró en {months:.0f} meses distintos",
        "season": "El {share:.0%} de sus compras cayó en estos meses",
        "growing": "Viene comprando más que el año anterior",
        "big": "Cuenta grande: hasta {amount} en una sola compra",
        "dormant": "Dormido: {d} sin comprar",
        "day": ("día", "días"),
    },
}


def _days(n: float, t: dict) -> str:
    n = round(n)
    return f"{n} {t['day'][0] if n == 1 else t['day'][1]}"


def reasons(row, lang: str = "en", max_reasons: int = 3, currency: str = "") -> list[str]:
    t = TEXT.get(lang, TEXT["en"])
    out = []
    gap, days = row.get("gap_mean"), row.get("days_since_last")
    ratio = row.get("overdue_ratio")
    if gap and not math.isnan(gap) and ratio and 0.8 <= ratio <= 3:
        out.append(t["overdue"].format(g=_days(gap, t), d=_days(days, t)))
    elif days is not None and days <= 120:
        out.append(t["recent"].format(d=_days(days, t)))
    elif days is not None and days > 365:
        out.append(t["dormant"].format(d=_days(days, t)))
    if row.get("active_months", 0) >= 6:
        out.append(t["loyal"].format(months=row["active_months"]))
    if row.get("season_share", 0) >= 0.4 and row.get("n_purchases", 0) >= 3:
        out.append(t["season"].format(share=row["season_share"]))
    if row.get("trend_365", 0) > 0.5 and row.get("n_365", 0) >= 2:
        out.append(t["growing"])
    if row.get("log_amount_max", 0) >= math.log1p(5000):
        out.append(t["big"].format(amount=f"{currency} {math.expm1(row['log_amount_max']):,.0f}".strip()))
    return out[:max_reasons]
