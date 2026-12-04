"""Churn-risk worklist: valuable customers the model thinks have probably gone quiet."""

from __future__ import annotations

import numpy as np

from .data import Summary, day_to_iso


def churn_risk(
    summary: Summary,
    p_alive: np.ndarray,
    clv: np.ndarray | None = None,
    max_p_alive: float = 0.35,
    value_quantile: float = 0.8,
    limit: int = 50,
) -> list[dict]:
    """Customers with P(alive) below max_p_alive and historical revenue in the top (1 - value_quantile).

    Sorted by value at risk = historical revenue * (1 - P(alive)). One-time buyers never appear:
    BG/NBD gives them P(alive) = 1 because it assumes nobody leaves before a second purchase.
    """
    rev = summary.revenue
    threshold = float(np.quantile(rev, value_quantile))
    pct_rank = (np.argsort(np.argsort(rev, kind="stable"), kind="stable") + 1) / len(rev)
    mask = (p_alive < max_p_alive) & (rev >= threshold) & (summary.x > 0)
    idx = np.nonzero(mask)[0]
    risk = rev[idx] * (1.0 - p_alive[idx])
    idx = idx[np.argsort(-risk, kind="stable")][:limit]
    out = []
    for i in idx:
        gap = (summary.last_day[i] - summary.first_day[i]) / summary.x[i]
        quiet = summary.end_day - summary.last_day[i]
        top = max(1, int(np.ceil((1 - pct_rank[i]) * 100)))
        why = (
            f"{int(summary.n_tx[i])} purchases, about one every {gap:.0f} days; "
            f"nothing for {quiet} days ({quiet / max(gap, 1):.1f}x the usual gap). "
            f"Spent {rev[i]:,.2f} in total (top {top}% of customers). "
            f"Model puts the chance they are still active at {p_alive[i] * 100:.0f}%."
        )
        row = {
            "customer_id": str(summary.ids[i]),
            "purchases": int(summary.n_tx[i]),
            "revenue": round(float(rev[i]), 2),
            "last_purchase": day_to_iso(int(summary.last_day[i])),
            "days_quiet": int(quiet),
            "usual_gap_days": round(float(gap), 1),
            "p_alive": round(float(p_alive[i]), 4),
            "value_at_risk": round(float(rev[i] * (1 - p_alive[i])), 2),
            "why": why,
        }
        if clv is not None:
            row["clv_12m"] = round(float(clv[i]), 2)
        out.append(row)
    return out
