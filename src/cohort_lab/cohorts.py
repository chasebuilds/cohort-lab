"""Acquisition cohorts, retention matrices and net revenue retention."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Transactions, day_to_iso


def period_index(day, period: str = "month") -> np.ndarray:
    """Calendar period of each day: months since 1970-01, or Monday-start weeks since 1969-12-29."""
    day = np.asarray(day, dtype=np.int64)
    if period == "month":
        return day.astype("datetime64[D]").astype("datetime64[M]").astype(np.int64)
    if period == "week":
        return (day + 3) // 7  # 1970-01-01 was a Thursday
    raise ValueError("period must be 'month' or 'week'")


def period_label(idx: int, period: str) -> str:
    if period == "month":
        return str(np.datetime64(int(idx), "M"))
    return day_to_iso(int(idx) * 7 - 3)


@dataclass
class CohortTables:
    period: str
    labels: list
    sizes: np.ndarray  # customers acquired in each cohort
    active: np.ndarray  # [cohort, age] customers with a purchase in that period (NaN = not observed yet)
    revenue: np.ndarray  # [cohort, age] net revenue in that period
    logo_retention: np.ndarray  # active / size
    revenue_retention: np.ndarray  # revenue / revenue at age 0
    last_period_partial: bool

    def as_rows(self) -> list[dict]:
        rows = []
        for i, lab in enumerate(self.labels):
            for k in range(self.active.shape[1]):
                if np.isnan(self.active[i, k]):
                    continue
                rows.append(
                    {
                        "cohort": lab,
                        "age": k,
                        "cohort_size": int(self.sizes[i]),
                        "active_customers": int(self.active[i, k]),
                        "revenue": round(float(self.revenue[i, k]), 2),
                        "logo_retention": round(float(self.logo_retention[i, k]), 4),
                        "revenue_retention": round(float(self.revenue_retention[i, k]), 4),
                    }
                )
        return rows


def cohort_tables(tx: Transactions, period: str = "month", end_day: int | None = None) -> CohortTables:
    """Logo and revenue retention by acquisition cohort and periods since acquisition (age)."""
    end_day = tx.end_day if end_day is None else int(end_day)
    sub = tx.before(end_day)
    per = period_index(sub.day, period)
    n_cust = int(sub.cust.max()) + 1
    first = np.full(n_cust, np.iinfo(np.int64).max)
    np.minimum.at(first, sub.cust, per)
    seen = first < np.iinfo(np.int64).max
    p0 = int(first[seen].min())
    p_last = int(period_index(end_day - 1, period))
    n_per = p_last - p0 + 1
    coh = first[sub.cust] - p0
    age = per - first[sub.cust]

    sizes = np.bincount(first[seen] - p0, minlength=n_per).astype(float)
    revenue = np.zeros((n_per, n_per))
    np.add.at(revenue, (coh, age), sub.amount)
    # unique (customer, period) pairs give active counts
    pair = np.unique(sub.cust.astype(np.int64) * 100_000 + (per - p0))
    pc, pp = pair // 100_000, pair % 100_000
    active = np.zeros((n_per, n_per))
    np.add.at(active, (first[pc] - p0, pp - (first[pc] - p0)), 1.0)

    observed = np.add.outer(np.arange(n_per), np.arange(n_per)) < n_per
    active[~observed] = np.nan
    revenue[~observed] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        logo = active / sizes[:, None]
        rev_ret = revenue / revenue[:, :1]
    keep = sizes > 0
    labels = [period_label(p0 + i, period) for i in range(n_per)]
    period_end = (
        int(np.datetime64(p_last + 1, "M").astype("datetime64[D]").astype(np.int64)) if period == "month" else (p_last + 1) * 7 - 3
    )
    return CohortTables(
        period=period,
        labels=[lab for lab, k in zip(labels, keep, strict=True) if k],
        sizes=sizes[keep],
        active=active[keep],
        revenue=revenue[keep],
        logo_retention=logo[keep],
        revenue_retention=rev_ret[keep],
        last_period_partial=end_day < period_end,
    )


def net_revenue_retention(tx: Transactions, end_day: int | None = None, window_days: int = 365) -> dict:
    """NRR and GRR for a non-contractual business.

    Base: customers with revenue in the prior window [end - 2w, end - w).
    NRR = their revenue in the current window [end - w, end) / their prior-window revenue.
    GRR caps each customer's current revenue at their prior revenue, so it ignores expansion.
    """
    end_day = tx.end_day if end_day is None else int(end_day)
    cur_lo, prev_lo = end_day - window_days, end_day - 2 * window_days
    note = None
    span = end_day - int(tx.day.min())
    if prev_lo < int(tx.day.min()):
        if span < 60:
            return {"window_days": window_days, "nrr": None, "grr": None, "note": "history too short for NRR"}
        shorter = (span // 2) // 30 * 30
        note = f"history shorter than two {window_days}-day windows; used {shorter}-day windows"
        window_days = shorter
        cur_lo, prev_lo = end_day - window_days, end_day - 2 * window_days
    n = tx.n_customers
    prev = np.bincount(tx.cust, weights=np.where((tx.day >= prev_lo) & (tx.day < cur_lo), tx.amount, 0.0), minlength=n)
    cur = np.bincount(tx.cust, weights=np.where((tx.day >= cur_lo) & (tx.day < end_day), tx.amount, 0.0), minlength=n)
    base = prev > 0
    base_rev = float(prev[base].sum())
    cur_rev = float(cur[base].sum())
    return {
        "window_days": window_days,
        "prior_window": [day_to_iso(prev_lo), day_to_iso(cur_lo - 1)],
        "current_window": [day_to_iso(cur_lo), day_to_iso(end_day - 1)],
        "base_customers": int(base.sum()),
        "base_revenue": round(base_rev, 2),
        "base_revenue_now": round(cur_rev, 2),
        "retained_customers": int((base & (cur > 0)).sum()),
        "nrr": cur_rev / base_rev if base_rev else None,
        "grr": float(np.minimum(cur[base], prev[base]).sum()) / base_rev if base_rev else None,
        "note": note,
    }
