"""Kaplan-Meier survival curves with Greenwood confidence intervals.

In a non-contractual business nobody announces that they left, so "churn" needs a rule.
Here a customer counts as lapsed (the event) when they have not bought for more than
`inactivity_days` before the end of the data. Their active lifetime is the time from first to
last purchase. Customers who bought within the inactivity window are censored at their
current first-to-last span: they lived at least that long and may live longer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Transactions

_Z = {0.90: 1.6448536269514722, 0.95: 1.959963984540054, 0.99: 2.5758293035489004}


@dataclass
class KMResult:
    time: np.ndarray  # event times, starting with 0
    at_risk: np.ndarray
    events: np.ndarray
    censored: np.ndarray
    survival: np.ndarray
    se: np.ndarray  # Greenwood standard error of S(t)
    lower: np.ndarray
    upper: np.ndarray
    n: int

    def at(self, t: float) -> float:
        """S(t) as a right-continuous step function."""
        i = np.searchsorted(self.time, t, side="right") - 1
        return float(self.survival[max(i, 0)]) if i >= 0 else 1.0

    def median(self) -> float | None:
        below = np.nonzero(self.survival <= 0.5)[0]
        return float(self.time[below[0]]) if len(below) else None

    def as_rows(self, group: str = "all") -> list[dict]:
        return [
            {
                "group": group,
                "time": float(t),
                "at_risk": int(n),
                "events": int(d),
                "censored": int(c),
                "survival": round(float(s), 6),
                "se": round(float(e), 6),
                "lower": round(float(lo), 6),
                "upper": round(float(hi), 6),
            }
            for t, n, d, c, s, e, lo, hi in zip(
                self.time, self.at_risk, self.events, self.censored, self.survival, self.se, self.lower, self.upper, strict=True
            )
        ]


def kaplan_meier(durations, events, conf: float = 0.95, ci: str = "log-log") -> KMResult:
    """Product-limit estimator.

    S(t) = prod_{t_i <= t} (1 - d_i / n_i)
    Greenwood: Var[S(t)] = S(t)^2 * sum_{t_i <= t} d_i / (n_i (n_i - d_i))
    ci="plain" gives S +/- z se (clipped to [0, 1]); ci="log-log" uses the log(-log S) transform,
    which keeps the band inside [0, 1] and behaves better in the tails.
    """
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=bool)
    if durations.shape != events.shape or durations.ndim != 1:
        raise ValueError("durations and events must be 1-D arrays of the same length")
    if np.any(durations < 0):
        raise ValueError("durations must be non-negative")
    z = _Z.get(round(conf, 2))
    if z is None:
        raise ValueError("conf must be 0.90, 0.95 or 0.99")
    n = len(durations)
    times = np.unique(durations)
    idx = np.searchsorted(times, durations)
    d = np.bincount(idx, weights=events.astype(float), minlength=len(times))
    c = np.bincount(idx, weights=(~events).astype(float), minlength=len(times))
    at_risk = n - np.concatenate([[0.0], np.cumsum(d + c)[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        s_all = np.cumprod(1.0 - d / at_risk)
        gw_all = np.cumsum(np.where(d > 0, np.where(at_risk > d, d / (at_risk * (at_risk - d)), np.inf), 0.0))

    # report at time 0 and at every event time
    ev = d > 0
    grid_idx = np.nonzero(ev)[0]
    lead = not (grid_idx.size and times[grid_idx[0]] == 0)
    grid_t = times[grid_idx]
    if lead:
        grid_t = np.concatenate([[0.0], grid_t])
    grp = np.searchsorted(grid_t, times, side="right") - 1
    cens = np.bincount(grp, weights=c, minlength=len(grid_t))
    s = s_all[grid_idx]
    gw = gw_all[grid_idx]
    n_ev, d_ev = at_risk[grid_idx], d[grid_idx]
    if lead:
        s = np.concatenate([[1.0], s])
        gw = np.concatenate([[0.0], gw])
        n_ev = np.concatenate([[float(n)], n_ev])
        d_ev = np.concatenate([[0.0], d_ev])
    with np.errstate(divide="ignore", invalid="ignore"):
        se = s * np.sqrt(gw)
        if ci == "plain":
            lo, hi = np.clip(s - z * se, 0, 1), np.clip(s + z * se, 0, 1)
        elif ci == "log-log":
            v = np.sqrt(gw) / np.abs(np.log(s))
            lo = s ** np.exp(z * v)
            hi = s ** np.exp(-z * v)
        else:
            raise ValueError("ci must be 'plain' or 'log-log'")
    first = gw == 0  # S = 1 exactly: no uncertainty yet
    lo = np.where(first, s, np.where(np.isfinite(lo), lo, 0.0))
    hi = np.where(first, s, np.where(np.isfinite(hi), hi, np.where(s > 0, 1.0, 0.0)))
    se = np.where(np.isfinite(se), se, 0.0)
    return KMResult(grid_t, n_ev, d_ev, cens, s, se, lo, hi, n)


def lifetimes_from_transactions(tx: Transactions, end_day: int | None = None, inactivity_days: int = 120):
    """Per-customer (duration_days, lapsed) under the inactivity rule described above."""
    end_day = tx.end_day if end_day is None else int(end_day)
    sub = tx.before(end_day)
    n = tx.n_customers
    first = np.full(n, np.iinfo(np.int64).max)
    last = np.full(n, np.iinfo(np.int64).min)
    np.minimum.at(first, sub.cust, sub.day)
    np.maximum.at(last, sub.cust, sub.day)
    seen = first < np.iinfo(np.int64).max
    duration = (last - first)[seen].astype(float)
    lapsed = (end_day - last[seen]) > inactivity_days
    return np.nonzero(seen)[0], duration, lapsed


def survival_by_group(tx: Transactions, end_day: int | None = None, inactivity_days: int = 120, conf: float = 0.95) -> dict:
    """KM curves for all customers and, when a channel column exists, per channel."""
    codes, dur, ev = lifetimes_from_transactions(tx, end_day, inactivity_days)
    out = {"all": kaplan_meier(dur, ev, conf)}
    if tx.channel is not None:
        ch = tx.channel[codes]
        for name in sorted(set(ch.tolist())):
            mask = ch == name
            if mask.sum() >= 30:
                out[name] = kaplan_meier(dur[mask], ev[mask], conf)
    return out
