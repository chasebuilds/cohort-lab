"""Recency, frequency, monetary scoring with named segments.

Each of R, F and M is scored 1 to 5 by quintile: the score is set by the share of customers with
a strictly worse value. Ties share one score, so two customers with the same value can never land
in different quintiles. When one value covers a big block (many one-time buyers), the block keeps
the lower score and some scores can be empty. For recency, fewer days since the last purchase scores higher.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Summary

# Ordered rules: the first one that matches names the segment. FM is the mean of the F and M scores.
SEGMENT_RULES = [
    ("Champions", "R >= 4 and FM >= 4", lambda r, f, fm: (r >= 4) & (fm >= 4)),
    ("Can't lose them", "R = 1 and FM >= 4", lambda r, f, fm: (r == 1) & (fm >= 4)),
    ("At risk", "R <= 2 and FM >= 3", lambda r, f, fm: (r <= 2) & (fm >= 3)),
    ("Loyal", "R >= 3 and FM >= 3", lambda r, f, fm: (r >= 3) & (fm >= 3)),
    ("New customers", "R = 5 and F = 1", lambda r, f, fm: (r == 5) & (f == 1)),
    ("Promising", "R = 4 and F = 1", lambda r, f, fm: (r == 4) & (f == 1)),
    ("Potential loyalists", "R >= 4 (rest)", lambda r, f, fm: r >= 4),
    ("About to sleep", "R = 3 and FM < 3", lambda r, f, fm: r == 3),
    ("Hibernating", "R = 2 and FM < 3", lambda r, f, fm: r == 2),
    ("Lost", "R = 1 and FM < 3", lambda r, f, fm: r == 1),
]
SEGMENT_NAMES = [s[0] for s in SEGMENT_RULES]


def quintile_scores(values, higher_is_better: bool = True) -> np.ndarray:
    """Score 1..5 from the share of customers with a strictly worse value.

    score = 1 + floor(5 * (customers strictly worse) / n). Equal values always get equal scores,
    and the best value present always gets the highest score its block reaches.
    """
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n == 0:
        return np.zeros(0, int)
    if not higher_is_better:
        v = -v
    _, inv, counts = np.unique(v, return_inverse=True, return_counts=True)
    below = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return np.clip(np.floor(5 * below[inv] / n).astype(int) + 1, 1, 5)


def assign_segments(r, f, m) -> np.ndarray:
    r, f, m = (np.asarray(v) for v in (r, f, m))
    fm = (f + m) / 2.0
    out = np.full(len(r), "", dtype=object)
    for name, _, rule in SEGMENT_RULES:
        hit = (out == "") & rule(r, f, fm)
        out[hit] = name
    if np.any(out == ""):
        raise AssertionError("segment rules are not exhaustive")
    return out.astype(str)


@dataclass
class RFMTable:
    ids: np.ndarray
    recency_days: np.ndarray
    frequency: np.ndarray
    monetary: np.ndarray
    R: np.ndarray
    F: np.ndarray
    M: np.ndarray
    segment: np.ndarray

    def as_rows(self) -> list[dict]:
        return [
            {
                "customer_id": str(i),
                "recency_days": int(rd),
                "frequency": int(fq),
                "monetary": round(float(mv), 2),
                "R": int(r),
                "F": int(f),
                "M": int(m),
                "rfm": f"{r}{f}{m}",
                "segment": str(s),
            }
            for i, rd, fq, mv, r, f, m, s in zip(
                self.ids, self.recency_days, self.frequency, self.monetary, self.R, self.F, self.M, self.segment, strict=True
            )
        ]

    def segment_summary(self) -> list[dict]:
        rules = {n: d for n, d, _ in SEGMENT_RULES}
        out = []
        total = len(self.ids)
        for name in SEGMENT_NAMES:
            mask = self.segment == name
            out.append(
                {
                    "segment": name,
                    "rule": rules[name],
                    "customers": int(mask.sum()),
                    "share": float(mask.sum() / total) if total else 0.0,
                    "revenue": round(float(self.monetary[mask].sum()), 2),
                    "mean_recency_days": float(self.recency_days[mask].mean()) if mask.any() else None,
                    "mean_frequency": float(self.frequency[mask].mean()) if mask.any() else None,
                }
            )
        return out


def rfm_table(summary: Summary) -> RFMTable:
    """RFM from a customer summary. Frequency = purchase days, monetary = total net revenue."""
    recency = summary.end_day - summary.last_day
    freq = summary.n_tx
    mon = summary.revenue
    R = quintile_scores(recency, higher_is_better=False)
    F = quintile_scores(freq)
    M = quintile_scores(mon)
    return RFMTable(summary.ids, recency, freq, mon, R, F, M, assign_segments(R, F, M))
