"""Synthetic orders from a known BG/NBD + Gamma-Gamma process.

Modes:
- "standard": exactly the model's story, so fitted parameters should recover the truth.
- "seasonal": purchase rates swing with the calendar (peak in late November). BG/NBD assumes a
  constant rate, so this tests a mild, realistic violation.
- "correlated": a customer's average spend rises with their purchase rate. This breaks the
  Gamma-Gamma independence assumption on purpose.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

from .data import EPOCH, Transactions, from_records

MODES = ("standard", "seasonal", "correlated")


@dataclass(frozen=True)
class TrueParams:
    r: float = 0.75
    alpha: float = 8.0
    a: float = 0.8
    b: float = 2.5
    p: float = 6.0
    q: float = 4.0
    gamma: float = 15.0


@dataclass
class SimResult:
    rows: list  # (customer_id, iso_date, amount, channel, order_id)
    truth: TrueParams
    mode: str
    start: str
    obs_days: int
    customers: dict = field(default_factory=dict)  # per-customer latent values

    def transactions(self) -> Transactions:
        cust = [r[0] for r in self.rows]
        day = [(date.fromisoformat(r[1]) - EPOCH).days for r in self.rows]
        amt = [r[2] for r in self.rows]
        ch = [r[3] for r in self.rows]
        oid = [r[4] for r in self.rows]
        return from_records(cust, day, amt, ch, oid)

    @property
    def end_day(self) -> int:
        return (date.fromisoformat(self.start) - EPOCH).days + self.obs_days

    def write_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["order_id", "customer_id", "order_date", "amount", "channel"])
            for c, d, a, ch, oid in self.rows:
                w.writerow([oid, c, d, f"{a:.2f}", ch])
        return path

    def truth_dict(self) -> dict:
        return {"mode": self.mode, "start": self.start, "obs_days": self.obs_days, "params": asdict(self.truth)}


def _season(week_abs: np.ndarray | float, amp: float = 0.6) -> np.ndarray | float:
    # multiplier with a peak around calendar week 47 (late November)
    return 1.0 + amp * np.cos(2.0 * np.pi * (np.asarray(week_abs) - 47.0) / 52.18)


def simulate(
    n_customers: int = 2000,
    seed: int = 0,
    mode: str = "standard",
    params: TrueParams | None = None,
    start: str = "2024-01-01",
    obs_weeks: int = 104,
    acq_weeks: int = 96,
    refund_rate: float = 0.0,
    dup_rate: float = 0.0,
    channels: tuple = (("web", 0.55), ("store", 0.30), ("marketplace", 0.15)),
) -> SimResult:
    """Simulate customers acquired uniformly over the first acq_weeks of an obs_weeks window."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if n_customers > 20000:
        raise ValueError("keep n_customers at 20000 or fewer")
    tp = params or TrueParams()
    rng = np.random.default_rng(seed)
    start_day = (date.fromisoformat(start) - EPOCH).days
    start_week_of_year = date.fromisoformat(start).timetuple().tm_yday / 7.0
    obs_days = obs_weeks * 7

    lam = rng.gamma(tp.r, 1.0 / tp.alpha, n_customers)
    drop = rng.beta(tp.a, tp.b, n_customers)
    nu = rng.gamma(tp.q, 1.0 / tp.gamma, n_customers)
    if mode == "correlated":
        # mean spend p/nu grows like lambda^0.7: frequent buyers spend more per order
        nu = nu * (lam / (tp.r / tp.alpha)) ** -0.7
    birth = rng.uniform(0.0, acq_weeks, n_customers)
    names, weights = zip(*channels, strict=True)
    chan = rng.choice(np.array(names), size=n_customers, p=np.array(weights) / sum(weights))
    season_max = 1.6

    rows = []
    alive_at_end = np.zeros(n_customers, bool)
    n_tx = np.zeros(n_customers, int)
    oid = 0
    for i in range(n_customers):
        cid = f"C{i + 1:05d}"
        times = [birth[i]]
        alive = True
        t = birth[i]
        while True:
            if mode == "seasonal":
                # thinning: propose at the peak rate, accept by the seasonal multiplier
                t += rng.exponential(1.0 / (lam[i] * season_max))
                if t >= obs_weeks:
                    break
                if rng.uniform() > _season(start_week_of_year + t) / season_max:
                    continue
            else:
                t += rng.exponential(1.0 / lam[i]) if lam[i] > 0 else np.inf
                if t >= obs_weeks:
                    break
            times.append(t)
            # BG/NBD: after each repeat purchase the customer leaves for good with probability p
            if rng.uniform() < drop[i]:
                alive = False
                break
        alive_at_end[i] = alive
        n_tx[i] = len(times)
        amounts = rng.gamma(tp.p, 1.0 / nu[i], len(times))
        for tt, amt in zip(times, amounts, strict=True):
            day = start_day + int(np.floor(tt * 7.0))
            oid += 1
            amt = max(round(float(amt), 2), 0.01)
            iso = str(np.datetime64(day, "D"))
            rows.append((cid, iso, amt, str(chan[i]), f"O{oid:07d}"))
            if dup_rate and rng.uniform() < dup_rate:
                rows.append((cid, iso, amt, str(chan[i]), f"O{oid:07d}"))
            if refund_rate and rng.uniform() < refund_rate:
                rday = min(day + int(rng.integers(1, 31)), start_day + obs_days - 1)
                oid += 1
                rows.append((cid, str(np.datetime64(rday, "D")), -amt, str(chan[i]), f"O{oid:07d}"))
    rows.sort(key=lambda r: (r[1], r[4]))
    customers = {
        "ids": [f"C{i + 1:05d}" for i in range(n_customers)],
        "lambda": lam,
        "dropout": drop,
        "nu": nu,
        "mean_spend": tp.p / nu,
        "birth_week": birth,
        "alive_at_end": alive_at_end,
    }
    return SimResult(rows, tp, mode, start, obs_days, customers)
