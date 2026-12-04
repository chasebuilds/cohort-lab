"""Gamma-Gamma spend model and discounted CLV.

Spend model (Fader, Hardie and Lee 2005, "RFM and CLV: Using Iso-Value Curves for Customer
Base Analysis"; also Fader and Hardie's 2013 note on the Gamma-Gamma model):
each transaction value z ~ Gamma(shape p, rate nu); across customers nu ~ Gamma(shape q, rate gamma).
The model assumes a customer's average spend is independent of how often they buy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import bgnbd
from .optimize import log_space_se, minimize
from .special import gammaln

PARAM_NAMES = ("p", "q", "gamma")


@dataclass(frozen=True)
class GammaGammaParams:
    p: float
    q: float
    gamma: float

    def as_dict(self) -> dict:
        return {k: float(getattr(self, k)) for k in PARAM_NAMES}

    @property
    def population_mean_spend(self) -> float:
        """E[Z] = p * gamma / (q - 1), defined for q > 1."""
        return self.p * self.gamma / (self.q - 1.0) if self.q > 1 else float("inf")


def log_likelihood(params: GammaGammaParams, x, m) -> np.ndarray:
    """Per-customer log-likelihood of the mean spend m over x transactions (x >= 1).

    log L = lnG(px+q) - lnG(px) - lnG(q) + q ln(gamma) + (px-1) ln(m) + px ln(x) - (px+q) ln(gamma + m x)
    """
    x = np.asarray(x, dtype=float)
    m = np.asarray(m, dtype=float)
    p, q, g = params.p, params.q, params.gamma
    px = p * x
    return (
        gammaln(px + q)
        - gammaln(px)
        - gammaln(q)
        + q * np.log(g)
        + (px - 1.0) * np.log(m)
        + px * np.log(x)
        - (px + q) * np.log(g + m * x)
    )


def _neg_ll(lp, x, m, penalizer):
    ll = log_likelihood(GammaGammaParams(*np.exp(lp)), x, m)
    return -ll.mean() + penalizer * float(np.sum(np.exp(lp) ** 2))


@dataclass
class GammaGammaFit:
    params: GammaGammaParams
    log_likelihood: float
    n: int
    converged: bool
    method: str
    se: dict = field(default_factory=dict)
    independence: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "model": "Gamma-Gamma",
            "params": self.params.as_dict(),
            "se": self.se,
            "population_mean_spend": self.params.population_mean_spend,
            "log_likelihood": self.log_likelihood,
            "n_customers": self.n,
            "converged": self.converged,
            "optimizer": self.method,
            "independence_check": self.independence,
        }


def independence_check(x, m) -> dict:
    """Correlation between purchase count and mean spend among repeat buyers.

    The Gamma-Gamma model assumes none. Pearson on raw values and Spearman on ranks are both reported.
    """
    x = np.asarray(x, dtype=float)
    m = np.asarray(m, dtype=float)
    keep = (x > 0) & (m > 0)
    x, m = x[keep], m[keep]
    if len(x) < 3 or np.std(x) == 0 or np.std(m) == 0:
        return {"n": len(x), "pearson": float("nan"), "spearman": float("nan"), "verdict": "not enough variation to check"}
    pearson = float(np.corrcoef(x, m)[0, 1])
    rx = _rank(x)
    rm = _rank(m)
    spearman = float(np.corrcoef(rx, rm)[0, 1])
    worst = max(abs(pearson), abs(spearman))
    if worst < 0.1:
        verdict = "ok: negligible correlation"
    elif worst < 0.3:
        verdict = "caution: weak correlation, spend forecasts may be slightly biased"
    else:
        verdict = "violated: spend depends on frequency, Gamma-Gamma CLV is unreliable"
    return {"n": len(x), "pearson": pearson, "spearman": spearman, "verdict": verdict}


def _rank(v: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank)."""
    order = np.argsort(v, kind="stable")
    ranks = np.empty(len(v))
    ranks[order] = np.arange(1, len(v) + 1)
    _uniq, inv = np.unique(v, return_inverse=True)
    sums = np.bincount(inv, weights=ranks)
    counts = np.bincount(inv)
    return (sums / counts)[inv]


def fit(x, m, penalizer: float = 0.0, method: str = "nelder-mead", compute_se: bool = True) -> GammaGammaFit:
    """Fit on repeat customers only (x > 0, m > 0)."""
    x = np.asarray(x, dtype=float)
    m = np.asarray(m, dtype=float)
    indep = independence_check(x, m)
    keep = (x > 0) & (m > 0)
    x, m = x[keep], m[keep]
    if len(x) < 10:
        raise ValueError("need at least 10 repeat customers to fit Gamma-Gamma")
    x0 = np.log([2.0, 3.0, float(np.mean(m))])
    res = minimize(lambda lp: _neg_ll(lp, x, m, penalizer), x0, method=method)
    params = GammaGammaParams(*np.exp(res.x))
    se = {}
    if compute_se:
        vals = log_space_se(lambda lp: _neg_ll(lp, x, m, 0.0) * len(x), res.x)
        se = {k: float(v) for k, v in zip(PARAM_NAMES, vals, strict=True)}
    ll = float(log_likelihood(params, x, m).sum())
    return GammaGammaFit(params, ll, len(x), res.converged, res.method, se, indep)


def expected_spend(params: GammaGammaParams, x, m) -> np.ndarray:
    """Expected value of a future transaction given x past repeat transactions with mean m.

    E[Z | x, m] = (gamma + m x) p / (p x + q - 1). A weighted blend of the population mean
    and the customer's own mean; with x = 0 it is the population mean p gamma / (q - 1).
    """
    x = np.asarray(x, dtype=float)
    m = np.where(np.asarray(x) > 0, np.asarray(m, dtype=float), 0.0)
    p, q, g = params.p, params.q, params.gamma
    if q <= 1:
        raise ValueError("q <= 1: the spend model has no finite mean")
    return (g + m * x) * p / (p * x + q - 1.0)


def clv(
    bg: bgnbd.BGNBDParams,
    gg: GammaGammaParams,
    x,
    t_x,
    T,
    m,
    horizon_months: int = 12,
    annual_discount: float = 0.10,
    unit_days: float = 7.0,
    margin: float = 1.0,
) -> np.ndarray:
    """Discounted customer lifetime value over a horizon.

    CLV = margin * E[spend] * sum_{k=1..H} (E[Y(k months)] - E[Y(k-1 months)]) / (1 + d)^k,
    with a monthly discount rate d = (1 + annual)^(1/12) - 1.
    """
    spend = expected_spend(gg, x, m)
    d = (1.0 + annual_discount) ** (1.0 / 12.0) - 1.0
    per_month = 30.4375 / unit_days
    total = np.zeros(np.shape(np.asarray(x, dtype=float)))
    prev = np.zeros_like(total)
    for k in range(1, horizon_months + 1):
        cur = bgnbd.expected_purchases(bg, k * per_month, x, t_x, T)
        total += (cur - prev) / (1.0 + d) ** k
        prev = cur
    return margin * spend * total
