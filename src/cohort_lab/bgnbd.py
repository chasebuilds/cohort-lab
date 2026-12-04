"""BG/NBD purchase model (Fader, Hardie and Lee 2005, "Counting Your Customers the Easy Way").

Story: while a customer is active, purchases arrive as a Poisson process with rate lambda.
After every purchase the customer drops out for good with probability p. Across customers,
lambda ~ Gamma(shape r, rate alpha) and p ~ Beta(a, b).

Data per customer: x repeat purchases, t_x the time of the last purchase and T the length of
observation, both measured from the first purchase.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .optimize import log_space_se, minimize
from .special import betaln, gammaln, hyp2f1

PARAM_NAMES = ("r", "alpha", "a", "b")


@dataclass(frozen=True)
class BGNBDParams:
    r: float
    alpha: float
    a: float
    b: float

    def as_dict(self) -> dict:
        return {k: float(getattr(self, k)) for k in PARAM_NAMES}

    @property
    def mean_rate(self) -> float:
        """Mean purchase rate per time unit while active, r / alpha."""
        return self.r / self.alpha

    @property
    def mean_dropout(self) -> float:
        """Mean probability of dropping out after a purchase, a / (a + b)."""
        return self.a / (self.a + self.b)


def _arr(*xs):
    return [np.asarray(v, dtype=float) for v in xs]


def log_likelihood(params: BGNBDParams, x, t_x, T) -> np.ndarray:
    """Per-customer log-likelihood.

    L = B(a, b+x)/B(a, b) * G(r+x) alpha^r / (G(r) (alpha+T)^(r+x))
        + [x > 0] B(a+1, b+x-1)/B(a, b) * G(r+x) alpha^r / (G(r) (alpha+t_x)^(r+x))
    """
    x, t_x, T = _arr(x, t_x, T)
    r, alpha, a, b = params.r, params.alpha, params.a, params.b
    common = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
    term1 = betaln(a, b + x) - betaln(a, b) - (r + x) * np.log(alpha + T)
    has = x > 0
    xb = np.where(has, x, 1.0)  # keeps b + x - 1 positive in the masked branch
    term2 = betaln(a + 1.0, b + xb - 1.0) - betaln(a, b) - (r + x) * np.log(alpha + t_x)
    term2 = np.where(has, term2, -np.inf)
    return common + np.logaddexp(term1, term2)


def _neg_ll(log_params, x, t_x, T, penalizer: float) -> float:
    p = BGNBDParams(*np.exp(log_params))
    ll = log_likelihood(p, x, t_x, T)
    return -ll.mean() + penalizer * float(np.sum(np.exp(log_params) ** 2))


@dataclass
class BGNBDFit:
    params: BGNBDParams
    log_likelihood: float
    n: int
    converged: bool
    iterations: int
    method: str
    se: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "model": "BG/NBD",
            "params": self.params.as_dict(),
            "se": self.se,
            "log_likelihood": self.log_likelihood,
            "n_customers": self.n,
            "converged": self.converged,
            "iterations": self.iterations,
            "optimizer": self.method,
        }


def fit(x, t_x, T, penalizer: float = 0.0, method: str = "nelder-mead", compute_se: bool = True) -> BGNBDFit:
    """Maximum-likelihood fit. Parameters are searched in log space."""
    x, t_x, T = _arr(x, t_x, T)
    if np.any(t_x > T + 1e-9) or np.any(x < 0):
        raise ValueError("need 0 <= x and t_x <= T")
    alpha0 = max(float(T.mean()) / (float(x.mean()) + 1.0), 0.1)
    x0 = np.log([1.0, alpha0, 1.0, 1.0])
    res = minimize(lambda lp: _neg_ll(lp, x, t_x, T, penalizer), x0, method=method)
    params = BGNBDParams(*np.exp(res.x))
    se = {}
    if compute_se:
        vals = log_space_se(lambda lp: _neg_ll(lp, x, t_x, T, 0.0) * len(x), res.x)
        se = {k: float(v) for k, v in zip(PARAM_NAMES, vals, strict=True)}
    ll_total = float(log_likelihood(params, x, t_x, T).sum())
    return BGNBDFit(params, ll_total, len(x), res.converged, res.iterations, res.method, se)


def p_alive(params: BGNBDParams, x, t_x, T) -> np.ndarray:
    """Probability the customer is still active at T.

    P = 1 / (1 + [x > 0] a/(b+x-1) * ((alpha+T)/(alpha+t_x))^(r+x)). Exactly 1 when x = 0.
    """
    x, t_x, T = _arr(x, t_x, T)
    r, alpha, a, b = params.r, params.alpha, params.a, params.b
    has = x > 0
    xb = np.where(has, x, 1.0)
    log_odds = np.log(a) - np.log(b + xb - 1.0) + (r + x) * (np.log(alpha + T) - np.log(alpha + t_x))
    out = np.exp(-np.logaddexp(0.0, log_odds))
    return np.where(has, out, 1.0)


def expected_purchases_new(params: BGNBDParams, t) -> np.ndarray:
    """Expected purchases in (0, t] for a newly acquired customer (unconditional E[X(t)]).

    E[X(t)] = (a+b-1)/(a-1) * [1 - (alpha/(alpha+t))^r * 2F1(r, b; a+b-1; t/(alpha+t))]
    """
    t = np.asarray(t, dtype=float)
    r, alpha, a, b = params.r, params.alpha, params.a, params.b
    z = t / (alpha + t)
    hyp = hyp2f1(r, b, a + b - 1.0, z)
    return (a + b - 1.0) / (a - 1.0) * (1.0 - (alpha / (alpha + t)) ** r * hyp)


def expected_purchases(params: BGNBDParams, t, x, t_x, T) -> np.ndarray:
    """Expected purchases in the next t time units, given a customer's history.

    E[Y(t) | x, t_x, T] = (a+b+x-1)/(a-1)
        * [1 - ((alpha+T)/(alpha+T+t))^(r+x) * 2F1(r+x, b+x; a+b+x-1; t/(alpha+T+t))]
        / (1 + [x > 0] a/(b+x-1) * ((alpha+T)/(alpha+t_x))^(r+x))
    """
    x, t_x, T = _arr(x, t_x, T)
    t = float(t)
    r, alpha, a, b = params.r, params.alpha, params.a, params.b
    z = t / (alpha + T + t)
    hyp = hyp2f1(r + x, b + x, a + b + x - 1.0, z)
    ratio = np.exp((r + x) * (np.log(alpha + T) - np.log(alpha + T + t)))
    numer = (a + b + x - 1.0) / (a - 1.0) * (1.0 - ratio * hyp)
    return numer * p_alive(params, x, t_x, T)
