"""A small Nelder-Mead minimizer, plus an optional scipy path.

The models are fit in log-parameter space, so every search is unconstrained.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass
class OptimizeResult:
    x: np.ndarray
    fun: float
    iterations: int
    evaluations: int
    converged: bool
    method: str


def _safe(f: Callable[[np.ndarray], float]) -> Callable[[np.ndarray], float]:
    def g(x: np.ndarray) -> float:
        v = float(f(x))
        return v if np.isfinite(v) else np.inf

    return g


def nelder_mead(
    f: Callable[[np.ndarray], float],
    x0,
    step: float = 0.5,
    xatol: float = 1e-7,
    fatol: float = 1e-10,
    max_iter: int = 4000,
) -> OptimizeResult:
    """Standard Nelder-Mead (reflection 1, expansion 2, contraction 0.5, shrink 0.5)."""
    f = _safe(f)
    x0 = np.asarray(x0, dtype=float)
    n = x0.size
    simplex = np.vstack([x0] + [x0 + step * np.eye(n)[i] for i in range(n)])
    fs = np.array([f(p) for p in simplex])
    evals = n + 1
    converged = False
    it = 0
    while it < max_iter:
        it += 1
        order = np.argsort(fs, kind="stable")
        simplex, fs = simplex[order], fs[order]
        if (
            np.max(np.abs(simplex[1:] - simplex[0])) <= xatol
            and np.max(np.abs(fs[1:] - fs[0])) <= fatol
        ):
            converged = True
            break
        centroid = simplex[:-1].mean(axis=0)
        worst = simplex[-1]
        xr = centroid + (centroid - worst)
        fr = f(xr)
        evals += 1
        if fs[0] <= fr < fs[-2]:
            simplex[-1], fs[-1] = xr, fr
            continue
        if fr < fs[0]:
            xe = centroid + 2.0 * (centroid - worst)
            fe = f(xe)
            evals += 1
            if fe < fr:
                simplex[-1], fs[-1] = xe, fe
            else:
                simplex[-1], fs[-1] = xr, fr
            continue
        if fr < fs[-1]:
            xc = centroid + 0.5 * (xr - centroid)
        else:
            xc = centroid + 0.5 * (worst - centroid)
        fc = f(xc)
        evals += 1
        if fc < min(fr, fs[-1]):
            simplex[-1], fs[-1] = xc, fc
            continue
        simplex[1:] = simplex[0] + 0.5 * (simplex[1:] - simplex[0])
        fs[1:] = [f(p) for p in simplex[1:]]
        evals += n
    best = int(np.argmin(fs))
    return OptimizeResult(simplex[best].copy(), float(fs[best]), it, evals, converged, "nelder-mead")


def minimize(
    f: Callable[[np.ndarray], float],
    x0,
    method: str = "nelder-mead",
    restarts: int = 4,
) -> OptimizeResult:
    """Minimize f. Nelder-Mead is restarted from its best point until it stops improving.

    method="scipy" uses scipy.optimize (L-BFGS-B) if scipy is installed.
    """
    if method == "scipy":
        try:
            from scipy.optimize import minimize as sp_minimize
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError("scipy is not installed; use method='nelder-mead'") from exc
        res = sp_minimize(_safe(f), np.asarray(x0, float), method="L-BFGS-B")
        return OptimizeResult(res.x, float(res.fun), int(res.nit), int(res.nfev), bool(res.success), "scipy-lbfgsb")
    if method != "nelder-mead":
        raise ValueError(f"unknown method {method!r}")
    res = nelder_mead(f, x0)
    total_it, total_ev = res.iterations, res.evaluations
    for _ in range(restarts):
        nxt = nelder_mead(f, res.x, step=0.1)
        total_it += nxt.iterations
        total_ev += nxt.evaluations
        improved = res.fun - nxt.fun
        if nxt.fun < res.fun:
            res = nxt
        if improved <= 1e-9:
            break
    return OptimizeResult(res.x, res.fun, total_it, total_ev, res.converged, "nelder-mead")


def numerical_hessian(f: Callable[[np.ndarray], float], x, h: float = 1e-4) -> np.ndarray:
    """Central-difference Hessian."""
    x = np.asarray(x, dtype=float)
    n = x.size
    hess = np.empty((n, n))
    e = np.eye(n) * h
    f0 = f(x)
    for i in range(n):
        for j in range(i, n):
            if i == j:
                v = (f(x + e[i]) - 2 * f0 + f(x - e[i])) / h**2
            else:
                v = (f(x + e[i] + e[j]) - f(x + e[i] - e[j]) - f(x - e[i] + e[j]) + f(x - e[i] - e[j])) / (4 * h**2)
            hess[i, j] = hess[j, i] = v
    return hess


def log_space_se(neg_ll_total: Callable[[np.ndarray], float], log_x) -> np.ndarray:
    """Standard errors of exp(log_x) from the observed information (delta method).

    neg_ll_total is the total negative log-likelihood as a function of log-parameters.
    Returns NaN where the Hessian is not positive definite.
    """
    log_x = np.asarray(log_x, dtype=float)
    hess = numerical_hessian(neg_ll_total, log_x)
    try:
        cov = np.linalg.inv(hess)
    except np.linalg.LinAlgError:
        return np.full(log_x.size, np.nan)
    d = np.diag(cov)
    if np.any(d <= 0) or not np.all(np.isfinite(d)):
        return np.full(log_x.size, np.nan)
    return np.exp(log_x) * np.sqrt(d)
