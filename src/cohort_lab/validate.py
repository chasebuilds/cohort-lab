"""Calibration/holdout validation and optional cross-checks against other libraries."""

from __future__ import annotations

import numpy as np

from . import bgnbd, gammagamma
from .data import Transactions, day_to_iso, summarize

BUCKETS = ["0", "1", "2", "3", "4", "5", "6", "7+"]


def _bucket(x: np.ndarray) -> np.ndarray:
    return np.minimum(x, 7).astype(int)


def holdout_actuals(tx: Transactions, codes: np.ndarray, cutoff_day: int, end_day: int):
    """Purchase count and revenue per calibration customer in [cutoff_day, end_day)."""
    win = (tx.day >= cutoff_day) & (tx.day < end_day)
    n = tx.n_customers
    cnt = np.bincount(tx.cust[win], minlength=n)[codes]
    rev = np.bincount(tx.cust[win], weights=tx.amount[win], minlength=n)[codes]
    return cnt.astype(float), rev


def _errors(pred: np.ndarray, actual: np.ndarray) -> dict:
    tot_p, tot_a = float(pred.sum()), float(actual.sum())
    return {
        "total_predicted": tot_p,
        "total_actual": tot_a,
        "aggregate_pct_error": (tot_p - tot_a) / tot_a * 100 if tot_a else None,
        "mae_per_customer": float(np.mean(np.abs(pred - actual))),
        "rmse_per_customer": float(np.sqrt(np.mean((pred - actual) ** 2))),
    }


def validate(
    tx: Transactions,
    holdout_days: int = 182,
    end_day: int | None = None,
    unit_days: float = 7.0,
    method: str = "nelder-mead",
) -> dict:
    """Fit on data before end - holdout, predict the holdout, compare with what happened.

    The naive baseline assumes each customer keeps repeating at their historical rate:
    expected purchases = x / T * t, and spends their historical mean order value.
    """
    end_day = tx.end_day if end_day is None else int(end_day)
    cutoff = end_day - holdout_days
    cal = summarize(tx, cutoff, unit_days)
    actual, actual_rev = holdout_actuals(tx, cal.codes, cutoff, end_day)
    bg = bgnbd.fit(cal.x, cal.t_x, cal.T, method=method, compute_se=False)
    t = holdout_days / unit_days
    pred = bgnbd.expected_purchases(bg.params, t, cal.x, cal.t_x, cal.T)
    naive = cal.x / cal.T * t
    out = {
        "calibration_end": day_to_iso(cutoff - 1),
        "holdout": [day_to_iso(cutoff), day_to_iso(end_day - 1)],
        "holdout_days": holdout_days,
        "n_customers": len(cal.x),
        "calibration_params": bg.params.as_dict(),
        "purchases": {"model": _errors(pred, actual), "naive": _errors(naive, actual)},
    }
    b = _bucket(cal.x)
    rows = []
    for k, name in enumerate(BUCKETS):
        mask = b == k
        if not mask.any():
            continue
        rows.append(
            {
                "bucket": name,
                "customers": int(mask.sum()),
                "actual": float(actual[mask].mean()),
                "model": float(pred[mask].mean()),
                "naive": float(naive[mask].mean()),
            }
        )
    out["by_frequency"] = rows
    out["bucket_mae"] = {
        "model": float(np.mean([abs(r["model"] - r["actual"]) for r in rows])),
        "naive": float(np.mean([abs(r["naive"] - r["actual"]) for r in rows])),
    }
    try:
        gg = gammagamma.fit(cal.x, cal.m, method=method, compute_se=False)
        spend = gammagamma.expected_spend(gg.params, cal.x, cal.m)
        naive_spend = cal.revenue / cal.n_tx
        out["revenue"] = {"model": _errors(pred * spend, actual_rev), "naive": _errors(naive * naive_spend, actual_rev)}
        out["calibration_gg_params"] = gg.params.as_dict()
        out["independence_check"] = gg.independence
    except ValueError as exc:
        out["revenue"] = {"error": str(exc)}
    return out


def crosscheck(x, t_x, T, m, ours_bg: bgnbd.BGNBDParams, ours_gg: gammagamma.GammaGammaParams | None) -> dict:
    """Refit with `lifetimes` and `pymc-marketing` when installed. Never required."""
    out = {}
    try:
        import lifetimes  # type: ignore
        import pandas as pd  # type: ignore

        bgf = lifetimes.BetaGeoFitter(penalizer_coef=0.0)
        bgf.fit(pd.Series(x), pd.Series(t_x), pd.Series(T))
        theirs = {k: float(bgf.params_[k]) for k in ("r", "alpha", "a", "b")}
        res = {"status": "run", "bgnbd": _compare(ours_bg.as_dict(), theirs)}
        if ours_gg is not None:
            keep = np.asarray(x) > 0
            ggf = lifetimes.GammaGammaFitter(penalizer_coef=0.0)
            ggf.fit(pd.Series(np.asarray(x)[keep]), pd.Series(np.asarray(m)[keep]))
            th = {"p": float(ggf.params_["p"]), "q": float(ggf.params_["q"]), "gamma": float(ggf.params_["v"])}
            res["gamma_gamma"] = _compare(ours_gg.as_dict(), th)
        out["lifetimes"] = res
    except ImportError:
        out["lifetimes"] = {"status": "not run: library not installed"}
    except Exception as exc:  # pragma: no cover - third-party behaviour
        out["lifetimes"] = {"status": f"failed: {type(exc).__name__}: {exc}"}
    try:
        import pandas as pd  # type: ignore
        from pymc_marketing.clv import BetaGeoModel  # type: ignore

        df = pd.DataFrame({"customer_id": np.arange(len(x)), "frequency": x, "recency": t_x, "T": T})
        model = BetaGeoModel(data=df)
        model.fit(method="map")
        post = model.fit_summary()
        theirs = {k: float(post["mean"][k]) if "mean" in post else float(post[k]) for k in ("r", "alpha", "a", "b")}
        out["pymc_marketing"] = {"status": "run", "bgnbd": _compare(ours_bg.as_dict(), theirs)}
    except ImportError:
        out["pymc_marketing"] = {"status": "not run: library not installed"}
    except Exception as exc:  # pragma: no cover - third-party behaviour
        out["pymc_marketing"] = {"status": f"failed: {type(exc).__name__}: {exc}"}
    return out


def _compare(ours: dict, theirs: dict) -> dict:
    return {k: {"ours": ours[k], "theirs": theirs[k], "rel_diff": abs(ours[k] - theirs[k]) / abs(theirs[k])} for k in theirs}
