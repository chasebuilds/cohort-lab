"""Run every analysis on one set of transactions and write the tables."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import bgnbd, churn, cohorts, gammagamma, rfm, survival, validate
from .data import Summary, Transactions, day_to_iso, summarize


@dataclass
class Settings:
    period: str = "month"
    unit_days: float = 7.0
    holdout_days: int = 182
    horizon_months: int = 12
    annual_discount: float = 0.10
    margin: float = 1.0
    inactivity_days: int = 120
    nrr_window_days: int = 365
    method: str = "nelder-mead"
    end_day: int | None = None
    max_p_alive: float = 0.35
    churn_limit: int = 50


@dataclass
class Analysis:
    settings: Settings
    tx: Transactions
    summary: Summary
    cohorts: cohorts.CohortTables | None = None
    nrr: dict = field(default_factory=dict)
    survival: dict = field(default_factory=dict)
    rfm: rfm.RFMTable | None = None
    bg: bgnbd.BGNBDFit | None = None
    gg: gammagamma.GammaGammaFit | None = None
    predictions: dict = field(default_factory=dict)
    validation: dict = field(default_factory=dict)
    crosscheck: dict = field(default_factory=dict)
    churn: list = field(default_factory=list)


def fit_models(summary: Summary, method: str = "nelder-mead"):
    bg = bgnbd.fit(summary.x, summary.t_x, summary.T, method=method)
    try:
        gg = gammagamma.fit(summary.x, summary.m, method=method)
    except ValueError:
        gg = None
    return bg, gg


def predict(summary: Summary, bg: bgnbd.BGNBDFit, gg: gammagamma.GammaGammaFit | None, s: Settings) -> dict:
    t = s.horizon_months * 30.4375 / s.unit_days
    out = {
        "p_alive": bgnbd.p_alive(bg.params, summary.x, summary.t_x, summary.T),
        "expected_purchases": bgnbd.expected_purchases(bg.params, t, summary.x, summary.t_x, summary.T),
    }
    if gg is not None and gg.params.q > 1:
        out["expected_spend"] = gammagamma.expected_spend(gg.params, summary.x, summary.m)
        out["clv"] = gammagamma.clv(
            bg.params, gg.params, summary.x, summary.t_x, summary.T, summary.m,
            horizon_months=s.horizon_months, annual_discount=s.annual_discount, unit_days=s.unit_days, margin=s.margin,
        )
    return out


def analyze(tx: Transactions, settings: Settings | None = None, steps: tuple = ("all",), run_crosscheck: bool = True) -> Analysis:
    s = settings or Settings()
    end = tx.end_day if s.end_day is None else s.end_day
    summary = summarize(tx, end, s.unit_days)
    a = Analysis(s, tx, summary)
    want = set(steps)
    every = "all" in want
    if every or "cohorts" in want:
        a.cohorts = cohorts.cohort_tables(tx, s.period, end)
        a.nrr = cohorts.net_revenue_retention(tx, end, s.nrr_window_days)
        a.survival = survival.survival_by_group(tx, end, s.inactivity_days)
    if every or "rfm" in want:
        a.rfm = rfm.rfm_table(summary)
    if every or want & {"fit", "predict", "validate"}:
        a.bg, a.gg = fit_models(summary, s.method)
        a.predictions = predict(summary, a.bg, a.gg, s)
        if run_crosscheck:
            a.crosscheck = validate.crosscheck(
                summary.x, summary.t_x, summary.T, summary.m, a.bg.params, a.gg.params if a.gg else None
            )
        a.churn = churn.churn_risk(
            summary, a.predictions["p_alive"], a.predictions.get("clv"), s.max_p_alive, limit=s.churn_limit
        )
    if every or "validate" in want:
        a.validation = validate.validate(tx, s.holdout_days, end, s.unit_days, s.method)
    return a


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, float | np.floating):
        v = float(o)
        return v if np.isfinite(v) else None
    return o


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(_jsonable(obj), indent=2), encoding="utf-8")


def prediction_rows(a: Analysis) -> list[dict]:
    s, p = a.summary, a.predictions
    rows = []
    for i in range(len(s.ids)):
        row = {
            "customer_id": str(s.ids[i]),
            "first_purchase": day_to_iso(int(s.first_day[i])),
            "last_purchase": day_to_iso(int(s.last_day[i])),
            "frequency": int(s.x[i]),
            "recency": round(float(s.t_x[i]), 4),
            "T": round(float(s.T[i]), 4),
            "monetary": round(float(s.m[i]), 2),
            "revenue": round(float(s.revenue[i]), 2),
            "p_alive": round(float(p["p_alive"][i]), 6),
            "expected_purchases": round(float(p["expected_purchases"][i]), 6),
        }
        if "clv" in p:
            row["expected_spend"] = round(float(p["expected_spend"][i]), 2)
            row["clv"] = round(float(p["clv"][i]), 2)
        rows.append(row)
    return rows


def write_outputs(a: Analysis, out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []

    def put(name, rows=None, obj=None):
        p = out / name
        if rows is not None:
            _write_csv(p, rows)
        else:
            write_json(p, obj)
        written.append(p)

    put("cleaning.json", obj=a.tx.report.as_dict())
    if a.cohorts is not None:
        put("cohorts.csv", rows=a.cohorts.as_rows())
        put("nrr.json", obj=a.nrr)
        rows = []
        for g, km in a.survival.items():
            rows += km.as_rows(g)
        put("survival.csv", rows=rows)
    if a.rfm is not None:
        put("rfm.csv", rows=a.rfm.as_rows())
        put("rfm_segments.csv", rows=a.rfm.segment_summary())
    if a.bg is not None:
        params = {
            "unit_days": a.settings.unit_days,
            "end_day": day_to_iso(a.summary.end_day - 1),
            "bgnbd": a.bg.as_dict(),
            "gamma_gamma": a.gg.as_dict() if a.gg else None,
            "crosscheck": a.crosscheck,
        }
        put("params.json", obj=params)
        put("predictions.csv", rows=prediction_rows(a))
        put("churn_risk.csv", rows=a.churn)
    if a.validation:
        put("validation.json", obj=a.validation)
        put("calibration_by_frequency.csv", rows=a.validation["by_frequency"])
    return written
