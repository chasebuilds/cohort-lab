"""Command line: cohort-lab {generate,cohorts,rfm,fit,predict,validate,report}."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, bgnbd, gammagamma, pipeline
from .data import load_orders, parse_date, summarize
from .simulate import MODES, simulate


def _mapping(items: list[str] | None) -> dict:
    out = {}
    for item in items or []:
        for part in item.split(","):
            if not part.strip():
                continue
            if "=" not in part:
                raise SystemExit(f"--map expects field=column, got {part!r}")
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _settings(ns) -> pipeline.Settings:
    s = pipeline.Settings()
    for name in ("period", "unit_days", "holdout_days", "horizon_months", "annual_discount", "margin", "inactivity_days", "nrr_window_days", "method", "max_p_alive"):
        if getattr(ns, name, None) is not None:
            setattr(s, name, getattr(ns, name))
    if getattr(ns, "end", None):
        s.end_day = parse_date(ns.end) + 1
    return s


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("orders", help="orders CSV (customer_id, order_date, amount, optional channel)")
    p.add_argument("--map", action="append", metavar="FIELD=COLUMN", help="column mapping override, e.g. customer_id=cust,amount=total")
    p.add_argument("--date-format", help="strptime format if dates are not ISO, e.g. %%d/%%m/%%Y")
    p.add_argument("--end", help="last date to include (YYYY-MM-DD); default: last date in the file")
    p.add_argument("--out", default="out", help="output folder (default: out)")
    p.add_argument("--unit-days", type=float, dest="unit_days", help="model time unit in days (default 7)")
    p.add_argument("--method", choices=["nelder-mead", "scipy"], help="optimizer (default nelder-mead; scipy needs the optional extra)")


def _load(ns):
    return load_orders(ns.orders, _mapping(ns.map), ns.date_format)


def _print(obj) -> None:
    print(json.dumps(pipeline._jsonable(obj), indent=2))


def cmd_generate(ns) -> int:
    sim = simulate(ns.customers, ns.seed, ns.mode, refund_rate=ns.refund_rate, dup_rate=ns.dup_rate, obs_weeks=ns.weeks)
    path = sim.write_csv(ns.out)
    truth = Path(path).with_suffix(".truth.json")
    truth.write_text(json.dumps(sim.truth_dict(), indent=2), encoding="utf-8")
    print(f"wrote {len(sim.rows)} rows for {ns.customers} customers to {path} (true parameters in {truth.name})")
    return 0


def cmd_cohorts(ns) -> int:
    a = pipeline.analyze(_load(ns), _settings(ns), steps=("cohorts",))
    files = pipeline.write_outputs(a, ns.out)
    _print({"nrr": a.nrr, "cohorts": len(a.cohorts.labels), "files": [f.name for f in files]})
    return 0


def cmd_rfm(ns) -> int:
    a = pipeline.analyze(_load(ns), _settings(ns), steps=("rfm",))
    files = pipeline.write_outputs(a, ns.out)
    _print({"segments": a.rfm.segment_summary(), "files": [f.name for f in files]})
    return 0


def cmd_fit(ns) -> int:
    s = _settings(ns)
    tx = _load(ns)
    summ = summarize(tx, s.end_day, s.unit_days)
    bg = bgnbd.fit(summ.x, summ.t_x, summ.T, method=s.method)
    try:
        gg = gammagamma.fit(summ.x, summ.m, method=s.method).as_dict()
    except ValueError as exc:
        gg = {"error": str(exc)}
    out = Path(ns.out)
    out.mkdir(parents=True, exist_ok=True)
    params = {"unit_days": s.unit_days, "bgnbd": bg.as_dict(), "gamma_gamma": gg}
    pipeline.write_json(out / "params.json", params)
    _print(params)
    return 0


def cmd_predict(ns) -> int:
    s = _settings(ns)
    a = pipeline.analyze(_load(ns), s, steps=("predict",), run_crosscheck=False)
    files = pipeline.write_outputs(a, ns.out)
    p = a.predictions
    _print({
        "customers": len(a.summary.ids),
        "horizon_months": s.horizon_months,
        "expected_purchases_total": float(p["expected_purchases"].sum()),
        "clv_total": float(p["clv"].sum()) if "clv" in p else None,
        "churn_risk_customers": len(a.churn),
        "files": [f.name for f in files],
    })
    return 0


def cmd_validate(ns) -> int:
    a = pipeline.analyze(_load(ns), _settings(ns), steps=("validate",), run_crosscheck=False)
    pipeline.write_outputs(a, ns.out)
    v = a.validation
    _print({k: v[k] for k in ("calibration_end", "holdout", "n_customers", "purchases", "bucket_mae", "by_frequency")})
    return 0


def cmd_report(ns) -> int:
    from .report import write_report

    a = pipeline.analyze(_load(ns), _settings(ns))
    pipeline.write_outputs(a, ns.out)
    truth = None
    if ns.truth:
        truth = json.loads(Path(ns.truth).read_text(encoding="utf-8"))
    path = write_report(a, Path(ns.out) / "report.html", title=ns.title, source=Path(ns.orders).name, truth=truth)
    print(f"wrote {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cohort-lab", description="Retention, survival, RFM and BG/NBD + Gamma-Gamma CLV from an orders CSV.")
    p.add_argument("--version", action="version", version=f"cohort-lab {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="write a synthetic orders CSV from a known BG/NBD + Gamma-Gamma process")
    g.add_argument("--customers", type=int, default=2000)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--mode", choices=MODES, default="standard")
    g.add_argument("--weeks", type=int, default=104, help="length of the simulated window in weeks")
    g.add_argument("--refund-rate", type=float, default=0.02, dest="refund_rate")
    g.add_argument("--dup-rate", type=float, default=0.01, dest="dup_rate")
    g.add_argument("--out", default="orders.csv")
    g.set_defaults(func=cmd_generate)

    c = sub.add_parser("cohorts", help="cohort retention matrices, NRR and survival curves")
    _common(c)
    c.add_argument("--period", choices=["month", "week"])
    c.add_argument("--inactivity-days", type=int, dest="inactivity_days")
    c.add_argument("--nrr-window-days", type=int, dest="nrr_window_days")
    c.set_defaults(func=cmd_cohorts)

    r = sub.add_parser("rfm", help="RFM quintile scores and segments")
    _common(r)
    r.set_defaults(func=cmd_rfm)

    f = sub.add_parser("fit", help="fit BG/NBD and Gamma-Gamma, write params.json")
    _common(f)
    f.set_defaults(func=cmd_fit)

    pr = sub.add_parser("predict", help="per-customer P(alive), expected purchases, CLV and churn-risk list")
    _common(pr)
    pr.add_argument("--horizon-months", type=int, dest="horizon_months")
    pr.add_argument("--annual-discount", type=float, dest="annual_discount")
    pr.add_argument("--margin", type=float)
    pr.add_argument("--max-p-alive", type=float, dest="max_p_alive")
    pr.set_defaults(func=cmd_predict)

    v = sub.add_parser("validate", help="calibration/holdout check against a naive baseline")
    _common(v)
    v.add_argument("--holdout-days", type=int, dest="holdout_days")
    v.set_defaults(func=cmd_validate)

    rp = sub.add_parser("report", help="run everything and write report.html plus all tables")
    _common(rp)
    rp.add_argument("--period", choices=["month", "week"])
    rp.add_argument("--holdout-days", type=int, dest="holdout_days")
    rp.add_argument("--horizon-months", type=int, dest="horizon_months")
    rp.add_argument("--annual-discount", type=float, dest="annual_discount")
    rp.add_argument("--margin", type=float)
    rp.add_argument("--inactivity-days", type=int, dest="inactivity_days")
    rp.add_argument("--max-p-alive", type=float, dest="max_p_alive")
    rp.add_argument("--truth", help="truth JSON from `generate`, adds a true-value column")
    rp.add_argument("--title", default="Customer retention report")
    rp.set_defaults(func=cmd_report)
    return p


def main(argv: list[str] | None = None) -> int:
    ns = build_parser().parse_args(argv)
    try:
        return ns.func(ns)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
