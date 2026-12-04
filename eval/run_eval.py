"""Evaluation on synthetic data: parameter recovery, holdout accuracy vs a naive baseline,
and what happens when the model's assumptions are broken.

Run from the repo root:  python eval/run_eval.py
Writes eval/results.md, eval/results.json and refreshes the results block in README.md.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cohort_lab import bgnbd, gammagamma, simulate, validate  # noqa: E402
from cohort_lab.data import summarize  # noqa: E402

N_CUSTOMERS = 4000
RUNS = {"standard": [101, 102, 103, 104, 105], "seasonal": [201, 202, 203], "correlated": [301, 302, 303]}
HOLDOUT_DAYS = 182
PARAMS = ("r", "alpha", "a", "b", "p", "q", "gamma")


def one_run(mode: str, seed: int) -> dict:
    sim = simulate.simulate(N_CUSTOMERS, seed=seed, mode=mode)
    tx = sim.transactions()
    s = summarize(tx, sim.end_day)
    bg = bgnbd.fit(s.x, s.t_x, s.T, compute_se=False)
    gg = gammagamma.fit(s.x, s.m, compute_se=False)
    t = sim.truth
    est = {**bg.params.as_dict(), **gg.params.as_dict()}
    rel = {k: (est[k] - getattr(t, k)) / getattr(t, k) for k in PARAMS}
    true_mean_spend = t.p * t.gamma / (t.q - 1)
    rel["mean_spend"] = (gg.params.population_mean_spend - true_mean_spend) / true_mean_spend
    rel["mean_rate"] = (bg.params.mean_rate - t.r / t.alpha) / (t.r / t.alpha)

    # P(alive) against the simulator's hidden truth, for customers with at least one repeat
    alive_truth = dict(zip(sim.customers["ids"], sim.customers["alive_at_end"], strict=True))
    pa = bgnbd.p_alive(bg.params, s.x, s.t_x, s.T)
    rep = s.x > 0
    truth_alive = np.array([alive_truth[i] for i in s.ids])[rep]
    brier = float(np.mean((pa[rep] - truth_alive) ** 2))
    base_rate = float(truth_alive.mean())

    v = validate.validate(tx, HOLDOUT_DAYS, sim.end_day)
    return {
        "mode": mode,
        "seed": seed,
        "customers": len(s.x),
        "estimates": est,
        "rel_error": rel,
        "p_alive": {"brier": brier, "brier_constant": base_rate * (1 - base_rate), "mean_pred": float(pa[rep].mean()), "share_alive": base_rate},
        "independence": gg.independence,
        "holdout": {
            "purchases_model_pct": v["purchases"]["model"]["aggregate_pct_error"],
            "purchases_naive_pct": v["purchases"]["naive"]["aggregate_pct_error"],
            "bucket_mae_model": v["bucket_mae"]["model"],
            "bucket_mae_naive": v["bucket_mae"]["naive"],
            "mae_model": v["purchases"]["model"]["mae_per_customer"],
            "mae_naive": v["purchases"]["naive"]["mae_per_customer"],
            "revenue_model_pct": v["revenue"]["model"]["aggregate_pct_error"],
            "revenue_naive_pct": v["revenue"]["naive"]["aggregate_pct_error"],
            "by_frequency": v["by_frequency"],
        },
    }


def mean(rows, f):
    return float(np.mean([f(r) for r in rows]))


def mabs(rows, f):
    return float(np.mean([abs(f(r)) for r in rows]))


def hmean(rows, key):
    return mean(rows, lambda r: r["holdout"][key])


def hmabs(rows, key):
    return mabs(rows, lambda r: r["holdout"][key])


def render(results: list, seconds: float) -> tuple[str, str]:
    by_mode = {m: [r for r in results if r["mode"] == m] for m in RUNS}
    out = []
    out.append("| Mode | Runs | r | alpha | a | b | p | q | gamma | mean spend | mean rate |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for m, rows in by_mode.items():
        cells = [f"{mabs(rows, lambda r, k=k: r['rel_error'][k]) * 100:.1f}%" for k in (*PARAMS, "mean_spend", "mean_rate")]
        out.append(f"| {m} | {len(rows)} | " + " | ".join(cells) + " |")
    recovery = "\n".join(out)

    out = []
    out.append("| Mode | Purchases: model error | Purchases: naive error | Bucket MAE model / naive | Per-customer MAE model / naive | Revenue: model error | Revenue: naive error |")
    out.append("|---|---|---|---|---|---|---|")
    for m, rows in by_mode.items():
        out.append(
            f"| {m} | {hmean(rows, 'purchases_model_pct'):+.1f}% (mean abs {hmabs(rows, 'purchases_model_pct'):.1f}%) "
            f"| {hmean(rows, 'purchases_naive_pct'):+.1f}% "
            f"| {hmean(rows, 'bucket_mae_model'):.3f} / {hmean(rows, 'bucket_mae_naive'):.3f} "
            f"| {hmean(rows, 'mae_model'):.3f} / {hmean(rows, 'mae_naive'):.3f} "
            f"| {hmean(rows, 'revenue_model_pct'):+.1f}% "
            f"| {hmean(rows, 'revenue_naive_pct'):+.1f}% |"
        )
    holdout = "\n".join(out)

    out = []
    out.append("| Mode | Spend vs frequency (Pearson / Spearman) | Verdict | P(alive) Brier | Brier of a constant guess | Mean P(alive) vs true share alive |")
    out.append("|---|---|---|---|---|---|")
    for m, rows in by_mode.items():
        verdicts = sorted({r["independence"]["verdict"].split(":")[0] for r in rows})
        out.append(
            f"| {m} | {mean(rows, lambda r: r['independence']['pearson']):+.3f} / {mean(rows, lambda r: r['independence']['spearman']):+.3f} "
            f"| {', '.join(verdicts)} | {mean(rows, lambda r: r['p_alive']['brier']):.3f} | {mean(rows, lambda r: r['p_alive']['brier_constant']):.3f} "
            f"| {mean(rows, lambda r: r['p_alive']['mean_pred']):.3f} vs {mean(rows, lambda r: r['p_alive']['share_alive']):.3f} |"
        )
    assumptions = "\n".join(out)

    std = by_mode["standard"][0]
    out = ["| Repeat purchases before holdout | Customers | Actual | BG/NBD | Naive |", "|---|---|---|---|---|"]
    for row in std["holdout"]["by_frequency"]:
        out.append(f"| {row['bucket']} | {row['customers']} | {row['actual']:.3f} | {row['model']:.3f} | {row['naive']:.3f} |")
    buckets = "\n".join(out)

    t = simulate.TrueParams()
    readme_block = f"""Synthetic data, {N_CUSTOMERS:,} customers per run, 104 weeks, holdout = last {HOLDOUT_DAYS} days. True parameters: r={t.r}, alpha={t.alpha}, a={t.a}, b={t.b}, p={t.p}, q={t.q}, gamma={t.gamma}.

**Parameter recovery** (mean absolute relative error across runs):

{recovery}

**Holdout: predicted vs actual repeat purchases and revenue** (aggregate error, mean across runs; naive = each customer repeats at their historical rate):

{holdout}

**Assumption checks:**

{assumptions}"""

    md = f"""# Evaluation results

Generated by `python eval/run_eval.py` in {seconds:.0f} s. Everything here is synthetic: the same author wrote the
simulator and the models, so this measures whether the code does what the math says, not whether BG/NBD fits a
real business. A real-data test is still missing.

Setup: {N_CUSTOMERS:,} customers per run, acquired over the first 96 of 104 weeks. Runs: standard seeds {RUNS['standard']},
seasonal seeds {RUNS['seasonal']}, correlated seeds {RUNS['correlated']}. The model is fit on all data for parameter
recovery, and separately on data before the last {HOLDOUT_DAYS} days for the holdout test.

- **standard**: data drawn exactly from BG/NBD + Gamma-Gamma.
- **seasonal**: purchase rates swing by +/-60% over the year (peak late November). BG/NBD assumes a constant rate.
- **correlated**: average spend rises with purchase rate (spend proportional to rate^0.7). Breaks Gamma-Gamma's independence assumption.

## Parameter recovery

Mean absolute relative error of each estimate against the true value. In the seasonal mode the "true" BG/NBD
rate parameters describe the rate before the seasonal multiplier, so some gap is expected. In the correlated mode the
spend parameters no longer describe the data-generating process at all; their errors are shown for completeness.

{recovery}

## Holdout accuracy

{holdout}

Frequency-bucket detail for the first standard run (seed {std['seed']}), the standard BG/NBD validation view:

{buckets}

## Assumption checks

The Brier score compares P(alive) with the simulator's hidden "still active" flag for customers with at least one
repeat purchase (lower is better). The constant guess always predicts the true share alive.

{assumptions}

## Reading the results

- On data that follows the model, every parameter comes back within about 11% on average (r and alpha within about
  5%, the implied mean spend within about 2%). The spend scale gamma is the loosest because it trades off against q;
  their ratio, which sets mean spend, is well pinned down.
- The naive baseline overshoots holdout purchases badly because it never lets anyone leave. BG/NBD lands close in
  aggregate and per frequency bucket.
- Seasonality is the interesting failure. The calibration period ends right after the seasonal trough (late spring,
  rate multiplier near 0.5) and the holdout covers the late-year peak (about 1.2 on average). Customers who went quiet
  in the trough look lapsed to a constant-rate model, so BG/NBD under-predicts holdout purchases by about 40%. The
  naive baseline lands close in aggregate only because two errors cancel (it ignores dropout, which overshoots, and the
  season, which it averages away); its per-customer error is still worse. With seasonal data, pick the holdout so it
  covers a full year, or add seasonality to the model.
- Correlated spend: the independence check flags it in every run. Purchase forecasts are unaffected (BG/NBD never
  looks at spend), but the spend parameters land far from the truth and the revenue forecast drifts upward. The
  mechanism: Gamma-Gamma pulls light buyers' low spend toward a population mean that heavy, high-spending buyers
  have inflated, and light buyers are the majority.
- Cross-checks against `lifetimes` and `pymc-marketing` were not run: neither library is installed in the
  environment used to produce these numbers.
"""
    return md, readme_block


def main() -> int:
    t0 = time.time()
    results = []
    for mode, seeds in RUNS.items():
        for seed in seeds:
            r = one_run(mode, seed)
            results.append(r)
            print(f"{mode:<11} seed {seed}: purchases model {r['holdout']['purchases_model_pct']:+.1f}% naive {r['holdout']['purchases_naive_pct']:+.1f}%")
    seconds = time.time() - t0
    md, block = render(results, seconds)
    here = Path(__file__).resolve().parent
    (here / "results.md").write_text(md, encoding="utf-8")
    (here / "results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    readme = ROOT / "README.md"
    if readme.exists():
        text = readme.read_text(encoding="utf-8")
        a, b = "<!-- EVAL:START -->", "<!-- EVAL:END -->"
        if a in text and b in text:
            pre, rest = text.split(a, 1)
            _, post = rest.split(b, 1)
            readme.write_text(f"{pre}{a}\n{block}\n{b}{post}", encoding="utf-8")
    print(f"done in {seconds:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
