import json

import numpy as np

from cohort_lab import pipeline, simulate
from cohort_lab.cli import main
from cohort_lab.report import build_report


def test_validation_model_beats_naive(sim_standard):
    a = pipeline.analyze(sim_standard.transactions(), steps=("validate",), run_crosscheck=False)
    v = a.validation
    assert abs(v["purchases"]["model"]["aggregate_pct_error"]) < 10
    assert abs(v["purchases"]["model"]["aggregate_pct_error"]) < abs(v["purchases"]["naive"]["aggregate_pct_error"])
    assert v["bucket_mae"]["model"] < v["bucket_mae"]["naive"]
    assert [r["bucket"] for r in v["by_frequency"]][:3] == ["0", "1", "2"]


def test_churn_list_rules(sim_small):
    a = pipeline.analyze(sim_small.transactions(), run_crosscheck=False)
    rev_cut = np.quantile(a.summary.revenue, 0.8)
    for row in a.churn:
        assert row["p_alive"] < a.settings.max_p_alive
        assert row["revenue"] >= rev_cut - 0.01
        assert row["purchases"] >= 2 and "purchases" in row["why"]
    risks = [r["value_at_risk"] for r in a.churn]
    assert risks == sorted(risks, reverse=True)


def test_determinism(tmp_path):
    a1, a2 = simulate.simulate(800, seed=9, refund_rate=0.02), simulate.simulate(800, seed=9, refund_rate=0.02)
    assert a1.rows == a2.rows
    assert simulate.simulate(800, seed=10).rows != a1.rows
    r1 = pipeline.analyze(a1.transactions(), run_crosscheck=False)
    r2 = pipeline.analyze(a2.transactions(), run_crosscheck=False)
    assert r1.bg.params == r2.bg.params and r1.gg.params == r2.gg.params
    assert build_report(r1) == build_report(r2)


def test_cli_generate_and_report(tmp_path):
    orders = tmp_path / "orders.csv"
    assert main(["generate", "--customers", "900", "--seed", "4", "--out", str(orders)]) == 0
    truth = json.loads(orders.with_suffix(".truth.json").read_text(encoding="utf-8"))
    assert truth["params"]["r"] == 0.75
    out = tmp_path / "out"
    assert main(["report", str(orders), "--out", str(out), "--truth", str(orders.with_suffix(".truth.json"))]) == 0
    for name in ["report.html", "cohorts.csv", "rfm.csv", "rfm_segments.csv", "survival.csv", "params.json",
                 "predictions.csv", "churn_risk.csv", "validation.json", "calibration_by_frequency.csv", "cleaning.json", "nrr.json"]:
        assert (out / name).exists(), name
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "<svg" in html and "<script src" not in html and "<link" not in html
    for view in ["overview", "cohorts", "survival", "rfm", "models", "clv", "churn"]:
        assert f'id="v-{view}"' in html
    params = json.loads((out / "params.json").read_text(encoding="utf-8"))
    assert set(params["bgnbd"]["params"]) == {"r", "alpha", "a", "b"}
    assert params["crosscheck"]["lifetimes"]["status"]


def test_cli_subcommands(tmp_path, capsys):
    orders = tmp_path / "o.csv"
    simulate.simulate(700, seed=1).write_csv(orders)
    for cmd in (["cohorts", "--period", "week"], ["rfm"], ["fit"], ["predict", "--horizon-months", "6"], ["validate", "--holdout-days", "120"]):
        assert main([cmd[0], str(orders), "--out", str(tmp_path / cmd[0]), *cmd[1:]]) == 0
    assert (tmp_path / "fit" / "params.json").exists()
    assert main(["fit", str(tmp_path / "missing.csv")]) == 2


def test_column_mapping_override(tmp_path):
    p = tmp_path / "odd.csv"
    p.write_text("who,when,how_much\nx,2024-01-01,5\nx,2024-02-01,6\ny,2024-01-03,7\n", encoding="utf-8")
    assert main(["rfm", str(p), "--map", "customer_id=who,order_date=when", "--map", "amount=how_much", "--out", str(tmp_path / "o")]) == 0
    assert main(["rfm", str(p), "--out", str(tmp_path / "o2")]) == 2
