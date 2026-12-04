import numpy as np
import pytest

from cohort_lab.cohorts import cohort_tables, net_revenue_retention, period_index
from cohort_lab.data import from_records, parse_date

d = parse_date


def small():
    rows = [
        ("a", "2024-01-05", 10), ("a", "2024-02-10", 20), ("a", "2024-03-01", 5),
        ("b", "2024-01-20", 7), ("b", "2024-03-15", 3),
        ("c", "2024-02-02", 50), ("c", "2024-02-20", 10),
        ("e", "2024-03-30", 1),
    ]
    return from_records([r[0] for r in rows], [d(r[1]) for r in rows], [float(r[2]) for r in rows])


def test_month_and_week_periods():
    assert period_index([d("2024-01-31"), d("2024-02-01")]).tolist() == [648, 649]
    # Monday 2024-01-01 starts a week; Sunday 2024-01-07 is in it; Monday 2024-01-08 is the next
    w = period_index([d("2024-01-01"), d("2024-01-07"), d("2024-01-08")], "week")
    assert w[0] == w[1] and w[2] == w[0] + 1


def test_cohort_matrix_values_and_sums():
    tx = small()
    ct = cohort_tables(tx, "month", d("2024-04-01"))
    assert ct.labels == ["2024-01", "2024-02", "2024-03"]
    assert ct.sizes.tolist() == [2, 1, 1]
    assert ct.sizes.sum() == tx.n_customers
    assert np.nansum(ct.revenue) == pytest.approx(tx.amount.sum())
    assert np.allclose(ct.logo_retention[:, 0], 1.0)
    # Jan cohort: a and b; Feb only a active; Mar both active
    assert ct.active[0, :3].tolist() == [2, 1, 2]
    assert ct.revenue[0, :3].tolist() == [17, 20, 8]
    assert ct.revenue_retention[0, 1] == pytest.approx(20 / 17)
    assert np.isnan(ct.active[1, 2]) and np.isnan(ct.active[2, 1])
    # active counts never exceed cohort size
    assert np.all(np.nan_to_num(ct.active) <= ct.sizes[:, None])


def test_cohort_sums_on_simulated_data(sim_small):
    tx = sim_small.transactions()
    for period in ("month", "week"):
        ct = cohort_tables(tx, period)
        assert ct.sizes.sum() == tx.n_customers
        assert np.nansum(ct.revenue) == pytest.approx(tx.amount.sum())
        assert np.nansum(ct.active[:, 0]) == tx.n_customers


def test_nrr_hand_example():
    rows = [("z", "2023-12-15", 1), ("a", "2024-01-10", 100), ("a", "2024-04-10", 150), ("b", "2024-02-01", 50), ("c", "2024-04-01", 999)]
    tx = from_records([r[0] for r in rows], [d(r[1]) for r in rows], [float(r[2]) for r in rows])
    out = net_revenue_retention(tx, d("2024-06-30"), window_days=90)
    assert out["base_customers"] == 2
    assert out["nrr"] == pytest.approx(150 / 150)
    assert out["grr"] == pytest.approx(100 / 150)


def test_nrr_falls_back_to_shorter_windows():
    rows = [("a", "2024-01-10", 100), ("a", "2024-04-10", 150)]
    tx = from_records([r[0] for r in rows], [d(r[1]) for r in rows], [float(r[2]) for r in rows])
    out = net_revenue_retention(tx, d("2024-06-30"), window_days=365)
    assert out["window_days"] < 365 and "shorter" in out["note"]
