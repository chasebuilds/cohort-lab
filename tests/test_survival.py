import math

import numpy as np
import pytest

from cohort_lab.survival import kaplan_meier

# Hand example: durations 1,2,2,3,4,5 with events 1,1,0,1,0,1
# t=1: n=6 d=1 -> S = 5/6
# t=2: n=5 d=1 (one more censored at 2) -> S = 5/6 * 4/5 = 2/3
# t=3: n=3 d=1 -> S = 2/3 * 2/3 = 4/9
# t=4: censored, n drops to 1
# t=5: n=1 d=1 -> S = 0
DUR = [1, 2, 2, 3, 4, 5]
EV = [1, 1, 0, 1, 0, 1]


def test_km_hand_example_survival():
    km = kaplan_meier(DUR, EV, ci="plain")
    assert list(km.time) == [0, 1, 2, 3, 5]
    assert np.allclose(km.survival, [1, 5 / 6, 2 / 3, 4 / 9, 0])
    assert list(km.at_risk) == [6, 6, 5, 3, 1]
    assert list(km.events) == [0, 1, 1, 1, 1]
    assert list(km.censored) == [0, 0, 1, 1, 0]
    assert km.median() == 3
    assert km.at(2.5) == pytest.approx(2 / 3)
    assert km.at(0) == 1


def test_km_greenwood_hand_values():
    km = kaplan_meier(DUR, EV, ci="plain")
    g1 = 1 / (6 * 5)
    g2 = g1 + 1 / (5 * 4)
    g3 = g2 + 1 / (3 * 2)
    expect_se = [0, (5 / 6) * math.sqrt(g1), (2 / 3) * math.sqrt(g2), (4 / 9) * math.sqrt(g3)]
    assert np.allclose(km.se[:4], expect_se)
    z = 1.959963984540054
    assert km.lower[1] == pytest.approx(max(0, 5 / 6 - z * expect_se[1]))
    assert km.upper[1] == pytest.approx(min(1, 5 / 6 + z * expect_se[1]))


def test_km_loglog_band_inside_unit_interval_and_contains_s():
    rng = np.random.default_rng(0)
    d = rng.exponential(10, 300).round()
    e = rng.uniform(size=300) < 0.7
    km = kaplan_meier(d, e)
    assert np.all((km.lower >= 0) & (km.upper <= 1))
    assert np.all(km.lower <= km.survival + 1e-12) and np.all(km.survival <= km.upper + 1e-12)


def test_km_no_censoring_equals_empirical():
    d = np.array([3, 1, 4, 1, 5, 9, 2, 6])
    km = kaplan_meier(d, np.ones(8, bool))
    for t in [1, 2, 3, 5, 8]:
        assert km.at(t) == pytest.approx(np.mean(d > t))


def test_km_validates_input():
    with pytest.raises(ValueError):
        kaplan_meier([1, -1], [1, 1])
    with pytest.raises(ValueError):
        kaplan_meier([1, 2], [1, 1], conf=0.8)
