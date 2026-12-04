import math

import numpy as np
import pytest

from cohort_lab import bgnbd, gammagamma, simulate
from cohort_lab.data import summarize

G = gammagamma.GammaGammaParams(p=5.0, q=3.5, gamma=12.0)


def direct_loglik(g, x, m):
    """Gamma-Gamma marginal density of the mean spend m, from the published formula."""
    px = g.p * x
    dens = (
        math.gamma(px + g.q) / (math.gamma(px) * math.gamma(g.q))
        * g.gamma**g.q * m ** (px - 1) * x**px / (g.gamma + m * x) ** (px + g.q)
    )
    return math.log(dens)


@pytest.mark.parametrize("x,m", [(1, 20.0), (2, 35.5), (5, 12.0), (9, 50.0)])
def test_loglik_matches_direct_formula(x, m):
    assert gammagamma.log_likelihood(G, [x], [m])[0] == pytest.approx(direct_loglik(G, x, m), rel=1e-10)


def test_expected_spend_blends_population_and_own_mean():
    pop = G.population_mean_spend
    assert pop == pytest.approx(5 * 12 / 2.5)
    assert gammagamma.expected_spend(G, [0], [999])[0] == pytest.approx(pop)
    few, many = gammagamma.expected_spend(G, [1, 50], [100, 100])
    assert pop < few < many < 100


def test_recovery_and_independence_ok(sim_standard):
    s = summarize(sim_standard.transactions(), sim_standard.end_day)
    fit = gammagamma.fit(s.x, s.m)
    t = sim_standard.truth
    true_mean = t.p * t.gamma / (t.q - 1)
    assert fit.params.population_mean_spend == pytest.approx(true_mean, rel=0.08)
    assert fit.params.p == pytest.approx(t.p, rel=0.25)
    assert fit.params.q == pytest.approx(t.q, rel=0.35)
    assert fit.independence["verdict"].startswith("ok")


def test_independence_check_flags_correlated_mode():
    sim = simulate.simulate(2500, seed=2, mode="correlated")
    s = summarize(sim.transactions(), sim.end_day)
    chk = gammagamma.independence_check(s.x, s.m)
    assert chk["pearson"] > 0.3 or chk["spearman"] > 0.3
    assert chk["verdict"].startswith("violated")


def test_clv_properties():
    bg = bgnbd.BGNBDParams(0.7, 8.0, 0.8, 2.5)
    x, t_x, T, m = np.array([0, 3, 3]), np.array([0, 20, 40]), np.array([50, 50, 50]), np.array([0, 30, 30])
    zero = gammagamma.clv(bg, G, x, t_x, T, m, horizon_months=0)
    assert np.all(zero == 0)
    undisc = gammagamma.clv(bg, G, x, t_x, T, m, annual_discount=0.0)
    disc = gammagamma.clv(bg, G, x, t_x, T, m, annual_discount=0.2)
    assert np.all(disc < undisc) and np.all(disc > 0)
    # with no discount, CLV is expected purchases over the horizon times expected spend
    t = 12 * 30.4375 / 7
    expect = bgnbd.expected_purchases(bg, t, x, t_x, T) * gammagamma.expected_spend(G, x, m)
    assert np.allclose(undisc, expect)
    # the more recent customer is worth more
    assert undisc[2] > undisc[1]
    assert np.allclose(gammagamma.clv(bg, G, x, t_x, T, m, margin=0.3), 0.3 * gammagamma.clv(bg, G, x, t_x, T, m))


def test_fit_needs_repeat_customers():
    with pytest.raises(ValueError):
        gammagamma.fit([0, 0, 1], [0, 0, 5.0])
