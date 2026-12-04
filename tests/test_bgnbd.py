import math

import numpy as np
import pytest

from cohort_lab import bgnbd
from cohort_lab.data import summarize

P = bgnbd.BGNBDParams(r=0.6, alpha=4.0, a=0.9, b=2.4)


def direct_likelihood(p, x, t_x, T):
    """BG/NBD likelihood written straight from the published formula, no logs."""
    B = lambda u, v: math.gamma(u) * math.gamma(v) / math.gamma(u + v)
    common = math.gamma(p.r + x) * p.alpha**p.r / math.gamma(p.r)
    out = B(p.a, p.b + x) / B(p.a, p.b) * common / (p.alpha + T) ** (p.r + x)
    if x > 0:
        out += B(p.a + 1, p.b + x - 1) / B(p.a, p.b) * common / (p.alpha + t_x) ** (p.r + x)
    return out


@pytest.mark.parametrize("x,t_x,T", [(0, 0, 5), (1, 2, 5), (3, 4.5, 10), (6, 9.9, 10), (2, 0.5, 30)])
def test_loglik_matches_direct_formula(x, t_x, T):
    got = bgnbd.log_likelihood(P, [x], [t_x], [T])[0]
    assert got == pytest.approx(math.log(direct_likelihood(P, x, t_x, T)), rel=1e-10)


def test_p_alive_zero_frequency_is_one():
    pa = bgnbd.p_alive(P, [0, 0, 0], [0, 0, 0], [1, 50, 500])
    assert np.all(pa == 1.0)


def test_p_alive_direct_formula_and_monotone_in_recency():
    x, t_x, T = 3, 4.0, 20.0
    expect = 1 / (1 + P.a / (P.b + x - 1) * ((P.alpha + T) / (P.alpha + t_x)) ** (P.r + x))
    assert bgnbd.p_alive(P, [x], [t_x], [T])[0] == pytest.approx(expect)
    pa = bgnbd.p_alive(P, [3, 3, 3], [2, 10, 19], [20, 20, 20])
    assert pa[0] < pa[1] < pa[2]
    # huge exponent must not overflow
    assert bgnbd.p_alive(P, [400], [0.1], [1000])[0] == pytest.approx(0.0, abs=1e-12)


def test_conditional_expectation_for_brand_new_customer_equals_unconditional():
    for t in [1.0, 10.0, 52.0]:
        cond = bgnbd.expected_purchases(P, t, [0], [0], [0])[0]
        assert cond == pytest.approx(bgnbd.expected_purchases_new(P, t), rel=1e-9)


def test_unconditional_expectation_matches_monte_carlo():
    rng = np.random.default_rng(3)
    n, t_end = 20000, 26.0
    lam = rng.gamma(P.r, 1 / P.alpha, n)
    drop = rng.beta(P.a, P.b, n)
    counts = np.zeros(n)
    for i in range(n):
        t = 0.0
        while True:
            t += rng.exponential(1 / lam[i])
            if t > t_end:
                break
            counts[i] += 1
            if rng.uniform() < drop[i]:
                break
    expect = bgnbd.expected_purchases_new(P, t_end)
    assert counts.mean() == pytest.approx(expect, rel=0.05)


def test_parameter_recovery(sim_standard):
    s = summarize(sim_standard.transactions(), sim_standard.end_day)
    fit = bgnbd.fit(s.x, s.t_x, s.T)
    truth = sim_standard.truth
    assert fit.converged
    for k, tol in (("r", 0.15), ("alpha", 0.15), ("a", 0.35), ("b", 0.35)):
        assert getattr(fit.params, k) == pytest.approx(getattr(truth, k), rel=tol), k
    assert fit.params.mean_rate == pytest.approx(truth.r / truth.alpha, rel=0.08)
    # every standard error is finite and positive
    assert all(np.isfinite(v) and v > 0 for v in fit.se.values())


def test_fit_rejects_bad_input():
    with pytest.raises(ValueError):
        bgnbd.fit([1], [5], [3])
