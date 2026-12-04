import math

import numpy as np
import pytest

from cohort_lab.optimize import minimize, nelder_mead
from cohort_lab.special import betaln, gammaln, hyp2f1


@pytest.mark.parametrize("x", [1e-3, 0.1, 0.5, 1.0, 1.5, 2.0, 3.7, 10.0, 55.5, 1234.5])
def test_gammaln_matches_math(x):
    assert gammaln(x) == pytest.approx(math.lgamma(x), abs=1e-12, rel=1e-13)


def test_gammaln_vectorized_and_betaln():
    xs = np.array([0.3, 2.0, 7.25])
    assert np.allclose(gammaln(xs), [math.lgamma(v) for v in xs])
    assert betaln(2.0, 3.0) == pytest.approx(math.log(1 / 12))


@pytest.mark.parametrize("z", [0.0, 0.1, 0.5, 0.9])
def test_hyp2f1_closed_forms(z):
    # 2F1(1, 1; 2; z) = -ln(1 - z) / z and 2F1(a, b; b; z) = (1 - z)^-a
    expect = 1.0 if z == 0 else -math.log(1 - z) / z
    assert hyp2f1(1, 1, 2, z) == pytest.approx(expect, rel=1e-10)
    assert hyp2f1(0.7, 2.5, 2.5, z) == pytest.approx((1 - z) ** -0.7, rel=1e-10)


def test_hyp2f1_rejects_z_ge_1():
    with pytest.raises(ValueError):
        hyp2f1(1, 1, 2, 1.0)


def test_nelder_mead_rosenbrock():
    f = lambda v: (1 - v[0]) ** 2 + 100 * (v[1] - v[0] ** 2) ** 2
    res = nelder_mead(f, [-1.2, 1.0], max_iter=5000)
    assert np.allclose(res.x, [1, 1], atol=1e-4)
    assert minimize(f, [-1.2, 1.0]).fun < 1e-10
