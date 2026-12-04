"""Special functions on plain numpy: log-gamma, log-beta and the Gauss hypergeometric series.

The core package depends on numpy only, so these are implemented here instead of
importing scipy.special.
"""

from __future__ import annotations

import numpy as np

# Lanczos approximation, g = 7, n = 9 (the widely published coefficient set).
_G = 7.0
_COEF = np.array(
    [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ]
)
_HALF_LOG_2PI = 0.5 * np.log(2.0 * np.pi)


def _ret(out: np.ndarray):
    return float(out) if out.ndim == 0 else out


def gammaln(x):
    """Natural log of the gamma function for positive real arguments."""
    x = np.asarray(x, dtype=float)
    small = x < 0.5
    xs = np.where(small, 1.0 - x, x)
    z = xs - 1.0
    acc = np.full_like(z, _COEF[0])
    for i in range(1, len(_COEF)):
        acc = acc + _COEF[i] / (z + i)
    t = z + _G + 0.5
    lg = _HALF_LOG_2PI + (z + 0.5) * np.log(t) - t + np.log(acc)
    if np.any(small):
        with np.errstate(divide="ignore"):
            refl = np.log(np.pi / np.abs(np.sin(np.pi * x))) - lg
        lg = np.where(small, refl, lg)
    return _ret(lg)


def betaln(a, b):
    """Natural log of the beta function B(a, b)."""
    return _ret(np.asarray(gammaln(a)) + np.asarray(gammaln(b)) - np.asarray(gammaln(np.add(a, b))))


def hyp2f1(a, b, c, z, max_terms: int = 20000, tol: float = 1e-13):
    """Gauss hypergeometric 2F1(a, b; c; z) by its power series, for 0 <= z < 1.

    Arguments broadcast. Used by the BG/NBD expected-purchases formula, where
    a, b, c are positive and z = t / (alpha + T + t) is below 1.
    """
    a, b, c, z = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (a, b, c, z)))
    if np.any(z < 0) or np.any(z >= 1):
        raise ValueError("hyp2f1 series needs 0 <= z < 1")
    term = np.ones(a.shape)
    total = np.ones(a.shape)
    for k in range(max_terms):
        term = term * (a + k) * (b + k) / ((c + k) * (k + 1.0)) * z
        total = total + term
        if np.all(np.abs(term) <= tol * np.abs(total)):
            break
    return _ret(total)
