"""Exhaustive small-clone checks of the A20 formulas."""

import sys
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pytest
from scipy.special import gammaln, logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import lead1216_a20 as a20  # noqa: E402


def every(n):
    return np.array(
        [np.bincount(v, minlength=11) for v in combinations_with_replacement(range(11), n)]
    )


def joint(y, n, w, log_theta=None, pair=None):
    """Unnormalised log weight by composition and class."""
    lt = np.log(a20.theta()) if log_theta is None else log_theta
    p = a20.J * (a20.PAIRS[0] == a20.PAIRS[1]) if pair is None else pair
    sizes = np.full(len(y), n)
    fixed = a20.pair_stat(y, sizes) @ p + w * a20.triple_stat(y, sizes)
    return y @ lt.T + (fixed - gammaln(y + 1).sum(axis=1))[:, None]


@pytest.fixture(scope="module")
def world():
    d = a20.a19.synthetic(a20.a19.load_layout(a20.a19.LAYOUT))
    return a20.World(d)


def clone(world, n, y):
    """The same clone (covariates, size) repeated for every composition."""
    i = np.flatnonzero(world.n == n)[0]
    one = object.__new__(a20.World)
    for key in ("n", "x", "log_prior", "shift", "prob", "count", "pair", "triple"):
        value = getattr(world, key)[i]
        setattr(one, key, np.broadcast_to(value, (len(y), *np.shape(value))))
    return one


@pytest.mark.parametrize("n", [3, 4])
def test_moments_match_enumeration(n):
    y = every(n)
    logs = joint(y, n, 0)
    p = np.exp(logs - logsumexp(logs, axis=0))
    count, pair, triple = a20.moments(n)
    np.testing.assert_allclose(count, p.T @ y, atol=1e-12)
    np.testing.assert_allclose(pair, p.T @ a20.pair_stat(y, np.full(len(y), n)), atol=1e-12)
    np.testing.assert_allclose(triple, p.T @ a20.triple_stat(y, np.full(len(y), n)), atol=1e-12)


@pytest.mark.parametrize("n", [3, 4])
def test_ratio_and_scores_match_enumeration(world, n):
    y = every(n)
    one = clone(world, n, y)

    def density(w=0, lt=None, pair=None, prior=None):
        v = logsumexp(
            joint(y, n, w, lt, pair) + (one.log_prior if prior is None else prior), axis=1
        )
        return v - logsumexp(v)

    base = density()
    np.testing.assert_allclose(one.ratio(y), density(a20.W) - base, atol=1e-10)
    s, t = one.scores(y)
    np.testing.assert_allclose(np.exp(base) @ np.column_stack((s, t)), 0, atol=1e-10)
    h = 1e-5
    np.testing.assert_allclose(t, (density(h) - density(-h)) / 2 / h, atol=1e-7)
    p = one.x.shape[1]

    def slope(make):
        return (make(h) - make(-h)) / 2 / h

    lt = np.log(a20.theta())
    pair = a20.J * (a20.PAIRS[0] == a20.PAIRS[1]).astype(float)
    # Class 3 intercept, emission of label 5 in class 2, pair term number 7.
    first = np.flatnonzero(np.all(world.x == 1, axis=0))[0]
    got = slope(lambda e: density(prior=one.log_prior + e * (np.arange(11) == 3)))
    np.testing.assert_allclose(s[:, 2 * p + first], got, atol=1e-7)
    move = np.zeros((11, 11))
    move[2, 5] = 1
    got = slope(lambda e: density(lt=lt + e * move))
    np.testing.assert_allclose(s[:, 10 * p + 2 * 11 + 5], got, atol=1e-7)
    got = slope(lambda e: density(pair=pair + e * (np.arange(66) == 7)))
    np.testing.assert_allclose(s[:, 10 * p + 121 + 7], got, atol=1e-7)


def test_projection_removes_nuisance():
    r = np.random.default_rng(1)
    s = r.normal(size=(500, 4)) * [1, 1e3, 1, 1]
    s = np.column_stack((s, s[:, 0] + s[:, 2]))
    t = s[:, 0] + r.normal(size=500)
    left = t - s @ a20.project(s.T @ s, s.T @ t)
    np.testing.assert_allclose(s.T @ left / np.linalg.norm(s, axis=0), 0, atol=1e-6)


def test_power_reference_values():
    assert a20.power(0) == pytest.approx(0.05)
    assert a20.power(2.48648) == pytest.approx(0.8, abs=1e-4)
    assert a20.omnibus(1e-6) == pytest.approx(0.05, abs=1e-6)
    assert a20.omnibus(3) < a20.power(3)
