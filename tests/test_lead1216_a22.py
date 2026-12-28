"""A22 synthetic contract."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import lead1216_a22 as a  # noqa: E402


def test_efficient_matches_direct_residuals():
    rng = np.random.default_rng(1)
    s, t = rng.normal(size=(200, 4)), rng.normal(size=(200, 6))
    mean, var = a.efficient(s, t, s.T @ s, s.T @ t, t.T @ t)
    r = t - s @ np.linalg.solve(s.T @ s + np.eye(4), s.T @ t)
    np.testing.assert_allclose(mean, r.sum(axis=0))
    np.testing.assert_allclose(var, r.T @ r)


def test_rare_column_does_not_remove_the_mean():
    """A never-seen pair scores a small constant. A21 projected the mean away with it."""
    rng = np.random.default_rng(2)
    s, t = np.full((2000, 1), -1e-4), rng.normal(0.2, 1, size=(2000, 1))
    mean, var = a.efficient(s, t, s.T @ s, s.T @ t, t.T @ t)
    assert mean[0] / np.sqrt(var[0, 0]) > 0.9 * t.sum() / np.sqrt((t**2).sum())


def test_search_finds_a_planted_pattern():
    v = np.r_[1.0, -1.0, 1.0, np.zeros(8)]
    i, j, k = a.a21.TRI
    u = v[i] * v[j] * v[k]
    got = a.search(5 * u / np.linalg.norm(u), np.eye(286), np.ones(11))
    np.testing.assert_allclose(got, 5, rtol=1e-4)


def test_streams_are_new():
    assert a.rng(0, 0, 0, 0).random() != a.a19.rng(21, 0, 0, 0, 0).random()


def test_sweep():
    path = Path(__file__).resolve().parents[1] / "sweeps/lead1216_a22_2026_12_28.txt"
    lines = path.read_text(encoding="utf-8").splitlines()
    tails = [line.split("lead1216_a22.py ")[1] for line in lines]
    assert tails == [f"run {w} {i} --workers 4" for w in ("W0a", "W1") for i in range(20)]
