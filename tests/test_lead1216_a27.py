"""A27 synthetic contract."""

import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import lead1216_a27 as a  # noqa: E402

K = a.K


def pilot(c=3, seed=0):
    r = np.random.default_rng(seed)
    lp = np.log(r.dirichlet(np.ones(K) * 3, size=c))
    return r.normal(0, 0.3, (1, c)), lp, r.uniform(0, 1.5, K)


def rich_g(j):
    g = np.zeros(66 + 55)
    g[np.flatnonzero(a.a21.DIAG)] = j
    return g


def test_compositions_cover_every_count_vector_once():
    for n in (3, 5):
        y = a.compositions(n)
        assert len(np.unique(y, axis=0)) == len(y) == comb(n + K - 1, K - 1)
        assert (y.sum(axis=1) == n).all()


def test_pool_matches_the_exact_normaliser_without_the_new_terms():
    p = pilot()
    sizes = np.array([3, 5, 6, 9, 14])
    z, share = a.Pool(sizes, p, 20000, np.random.default_rng(1)).weights(p[1], rich_g(p[2]))
    exact = np.vstack([a.a21.parts((int(s),), p[1], p[2])[0] for s in sizes])
    assert np.allclose(z[:3], exact[:3], atol=1e-9)
    assert np.abs(z - exact).max() < 0.05
    assert np.allclose(share.sum(axis=0), len(sizes))


def test_drawn_pool_agrees_with_enumeration_under_new_terms(monkeypatch):
    p = pilot()
    g = rich_g(p[2]) + np.random.default_rng(2).normal(0, 0.7, 121)
    full, _ = a.Pool([6], p, 0, None).weights(p[1], g)
    monkeypatch.setattr(a, "EXACT", 5)
    drawn, _ = a.Pool([6], p, 40000, np.random.default_rng(3)).weights(p[1], g)
    assert np.abs(full - drawn).max() < 0.05


def test_size_bins():
    y = np.zeros((7, K), int)
    y[:, 2] = [3, 4, 5, 6, 9, 10, 32]
    own = a.features(y, y.sum(axis=1))[:, 66:].reshape(7, 5, K)[:, :, 2]
    assert (own > 0).argmax(axis=1).tolist() == [0, 1, 2, 3, 3, 4, 4]
    assert ((own > 0).sum(axis=1) == 1).all()


@pytest.fixture
def small():
    r = np.random.default_rng(4)
    n = r.choice([3, 4, 5, 8], size=400)
    x = np.ones((400, 1))
    p = pilot()
    truth = (p[0], p[1], rich_g(p[2]) + np.r_[r.normal(0, 1, 66), np.zeros(55)])
    y = a.draw_sets(x, n, truth, p, 1, r)[0][0]
    return x, y, n, p, truth


def test_gradient_and_fit(small):
    x, y, _, p, _ = small
    m = a.Rich(x, y, p, np.random.default_rng(5))
    v = m.start()
    assert np.allclose(m.unpack(v)[0], p[0]) and np.allclose(m.unpack(v)[1], p[1])
    r = np.random.default_rng(6)
    v = v + r.normal(0, 0.1, len(v))
    u = r.normal(size=len(v))
    slope = (m.loss(v + 1e-5 * u)[0] - m.loss(v - 1e-5 * u)[0]) / 2e-5
    assert np.isclose(slope, m.loss(v)[1] @ u, rtol=1e-5)
    assert all(np.isfinite(part).all() for part in m.fit())


def test_drawn_sets_have_the_model_means(small):
    x, _, n, p, truth = small
    sets, ess = a.draw_sets(x, n, truth, p, 200, np.random.default_rng(7))
    assert (sets.sum(axis=2) == n).all() and ess > 500
    pool = a.Pool([3], p, 0, None)
    z, share = pool.weights(truth[1], truth[2])
    want = pool.f[:, :66].T @ (share @ a.softmax(truth[0][0] + z[0]))
    got = a.features(sets[:, n == 3].reshape(-1, K), np.full(200 * (n == 3).sum(), 3))[:, :66]
    assert np.abs(got.mean(axis=0) - want).max() < 0.02


def test_rule_and_failed_fits(tmp_path, monkeypatch):
    monkeypatch.setattr(a, "OUT", tmp_path)
    calls = dict(W0a=15, W0b=15, W1=160, WX=3, OFF=15, SIZE=15, ERR=15)
    for i in range(200):
        rows = [
            dict(world=w, T=2.0 if i < calls[w] else 0.5, null_T=[1.0] * 39, ess=9.0)
            for w in a.WORLDS
        ]
        if i == 0:
            rows = [dict(world=w, T=None, null_T=[], ess=None) for w in a.WORLDS]
        (tmp_path / f"gate_{i}.json").write_text(json.dumps(dict(rows=rows)), encoding="utf8")
    got = a.collect("gate")
    assert got["OFF"]["calls"] == 15 and got["W1"]["calls"] == 159 and not got["passed"]
    assert a.passes(calls) and a.passes(calls | dict(WX=0))
    for w, bad in (("W1", 159), ("OFF", 16), ("ERR", 16), ("W0b", 16)):
        assert not a.passes(calls | {w: bad})


def test_sweeps():
    root = Path(__file__).resolve().parents[1] / "sweeps"
    for stage, (_, size) in a.STAGES.items():
        lines = (root / f"lead1216_a27_{stage}_2026_12_31.txt").read_text().splitlines()
        assert [s.split("lead1216_a27.py ")[1] for s in lines] == [
            f"{stage} {i} --workers 4" for i in range(size)
        ]
