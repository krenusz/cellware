"""A26 synthetic contract."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import lead1216_a26 as a  # noqa: E402

K = a.a21.K


def fake(monkeypatch, n):
    p = np.full(K, 1 / K)
    monkeypatch.setattr(a.a25, "draw", lambda d, params, random: random.multinomial(d.N, p))
    return SimpleNamespace(N=np.asarray(n))


def test_off_reaches_the_registered_odds(monkeypatch):
    # Clones of two cells: labels a, b together weigh exp(pair[a, b]).
    d = fake(monkeypatch, np.full(60000, 2))
    monkeypatch.setattr(a, "STEPS", 60)
    y = a.off(d, np.random.default_rng(7))
    pair = np.triu(np.random.default_rng(7).normal(0, a.SD, (K, K)), 1)
    weight = np.triu(2 * np.exp(pair), 1) + np.eye(K)
    weight /= weight.sum()
    got = np.triu(y.T @ y, 1) / len(y)
    assert np.abs(got - np.triu(weight, 1)).max() < 0.006


def test_size_switches_after_four_cells(monkeypatch):
    seen = []

    def draw(d, params, random):
        seen.append(params)
        return np.full((len(d.N), K), params[1])

    monkeypatch.setattr(a.a25, "draw", draw)
    y = a.size(SimpleNamespace(N=np.array([3, 4, 5, 9])), None)
    assert y[:, 0].tolist() == [1.65, 1.65, 3.65, 3.65]
    assert all(s[0] == a.BASE[0] and s[2] == 0 for s in seen)


def test_errors_keep_clone_sizes_and_only_swap_partners(monkeypatch):
    d = SimpleNamespace(N=np.full(4000, 20))
    start = np.zeros((4000, K), int)
    start[:, 0], start[:, 10] = 15, 5
    monkeypatch.setattr(a.a25, "draw", lambda d, params, random: start.copy())
    y = a.err(d, np.random.default_rng(1))
    assert (y.sum(axis=1) == 20).all() and (y[:, 10] == 5).all()
    assert (y[:, 0] + y[:, 1] == 15).all()
    assert abs(y[:, 1].mean() - 15 * a.SHARE * a.ERROR) < 0.2
    assert abs((y[:, 1] == 0).mean() - a.SHARE) < 0.04


def test_collect_counts_failed_fits_as_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(a, "OUT", tmp_path)
    calls = dict(OFF=16, SIZE=15, ERR=3)
    for i in range(a.SETS):
        rows = [dict(world=w, T=2.0 if i < calls[w] else 0.5, null_T=[1.0] * 39) for w in a.WORLDS]
        if i == 0:
            rows[2] = dict(world="ERR", T=None, null_T=[])
        (tmp_path / f"M_{i}.json").write_text(json.dumps(dict(rows=rows)), encoding="utf8")
    got = a.collect()
    assert {w: got[w]["calls"] for w in got} == calls
    assert [got[w]["tolerated"] for w in got] == [False, True, True]
    assert got["ERR"]["failed"] == 1


def test_sweep():
    path = Path(__file__).resolve().parents[1] / "sweeps/lead1216_a26_2026_12_28.txt"
    tails = [s.split("lead1216_a26.py ")[1] for s in path.read_text(encoding="utf-8").splitlines()]
    assert tails == [f"run {i} --workers 4" for i in range(200)]
