"""A25 synthetic contract."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import lead1216_a25 as a  # noqa: E402


def test_gate_rule():
    good = dict(W0a=15, W0b=15, W1=160)
    assert a.passes(good)
    for bad in (dict(W0a=16), dict(W0b=16), dict(W1=159)):
        assert not a.passes(good | bad)


def test_failed_fits_count_against_the_test():
    for world, call in (("W0a", True), ("W0b", True), ("W1", False), ("WX", False)):
        assert a.called(dict(world=world, T=None, null_T=[])) is call
        assert a.called(dict(world=world, T=9.0, null_T=[1.0, None])) is call


def test_triple_world_has_the_registered_odds(monkeypatch):
    # Clones of three cells: one of each label gets exp(w / 2) times its weight.
    size = 60000
    d = SimpleNamespace(N=np.full(size, 3))
    p = np.full(a.a21.K, 1 / a.a21.K)
    monkeypatch.setattr(a, "draw", lambda d, params, random: random.multinomial(3, p, size))
    y = a.draw_triple(d, None, np.random.default_rng(4))
    assert (y.sum(axis=1) == 3).all()
    base = 6 / a.a21.K**3
    tilt = base * np.exp(a.TRIPLE / 2)
    want = tilt / (tilt + 1 - base)
    got = (y[:, :3] == 1).all(axis=1).mean()
    assert abs(got - want) < 4 * (want / size) ** 0.5


def test_triple_bound_covers_every_split():
    for n in range(3, 33):
        best = max(p * q * (n - p - q) for p in range(n) for q in range(n - p))
        assert best == (n // 3) * ((n + 1) // 3) * ((n + 2) // 3)


def test_collect(tmp_path, monkeypatch):
    monkeypatch.setattr(a, "OUT", tmp_path)
    limit = dict(W0a=9, W0b=12, W1=170, WX=40)
    for i in range(200):
        rows = [
            dict(world=w, T=2.0 if i < limit[w] else 0.5, null_T=[1.0] * 39)
            for w in a.WORLDS
            if i < a.SETS[w]
        ]
        (tmp_path / f"G_{i}.json").write_text(json.dumps(dict(rows=rows)), encoding="utf8")
    got = a.collect()
    assert got["calls"] == limit and got["passed"] and got["failed"] == 0


def test_sweep():
    path = Path(__file__).resolve().parents[1] / "sweeps/lead1216_a25_2026_12_28.txt"
    tails = [s.split("lead1216_a25.py ")[1] for s in path.read_text(encoding="utf-8").splitlines()]
    assert tails == [f"run {i} --workers 4" for i in range(200)]
