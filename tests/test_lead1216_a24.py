"""A24 synthetic contract."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import lead1216_a24 as a  # noqa: E402


def row(world, above, t=2.0):
    return dict(world=world, C=4, T=t, null_T=[2.0] * above + [1.0] * (39 - above))


def test_call_is_p_at_most_five_percent():
    assert a.called(row("W0a", 1)) and not a.called(row("W0a", 2))
    for t, null in ((None, []), (3.0, [1.0, None])):
        assert a.called(dict(world="W0a", T=t, null_T=null))
        assert not a.called(dict(world="W1", T=t, null_T=null))


def test_choice_rule():
    def pick(f4, w4, f8, w8):
        return a.choose({4: dict(W0a=f4, W1=w4), 8: dict(W0a=f8, W1=w8)})

    assert pick(15, 30, 16, 40) == 4
    assert pick(10, 33, 10, 34) == 8
    assert pick(15, 34, 2, 34) == 4
    assert pick(16, 40, 0, 29) is None


def test_collect_counts_every_set(tmp_path, monkeypatch):
    monkeypatch.setattr(a, "OUT", tmp_path)
    for i in range(200):
        worlds = [("W0a", i < 7)] + ([("W1", i < 33)] if i < 40 else [])
        rows = [dict(row(w, 0 if hit else 9), C=c) for w, hit in worlds for c in (4, 8)]
        (tmp_path / f"S_{i}.json").write_text(json.dumps(dict(rows=rows)), encoding="utf8")
    got = a.collect()
    assert got["calls"][8] == dict(W0a=7, W1=33) and got["chosen"] == 4 and got["failed"] == 0
    means = got["mean_T_and_reference"][4]["W1"]
    assert np.allclose(means, [2.0, (7 * 48 + 33 * 39) / 39 / 40])


def test_reference_sets_are_shared_and_scored(monkeypatch):
    y = np.random.default_rng(3).multinomial(5, np.ones(11) / 11, size=150)
    x, n = np.ones((150, 1)), y.sum(axis=1)
    model = a.reference(x, y, (0, 0, 0))
    assert len(model[1]) == 14
    assert 0 < a.score((x, y, n, model, 4, (0, 0), 0)) < 20
    seen = []
    monkeypatch.setattr(a.a23, "fixed", lambda x, y, c, seed: seen.append((y, c, seed)) or (1.0,))
    for c in (4, 8):
        a.score((x, y, n, model, c, (0, 0), 1))
    assert (seen[0][0] == seen[1][0]).all() and (seen[0][0] != y).any()
    assert [s[1:] for s in seen] == [(4, (0, 0, 1)), (8, (0, 0, 1))]


def test_sweep():
    path = Path(__file__).resolve().parents[1] / "sweeps/lead1216_a24_2026_12_28.txt"
    tails = [s.split("lead1216_a24.py ")[1] for s in path.read_text(encoding="utf-8").splitlines()]
    assert tails == [f"run {i} --workers 4" for i in range(200)]
