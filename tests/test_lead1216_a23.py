"""A23 synthetic contract."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import lead1216_a23 as a  # noqa: E402


def entry(over, gap, found, failed=0):
    return {"W0a": dict(over=over, gap=gap, failed=failed), "W1": dict(over=found, failed=0)}


def test_choice_rule():
    table = {4: entry(9, 0.4, 80), 8: entry(5, 0.1, 70), 11: entry(3, 0.1, 75), 14: entry(2, 0, 75)}
    assert a.choose(table) == 11
    assert a.choose({c: entry(6, 0, 80) for c in a.CLASSES}) is None
    assert a.choose({c: entry(0, 0.16, 80) for c in a.CLASSES}) is None
    assert a.choose({c: entry(5, 0, 80, failed=1) for c in a.CLASSES}) is None


def test_summary_counts_failures():
    rows = [dict(T=5.0, null_T=[1.0, 2.0, 3.0]), dict(T=2.0, null_T=[1.0, 2.0, 3.0])]
    got = a.summarise([*rows, dict(T=None, null_T=[]), dict(T=9.0, null_T=[1.0, None, 2.0])])
    assert (got["over"], got["failed"], got["gap"]) == (1, 2, 1.5)


def test_all_failed_is_not_chosen():
    empty = a.summarise([dict(T=None, null_T=[])] * 80)
    assert empty["failed"] == 80 and empty["gap"] is None
    assert a.choose({c: {"W0a": empty, "W1": empty} for c in a.CLASSES}) is None
    assert a.lowest_aic([dict(aic=None, C=4), dict(aic=3.0, C=8)])["C"] == 8


def test_statistic_runs_on_a_small_table():
    rng = np.random.default_rng(3)
    y = rng.multinomial(5, np.ones(11) / 11, size=150)
    stat, model, aic = a.fixed(np.ones((150, 1)), y, 4, (0, 0, 0))
    assert 0 < stat < 20 and len(model[1]) == 4 and np.isfinite(aic)


def test_sweep():
    path = Path(__file__).resolve().parents[1] / "sweeps/lead1216_a23_d_2026_12_28.txt"
    tails = [s.split("lead1216_a23.py ")[1] for s in path.read_text(encoding="utf-8").splitlines()]
    assert tails == [f"diagnose {i} --workers 4" for i in range(80)]


def test_stage_e_rule(tmp_path, monkeypatch):
    monkeypatch.setattr(a, "OUT", tmp_path)
    null = [1.0] * 19

    def write(limit14, limit18, found):
        for i in range(200):
            rows = [
                dict(world="W0a", C=c, T=2.0 if i < m else 0.5, null_T=null)
                for c, m in ((14, limit14), (18, limit18))
            ]
            if i < 40:
                hit = 2.0 if i < found else 0.5
                rows += [dict(world="W1", C=c, T=hit, null_T=null) for c in (14, 18)]
            (tmp_path / f"E_{i}.json").write_text(json.dumps(dict(rows=rows)), encoding="utf8")
        (tmp_path / "E_summary.json").unlink(missing_ok=True)
        return a.collect_check()["chosen"]

    assert write(15, 15, 30) == 14
    assert write(16, 15, 30) == 18
    assert write(16, 16, 30) is None
    assert write(0, 0, 29) is None


def test_stage_e_failures_count_against():
    for t, null in ((None, []), (3.0, [1.0, None])):
        assert a.called(dict(world="W0a", T=t, null_T=null))
        assert not a.called(dict(world="W1", T=t, null_T=null))
    assert not a.called(dict(world="W0a", T=1.0, null_T=[1.0] * 19))


def test_stage_e_sweep():
    path = Path(__file__).resolve().parents[1] / "sweeps/lead1216_a23_e_2026_12_28.txt"
    tails = [s.split("lead1216_a23.py ")[1] for s in path.read_text(encoding="utf-8").splitlines()]
    assert tails == [f"check {i} --workers 4" for i in range(200)]
