"""Tiny observer and diagnostic checks only."""

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import lead1216_a13_replay as replay  # noqa: E402


def test_observer(monkeypatch):
    monkeypatch.setattr(
        replay.a13, "WINDOW", dict(sweeps=24, burn=4, prod=4, ref0=20, pseudo=[6, 10])
    )
    lay = SimpleNamespace(N=np.full(5, 3), group=np.arange(5), X=np.zeros((5, 14)))
    args = (lay, "N2", 87)
    original = np.random.default_rng
    streams = []

    def record(seed):
        rng = original(seed)
        streams.append(rng)
        return rng

    monkeypatch.setattr(np.random, "default_rng", record)
    plain = replay.a13.pilot_one(args)
    observed = replay.observe(args)
    assert len(streams) == 2
    assert streams[0].bit_generator.state == streams[1].bit_generator.state
    np.testing.assert_array_equal(plain.rhat(), observed.rhat())
    for p, q in zip(plain.standardised(), observed.standardised(), strict=True):
        np.testing.assert_array_equal(p, q)
    np.testing.assert_allclose(
        [replay.direct(x) for x in observed.trace.transpose(2, 0, 1)], plain.rhat(), atol=1e-10
    )


def test_identity():
    names = replay.identities(replay.lc.Design(6, 14))
    assert len(names) == len(set(names)) == 520
    assert [names[i][0] for i in (0, 6, 27, 48)] == [
        "total",
        "scaled_pair",
        "logN_scaled_pair",
        "scaled_triple",
    ]


def test_constant():
    x = np.full((4, 400), 0.1)
    ac, ess = replay.dependence(x)
    assert np.isnan(ess) and np.isnan(ac).all()
    assert replay.direct(x) == 1
    assert replay.detail(x, ac)["longest"] == [400] * 4
    x[0] = 1
    assert np.isinf(replay.direct(x))


def test_mismatch():
    ps = SimpleNamespace(rhat=lambda: np.ones(1))
    item = (ps, np.ones(1), np.full(1, np.nan), [], {0: np.zeros((4, 400))})
    gate = dict(rhat_max=replay.TARGET, T_prod=0.5)
    assert not replay.matches(gate, {"gate": dict(gate, T_prod=0.2)})
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        assert replay.write(out, [87], [item], {"rhat_max": 1.0}, None) != 0
        assert not json.loads((out / "summary.json").read_text())["reproduced"]
        for name in ("exceed.tsv", "traces.npz", "rhat_all.npz"):
            assert (out / name).is_file()
