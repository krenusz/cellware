"""Synthetic A17 checks. No files or remote readers needed."""

import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import lead1216_a17 as a  # noqa: E402
from lead1216_a17 import a12, a16, lc, s1, tt  # noqa: E402


def four():
    layout, d = a.synthetic(100, 4, 4, 5, 6)
    layout["groups"] = [
        dict(donor=f"d{i}", stage=f"s{a12.STAGE_OF[i]}", library=f"l{j}")
        for i, j in zip([0, 0, 1, 2, 3], [0, 1, 3, 2, 4], strict=True)
    ]
    codes = a.group_codes(layout)[d.group]
    codes[:, 0] = np.arange(len(d.N)) % 6
    return layout, d._replace(
        animal=codes[:, 1], X=a.covariates(layout, codes), target_nt=codes[:, 0] == 0
    )


def test_reference():
    layout, d = four()
    tune, score = a16.split(d)
    np.testing.assert_array_equal(tune, a.split(d, 4)[0])
    ref = a16.gains16(d, d.lab, score, 1.0, 0.1)
    opt = a16.tune16(d, tune)
    sub, theta = a16.fit_generator(d, score, 1.0)
    job = (sub, theta, 1.0, 0.1, "C1", 2)
    sim = a16.simulate(job)
    assert np.isfinite(sim).all()
    D = a16.design(4, 14, 1.0, False)
    scenarios = ["C1", "C2", "C3", "C4", "C5", "C7"]
    B = [a16.weights(D, theta, s, np.random.default_rng(10)) for s in scenarios]
    with a.configured(layout, a.plan(layout, False)):
        got = a16.gains16(d, d.lab, score, 1.0, 0.1)
        np.testing.assert_allclose(got, ref, atol=1e-10, rtol=0)
        best = a16.tune16(d, tune)
        for key in opt:
            np.testing.assert_allclose(opt[key], best[key], atol=1e-10, rtol=0)
        for s, want in zip(scenarios, B, strict=True):
            np.testing.assert_allclose(
                a16.weights(D, theta, s, np.random.default_rng(10)), want, atol=1e-10, rtol=0
            )
        np.testing.assert_allclose(a16.simulate(job), sim, atol=1e-10, rtol=0)


def test_fast_paths():
    layout, d = a.synthetic(70, 5, 3, 6, 8)
    rng = np.random.default_rng(10)
    D = lc.Design(5, d.X.shape[1])
    X = rng.integers(3, size=(200, 4)).astype(float)
    y = rng.integers(3, size=len(X))
    for want, got in zip(lc.compress(X, y), a.compress(X, y), strict=True):
        np.testing.assert_array_equal(got, want)
    B = rng.normal(size=(6, 5, D.F))
    B[:, :, D.cq :] = 0.0
    L = lc.init_labels(d.N, 5, rng, "uniform")
    args = D, B, d.group, d.N, d.X
    want = lc.gibbs(*args, np.random.default_rng(12), 100, L)
    got = a.gibbs_m2(*args, np.random.default_rng(12), 100, L)
    for x, y in zip(want, got, strict=True):
        np.testing.assert_array_equal(x, y)


class Column:
    """Only the two S1 membership columns may ever receive a whole-column selection."""

    def __init__(self, values, membership=False):
        self.values = np.asarray(values)
        self.whole = int(membership)

    def __getitem__(self, sel):
        if isinstance(sel, slice):
            assert self.whole == 1
            self.whole -= 1
        else:
            assert sel.dtype == bool and not sel[-1] and not self.whole
        return self.values[sel]


class Obs(dict):
    attrs = {}
    allow_label = False

    def __getitem__(self, name):
        if name == s1.COL_PRED:
            assert self.allow_label, "premature label access"
        return super().__getitem__(name)


@pytest.fixture
def inputs(monkeypatch):
    monkeypatch.setattr(a, "EXPECTED", 60)
    monkeypatch.setattr(tt.P, "train_only", lambda dataset, units, col: units)
    keys = [f"private{i}" for i in range(60)] + ["sealed"]
    units = Obs(
        {
            "_index": Column(keys, True),
            s1.COL_BATCH_C: Column(["a"] * 30 + ["b"] * 31),
            s1.COL_STAGE_C: Column(["s"] * 61),
            tt.COL_TARGET: Column(["NT"] * 21 + ["secret_target"] * 40),
        }
    )
    cells = Obs(
        {
            s1.COL_CLONE: Column(np.repeat(keys, 4), True),
            s1.COL_SPECIES: Column(["human"] * 244),
            s1.COL_LIB: Column(["z", "a", "z", "a"] * 61),
            s1.COL_PRED: {
                "codes": Column([0, 1, 2, -1] * 61),
                "categories": np.array(["lab_a", "lab_b", "lab_c"]),
            },
        }
    )
    return {"obs": units}, {"obs": cells}, lambda k: "A" if k == "sealed" else "train"


@pytest.fixture
def saved(inputs):
    return a.read_train(*inputs)


def test_layout_no_labels_or_sealed(saved):
    assert saved["clones"] == 60 and saved["cells"] == 240
    assert saved["coding"]["library"]["counts"] == {"B01": 60}
    assert saved["coding"]["target"]["levels"] == ["T02", "T01"]
    assert saved["target_map_sha256"] == a.digest({"NT": "T02", "secret_target": "T01"})
    assert len(saved["layout_sha"]) == 64
    assert not any(x in json.dumps(saved) for x in ("private", "secret_target", "lab_", "sealed"))
    assert "C6" not in a.plan(saved, False)


def test_mismatch_before_label_access(inputs):
    with pytest.raises(a.Stop, match="layout mismatch"):
        a.read_train(*inputs, saved={"wrong": 1}, labels=True)


def test_masked_labels(inputs):
    # Independent in-memory layout pass with the same guard on all subsequent reads.
    hc, hm, _ = inputs
    layout = a.read_train(*inputs)
    hc["obs"]["_index"].whole = hm["obs"][s1.COL_CLONE].whole = 1
    hm["obs"].allow_label = True
    d = a.read_train(*inputs, saved=layout, labels=True)
    assert d.K0 == 3 and d.null_share == 0.25 and np.all(d.N == 3)
    assert d.target_nt.sum() == 21 and d.X.shape == (60, 2)
    with a.configured(layout, a.plan(layout, False)):
        tune, score = a.split(d, 2)
        assert len(tune) == 12 and a16.structure(d, score)["n_score"] == 48
        checks = a16.checks(d, score, np.ones(len(score)))
        assert set(checks["donor"]) == {"D01", "D02"}
        assert set(checks["target"]) == {"T01", "T02"}


def test_pooling():
    values = ["b"] * 21 + ["a"] * 21 + ["x"] * 5
    ids, table = a.pool(values, "D")
    assert ids[0] != ids[-1] == ids[21] and table["pooled"] == "D01"
    ids, table = a.pool(values + ["y"] * 15, "B")
    assert ids[-1] == ids[-17] and table["counts"]["B03"] == 20
    ids, table = a.pool(["nt"] * 2 + values, "T", reference="nt")
    assert ids[0] == 0 and table["counts"][table["pooled"]] == 5
    assert table["levels"] == ["T04", "T01", "T02", "T03"]


def test_layout_pooled_stage_and_library_ties(monkeypatch):
    monkeypatch.setattr(a, "EXPECTED", 50)
    u = pd.DataFrame(
        dict(
            clone=np.arange(50),
            batch=["b"] * 24 + ["a"] * 21 + ["c"] * 5,
            stage=["x"] * 50,
            target=["NT"] * 50,
        )
    )
    c = pd.DataFrame(
        dict(
            clone=np.repeat(u.clone.to_numpy(), 4),
            species="human",
            lib=["z", "a", "z", "a"] * 24 + ["z"] * 104,
        )
    )
    layout, frame, _ = a.make_layout(u, c)
    assert frame.stage.nunique() == 2 and frame.stage[0] != frame.stage[24] == frame.stage[49]
    assert frame.library[0] == 0 and frame.library[24] == 1
    c.loc[:3, "species"] = "other"
    with pytest.raises(a.Stop, match="species filter"):
        a.make_layout(u, c)
    with pytest.raises(a.Stop, match="pre-species"):
        a.make_layout(u, c.iloc[4:])


def test_c6_c7():
    layout, d = a.synthetic(100, 4, 3, 6, 4)
    donors = np.array([0, 1, 1, 2, 2, 2])
    for group, i in zip(layout["groups"], donors, strict=True):
        group.update(donor=f"d{i}", stage=f"s{i}")
    assert a.plan(layout, True)["C6"] == 250
    with a.configured(layout, a.plan(layout, True)):
        D = a16.design(4, d.X.shape[1], 1.0, False)
        th = D.Bas @ np.random.default_rng(1).normal(size=D.n_free)
        base = a16.weights(D, th, "C1", None)
        delta = a16.weights(D, th, "C6", np.random.default_rng(2)) - base
        expected = np.zeros_like(delta)
        rng = np.random.default_rng(2)
        for take in (slice(1, 3), slice(3, 6)):
            m = take.stop - take.start
            mat = np.empty((m, 4, 4))
            mat[:, D.pl, D.pj] = mat[:, D.pj, D.pl] = rng.normal(0, 0.3, (m, 10))
            H = np.eye(4) - 0.25
            mat = H @ mat @ H
            expected[take, :, D.cf : D.cfl] = mat - mat.mean(axis=0)
        np.testing.assert_allclose(delta, expected, atol=1e-12)
        delta = a16.weights(D, th, "C7", None) - base
        b = np.zeros((6, 4))
        for g, i in enumerate(donors):
            if i:
                b[g] += base[g, :, 3 + i] + base[g, :, 5 + i]
            if g:
                b[g] += base[g, :, 7 + g]
        mean = (b[0] + b[1:3].mean(axis=0) + b[3:].mean(axis=0)) / 3
        np.testing.assert_allclose(delta[:, :, 0], b - mean, atol=1e-12)
        assert not delta[:, :, 1:].any()


def worker(d):
    _, score = a.split(d, 3)
    return (
        a16.design(4, d.X.shape[1], 1.0, False).Q.shape,
        a16.structure(d, score),
        a16.gains16(d, d.lab, score, 1.0, 1.0),
        a16.SETS,
    )


def test_spawn():
    layout, d = a.synthetic(60, 4, 3, 6, 5)
    sets = a.plan(layout, True)
    with ProcessPoolExecutor(
        1,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=a.init_worker,
        initargs=(layout, sets),
    ) as pool:
        shape, structure, gains, got = pool.submit(worker, d).result()
    assert shape == (3, 2) and got == sets and structure["layout_sha"] == "synthetic"
    with a.configured(layout, sets):
        np.testing.assert_allclose(gains, worker(d)[2], atol=1e-10, rtol=0)


@pytest.mark.parametrize(("seconds", "other"), [(0.5, 500), (100.0, 250)])
def test_timing_plan(monkeypatch, seconds, other):
    layout, d = a.synthetic(90, 4, 3, 6, 5)
    tune, score = a.split(d, 3)
    layout = a.with_groups(layout, d, score)
    times = iter([0.0, seconds * 20])
    monkeypatch.setattr(a, "perf_counter", lambda: next(times))
    monkeypatch.setattr(a, "gibbs_seconds", lambda *_: 2.0)
    monkeypatch.setattr(a.subprocess, "check_output", lambda *args, **kw: "synthetic")

    def mapper(fn, jobs):
        if fn is a.shuffle:
            return [(0.0, [4] * 5) for _ in jobs]
        assert fn is a16.fold
        return [(4, (0.0, 0.0), np.arange(len(d.N))) for _ in jobs]

    with a.configured(layout, a.plan(layout, False)):
        out = a.analyse(layout, d, tune, score, mapper, 4)
    assert out["sets"] == {"C1": 1000, "mixing": 100, **{f"C{i}": other for i in range(2, 8)}}
    assert out["timing"]["wall_4100"] == (seconds + 0.5) * 4100 / a.RUNNERS
    assert out["checks"]["same_lambda"]["n"] == len(score)
    assert "animal" not in json.dumps(out, allow_nan=False)


def test_signal():
    result = a.signal_test()
    assert result["null_G"] < 0.02 and result["planted_G"] > 0


def test_scoring_groups_only_and_pool_check():
    layout, d = a.synthetic(300, 3, 2, 5, 3)
    score = np.flatnonzero(d.group != 4)
    part = a.with_groups(layout, d, score)
    assert part["score_groups"] == [0, 1, 2, 3]
    with a.configured(layout, a.plan(layout, False)):
        D = a.a16.design(3, d.X.shape[1], 1.0, False)
        th = np.random.default_rng(1).normal(size=D.n_params)
        base = a.weights(part, D, th, "C1", np.random.default_rng(2))
        c6 = a.weights(part, D, th, "C6", np.random.default_rng(2)) - base
        c7 = a.weights(part, D, th, "C7", np.random.default_rng(2)) - base
    assert np.allclose(c6[[0, 2]].sum(axis=0), 0) and np.allclose(c6[4], 0)
    assert np.abs(c6[0]).max() > 0
    assert np.allclose(c7[:4].sum(axis=0), 0)
    single = dict(layout, score_groups=[0, 1])
    assert "C6" in a.plan(part, False) and "C6" not in a.plan(single, False)
    layout["coding"]["donor"]["pooled"] = "d1"
    g = np.where(d.animal == 1, 5.0, 1.0)
    out = a.checks(layout, d, np.arange(len(d.N)), g)["without_pool"]
    assert out == dict(n=int((d.animal == 0).sum()), G=1.0)
