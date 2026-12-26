"""Synthetic A18 checks only."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import lead1216_a18 as a  # noqa: E402
from lead1216_a18 import a16, a17, lc  # noqa: E402


def test_omission_keeps_folds_and_baselines():
    layout, d = a17.synthetic(140, 4, 8, 16, 5)
    small, sub, folds = a.omit(layout, d, "d2")
    keep = np.flatnonzero(d.animal != 2)
    np.testing.assert_array_equal(sub.X, d.X[keep])
    np.testing.assert_array_equal(a17.group_codes(small)[sub.group, 1], sub.animal)
    original = a16.splits(np.arange(len(d.N)))
    for (tr, te), (u, v) in zip(original, folds, strict=True):
        np.testing.assert_array_equal(keep[u], tr[d.animal[tr] != 2])
        np.testing.assert_array_equal(keep[v], te[d.animal[te] != 2])
    with a.configured(small, "F1_d2", folds):
        assert a16.design(4, sub.X.shape[1], 1.0, False).Q.shape == (7, 6)
        assert a16.splits(np.arange(len(keep))) is folds
        got = a.observed(sub)
    assert got["n"] == len(keep)


def test_equal_bands():
    layout, d = a17.synthetic(80, 4, 3, 6, 4)
    with a.configured(layout, "F2"):
        D = a16.design(4, d.X.shape[1], 1.0, False)
        sizes = np.array([3, 4, 5, 6, 9, 10, 14])
        donors = np.arange(len(sizes)) % 3
        rng = np.random.default_rng(10)
        th = D.Bas @ rng.normal(size=D.n_free)
        base = a.a12.AnimalDesign(4, D.p, 1.0, 10.0)
        pairs = len(D.pairs)
        for start in D.starts[1:]:
            th[start : start + pairs] = th[D.J0 : D.Jp0]
        ref = th[: base.n_params].copy()
        ref[D.Jp0 : D.W0] = 0
        Z = D.features(
            np.array([rng.multinomial(n - 1, [0.25] * 4) for n in sizes]), sizes, d.X[: len(sizes)]
        )
        np.testing.assert_allclose(
            D.extend(Z, donors) @ D.B(th).T, base.extend(Z, donors) @ base.B(ref).T, atol=1e-12
        )
        B = a.band_weights(layout, D, th, "C1", None)
        want = np.repeat(a17.weights(layout, base, ref, "C1", None), 4, axis=0)
        np.testing.assert_allclose(B, want, atol=1e-12)
        np.testing.assert_array_equal(a.band(sizes), [0, 1, 1, 2, 2, 3, 3])


def test_band_sampling():
    layout, d = a17.synthetic(800, 3, 2, 2, 3)
    N = np.repeat([3, 4, 6, 10], 200)
    d = d._replace(N=N, cc=np.repeat(np.arange(len(N)), N))
    with a.configured(layout, "F2"):
        D = a16.design(3, d.X.shape[1], 1.0, False)
        th = np.zeros(D.n_params)
        m = np.eye(3) - 1 / 3
        for start, scale in zip(D.starts, [8, 0, 8, 0], strict=True):
            th[start : start + 6] = scale * m[D.pl, D.pj]
        B = a16.weights(D, th, "C1", None)
        rng = np.random.default_rng(3)
        L, _ = a17.gibbs_m2(
            D, B, 4 * d.group + a.band(N), N, d.X, rng, 60, lc.init_labels(N, 3, rng, "uniform")
        )
    match = (L[:, 0] == L[:, 1]).reshape(4, -1).mean(axis=1)
    assert min(match[::2]) > 0.85 and max(match[1::2]) < 0.45


def test_conditional_enumeration():
    x = np.array([[1.0, 0.3], [1.0, -0.2]])
    beta = np.array([[0.1, 0.2], [0.7, -0.5]])
    p = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
    labels = [[1, 0, 2, 2], [0, 0, 1]]
    y = np.array([np.bincount(v, minlength=3) for v in labels])
    expected = []
    for row, cells in zip(x, labels, strict=True):
        logs = []
        for i, code in enumerate(cells):
            w = np.exp(row @ beta)
            for j, other in enumerate(cells):
                if j != i:
                    w *= p[:, other]
            mass = sum(w[c] * p[c, code] for c in range(2))
            logs.append(np.log(mass / w.sum()))
        expected.append(np.mean(logs))
    np.testing.assert_allclose(a.conditional(x, y, (beta, p)), expected, atol=1e-12)


def test_class_model_sees_merged_labels(monkeypatch):
    # Splitting one rare label into two must not change the class model's score.
    rng = np.random.default_rng(5)
    y = rng.multinomial(5, [0.5, 0.5], size=100).astype(float)
    x = np.ones((100, 2))
    y[0], y[1] = [3, 2], [2, 3]
    fine = np.column_stack((y, np.zeros((100, 2))))
    fine[0], fine[1] = [3, 0, 2, 0], [2, 0, 1, 2]
    merged = np.column_stack((y, np.zeros(100)))
    merged[0], merged[1] = [3, 0, 2], [2, 0, 3]
    tr, te = np.arange(50), np.arange(50, 100)
    monkeypatch.setattr(a16, "rare_map16", lambda _cc, K: (np.minimum(np.arange(K), 2), 3))
    got = [a.class_fold((x, v, tr, te, 2, 1, 0)) for v in (fine, merged)]
    np.testing.assert_allclose(*got, atol=1e-12)


def test_eight_donor_report_in_pool(monkeypatch):
    layout, d = a17.synthetic(160, 4, 8, 16, 5)
    monkeypatch.setattr(a, "choose", lambda *_: (2, {2: 0.0}))
    with a.ProcessPoolExecutor(2, initializer=a.init_worker, initargs=(layout, "F0", None)) as pool:
        out = a.class_report(d, d, pool.map)
    assert out["C"] == 2 and list(out["scores"]) == ["2"]
    assert np.isfinite(out["scores"]["2"]["Delta"])


def test_em_monotonic():
    _, d = a17.synthetic(50, 4, 3, 3, 4)
    trace = []
    a.em(*a.matrices(d), 3, 14, trace)
    assert len(trace) > 2 and np.all(np.diff(trace) >= -1e-9)


def fixed(n, size):
    layout, d = a17.synthetic(n, 3, 3, 6, 3)
    ids = np.arange(n)
    N = np.full(n, size)
    d = d._replace(N=N, n_all=N, cc=np.repeat(ids, size), X=np.zeros_like(d.X))
    return layout, d


def test_three_classes():
    layout, d = fixed(300, 12)
    # Draw independent cells conditional on the planted class.
    prob = np.array([[0.8, 0.2, 0], [0, 0.8, 0.2], [0.2, 0, 0.8]])
    model = np.zeros((d.X.shape[1] + 2, 3)), prob
    d = d._replace(lab=a.draw_classes(d, model, np.random.default_rng(17)))
    C, scores = a.choose(d)
    assert 2 <= C <= 4, list(scores.values())
    sub, model = a.generator(d, "F3_C", C)
    with a.configured(layout, "F3_C"):
        draws = [a.simulate((sub, model, "F3_C", i))[1] for i in range(5)]
    assert np.mean(draws) > 0


def test_three_way_signal():
    layout, d = fixed(300, 3)
    rng = np.random.default_rng(16)
    D = lc.Design(3, d.X.shape[1])
    th = np.zeros(D.n_params)
    th[D.W0 :] = [12.0 if sum(t) % 3 == 0 else -6.0 for t in D.triples]
    init = rng.integers(3, size=(300, 3))
    L, _ = lc.gibbs(D, D.B(th)[None], d.group * 0, d.N, d.X, rng, 10, init)
    d = d._replace(lab=L.ravel())
    sub, model = a.generator(d, "F3_5", 5)
    with a.configured(layout, "F3_5"):
        t = a.observed(d)["t"]
        vals = [a.simulate((sub, model, "F3_5", i))[0] for i in range(20)]
    assert a.upper(np.array(vals, float), t) < 0.05


@pytest.fixture
def records():
    meta = dict(layout_sha="synthetic", lam2=1.0, lam3=1.0)
    main = dict(t=1.0, G=0.2)
    real = dict(
        meta,
        check="real",
        A17=main,
        F1=dict.fromkeys(a.OMISSIONS, main),
        F2=dict(t=1.0, G=-0.2),
        F3=dict(C=3, scores={"3": dict(Delta=0.0), "5": {}}),
    )
    rows = [
        real,
        dict(meta, check="F0", start=0, stop=200, sets=200, failed=0, t=[[0.0] * 4] * 200),
    ]
    for key in ["F3_C", "F3_5", *a.OMISSIONS, "F2"]:
        r = dict(
            meta,
            check=key,
            start=0,
            stop=500,
            sets=500,
            failed=0,
            real_sha=a.real_key(real),
            t=[0.0] * 500,
        )
        if key.startswith("F3"):
            r["C"] = 3 if key == "F3_C" else 5
        rows.append(r)
    return rows, meta, main


def test_readings(records):
    rows, meta, main = records
    assert a.summarise(*records)["stands"]
    rows[-1]["t"] = [1.0] * 500
    rows[4]["t"] = [1.0] * 500
    out = a.summarise(*records)
    assert not out["stands"] and out["F1"]["lost"] == ["D01"]
    assert out["F2"]["sign"] == -1 and out["F2"]["p"] == 1
    rows[2]["t"] = [1.0] * 500
    assert "enough" in a.summarise(*records)["F3"]["reading"]
    rows[0]["F3"]["scores"]["3"]["Delta"] = 0.01
    for r in rows[2:]:
        r["real_sha"] = a.real_key(rows[0])
    assert a.summarise(*records)["F3"]["reading"] == "inconclusive"
    out = a.summarise(rows[1:2], meta, main)
    assert out["F0"]["passed"] and "F3" not in out
    rows[1]["t"] = [[0.0, 0.0, -1.0, 0.0]] * 200
    out = a.summarise(rows[1:2], meta, main)
    assert not out["F0"]["passed"] and "F3" not in out
    rows[1]["t"] = [[1.0] * 4] * 200
    assert not a.summarise(*records)["F0"]["passed"]


def test_incomplete_and_overlap(records):
    rows, meta, main = records
    with pytest.raises(a.Stop, match="incomplete"):
        a.summarise(rows[:-1], meta, main)
    with pytest.raises(a.Stop, match="overlapping"):
        a.summarise(rows + [rows[2]], meta, main)
    rows[2]["lam3"] = 0.1
    with pytest.raises(a.Stop, match="incompatible"):
        a.summarise(*records)


def test_offline_summary_files(records, tmp_path, monkeypatch):
    rows, meta, main = records
    layout = dict(layout_sha="synthetic", coding={"donor": {"levels": list(a.DONORS)}})
    main = dict(main, **meta)
    inputs = {"layout": layout, "main": main}
    monkeypatch.setattr(a17, "committed", inputs.__getitem__)
    monkeypatch.setattr(a17, "load", lambda *_args, **_kwargs: pytest.fail("unexpected load"))
    frozen = a.metadata(layout, main)
    for r in rows:
        path = tmp_path / (r["check"] + ".json")
        path.write_text(json.dumps(r | frozen), encoding="utf-8")
    assert a.run("summarise", "layout", "main", tmp_path)["stands"]
    rows[1]["t"] = [[1.0] * 4] * 200
    (tmp_path / "F0.json").write_text(json.dumps(rows[1] | frozen), encoding="utf-8")
    out = a.run("summarise", "layout", "main", tmp_path)
    assert not {"F1", "F2", "F3", "stands"}.intersection(out)
