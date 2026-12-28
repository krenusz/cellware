"""A21 synthetic contract."""

import sys
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pytest
from scipy.special import gammaln

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import lead1216_a21 as a  # noqa: E402


@pytest.fixture
def example():
    rng = np.random.default_rng(8)
    n = 4
    x = np.array([[1.0, 0.2]])
    b = rng.normal(size=(2, 3))
    lp = np.log(rng.dirichlet(np.ones(11), size=3))
    j = rng.normal(size=11)
    y = np.array(
        [np.bincount(k, minlength=11) for k in combinations_with_replacement(range(11), n)]
    )
    y = y.astype(int)
    weight = np.exp(
        y @ lp.T - gammaln(y + 1).sum(1, keepdims=True) + ((y * (y - 1)) @ j / 6)[:, None]
    )
    mass = weight @ np.exp(x @ b).ravel()
    return x, y, (b, lp, j), weight, mass / mass.sum()


def test_exact(example):
    x, y, model, weight, p = example
    _, lp, j = model
    z, mu, d = a.moments((4,), lp, j)
    np.testing.assert_allclose(np.exp(z[0]), weight.sum(0))
    w = weight.T / weight.sum(0)[:, None]
    np.testing.assert_allclose(mu[0], w @ y)
    np.testing.assert_allclose(d[0], w @ (y * (y - 1) / 6))
    z2, e = a.exact(4, lp, j)
    np.testing.assert_allclose(z2, z[0])
    np.testing.assert_allclose(e[:, :11], mu[0])
    pairs = a.a20.pair_stat(y, np.full(len(y), 4))
    np.testing.assert_allclose(e[:, 11:77], w @ pairs * 3)
    tri = np.zeros((len(y), 286))
    lookup = {tuple(v): i for i, v in enumerate(a.TRI.T)}
    for row, counts in enumerate(y):
        cells = np.repeat(np.arange(11), counts)
        for i in range(4):
            tri[row, lookup[tuple(np.delete(cells, i))]] += 1
    np.testing.assert_array_equal(a.triples(y), tri)
    np.testing.assert_allclose(e[:, 77:], w @ tri)
    s, t = a.scores(np.repeat(x, len(y), axis=0), y, model)
    assert np.max(abs(p @ np.column_stack((s, t)))) < 1e-12


def test_emission_scores_match_finite_differences(example):
    """Per clone, with emissions as softmax logits, as in the likelihood."""
    x, y, (b, lp, j), _, _ = example
    y = y[::97]
    x = np.repeat(x, len(y), axis=0)

    def ll(logits):
        q = a.log_softmax(logits, axis=1)
        z = a.moments((4,), q, j)[0]
        return a.logsumexp(x @ b + y @ q.T, axis=1) - a.logsumexp(x @ b + z, axis=1)

    s, _ = a.scores(x, y, (b, lp, j))
    em = s[:, 4:37].reshape(len(y), 3, 11)
    for c in range(3):
        for k in range(11):
            step = np.zeros_like(lp)
            step[c, k] = 1e-5
            want = (ll(lp + step) - ll(lp - step)) / 2e-5
            np.testing.assert_allclose(em[:, c, k], want, atol=1e-7)


def test_sampler(example):
    x, y, model, _, p = example
    size = 60000
    draws = a.sample(
        np.repeat(x, size, axis=0), np.full(size, 4), model, np.random.default_rng(111)
    )
    assert (draws.sum(1) == 4).all()
    code = 5 ** np.arange(11, dtype=np.int64)
    order = np.argsort(y @ code)
    ids = np.searchsorted(y[order] @ code, draws @ code)
    obs = np.bincount(ids, minlength=len(y)) / size
    assert np.all(abs(obs - p[order]) < 6 * np.sqrt(p[order] * (1 - p[order]) / size) + 3 / size)


def check_grad(fun, v):
    eps = 1e-5
    numeric = [(fun(v + d)[0] - fun(v - d)[0]) / (2 * eps) for d in eps * np.eye(len(v))]
    np.testing.assert_allclose(numeric, fun(v)[1], rtol=1e-5, atol=1e-7)


def test_gradients():
    rng = np.random.default_rng(7)
    x = np.column_stack((np.ones(24), rng.integers(0, 2, 24)))
    y = np.array([rng.multinomial(n, np.ones(11) / 11) for n in [3, 4, 7] * 8])
    x[-1], y[-1] = x[0], y[0]
    fit = a.Fit(x, y)
    check_grad(lambda v: fit.loss(v, 3), rng.normal(size=3 * 13 + 11))
    r = rng.normal(size=(70, 286))
    check_grad(lambda v: a.cubic(v, r.sum(0), r.T @ r), rng.normal(size=11))


def test_shape():
    v = np.r_[1.0, -1.0, 1.0, -1.0, np.zeros(7)]
    target = v[a.TRI].prod(axis=0)
    residual = np.vstack([np.eye(286), -np.eye(286)]) + 0.002 * target
    _, best = a.search(residual, v != 0)
    assert best @ v / np.linalg.norm(v) > 0.99
    assert (best[v == 0] == 0).all()


@pytest.mark.parametrize("w", a.WORLDS)
def test_failure(w):
    assert a.decision(w, None, []) == (None, w == "W0a")
    assert a.decision(w, 1.0, [0.0] * 38 + [None]) == (None, w == "W0a")
    assert a.decision(w, 1.0, [0.0] * 38 + [1.0]) == (0.05, True)
    assert not a.decision(w, 1.0, [0.0] * 37 + [1.0, 1.0])[1]


@pytest.mark.parametrize("fp,hits,passed", [(3, 11, True), (4, 11, False), (3, 10, False)])
def test_collect(monkeypatch, fp, hits, passed):
    rows = {}
    monkeypatch.setattr(a.a19, "read", rows.__getitem__)
    monkeypatch.setattr(a.a19, "save", rows.__setitem__)
    for w in a.WORLDS:
        for i in range(20):
            failed = i == 0 if w == "W0a" else i == 19
            t = float(i < (fp if w == "W0a" else hits))
            vals = [0.0] * 39
            if failed:
                vals[13] = None
            p, call = a.decision(w, t, vals)
            rows[a.OUT / f"{w}_{i}.json"] = dict(
                world=w, index=i, T=t, null_T=vals, p=p, call=call, failures=[14] if failed else []
            )
    a.collect()
    report = rows[a.OUT / "summary.json"]
    assert report["passed"] is passed
    assert report["counts"] == {"W0a": fp, "W1": hits}
    assert report["failed_sets"] == {"W0a": 1, "W1": 1}
    del rows[a.OUT / "W1_0.json"]
    with pytest.raises(KeyError):
        a.collect()


def test_parallel_bootstrap_contract(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    out = {}
    seeds = []
    d = SimpleNamespace(N=np.full(3, 3))
    monkeypatch.setattr(a, "OUT", Path("unused"))
    monkeypatch.setattr(a, "layout", lambda: (d, None))
    monkeypatch.setattr(a.a20, "table", lambda *args: None)
    monkeypatch.setattr(a, "sample", lambda *args: None)

    def fit(x, y, seed):
        seeds.append(seed)
        if seed[-1] == 9:
            raise RuntimeError
        return 1.0, (None, np.zeros((4, 11)), None)

    monkeypatch.setattr(a, "procedure", fit)
    monkeypatch.setattr(a, "ProcessPoolExecutor", lambda n: nullcontext(SimpleNamespace(map=map)))
    monkeypatch.setattr(a.a19, "save", out.__setitem__)
    a.run("W1", 3, 4)
    row = out[a.OUT / "W1_3.json"]
    assert row["C"] == 4 and row["null_C"].count(4) == 38
    assert len(row["null_T"]) == 39 and row["failures"] == [9] and not row["call"]
    assert seeds == [(1, 3, j) for j in range(40)]


def test_convergence_and_best(monkeypatch):
    from types import SimpleNamespace

    def fake(fun, v, **kwargs):
        return SimpleNamespace(
            success=v != 1, fun=v, x=np.array([v]), jac=np.array([np.inf if v == 2 else 0.0])
        )

    monkeypatch.setattr(a, "minimize", fake)
    with pytest.raises(RuntimeError):
        a.optimize(None, [1, 2, np.nan])
    assert a.optimize(None, [5, 1, 4, 2, 7]).fun == 4


def test_a19_normaliser():
    lp = np.log(a.a20.theta())
    sizes = (3, 8, 16, 32)
    z, _, _ = a.moments(sizes, lp, np.full(11, a.a20.J))
    for n, row in zip(sizes, z, strict=True):
        expected = a.a19.partition(n, a.a20.R, a.a20.J, 0.0)[0]
        np.testing.assert_allclose(np.exp(row), expected, rtol=1e-11, atol=0)


def test_sweep():
    sweep = a.OUT.parents[2] / "sweeps/lead1216_a21_2026_12_28.txt"
    lines = sweep.read_text(encoding="utf8").splitlines()
    assert len(lines) == 40
    for k, line in enumerate(lines):
        assert "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1" in line
        assert line.endswith(f"lead1216_a21.py run {list(a.WORLDS)[k // 20]} {k % 20} --workers 4")
