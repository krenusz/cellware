"""LEAD-1216 Amendment 12 script: synthetic checks only (no data; made-up layout)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import lead1216_a12 as a12  # noqa: E402
import lead1216_core as lc  # noqa: E402


@pytest.fixture(scope="module")
def lay(tmp_path_factory):
    p = tmp_path_factory.mktemp("a12") / "layout.tsv"
    a12.standin(p)
    return a12.Layout(p)


@pytest.fixture(scope="module")
def small(lay):
    """One N2 set and its first training fold."""
    lab = a12.simulate(lay, "N2", 5, sweeps=30)
    cl = lc.Clones(lay.cc, lab, lay.X, a12.K0)
    f = lc.folds(np.arange(cl.nc), 5, 0)
    return cl, a12.fold_data(cl, np.concatenate(f[1:]), f[0], lay.animal)


def test_layout_matches_count_table(lay):
    M = np.hstack([np.ones((len(lay.N), 1)), lay.X, np.log(lay.N)[:, None]])
    assert len(lay.N) == 555 and M.shape[1] == 16 and np.linalg.matrix_rank(M) == 11


def test_offsets_sum_to_zero_both_ways_and_count():
    D = a12.AnimalDesign(6, 12, 1.0, 1.0)
    assert D.n_off == 45
    rng = np.random.default_rng(0)
    th = D.Bas @ rng.normal(size=D.n_free)
    J = np.array([D.animal_theta(th, a)[D.J0 : D.Jp0] - th[D.J0 : D.Jp0] for a in range(4)])
    assert np.allclose(J.sum(0), 0) and np.abs(J).max() > 0.1
    full = np.zeros((4, 6, 6))
    for s, (a, b) in enumerate(D.pairs):
        full[:, a, b] = full[:, b, a] = J[:, s]
    assert np.allclose(full.sum(2), 0)
    assert np.allclose(D.Bas @ D.phi(th), th)


def test_penalty_is_frobenius_norm_of_the_offsets():
    lam, lo = 2.0, 7.0
    D = a12.AnimalDesign(5, 3, lam, lo)
    v = np.zeros(D.n_free)
    v[-D.n_off :] = np.random.default_rng(1).normal(size=D.n_off)
    th = D.Bas @ v
    tot = 0.0
    for a in range(4):
        d = D.animal_theta(th, a)[D.J0 : D.Jp0]
        tot += sum(x * x * (1 if p == q else 2) for x, (p, q) in zip(d, D.pairs, strict=False))
    assert np.isclose(lam / 2 * v @ v, lo / 2 * tot)


def test_extended_logp_equals_registered_logp_per_animal(small):
    _, (D0, K, Z, y, an, *_) = small
    D = a12.AnimalDesign(K, D0.p, 1.0, 3.0)
    th = D.Bas @ np.random.default_rng(2).normal(size=D.n_free)
    new = lc.logp(D, th, D.extend(Z, an), y)
    for a in range(4):
        m = an == a
        assert np.allclose(new[m], lc.logp(D0, D.animal_theta(th, a), Z[m], y[m]))


def test_huge_penalty_gives_the_registered_model(small):
    _, (D0, K, Z, y, an, *_) = small
    D = a12.AnimalDesign(K, D0.p, 1.0, 1e10)
    for three in (False, True):
        t0, t1 = lc.fit(D0, Z, y, 1.0, three), lc.fit(D, D.extend(Z, an), y, 1.0, three)
        assert np.abs(t1[D.base_params :]).max() < 1e-4
        assert np.abs(lc.logp(D0, t0, Z, y) - lc.logp(D, t1, D.extend(Z, an), y)).max() < 5e-3


def test_common_model_equals_registered_crossfit(lay, small):
    cl, _ = small
    ids = np.arange(cl.nc)
    g = a12.gains(cl, lay.animal, 1.0, "common", lc.folds(ids, 5, 0), [])
    assert np.array_equal(g, lc.crossfit_gain(cl, ids, 1.0, 1.0, seed=0))


def test_column_order_does_not_matter(lay, small):
    cl, _ = small
    fo = lc.folds(np.arange(cl.nc), 5, 0)
    perm = np.random.default_rng(3).permutation(cl.X.shape[1])
    c2 = lc.Clones(cl.cc, cl.lab, cl.X[:, perm], cl.K0)
    g1 = a12.gains(cl, lay.animal, 1.0, "animal", fo, [])
    g2 = a12.gains(c2, lay.animal, 1.0, "animal", fo, [])
    assert abs(g1.mean() - g2.mean()) < 0.05 * g1.std(ddof=1) / np.sqrt(len(g1))


def test_zero_offsets_match_the_single_group_sampler(lay, monkeypatch):
    monkeypatch.setitem(a12.ARMS, "N0", dict(a12.ARMS["N0"], h=0.0))
    got = a12.simulate(lay, "N0", 9, sweeps=20)
    rng = np.random.default_rng(9)
    D = lc.Design(a12.K0, lay.X.shape[1])
    th, off, _ = a12.truth(D, "N0", rng)
    assert not off.any()
    L, _ = lc.gibbs(
        D,
        D.B(th)[None],
        np.zeros(len(lay.N), int),
        lay.N,
        lay.X,
        rng,
        20,
        lc.init_labels(lay.N, a12.K0, rng, "uniform"),
    )
    assert np.array_equal(got, L[np.arange(L.shape[1])[None, :] < lay.N[:, None]])


@pytest.mark.parametrize("arm", list(a12.ARMS))
def test_generator_arms(arm):
    D, a = lc.Design(a12.K0, 14), a12.ARMS[arm]
    th, off, ths = a12.truth(D, arm, np.random.default_rng(4))
    assert np.allclose(off.sum(0), 0) and all(np.allclose(D.project(t), t) for t in ths)
    assert bool(np.abs(th[D.W0 :]).max() > 0) == bool(a["W"])
    assert bool(np.abs(off[:, D.J0 : D.Jp0]).max() > 0) == bool(a["J"])
    assert bool(np.abs(off[:, D.Jp0 : D.W0]).max() > 0) == bool(a["Jp"])
    assert not off[:, D.W0 :].any()  # W is never animal-specific
    assert np.allclose(ths[0], ths[1]) == (not a["lib"])


def test_penalty_choice_ties_favour_the_larger():
    assert a12.choose_penalty([[1.0, 2.0, 2.0], None])[0] == 10.0
    assert a12.choose_penalty([[3.0, 2.0, 2.0]])[0] == 0.1


def _rows(n, rej, fail):
    r = [{"failed": i < fail, "reject": None if i < fail else i < fail + rej} for i in range(n)]
    return [{"set": i, "common": x, "animal": x} for i, x in enumerate(r)]


def test_verdict_rules():
    v = lambda *a: a12.verdict(*a)["status"]  # noqa: E731
    assert v("N1", _rows(2000, 100, 0), True) == "pass"
    assert v("N1", _rows(2000, 101, 0), True) == "fail"
    assert v("N1", _rows(2000, 81, 20), True) == "fail"  # failed sets count as false positives
    assert v("N1", _rows(2000, 80, 20), True) == "pass"
    assert v("N1", _rows(2000, 0, 21), True) == "fail"
    assert v("N1", _rows(1000, 101, 0), True) == "fail"  # stopped early, cannot pass any more
    assert v("N1", _rows(1000, 10, 0), True) == "no result"
    assert v("N1", _rows(2000, 10, 0), None) == "no result"
    assert v("N1", _rows(2000, 10, 0), False) == "fail"
    assert v("P1", _rows(500, 400, 5), True) == "pass"
    assert v("P1", _rows(500, 400, 6), True) == "fail"
    with pytest.raises(SystemExit):
        a12.verdict("N1", _rows(10, 0, 0) * 2, True)


def test_failed_fit_is_recorded(lay, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no convergence")

    monkeypatch.setattr(lc, "fit", boom)
    lab = np.arange(int(lay.N.sum())) % 6
    lab[(lay.animal[lay.cc] == 0) & (lab == 1)] = 0  # label 1 never in E60
    r = a12.analyse(lay, lab, 1.0)
    assert r["common"]["failed"] and r["animal"]["failed"] and r["animal"]["reject"] is None
    for m in ("common", "animal"):  # the failing fold still lists its absent labels
        assert [0, "E60", [1]] in r[m]["absent"]


def test_formal_steps_refuse_the_made_up_layout(tmp_path):
    p = tmp_path / "l.tsv"
    a12.standin(p)
    with pytest.raises(SystemExit, match="refused"):
        a12.main(["penalty", str(p), str(tmp_path / "o.json")])


def test_absent_labels_are_listed_by_fold_and_animal(lay):
    lab = a12.simulate(lay, "N1", 5, sweeps=30)
    lab[(lay.animal[lay.cc] == 0) & (lab == 1)] = 0  # label 1 never in E60
    r = a12.analyse(lay, lab, 1.0)
    for m in ("common", "animal"):
        got = [x[0] for x in r[m]["absent"] if x[1] == "E60" and 1 in x[2]]
        assert got == [0, 1, 2, 3, 4]
    assert a12.verdict("N1", [], None)["animal"]["rate"] is None


def _runner(calls, bad_from, key):
    def f(args):
        calls.append(len(args))
        x = [
            {"failed": key == "failed" and a[2] >= bad_from, "reject": key == "reject"}
            for a in args
        ]
        return [{"set": a[2], "common": y, "animal": y} for a, y in zip(args, x, strict=True)]

    return f


@pytest.mark.parametrize(
    ("arm", "key", "bad_from", "blocks"),
    [
        ("N1", "reject", 0, 2),
        ("N1", "failed", 100, 2),
        ("P1", "reject", 0, 5),
        ("P1", "failed", 200, 3),
        ("N1", "none", 0, 20),
    ],
)
def test_arm_stops_once_it_cannot_pass(arm, key, bad_from, blocks):
    calls = []
    rows = a12.run_arm(None, arm, 1.0, _runner(calls, bad_from, key))
    assert len(calls) == blocks and [r["set"] for r in rows] == list(range(100 * blocks))


@pytest.mark.parametrize(
    ("pilot_arm", "ok", "runs"), [("N1", True, True), ("N1", False, False), ("N2", True, False)]
)
def test_arm_needs_its_own_passing_pilot(tmp_path, monkeypatch, pilot_arm, ok, runs):
    p = tmp_path / "l.tsv"
    a12.standin(p)
    monkeypatch.setattr(a12, "LAYOUT_SHA256", a12.Layout(p).sha)
    monkeypatch.setattr(a12, "run_arm", lambda *a: [])
    _, head = a12.formal(p)
    pen, pil, out = (str(tmp_path / f"{n}.json") for n in ("pen", "pil", "out"))
    a12.save(pen, dict(head, step="penalty", status="ok", lam_off=1.0))
    a12.save(pil, dict(head, step="pilot", arm=pilot_arm, gate={"pass": ok}))
    args = ["arm", str(p), pen, pil, "N1", out]
    if runs:
        a12.main(args)
        assert os.path.exists(out)
    else:
        with pytest.raises(SystemExit, match="refused"):
            a12.main(args)


def test_power_difference():
    r = {"P1": {"animal": {"rate": 0.5}, "common": {"rate": 0.75}}, "N1": {}}
    assert a12.power_difference(r) == {"P1": -0.25}
