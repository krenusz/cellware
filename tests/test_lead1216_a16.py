"""Amendment 16, invented inputs only."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import lead1216_a16 as a  # noqa: E402
from lead1216_a16 import a12, lc, tt  # noqa: E402


def test_tables(monkeypatch):
    units = pd.DataFrame(
        dict(
            clone=["key_z", "key_b", "key_a"],
            n=[5, 3, 4],
            batch=["E60#16-F"] * 3,
            stage=["E60"] * 3,
            target=["private", "AAA", "NTC"],
            guide=["guide"] * 3,
        )
    )
    cells = pd.DataFrame(
        dict(
            clone=np.repeat(units.clone.to_numpy(), units.n),
            lib=["library"] * 12,
            cdonor="donor",
            cstage="stage",
            label=[
                "zzz",
                "aaa",
                None,
                "bbb",
                np.nan,
                "",
                "gone",
                "gone",
                "bbb",
                "bbb",
                "aaa",
                "aaa",
            ],
        )
    )
    saved = tt.tables(units, cells)
    layout = tt.layout_rows(units, cells, saved)
    raw = layout.to_csv(sep="\t", index=False, lineterminator="\n").encode()
    with pytest.raises(ValueError, match="layout"):
        a.from_tables(units, cells, saved)
    monkeypatch.setattr(a12, "LAYOUT_SHA256", hashlib.sha256(raw).hexdigest())
    d = a.from_tables(units, cells, saved)
    assert d.N.tolist() == [4, 3] and d.n_all.tolist() == [4, 5] and d.null_share == 0.25
    assert d.lab.tolist() == [1, 1, 0, 0, 2, 0, 1] and d.cc.tolist() == [0] * 4 + [1] * 3
    assert d.target_nt.tolist() == [True, False] and d.group.tolist() == [0, 0]
    want = np.zeros((2, 14))
    want[1, 1] = 1  # AAA lost all its clones but still owns column 0.
    np.testing.assert_array_equal(d.X, want)
    s = a.structure(d, np.arange(2))
    assert s["cells"] == {"L01": 3, "L02": 3, "L03": 1}
    report = json.dumps(s | a.checks(d, np.arange(2), np.array([0.1, 0.2])))
    assert all(word not in report for word in ("key_", "private", "aaa", "bbb", "zzz", "gone"))
    saved["b_donor_x_majlib_x_target"][0]["clones"] = 9
    with pytest.raises(AssertionError):
        a.from_tables(units, cells, saved)


@pytest.mark.parametrize(
    ("counts", "mapping"),
    [
        ([1, 2, 97], [0, 1, 2]),
        ([0, 50, 25, 25], [1, 0, 1, 2]),
        ([20, 0, 50, 30, 0], [0, 0, 1, 2, 0]),
        ([99, 100, 100, 1, 0], [0, 1, 2, 3, 3]),
        ([99, 100, 100, 1], [0, 1, 2, 3]),
        ([1, 1, 100, 100], [2, 2, 0, 1]),
    ],
)
def test_rare(counts, mapping):
    m, k = a.rare_map16(np.repeat(np.arange(len(counts)), counts), len(counts))
    assert m.tolist() == mapping and k == len(set(mapping))
    with pytest.raises(a12.FoldProblem):
        a.rare_map16(np.array([0, 1]), 4)


@pytest.fixture
def d():
    rng = np.random.default_rng(9)
    ids = np.arange(60)
    n = rng.integers(3, 8, len(ids))
    group = ids % 5
    an = a.GROUP_AN[group]
    lib = np.array([0, 1, 3, 2, 4])[group]
    target = ids % 6
    return a.Data(
        n,
        an,
        group,
        a.covariates(an, lib, target),
        np.repeat(ids, n),
        rng.integers(4, size=n.sum()),
        4,
        target == 0,
        n,
        0.0,
    )


def test_drop_jp(d):
    full, D = [a.design(4, 14, 0.2, drop) for drop in (False, True)]
    assert D is a.design(4, 14, 0.2, True)
    th = full.Bas @ np.random.default_rng(5).normal(size=full.n_free)
    projected = D.project(th)
    assert not projected[D.Jp0 : D.W0].any()
    th[D.Jp0 : D.W0] = 0
    np.testing.assert_allclose(full.B(th), D.B(projected), atol=1e-12)
    _, ts, _, _, _ = a.fit_pair(d, d.lab, np.arange(len(d.N)), 0.2, 2.0, True)
    assert all(not t[D.Jp0 : D.W0].any() for t in ts)
    assert np.any(ts[1][D.nh - 1 : D.J0 : D.nh])


def test_reference(d):
    cl = lc.Clones(d.cc, d.lab, d.X, d.K0)
    tune, score = a.split(d)
    ref = a12.gains(cl, d.animal, 10.0, "animal", lc.folds(score, 5, 0), [])[score]
    got = a.gains16(d, d.lab, score, 1.0, 1.0)
    assert got.shape == (len(score),)
    np.testing.assert_allclose(got, ref, atol=1e-10)
    assert np.all(np.diff(tune) > 0) and np.all(np.diff(score) > 0)
    assert np.bincount(d.animal[tune]).tolist() == [5, 2, 2, 2]
    check = a.checks(d, score, ref)
    assert check["fewer_groups"] and check["tertiles"][0]["n"] == len(score)


def test_scoring_only(d, monkeypatch):
    tune, score = a.split(d)
    monkeypatch.setattr(a, "tune16", lambda *_: dict(lam2=1.0, lam3=2.0))
    monkeypatch.setattr(a.subprocess, "check_output", lambda *args, **kw: "synthetic")

    def fake_fold(job):
        _, _, tr, te, l2, l3, _ = job
        assert not np.isin(np.r_[tr, te], tune).any()
        sums = np.zeros(len(d.N))
        if l2 != l3:
            sums[te] = (te + 1) * d.N[te]
        return 4, (0.0, 0.0), sums

    monkeypatch.setattr(a, "fold", fake_fold)
    out = a.analysis(d, tune, score, map)
    g = score + 1.0
    assert out["G"] == g.mean() and out["SE"] == pytest.approx(lc.stats.sem(g))
    assert out["t"] == pytest.approx(lc.g_test(g)["t"])
    checks = out["checks"]
    assert next(iter(checks)) == "same_lambda"
    assert checks["same_lambda"]["G"] == 0 and "weaker" in checks["same_lambda"]["reading"]
    assert checks["without_jp"]["G"] == checks["shuffles"]["mean"] == g.mean()
    assert checks["without3"]["G"] == g[d.N[score] > 3].mean()


def test_unmerged_generator(d, monkeypatch):
    tune, score = a.split(d)
    lab = d.lab + 1
    lab[np.isin(d.cc, tune)] = 6
    lab[np.flatnonzero(d.cc == tune[0])[0]] = 0  # tuning only
    # 5 is globally rare, 6 rare only in scoring. A premature merge would combine them.
    lab[np.flatnonzero(d.cc == score[0])[:2]] = [5, 6]
    d = d._replace(lab=lab, K0=7)
    seen = []
    original = a.rare_map16

    def track(labels, k):
        seen.append((len(labels), k))
        return original(labels, k)

    monkeypatch.setattr(a, "rare_map16", track)
    sub, theta = a.fit_generator(d, score, 1.0)
    assert seen == [] and sub.K0 == 6
    np.testing.assert_array_equal(sub.N, d.N[score])
    np.testing.assert_array_equal(sub.lab, lab[np.isin(d.cc, score)] - 1)
    D = a.design(sub.K0, 14, 1.0, False)
    rng = np.random.default_rng(141)
    B = a.weights(D, theta, "C1", rng)
    L = lc.init_labels(sub.N, D.K, rng, "uniform")
    for _ in range(30):
        L, _ = lc.gibbs(D, B, sub.group, sub.N, sub.X, rng, 2, L)
        sim = L[np.arange(L.shape[1]) < sub.N[:, None]]
        if 4 in sim:  # original level 5 after removing tuning-only level 0
            break
    assert 4 in sim
    ids = np.arange(len(score))
    g = a.gains16(sub, sim, ids, 1.0, 2.0)
    assert g.shape == score.shape
    assert seen == [(sub.N[tr].sum(), 6) for tr, _ in a.splits(ids)]


def test_separate_penalties(d):
    tr, _ = a.splits(np.arange(len(d.N)))[0]
    _, ts, _, _, _ = a.fit_pair(d, d.lab, tr, 0.3, 7.0)
    cl = lc.Clones(d.cc, d.lab, d.X, d.K0)
    _, Z, y, c = cl.design_cells(tr, np.arange(4), 4)
    for i, lam in enumerate((0.3, 7.0)):
        D = a12.AnimalDesign(4, 14, lam, 10.0)
        z = D.extend(Z, d.animal[c])

        def objective(th, D=D, z=z, lam=lam):
            pen = D.phi(th)[D.phi_pen]
            return -lc.logp(D, th, z, y).sum() + 0.5 * lam * (pen @ pen)

        # lc.fit can stop on relative objective change before its gradient tolerance.
        cold = lc.fit(D, z, y, lam, bool(i))
        refit = lc.fit(D, z, y, lam, bool(i), theta0=ts[i])
        best = min(objective(cold), objective(refit))
        assert objective(ts[i]) <= best + 1e-8 * abs(best)


def test_tuning_tie_and_sum(d, monkeypatch):
    monkeypatch.setattr(lc, "LAM_GRID", (0.1, 1.0, 10.0))

    def fake(job):
        lam, te = job[4], job[3]
        return 4, (-len(te), -abs(lam - 1) * len(te)), None

    monkeypatch.setattr(a, "fold", fake)
    out = a.tune16(d, np.arange(13))
    assert out["lam2"] == 0.1 and out["lam3"] == 1.0 and out["edge2"] and not out["edge3"]
    assert out["scores2"] == [-13] * 3


@pytest.mark.parametrize("scenario", [f"C{i}" for i in range(1, 8)])
def test_scenarios(scenario):
    D = a12.AnimalDesign(4, 14, 0.4, 10.0)
    th = D.Bas @ np.random.default_rng(3).normal(size=D.n_free)
    got = a.weights(D, th, scenario, np.random.default_rng(12))
    base = lc.Design(4, 14)
    ref = np.repeat(base.B(th)[None], 5, axis=0)
    animals = [0, 0, 1, 2, 3]
    factor = {"C2": 1.5, "C3": 2.0}.get(scenario, 1.0)
    for g, an in enumerate(animals):
        pairs = D.Q[an] @ th[D.base_params :].reshape(3, -1)
        for val, (j, k) in zip(pairs, base.pairs, strict=True):
            ref[g, j, D.cf + k] += factor * val
            if j != k:
                ref[g, k, D.cf + j] += factor * val
    if scenario in ("C4", "C5", "C6"):
        count = 2 if scenario == "C6" else 4
        sd, col = (0.1, D.cfl) if scenario == "C5" else (0.3, D.cf)
        draws = np.random.default_rng(12).normal(0, sd, (count, 10))
        mat = np.empty((count, 4, 4))
        mat[:, D.pl, D.pj] = mat[:, D.pj, D.pl] = draws
        H = np.eye(4) - 0.25
        off = H @ mat @ H
        if count == 4:
            off = (off - off.mean(axis=0))[animals]
        ref[: len(off), :, col : col + 4] += off
    if scenario == "C7":
        # h columns: intercept, five targets, animals, stages, libraries, log size.
        b = np.array(
            [
                np.zeros(4),
                ref[1, :, 11],
                ref[2, :, [6, 9, 13]].sum(axis=0),
                ref[3, :, [7, 10, 12]].sum(axis=0),
                ref[4, :, [8, 10, 14]].sum(axis=0),
            ]
        )
        ref[:, :, 0] += b - (b[1] / 2 + b[2] + b[3] + b[4]) / 4
    np.testing.assert_allclose(got, ref, atol=1e-12)


def test_failed_set(d, monkeypatch):
    def fail(*args):
        raise a12.FoldProblem("fit failed")

    monkeypatch.setattr(a, "gains16", fail)
    monkeypatch.setattr(lc, "gibbs", lambda *args: (args[7], None))
    theta = np.zeros(a.design(4, 14, 1.0, False).n_params)
    assert a.simulate((d, theta, 1.0, 1.0, "C1", 0)) == (a.INF, None)


def test_same_chain_and_seed(d, monkeypatch):
    expected = np.random.default_rng(30261216 + 7)
    state = lc.init_labels(d.N, d.K0, expected, "uniform")
    gains = []

    def advance(D, B, group, N, X, rng, sweeps, init):
        nonlocal state
        np.testing.assert_array_equal(init, state)
        assert sweeps == 1000 and rng.random() == expected.random()
        state = (state + 1) % D.K
        return state, None

    def score(data, lab, ids, lam2, lam3):
        assert (lam2, lam3) == (1.0, 2.0)
        np.testing.assert_array_equal(lab, state[np.arange(state.shape[1]) < d.N[:, None]])
        gains.append(ids + len(gains))
        return gains[-1]

    monkeypatch.setattr(lc, "gibbs", advance)
    monkeypatch.setattr(a, "gains16", score)
    theta = np.zeros(a.design(4, 14, 1.0, False).n_params)
    got = a.simulate((d, theta, 1.0, 2.0, "mixing", 7))
    assert len(got) == 2 and got == tuple(lc.g_test(g)["t"] for g in gains)


def test_summary(tmp_path):
    meta = dict(layout_sha=a12.LAYOUT_SHA256, lam2=0.5, lam3=1.0)
    main = dict(meta, G=0.2, t=2.0, SE=0.1, ci95=[0.0, 0.4])
    for s, n in a.SETS.items():
        r = dict(meta, scenario=s, start=0, stop=n, t=[0.0] * n, failed=0)
        if s == "mixing":
            r.update(t=[-1.0, 1.0] * 50, t2000=[1.0, -1.0] * 50)
            mix = r
        else:
            r.update(G=[0.0] * n)
        if s == "C1":
            r.update(t=[a.INF, 2.0] + [0.0] * 998, G=[None] + [0.0] * 999, failed=1)
            first = r
        else:
            (tmp_path / f"{s}.json").write_text(json.dumps(r))
    with pytest.raises(ValueError, match="missing"):
        a.summarise(main, tmp_path)
    path = tmp_path / "C1.json"
    path.write_text(json.dumps(first))
    out = a.summarise(main, tmp_path)
    assert out["p"]["C1"] == out["largest_p"] == 3 / 1001 and out["reading"] == "lead"
    assert out["p_value"] == "approximate"
    assert out["mixing"]["paired_SE"] == pytest.approx(2 / np.sqrt(99))
    assert out["mixing"]["pooled_q90"] == 1 and out["mixing"]["share1000"] == 0.5
    assert out["mixing"]["share_paired_SE"] == pytest.approx(1 / np.sqrt(99))
    assert a.summarise(dict(main, t=1.0), tmp_path)["p"]["C2"] == 1 / 501
    c2 = tmp_path / "C2.json"
    chunk = json.loads(c2.read_text())
    chunk.update(t=[2.0] * 30 + [0.0] * 470)
    c2.write_text(json.dumps(chunk))
    assert a.summarise(main, tmp_path)["reading"] == "fragile lead"
    none = a.summarise(dict(main, t=0.0), tmp_path)
    assert none["approximate_G80"] == pytest.approx(0.2842) and none["upper95_uncalibrated"] == 0.4

    def mixing(early, late, failed=0):
        mix.update(t=early, t2000=late, failed=failed)
        (tmp_path / "mixing.json").write_text(json.dumps(mix))
        return a.summarise(main, tmp_path)

    assert mixing([0.0] * 100, [0.0] * 100)["mixing"]["passed"]
    tail = mixing([0.0] * 100, [1.0, -1.0] * 50)
    assert tail["mixing"]["mean_passed"] and not tail["mixing"]["share_passed"]
    mean = mixing([0.0] * 90 + [10.0] * 10, [1.0] * 90 + [10.0] * 10)
    assert not mean["mixing"]["mean_passed"] and mean["mixing"]["share_passed"]
    assert mean["mixing"]["pooled_q90"] == pytest.approx(1.9)
    for out in (tail, mean, mixing([0.0] * 100, [a.INF] + [0.0] * 99, 1)):
        assert not out["mixing"]["passed"]
        assert not {"p", "largest_p", "p_value", "p_reason"}.intersection(out)
    (tmp_path / "overlap.json").write_text(json.dumps(first))
    with pytest.raises(ValueError, match="overlap"):
        a.summarise(main, tmp_path)


def test_train_labels_fetch_only_masked_rows(tmp_path):
    h5py = pytest.importorskip("h5py")
    tm = a.s1.TrainMask(["u", "v", "u", "w"], {"u": "train", "v": "A", "w": "train"})
    with h5py.File(tmp_path / "x.h5", "w") as h:
        h["cat/codes"], h["cat/categories"] = np.array([1, 0, -1, 0], "i1"), [b"p", b"q"]
        h["plain"] = [b"p", b"hidden", b"q", b"r"]
        assert list(a.train_labels(h["cat"], tm)) == ["q", None, "p"]
        assert list(a.train_labels(h["plain"], tm)) == ["p", "q", "r"]
        with pytest.raises(PermissionError):
            a.train_labels(h["plain"], tm.mask)

    class Codes:
        shape = (4,)

        def __getitem__(self, key):
            assert key is tm.mask
            return np.array([0, 0, 0])

    node = {"codes": Codes(), "categories": np.array([b"p"], object)}
    assert list(a.train_labels(node, tm)) == ["p"] * 3
