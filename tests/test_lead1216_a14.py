"""Synthetic checks of the development kernels."""

import json
import sys
from itertools import permutations, product
from math import comb, factorial, prod
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from scipy.special import logsumexp, softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import lead1216_a14 as m  # noqa: E402

D = m.lc.Design(3, 1)
TH = np.random.default_rng(78).normal(0, 2.4, (2, D.n_params))
BG = np.stack([D.B(t) for t in TH])


def energy(c, t, cov=0.4):
    n = sum(c)
    h = t[: D.J0].reshape(3, -1) @ [1, cov, np.log(n)]

    def features(terms):
        return np.array([prod(comb(x, term.count(i)) for i, x in enumerate(c)) for term in terms])

    j = t[D.J0 : D.Jp0] + np.log(n) * t[D.Jp0 : D.W0]
    return (
        c @ h
        + features(D.pairs) @ j / (n - 1)
        + features(D.triples) @ t[D.W0 :] / ((n - 1) * (n - 2))
    )


def target(n, g):
    states = np.array([c for c in product(range(n + 1), repeat=3) if sum(c) == n])
    mult = np.array([factorial(n) / prod(map(factorial, c)) for c in states])
    pi = softmax([energy(c, TH[g]) for c in states] + np.log(mult))
    return states, pi, mult


@pytest.mark.parametrize("n", range(3, 7))
@pytest.mark.parametrize("g", [0, 1])
def test_exact(n, g):
    states, pi, mult = target(n, g)
    size = len(pi)
    kernel = m.Pairs(D, BG, np.full(size, g), np.full(size, n), np.full((size, 1), 0.4))
    matrices = []
    for a, b in kernel.order:
        w = kernel.weights(states.astype(float), a, b)
        fixed = states[:, 3 - a - b]
        P = (fixed[:, None] == fixed) * w[:, states[:, a]] / w.sum(1, keepdims=True)
        flux = pi[:, None] * P
        np.testing.assert_allclose(flux, flux.T, atol=1e-10, rtol=0)
        np.testing.assert_allclose(pi @ P, pi, atol=1e-10, rtol=0)
        matrices.append(P)

    # Systematic scan acts on sequences. Propagate mass along one axis at
    # a time, then marginalize to counts before composing the block kernels.
    seq = np.array(list(product(range(3), repeat=n)))
    index = {tuple(c): i for i, c in enumerate(states)}
    ids = np.array([index[tuple(np.bincount(row, minlength=3))] for row in seq])
    mass = (pi / mult)[ids].reshape((3,) * n)
    for j in range(n):
        rest = np.delete(seq, j, axis=1)
        c = np.array([np.bincount(row, minlength=3) for row in rest])
        f = c / (n - 1)
        x, y = c[:, D.pl], c[:, D.pj]
        q = np.where(D.pl == D.pj, x * (x - 1) / 2, x * y) / ((n - 1) * (n - 2))
        z = np.column_stack((np.tile([1, 0.4, np.log(n)], (len(seq), 1)), f, f * np.log(n), q))
        p = softmax(z @ BG[g].T, axis=1)
        mass = mass.sum(axis=j, keepdims=True) * p[np.arange(len(seq)), seq[:, j]].reshape(
            mass.shape
        )
    after = np.bincount(ids, weights=mass.ravel())
    for p, q, r in permutations(matrices):
        np.testing.assert_allclose(after @ p @ q @ r, pi, rtol=0, atol=1e-10)


def run(n, groups, sweeps, seed=113, sampler=m.gibbs_block, B=BG, **kw):
    init = np.where(np.arange(n.max()) < n[:, None], 0, -1)
    return sampler(
        D, B, groups, n, np.full((len(n), 1), 0.4), np.random.default_rng(seed), sweeps, init, **kw
    )


def test_empirical():
    n = np.full(600, 4)
    group = np.arange(len(n)) % 2
    draws = []

    def record(t, c):
        if t > 100:
            draws.append(c.copy())

    run(n, group, 500, on_sweep=record)
    for g in range(2):
        states, pi, _ = target(4, g)
        x = np.array(draws)[:, group == g].reshape(-1, 3)
        freq = np.array([(x == s).all(1).mean() for s in states])
        # Absolute Monte Carlo allowance of 1.5 percentage points per state.
        np.testing.assert_allclose(freq, pi, atol=0.015, rtol=0)


@pytest.mark.parametrize("col", [D.cf, D.cfl, D.cq + 1])
def test_incompatible(col):
    B = BG.copy()
    B[1, 1, col] += 1
    with pytest.raises(ValueError, match="asymmetric"):
        run(np.array([4]), [1], 1, B=B)


def test_state():
    n = np.arange(3, 10)
    g = n % 2
    times = []

    def check(t, c):
        times.append(t)
        np.testing.assert_array_equal(c.sum(1), n)

    L, C = run(n, g, 19, on_sweep=check)
    assert times == list(range(1, 20))
    for row, k, c in zip(L, n, C, strict=True):
        assert np.all(row[k:] == -1)
        np.testing.assert_array_equal(np.bincount(row[:k], minlength=3), c)
    for x, y in zip(run(n, g, 19, blocks=0), run(n, g, 19, sampler=m.lc.gibbs), strict=True):
        np.testing.assert_array_equal(x, y)


def test_crossing():
    t = np.zeros(D.n_params)
    t[2 * D.nh] = -40
    for i in (0, 1):
        t[D.J0 + D.pairs.index((i, i))] = 22
    for sampler in (m.lc.gibbs, m.gibbs_block):
        trace = []
        run(
            np.array([12]),
            np.array([0]),
            150,
            sampler=sampler,
            B=D.B(t)[None],
            on_sweep=lambda _, c, trace=trace: trace.append(c[0, 1]),
        )
        if sampler is m.lc.gibbs:
            assert max(trace) == 0
        else:
            assert max(trace) == 12 and min(trace) == 0


def conditional(c, t, cov):
    s = int(c[0] + c[1])
    logp = np.array(
        [
            energy(np.array([i, s - i, int(c[2])]), t, cov) + np.log(float(comb(s, i)))
            for i in range(s + 1)
        ]
    )
    return np.exp(logp - logsumexp(logp))


@pytest.mark.parametrize("triples", [False, True])
def test_mixed_conditional(triples):
    theta = np.tile(TH[0] * 0.15, (2, 1))
    theta[1, :: D.nh][:3] += [0.5, -0.7, 0.1]
    if not triples:
        theta[:, D.W0 :] = 0
    bg = np.stack([D.B(t) for t in theta])
    copies = 20000
    c = np.repeat(np.array([[1.0, 2, 1], [0, 3, 1], [2, 1, 1], [2, 2, 1]]), copies, axis=0)
    group = np.repeat([0, 1, 0, 1], copies)
    x = np.repeat([-1.0, -1.0, 0.8, 0.8], copies)
    kernel = m.Pairs(D, bg, group, c.sum(1).astype(int), x[:, None])
    kernel.order = [(0, 1)]
    w = kernel.weights(c, 0, 1)
    kernel.update(c, np.random.default_rng(712))
    for i in range(0, len(c), copies):
        p = conditional(c[i], theta[group[i]], x[i])
        np.testing.assert_allclose(
            w[i] / w[i].sum(), np.pad(p, (0, w.shape[1] - len(p))), atol=1e-12, rtol=0
        )
        freq = np.bincount(c[i : i + copies, 0].astype(int), minlength=len(p)) / copies
        # 1.8 percentage points per state, over five worst-case standard errors.
        np.testing.assert_allclose(freq, p, atol=0.018, rtol=0)


@pytest.mark.parametrize("u", [0.0, np.nextafter(1.0, 0.0)])
def test_extreme(u):
    theta = TH[0] * 0.1
    # Strong concave interaction keeps several central states populated.
    theta[D.J0 + D.pairs.index((0, 1))] = 100.0
    c = np.array([[73.0, 0, 0], [1.0, 20, 52], [0.0, 0, 73]])
    kernel = m.Pairs(D, D.B(theta)[None], np.zeros(3, int), np.full(3, 73), np.zeros((3, 1)))
    kernel.order = [(0, 1)]
    w = kernel.weights(c, 0, 1)
    assert np.isfinite(w).all() and w[0, 0] == 0 and w[0, -1] == 0
    s = c[:, :2].sum(1)
    for row, weights in zip(c, w, strict=True):
        p = conditional(row, theta, 0.0)
        np.testing.assert_allclose(
            weights / weights.sum(), np.pad(p, (0, len(weights) - len(p))), atol=1e-11, rtol=0
        )
    rng = SimpleNamespace(permutation=lambda n: range(n), random=lambda n: np.full(n, u))
    kernel.update(c, rng)
    assert np.all(c[:, 0] <= s)
    assert np.all(w[np.arange(3), c[:, 0].astype(int)] > 0)
    np.testing.assert_array_equal(c[:, :2].sum(1), s)


def test_uniform_assignment_and_repeatability():
    n = np.full(36000, 3)

    def sample():
        return run(n, np.zeros(len(n), int), 1, B=np.zeros_like(BG))

    labels, counts = sample()
    for actual, repeat in zip((labels, counts), sample(), strict=True):
        np.testing.assert_array_equal(actual, repeat)
    rows = labels[(counts == 1).all(1)]
    assert len(rows) > 7000
    freq = [(rows == seq).all(1).mean() for seq in permutations(range(3))]
    np.testing.assert_allclose(freq, 1 / 6, atol=0.025, rtol=0)


@pytest.mark.parametrize("arm", ["N2", "P1"])
def test_devgate(monkeypatch, arm):
    lay = SimpleNamespace(X=np.zeros((1, 1)))
    expected = [
        m.a13.seed("pilot-n2", "N2", i)
        if arm == "N2"
        else m.a12.SEED_PILOT + 10000 * m.a12.ARM_ID[arm] + i
        for i in range(50)
    ]
    seen = []

    def fake(layout, a, seed):
        assert layout is lay and a == arm and m.lc.gibbs is m.gibbs_block
        seen.append(seed)
        return SimpleNamespace(
            m=4,
            sweeps=125,
            rhat=lambda: np.array([1.01, 1.02, 1.03]) if seed == expected[2] else np.ones(3),
        )

    def gate(sets, mask):
        assert len(sets) == 50 and mask.any()
        return {
            "pass": False,
            "check1_pass": False,
            "check2_pass": True,
            "rhat_max": 1.03,
            "T_cut": 0.1,
        }

    monkeypatch.setattr(m.a12, "formal", lambda path: (lay,))
    monkeypatch.setattr(m.a12, "pmap", lambda fn, args: list(map(fn, args)))
    monkeypatch.setattr(m.a12, "pilot_set", fake)
    monkeypatch.setattr(m.lc, "pilot_gate", gate)
    monkeypatch.setattr(m, "perf_counter", iter(range(100)).__next__)
    out = MagicMock()
    monkeypatch.setattr(m, "Path", lambda path: out)
    monkeypatch.setattr(sys, "argv", ["script", "devgate", arm, "fake", "out"])
    m.main()
    out.__truediv__.assert_called_once_with(f"devgate_{arm}.json")
    report = json.loads(out.__truediv__.return_value.write_text.call_args.args[0])
    assert seen == expected
    assert report == dict(
        scope="development only",
        arm=arm,
        seeds=expected,
        dev_check1=False,
        dev_check2=True,
        rhat_max=1.03,
        T_cut=0.1,
        above_1_01=2,
        seeds_affected=[expected[2]],
        seconds_per_1000_sweeps=1.0,
    )
    with pytest.raises(ValueError, match="unused"):
        m._gate_one((lay, arm, expected[-1] + 1))


def test_warm_trial():
    layout = Path(m.__file__).parent / "results_lead1216/a12_layout_2026-12-22.tsv"
    lay = m.a12.formal(layout)[0]
    cfg = m._settings(True)
    start = m.perf_counter()
    for i in range(2):
        row = m._warm_one((lay, "N1", i, cfg))
        assert row["prod"].shape == (4, 3, len(m._mask()))
        assert np.isfinite(row["mean"]).all()
    print("seconds per 1000", 1000 * (m.perf_counter() - start) / (2 * (500 + 4 * 20 + 4 * 8)))


def test_warm_calibration():
    result = m._calibrate_one("normal", trials=2, N=2000, B=2519)
    np.testing.assert_allclose(np.mean(result["trial_rates"], 0) / m.W_ALPHA, result["ratios"])
    assert np.isfinite(result["se"]).all()
    assert np.array(result["power"]).shape == (3, 3, 3)
    assert np.all(np.array(result["power"])[2] > 0.95)
    assert np.all(np.array(result["ratios"])[2] >= np.array(result["ratios"])[0])


def test_rare_null():
    rng = np.random.default_rng(47)
    rows = m._synthetic("rare001", rng)
    for row in rows:
        row["prod"][:, :, 2] = 0
    for span in (2, 4):
        val, null, _, _ = m._bootstrap(rows, np.array([True, True, False]), 100, rng, 5000, span)
        assert val[0, 1] > 2 and (null[:, 0, 1] >= val[0, 1]).mean() > 0.005
    rows[0]["prod"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        m._bootstrap(rows, np.array([True, True, False]), 100, rng, 10)


def test_diagnostics(monkeypatch):
    rng = np.random.default_rng(9)
    row = m._synthetic("normal", rng)[0]
    row["mean"][..., 0] = row["square"][..., 0] = 0
    row["rhat"] = 1.011
    monkeypatch.setattr(m, "_mask", lambda: np.array([True, True, False]))
    result = m._arm_report([row], dict(m._settings(True), windows=[2], length=100), "N1")
    assert result["disagreement"] and result["constant_dense"] == 1
    assert result["by_block"][200]["n"] == [0, 64, 0]
    assert set(result["by_block"]) == {200, 400}
    assert m._decision([200], [False], True)["settled"] is None
    assert m._status([], ["M"]) == m._status(["D"], []) == "undetermined"
    assert m._status(["D"], ["D"]) == "flagged"


def test_classification_independent(monkeypatch):
    lay = SimpleNamespace(N=np.full(5, 3), group=np.arange(5), X=np.zeros((5, 14)))
    cfg = m._settings(True)
    streams = {}
    original = m._stream

    def track(arm, i, role, c, test):
        seed = original(arm, i, role, c, test)
        streams[seed.spawn_key] = role
        return seed

    def sample(*args, on_sweep=None):
        if on_sweep is None:
            return
        role = streams[args[5].bit_generator.seed_seq.spawn_key]
        for t in range(1, args[6] + 1):
            counts = np.zeros((5, 6))
            counts[:, int(role == 3)] = 3
            on_sweep(t, counts)

    monkeypatch.setattr(m, "_stream", track)
    monkeypatch.setattr(m, "gibbs_block", sample)
    row = m._warm_one((lay, "N1", 0, cfg))
    assert list(streams.values()).count(3) == 2
    assert row["mode"][0] == 0 and np.all(row["mean"][..., 0] == 3)
    assert np.all(row["totals"] > 0)


def test_warm_streams():
    states = set()
    for arm in m.W_ARMS:
        for i, seed in enumerate(m.pilot_seeds(arm)):
            for role, n in ((0, 4), (1, 64), (3, 2)):
                for c in range(n):
                    stream = m._stream(arm, i, role, c)
                    assert stream.entropy == m.W_TAG and stream.spawn_key
                    assert stream.entropy != seed and stream.entropy > 38000000
                    states.add(stream.generate_state(4).tobytes())
    assert len(states) == 7 * 50 * 70


def test_warm_decisions():
    windows = [200, 400, 800]
    for flags in product([False, True], repeat=3):
        result = m._decision(windows, flags)
        last = max((i for i, f in enumerate(flags) if f), default=-1)
        assert result["settled"] == (windows + [None])[last + 1]
        assert result["investigate"] == flags[-1]
        assert list(result["clean"].values()) == [i > last for i in range(3)]


def test_warm_parts(tmp_path, monkeypatch):
    from contextlib import nullcontext

    lay = SimpleNamespace(N=np.full(5, 3), group=np.arange(5), X=np.zeros((5, 14)))
    monkeypatch.setattr(m, "ProcessPoolExecutor", lambda n: nullcontext(SimpleNamespace(map=map)))
    sampler = m.gibbs_block

    def short(*args, **kwargs):
        if args[6] != 500:
            return sampler(*args, **kwargs)
        return None

    monkeypatch.setattr(m, "gibbs_block", short)
    whole = tmp_path / "whole"
    split = tmp_path / "split"
    m._warm_part(lay, "N1", whole, 0, 1, True)
    for j in range(2):
        m._warm_part(lay, "N1", split, j, 2, True)
    files = sorted(split.glob("*.npz"))
    with np.load(next(whole.glob("*.npz"))) as full:
        for j, path in enumerate(files):
            with np.load(path) as piece:
                for key in full.files:
                    np.testing.assert_array_equal(
                        piece[key], full[key][j : j + 1] if full[key].ndim else full[key]
                    )
    with pytest.raises(ValueError, match="missing"):
        m._warm_summary(split, True)
    for arm in m.W_ARMS:
        if arm != "N1":
            m._warm_part(lay, arm, split, 0, 1, True)
    with pytest.raises(ValueError, match="settings"):
        m._warm_summary(split, False)
    extra = split / "extra.npz"
    extra.write_bytes(files[0].read_bytes())
    with pytest.raises(ValueError, match="duplicate"):
        m._warm_summary(split, True)
    with np.load(files[0]) as f:
        data = dict(f)
    data["settings"] = json.dumps(dict(m._settings(True), burn=99))
    np.savez(extra, **data)
    with pytest.raises(ValueError, match="settings"):
        m._warm_summary(split, True)
    for key, value in (("dep", 1.1), ("dep", -0.1), ("square", -1)):
        with np.load(files[0]) as f:
            arrays = dict(f)
        arrays[key].flat[0] = value
        with pytest.raises(ValueError):
            m._validate(arrays)
    extra.unlink()
    m._warm_summary(split, True)
    with pytest.raises(FileExistsError):
        m._warm_summary(split, True)
    with pytest.raises(FileExistsError):
        m._warm_part(lay, "N1", whole, 0, 1, True)
    assert not (split / "warmup_summary.json").exists()
    report = json.loads((split / "warmup_test_summary.json").read_text())
    assert "settled" not in report and "clean" not in report
    assert report["scope"] == "TEST ONLY" and len(report["arms"]) == 7


def test_stage_seeds_and_locks(monkeypatch):
    with pytest.raises(ValueError, match="unsettled"):
        monkeypatch.setitem(m.PLAN, "settled", False)
        m._plan(False)
    monkeypatch.setitem(m.PLAN, "settled", True)
    monkeypatch.setitem(m.PLAN, "registration", None)
    with pytest.raises(ValueError, match="unregistered"):
        m._plan(False)
    seen = set()
    for step, stage in enumerate(m.PHASES):
        for j, arm in enumerate(m._arms(m.PLAN, stage)):
            for i in range(m.PLAN["sizes"][stage]):
                seed = m._seed(m.PLAN, stage, arm, i)
                assert seed == 33261216 + 1000000 * step + 10000 * j + i
                assert 32361215 < seed < m.W_TAG
                seen.add(seed)
    assert len(seen) == 77700
    cfg = m._plan(True)
    for stage in m.PHASES:
        assert m._seed(cfg, stage, m._arms(cfg, stage)[0], 0) not in seen


def test_cutoff14():
    groups = {
        a: [dict(failed=False, t=i + j, G=1) for i in range(4000)] for j, a in enumerate(m.W_ARMS)
    }
    groups["N6"][0] = {"failed": True}
    groups["N6"][-1]["G"] = 0
    result = m._finish(m.PLAN, "calibrate", groups, 0)
    assert result["passed"] and result["cutoff"] == 3846
    assert not m.a13.reject(dict(failed=False, G=1, t=3846), 3846)
    groups["N0"][:41] = [dict(failed=True)] * 41
    assert not m._finish(m.PLAN, "calibrate", groups, 0)["passed"]


def test_score14(monkeypatch):
    cfg = m._plan(True)
    cfg["window"].update(prod=7, burn=7)
    lay = SimpleNamespace(N=np.full(5, 3), group=np.arange(5), X=np.zeros((5, 14)))
    seen = []
    original = m.gibbs_block

    def spy(*args):
        seen.append(args[6])
        return original(*args)

    def fake(layout, lab):
        assert layout is lay and lab.shape == (15,)
        return dict(failed=False, t=1, G=1, p=0.2)

    monkeypatch.setattr(m, "gibbs_block", spy)
    monkeypatch.setattr(m.lc, "gibbs", lambda *args: pytest.fail("old sampler"))
    monkeypatch.setattr(m.a13, "analyse", fake)
    monkeypatch.setattr(m.a12, "analyse", lambda *args: pytest.fail("unexpected fit"))
    for stage in ("calibrate", "validate", "power"):
        a = m._arms(cfg, stage)[0]
        args = [(lay, cfg, stage, a, i) for i in range(2)]
        rows = [m._score14(x)[0] for x in args]
        assert rows == [m._score14(x)[0] for x in args[::-1]][::-1]
    assert seen == [7] * 12


def test_stage_smoke(tmp_path, monkeypatch, request):
    from contextlib import nullcontext

    lay = m.a12.formal(Path(m.__file__).parent / "results_lead1216/a12_layout_2026-12-22.tsv")[0]
    root = tmp_path / "TEST_ONLY_A14"

    def run(stage, arm=None, job=0):
        m._stage(lay, tmp_path, stage, True, arm, job)

    for phase in m.PHASES[1:]:
        with pytest.raises(ValueError, match="missing"):
            run(phase)
    pool = m.ProcessPoolExecutor(4)
    request.addfinalizer(pool.shutdown)
    monkeypatch.setattr(m, "ProcessPoolExecutor", lambda n: nullcontext(pool))
    for stage in m.PHASES:
        arm = m._arms(m._plan(True), stage)[0]
        with pytest.raises(ValueError, match="missing"):
            run(stage)
        if stage == "validate":
            with pytest.raises(ValueError, match="prefix"):
                run(stage, arm, 1)
        run(stage, arm)
        with pytest.raises(ValueError, match="already complete"):
            run(stage, arm)
        part = next((root / stage).glob("*.json"))
        duplicate = part.with_name("copy.json")
        duplicate.write_bytes(part.read_bytes())
        with pytest.raises(ValueError, match="duplicate"):
            run(stage)
        duplicate.unlink()
        with monkeypatch.context() as mp:
            mp.setitem(m.PLAN, "offset", 99)
            with pytest.raises(ValueError, match="mismatched"):
                run(stage)
        if "pilot" not in stage:
            run(stage, arm, 1)
            fits = [json.loads(p.read_text())["fit_seconds"] for p in (root / stage).glob("*.json")]
            print(stage, "fit", np.mean(fits))
        run(stage)
        with pytest.raises(ValueError, match="already closed"):
            run(stage)
    assert not (tmp_path / "A14").exists()


def test_validation14():
    assert m._status(["D"], ["M"]) == "flagged"
    for key, value in (("totals", 0.1), ("rhat", -1)):
        data = dict(totals=np.zeros(1), rhat=np.ones(1))
        data[key][0] = value
        with pytest.raises(ValueError):
            m._validate(data)


def test_stage_split(tmp_path, monkeypatch):
    from contextlib import nullcontext

    lay = m.a12.formal(Path(m.__file__).parent / "results_lead1216/a12_layout_2026-12-22.tsv")[0]
    cfg = m._plan(True)
    monkeypatch.setattr(m, "_plan", lambda test: cfg)
    monkeypatch.setattr(m, "_context", lambda root, head, stage: (head, ["N1"], 0))
    monkeypatch.setattr(m, "ProcessPoolExecutor", lambda n: nullcontext(SimpleNamespace(map=map)))

    def run(place, job):
        m._stage(lay, tmp_path / place, "calibrate", True, "N1", job)

    run("split", 1)
    run("split", 0)
    cfg["job"] = 2
    run("whole", 0)
    first = tmp_path / "resume" / "TEST_ONLY_A14" / "calibrate"
    first.mkdir(parents=True)
    name = "TEST_N1_0000.json"
    (first / name).write_bytes(
        (tmp_path / "whole" / "TEST_ONLY_A14" / "calibrate" / name).read_bytes()
    )
    run("resume", 0)

    def collect(place):
        return [
            json.loads(p.read_text())["rows"]
            for p in sorted((tmp_path / place / "TEST_ONLY_A14" / "calibrate").glob("*.json"))
        ]

    assert collect("split") == collect("whole") == collect("resume")


def test_phase_failure(tmp_path):
    cfg = m._plan(True)
    head = dict(settings=cfg)
    path = m._summary_path(tmp_path, cfg, "pilot")
    m.a13.save(path, head, passed=False, stage="pilot", parents={})
    with pytest.raises(ValueError, match="pilot failed"):
        m._context(tmp_path, head, "calibrate")
    result = m._finish(m.PLAN, "power", {}, 0)
    assert result["s80"] == "unresolved" and not result["complete"]
    assert result["status"] == "terminal"


@pytest.mark.parametrize("b", [200, 400, 800])
def test_window14(tmp_path, b):
    w = m._window(b)
    assert w["burn"] == w["prod"] == b and w["sweeps"] == b + 4000
    assert w["pseudo"] == list(range(b + 201, b + 1000, 10)) and w["ref0"] == b + 3501
    if b == 200:
        assert w == m.a13.WINDOW
    path = tmp_path / "warm.json"
    valid = dict(
        scope="development only",
        settings=dict(test=False),
        settled=b,
        investigate=False,
        arms=dict.fromkeys(m.W_ARMS),
        clean={str(b): True},
    )
    for change in (
        {},
        {"investigate": True},
        {"settled": 600},
        {"settled": 400 if b != 400 else 800},
        {"settings": {"test": True}},
        {"arms": {}},
    ):
        path.write_text(json.dumps(dict(valid, **change)))
        cfg = dict(window=w, warmup_sha256=m.a13.file_sha(path))
        if change:
            with pytest.raises(ValueError):
                m._warm_lock(path, cfg)
        else:
            m._warm_lock(path, cfg)
            path.write_text("{}")
            with pytest.raises(ValueError):
                m._warm_lock(path, cfg)


def test_record14(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_RUN_ID", "55")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    head = m._header(SimpleNamespace(sha=m.a12.LAYOUT_SHA256), m.PLAN)
    stages = {}
    record = dict(
        attempt_id="fixture",
        registration=m.PLAN["registration"],
        code_sha256=head["code_sha256"],
        settings=m.PLAN,
        stages=stages,
    )

    def check(stage="validate", r=record):
        return m._authorize(r, head, tmp_path, stage, "one")

    for phase in ("selftest", "pilot", "calibrate"):
        with pytest.raises(ValueError):
            check()
        p = tmp_path / (phase + ".json")
        p.write_text(phase)
        stages[phase] = dict(status="passed", sha256=m.a13.file_sha(p))
    stages["validate"] = dict(status="open", runs=[dict(token="one")])
    assert check()["attempt_id"] == "fixture"
    for key, invalid in (
        ("GITHUB_RUN_ID", (None, "", "abc", "1.5")),
        ("GITHUB_RUN_ATTEMPT", (None, "", "0", "2", "01")),
    ):
        for value in invalid:
            with monkeypatch.context() as env:
                if value is None:
                    env.delenv(key)
                else:
                    env.setenv(key, value)
                with pytest.raises(ValueError, match=key):
                    check()
    with pytest.raises(ValueError):
        check("pilot")
    for key in ("attempt_id", "settings", "registration", "code_sha256"):
        with pytest.raises(ValueError):
            check(r=dict(record, **{key: ""}))
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    monkeypatch.setenv("GITHUB_RUN_ID", "55")
    with pytest.raises(ValueError):
        check()
    stages["validate"]["runs"].append(dict(token="two", old_token="one", reason="interruption"))
    with pytest.raises(ValueError):
        m._authorize(record, head, tmp_path, "validate", "two")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    with pytest.raises(ValueError):
        check()
    stages["validate"]["runs"].pop()
    p.write_text("different")
    with pytest.raises(ValueError, match="digest"):
        check()
    stages["calibrate"]["status"] = "stopped"
    p.unlink()
    with pytest.raises(ValueError, match="stopped"):
        check()


@pytest.mark.parametrize("edge", [900, 1000, 1100])
def test_stop14(edge, tmp_path, monkeypatch):
    from contextlib import nullcontext

    cfg = dict(m._plan(True), block=100, job=1000, nulls=m.a13.NULLS)
    cfg["sizes"]["validate"] = 6000
    monkeypatch.setattr(m, "_plan", lambda test: cfg)
    monkeypatch.setattr(m, "_context", lambda root, head, stage: (head, m.a13.NULLS, 0))
    monkeypatch.setattr(m, "ProcessPoolExecutor", lambda n: nullcontext(SimpleNamespace(map=map)))

    def score(args):
        _, cfg, stage, a, i = args
        return dict(
            set=i,
            seed=m._seed(cfg, stage, a, i),
            failed=a == "N1" and i >= edge - 100,
            G=0,
            t=0,
            p=0.5,
        ), 0

    monkeypatch.setattr(m, "_score14", score)

    def run(a=None, j=0):
        m._stage(SimpleNamespace(sha=m.a12.LAYOUT_SHA256), tmp_path, "validate", True, a, j)

    run("N0")
    if edge > 1000:
        run("N1")
    with pytest.raises(ValueError, match="validation stopped"):
        run("N1", int(edge > 1000))
    with pytest.raises(ValueError, match="summary saved"):
        run()
    arms = json.loads((tmp_path / "TEST_ONLY_A14" / "TEST_validate.json").read_text())["arms"]
    assert arms["N1"]["n"] == edge and arms["N1"]["status"] == "failed"
    assert arms["N0"]["status"] == "incomplete" and arms["N2"]["status"] == "not run"


def test_stored_gate14(monkeypatch):
    cfg = m._plan(True)
    lay = m.a12.formal(Path(m.__file__).parent / "results_lead1216/a12_layout_2026-12-22.tsv")[0]
    live = []
    original = m.pilot_set

    def capture(*args):
        live.append(original(*args))
        return live[-1]

    monkeypatch.setattr(m, "pilot_set", capture)
    row = m._pilot14((lay, cfg, "pilot", "N1", 0))
    assert m.clean(m.lc.pilot_gate(live, m._mask())) == m.clean(
        m.lc.pilot_gate([m._StoredPilot(row)], m._mask())
    )


@pytest.mark.parametrize("case", ["complete", "stop", "retry", "race"])
def test_registered_dispatch(tmp_path, monkeypatch, case):
    import subprocess
    from contextlib import nullcontext

    registration = tmp_path / "fixture.md"
    registration.write_bytes(b"### Amendment 15: fixture in force\r\n")
    monkeypatch.setattr(m, "PREREG14", registration)
    warm = tmp_path / "warmup_summary.json"
    warm.write_text(
        json.dumps(
            dict(
                scope="development only",
                settings=dict(test=False),
                settled=200,
                investigate=False,
                arms=dict.fromkeys(m.W_ARMS),
                clean={"200": True},
            )
        )
    )
    cfg = dict(
        m.PLAN,
        settled=True,
        window=m._window(200),
        warmup_sha256=m.a13.file_sha(warm),
        registration=m.a12.hashlib.sha256(registration.read_text().encode()).hexdigest(),
        sizes={p: 1 if "pilot" in p else 200 for p in m.PHASES},
        nulls=["N0", "N1"] if case == "race" else ["N1"],
        grid=[0.5],
        job=100,
    )
    monkeypatch.setattr(m, "PLAN", cfg)
    lay = SimpleNamespace(sha=m.a12.LAYOUT_SHA256)
    stages = {}
    record = dict(
        attempt_id="fixture",
        registration=cfg["registration"],
        code_sha256=m._header(lay, cfg)["code_sha256"],
        settings=cfg,
        stages=stages,
    )
    fixture = tmp_path / "record.json"
    monkeypatch.setattr(m, "_record", lambda: json.loads(fixture.read_text()))
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0))
    monkeypatch.setattr(m, "ProcessPoolExecutor", lambda n: nullcontext(SimpleNamespace(map=map)))

    # Exercise real manifests, stage gates and stop handling with fixture rows.
    def score(args):
        _, plan, phase, a, i = args
        if case == "race" and phase == "validate" and a == "N0" and i == 99:
            # Finish the other arm while this block is still being scored.
            with pytest.raises(ValueError, match="validation stopped"):
                dispatch("validate", "validate-1", "N1")
        return dict(
            seed=m._seed(plan, phase, a, i),
            set=i,
            G=1,
            t=0,
            p=0.5,
            failed=case in ("stop", "race") and phase == "validate" and a == "N1",
        ), 0

    monkeypatch.setattr(m, "_score14", score)
    monkeypatch.setattr(
        m, "_pilot14", lambda args: dict(seed=m._seed(*args[1:]), set=args[-1], rhat=1)
    )
    monkeypatch.setattr(m, "_StoredPilot", lambda row: row)
    monkeypatch.setattr(m.lc, "pilot_gate", lambda *args: {"pass": True})
    monkeypatch.setattr(m.a13, "freeze", lambda groups: dict(passed=True, cutoff=1.0))
    report = m.a13.report

    def tiny_report(rows, c, power=False):
        result = report(rows, c, power)
        if not power:
            result["passed"] = len(rows) == 200 and not result["failed"]
        return result

    monkeypatch.setattr(m.a13, "report", tiny_report)
    root = tmp_path / "A14"

    def dispatch(phase, token, a=None, j=0):
        m._stage(lay, tmp_path, phase, False, a, j, token)

    for phase in ("selftest", *m.PHASES):
        token = phase + "-1"
        runs = [dict(token=token)]
        entry = stages[phase] = dict(status="open", runs=runs)
        fixture.write_text(json.dumps(record))
        monkeypatch.setenv("GITHUB_RUN_ID", str(len(stages)))
        with pytest.raises(ValueError, match="token"):
            dispatch(phase, "unknown")
        if phase != "selftest":
            a = "0" if phase.startswith("power") else "N1"
            if case == "race" and phase in ("pilot", "calibrate"):
                dispatch(phase, token, "N0")
                if phase == "calibrate":
                    dispatch(phase, token, "N0", 1)
            if phase == "validate" and case in ("stop", "race"):
                with pytest.raises(ValueError, match="validation stopped"):
                    dispatch(phase, token, "N0" if case == "race" else a)
                assert not list((root / phase).glob("N0*.json"))
                part = next((root / phase).glob("*.json"))
                original = part.read_bytes()
                part.write_bytes(original + b" ")
                with pytest.raises(ValueError, match="manifest"):
                    dispatch(phase, token)
                part.write_bytes(original)
                with pytest.raises(ValueError, match="summary saved"):
                    dispatch(phase, token)
                summary = root / "validate.json"
                assert json.loads(summary.read_text())["arms"]["N1"]["status"] == "failed"
                entry.update(status="stopped", sha256=m.a13.file_sha(summary))
                fixture.write_text(json.dumps(record))
                with pytest.raises(ValueError, match="stopped"):
                    dispatch(phase, token, a)
                return
            dispatch(phase, token, a)
            if case == "retry" and phase == "calibrate":
                part = next((root / phase).glob("*.json"))
                pin = m.a13.file_sha(part)
                monkeypatch.setenv("GITHUB_RUN_ID", "999")
                with pytest.raises(ValueError, match="github_run_id"):
                    dispatch(phase, token, a, 1)
                runs.append(dict(old_token=token, token="retry", reason="worker interruption"))
                fixture.write_text(json.dumps(record))
                with pytest.raises(ValueError, match="token"):
                    dispatch(phase, token, a, 1)
                token = "retry"
                original = part.read_bytes()
                forged = m.a13.read(part, {})
                forged.pop("sha256")
                forged["github_run_id"] = "999"
                part.write_text(json.dumps(dict(forged, sha256=m.a13.digest(forged))))
                with pytest.raises(ValueError, match="receipt mismatch"):
                    dispatch(phase, token, a, 1)
                part.write_bytes(original)
                with pytest.raises(ValueError, match="already complete"):
                    dispatch(phase, token, a)
                assert m.a13.file_sha(part) == pin
            if "pilot" not in phase:
                dispatch(phase, token, a, 1)
        dispatch(phase, token)
        summary = root / (phase + ".json")
        data = json.loads(summary.read_text())
        assert data["dispatch_token"] == token
        entry.update(status="passed", sha256=m.a13.file_sha(summary))
    assert data["status"] == "terminal" and not data["complete"] and data["s80"] == "unresolved"


def test_registered_plan():
    from hashlib import sha256

    cfg = m._plan(False)
    text = m.PREREG14.read_text(encoding="utf8")
    old, new = (text.index(f"### Amendment {n}:") for n in (14, 15))
    assert old < new and text.count("### Amendment 15:") == 1
    # The text registered as Amendment 14 is unchanged, and its record stays stopped.
    stopped = json.loads(m.PREREG14.with_name("lead1216_a14_attempt.json").read_bytes())
    assert sha256(text[: new - 1].encode()).hexdigest() == stopped["registration"]
    assert stopped["stages"]["selftest"]["status"] == "stopped" and len(stopped["stages"]) == 1
    assert sha256(text.encode()).hexdigest() == cfg["registration"]
    assert cfg["settled"] is True and cfg["initial"] == 500
    assert cfg["window"] == dict(
        burn=200, prod=200, sweeps=4200, pseudo=list(range(401, 1192, 10)), ref0=3701
    )
    archive = m.PREREG14.parent / "results_lead1216/a14_warmup/warmup_summary.json"
    assert (
        cfg["warmup_sha256"] == "f29f3b49e3b1f19c981bc691ba2cb720401e69139804f1feb049df3f40413969"
    )
    m._warm_lock(archive, cfg)
    warm = json.loads(archive.read_bytes())
    assert warm["clean"] == dict.fromkeys(("200", "400", "800"), True)
    assert warm["settings"]["code"] == (
        "f6be99c3321b2b10a27a7a0653e06c8c2638cb20006cefd0f6bb87478e321d48"
    )


def test_attempt_file(monkeypatch):
    record = json.loads(m.PREREG14.with_name("lead1216_a15_attempt.json").read_bytes())
    stages = record["stages"]
    assert list(stages) == ["selftest", *m.PHASES][: len(stages)]
    assert stages["selftest"]["runs"][0] == {"token": "a15-selftest-1"}
    cfg = m._plan(False)
    head = m._header(SimpleNamespace(sha=m.a12.LAYOUT_SHA256), cfg)
    assert record["settings"] == cfg and record["registration"] == cfg["registration"]
    assert record["code_sha256"] == head["code_sha256"]
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    root = m.PREREG14.parent / "results_lead1216/a15/A14"
    for stage, entry in stages.items():
        if entry["status"] == "open":
            token = entry["runs"][-1]["token"]
            assert m._authorize(record, head, root, stage, token)["attempt_id"]
        else:
            assert entry["status"] in {"passed", "stopped", "terminal"}
            assert entry["sha256"] == m.a13.file_sha(root / f"{stage}.json")
    if len(stages) == 1 and stages["selftest"]["status"] == "open":
        with pytest.raises(ValueError, match="stage not open"):
            m._authorize(record, head, root, "pilot", "a15-pilot-1")


def test_pilot_job_ranges(tmp_path, monkeypatch):
    from contextlib import nullcontext

    cfg = m._plan(True)
    cfg["sizes"]["pilot"] = m.PLAN["sizes"]["pilot"]
    cfg["job"] = m.PLAN["job"]
    monkeypatch.setattr(m, "_plan", lambda test: cfg)
    monkeypatch.setattr(m, "ProcessPoolExecutor", lambda n: nullcontext(SimpleNamespace(map=map)))
    seen = []

    def pilot(args):
        i = args[-1]
        seen.append(i)
        return dict(set=i, seed=m._seed(*args[1:]))

    monkeypatch.setattr(m, "_pilot14", pilot)
    lay = SimpleNamespace(sha=m.a12.LAYOUT_SHA256)
    for part in (1, 0):
        seen.clear()
        m._stage(lay, tmp_path, "pilot", True, "N1", part)
        assert seen == list(range(25 * part, 25 * (part + 1)))
    with pytest.raises(ValueError, match="ineligible"):
        m._stage(lay, tmp_path, "pilot", True, "N1", 2)


def test_registered_workflow():
    import yaml

    root = m.PREREG14.parents[1]
    workflows = root / ".github/workflows"
    route = "sweeps/lead1216_a14_2026_12_25.txt"

    def workflow(name):
        return yaml.load((workflows / name).read_text(encoding="utf8"), Loader=yaml.BaseLoader)

    routes = workflow("sweep.yml")["jobs"]
    call = routes["lead1216_a14"]
    assert call["uses"] == "./.github/workflows/lead1216_a14.yml"
    assert f"inputs.sweep == '{route}'" in call["if"]
    for job in ("run", "collect"):
        assert f"inputs.sweep != '{route}'" in routes[job]["if"]
    config = workflow("lead1216_a14.yml")
    assert config["permissions"] == call["permissions"] == {"contents": "read", "actions": "read"}
    out = config["env"]["OUT"]
    # The selector names the last registered stage.
    assert f"[{out}/A14/power.json] false" in (root / route).read_text(encoding="utf8")
    jobs = config["jobs"]
    assert jobs["pilot"]["strategy"]["matrix"] == {"arm": list(m.W_ARMS), "part": ["0", "1"]}
    arms = [f"validate_n{i}" for i in range(7)]
    stages = ["pilot", "calibrate", *arms, "power-pilot", "power"]
    assert jobs["finish"]["needs"] == ["select", *stages]
    assert set(jobs) == {"select", "finish", *stages}
    for job in ("pilot", "calibrate", "power-pilot", "power", "finish"):
        steps = jobs[job]["steps"]
        assert "--dispatch-token" in " ".join(step.get("run", "") for step in steps)
        assert steps[-1]["uses"] == "actions/upload-artifact@v4"
        assert steps[-1]["if"] == "always()"
    assert jobs["finish"]["steps"][-1]["with"]["name"] == "results"


def test_warmup_workflow():
    import yaml

    root = Path(m.__file__).resolve().parents[1]
    workflows = root / ".github/workflows"
    route = "sweeps/lead1216_a14_warmup_2026_12_25.txt"

    # BaseLoader keeps the Actions key "on" and all scalar values as strings.
    def workflow(name):
        return yaml.load((workflows / name).read_text(encoding="utf8"), Loader=yaml.BaseLoader)

    jobs = workflow("sweep.yml")["jobs"]
    call = jobs["lead1216_a14_warmup"]
    assert call["uses"] == "./.github/workflows/lead1216_a14_warmup.yml"
    assert f"inputs.sweep == '{route}'" in call["if"]
    for name in ("run", "collect"):
        assert f"inputs.sweep != '{route}'" in jobs[name]["if"]
    config = workflow("lead1216_a14_warmup.yml")
    assert set(config["on"]) == {"workflow_dispatch", "workflow_call"}
    jobs = config["jobs"]
    assert jobs["summary"]["needs"] == "warmup" and jobs["warmup"]["needs"] == "selftest"
    matrix = jobs["warmup"]["strategy"]["matrix"]
    assert matrix == {"arm": list(m.W_ARMS), "part": ["0", "1"]}
    out, layout = config["env"]["OUT"], config["env"]["LAYOUT"]
    commands = (root / route).read_text(encoding="utf8").splitlines()
    assert [line for line in commands if line and not line.startswith("#")] == [
        f"[{out}/warmup_{arm}_{part}_of_2.npz] uv run --extra fit python "
        f"experiments/lead1216_a14.py warmup {arm} {layout} {out} {part} 2"
        for arm, part in product(matrix["arm"], matrix["part"])
    ]
