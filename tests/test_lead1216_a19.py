"""A19 contract. Invented clones only. No gate run and no remote or label inputs."""

import inspect
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import lead1216_a19 as a  # noqa: E402
from lead1216_a19 import a16, a17, a18, lc  # noqa: E402


@pytest.fixture
def tiny():
    layout, d = a17.synthetic(30, 3, 3, 6, 3)
    with a17.configured(layout, {}):
        yield d


def example(d, three):
    rng = np.random.default_rng(43)
    D = lc.Design(3, d.X.shape[1])
    t = D.project(rng.normal(0, 0.35, D.n_params))
    if not three:
        t[D.W0 :] = 0
    beta = rng.normal(0, 0.2, (D.nh, 2))
    theta = np.array([[0.6, 0.25, 0.15], [0.1, 0.35, 0.55]])
    return D, t, (beta, theta)


def joint(labels, x, D, t, model):
    beta, theta = model
    prior = softmax(np.r_[1.0, x, np.log(len(labels))] @ beta)
    mixture = prior @ np.prod(theta[:, labels], axis=1)
    return mixture * np.exp(D.energy(t, np.bincount(labels, minlength=D.K), x))


@pytest.mark.parametrize("three", [False, True])
def test_exact_conditional(tiny, three):
    D, t, model = example(tiny, three)
    x = tiny.X[0]
    n = 4
    h = np.r_[1.0, x, np.log(n)][None]
    for rest in itertools.product(range(D.K), repeat=n - 1):
        joint_mass = np.array([joint([k, *rest], x, D, t, model) for k in range(D.K)])
        cm = np.bincount(rest, minlength=D.K)[None]
        z = D.features(cm, np.array([n]), x[None])
        for held in range(D.K):
            counts = cm.copy()
            counts[0, held] += 1
            off = a.offset(h, counts, np.array([0]), np.array([held]), model)
            pred = softmax((z @ D.B(t).T + off)[0])
            np.testing.assert_allclose(pred, joint_mass / joint_mass.sum(), atol=1e-12, rtol=0)


@pytest.mark.parametrize("three", [False, True])
def test_gibbs_matches_joint(tiny, three):
    D, th, model = example(tiny, three)
    x = tiny.X[0]
    labels = list(itertools.product(range(D.K), repeat=3))
    masses = np.array([joint(list(row), x, D, th, model) for row in labels])
    expected = masses / masses.sum()
    # Independent final draws, not consecutive draws of one chain.
    n = 12000
    sizes = np.full(n, 3)
    ids = np.zeros(n, int)
    data = a16.Data(
        sizes,
        ids,
        ids,
        np.tile(x, (n, 1)),
        np.repeat(np.arange(n), 3),
        np.zeros(3 * n, int),
        3,
        ids == 0,
        sizes,
        0.0,
    )
    lab = a.gibbs(data, model, D, D.B(th)[None], np.random.default_rng(42), 24)
    codes = lab.reshape(n, 3) @ np.array([9, 3, 1])
    freq = np.bincount(codes, minlength=27) / n
    assert np.all(abs(freq - expected) < 5 * np.sqrt(expected * (1 - expected) / n) + 1 / n)


def test_parameters_training_only(tiny, monkeypatch):
    tr, te = a16.splits(np.arange(len(tiny.N)))[0]
    cell = np.flatnonzero(tiny.cc == te[0])[0]
    lab = tiny.lab.copy()
    lab[cell] = (lab[cell] + 1) % tiny.K0
    expected_x, expected_y = a18.matrices(tiny)
    seen = []

    def class_fit(x, y, C, *args, **kwargs):
        assert C == 11
        np.testing.assert_array_equal(x, expected_x[tr])
        np.testing.assert_array_equal(y, expected_y[tr])
        seen.append(1)
        return np.zeros((x.shape[1], C)), np.random.default_rng(4).dirichlet(np.ones(3), C)

    monkeypatch.setattr(a, "classes", class_fit)
    _, _, _, q = a.fold_inputs(tiny, tr, 10)
    _, _, _, q2 = a.fold_inputs(tiny._replace(lab=lab), tr, 10)
    assert len(seen) == 2
    unrelated = tiny.cc != te[0]
    np.testing.assert_allclose(q[unrelated], q2[unrelated], atol=1e-14)
    np.testing.assert_allclose(q[cell], q2[cell], atol=1e-14)
    assert np.max(abs(q[~unrelated] - q2[~unrelated])) > 1e-5


def test_zero_offset(tiny):
    tr, _ = a16.splits(np.arange(len(tiny.N)))[0]
    D, reference, Z, y, _ = a16.fit_pair(tiny, tiny.lab, tr, 1.0, 1.0)
    take = np.isin(tiny.cc, tr)
    z, labels, weights = lc.compress(Z[take], y[take])
    initial = None
    for three, expected in enumerate(reference):
        initial = a.fit(D, z, labels, weights, np.zeros((len(z), D.K)), bool(three), initial)
        np.testing.assert_allclose(initial, expected, atol=1e-9, rtol=0)


def test_gate_has_no_label_input(monkeypatch):
    tmp_path = Path("unregistered")

    def forbidden(*args, **kwargs):
        pytest.fail("reached a label reader")

    monkeypatch.setattr(a17, "load", forbidden)
    monkeypatch.setattr(a17, "read_train", forbidden)
    assert "labels" not in inspect.signature(a.gate).parameters
    with pytest.raises(TypeError):
        a.gate(a.LAYOUT, 0, tmp_path, labels=[0])
    with pytest.raises(a17.Stop):
        a.load_layout(tmp_path / "labels.json")
    # Even an unexpected extra field in the registered layout must fail its pin.
    fake = tmp_path / "layout.json"
    monkeypatch.setattr(Path, "read_bytes", lambda self: b'{"labels":[0]}')
    monkeypatch.setattr(a, "LAYOUT", fake)
    with pytest.raises(a17.Stop):
        a.load_layout(fake)


@pytest.mark.parametrize("passed", [False, True])
def test_real_requires_committed_pass(monkeypatch, passed):
    def forbidden(*args, **kwargs):
        pytest.fail("loaded before verifying the gate")

    monkeypatch.setattr(a17, "load", forbidden)
    monkeypatch.setattr(a17, "committed", lambda p: {"passed": passed})
    # A bare boolean, even true, does not establish a complete matching gate.
    with pytest.raises((a17.Stop, KeyError)):
        a.real(Path("summary.json"))


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ((15, 15, 160), True),
        ((16, 15, 160), False),
        ((15, 16, 160), False),
        ((15, 15, 159), False),
        ((0, 0, 200), True),
    ],
)
def test_thresholds(counts, expected):
    assert a.passed(dict(zip(("W0a", "W0b", "W1"), counts, strict=True))) == expected


@pytest.mark.parametrize("name", ["W0a", "W0b", "W1"])
def test_failed_sets(name):
    failure = name != "W1"
    assert a.called(name, None, None, []) == failure
    null = [0.0] * 100
    null[0] = None
    assert a.called(name, 0.1, 2.0, null) == failure
    assert a.called(name, 0.1, 2.0, [2.0] * 4 + [0.0] * 96)
    assert not a.called(name, 0.1, 2.0, [2.0] * 5 + [0.0] * 95)
    assert not a.called(name, 0.0, 2.0, [0.0] * 100)
    assert not a.called(name, -0.1, 2.0, [0.0] * 100)
    assert a.called(name, 0.1, 2.0, [0.0] * 99) == failure


def test_mixing_stops():
    records = [dict(lane=i, pairs={w: [0.1, 0.1] for w in a.WORLD}) for i in range(a.MIX_REPS)]
    assert set(a.mixing(records)) == set(a.WORLD)
    for r in records:
        r["pairs"]["W1"][1] += 0.1
    with pytest.raises(a17.Stop):
        a.mixing(records)
    records[0]["pairs"]["W1"] = None
    with pytest.raises(a17.Stop):
        a.mixing(records)


def test_same_direction_and_exact_partition():
    n = 3
    r, j, w = 0.18, 2.65, a.AMPLITUDE
    mass = a.partition(n, r, j, w)[0]
    theta = (1 - r) * a.FREQ / a.FREQ.sum() + r * np.eye(11)
    expected = np.zeros(11)
    for i, k, z in itertools.product(range(11), repeat=n):
        e = j * ((i == k) + (i == z) + (k == z)) / 2 + w * np.prod(a.DIRECTION[[i, k, z]]) / 2
        expected += theta[:, i] * theta[:, k] * theta[:, z] * np.exp(e)
    np.testing.assert_allclose(mass * 6, expected, rtol=1e-12)


def test_refit_path(tiny, monkeypatch):
    seen = []

    def model(x, y, C, phase, fold, pool):
        seen.append((phase, fold))
        return np.zeros((x.shape[1], C)), np.full((C, y.shape[1]), 1 / y.shape[1])

    monkeypatch.setattr(a, "classes", model)
    monkeypatch.setattr(a, "SWEEPS", 2)
    monkeypatch.setattr(a, "MIX_SWEEPS", 8)
    gen = a.generator(tiny, 10)
    assert np.all(np.isfinite(a.simulate((gen, 10, 1, True))))
    assert seen == [(10, 5)] + [(11, i) for i in range(5)] * 2


def test_pinned_synthetic():
    layout = a.load_layout(a.LAYOUT)
    assert len(a.pin()) == 64
    d = a.synthetic(layout)
    y = a.draw(d, 0.18, 2.65, a.AMPLITUDE, a.rng(9))
    assert len(y) == d.N.sum()
    assert len(d.N) == 2859
    assert np.all((y >= 0) & (y < 11))


def test_incomplete_or_duplicate():
    rows = [(world, i, False) for world in ("W0a", "W0b", "W1") for i in range(200)]
    assert not a.summary(rows)["passed"]
    for bad in (rows[:-1], rows + [rows[0]], rows[:-1] + [rows[0]]):
        with pytest.raises(a17.Stop):
            a.summary(bad)


@pytest.mark.parametrize("g", [-0.1, 0.0, 0.1])
def test_exact_stopping(g):
    rng = np.random.default_rng(190)
    for hits in range(101):
        values = rng.permutation([2.0] * hits + [1.0] * (100 - hits)).tolist()
        expected = g > 0 and (hits + 1) / 101 < 0.05
        limit = (
            0 if g <= 0 else (np.flatnonzero(np.array(values) >= 2)[4] + 1 if hits >= 5 else 100)
        )

        def stream(values=values, limit=limit):
            for i, v in enumerate(values):
                assert i < limit
                yield v

        row = a.decide("W0a", g, 2.0, stream())
        assert row["used"] == limit
        assert row["called"] == expected
        assert row["null"] == values[:limit]
        assert row["reason"] == (
            "nonpositive_G" if g <= 0 else "fifth_exceedance" if hits >= 5 else "full"
        )


@pytest.mark.parametrize("world", a.WORLD)
def test_stopped_failures_and_resume(world):
    assert a.decide(world, 0.1, 2.0, [0.0] * 99) is None
    for values in ([None], [2.0] * 4 + [None]):
        row = a.decide(world, 0.1, 2.0, values)
        assert row["failed"] and row["used"] == len(values)
        assert row["called"] == (world != "W1")
    assert a.decide(world, None, None, [])["called"] == (world != "W1")
    assert a.decide(world, 0.1, 2.0, [2.0] * 5 + [None])["called"] is False


@pytest.mark.parametrize("world", a.WORLD)
def test_stop_across_lanes(world, monkeypatch):
    records = {}
    monkeypatch.setattr(Path, "exists", lambda self: self in records)
    n = 41 if world == "W1" else 16
    # Unfinished low indices and other worlds must not mask a final failure.
    for i in range(n + 1, 0, -1):
        records[a.GATE / f"{world}_{i * 2}" / "outer.json"] = dict(
            pin="x", world=world, index=i * 2, **a.decide(world, None, None, [])
        )
        if len(records) == n - 1:
            state, lanes = a.progress("x", records.__getitem__)
            assert len(lanes) == a.LANES and not state["passed"]
        if len(records) >= n:
            state, lanes = a.progress("x", records.__getitem__)
            assert not lanes and not state["passed"]
    assert state["reason"].startswith(world)
    assert state["boundary"][world] == n * 2
    assert state["extra_indices"][world] == [(n + 1) * 2]
    assert state["completed"][world] == n + 1
    assert state["outer_used"][world] == state["failures"][world] == n


def test_resume_in_order(monkeypatch):
    records = {}
    monkeypatch.setattr(Path, "exists", lambda self: self in records)
    monkeypatch.setattr(a, "read", records.__getitem__)
    monkeypatch.setattr(a, "save", records.__setitem__)
    monkeypatch.setattr(a, "world_data", lambda *args: (None, 123))
    monkeypatch.setattr(a, "statistic", lambda *args: (1.0, 2.0))
    monkeypatch.setattr(a, "generator", lambda *args: None)
    history = []

    def simulate(job):
        history.append(job[2])
        return (1.0, 2.0) if job[2] <= 5 else None

    monkeypatch.setattr(a, "simulate", simulate)
    folder = Path("invented")

    class Serial:
        map = staticmethod(map)

    for deadline in (4, 100):
        monkeypatch.setattr(a, "perf_counter", lambda: len(history))
        a.outer(None, "W0a", 0, Serial(), folder, "key", deadline)
        assert len(history) == min(deadline, 8)
    assert history == list(range(1, 9))
    row = records[folder / "outer.json"]
    assert row["used"] == 5 and not row["called"] and not row["failed"]
    assert records[folder / "outer.json"]["reason"] == "fifth_exceedance"


def test_complete_summary_and_invalid_prefix(monkeypatch):
    records = {}
    monkeypatch.setattr(Path, "exists", lambda self: self in records)
    for w in a.WORLD:
        for i in range(200):
            call = i < (160 if w == "W1" else 15)
            row = a.decide(w, 1.0, 1.0, [0.0] * 100) if call else a.decide(w, 0.0, 0.0, [])
            records[a.GATE / f"{w}_{i}" / "outer.json"] = dict(pin="x", world=w, index=i, **row)
    state, jobs = a.progress("x", records.__getitem__)
    assert state["passed"] and not jobs
    assert state["inner_used"] == {"W0a": 1500, "W0b": 1500, "W1": 16000}
    records[a.GATE / "W0a_0" / "outer.json"]["null"].pop()
    with pytest.raises(a17.Stop):
        a.progress("x", records.__getitem__)


def test_generator_failure_replay():
    def resumed():
        yield 1.0
        raise a.GeneratorFailure

    row = a.decide("W0a", 1.0, 1.0, resumed())
    assert row["reason"] == "generator_failure" and row["called"] and row["used"] == 1
    assert a.decide("W0a", 1.0, 1.0, a.replay(row)) == row


def test_real_uses_all_nulls_even_for_negative_gain(monkeypatch):
    # Exercise the real branch entirely in memory, with synthetic placeholders.
    from contextlib import nullcontext

    report = dict(passed=True, pin="test", mixing={})
    layout = {"coding": {"donor": {"levels": [0, 1]}}}
    monkeypatch.setattr(a, "pin", lambda: "test")
    monkeypatch.setattr(a, "collect", lambda: report)
    monkeypatch.setattr(a17, "committed", lambda p: layout if p == a.LAYOUT else report)
    monkeypatch.setattr(a17, "load", lambda *args, **kwargs: None)
    monkeypatch.setattr(a17, "split", lambda *args: (None, range(2859)))
    monkeypatch.setattr(a17, "structure", lambda *args: {})
    monkeypatch.setattr(a18, "subset", lambda *args: None)
    monkeypatch.setattr(a17, "configured", lambda *args: nullcontext())
    monkeypatch.setattr(a, "ProcessPoolExecutor", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(a, "statistic", lambda *args: (-1.0, -1.0))
    monkeypatch.setattr(a, "generator", lambda *args: None)
    monkeypatch.setattr(a, "null_scores", lambda gen, phase, n, *args: [2.0] * n)
    out = {}
    monkeypatch.setattr(a, "save", lambda path, row: out.update(row))
    a.real(Path("invented"))
    assert out["used"] == 999 and out["p"] == 1 and not out["called"]


def class_sample(seed, constant=False):
    random = np.random.default_rng(seed)
    n = 72
    x = np.column_stack((np.ones(n), random.integers(0, 2, n), random.integers(0, 3, n)))
    if constant:
        x[:, 1:] = [0, 2]
    component = random.integers(0, 4, n)
    prob = 0.72 * np.eye(4) + 0.07
    y = np.array([random.multinomial(6, prob[k]) for k in component], float)
    return x, y


def test_class_gradient():
    x, y = class_sample(15)
    design = a.group_design(x)
    C = 3
    v = np.random.default_rng(11).normal(size=C * (x.shape[1] + y.shape[1]))
    _, grad = a.class_loss(v, design, y, C)
    eps = 1e-5
    numeric = []
    for dv in eps * np.eye(len(v)):
        plus = a.class_loss(v + dv, design, y, C)[0]
        minus = a.class_loss(v - dv, design, y, C)[0]
        numeric.append((plus - minus) / (2 * eps))
    np.testing.assert_allclose(grad, numeric, rtol=1e-6, atol=1e-7)


def test_class_value_at_em_fit():
    x, y = class_sample(16)
    value, beta, prob = a18.em(x, y, 3, 42)
    v = np.r_[beta.ravel(), np.log(prob).ravel()]
    loss, _ = a.class_loss(v, a.group_design(x), y, 3)
    assert -loss == pytest.approx(value, abs=1e-10)


def class_value(x, y, model):
    b, p = model
    joint = a18.log_softmax(x @ b, axis=1) + y @ np.log(p).T
    return a18.logsumexp(joint, axis=1).sum() + 0.5 * np.log(p).sum() - 0.5 * (b[1:] ** 2).sum()


@pytest.mark.parametrize("seed,constant", [(31, False), (32, False), (33, True)])
def test_direct_vs_em(seed, constant):
    x, y = class_sample(seed, constant)
    if constant:
        y = np.column_stack((y, np.zeros(len(y))))
    ref = class_value(x, y, a18.fit_classes(x, y, 11, seed, 0))
    beta, prob = a.classes(x, y, 11, seed, 0)
    direct = class_value(x, y, (beta, prob))
    print(f"seed {seed} direct {direct:.8f} EM {ref:.8f} difference {direct - ref:+.8f}")
    assert direct >= ref - 0.5
    assert np.all(prob > 0)
    np.testing.assert_allclose(prob.sum(axis=1), 1.0)
    if constant:
        np.testing.assert_array_equal(beta[1:], 0)
        assert np.isfinite(np.log(softmax(np.array([1.0, 1.0, 3.0]) @ beta) @ prob)).all()


def test_direct_drops_failed_starts(monkeypatch):
    from types import SimpleNamespace

    x, y = class_sample(17)
    attempts = []

    def fake(fun, v, **kwargs):
        attempts.append(1)
        i = len(attempts)
        v[0] = i
        return SimpleNamespace(success=i in (3, 5, 7), x=v, fun=abs(i - 5))

    monkeypatch.setattr(a, "minimize", fake)
    beta, _ = a.classes(x, y, 11, 5, 0)
    assert len(attempts) == 10 and beta[0, 0] == 5
    with pytest.raises(a16.a12.FoldProblem):
        a.classes(x, y, 11, 5, 0)
    assert len(attempts) == 20


def test_sweep_and_mixing_coverage(monkeypatch):
    from contextlib import nullcontext

    sweep = a.HERE.parent / "sweeps/lead1216_a19_gate_2026_12_27.txt"
    lines = sweep.read_text(encoding="utf8").splitlines()
    assert len(lines) == a.LANES == 20
    records = {}
    monkeypatch.setattr(a, "load_layout", lambda path: {})
    monkeypatch.setattr(a, "pin", lambda: "pin")
    monkeypatch.setattr(a17, "configured", lambda *args: nullcontext())
    monkeypatch.setattr(
        a,
        "ProcessPoolExecutor",
        lambda *args, **kwargs: nullcontext(type("Pool", (), {"map": staticmethod(map)})()),
    )
    monkeypatch.setattr(a, "mix_job", lambda job: [job[2], job[2]])
    monkeypatch.setattr(a, "save", records.__setitem__)
    monkeypatch.setattr(Path, "exists", lambda self: self in records)
    for lane, line in enumerate(lines):
        assert line.endswith(
            f" {lane} experiments/results_lead1216/a19/gate/lane_{lane}"
            f" --workers 4 --seconds {a.WORK_SECONDS}"
        )
        a.gate(a.LAYOUT, lane, a.GATE / f"lane_{lane}")
    assert len(records) == a.MIX_REPS == 40
    for i in range(40):
        row = records[a.GATE / f"lane_{i}/mix.json"]
        assert row["lane"] == i
        assert row["pairs"] == dict.fromkeys(a.WORLD, [i, i])


def test_continuation_and_serial_starts(tiny, monkeypatch):
    steps = []

    def chain(d, model, D, B, random, sweeps, initial=None):
        steps.append((random, sweeps, initial))
        return d.lab

    def stat(d, phase, pool=None):
        assert pool is None
        return phase, 0.0

    monkeypatch.setattr(a, "gibbs", chain)
    monkeypatch.setattr(a, "statistic", stat)
    gen = (tiny, None, None)
    assert a.simulate((gen, 20, 1, True)) == (21, 21)
    assert a.simulate((gen, 20, 2, False)) == (22, 0.0)
    assert [s[1] for s in steps] == [1000, 3000, 1000]
    assert steps[1][0] is steps[0][0] and steps[1][2] is tiny.lab
    assert steps[0][2] is steps[2][2] is None


def test_fixed_interleaving_and_budget():
    jobs = [a.lane_jobs(i) for i in range(a.LANES)]
    assert a.WORK_SECONDS == 18000 and a.BATCH == 4
    assert all(len(j) == 30 for j in jobs)
    assert all([w for w, i in j] == list(a.WORLD) * 10 for j in jobs)
    assert {p for j in jobs for p in j} == {(w, i) for w in a.WORLD for i in range(200)}
    assert all(i % 20 == lane for lane, j in enumerate(jobs) for _, i in j)


def test_multiple_outers_then_resume(monkeypatch):
    from contextlib import nullcontext

    records = {}
    monkeypatch.setattr(a, "load_layout", lambda path: {})
    monkeypatch.setattr(a, "pin", lambda: "pin")
    monkeypatch.setattr(a, "missing_mix", lambda: [])
    monkeypatch.setattr(a, "check_mix", lambda *args: {})
    monkeypatch.setattr(a17, "configured", lambda *args: nullcontext())
    monkeypatch.setattr(a, "ProcessPoolExecutor", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(Path, "exists", lambda self: self in records)
    monkeypatch.setattr(a, "read", records.__getitem__)
    monkeypatch.setattr(a, "perf_counter", lambda: len(records))
    seen = []

    def outer(layout, w, i, pool, folder, key, deadline):
        seen.append((w, i))
        records[folder / "outer.json"] = dict(
            pin=key, world=w, index=i, **a.decide(w, -1.0, -1.0, [])
        )

    monkeypatch.setattr(a, "outer", outer)
    for n in (4, 8):
        a.gate(a.LAYOUT, 3, a.GATE / "lane_3", seconds=4)
        assert seen == a.lane_jobs(3)[:n]


def test_missing_mix_status(monkeypatch, capsys):
    monkeypatch.setattr(a, "missing_mix", lambda: [2, 22, 39])
    a.status()
    out = capsys.readouterr().out
    assert "[2, 22, 39]" in out and "[3, 20]" in out


def test_mixing_roundoff_only():
    def report(delta):
        return dict(
            pin="x", passed=True, counts={"W1": 160}, mixing={"W1": dict(delta=delta, se=0.01)}
        )

    ref = report(0.001)
    near = report(0.001 + 1e-14)
    assert a.same_summary(near, ref)
    assert not a.same_summary(report(0.001 + 1e-8), ref)
    for change in (dict(pin="y"), dict(passed=False), dict(counts={"W1": 159})):
        assert not a.same_summary(dict(near, **change), ref)


def test_atomic_save_and_conflict(monkeypatch):
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=Path.cwd()) as folder:
        check_atomic_save(Path(folder), monkeypatch)


def check_atomic_save(tmp_path, monkeypatch):
    path = tmp_path / "result.json"
    original = Path.replace
    events = []

    def replace(self, dest):
        assert self.parent == dest.parent and self != dest
        events.append(a.read(self))
        return original(self, dest)

    monkeypatch.setattr(Path, "replace", replace)
    a.save(path, {"v": (1, 2)})
    a.save(path, {"v": [1, 2]})
    with pytest.raises(a.Stop):
        a.save(path, {"v": 3})
    assert events == [{"v": [1, 2]}] and a.read(path) == events[0]

    def interrupted(self, dest):
        raise OSError

    monkeypatch.setattr(Path, "replace", interrupted)
    with pytest.raises(OSError):
        a.save(tmp_path / "interrupted.json", {"v": 0})
    assert list(tmp_path.iterdir()) == [path]


def test_partial_batch_and_real_tail(monkeypatch):
    records = {}
    folder = Path("invented")
    records[folder / "null_1.json"] = dict(index=1, phase=2, pin="x", result=[1.0, 1.0])
    monkeypatch.setattr(Path, "exists", lambda self: self in records)
    monkeypatch.setattr(a, "save", records.__setitem__)
    monkeypatch.setattr(a, "read", records.__getitem__)
    sizes = []

    class Pool:
        def map(self, fn, jobs):
            sizes.append(len(jobs))
            return [(1.0, j[2]) for j in jobs]

    scores = a.null_scores("gen", 2, 999, Pool(), folder, "x", float("inf"))
    assert scores == list(range(1, 1000))
    assert sizes == [3] + [4] * 248 + [3]
