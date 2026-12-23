import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import lead1216_a13 as m  # noqa: E402

a = m.a12
lc = m.lc
yes = dict(G=1, t=2, p=0.02, failed=False)
no = dict(G=-1, t=-1, p=0.8, failed=False)
bad = dict(failed=True)


def test_seeds():
    seen = set(range(a.SEED_PEN, a.SEED_PEN + a.PEN_SETS))
    for arm, j in a.ARM_ID.items():
        for base, n in [(a.SEED_ARM, a.ARMS[arm]["sets"]), (a.SEED_PILOT, 50)]:
            seen.update(range(base + 10000 * j, base + 10000 * j + n))
    for step, n in m.SIZE.items():
        arms = (
            ["N2"]
            if step == "pilot-n2"
            else list(map(str, range(7)))
            if step.startswith("power")
            else m.NULLS
        )
        for arm in arms:
            seeds = {m.seed(step, arm, i) for i in range(n)}
            assert len(seeds) == n and seen.isdisjoint(seeds)
            seen.update(seeds)


def test_order():
    assert m.K == 3841
    assert m.calibration([dict(yes, t=i) for i in range(4000)])["c"] == 3840
    assert m.calibration([no] * 4000)["c"] == -np.inf
    assert m.calibration([yes] * 3840 + [bad] * 160)["c"] == np.inf
    for f in (40, 41):
        assert m.calibration([yes] * (4000 - f) + [bad] * f)["passed"] == (f == 40)
    assert not m.reject(yes, 2) and not m.reject(dict(yes, G=0), 1)
    assert not m.reject(dict(lc.g_test([1.0, 1.0]), failed=False), 0)


@pytest.mark.parametrize("x,f", [(271, 60), (272, 60), (271, 61)])
def test_limits(x, f):
    rows = [bad] * f + [yes] * (x - f) + [no] * (6000 - x)
    r = m.report(rows, 1)
    assert (r["upper"] <= 0.05) == (x <= 271)
    assert r["passed"] == (x <= 271 and f <= 60)
    assert m.impossible(rows[:300], 1) != r["passed"]
    assert not m.report(rows[:-1], 1)["passed"]


def test_rows():
    rows = [dict(no, set=i, seed=m.seed("calibrate", "N0", i)) for i in range(100)]
    m.check_rows(rows, "calibrate", "N0", 0)
    for block in (rows[:-1], rows[:-1] + rows[:1], rows[:-1] + [dict(rows[-1], set=4000)]):
        with pytest.raises(ValueError):
            m.check_rows(block, "calibrate", "N0", 0)
    with pytest.raises(ValueError):
        m.collect({("N0", 0): rows}, "calibrate", "N0")


@pytest.fixture
def tmp_path():
    with tempfile.TemporaryDirectory() as folder:
        yield Path(folder)


def test_hash(tmp_path):
    p = tmp_path / "part.json"
    m.save(p, {"code": "one"})
    with pytest.raises(ValueError):
        m.read(p, {"code": "two"})
    with pytest.raises(FileExistsError):
        m.save(p, {})


def test_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(a, "Layout", lambda _: None)
    monkeypatch.setattr(m, "header", lambda _: {})
    monkeypatch.setattr(m, "gate", lambda *_: True)
    monkeypatch.setattr(m, "file_sha", lambda _: "fake")
    with pytest.raises(FileNotFoundError, match="cutoff"):
        m.main(["validate", "fake", tmp_path, "pin", "N1", "0", "100"])


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.setattr(a, "Layout", lambda _: None)
    monkeypatch.setattr(m, "header", lambda _: {"layout_sha256": "fake"})
    monkeypatch.setattr(m, "OLD", tmp_path)
    g = {"pass": True, "check1_pass": True, "check2_pass": True}
    for arm in m.NULLS:
        path = m.pilot_path(tmp_path, arm)
        if arm == "N2":
            m.save(
                path,
                {"layout_sha256": "fake"},
                arm=arm,
                seeds=[m.seed("pilot-n2", arm, i) for i in range(50)],
                gate=g,
            )
        else:
            a.save(
                str(path),
                dict(
                    layout_sha256="fake",
                    config=a.CONFIG,
                    code_sha256=a.core_sha(),
                    step="pilot",
                    arm=arm,
                    gate=g,
                ),
            )
    fake_scores(monkeypatch, lambda i: yes)
    return lambda step, *args: m.main([step, "fake", tmp_path, *map(str, args)])


def fake_scores(monkeypatch, fn):
    monkeypatch.setattr(
        a,
        "pmap",
        lambda _, args: [dict(fn(i), set=i, seed=m.seed(step, arm, i)) for _, step, arm, i in args],
    )


def test_freeze_files(job, tmp_path):
    for arm in m.NULLS:
        job("calibrate", arm, 0, 4000)
    block = tmp_path / "calibrate_N0_0.json"
    raw = block.read_bytes()
    block.write_bytes(raw.replace(b'"G": 1', b'"G": 3'))
    with pytest.raises(ValueError, match="checksum"):
        job("freeze")
    block.write_bytes(raw)
    job("freeze")
    p = tmp_path / "cutoff.json"
    d = m.read(p, {})
    assert len(d["inputs"]) == 287 and d["passed"] and d["cutoff"] == 2
    pin = m.file_sha(p)
    job("validate", pin, "N0", 0, 100)
    v = tmp_path / "validation.json"
    m.save(v, dict(layout_sha256="fake", n2_sha256=d["n2_sha256"], cutoff_sha256=pin), passed=True)
    vp = m.file_sha(v)
    v.write_bytes(v.read_bytes() + b" ")
    with pytest.raises(ValueError, match="validation.json file digest"):
        job("power-pilot", pin, vp, 0)
    p.write_bytes(p.read_bytes() + b" ")
    with pytest.raises(ValueError, match="cutoff.json file digest"):
        job("validate", pin, "N1", 0, 100)
    pilot = tmp_path / "pilot_N2.json"
    pilot.write_bytes(pilot.read_bytes() + b" ")
    with pytest.raises(ValueError, match="n2_sha256"):
        job("freeze")


def test_failed_pilot(job, tmp_path):
    p = tmp_path / "pilot_N2.json"
    d = m.read(p, {})
    d["gate"]["pass"] = False
    d.pop("sha256")
    d.pop("filename")
    p.unlink()
    m.save(p, d)
    for step in (
        "calibrate",
        "freeze",
        "validate",
        "summarise-validation",
        "power-pilot",
        "power",
        "summarise-power",
    ):
        with pytest.raises(ValueError, match="N2 pilot failed"):
            job(step)


def test_split(tmp_path, monkeypatch):
    def run(root, start, stop):
        m.run_range(root, {}, None, "validate", "N0", start, stop, 1)

    fake_scores(monkeypatch, lambda i: no)
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="prefix"):
        run(other, 3000, 6000)
    run(other, 0, 6000)
    run(tmp_path, 0, 3000)
    run(tmp_path, 3000, 6000)

    def summary(root):
        return m.report(m.collect(m.parts(root, {}, "validate"), "validate", "N0"), 1)

    assert summary(other) == summary(tmp_path)
    with pytest.raises(ValueError, match="missing arm"):
        m.validation_report(m.parts(other, {}, "validate"), 1)


def test_cross_stop(tmp_path, monkeypatch):
    fake_scores(monkeypatch, lambda i: yes if i < 270 or i >= 3000 else no)

    def run(start, end):
        m.run_range(tmp_path, {}, None, "validate", "N0", start, end, 1)

    run(0, 3000)
    run(3000, 6000)

    def summary():
        return m.validation_report(m.parts(tmp_path, {}, "validate"), 1)

    r = summary()
    assert r["N0"]["x"] == 370 and r["N0"]["n"] == 3100 and r["N1"]["status"] == "not run"
    with pytest.raises(ValueError, match="already stopped"):
        run(3100, 3200)
    rows = [dict(no, set=i, seed=m.seed("validate", "N0", i)) for i in range(3100, 3200)]
    m.save(tmp_path / "validate_N0_3100.json", {}, rows=rows, start=3100, arm="N0")
    with pytest.raises(ValueError, match="after stop"):
        summary()
    with pytest.raises(ValueError, match="after stop"):
        run(3200, 3300)


def test_interrupt(tmp_path, monkeypatch):
    p = tmp_path / "validate_N0_0.json"
    with monkeypatch.context() as ctx:

        def interrupt(fd):
            raise OSError("interrupted")

        ctx.setattr(m.os, "fsync", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            m.save(p, {})
    assert not p.exists() and not m.parts(tmp_path, {}, "validate")
    fake_scores(monkeypatch, lambda i: no)
    m.run_range(tmp_path, {}, None, "validate", "N0", 0, 100, 1)
    assert p.exists()


def test_calibration_details():
    rows = [dict(yes, t=i) for i in range(1, 4000)] + [bad]
    d = m.freeze(dict.fromkeys(m.NULLS, rows))["arms"]["N0"]
    assert list(d["quantiles_pct"].values()) == [
        40,
        200,
        1000,
        2000,
        3000,
        3600,
        3800,
        3840,
        3900,
        3960,
    ]
    assert d["rate"] == 158 / 4000 and d["rate_with_failures"] == 159 / 4000
    groups = dict.fromkeys(m.NULLS, [dict(yes, t=0)] * 4000)
    assert m.freeze(groups)["cutoff"] == 0
    groups["N1"] = [no] * 4000
    assert not m.freeze(groups)["passed"]


def test_exact_power():
    d = m.report([yes] * 10, 1, True)
    assert d["lower"] == pytest.approx(0.05**0.1)
    assert d["interval"] == pytest.approx([0.025**0.1, 1])
    for f in (10, 11):
        assert m.report([bad] * f + [yes] * (1000 - f), 1, True)["passed"] == (f == 10)


def test_windows():
    p = m.LongPilot(4, 1)
    for i in range(1, 4201):
        p.update(0, i, [i])
    assert p.h == 2000 and p.sweeps == 4200 and p.xprod[0, 0] == 200
    assert list(p.x0[:2, 0]) == [201, 2201]
    assert list(p.xps[:, 0, 0]) == list(range(401, 1200, 10))
    assert list(p.late[0, :, 0]) == list(range(3701, 4201))
    assert lc.PilotSet(4, 1).sweeps == 2200


def test_scale():
    d = lc.Design(6, 12)

    def draw(j):
        with m.generator(j):
            assert a.ARMS[j] == dict(a.ARMS["N1"], W=m.GRID[int(j)])
            return a.truth(d, j, np.random.default_rng(2))

    x, o, _ = draw("0")
    y, q, _ = draw("2")
    np.testing.assert_allclose(o, q)
    np.testing.assert_allclose(x[: d.W0], y[: d.W0], atol=1e-12)
    np.testing.assert_allclose(2 * x[d.W0 :], y[d.W0 :])


def test_gain(tmp_path):
    p = tmp_path / "fake.tsv"
    a.standin(p)
    lay = a.Layout(p)
    lab = a.simulate(lay, "N2", 5, sweeps=30)
    cl = lc.Clones(lay.cc, lab, lay.X, 6)
    expected = lc.g_test(
        a.gains(cl, lay.animal, 10, "animal", lc.folds(np.arange(cl.nc), 5, 0), [])
    )
    got = m.analyse(lay, lab)
    for key in ("G", "t", "p"):
        assert got[key] == expected[key]


def test_power():
    pts = [m.report([no] * 1000, 0, True) for _ in m.GRID]
    assert m.power_map(pts)["s80"] == "80% not reached on the tested grid"
    pts[1] = m.report([yes] * 800 + [no] * 190 + [bad] * 10, 0, True)
    assert m.power_map(pts)["s80"] == 0.75 and m.power_map(pts)["decreases"]
    pts[2] = m.report([yes] * 989 + [bad] * 11, 0, True)
    assert m.power_map(pts)["s80"] == "unresolved"


def test_gap_beside_failed_arm():
    rows = {
        ("N0", b): [dict(yes, set=i) for i in range(b, b + 100)] for b in (0, 100, 200)
    }  # 300 false positives: N0 has failed
    r = m.validation_report(rows, 1)
    assert r["N0"]["status"] == "failed" and r["N1"]["status"] == "not run"
    part = [dict(no, set=i) for i in range(100)]
    assert m.validation_report({**rows, ("N1", 0): part}, 1)["N1"]["status"] == "incomplete"
    for gap in ({("N1", 0): part, ("N1", 200): part}, {("N1", 100): part}):
        with pytest.raises(ValueError, match="gap in N1"):
            m.validation_report({**rows, **gap}, 1)


@pytest.mark.parametrize("step", ["calibrate", "validate"])
def test_input_manifest(step):
    pilots = m.NULLS if step == "calibrate" else ["N2"]
    names = [f"pilot_{x}.json" for x in pilots]
    names = names if step == "calibrate" else ["cutoff.json", *names]
    names += [f"{step}_{x}_{b}.json" for x in m.NULLS for b in range(0, m.SIZE[step], 100)]
    good = [dict(filename=n, sha256="a" * 64) for n in names]
    known = {"pilot_N2.json": "a" * 64}
    m.check_inputs(dict(inputs=good), step, known)
    for wrong in (
        None,
        good[:-1],
        good[:-1] + good[:1],
        good[:-1] + [dict(filename=names[-1], sha256="A" * 64)],
        good[:-1] + [dict(filename=names[-1])],
        good[:-1] + [dict(filename=names[-1], sha256=int("1" * 64))],
    ):
        with pytest.raises(ValueError, match="input"):
            m.check_inputs(dict(inputs=wrong), step, known)
    with pytest.raises(ValueError, match="input digest mismatch"):
        m.check_inputs(dict(inputs=good), step, {"pilot_N2.json": "b" * 64})


def test_normal_run(job, tmp_path):
    """Every arm passes, one job per arm: no step may refuse, and the last summary is complete."""
    for arm in m.NULLS:
        job("calibrate", arm, 0, 4000)
    job("freeze")
    pin = m.file_sha(tmp_path / "cutoff.json")
    for arm in m.NULLS:
        job("validate", pin, arm, 0, 6000)
    job("summarise-validation", pin)
    v = tmp_path / "validation.json"
    vpin, d = m.file_sha(v), m.read(v, {})
    assert d["passed"] and len(d["inputs"]) == 422
    head = {k: d[k] for k in ("layout_sha256", "n2_sha256", "cutoff_sha256")}
    g = {"pass": True, "check1_pass": True, "check2_pass": True}
    for j in map(str, range(7)):
        seeds = [m.seed("power-pilot", j, i) for i in range(50)]
        path = m.pilot_path(tmp_path, j)
        m.save(path, dict(head, validation_sha256=vpin), arm=j, seeds=seeds, gate=g)
        job("power", pin, vpin, j, 0, 1000)
    job("summarise-power", pin, vpin)
    r = m.read(tmp_path / "power.json", {})
    assert r["complete"] and r["s80"] == "80% not reached on the tested grid"
