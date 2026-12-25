"""Only invented inputs. No external dataset or oracle access."""

import gzip
import itertools
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import gse341480_test as g  # noqa: E402


def test_serialized_structure():
    import pandas as pd
    from rdata.conversion import convert_python_to_r_data
    from rdata.unparser import unparse_data

    frame = pd.DataFrame(
        dict(
            mouse=["m", "m"],
            clone_index=[1, 1],
            injection_date=["a", "a"],
            region=pd.Categorical(["x", "y"]),
            celltype=["unused"] * 2,
            **{"orig.ident": [1, 1]},
        ),
        index=pd.Index(["i", "j"], dtype=object),
    )
    raw = gzip.compress(unparse_data(convert_python_to_r_data(frame)))
    assert list(g.structure_rows(raw)) == [
        ("i", "m", "1", "a", "x"),
        ("j", "m", "1", "a", "y"),
    ]


def word(v):
    return struct.pack(">i", v)


def char(raw):
    return word(9) + word(len(raw)) + raw


def sym(name):
    return word(1) + char(name)


def ints(*values):
    return word(13) + word(len(values)) + b"".join(map(word, values))


def real(*values):
    return word(14) + word(len(values)) + struct.pack(">" + "d" * len(values), *values)


def strings(*values):
    return word(16) + word(len(values)) + b"".join(map(char, values))


def attrs(**values):
    return b"".join(word(1026) + sym(k.encode()) + v for k, v in values.items()) + word(254)


def alt(kind, state):
    info = word(2) + sym(kind) + word(2) + sym(b"base") + word(2) + ints(13) + word(254)
    return word(238) + info + state + word(254)


def fixture(extra, rows=None):
    seq = alt(b"compact_intseq", real(2, 4, 1))
    deferred = alt(b"deferred_string", word(2) + seq + ints(0))
    wrap = alt(b"wrap_string", word(2) + strings(b"N", b"S") + ints(0, 0))
    names = strings(*(a.encode() for a in (*g.FIELDS, *extra)))
    prefix = b"X\n" + word(3) + word(0) * 2 + word(5) + b"UTF-8" + word(531) + word(len(extra) + 4)
    prefix += strings(b"m", b"m") + real(1.25, 1.2500000000000002) + deferred + wrap
    return (
        prefix
        + b"".join(extra.values())
        + attrs(names=names, **{"row.names": rows or ints(-2147483648, -2)})
    )


def test_forbidden_payloads(monkeypatch):
    forbidden = [
        struct.pack(">dd", 9832.5, 2314.25),
        word(2) + word(1),
        b"never-one",
        b"never-two",
        b"ignored-value",
        b"another-value",
    ]
    cols = {
        "orig.ident": word(14) + word(2) + forbidden[0],
        "celltype_broad": word(525)
        + word(2)
        + forbidden[1]
        + attrs(levels=strings(*forbidden[2:4])),
        "celltype_sub": strings(*forbidden[4:]),
    }
    frame = fixture(cols)
    spans = []
    offset = frame.index(cols["orig.ident"])
    for data in forbidden:
        i = frame.index(data, offset)
        spans.append((i, i + len(data)))
        offset = i + len(data)
    original = g.XDR.read
    skip = g.XDR.skip
    skipped = []

    def instrument(self, n):
        pos = self.stream.tell()
        assert all(pos + n <= a or pos >= b for a, b in spans)
        return original(self, n)

    def trace(self, n):
        pos = self.stream.tell()
        skipped.append((pos, pos + n))
        skip(self, n)

    monkeypatch.setattr(g.XDR, "read", instrument)
    monkeypatch.setattr(g.XDR, "skip", trace)
    assert list(g.structure_rows(gzip.compress(frame))) == [
        ("1", "m", "1.25", "4", "N"),
        ("2", "m", "1.2500000000000002", "5", "S"),
    ]
    assert all(skipped.count(span) == 2 for span in spans)


def test_fail_closed_and_wrappers():
    for bad in [word(99), alt(b"unknown", ints(1)), word(16) + word(1) + word(14)]:
        with pytest.raises(ValueError):
            list(g.structure_rows(gzip.compress(fixture({"extra": bad}))))
    with pytest.raises(ValueError):
        list(g.structure_rows(gzip.compress(fixture({}, ints(-2147483648, -4)))))
    for kind, v in [(b"wrap_integer", ints(1, 2)), (b"wrap_real", real(1, 2))]:
        rows = alt(kind, word(2) + v + ints(0, 0))
        assert [r[0] for r in g.structure_rows(gzip.compress(fixture({}, rows)))] == ["1", "2"]


def test_extension_timeout(monkeypatch):
    monkeypatch.setitem(g.SETTINGS, "extension_seconds", 0)
    result, _ = g.simulate([((1, 0, 0, 3), 20, 12)], "equal", 2, {"3": 60, "6": 60})
    assert result["6"] == {"invalid": "timeout"} and "p" in result["3"]


def test_exhausted_extension_cannot_win(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "OUT", tmp_path)
    monkeypatch.setattr(g, "NULLS", ("equal",))
    monkeypatch.setattr(g, "PLANTS", ("equal_up_2",))
    monkeypatch.setattr(g, "STRESS", ("batch",))
    monkeypatch.setattr(g, "ARMS", g.NULLS + g.PLANTS + g.STRESS)
    monkeypatch.setattr(g, "REPS", {a: 2 for a in g.ARMS})
    monkeypatch.setitem(g.SETTINGS, "extension_seconds", 0)
    meta = {"caps": {"3": 60, "6": 60}}
    for arm in g.ARMS:
        g.piece([((0, 0, 0, 3), 10, 10)], meta, arm, 0, 2)
    g.summarize(meta)
    report = g.read_json(tmp_path / "summary.json")
    assert set(report["stats"]) == {"3", "6"}
    combined = report["stats"]["6"]
    assert all(v["overruns"] == 2 and v["mean_g"] is None for v in combined.values())
    assert combined["equal"]["rate"] == 1
    assert combined["equal_up_2"]["rate"] == 0
    assert combined["batch"]["rate"] is None
    assert report["sensitivity"]["6"] is None
    assert report["decision"] != "3-6"


def test_enumeration():
    g.selftest()
    for n in range(4, 7):
        x = g.compositions(n)
        tables = {}
        for ids in itertools.combinations_with_replacement(range(len(x)), 3):
            xx = x[list(ids)]
            key = tuple(map(int, g.pairs(xx).sum(0)))
            t = int((xx.min(1) > 0).sum())
            if key in tables and tables[key] != t:
                assert (g.dynamic(n, key) > 0).sum() >= 2
                break
            tables[key] = t
        else:
            pytest.fail("no informative three-clone table")


def test_structure_only(monkeypatch, tmp_path):
    parsed = [("i", "b", "1", "a", "x"), ("j", "b", "1", "a", "y")]
    blob, counts = g.split(parsed)
    assert counts == [["a", 0, None, 2, "train", 1]]
    assert len(blob) == 13
    with pytest.raises(ValueError):
        g.split(parsed + parsed)
    p = g.partitions
    path = tmp_path / "map.bin"
    path.write_bytes(blob)
    g.save(tmp_path / "gse341480_structure.json", {"map_sha256": g.digest(blob)})
    monkeypatch.setitem(g.SPEC, "fixed_file", str(path))
    p._fixed_from_file.cache_clear()
    try:
        assert p.partition_of(g.NAME, p.gse341480_key("b", "1")) == "train"
        with pytest.raises(KeyError):
            p.partition_of(g.NAME, p.gse341480_key("other", "1"))
    finally:
        p._fixed_from_file.cache_clear()


def test_selection_and_support():
    assert g.choose({0: (6, np.array([1, 11, 5, 1]), None)}) == (0, 1, 2)
    assert g.choose({0: (1, np.array([0, 1, 1, 1]), None)}) == (1, 2, 3)
    assert g.choose({0: (1, np.ones(4), None)}) == (0, 1, 2)
    grid = [((b, b, 0, 3), 20, 12) for b in range(2)]
    for arm in g.ARMS:
        results, _ = g.simulate(grid, arm, 1, {"3": 60})
        assert 0 < results["3"]["p"] <= 1
    result, _ = g.simulate([((0, 0, 0, 3), 1, 1)], "equal", 1, {"3": 60})
    assert result["3"]["stopped"]


def test_benchmark_decision():
    times = {
        s: {cap: {p: [1.0] * 100 for p in g.PROFILES} for cap in ("60", "120")} for s in ("3", "6")
    }
    times["3"]["120"]["skew"] = [6.0] * 100
    assert g.select_caps(times) == {"3": 60, "6": 120}
    times["6"]["120"]["equal"] = [6.0] * 100
    assert g.select_caps(times) == {"3": 60, "6": 60}
    table = {s: {a: {"rate": 0.06 if a in g.NULLS else 0.8} for a in g.ARMS} for s in ("3", "6")}
    assert g.decision(table) == "3"
    for arm in g.PLANTS:
        table["6"][arm]["rate"] = 0.81
    assert g.decision(table) == "3-6"
    table["6"]["four"]["rate"] = 0.061
    assert g.decision(table) == "3"
    table["3"]["equal_up_2"]["rate"] = 0.799
    assert g.decision(table) == "stop"


def test_invented_runtime():
    grid = [((b % 8, b, r, 3), 36, 18) for b in range(27) for r in range(5)]
    for profile in g.PROFILES:
        result, seconds = g.simulate(grid, profile, 42, {"3": 120})
        print(profile, "synthetic 2430 A triples", round(seconds, 4), "seconds")
        assert result["3"]["brains"] > 0


def test_collection(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "OUT", tmp_path)
    monkeypatch.setattr(g, "ARMS", ("equal",))
    monkeypatch.setattr(g, "REPS", {"equal": 2, "batch": 4})
    meta = {"caps": {"3": 60}}
    g.piece([((0, 0, 0, 3), 10, 10)], meta, "equal", 0, 2)
    paths = list(tmp_path.glob("piece*"))
    g.collect(paths, meta)
    for bad in ([], paths * 2):
        with pytest.raises(ValueError):
            g.collect(bad, meta)
    with pytest.raises(ValueError):
        g.collect(paths, {**meta, "extra": 1})
    assert (
        g.stats(
            "batch",
            [
                {"g": 0.0, "p": p, "brains": 1, "clones": 1, "stopped": False, "influence": False}
                for p in (0.05, 0.0499, 1.0, 0.8)
            ],
        )["rate"]
        == 0.25
    )


def test_receipt_integrity(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "MAP", tmp_path / "map.bin")
    monkeypatch.setattr(g, "STRUCT", tmp_path / "receipt.json")
    blob = b"synthetic-map"
    g.MAP.write_bytes(blob)
    rows = [["age", 0, "region", 3, "train", 10]]
    checked = []
    monkeypatch.setattr(g, "validate", checked.append)
    receipt = dict(
        settings={"salt": g.SPEC["salt"], "reps": 2000},
        inputs={"old.py": "prior"},
        map_sha256=g.digest(blob),
        source_sha256=g.SOURCE_SHA256,
        rows=rows,
    )
    g.save(g.STRUCT, receipt)
    grid, meta = g.inputs()
    assert grid == g.layout(rows) and checked == [rows]
    assert meta["inputs"] == g.hashes() and "gse341480_test.py" in meta["inputs"]
    assert not {"sealed.py", "partitions.py"}.intersection(meta["inputs"])
    assert meta["map"] == g.digest(blob) and meta["settings"]["salt"] == g.SPEC["salt"]
    g.MAP.write_bytes(b"S" + blob[1:])
    with pytest.raises(ValueError, match="map SHA256"):
        g.inputs()
    g.MAP.write_bytes(blob)
    receipt["settings"]["salt"] = "wrong"
    g.STRUCT.write_bytes(g.canonical(receipt))
    with pytest.raises(ValueError, match="salt"):
        g.inputs()
    receipt["settings"]["salt"] = g.SPEC["salt"]
    receipt["source_sha256"] = "0" * 64
    g.STRUCT.write_bytes(g.canonical(receipt))
    with pytest.raises(ValueError, match="source SHA256"):
        g.inputs()


def test_partial_overruns(monkeypatch):
    monkeypatch.setattr(g, "REPS", {"equal": 3, "equal_up_2": 3, "batch": 3})
    row = dict(p=1.0, g=0.3, brains=2, clones=4, stopped=False, influence=False)
    sample = [row, {"invalid": "timeout"}, dict(row, p=0.01)]
    for arm, rate in [("equal", 2 / 3), ("equal_up_2", 1 / 3), ("batch", 1 / 2)]:
        result = g.stats(arm, sample)
        assert result["overruns"] == 1 and result["completed"] == 2
        assert result["mean_g"] == pytest.approx(0.3)
        assert result["rate"] == pytest.approx(rate)
        assert result["rate_denominator"] == (2 if arm == "batch" else 3)


def test_unequal_collection(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "OUT", tmp_path)
    monkeypatch.setattr(g, "ARMS", ("equal", "batch"))
    monkeypatch.setattr(g, "REPS", {"equal": 5, "batch": 2})
    grid = [((0, 0, 0, 3), 10, 10)]
    meta = {"caps": {"3": 60}}
    for arm in g.ARMS:
        g.piece(grid, meta, arm, 0, 2)
    with pytest.raises(ValueError, match="incomplete"):
        g.collect(tmp_path.glob("piece*"), meta)
    with pytest.raises(ValueError, match="range"):
        g.piece(grid, meta, "batch", 2, 5)
    g.piece(grid, meta, "equal", 2, 5)
    groups, _ = g.collect(tmp_path.glob("piece*"), meta)
    assert {arm: len(group) for arm, group in groups.items()} == g.REPS


def test_sweep_coverage():
    sweep = g.HERE.parent / "sweeps" / "gse341480_sim.txt"
    lines = sweep.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 40
    positions = dict.fromkeys(g.ARMS, 0)
    pieces = 0
    for i, line in enumerate(lines):
        group, start, end = line.split()[-3:]
        assert group == ("all" if i < 20 else "nulls")
        for arm in g.ARMS if group == "all" else g.NULLS:
            assert int(start) == positions[arm] < int(end)
            positions[arm] = int(end)
            pieces += 1
    assert positions == g.SETTINGS["reps"] == g.REPS
    assert pieces == 780 and sum(positions.values()) == 120000
    pooled = sweep.with_name("gse341480_simpool.txt").read_text(encoding="utf-8").splitlines()
    assert pooled == [line.replace(" sim ", " simpool ") for line in lines]


def test_pooled_brute_force_and_legacy_replay():
    low = np.array([[2, 1, 0], [2, 1, 0], [2, 0, 1], [0, 2, 1]])
    high = np.array([[1, 1, 1], [1, 1, 1], [3, 0, 0], [1, 2, 0]])
    totals = g.pairs(low).sum(0)
    np.testing.assert_array_equal(g.pairs(high).sum(0), totals)
    comp = g.compositions(3)
    mult = [6 // math.prod(math.factorial(j) for j in x) for x in comp]
    mass = np.zeros(5)
    for ids in itertools.product(range(len(comp)), repeat=4):
        block = comp[list(ids)]
        if np.array_equal(g.pairs(block).sum(0), totals):
            mass[(block.min(1) > 0).sum()] += math.prod(mult[i] for i in ids)
    prob = mass / mass.sum()
    mu = np.arange(5) @ prob
    assert 0 < mu < 2

    def sample(left, right):
        # A filtered clone and a fixed block still count in the structural denominator.
        extra = np.array([[0, 0, 0, 3]])
        return {
            (0, 0, 0, 3): (1, np.array([1, 1, 1, 0]), np.pad(left, ((0, 0), (0, 1)))),
            (0, 1, 0, 3): (0, np.zeros(4), np.vstack([np.pad(right, ((0, 0), (0, 1))), extra])),
            (0, 1, 1, 3): (0, np.zeros(4), np.array([[3, 0, 0, 0]] * 3)),
        }

    data = sample(high, low)
    old_rng, new_rng, ref = (np.random.default_rng(73) for _ in range(3))
    old = g.score(data, 120, old_rng)
    result = g.score(data, 120, new_rng, pooled=True)
    assert {key: result[key] for key in old} == old
    assert old_rng.bit_generator.state == new_rng.bit_generator.state
    a, b = 2 * (ref.random((2, g.DRAWS)) > prob[0]) - mu
    assert ref.bit_generator.state == new_rng.bit_generator.state
    expected_g = ((2 - mu) / 4 - mu / 8) / 2
    expected_s = 2 - 2 * mu

    def tail(draws, obs):
        return (1 + np.count_nonzero(abs(draws) >= abs(obs) - 1e-12)) / (g.DRAWS + 1)

    assert old["g"] == pytest.approx(expected_g)
    assert old["p"] == tail((a / 4 + b / 8) / 2, expected_g)
    assert (old["brains"], old["clones"], old["influence"], old["stopped"]) == (2, 8, True, False)
    assert old["loo"] == pytest.approx({"0": -mu / 8, "1": (2 - mu) / 4})
    assert result["s"] == pytest.approx(expected_s)
    assert result["p_s"] == tail(a + b, expected_s)
    assert result["eligible"] == 12
    assert result["s_per_clone"] == pytest.approx(expected_s / 12)
    assert result["s_loo"] == pytest.approx(old["loo"])
    assert result["s_influence"]

    # Average S over the complete conditional null on both blocks.
    mean = 0
    for i, j in itertools.product((0, 2), repeat=2):
        data = sample(high if i else low, high if j else low)
        mean += prob[i] * prob[j] * g.score(data, 120, new_rng, pooled=True)["s"]
    assert abs(mean) < 1e-12


def test_pool_streams_and_stop():
    grid = [((0, b, 0, 3), 80, 60) for b in range(3)]
    arm = "skew_down_2"
    old = g.simulate(grid, arm, 7, {"3": 120})[0]["3"]
    new = g.simulate(grid, arm, 7, {"3": 120}, pooled=True)[0]["3"]
    assert old["g"] != new["g"]
    for seed, result in [(20261225, old), (20261226, new)]:
        streams = np.random.SeedSequence([seed, g.ARMS.index(arm), 7]).spawn(3)
        data = g.generate(np.random.default_rng(streams[0]), arm, grid)
        replay = g.score(data, 120, np.random.default_rng(streams[1]), pooled=seed == 20261226)
        assert replay == result
    fixed = {(0, 0, 0, 3): (1, np.ones(3), np.array([[3, 0, 0]]))}
    stopped = g.score(fixed, 120, np.random.default_rng(1), pooled=True)
    assert stopped["stopped"] and stopped["p_s"] == stopped["p"] == 1
    assert stopped["s"] == stopped["s_per_clone"] == 0 and not stopped["s_influence"]


def test_pool_collection_and_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "OUT", tmp_path / "first")
    monkeypatch.setattr(g, "POOL_OUT", tmp_path / "pool")
    monkeypatch.setattr(g, "NULLS", ("equal",))
    monkeypatch.setattr(g, "PLANTS", ("equal_up_2",))
    monkeypatch.setattr(g, "STRESS", ("batch", "merge_1"))
    monkeypatch.setattr(g, "ARMS", g.NULLS + g.PLANTS + g.STRESS)
    monkeypatch.setattr(g, "REPS", {a: 2 for a in g.ARMS})
    base = dict(map="map", source="source", structure="structure", inputs=g.hashes())
    first = g.OUT / "summary.json"
    g.save(first, dict(decision="stop", meta=dict(base, caps={"3": 120})))
    monkeypatch.setattr(g, "FIRST_SHA256", g.digest(first.read_bytes()))
    meta = g.pool_meta(base)
    assert meta["settings"]["seed"] == 20261226 and meta["caps"] == {"3": 120}
    with pytest.raises(ValueError, match="map mismatch"):
        g.pool_meta(dict(base, map="other"))
    first.write_bytes(first.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA256"):
        g.pool_meta(base)
    grid = [((0, b, 0, 3), 80, 60) for b in range(2)]
    paths = [g.piece(grid, meta, a, 0, 2) for a in g.ARMS]
    groups, checks = g.collect(paths, meta)
    assert len(checks) == len(g.ARMS) and all(p.parent == g.POOL_OUT for p in paths)
    with pytest.raises(ValueError, match="incomplete"):
        g.collect(paths[:-1], meta)
    with pytest.raises(ValueError, match="duplicate"):
        g.collect(paths + paths[:1], meta)
    for key in ("first_summary_sha256", "settings", "map", "structure", "caps", "inputs"):
        with pytest.raises(ValueError, match="mismatched"):
            g.collect(paths, {**meta, key: "wrong"})
    g.summarize(meta)
    report = g.read_json(g.POOL_OUT / "summary.json")
    assert report["pieces"] == checks
    means = [np.mean([r["3"]["s_per_clone"] for r, _ in groups[a].values()]) for a in g.STRESS]
    assert report["sensitivity"]["3"] == max(map(abs, means))


def test_pool_limits(monkeypatch):
    table = {a: {"rate": 0.06 if a in g.NULLS else 0.8} for a in g.ARMS}
    assert g.decision({"3": table}) == "3"
    for a in (*g.NULLS, *(a for a in g.PLANTS if a.endswith("_2"))):
        bad = {**table, a: {"rate": 0.0601 if a in g.NULLS else 0.7995}}
        assert g.decision({"3": bad}) == "stop"
    monkeypatch.setattr(g, "REPS", {"equal": 2})
    row = dict(
        g=0.0,
        p=1.0,
        s=1,
        s_per_clone=0.1,
        eligible=10,
        brains=1,
        clones=10,
        stopped=False,
        influence=False,
        s_influence=True,
    )
    stats = g.stats("equal", [dict(row, p_s=p) for p in (0.05, 0.0499)], pooled=True)
    assert stats["rate"] == 0.5 and stats["g_rate"] == 0
    assert stats["s_influence"] == 1


@pytest.mark.parametrize("encoding", ["factor", "string", "wrapped"])
def test_train_projection(encoding, monkeypatch, capsys):
    # Five whole triples, with calls interleaved across all partitions.
    parts = ["train", "A", "B", "C", "train"]
    ids = list(range(5)) * 3
    n = len(ids)
    markers = [b"private-A", b"private-B", b"private-C"]
    levels = [b"x", *markers, b"y", b"z"]
    codes = [1, 2, 3, 4, 5, 5, 2, 3, 4, 1, 6, 2, 3, 4, None]
    call = (
        word(16)
        + word(n)
        + b"".join(char(levels[c - 1]) if c else word(9) + word(-1) for c in codes)
    )
    if encoding == "factor":
        call = (
            word(525)
            + word(n)
            + b"".join(word(c or -2147483648) for c in codes)
            + attrs(levels=strings(*levels))
        )
    if encoding == "wrapped":
        call = alt(b"wrap_string", word(2) + call + ints(0, 0))
    columns = [
        strings(*([b"m"] * n)),
        ints(*ids),
        strings(*([b"a"] * n)),
        strings(*([b"r"] * n)),
        call,
    ]
    names = strings(*(s.encode() for s in (*g.FIELDS, "celltype_broad")))
    frame = b"X\n" + word(2) + word(0) * 2 + word(531) + word(5) + b"".join(columns)
    frame += attrs(names=names, **{"row.names": ints(-2147483648, -n)})
    raw = gzip.compress(frame)
    mapping = {g.partitions.gse341480_key("m", i): part for i, part in enumerate(parts)}
    monkeypatch.setattr(g.partitions, "balanced_split", lambda *a, **k: mapping)
    monkeypatch.setattr(g.partitions, "partition_of", lambda name, u: mapping[u])
    monkeypatch.setattr(g, "SOURCE_SHA256", g.digest(raw))
    spans = [(i, i + len(m)) for m in markers for i in range(len(frame)) if frame.startswith(m, i)]
    if encoding == "factor":
        start = frame.index(call) + 8
        spans.extend(
            (start + 4 * i, start + 4 * i + 4) for i, j in enumerate(ids) if parts[j] != "train"
        )
    read = g.XDR.read

    def guarded(self, size):
        i = self.stream.tell()
        assert all(i + size <= a or i >= b for a, b in spans)
        return read(self, size)

    monkeypatch.setattr(g.XDR, "read", guarded)
    blob, rows = g.split(g.structure_rows(raw))
    meta = dict(map=g.digest(blob), structure=g.digest(g.canonical(rows)))
    clones = g.project_train(raw, meta)
    assert len(clones) == 2
    report = g.analyse_train(clones)
    assert report["missing_cells"] == report["missing_clones"] == report["missing_eligible"] == 1
    assert report["eligible"] == 2 and report["types"] == 3
    assert {k: v["count"] for k, v in report["calls"].items()} == {"x": 1, "y": 1, "z": 1}
    assert report["stop"] == "insufficient informative support"
    for bad, info in [(raw + b"!", meta), (raw, dict(meta, map="other"))]:
        with pytest.raises(ValueError) as error:
            g.project_train(bad, info)
        output = repr((clones, report, error.value, capsys.readouterr())).encode()
        assert all(marker not in output for marker in markers)


def test_train_pins(monkeypatch, tmp_path):
    hashes = g.hashes()
    assert hashes["PREREG_GSE341480.md"] == g.REG_SHA256
    monkeypatch.setattr(g, "POOL_OUT", tmp_path)
    base = dict(map="fake", source="fake", structure="fake", inputs=hashes)
    monkeypatch.setattr(g, "inputs", lambda: ([], dict(base)))
    path = tmp_path / "summary.json"
    g.save(path, dict(meta=dict(base, caps={"3": 120}), decision="3"))
    monkeypatch.setattr(g, "POOL_SHA256", g.digest(path.read_bytes()))
    assert g.train_meta()["pool_sha256"] == g.POOL_SHA256
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="pooled"):
        g.train_meta()
    hashes["PREREG_GSE341480.md"] = "changed"
    with pytest.raises(ValueError, match="registration"):
        g.train_meta()


def test_train_score_and_support():
    # Two possible tables. Relative null masses 12*81 and 12*108.
    clones = {
        str(i): [("a", 0, "r", k) for k in s] for i, s in enumerate(("xyz", "xyz", "xxx", "xyy"))
    }
    report = g.analyse_train(clones)
    assert report["score"]["s"] == pytest.approx(2 - 2 * 4 / 7)
    assert report["score"]["s_per_clone"] == pytest.approx(3 / 14)
    odds = (4 / 3) * (3 * math.sqrt(10) / 8) ** 2
    assert report["mixture_residual"] == pytest.approx(2 / (1 + odds))
    assert g.analyse_train({"one": clones["2"]})["stop"] == "fewer than three eligible types"
    assert g.support_stop(3, 400, 10) is None
    assert g.support_stop(3, 399, 10) and g.support_stop(3, 400, 9)
    assert g.fit_beta([]) is None
    assert g.fit_beta([(0, 4, 2, np.array([0, 2]), np.array([0.5, 0.5]))]) is None


def test_train_reselection(monkeypatch):
    data = {}
    for b, j in enumerate((2, 2, 3)):
        calls = np.zeros((8, 4), dtype=int)
        calls[:, [0, 1, j]] = np.array(
            [[2, 1, 0], [2, 1, 0], [2, 0, 1], [0, 2, 1], [1, 1, 1], [1, 1, 1], [3, 0, 0], [1, 2, 0]]
        )
        data[(0, b, 0, 3)] = (8, calls.sum(0), calls)
    # A more abundant fourth label in the third brain changes the first two folds.
    k = (0, 2, 0, 3)
    n, f, calls = data[k]
    data[k] = (12, f + np.array([4, 4, 0, 4]), np.vstack([calls, [[1, 1, 0, 1]] * 4]))
    choose = g.choose
    seen = []

    def track(fit):
        seen.append({k[1] for k in fit})
        return choose(fit)

    monkeypatch.setattr(g, "choose", track)
    cv = g.cross_validate(data, choose(data))
    assert seen == [{1, 2}, {0, 2}, {0, 1}]
    assert cv["changed"] == 2 and cv["empty"] == 3 and not cv["pass_cv"]


def test_train_fit_and_power_replay(tmp_path, monkeypatch):
    from types import SimpleNamespace

    rng = np.random.default_rng(311)
    clones = {}
    x, p = g.model(3, (1 / 3,) * 3, like=1.5, theta=2)
    for b in range(11):
        for i, counts in enumerate(x[rng.choice(len(x), 50, p=p)]):
            clones[f"{b}-{i}"] = [
                ("a", b, "r", s) for s, n in zip("xyz", counts, strict=True) for _ in range(n)
            ]
    report = g.analyse_train(clones)
    assert report == g.analyse_train(clones)
    assert 0 < report["beta"] < 4 and report["cv"]["pass_cv"]
    assert report["score"]["clones"] == 550
    monkeypatch.setattr(g, "TRAIN_OUT", tmp_path)
    monkeypatch.setattr(g, "POWER_REPS", 3)
    monkeypatch.setattr(g, "DRAWS", 99)
    monkeypatch.setattr(g, "STRUCT", tmp_path / "structure.json")
    rows = [["a", b, "r", 3, part, 12] for b in range(11) for part in ("A", "B")]
    rows.extend([["a", 99, None, 3, "A", 90], ["a", 98, "r", 4, "A", 200]])
    meta = dict(structure=g.digest(g.canonical(rows)))
    monkeypatch.setattr(g, "train_meta", lambda: meta)
    g.save(g.STRUCT, dict(rows=rows))
    g.save(tmp_path / "train.json", dict(meta=meta, report=report))
    counts = g.structural_counts(rows, ("A",))
    assert g.power_point(report, counts, "A", 4) == g.power_point(report, counts, "A", 4)
    for target in ("A", "AB"):
        for level in range(len(g.FRACTIONS)):
            g.train_power(meta, SimpleNamespace(mode="trainpower", target=target, level=level))
    g.train_power(meta, SimpleNamespace(mode="sumtrain"))
    result = g.read_json(tmp_path / "summary.json")
    assert result["targets"]["A"]["counts"] == {"brains": 11}
    assert result["targets"]["A"]["eligible"] == 132
    assert result["targets"]["AB"]["eligible"] == 264
    assert len(result["targets"]["A"]["points"]) == 8
    points = [
        dict(beta=f, power=0.8 if f >= 0.5 else 0.06, mean_s=f, se_s=0.01) for f in g.FRACTIONS
    ]
    report.update(brain_sd=0.01, beta=1.0, score=dict(s_per_clone=0.1))
    assert g.assess_power(report, points, {"brains": 11})["passed"]
    points[4]["power"] = 0.7995
    assert not g.assess_power(report, points, {"brains": 11})["passed"]
