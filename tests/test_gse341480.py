"""Only invented inputs. No external dataset or oracle access."""

import gzip
import itertools
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import gse341480_test as g  # noqa: E402


def test_serialized_structure(tmp_path):
    import pandas as pd
    import rdata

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
    path = tmp_path / "fixture.rds"
    rdata.write_rds(path, frame)
    assert list(g.structure_rows(path.read_bytes())) == [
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
