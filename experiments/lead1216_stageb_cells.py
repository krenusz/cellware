"""LEAD-1216 Stage B, rules B1 step 2 (PREREG Amendments 7 and 8): cells per library, animal and mapped type, plus barcode lists.

Reads by HTTP ranges, for the 26 frozen libraries only: library, author label, age, individual, region, cell name. No expression.
The label map is hash-frozen before the first request. Barcode lists stay local. Counts are per mapped type, never per author label.
Usage: lead1216_stageb_cells.py selftest | lead1216_stageb_cells.py run OUTDIR
"""
import collections
import hashlib
import json
import pathlib
import re
import sys

import h5py
import lead1216_stageb_toc as toc
import numpy as np

HERE = pathlib.Path(__file__).parent
MAP = HERE / "lead1216_stageb_labelmap.tsv"
MAP_SHA = "881584a71497dca37cd4d8cec13a42e65939acdabfac91d9ac65b1d8c8141b41"
TOC_SHA = "82ddd70dee90a0e4de8060b3c039a81bb6f18ca48efa945db7c05478a099324e"
CAP = 194_813_979
AREAS = ("Motor_1", "Motor_2", "PFC", "Parietal", "Somatosensory", "Temporal", "V1")
LIBRARIES = {f"{p}_{a}": (animal, age, ind) for p, animal, age, ind in (
    ("E65-2019A", "189-0273", 65, "E65-2019"), ("E65-2019B", "189-0275", 65, "E65-2019"), ("E80-2019", "189-0037", 80, "E80-2019"))
    for a in AREAS} | {f"E80{a}": ("178-0075", 80, "E80") for a in ("PFC", "insula", "motor", "somato", "temporal")}
TYPES = ("Astro", "CR", "Excitatory neurons", "Immune", "Inhibitory neurons", "Mes", "OPC-Oligo", "RB & Vas", "dorsal NSC", "enIPC",
         "gIPC", "inIPC", "other", "unclear")
REQUIRED = ("Excitatory neurons", "Inhibitory neurons", "dorsal NSC", "enIPC")
MIN_CELLS, MIN_ANIMALS, STEP = 20, 2, 500
BARCODE = re.compile(r"(?<![ACGTN])[ACGT]{16}(?![ACGTN])")


def read_map(path):
    rows = [ln.split("\t") for ln in path.read_text("ascii").splitlines()[1:]]
    m = {r[0]: r[1] for r in rows}
    if len(m) != len(rows) or not set(m.values()) <= set(TYPES):
        raise ValueError("label map: repeated label or unknown type")
    return m


def names_of(obs, col):
    return [toc.text(v) for v in obs[col]["categories"][:]]


def at_rows(ds, rows):
    """Kept rows only; values of other rows are never decoded."""
    return np.concatenate([ds[rows[i:i + STEP]] for i in range(0, len(rows), STEP)])


def tally(keys):
    return {k: int(v) for k, v in sorted(collections.Counter(keys).items())}


def codes_stage(obs, label_map):
    """Counts only. Returns the report and, per kept row, its library."""
    batches = names_of(obs, "batch_name")
    missing = sorted(set(LIBRARIES) - set(batches))
    if missing:
        return {"verdict": "stop", "why": ["library not in the file"], "missing": missing}, None, None
    code = obs["batch_name"]["codes"][:]
    rows = np.flatnonzero(np.isin(code, [batches.index(b) for b in LIBRARIES]))
    lib = np.array(batches, object)[code[rows]]
    labels = names_of(obs, "Initial_Class")
    if set(labels) != set(label_map):
        raise ValueError("label names differ from the frozen map")
    lab = at_rows(obs["Initial_Class"]["codes"], rows)
    typ = np.array([label_map[x] for x in labels] + ["no label"], object)[lab]  # code -1 = no label
    age = at_rows(obs["timepoint"], rows)
    ind = np.array(names_of(obs, "individual") + ["none"], object)[at_rows(obs["individual"]["codes"], rows)]
    reg = np.array(names_of(obs, "region") + ["none"], object)[at_rows(obs["region"]["codes"], rows)]
    table = {}
    for b, (animal, a, i) in LIBRARIES.items():
        k = lib == b
        table[b] = {"animal": animal, "age": a, "cells": int(k.sum()), "types": tally(typ[k]), "region": tally(reg[k]),
                    "individual": tally(ind[k]), "timepoint": tally(str(x) for x in age[k]),
                    "field_mismatch": bool((ind[k] != i).any() or (age[k] != a).any())}
    animals = sorted({v[0] for v in LIBRARIES.values()})
    per = {t: {n: sum(table[b]["types"].get(t, 0) for b in table if table[b]["animal"] == n) for n in animals} for t in (*TYPES, "no label")}
    good = {t: sum(v >= MIN_CELLS for v in per[t].values()) for t in TYPES[:12]}
    why = [f"{t}: only {good[t]} animals with {MIN_CELLS} cells" for t in REQUIRED if good[t] < MIN_ANIMALS]
    why += [f"{b}: no cells" for b in table if not table[b]["cells"]]
    if any(v["field_mismatch"] for v in table.values()):
        raise ValueError("metadata mismatch")
    n = len(rows)
    return {"kept_cells": n, "libraries": table, "cells_per_type_and_animal": per, "animals_with_enough_cells": good,
            "scored_types": [t for t in good if good[t] >= MIN_ANIMALS],
            "share_not_scored": {t: sum(per[t].values()) / max(n, 1) for t in ("other", "unclear", "no label")}, "why": why}, rows, lib


def shape_of(name):
    return re.sub(r"[ACGT]{16}", "<16 bases>", name)[:80]


def names_stage(obs, rows, lib):
    """Barcodes per library from the cell names; every name must hold exactly one 16-base barcode."""
    key = toc.text(obs.attrs.get("_index", "_index"))
    if key != "_index":
        raise ValueError("unexpected index")
    got = [toc.text(v) for v in at_rows(obs[key], rows)]
    hits = [BARCODE.findall(g) for g in got]
    bad = sum(len(h) != 1 for h in hits)
    rep = {"name_shape": sorted({shape_of(g) for g in got[:: max(1, len(got) // 50)]})[:30], "names_without_one_barcode": bad}
    if bad:
        return rep | {"why": ["cell names without exactly one barcode"]}, {}
    lists = {b: [h[0] for h, x in zip(hits, lib, strict=True) if x == b] for b in LIBRARIES}
    rep["repeated_barcodes"] = {b: len(v) - len(set(v)) for b, v in lists.items() if len(v) != len(set(v))}
    rep["barcode_list_sha256"] = {b: hashlib.sha256("\n".join(v).encode()).hexdigest() for b, v in lists.items()}
    return rep | {"why": ["repeated barcode in a library"] if rep["repeated_barcodes"] else []}, lists


def look(fobj, label_map, out):
    """Counts are written before the names are read, so an incomplete name read cannot lose or change them."""
    with h5py.File(fobj, "r") as f:
        rep, rows, lib = codes_stage(f["obs"], label_map)
        write(out / "cells.json", rep)
        if rows is None or not len(rows):
            return
        names, lists = names_stage(f["obs"], rows, lib)
    write(out / "names.json", names)
    (out / "whitelists").mkdir()
    for b, v in lists.items():
        (out / "whitelists" / f"{b}.txt").write_text("\n".join(v) + "\n", "ascii", newline="\n")


def write(path, obj):
    with open(path, "x", encoding="ascii", newline="\n") as f:
        json.dump(obj, f, indent=1)


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def run(out):
    if sha(MAP) != MAP_SHA or sha(toc.__file__) != TOC_SHA:
        raise SystemExit("label map or range reader is not the frozen one")
    label_map = read_map(MAP)
    out = pathlib.Path(out)
    out.mkdir(parents=True)
    toc.BLOCK = 1 << 18
    r = toc.RangeFile(toc.URL, toc.SIZE, CAP)
    res = {"script_sha256": sha(__file__), "map_sha256": MAP_SHA}
    try:
        look(r, label_map, out)
        res["status"] = "complete"
    except Exception as e:  # an incomplete look is unresolved, never retried with other settings
        res["status"] = f"unresolved: {type(e).__name__}"
    why = [w for n in ("cells.json", "names.json") if (out / n).exists() for w in json.loads((out / n).read_text())["why"]]
    res["verdict"] = "unresolved" if res["status"] != "complete" else "stop" if why else "pass"
    res.update(why=why, bytes_transferred=r.used, requests=r.requests, identity=r.ident)
    write(out / "run.json", res)
    print(res["status"], res["verdict"], why, r.used, "bytes", r.requests, "requests")


def selftest():
    import tempfile

    rng = np.random.default_rng(0)
    d = pathlib.Path(tempfile.mkdtemp())
    label_map = read_map(MAP)
    labels = sorted(label_map)
    s = h5py.string_dtype()
    libs = [*LIBRARIES, "other_lib"]

    def make(name, drop=None, repeat=False, few=False):
        lib = np.repeat(np.arange(len(libs)), 300)
        lab = rng.integers(0, len(labels), len(lib))
        if few:  # one required type left in a single animal
            ip = [i for i, x in enumerate(labels) if label_map[x] == "enIPC"]
            keep_in = np.isin(lib, [i for i, b in enumerate(libs) if b.startswith("E80-2019")])
            lab[np.isin(lab, ip) & ~keep_in] = labels.index("NPC")
        lab[:20 * 27] = labels.index("NPC_RG-TEd")
        lab[5] = -1
        bc = ["".join(x) for x in rng.choice(list("ACGT"), (len(lib), 16))]
        if repeat:
            bc[1] = bc[0]
        info = [LIBRARIES.get(b, ("x", 90, "zz")) for b in libs]
        inds = sorted({i[2] for i in info})
        cats = {"batch_name": (libs, lib), "Initial_Class": (labels, lab), "individual": (inds, np.array([inds.index(info[x][2]) for x in lib])),
                "region": (["Ctx"], np.zeros(len(lib), int))}
        order = rng.permutation(len(lib)) if name == "mixed" else np.arange(len(lib))
        with h5py.File(d / name, "w") as f:
            f.create_dataset("X", data=rng.random((3000, 400)))
            o = f.create_group("obs")
            o.attrs["_index"] = "_index"
            for k, (c, v) in cats.items():
                g = o.create_group(k)
                g.create_dataset("categories", data=[drop + "x" if x == drop else x for x in c], dtype=s)
                g.create_dataset("codes", data=v[order].astype("i2"), chunks=(500,))
            o.create_dataset("timepoint", data=np.array([info[x][1] for x in lib])[order])
            o.create_dataset("_index", data=[f"{libs[lib[i]]}_{bc[i]}-1" for i in order], dtype=s, chunks=(500,))
        return lib, lab, bc

    class Local(toc.RangeFile):
        def __init__(self, path, cap):
            self.blob = path.read_bytes()
            super().__init__("", len(self.blob), cap)

        def _fetch(self, first, last):
            a, b = first * toc.BLOCK, min((last + 1) * toc.BLOCK, self.size)
            if self.used + b - a > self.cap:
                raise toc.Abort("cap")
            self.used += b - a
            for i in range(first, last + 1):
                self.cache[i] = self.blob[i * toc.BLOCK:(i + 1) * toc.BLOCK]

    def go(name, cap=10**9):
        out = d / (name + "_out" + str(cap))
        out.mkdir()
        r = Local(d / name, cap)
        look(r, label_map, out)
        return out, r

    assert len(LIBRARIES) == 26 and len({v[0] for v in LIBRARIES.values()}) == 4
    toc.BLOCK = 4096
    for name in ("plain", "mixed"):
        lib, lab, bc = make(name)
        out, r = go(name)
        c, n = json.loads((out / "cells.json").read_text()), json.loads((out / "names.json").read_text())
        assert c["kept_cells"] == 26 * 300 and not c["why"] and not n["why"], (c["why"], n)
        mapped = np.array([label_map[x] for x in labels] + ["no label"], object)[lab]
        for t in (*TYPES, "no label"):
            for a, v in c["cells_per_type_and_animal"][t].items():
                want = sum(int(((lib == i) & (mapped == t)).sum()) for i, b in enumerate(libs) if LIBRARIES.get(b, ("",))[0] == a)
                assert v == want, (t, a, v, want)
        for i, b in enumerate(libs[:-1]):
            assert set((out / "whitelists" / f"{b}.txt").read_text().split()) == {bc[j] for j in np.flatnonzero(lib == i)}
        assert not (out / "whitelists" / "other_lib.txt").exists() and r.used < r.size
        assert "NPC_RG" not in (out / "cells.json").read_text()
    make("few", few=True)
    assert any(w.startswith("enIPC") for w in json.loads((go("few")[0] / "cells.json").read_text())["why"])
    with h5py.File(d / "few", "r+") as f:
        f["obs/timepoint"][:] = 65
    try:
        go("few", cap=10**8)
    except ValueError as e:
        assert str(e) == "metadata mismatch"
    else:
        raise AssertionError("wrong age not caught")
    make("repeat", repeat=True)
    out, _ = go("repeat")
    assert json.loads((out / "names.json").read_text())["why"] == ["repeated barcode in a library"]
    make("gone", drop="E80PFC")
    out, _ = go("gone")
    assert json.loads((out / "cells.json").read_text())["missing"] == ["E80PFC"] and not (out / "names.json").exists()
    make("label", drop="Ctx_IT")
    try:
        go("label")
    except ValueError:
        pass
    else:
        raise AssertionError("changed label name not caught")
    out = None
    try:
        go("plain", cap=r.used // 2)
    except (toc.Abort, OSError):
        pass
    else:
        raise AssertionError("cap not enforced")
    print("selftest ok")


if __name__ == "__main__":
    selftest() if sys.argv[1] == "selftest" else run(sys.argv[2])
