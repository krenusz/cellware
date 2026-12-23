"""LEAD-1216 structural count table, TRAIN clones of the cortical_clone seal only (PREREG_LEAD1216 Amendment 4,
"Donor and library dependence"). Counts and covariates only: no label, type, expression or outcome column is opened.

Reader: the lead1216_s1 train mask (HTTP range reads of the obs tables). The clone-id column is decoded in memory to build the
mask; every other column is decoded for train rows only. Unit set: rewritten donor token, key in the clone index, species
macaque, >= 3 cells in the merged obs (stage 1 rule L4). The non-null-label condition is NOT applied.

  python -I experiments/lead1216_traintable.py selftest
  python -I experiments/lead1216_traintable.py run
  python -I experiments/lead1216_traintable.py layout   # per-clone size, animal, library, target code; no clone id (Amendment 12)
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lead1216_s1 as s1  # noqa: E402
import partitions as P  # noqa: E402

OUT = os.path.join(s1.OUT, "traintable_2026-12-22")
EXPECTED = {"E60#16-F|E60": 22, "E75#14-F|E75": 132, "E80#12-M|E80": 196, "E80#19-M|E80": 205}
BINS = ("3", "4", "5", "6-9", "10+")
COL_TARGET, COL_GUIDE, COL_CELL_DONOR = "Gene_target", "sgRNA_effective", "individual"


def size_bin(n):
    return str(n) if n <= 5 else ("6-9" if n <= 9 else "10+")


def load(hc, hm, part_of):
    """hc: clones table, hm: merged table. Returns (units, cells) for the eligible train macaque clones."""
    safe = lambda u: s1._part_or_none(part_of, u)  # noqa: E731
    utm = s1.build_unit_train_mask(hc, safe)
    units = pd.DataFrame({"clone": np.asarray(s1.read_index(hc, utm))})
    for name, col in (("batch", s1.COL_BATCH_C), ("stage", s1.COL_STAGE_C), ("target", COL_TARGET), ("guide", COL_GUIDE)):
        units[name] = s1.read_col_rows(hc, col, utm).values
    units = P.train_only(s1.DATASET, units, "clone")
    assert len(units) == int(utm.mask.sum()), "unit mask and train_only disagree"
    tm = s1.build_train_mask(hm, safe, donor_rewrite=True)
    cells = pd.DataFrame({name: s1.read_col_rows(hm, col, tm).values for name, col in (
        ("key", s1.COL_CLONE), ("lib", s1.COL_LIB), ("species", s1.COL_SPECIES), ("cdonor", COL_CELL_DONOR),
        ("cstage", s1.COL_STAGE_C))})
    rewritten = cells["key"].map(lambda k: s1.parse_donor_key(k)[1].startswith("PCD"))
    cells["clone"] = cells["key"].map(s1.rewrite_key)
    cells = cells[rewritten & (cells["species"] == "macaque") & cells["clone"].isin(set(units["clone"]))]
    n = cells.groupby("clone").size()
    keep = n[n >= s1.MIN_CELLS]
    units = units[units["clone"].isin(keep.index)].reset_index(drop=True)
    units["n"] = units["clone"].map(keep).astype(int)
    cells = cells[cells["clone"].isin(keep.index)].reset_index(drop=True)
    return units, cells


def relation(inc):
    """inc: set of (donor, library) pairs."""
    donors, libs = {d for d, _ in inc}, {x for _, x in inc}
    lib_one = all(len({d for d, y in inc if y == x}) == 1 for x in libs)
    don_one = all(len({x for e, x in inc if e == d}) == 1 for d in donors)
    if lib_one and don_one:
        kind = "confounded (one library per donor and one donor per library)"
    elif lib_one:
        kind = "nested: library within donor"
    elif don_one:
        kind = "nested: donor within library"
    else:
        kind = "crossed, complete" if len(inc) == len(donors) * len(libs) else "crossed, incomplete"
    # connected components of the donor-library graph
    groups = []
    for d, x in inc:
        node = {("d", d), ("l", x)}
        for g in [g for g in groups if g & node]:
            node |= g
            groups.remove(g)
        groups.append(node)
    return {"relation": kind, "populated": len(inc), "possible": len(donors) * len(libs), "n_donors": len(donors),
            "n_libraries": len(libs), "connected_components": len(groups)}


def tables(units, cells):
    libs = sorted(set(cells["lib"]))
    code = {x: f"L{i + 1}" for i, x in enumerate(libs)}
    targets = sorted(set(units["target"].dropna().astype(str)))
    ref = [t for t in targets if t.lower().replace("_", "-").startswith("non-target") or t.lower() in ("nt", "ntc", "non targeting")]
    assert len(ref) == 1, f"non-targeting reference level: {len(ref)} matches"
    assert not units["target"].isna().any(), "clone without a target"
    tcode = {ref[0]: "NT", **{t: f"g{i + 1:02d}" for i, t in enumerate(t for t in targets if t != ref[0])}}
    assert len(set(tcode.values())) == len(targets)

    cnt = pd.crosstab(cells["clone"], cells["lib"].map(code))
    order = [code[x] for x in libs]
    cnt = cnt.reindex(index=units["clone"], columns=order, fill_value=0)
    u = units.copy()
    u["donor"] = u["batch"].astype(str) + "|" + u["stage"].astype(str)
    u["maj"] = [order[i] for i in np.argmax(cnt.values, axis=1)]          # ties: lower library index
    u["tie"] = (cnt.values == cnt.values.max(axis=1, keepdims=True)).sum(axis=1) > 1
    u["nlib"] = (cnt.values > 0).sum(axis=1)
    u["outside"] = u["n"].values - cnt.values.max(axis=1)
    u["bin"] = u["n"].map(size_bin)
    u["tc"] = u["target"].astype(str).map(tcode)
    donors = sorted(set(u["donor"]))

    res = {"total_clones": int(len(u)), "total_cells": int(u["n"].sum()),
           "donor_split": {d: int((u["donor"] == d).sum()) for d in donors}}
    res["a_donor_x_majlib_x_sizebin"] = [
        {"donor": d, "library": x, **{b: int((g["bin"] == b).sum()) for b in BINS}, "total": int(len(g))}
        for (d, x), g in u.groupby(["donor", "maj"])]
    res["b_donor_x_majlib_x_target"] = [
        {"donor": d, "library": x, "target": t, "clones": int(len(g)), "n_sgRNA": int(g["guide"].nunique())}
        for (d, x, t), g in u.groupby(["donor", "maj", "tc"])]
    res["b_target_marginals"] = [
        {"target": t, "clones": int(len(g)), "n_sgRNA": int(g["guide"].nunique()), "clones_without_sgRNA_value": int(g["guide"].isna().sum())}
        for t, g in u.groupby("tc")]
    sp = u[u["nlib"] > 1]
    per = cells.groupby("clone")[["cdonor", "cstage"]].nunique()
    res["c_spanning"] = {
        "clones_spanning_libraries": int(len(sp)), "share_of_clones": float(len(sp) / len(u)),
        "cells_in_spanning_clones": int(sp["n"].sum()), "their_cells_outside_majority": int(sp["outside"].sum()),
        "share_of_their_cells_outside_majority": float(sp["outside"].sum() / sp["n"].sum()) if len(sp) else 0.0,
        "share_of_all_cells_outside_majority": float(u["outside"].sum() / u["n"].sum()),
        "majority_ties": int(u["tie"].sum()),
        "libraries_per_clone": {str(k): int(v) for k, v in u["nlib"].value_counts().sort_index().items()},
        "clones_spanning_donors_per_cell_column": int((per["cdonor"] > 1).sum()),
        "clones_spanning_stages_per_cell_column": int((per["cstage"] > 1).sum()),
        "cells_missing_donor_or_stage": int(cells[["cdonor", "cstage"]].isna().any(axis=1).sum()),
    }
    res["d_size_by_donor"] = {d: {"clones": int(len(g)), "mean": float(g["n"].mean()), "median": float(g["n"].median()),
                                  "p90": float(np.percentile(g["n"], 90)), "max": int(g["n"].max())}
                              for d, g in u.groupby("donor")}
    donor_of = dict(zip(u["clone"], u["donor"], strict=True))
    by_cells = cells.assign(donor=cells["clone"].map(donor_of), lc=cells["lib"].map(code))
    inc_cells = set(zip(by_cells["donor"], by_cells["lc"], strict=True))
    inc_maj = set(zip(u["donor"], u["maj"], strict=True))
    res["e_incidence"] = {
        "cells_per_donor_x_library": [{"donor": d, "library": x, "cells": int(len(g))} for (d, x), g in by_cells.groupby(["donor", "lc"])],
        "by_cells": relation(inc_cells), "by_majority_library": relation(inc_maj)}
    one = lambda s, levels: np.column_stack([(s.values == v).astype(float) for v in levels]) if levels else np.empty((len(s), 0))  # noqa: E731
    majors = sorted(set(u["maj"]), key=order.index)
    tl = ["NT"] + sorted(set(u["tc"]) - {"NT"})
    base = [np.ones((len(u), 1)), one(u["donor"], donors[1:])]
    tail = [one(u["tc"], tl[1:]), np.log(u["n"].values.astype(float))[:, None]]
    frac = cnt.values / u["n"].values[:, None]
    res["e_design_rank"] = {}
    for name, block in (("majority_library_dummies", one(u["maj"], majors[1:])), ("library_composition_fractions", frac[:, 1:])):
        X = np.hstack(base + [block] + tail)
        r, p = int(np.linalg.matrix_rank(X)), int(X.shape[1])
        res["e_design_rank"][name] = {"rank": r, "columns": p, "full_rank": r == p, "library_columns": int(block.shape[1])}
    res["library_codes"] = {code[x]: s1.redact(x) for x in libs}
    return res


ANIMAL = {"E60#16-F|E60": "E60", "E75#14-F|E75": "E75", "E80#12-M|E80": "E80-12", "E80#19-M|E80": "E80-19"}


def layout_rows(units, cells, res):
    """One row per clone: n, animal, library, target code. Sorted by these values only, so the order says nothing about ids."""
    code = {v: k for k, v in res["library_codes"].items()}
    assert (cells.groupby("clone")["lib"].nunique() == 1).all(), "a clone spans libraries"
    lib = cells.groupby("clone")["lib"].first().map(lambda x: code[s1.redact(x)])
    targets = sorted(set(units["target"].astype(str)))
    ref = [t for t in targets if t.lower().replace("_", "-").startswith("non-target") or t.lower() in ("nt", "ntc", "non targeting")]
    tc = {ref[0]: "NT", **{t: f"g{i + 1:02d}" for i, t in enumerate(t for t in targets if t != ref[0])}}
    donor = units["batch"].astype(str) + "|" + units["stage"].astype(str)
    out = pd.DataFrame({"n": units["n"].astype(int), "animal": donor.map(ANIMAL), "library": units["clone"].map(lib),
                        "target": units["target"].astype(str).map(tc)})
    assert not out.isna().any().any()
    return out.sort_values(["animal", "library", "target", "n"]).reset_index(drop=True)


def check_layout(lay, saved):
    """The rows must reproduce the saved count table: clones per animal x library x size bin and x target."""
    a = {(ANIMAL[r["donor"]], r["library"], b): r[b] for r in saved["a_donor_x_majlib_x_sizebin"] for b in BINS if r[b]}
    b = {(ANIMAL[r["donor"]], r["library"], r["target"]): r["clones"] for r in saved["b_donor_x_majlib_x_target"] if r["clones"]}
    assert lay.groupby(["animal", "library", lay["n"].map(size_bin)]).size().to_dict() == a, "size bins differ"
    assert lay.groupby(["animal", "library", "target"]).size().to_dict() == b, "target counts differ"


def tsv(res):
    out = []

    def block(title, rows):
        out.append("# " + title)
        keys = list(rows[0])
        out.append("\t".join(keys))
        out.extend("\t".join(f"{r[k]:.4f}" if isinstance(r[k], float) else str(r[k]) for k in keys) for r in rows)
        out.append("")

    out.append("# train clones only; non-null-label condition not applied")
    block("a: clones by donor x majority library x size bin", res["a_donor_x_majlib_x_sizebin"])
    block("b: clones by donor x majority library x target", res["b_donor_x_majlib_x_target"])
    block("b: target marginals", res["b_target_marginals"])
    block("c: spanning", [{"measure": k, "value": v} for k, v in res["c_spanning"].items()])
    block("d: clone size by donor", [{"donor": d, **v} for d, v in res["d_size_by_donor"].items()])
    block("e: cells by donor x library", res["e_incidence"]["cells_per_donor_x_library"])
    block("e: relation", [{"basis": k, **res["e_incidence"][k]} for k in ("by_cells", "by_majority_library")])
    block("e: design rank", [{"library_coding": k, **v} for k, v in res["e_design_rank"].items()])
    block("f: totals", [{"donor": d, "clones": v} for d, v in res["donor_split"].items()]
          + [{"donor": "total", "clones": res["total_clones"]}])
    block("library codes", [{"library": k, "name": v} for k, v in res["library_codes"].items()])
    return "\n".join(out)


def selftest():
    import h5py  # noqa: PLC0415

    def cat(h, name, values):
        cats = sorted({v for v in values if v is not None})
        g = h.create_group("obs/" + name)
        g["categories"] = np.array([c.encode() for c in cats])
        g["codes"] = np.array([-1 if v is None else cats.index(v) for v in values], dtype="int16")

    def table(cols, index=None):
        h = h5py.File(io.BytesIO(), "w")
        for k, v in cols.items():
            cat(h, k, v)
        if index is not None:
            h["obs/_index"] = np.array([x.encode() for x in index])
        return h

    idx = ["AE80#1", "CE80#2", "GE75#3", "TE80#4", "AAE80#5"]                # index spelling
    part = {"AE80#1": "train", "CE80#2": "train", "GE75#3": "train", "TE80#4": "A", "AAE80#5": "train"}
    hc = table({"batch": ["d1", "d1", "d2", "d1", "d1"], "stage": ["E80", "E80", "E75", "E80", "E80"],
                "Gene_target": ["non-targeting", "XX1", "non-targeting", "XX1", "XX1"],
                "sgRNA_effective": ["s0", "s1", "s0", "s2", None]}, idx)
    # merged: clone 1 = 3 cells (2 in la, 1 in lb), clone 2 = 4 cells (tie la/lb), clone 3 = 3 cells in lb, clone 4 sealed,
    # clone 5 = 2 cells (below the floor)
    keys = ["APCD80#1"] * 3 + ["CPCD80#2"] * 4 + ["GPCD75#3"] * 3 + ["TPCD80#4"] * 3 + ["AAPCD80#5"] * 2
    libs = ["la", "la", "lb", "la", "la", "lb", "lb", "lb", "lb", "lb", "lz", "lz", "lz", "la", "la"]
    n = len(keys)
    hm = table({"unique_clone": keys, "batch_name": libs, "species": ["macaque"] * n,
                "individual": ["x"] * 7 + ["y"] * 3 + ["x"] * 5, "stage": ["E80"] * 7 + ["E75"] * 3 + ["E80"] * 5})
    real = P.partition_of
    P.partition_of = lambda _ds, u: part[u]                               # made-up ids are not in the real map
    try:
        units, cells = load(hc, hm, lambda u: part[u])
    finally:
        P.partition_of = real
    assert sorted(units["clone"]) == ["AE80#1", "CE80#2", "GE75#3"], list(units["clone"])
    assert len(cells) == 10 and "lz" not in set(cells["lib"]), "sealed rows decoded or small clone kept"
    r = tables(units, cells)
    assert r["total_clones"] == 3 and r["donor_split"] == {"d1|E80": 2, "d2|E75": 1}
    c = r["c_spanning"]
    assert c["clones_spanning_libraries"] == 2 and c["their_cells_outside_majority"] == 3 and c["cells_in_spanning_clones"] == 7
    assert c["majority_ties"] == 1 and c["clones_spanning_donors_per_cell_column"] == 0
    assert [(x["donor"], x["library"], x["total"]) for x in r["a_donor_x_majlib_x_sizebin"]] == [("d1|E80", "L1", 2), ("d2|E75", "L2", 1)]
    assert r["e_incidence"]["by_cells"]["relation"] == "crossed, incomplete"
    assert r["e_incidence"]["by_majority_library"]["relation"].startswith("confounded")
    d = r["e_design_rank"]["majority_library_dummies"]
    assert d["columns"] == 5 and d["rank"] == 3 and not d["full_rank"], d
    assert "XX1" not in tsv(r) and "XX1" not in json.dumps(r)
    assert [size_bin(k) for k in (3, 5, 6, 9, 10)] == ["3", "5", "6-9", "6-9", "10+"]
    assert relation({(1, "a"), (1, "b"), (2, "c")})["relation"] == "nested: library within donor"
    # layout: one library per clone; rows reproduce the count table, and a changed row is caught
    c1 = cells.assign(lib=cells["clone"].map({"AE80#1": "la", "CE80#2": "la", "GE75#3": "lb"}))
    donors = dict(ANIMAL)
    ANIMAL.update({"d1|E80": "E80-12", "d2|E75": "E75"})
    try:
        r1 = tables(units, c1)
        lay = layout_rows(units, c1, r1)
        assert list(lay.columns) == ["n", "animal", "library", "target"]
        assert lay.values.tolist() == [[3, "E75", "L2", "NT"], [3, "E80-12", "L1", "NT"], [4, "E80-12", "L1", "g01"]]
        check_layout(lay, r1)
        for bad in (lay.assign(n=[3, 3, 5]), lay.assign(target=["NT", "g01", "g01"])):
            try:
                check_layout(bad, r1)
            except AssertionError:
                continue
            raise SystemExit("selftest: a wrong layout passed")
    finally:
        ANIMAL.clear()
        ANIMAL.update(donors)
    print("selftest ok")


def run(layout=False):
    import h5py  # noqa: PLC0415

    fm, fc = s1.HttpFile(s1.MERGED), s1.HttpFile(s1.CLONES)

    def part_of(u):
        return P.partition_of(s1.DATASET, u)

    with h5py.File(io.BufferedReader(fc, buffer_size=1 << 20), "r") as hc, \
            h5py.File(io.BufferedReader(fm, buffer_size=1 << 20), "r") as hm:
        units, cells = load(hc, hm, part_of)
    res = tables(units, cells)
    if layout:
        with open(OUT + ".json", encoding="utf-8") as fh:
            saved = json.load(fh)
        lay = layout_rows(units, cells, res)
        check_layout(lay, saved)
        path = os.path.join(s1.OUT, "a12_layout_2026-12-22.tsv")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(lay.to_csv(sep="\t", index=False, lineterminator="\n"))
        with open(path, "rb") as fh:
            print("layout: PASS", len(lay), int(lay["n"].sum()), hashlib.sha256(fh.read()).hexdigest(), fm.fetched + fc.fetched)
        return
    ok = res["total_clones"] == sum(EXPECTED.values()) and res["donor_split"] == EXPECTED
    pm = os.path.join(HERE, "partition_maps", "partition_cortical_clone.tsv")
    with open(pm, "rb") as fh:
        pm_sha = hashlib.sha256(fh.read()).hexdigest()
    with open(os.path.abspath(__file__), "rb") as fh:
        own_sha = hashlib.sha256(fh.read()).hexdigest()
    res = {"step": "LEAD-1216 train count table", "scope": "train clones only",
           "eligibility": "rewritten donor token, key in clone index, species macaque, >= 3 cells in merged obs; "
                          "the non-null-label condition is not applied; N = all merged cells of the clone",
           "f_check": {"expected": EXPECTED, "expected_total": sum(EXPECTED.values()), "verdict": "PASS" if ok else "FAIL"},
           "script_sha256": own_sha, "partition_map_sha256": pm_sha,
           "bytes_fetched": {"merged": fm.fetched, "clones": fc.fetched}, **res}
    os.makedirs(s1.OUT, exist_ok=True)
    with open(OUT + ".json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    with open(OUT + ".tsv", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(tsv(res))
    print("f:", res["f_check"]["verdict"], res["total_clones"], res["donor_split"], res["bytes_fetched"])


if __name__ == "__main__":
    {"selftest": selftest, "run": run, "layout": lambda: run(layout=True)}[sys.argv[1]]()
