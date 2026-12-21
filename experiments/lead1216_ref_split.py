"""LEAD-1216-M5S: animal-split feasibility for the GSE226451 reference, from cell metadata only.

Pre-registration: EXPERIMENT_LOG.md, section LEAD-1216-M5S. Read-only on its inputs; deterministic.
No count matrix, no scoring, no hold-out partition.
Animals are linked to samples through Table S1 by cell-count equality (not by an ID match).

    uv run python -I -X utf8 experiments/lead1216_ref_split.py selftest
    uv run python -I -X utf8 experiments/lead1216_ref_split.py run
"""

import hashlib
import io
import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
META = ROOT / "data/lead1216_ref_meta/gse226451/GSE226451_Mac_dev_column_cell_meta.tsv.gz"
SUPP = ROOT / "data/lead1216_ref_meta/gse226451_supp/NIHMS1947060-supplement-Supplementary_Tables.zip"
SUMS = SUPP.parent / "SHA256SUMS"
# the metadata folder has no SHA256SUMS; this is the hash recorded at download (a4_macref_meta.json)
META_RECORD = ROOT / "experiments/results_lead1216/a4_macref_meta.json"
OUT = ROOT / "experiments/results_lead1216/ref_split_feasibility_2026-12-20.json"

# choices fixed in LEAD-1216-M5S before cortex-only counts were seen
EXCLUDED_REGIONS = ("Ganglionic eminence", "GE", "MGE", "LGE", "CGE")
MIN_CELLS = 20
N_SEEDS = 100
N_BUILD = 6
N_ANIMALS = 12

NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_inputs():
    listed = {line.split()[1].lstrip("*"): line.split()[0] for line in SUMS.read_text().splitlines() if line.strip()}
    supp = sha256_file(SUPP)
    if supp != listed[SUPP.name]:
        raise SystemExit("supplement hash does not match SHA256SUMS")
    recorded = re.search(r"sha256 ([0-9a-f]{64})", META_RECORD.read_text(encoding="utf-8")).group(1)
    meta = sha256_file(META)
    if meta != recorded:
        raise SystemExit("metadata hash does not match the recorded download hash")
    return {
        META.name: {"sha256": meta, "checked_against": "experiments/results_lead1216/a4_macref_meta.json (no SHA256SUMS in folder)"},
        SUPP.name: {"sha256": supp, "checked_against": "gse226451_supp/SHA256SUMS"},
    }


def first_sheet_rows(data):
    z = zipfile.ZipFile(io.BytesIO(data))
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
            shared.append("".join(t.text or "" for t in si.iter("{%s}t" % NS["m"])))
    rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    sheet = ET.fromstring(z.read("xl/workbook.xml")).find("m:sheets", NS)[0]
    target = rels[sheet.get("{%s}id" % NS["r"])].lstrip("/")
    target = target if target.startswith("xl/") else "xl/" + target
    rows = []
    for row in ET.fromstring(z.read(target)).iter("{%s}row" % NS["m"]):
        cells = {}
        for c in row.findall("m:c", NS):
            col = 0
            for ch in re.match(r"[A-Z]+", c.get("r")).group(0):
                col = col * 26 + ord(ch) - 64
            v = c.find("m:v", NS)
            if c.get("t") == "s":
                val = shared[int(v.text)]
            elif c.get("t") == "inlineStr":
                val = "".join(x.text or "" for x in c.iter("{%s}t" % NS["m"]))
            else:
                val = "" if v is None else v.text
            cells[col - 1] = val
        if any(str(x).strip() for x in cells.values()):
            rows.append([cells.get(i, "") for i in range(max(cells) + 1)])
    return rows


def pad_id(case):
    m = re.fullmatch(r"([A-Za-z]+)(\d+)", case.strip())
    return f"{m.group(1)}{int(m.group(2)):02d}"


def table_s1():
    """[(animal, age, [cell count per filled region column])]."""
    z = zipfile.ZipFile(SUPP)
    name = [i for i in z.namelist() if i.split("/")[-1].startswith("table S1 ") and not i.startswith("__MACOSX")]
    if len(name) != 1:
        raise SystemExit("expected exactly one table S1")
    rows = first_sheet_rows(z.read(name[0]))
    return [
        (pad_id(r[0]), r[2].strip(), [int(float(x)) for x in r[5:] if str(x).strip()])
        for r in rows[3:]
    ]


def link_samples(cases, sample_sizes):
    """{sample: animal} by cell-count equality; fails unless it is one-to-one and complete."""
    by_n = {}
    for sample, n in sample_sizes.items():
        by_n.setdefault(int(n), []).append(sample)
    owner = {}
    for animal, _, counts in cases:
        for n in counts:
            hit = by_n.get(n, [])
            if len(hit) != 1 or hit[0] in owner:
                raise SystemExit(f"cell-count link not one-to-one at {animal} n={n}")
            owner[hit[0]] = animal
    if len(owner) != len(sample_sizes):
        raise SystemExit("samples left without an animal")
    return owner


def split_search(table, min_cells=MIN_CELLS, n_seeds=N_SEEDS, n_build=N_BUILD):
    """table: types x animals cell counts, columns in sorted identifier order.

    Returns (qualifying seeds, {seed: (build, test)}, {type: number of seeds in which it fails}).
    A type passes a seed if its pooled cell count is >= min_cells on the build side and on the test side.
    """
    animals = list(table.columns)
    if animals != sorted(animals):
        raise ValueError("animals must be in sorted order")
    qualifying, splits, fails = [], {}, {t: 0 for t in table.index}
    for seed in range(n_seeds):
        order = np.random.default_rng(seed).permutation(len(animals))
        build = [animals[i] for i in order[:n_build]]
        test = [animals[i] for i in order[n_build:]]
        ok = (table[build].sum(axis=1) >= min_cells) & (table[test].sum(axis=1) >= min_cells)
        for t in ok.index[~ok]:
            fails[t] += 1
        splits[seed] = (build, test)
        if bool(ok.all()):
            qualifying.append(seed)
    return qualifying, splits, fails


def animal_bins(table, min_cells=MIN_CELLS):
    n = (table >= min_cells).sum(axis=1)
    return {
        "types_present": int(len(table)),
        "types_with_ge20_cells_in_n_animals": {
            "0": int((n == 0).sum()), "1": int((n == 1).sum()), "2": int((n == 2).sum()), "3+": int((n >= 3).sum()),
        },
    }


def map_hash(mapping):
    return hashlib.sha256(json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def nesting(cells):
    """subtype -> subclass map (a list where a subtype has more than one) and its hash."""
    parents = cells.groupby("cell_subtype").cell_subclass.unique()
    mapping = {t: (v[0] if len(v) == 1 else sorted(v)) for t, v in parents.items()}
    mapping = dict(sorted(mapping.items(), key=lambda kv: int(kv[0].lstrip("#"))))
    return {
        "every_subtype_has_exactly_one_subclass": all(isinstance(v, str) for v in mapping.values()),
        "n_subtypes": len(mapping),
        "n_subclasses": int(cells.cell_subclass.nunique()),
        "map": mapping,
        "map_sha256": map_hash(mapping),
        "map_sha256_form": "json.dumps(map, sort_keys=True, separators=(',', ':')), utf-8",
    }


def analyse(cells, animals, ages):
    """cells: DataFrame(animal, cell_subtype (label), cell_subclass) of kept cells."""
    out = {"2_nesting_kept_cells": nesting(cells), "3_per_level": {}, "4_splits": {}, "5_blockers": {}}
    for level in ("cell_subtype", "cell_subclass"):
        table = cells.groupby([level, "animal"]).size().unstack(fill_value=0).reindex(columns=animals, fill_value=0)
        out["3_per_level"][level] = animal_bins(table)
        qualifying, splits, fails = split_search(table)
        first = qualifying[0] if qualifying else None
        entry = {"n_qualifying_of_100": len(qualifying), "first_qualifying_seed": first}
        if first is not None:
            entry["build"] = [{"animal": a, "age": ages[a]} for a in splits[first][0]]
            entry["test"] = [{"animal": a, "age": ages[a]} for a in splits[first][1]]
        out["4_splits"][level] = entry
        out["5_blockers"][level] = None if qualifying else {
            t: {
                "seeds_failed_of_100": fails[t],
                "cells_per_animal": {a: int(table.loc[t, a]) for a in animals},
            }
            for t in table.index if fails[t]
        }
    return out


def run():
    inputs = check_inputs()
    df = pd.read_csv(META, sep="\t", usecols=["samplename", "refined_region", "cell_subtype", "cell_subclass", "cell_subtype_order"])
    if df.isna().any().any():
        raise SystemExit("missing values in metadata")
    cases = table_s1()
    animals = sorted(a for a, _, _ in cases)
    if len(animals) != N_ANIMALS or len(set(animals)) != N_ANIMALS:
        raise SystemExit("expected 12 animals")
    ages = {a: age for a, age, _ in cases}
    sizes = df.groupby("samplename").size()
    df["animal"] = df.samplename.map(link_samples(cases, sizes.to_dict()))
    if (df.groupby("samplename").refined_region.nunique() != 1).any():
        raise SystemExit("a sample has more than one region")
    # subtype labels hold gene names, so every subtype is written as its order number
    if (df.groupby("cell_subtype").cell_subtype_order.nunique() != 1).any() or df.cell_subtype.nunique() != df.cell_subtype_order.nunique():
        raise SystemExit("subtype order number is not one-to-one")
    df["cell_subtype"] = "#" + df.cell_subtype_order.astype(int).astype(str)

    drop = df.refined_region.isin(EXCLUDED_REGIONS)
    kept = df[~drop]
    per_animal = kept.groupby("animal").samplename.nunique().reindex(animals, fill_value=0)
    result = {
        "step": "LEAD-1216-M5S: reference animal-split feasibility (cell metadata only)",
        "choices": {
            "animals": "all 12", "excluded_regions": list(EXCLUDED_REGIONS), "min_cells_per_side": MIN_CELLS,
            "side_count": "cells pooled over the animals of a side", "seeds": N_SEEDS, "build_animals": N_BUILD,
            "rng": "numpy.random.default_rng(seed).permutation over sorted zero-padded identifiers",
        },
        "numpy_version": np.__version__,
        "animal_link": "Table S1 region cell counts equal metadata sample cell counts (not an ID match)",
        "1_inputs_and_filter": {
            "input_sha256": inputs,
            "samples": {"all": int(len(sizes)), "kept": int(kept.samplename.nunique()), "dropped": int(df[drop].samplename.nunique())},
            "cells": {"all": int(len(df)), "kept": int(len(kept)), "dropped": int(drop.sum())},
            "kept_regions": sorted(kept.refined_region.unique()),
            "dropped_regions_found": sorted(df[drop].refined_region.unique()),
            "kept_samples_per_animal": {a: int(per_animal[a]) for a in animals},
            "animals_with_zero_kept_samples": [a for a in animals if per_animal[a] == 0],
        },
    }
    result["2_nesting_all_cells"] = nesting(df)
    result.update(analyse(kept, animals, ages))
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    for key in ("2_nesting_all_cells", "2_nesting_kept_cells"):
        print(key, {k: v for k, v in result[key].items() if k not in ("map", "map_sha256_form")})
    for level, blockers in result["5_blockers"].items():
        print("blockers", level, None if blockers is None else len(blockers))
        for t, b in (blockers or {}).items():
            print(t, b["seeds_failed_of_100"], list(b["cells_per_animal"].values()))


def selftest():
    animals = [f"T{i:02d}" for i in range(1, 13)]
    assert pad_id("RMB1") == "RMB01" and pad_id("RMB12") == "RMB12"

    # every type abundant everywhere: all seeds qualify, first is 0
    full = pd.DataFrame(50, index=["a", "b"], columns=animals)
    q, splits, fails = split_search(full)
    assert q == list(range(N_SEEDS)) and sum(fails.values()) == 0
    assert splits[0][0] == [animals[i] for i in np.random.default_rng(0).permutation(12)[:6]]
    assert sorted(splits[0][0] + splits[0][1]) == animals

    # one type only in one animal: no seed can qualify, and it is named as the blocker
    none = full.copy()
    none.loc["b"] = 0
    none.loc["b", "T03"] = 500
    q, _, fails = split_search(none)
    assert q == [] and fails == {"a": 0, "b": N_SEEDS}

    # threshold is on the pooled side count, inclusive: two animals of 20 qualify only when separated
    two = pd.DataFrame(0, index=["c"], columns=animals)
    two.loc["c", ["T01", "T02"]] = 20
    q, splits, _ = split_search(two)
    assert q and len(q) < N_SEEDS
    assert all((s in q) == (("T01" in splits[s][0]) != ("T02" in splits[s][0])) for s in range(N_SEEDS))
    assert split_search(two)[0] == q
    two.loc["c", "T02"] = 19
    assert split_search(two)[0] == []

    assert animal_bins(none)["types_with_ge20_cells_in_n_animals"] == {"0": 0, "1": 1, "2": 0, "3+": 1}

    cases = [("T01", "E1", [3, 4]), ("T02", "E2", [5])]
    assert link_samples(cases, {"x": 3, "y": 4, "z": 5}) == {"x": "T01", "y": "T01", "z": "T02"}
    for bad in ({"x": 3, "y": 4, "z": 4}, {"x": 3, "y": 4, "z": 5, "w": 9}):
        try:
            link_samples(cases, bad)
        except SystemExit:
            pass
        else:
            raise AssertionError("bad link accepted")

    # end to end on synthetic cells, with a subtype under two subclasses and a subclass no seed can split
    rows = [(a, "#1", "A") for a in animals for _ in range(30)] + [("T05", "#2", "B")] * 40 + [("T06", "#1", "B")]
    cells = pd.DataFrame(rows, columns=["animal", "cell_subtype", "cell_subclass"])
    res = analyse(cells, animals, {a: "E1" for a in animals})
    assert res["2_nesting_kept_cells"]["every_subtype_has_exactly_one_subclass"] is False
    assert res["4_splits"]["cell_subclass"]["first_qualifying_seed"] is None
    assert list(res["5_blockers"]["cell_subclass"]) == ["B"]
    assert list(res["5_blockers"]["cell_subtype"]) == ["#2"]
    print("selftest PASS")


if __name__ == "__main__":
    {"run": run, "selftest": selftest}[sys.argv[1]]()
