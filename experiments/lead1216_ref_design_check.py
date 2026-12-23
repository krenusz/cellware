"""LEAD-1216-M5T: our guide-design lists against Supplementary Table 2 of the paper. Counts only.

Pre-registration: EXPERIMENT_LOG.md, section LEAD-1216-M5T. Cells are read from sheet TableS2.sgRNA only. Exact strings
after trimming outer spaces. No gene name, sequence or Notes value is printed or written: names and sequences that differ
are reported as SHA256. No list is changed. A nonzero exit is the registered outcome when a target is on one side only.

    uv run python -I -X utf8 experiments/lead1216_ref_design_check.py selftest
    uv run python -I -X utf8 experiments/lead1216_ref_design_check.py run
"""

import csv
import gzip
import importlib.util
import json
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXCLUDE_SCRIPT = HERE / "lead1216_ref_exclude.py"
spec = importlib.util.spec_from_file_location("lead1216_ref_exclude", EXCLUDE_SCRIPT)
exclude = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exclude)
genemap, name_hash = exclude.genemap, exclude.name_hash

XLSX = ROOT / "data/lead1216_ref_meta/paper_design/41586_2025_9997_MOESM1_ESM.xlsx"
XLSX_SHA = "5eaa430e104b3ca889a2fb93b0c4a5385eb85fd7124f19bc3af89cb2b81e30a9"
EXCLUDE_SHA = "9c73abd6d6cae332a42d9d038fdf1c5130f6754ae6aeb716066638fd0e828982"
OUT = ROOT / "experiments/results_lead1216/ref_design_check_2026-12-20.json"
SHEET = "TableS2.sgRNA"
HEADER_ROW = 2
HEADER = ["id", "name", "sequence", "target_gene_id", "target_gene_name", "guideID", "sgRNA", "Notes"]
TARGET, SEQUENCE, TARGET_ID, NT_LABEL = "target_gene_name", "sequence", "target_gene_id", "NT"
EXPECTED = {"data_rows": 174, "non_targeting_guides": 22, "targets": 47}
M = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def read_table(path):
    with zipfile.ZipFile(path) as z:
        rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
        sheets = [(s.get("name"), rels[s.get(REL)]) for s in ET.fromstring(z.read("xl/workbook.xml")).iter(M + "sheet")]
        found = [target for name, target in sheets if name == SHEET]
        if len(found) != 1:
            raise SystemExit("the registered sheet name is not present exactly once")
        target = found[0].lstrip("/")
        root = ET.fromstring(z.read(target if target.startswith("xl/") else "xl/" + target))
        # the string pool is shared by all sheets; only the entries this sheet points to are decoded
        pool = ET.fromstring(z.read("xl/sharedStrings.xml")).findall(M + "si")

        def value(cell):
            if cell.find(M + "f") is not None:
                raise SystemExit("formula in the table")
            if cell.get("t") == "inlineStr":
                return "".join(t.text or "" for t in cell.iter(M + "t"))
            v = cell.find(M + "v")
            if v is None:
                return ""
            if cell.get("t") == "s":
                return "".join(t.text or "" for t in pool[int(v.text)].iter(M + "t"))
            return v.text or ""

        rows = {}
        for row in root.iter(M + "row"):
            cells = {re.match("[A-Z]+", c.get("r")).group(): value(c).strip(" ") for c in row.findall(M + "c")}
            cells = {k: v for k, v in cells.items() if v}
            if cells:
                rows[int(row.get("r"))] = cells
    letters = [chr(ord("A") + i) for i in range(len(HEADER))]
    header = rows.get(HEADER_ROW, {})
    if [header.get(k) for k in letters] != HEADER or len(header) != len(HEADER):
        raise SystemExit("header row or column names differ from the registered structure")
    numbers = sorted(n for n in rows if n > HEADER_ROW)
    if not numbers or numbers != list(range(HEADER_ROW + 1, numbers[-1] + 1)):
        raise SystemExit("blank row inside the table: more than one block")
    data = [{h: rows[n].get(k, "") for h, k in zip(HEADER, letters, strict=True)} for n in numbers]
    if any(set(rows[n]) - set(letters) for n in numbers) or any(not r[TARGET] or not r[SEQUENCE] for r in data):
        raise SystemExit("a table row is outside the columns or lacks a target or sequence")
    return data


def read_ours(path, column):
    info, targets = exclude.read_design(path, column)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    sequences = {(r.get(SEQUENCE) or "").strip(" ") for r in rows}
    if "" in sequences:
        raise SystemExit("a design row lacks a sequence")
    return info, {t.strip(" ") for t in targets}, sequences


def compare(table, ours):
    return {"in_both": len(table & ours), "only_in_table2": len(table - ours), "only_in_ours": len(ours - table)}


def revcomp(s):
    return s.upper().translate(str.maketrans("ACGT", "TGCA"))[::-1]


def name_rule(name, annotation, mapped):
    hit, counts, _ = genemap.match([name], annotation)
    ids = genemap.lookup(annotation, lambda n: n).get(name) or genemap.lookup(annotation, lambda n: n.replace("_", "-")).get(name)
    rules = {"mapped_exact_gene": "exact", "mapped_exact_gene_id_only": "gene_id only", "mapped_hyphen": "hyphen"}
    result = next((rules[k] for k, v in counts.items() if v and k in rules), "unresolved")
    inside = "yes" if hit and hit[1] in mapped else "no"
    return {"name_rule": result, "geneids": len(ids or ()), "inside_frozen_map": inside}


def build(xlsx, files, absent, gtf, map_path, expected):
    data = read_table(xlsx)
    nt = [r for r in data if r[TARGET] == NT_LABEL]
    targets = {r[TARGET] for r in data if r[TARGET] != NT_LABEL}
    seen = {"data_rows": len(data), "non_targeting_guides": len(nt), "targets": len(targets)}
    if seen != expected:
        raise SystemExit(f"table counts differ from the registered ones: {seen}")
    sequences = {r[SEQUENCE] for r in data}
    ours = {path.name: read_ours(path, column) for path, (column, _) in files.items()}
    all_targets = set().union(*(o[1] for o in ours.values()))
    all_sequences = set().union(*(o[2] for o in ours.values()))
    missed = all_sequences - sequences

    annotation, _ = genemap.read_annotation(gtf)
    mapped = exclude.read_map(map_path)
    table_only = []
    for name in sorted(targets - all_targets, key=name_hash):
        rows = [r for r in data if r[TARGET] == name]
        ids = {r[TARGET_ID] for r in rows}
        table_only.append({"sha256": name_hash(name), "guides": len(rows),
                           "rows_state_same_target_gene_id": "yes" if len(ids) == 1 and "" not in ids else "no",
                           **name_rule(name, annotation, mapped)})
    observed = {
        "ours_unmatched_that_match_after_dropping_one_end_base": sum(s[1:] in sequences or s[:-1] in sequences for s in missed),
        "ours_unmatched_that_match_after_adding_one_base": sum(any(s in (p[1:], p[:-1]) for p in sequences) for s in missed),
        "ours_unmatched_that_match_reverse_complement": sum(revcomp(s) in sequences for s in missed),
    }
    return {
        "table2": {"sheet": SHEET, **seen, "targeting_guides": len(data) - len(nt), "distinct_sequences": len(sequences),
                   "non_targeting_label": NT_LABEL, "library_or_species_column": None},
        "our_files": {n: {"targets": len(o[1]), "rows": o[0]["rows"], "distinct_sequences": len(o[2])} for n, o in ours.items()},
        "targets": {"union": compare(targets, all_targets), **{n: compare(targets, o[1]) for n, o in ours.items()}},
        "sequences": {"union": compare(sequences, all_sequences), **{n: compare(sequences, o[2]) for n, o in ours.items()}},
        "sequence_observations": observed,
        "absent_by_ruling_target_in_table2": "yes" if absent in {name_hash(t) for t in targets} else "no",
        "targets_only_in_table2": table_only,
        "mismatch_sha256": {
            "targets_only_in_ours": sorted(map(name_hash, all_targets - targets)),
            "sequences_only_in_table2": sorted(map(name_hash, sequences - all_sequences)),
            "sequences_only_in_ours": sorted(map(name_hash, missed)),
        },
    }


def targets_differ(result):
    union = result["targets"]["union"]
    return bool(union["only_in_table2"] or union["only_in_ours"])


def run():
    pinned = {XLSX: XLSX_SHA, EXCLUDE_SCRIPT: EXCLUDE_SHA, **exclude.SHA}
    for path, expected in pinned.items():
        if genemap.sha256_file(path) != expected:
            raise SystemExit(f"hash differs from the recorded one: {path.name}")
    result = {"step": "LEAD-1216-M5T: guide targets against the design table", "inputs": {p.name: h for p, h in pinned.items()}}
    result.update(build(XLSX, exclude.FILES, exclude.ABSENT, genemap.GTF, genemap.MAP, EXPECTED))
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in result.items() if k != "mismatch_sha256"}, indent=1))
    if targets_differ(result):
        raise SystemExit("targets differ between Table 2 and our lists")


def selftest():
    def sheet_xml(rows):
        out = []
        for n, row in enumerate(rows, 1):
            cells = "".join(f'<c r="{chr(65 + i)}{n}" t="inlineStr"><is><t>{v}</t></is></c>' for i, v in enumerate(row) if v)
            out.append(f'<row r="{n}">{cells}</row>')
        return f'<worksheet xmlns="{M[1:-1]}"><sheetData>{"".join(out)}</sheetData></worksheet>'

    def book(path, rows, sheet=SHEET):
        ns = M[1:-1]
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("xl/workbook.xml", f'<workbook xmlns="{ns}" xmlns:r="{REL[1:-3]}"><sheets>'
                       f'<sheet name="TableS1. x" r:id="a"/><sheet name="{sheet}" r:id="b"/></sheets></workbook>')
            z.writestr("xl/_rels/workbook.xml.rels", '<R><r Id="a" Target="worksheets/sheet1.xml"/>'
                       '<r Id="b" Target="worksheets/sheet2.xml"/></R>')
            z.writestr("xl/sharedStrings.xml", f'<sst xmlns="{ns}"/>')
            z.writestr("xl/worksheets/sheet1.xml", "not xml: must never be read")
            z.writestr("xl/worksheets/sheet2.xml", sheet_xml(rows))
        return path

    def guide(target, seq, gid="t"):
        return ["i", "n", seq, gid, target, "1", "s", "note"]

    def gene(gid, name):
        attrs = f'gene_id "{name}"; transcript_id ""; db_xref "GeneID:{gid}"; gene "{name}"; gene_biotype "x"; '
        return "\t".join(["c1", "x", "gene", "1", "2", ".", "+", ".", attrs])

    def stops(*args):
        try:
            build(*args)
        except SystemExit:
            return True
        return False

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        rows = [["title"], HEADER, guide("AAA ", "ACCA "), guide("B-B", "GGGT", "x"), guide("B-B", "GGGA", "y"),
                guide("Ccc", "CCCC"), guide("NT", "TTTT")]
        xlsx = book(tmp / "a.xlsx", rows)
        ours = tmp / "one.csv"
        head = "id,target_gene_name,feature_type,sequence\n"
        kind = "CRISPR Guide Capture"
        ours.write_text(head + f"1,AAA,{kind},ACCA\n2,ccc,{kind},CCCC\n3,DDD,{kind},ACCC\n4,Non-Targeting,{kind},AAAA\n")
        with gzip.open(tmp / "a.gz", "wt", newline="") as f:
            f.write("\n".join([gene(1, "AAA"), gene(2, "B_B"), gene(3, "Ccc")]) + "\n")
        (tmp / "m.tsv").write_text("row_index\tname\tgene_id\n1\tB-B\t2\n")
        files = {ours: ("target_gene_name", {})}
        want = {"data_rows": 5, "non_targeting_guides": 1, "targets": 3}
        rest = (name_hash("B-B"), tmp / "a.gz", tmp / "m.tsv", want)
        res = build(xlsx, files, *rest)
        assert res["targets"]["union"] == {"in_both": 1, "only_in_table2": 2, "only_in_ours": 2}  # Ccc is not ccc
        assert res["sequences"]["union"] == {"in_both": 2, "only_in_table2": 3, "only_in_ours": 2}
        assert res["sequence_observations"]["ours_unmatched_that_match_reverse_complement"] == 2
        assert res["absent_by_ruling_target_in_table2"] == "yes" and targets_differ(res)
        assert res["mismatch_sha256"]["targets_only_in_ours"] == sorted([name_hash("ccc"), name_hash("DDD")])
        only = {r["sha256"]: r for r in res["targets_only_in_table2"]}
        assert only[name_hash("B-B")] == {"sha256": name_hash("B-B"), "guides": 2, "rows_state_same_target_gene_id": "no",
                                          "name_rule": "hyphen", "geneids": 1, "inside_frozen_map": "yes"}
        assert only[name_hash("Ccc")]["name_rule"] == "exact" and only[name_hash("Ccc")]["inside_frozen_map"] == "no"
        assert build(xlsx, files, name_hash("zz"), *rest[1:])["absent_by_ruling_target_in_table2"] == "no"
        same = book(tmp / "b.xlsx", [["title"], HEADER, guide("AAA", "ACCA"), guide("ccc", "CCCC"), guide("DDD", "ACCC"),
                                     guide("NT", "AAAA"), guide("NT", "AAAA")])
        assert not targets_differ(build(same, files, "", tmp / "a.gz", tmp / "m.tsv",
                                        {"data_rows": 5, "non_targeting_guides": 2, "targets": 3}))
        assert stops(xlsx, files, rest[0], tmp / "a.gz", tmp / "m.tsv", {**want, "targets": 4})
        changed = [*HEADER[:4], "target_name", *HEADER[5:]]
        assert stops(book(tmp / "c.xlsx", [["title"], changed, *rows[2:]]), files, *rest)
        assert stops(book(tmp / "d.xlsx", rows, sheet="TableS2.other"), files, *rest)
        assert stops(book(tmp / "e.xlsx", [*rows[:3], [], *rows[3:]]), files, *rest)
    print("selftest PASS")


if __name__ == "__main__":
    {"run": run, "selftest": selftest}[sys.argv[1]]()
