"""LEAD-1216-M5X: excluded GeneIDs from the published guide design.

Pre-registration: EXPERIMENT_LOG.md, section LEAD-1216-M5X and its amendment 1. Design files, annotation and the frozen map only.
No target name is printed or written to the JSON.

    uv run python -I -X utf8 experiments/lead1216_ref_exclude.py selftest
    uv run python -I -X utf8 experiments/lead1216_ref_exclude.py run
"""

import csv
import gzip
import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GENEMAP_SCRIPT = HERE / "lead1216_ref_genemap.py"
spec = importlib.util.spec_from_file_location("lead1216_ref_genemap", GENEMAP_SCRIPT)
genemap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(genemap)

DESIGN = ROOT / "data/lead1216_ref_meta/gse284197_design"
TARGETED = ROOT / "data/lead1216_ref_meta/perturb_repo_design/feature_ref-targeted.csv"
# file -> (the column that holds the target gene, expected guides, targets, non-targeting rows or None)
FILES = {
    DESIGN / "GSE284197_feature_ref.csv.gz": ("target_gene_name", {"guides": 164, "targets": 44, "non_targeting": 20}),
    DESIGN / "GSE284197_feature_ref-illumina.csv.gz": ("id", {"guides": 11, "targets": 2}),
    TARGETED: ("target_gene_name", {}),
}
OUT_TSV = DESIGN / "exclusions.tsv"
OUT = ROOT / "experiments/results_lead1216/ref_exclusions_2026-12-20_v2.json"
SHA = {
    DESIGN / "GSE284197_feature_ref.csv.gz": "866ee7f6ada6d3b113771dc9dc97778a5403af9ee68767b9e8bc1085deb680cc",
    DESIGN / "GSE284197_feature_ref-illumina.csv.gz": "bd2bad43f0c8e5936d1f0a0e8f58b2ca3eca859904dc4cb596d1c0db77449f1b",
    TARGETED: "005a28721718bfb942a78bad3ccc5d31648bf12f0ae33e83470601d255395cb3",
    genemap.GTF: genemap.SHA[genemap.GTF],
    genemap.MAP: "0b8eb3ee2919f190baea8cdc5a19e965bfe3468d5d1b8a3ddee613db664e3144",
    GENEMAP_SCRIPT: "6918ed1e52a497b7389c37833a2420e669d52f17c826068704d21bb6de7db57e",
}
N_MAPPED = 34_093
CONTROL = "non-targeting"
GUIDE_KINDS = {"CRISPR Guide Capture", "CRISPR Direct Capture"}
# SHA256 of the name of the one target ruled absent from the annotation (approved 2026-12-20)
ABSENT = "2e828b86cb1db5b9206d5196e0921bbf9b47531031d7680a7eaf93c2473052f8"


def name_hash(name):
    return hashlib.sha256(name.encode("utf-8")).hexdigest()


def read_design(path, column):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns, rows = reader.fieldnames, list(reader)
    if not rows or any(r.get("feature_type") not in GUIDE_KINDS for r in rows):
        raise SystemExit("a row does not state a guide feature type")
    values = [r[column] or "" for r in rows]
    if any(not v.strip() or v != v.strip() for v in values):
        raise SystemExit("blank or padded entry in the target column")
    targets = {v for v in values if v.casefold() != CONTROL}
    info = {"columns": columns, "target_column": column, "rows": len(rows), "guides": len(rows),
            "targets": len(targets), "non_targeting": sum(v.casefold() == CONTROL for v in values)}
    return info, targets


def read_map(path):
    with open(path, encoding="utf-8", newline="") as f:
        return {r["gene_id"] for r in csv.DictReader(f, delimiter="\t")}


def build(files, gtf_path, map_path, tsv_path, absent=None):
    info, sets = {}, []
    for path, (column, expected) in files.items():
        info[path.name], targets = read_design(path, column)
        info[path.name]["differs_from_expected"] = {
            k: {"expected": v, "seen": info[path.name][k]} for k, v in expected.items() if info[path.name][k] != v}
        sets.append(targets)
    names = sorted(set.union(*sets))
    annotation, _ = genemap.read_annotation(gtf_path)
    hit, counts, _ = genemap.match(names, annotation)
    unresolved = {"zero_geneids": counts["suffix_unmatched"] + counts["other_unmatched"],
                  "several_geneids": counts["ambiguous"], "shared_geneid_between_targets": counts["shared_geneid"]}
    missing = [n for row, n in enumerate(names, 1) if row not in hit]
    ruled = [n for n in missing if name_hash(n) == absent]
    if ruled:  # the ruling covers zero GeneIDs only, not several and not a shared one
        _, alone, _ = genemap.match(ruled, annotation)
        if alone["suffix_unmatched"] + alone["other_unmatched"] != 1:
            ruled = []
    ruling_applies = absent is None or len(ruled) == 1
    result = {
        "files": info,
        "targets_union": len(names),
        "targets_in_all_files": len(set.intersection(*sets)),
        "targets_only_in_this_file": {
            p.name: len(s - set().union(*(o for o in sets if o is not s))) for p, s in zip(files, sets, strict=True)},
        "match_counts": counts,
        "resolved_targets": len(hit),
        "unresolved_targets": len(names) - len(hit),
        "absent_by_ruling": len(ruled),
        "ruling_applies": ruling_applies,
        "unresolved_without_ruling": len(missing) - len(ruled),
        "unresolved_reasons": unresolved,
        "vector_barcode_and_guide_features": "absent from the RefSeq 103 index by construction",
        "step_stopped": len(missing) != len(ruled) or not ruling_applies,
    }
    assert result["unresolved_targets"] == sum(unresolved.values())
    tsv_path.unlink(missing_ok=True)
    if result["step_stopped"]:
        return result
    mapped = read_map(map_path)
    inside = sorted((g for g in hit.values() if g in mapped), key=int)
    with open(tsv_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("target_name\tgene_id\tin_frozen_map\n")
        for row in sorted(hit):
            f.write(f"{names[row - 1]}\t{hit[row]}\t{'yes' if hit[row] in mapped else 'no'}\n")
    result.update({
        "excluded_geneids": sorted(int(g) for g in hit.values()),
        "excluded_geneids_inside_frozen_map": [int(g) for g in inside],
        "n_excluded": len(hit),
        "n_excluded_inside_frozen_map": len(inside),
        "frozen_map_geneids": len(mapped),
        "r_allowed": len(mapped) - len(inside),
        "exclusions_sha256": genemap.sha256_file(tsv_path),
    })
    return result


def run():
    for path, expected in SHA.items():
        if genemap.sha256_file(path) != expected:
            raise SystemExit(f"hash differs from the recorded one: {path.name}")
    result = {"step": "LEAD-1216-M5X: exclusion list", "inputs": {p.name: h for p, h in SHA.items()}}
    result.update(build(FILES, genemap.GTF, genemap.MAP, OUT_TSV, ABSENT))
    if not result["step_stopped"] and result["frozen_map_geneids"] != N_MAPPED:
        raise SystemExit("frozen map size differs from the pre-registration")
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=1))
    if result["step_stopped"]:
        raise SystemExit("step stopped: unresolved target or ruling not applicable")


def selftest():
    def gene(gid, name):
        attrs = f'gene_id "{name}"; transcript_id ""; db_xref "GeneID:{gid}"; gene "{name}"; gene_biotype "x"; '
        return "\t".join(["c1", "x", "gene", "1", "2", ".", "+", ".", attrs])

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def write(name, text):
            with (gzip.open if name.endswith(".gz") else open)(tmp / name, "wt", newline="") as f:
                f.write(text)
            return tmp / name

        gtf = write("a.gz", "\n".join([gene(1, "AAA"), gene(2, "B_B"), gene(3, "CCC")]) + "\n")
        (tmp / "m.tsv").write_text("row_index\tname\tgene_id\n1\tAAA\t1\n2\tB-B\t2\n9\tDDD\t9\n")
        one = write("one.gz", "id,target_gene_name,feature_type\n" + "".join(
            f"{r},CRISPR Guide Capture\n" for r in ("g1,AAA", "g2,AAA", "g3,Non-Targeting", "g4,CCC")))
        two = write("two.gz", "id,feature_type\n" + "".join(
            f"{r},CRISPR Direct Capture\n" for r in ("AAA", "B-B", "non-targeting")))
        files = {one: ("target_gene_name", {"guides": 4, "targets": 2, "non_targeting": 1}),
                 two: ("id", {"guides": 99, "targets": 2})}
        res = build(files, gtf, tmp / "m.tsv", tmp / "e.tsv")
        assert not res["step_stopped"] and res["targets_union"] == 3 and res["targets_in_all_files"] == 1
        assert res["targets_only_in_this_file"] == {"one.gz": 1, "two.gz": 1}
        assert res["files"]["one.gz"]["differs_from_expected"] == {}
        assert res["files"]["two.gz"]["differs_from_expected"] == {"guides": {"expected": 99, "seen": 3}}
        assert res["excluded_geneids"] == [1, 2, 3] and res["excluded_geneids_inside_frozen_map"] == [1, 2]
        assert res["r_allowed"] == 1
        assert (tmp / "e.tsv").read_text().splitlines()[1:] == ["AAA\t1\tyes", "B-B\t2\tyes", "CCC\t3\tno"]
        assert build(files, gtf, tmp / "m.tsv", tmp / "e.tsv")["exclusions_sha256"] == res["exclusions_sha256"]

        bad = write("bad.gz", "id,target_gene_name,feature_type\n"
                    "g1,AAA,CRISPR Guide Capture\ng2,NOPE,CRISPR Guide Capture\n")
        res = build({bad: ("target_gene_name", {})}, gtf, tmp / "m.tsv", tmp / "e.tsv")
        assert res["step_stopped"] and res["unresolved_targets"] == 1 and res["unresolved_reasons"]["zero_geneids"] == 1
        assert "excluded_geneids" not in res and not (tmp / "e.tsv").exists()

        def stopped(path, absent):
            out = build({path: ("target_gene_name", {})}, gtf, tmp / "m.tsv", tmp / "e.tsv", absent)
            assert out["step_stopped"] != (tmp / "e.tsv").exists()
            return out["step_stopped"], out["absent_by_ruling"], out["unresolved_without_ruling"]

        assert stopped(bad, name_hash("NOPE")) == (False, 1, 0)  # the ruled target, nothing else open
        assert [r.split("\t")[0] for r in (tmp / "e.tsv").read_text().splitlines()[1:]] == ["AAA"]
        assert stopped(bad, name_hash("OTHER")) == (True, 0, 1)  # the ruling names another target
        assert stopped(bad, name_hash("AAA")) == (True, 0, 1)  # the ruled target has a GeneID
        head = "id,target_gene_name,feature_type\n"
        more = write("more.csv", head + "g1,NOPE,CRISPR Guide Capture\ng2,ALSO,CRISPR Guide Capture\n")
        assert stopped(more, name_hash("NOPE")) == (True, 1, 1)  # a second unresolved target still stops
        fine = write("fine.csv", head + "g1,AAA,CRISPR Guide Capture\n")
        assert stopped(fine, name_hash("NOPE")) == (True, 0, 0)  # the ruled target is not in the design
        twice = write("twice.gz", "\n".join([gene(1, "AAA"), gene(2, "B_B"), gene(3, "CCC"), gene(4, "AAA")]) + "\n")
        out = build({fine: ("target_gene_name", {})}, twice, tmp / "m.tsv", tmp / "e.tsv", name_hash("AAA"))
        assert out["step_stopped"] and out["absent_by_ruling"] == 0  # several GeneIDs are not absence
        for kind in ("Gene Expression", ""):
            odd = write("odd.csv", head + f"g1,AAA,CRISPR Guide Capture\ng2,CCC,{kind}\n")
            try:
                read_design(odd, "target_gene_name")
            except SystemExit:
                continue
            raise AssertionError("a row without a guide kind was accepted")
    print("selftest PASS")


if __name__ == "__main__":
    {"run": run, "selftest": selftest}[sys.argv[1]]()
