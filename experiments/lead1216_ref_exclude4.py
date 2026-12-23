"""LEAD-1216-M5X amendment 2: excluded GeneIDs from three design files and Supplementary Table 2 together.

Pre-registration: EXPERIMENT_LOG.md, section LEAD-1216-M5X, amendment 2. Design files, annotation and the frozen map only.
No target name is printed or written to the JSON.

    uv run python -I -X utf8 experiments/lead1216_ref_exclude4.py selftest
    uv run python -I -X utf8 experiments/lead1216_ref_exclude4.py run
"""

import csv
import gzip
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECK_SCRIPT = HERE / "lead1216_ref_design_check.py"
spec = importlib.util.spec_from_file_location("lead1216_ref_design_check", CHECK_SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)
exclude, genemap, name_hash = check.exclude, check.genemap, check.name_hash

OLD_TSV = exclude.OUT_TSV  # the 44 exclusions of amendment 1; read only
OUT_TSV = exclude.DESIGN / "exclusions_v3.tsv"
OUT = exclude.ROOT / "experiments/results_lead1216/ref_exclusions_2026-12-20_v3.json"
SHA = {
    CHECK_SCRIPT: "d497fb1920c156f33d0a833a0a04252195219bd496e830295c784754f97fa0b9",
    check.EXCLUDE_SCRIPT: check.EXCLUDE_SHA,
    check.XLSX: check.XLSX_SHA,
    OLD_TSV: "74c02462966f45fca1992ffad175691444ae95ea6a4e7cdebb6a16fe8c024fee",
    **exclude.SHA,
}
EXPECTED = {"targets": 47, "excluded": 46, "excluded_inside_frozen_map": 46, "annotation_absent": 1, "r_allowed": 34_047,
            "earlier_exclusions": 44, "earlier_exclusions_kept": 44, "added": 2}


def read_old(path):
    with open(path, encoding="utf-8", newline="") as f:
        return {r["target_name"]: r["gene_id"] for r in csv.DictReader(f, delimiter="\t")}


def build(names, absent, gtf, map_path, old_path, tsv_path, expected):
    """Resolve the joined names once. Every expected number must be met, or nothing is written."""
    tsv_path.unlink(missing_ok=True)
    names = sorted(names)
    annotation, _ = genemap.read_annotation(gtf)
    hit, counts, _ = genemap.match(names, annotation)
    missing = [n for row, n in enumerate(names, 1) if row not in hit]
    _, alone, _ = genemap.match(missing, annotation)  # the ruling covers zero GeneIDs only
    ruled = [name_hash(n) for n in missing] == [absent] and alone["suffix_unmatched"] + alone["other_unmatched"] == 1
    now = {names[row - 1]: gid for row, gid in hit.items()}
    ids, mapped, old = set(now.values()), exclude.read_map(map_path), read_old(old_path)
    seen = {"targets": len(names), "excluded": len(ids), "excluded_inside_frozen_map": len(ids & mapped),
            "annotation_absent": len(missing), "r_allowed": len(mapped - ids), "earlier_exclusions": len(old),
            "earlier_exclusions_kept": sum(now.get(n) == g for n, g in old.items()), "added": len(ids - set(old.values()))}
    result = {"seen": seen, "differs_from_expected": {k: v for k, v in expected.items() if seen[k] != v},
              "match_counts": counts, "shared_geneid_between_targets": counts["shared_geneid"],
              "targets_with_several_geneids": counts["ambiguous"], "ruling_applies": ruled,
              "frozen_map_geneids": len(mapped)}
    result["step_stopped"] = bool(result["differs_from_expected"] or not ruled or counts["shared_geneid"]
                                  or counts["ambiguous"] or len(ids) != len(now))
    if result["step_stopped"]:
        return result
    with open(tsv_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("target_name\tgene_id\n")
        f.writelines(f"{n}\t{now[n]}\n" for n in sorted(now))
    return result | {"excluded_geneids": sorted(map(int, ids)), "added_geneids": sorted(map(int, ids - set(old.values()))),
                     "exclusions_sha256": genemap.sha256_file(tsv_path)}


def run():
    for path, expected in SHA.items():
        if genemap.sha256_file(path) != expected:
            raise SystemExit(f"hash differs from the recorded one: {path.name}")
    sources = {p.name: exclude.read_design(p, column)[1] for p, (column, _) in exclude.FILES.items()}
    sources[check.SHEET] = {r[check.TARGET] for r in check.read_table(check.XLSX) if r[check.TARGET] != check.NT_LABEL}
    result = {"step": "LEAD-1216-M5X amendment 2: exclusion list from four sources",
              "inputs": {p.name: h for p, h in SHA.items()}, "targets_per_source": {k: len(v) for k, v in sources.items()}}
    result |= build(set().union(*sources.values()), exclude.ABSENT, genemap.GTF, genemap.MAP, OLD_TSV, OUT_TSV, EXPECTED)
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=1))
    if result["step_stopped"]:
        raise SystemExit("step stopped")


def selftest():
    def gene(gid, name):
        attrs = f'gene_id "{name}"; transcript_id ""; db_xref "GeneID:{gid}"; gene "{name}"; gene_biotype "x"; '
        return "\t".join(["c1", "x", "gene", "1", "2", ".", "+", ".", attrs])

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def annotation(name, *genes):
            with gzip.open(tmp / name, "wt", newline="") as f:
                f.write("\n".join(gene(*g) for g in genes) + "\n")
            return tmp / name

        base = [(1, "AAA"), (2, "B_B"), (3, "CCC"), (4, "DDD")]
        gtf = annotation("a.gz", *base)
        (tmp / "m.tsv").write_text("row_index\tname\tgene_id\n1\tAAA\t1\n2\tB-B\t2\n3\tCCC\t3\n4\tDDD\t4\n5\tEEE\t5\n")
        (tmp / "old.tsv").write_text("target_name\tgene_id\tin_frozen_map\nAAA\t1\tyes\n")
        want = {"targets": 4, "excluded": 3, "excluded_inside_frozen_map": 3, "annotation_absent": 1, "r_allowed": 2,
                "earlier_exclusions": 1, "earlier_exclusions_kept": 1, "added": 2}
        names, out, nope = {"AAA", "B-B", "CCC", "NOPE"}, tmp / "e.tsv", name_hash("NOPE")

        def go(names=names, absent=nope, gtf=gtf, old="old.tsv", want=want):
            res = build(names, absent, gtf, tmp / "m.tsv", tmp / old, out, want)
            assert res["step_stopped"] != out.exists()
            return res

        good = go()
        assert not good["step_stopped"] and good["seen"] == want
        assert good["excluded_geneids"] == [1, 2, 3] and good["added_geneids"] == [2, 3]
        assert out.read_text() == "target_name\tgene_id\nAAA\t1\nB-B\t2\nCCC\t3\n"
        assert go()["exclusions_sha256"] == good["exclusions_sha256"]
        assert go(names | {"DDD"})["step_stopped"]  # one target too many
        assert go(names - {"CCC"})["step_stopped"]  # one target too few
        assert go(absent=name_hash("AAA"))["step_stopped"]  # the ruling names another target
        assert go((names - {"CCC"}) | {"ALSO"})["step_stopped"]  # a second absent target
        assert go(want=want | {"r_allowed": 3})["step_stopped"]
        several = go(gtf=annotation("b.gz", *base, (9, "NOPE"), (10, "NOPE")))  # several GeneIDs are not absence
        assert several["step_stopped"] and not several["ruling_applies"]
        assert go((names - {"CCC"}) | {"B_B"})["step_stopped"]  # two names, one GeneID
        (tmp / "other.tsv").write_text("target_name\tgene_id\tin_frozen_map\nAAA\t7\tyes\n")
        assert go(old="other.tsv")["seen"]["earlier_exclusions_kept"] == 0  # an earlier exclusion changed
        assert not out.exists()
    print("selftest PASS")


if __name__ == "__main__":
    {"run": run, "selftest": selftest}[sys.argv[1]]()
