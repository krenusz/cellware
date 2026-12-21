"""LEAD-1216-M5I: name-to-GeneID table for the GSE226451 gene file.

Pre-registration: EXPERIMENT_LOG.md, section LEAD-1216-M5I (rule: PREREG_LEAD1216.md Amendment 5).
Names and annotation only; no expression value. No gene name is printed or written to the JSON.

    uv run python -I -X utf8 experiments/lead1216_ref_genemap.py selftest
    uv run python -I -X utf8 experiments/lead1216_ref_genemap.py run
"""

import gzip
import hashlib
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GENES = ROOT / "data/lead1216_ref_meta/gse226451/GSE226451_Mac_dev_row_genes.tsv.gz"
GTF = ROOT / "data/lead1216_ref_meta/refseq103/GCF_003339765.1_Mmul_10_genomic.gtf.gz"
MAP = ROOT / "data/lead1216_ref_meta/refseq103/name_to_geneid.tsv"
OUT = ROOT / "experiments/results_lead1216/ref_genemap_2026-12-20.json"
SHA = {
    GENES: "b83fb1a62f8a1e0a83df12bbe657e00c12671a14fb9af56e0b4e406c79ec5265",
    GTF: "2fe11d44f5e3978959f73fbbbc5122dd70a124135a4643630b814e1c5c04ef74",
}
N_GENES = 34_619
ATTR = re.compile(r'\s*(\w+) "((?:[^"\\]|\\.)*)";')


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def read_names(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        names = [line.rstrip("\r\n") for line in f]
    if any("\t" in n or not n.strip() for n in names) or len(set(names)) != len(names):
        raise SystemExit("gene file is not one column of unique, non-blank names")
    return names


def read_annotation(path):
    """Gene rows -> {GeneID: {"gene": names, "gene_id": names, "biotype": values}} and row counts."""
    genes = {}
    seen = Counter()
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for line in f:
            if line.startswith("#"):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) != 9:
                raise SystemExit("annotation row without 9 columns")
            if cols[2] != "gene":
                continue
            seen["gene_rows"] += 1
            attrs = {}
            pos = 0
            while m := ATTR.match(cols[8], pos):
                attrs.setdefault(m.group(1), []).append(m.group(2))
                pos = m.end()
            if cols[8][pos:].strip():
                raise SystemExit("gene row with an attribute text that does not parse")
            ids = {v.split(":", 1)[1] for v in attrs.get("db_xref", []) if v.startswith("GeneID:")}
            if not ids:
                seen["gene_rows_without_geneid"] += 1
                continue
            if len(ids) > 1 or not next(iter(ids)).isdigit():
                raise SystemExit("gene row with several or non-numeric GeneIDs")
            g = genes.setdefault(next(iter(ids)), {"gene": set(), "gene_id": set(), "biotype": set()})
            for key in ("gene", "gene_id"):
                seen[f"gene_rows_without_{key}_attribute"] += not attrs.get(key)
                g[key].update(v for v in attrs.get(key, []) if v)
            g["biotype"].update(attrs.get("gene_biotype", []))
    return genes, seen


def lookup(genes, change):
    table = {}
    for gid, g in genes.items():
        for name in g["gene"] | g["gene_id"]:
            table.setdefault(change(name), set()).add(gid)
    return table


def match(names, genes):
    """Returns ({row index: GeneID}, per-status counts that partition the reference names, GeneIDs reached)."""
    exact = lookup(genes, lambda n: n)
    hyphen = lookup(genes, lambda n: n.replace("_", "-"))
    hit, status = {}, {}
    for row, name in enumerate(names, 1):
        step, ids = ("exact", exact[name]) if name in exact else ("hyphen", hyphen.get(name, set()))
        if not ids:
            status[row] = "suffix_unmatched" if re.search(r"\.\d+$", name) else "other_unmatched"
        elif len(ids) > 1:
            status[row] = "ambiguous"
        else:
            gid = next(iter(ids))
            hit[row] = gid
            if step == "hyphen":
                status[row] = "mapped_hyphen"
            else:
                status[row] = "mapped_exact_gene" if name in genes[gid]["gene"] else "mapped_exact_gene_id_only"
    times = Counter(hit.values())
    reached = set(times)
    for row, gid in list(hit.items()):
        if times[gid] > 1:
            status[row] = "shared_geneid"
            del hit[row]
    keys = ("mapped_exact_gene", "mapped_exact_gene_id_only", "mapped_hyphen", "ambiguous", "shared_geneid",
            "suffix_unmatched", "other_unmatched")
    tally = Counter(status.values())
    return hit, {k: tally[k] for k in keys}, reached


def biotypes(genes, ids):
    tally = Counter("|".join(sorted(genes[g]["biotype"])) or "none" for g in ids)
    return dict(sorted(tally.items()))


def build(genes_path, gtf_path, map_path):
    names = read_names(genes_path)
    genes, seen = read_annotation(gtf_path)
    hit, counts, reached = match(names, genes)
    with open(map_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("row_index\tname\tgene_id\n")
        for row in sorted(hit):
            f.write(f"{row}\t{names[row - 1]}\t{hit[row]}\n")
    mapped = set(hit.values())
    assert len(mapped) == len(hit) and sum(counts.values()) == len(names)
    absent = set(genes) - mapped
    share = len(hit) / len(names)
    return {
        "reference_names": len(names),
        "status_counts": counts,
        "mapped": len(hit),
        "mapped_share": round(share, 6),
        "below_95_percent_stop": share < 0.95,
        "annotation": {"gene_rows": seen["gene_rows"], "distinct_geneids": len(genes),
                       "gene_rows_without_geneid": seen["gene_rows_without_geneid"],
                       "gene_rows_without_gene_attribute": seen["gene_rows_without_gene_attribute"],
                       "gene_rows_without_gene_id_attribute": seen["gene_rows_without_gene_id_attribute"]},
        "biotype_mapped": biotypes(genes, mapped),
        "biotype_annotation_genes_not_in_map": biotypes(genes, absent),
        "of_which_removed_as_shared_geneid": biotypes(genes, absent & reached),
        "map_sha256": sha256_file(map_path),
    }


def run():
    for path, expected in SHA.items():
        if sha256_file(path) != expected:
            raise SystemExit(f"hash differs from the recorded one: {path.name}")
    result = {"step": "LEAD-1216-M5I: name-to-GeneID map", "inputs": {p.name: h for p, h in SHA.items()}}
    result.update(build(GENES, GTF, MAP))
    if result["reference_names"] != N_GENES:
        raise SystemExit("gene count differs from the pre-registration")
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=1))


def selftest():
    def row(gid, gene, gene_id, biotype="protein_coding", feature="gene"):
        xref = f' db_xref "GeneID:{gid}";' if gid else ""
        attrs = f'gene_id "{gene_id}"; transcript_id ""; db_xref "Other:1";{xref} gene "{gene}"; gene_biotype "{biotype}"; '
        return "\t".join(["c1", "x", feature, "1", "2", ".", "+", ".", attrs])

    rows = [
        "#header",
        row(1, "PLAIN", "PLAIN"),
        row(2, "HY_PH", "HY_PH"),
        row(3, "AMB", "AMB"), row(4, "other", "AMB", "lncRNA"),
        row(5, "SHARED_A", "SHARED_B"),
        row(6, "BYGENE", "BYID"),
        row(7, "UNUSED", "UNUSED", "pseudogene"),
        row(None, "NOID", "NOID"),
        row(8, "TXONLY", "TXONLY", feature="transcript"),
        row(9, "A_B", "A_B"), row(10, "A-B", "A-B"),
    ]
    names = ["PLAIN", "HY-PH", "AMB", "SHARED_A", "SHARED_B", "BYID", "CLONE.1", "NOID", "TXONLY", "A-B"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with gzip.open(tmp / "g.gz", "wt", newline="") as f:
            f.write("".join(n + "\n" for n in names))
        with gzip.open(tmp / "a.gz", "wt", newline="") as f:
            f.write("\n".join(rows) + "\n")
        res = build(tmp / "g.gz", tmp / "a.gz", tmp / "m.tsv")
        assert res["status_counts"] == {
            "mapped_exact_gene": 2, "mapped_exact_gene_id_only": 1, "mapped_hyphen": 1, "ambiguous": 1,
            "shared_geneid": 2, "suffix_unmatched": 1, "other_unmatched": 2}, res["status_counts"]
        assert (tmp / "m.tsv").read_text().splitlines()[1:] == ["1\tPLAIN\t1", "2\tHY-PH\t2", "6\tBYID\t6", "10\tA-B\t10"]
        assert res["annotation"]["gene_rows"] == 10 and res["annotation"]["distinct_geneids"] == 9
        assert res["annotation"]["gene_rows_without_geneid"] == 1
        assert res["biotype_mapped"] == {"protein_coding": 4}
        assert res["of_which_removed_as_shared_geneid"] == {"protein_coding": 1}
        assert build(tmp / "g.gz", tmp / "a.gz", tmp / "m.tsv")["map_sha256"] == res["map_sha256"]
    print("selftest PASS")


if __name__ == "__main__":
    {"run": run, "selftest": selftest}[sys.argv[1]]()
