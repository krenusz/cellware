"""Field inventory for the sealed-by-field map (counts only, no values printed).

Walks data/dryad_4539d/raw Results tables; one field = one table. start_cells = rows at the table's minimum Slice.
Writes data/dryad_4539d/fields.tsv (field_id, run, condition, start_cells).
"""
import csv
import hashlib
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "data", "dryad_4539d", "raw", "ExperimentalData")
OUT = os.path.join(HERE, "..", "data", "dryad_4539d", "fields.tsv")
COND = {"F3NW+Sm": "S2_c1", "F3NW-Sm": "S2_c0", "F3pTN001+Sm": "S1_c1", "F3pTN001-Sm": "S1_c0"}


def main():
    rows = []
    for d, _, fs in os.walk(ROOT):
        rel_d = os.path.relpath(d, ROOT).replace("\\", "/")
        if "__MACOSX" in rel_d or not rel_d.endswith("/Results"):
            continue
        for f in sorted(fs):
            if not (f.startswith("Results") and f.endswith(".xls")) or f.startswith("._"):
                continue
            strain = rel_d.split("/")[0]
            run = rel_d.rsplit("/Results", 1)[0]
            sl = []
            with open(os.path.join(d, f), encoding="utf-8", errors="replace", newline="") as fh:
                rd = csv.reader(fh, delimiter="\t")
                i = next(rd).index("Slice")
                for r in rd:
                    if len(r) > i and r[i].strip():
                        sl.append(float(r[i]))
            m = min(sl)
            rows.append((rel_d + "/" + f, run, COND[strain], sum(s == m for s in sl)))
    rows.sort()
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("field_id\trun\tcondition\tstart_cells\n")
        for r in rows:
            fh.write("\t".join(map(str, r)) + "\n")
    print("fields", len(rows), "runs", len({r[1] for r in rows}), "start_cells", sum(r[3] for r in rows))
    print("fields by condition", dict(Counter(r[2] for r in rows)))
    print("sha256", hashlib.sha256(open(OUT, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
