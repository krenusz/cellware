"""Upper bound on families in data/dryad_s2t5t: counts only, no values.

For every table with Position and LineageID columns, prints: rows, distinct
(Position, LineageID) pairs, and pairs seen in >= 2 distinct Slice values.
Usage: python -I experiments/dryad_pairs.py [DATA_DIR]
"""
import csv, os, sys
from collections import defaultdict

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "dryad_s2t5t")
grand = grand2 = 0
for d, _, fs in os.walk(root):
    for f in sorted(fs):
        if not f.lower().endswith((".csv", ".tsv", ".txt")):
            continue
        p = os.path.join(d, f)
        with open(p, newline="", encoding="utf-8", errors="replace") as fh:
            sample = fh.read(65536); fh.seek(0)
            delim = "\t" if sample.count("\t") > sample.count(",") else ","
            r = csv.reader(fh, delimiter=delim)
            try:
                head = next(r)
            except StopIteration:
                continue
            if "Position" not in head or "LineageID" not in head:
                continue
            ip, il = head.index("Position"), head.index("LineageID")
            isl = head.index("Slice") if "Slice" in head else None
            slices, n = defaultdict(set), 0
            for row in r:
                if len(row) <= max(ip, il):
                    continue
                n += 1
                slices[(row[ip], row[il])].add(row[isl] if isl is not None and len(row) > isl else "")
        multi = sum(1 for s in slices.values() if len(s) >= 2)
        grand += len(slices); grand2 += multi
        print(f"{os.path.relpath(p, root)}: rows {n} pairs {len(slices)} pairs_multi_slice {multi}")
print(f"TOTAL pairs {grand} pairs_multi_slice {grand2}")
