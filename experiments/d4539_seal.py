"""4539d seal (Bence: "Seal, then Astra", 2026-12-14): balanced split by tracked field (H24).

Input data/dryad_4539d/fields.tsv (field_id, run, condition, start_cells), sha256 checked. Unit = field_id,
size = start cell count, strata = run. Prints counts only.

    python experiments/d4539_seal.py     # writes partition_maps/partition_d4539_field.tsv + results_4539d/seal.json
"""

import csv
import hashlib
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
INP = os.path.join(HERE, "..", "data", "dryad_4539d", "fields.tsv")
INP_SHA256 = "25c30bd5694968652d141444b8b33d5170a7ae2d51a4d70bb4ff9f921e1515c8"
SALT = "d4539"
MAP = os.path.join(HERE, "partition_maps", "partition_d4539_field.tsv")
OUT = os.path.join(HERE, "results_4539d", "seal.json")
PARTS = ("train", "A", "B", "C")


def sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def seal():
    sys.path.insert(0, HERE)
    import partitions  # noqa: PLC0415

    in_sha = sha(INP)
    assert in_sha == INP_SHA256, "input sha256 mismatch"
    sizes, strata, cond = {}, {}, {}
    with open(INP, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            sizes[r["field_id"]] = int(r["start_cells"])
            strata[r["field_id"]] = r["run"]
            cond[r["field_id"]] = r["condition"]
    assert len(sizes) == 1107, len(sizes)
    mp = partitions.balanced_split(sizes, SALT, strata)
    os.makedirs(os.path.dirname(MAP), exist_ok=True)
    with open(MAP, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"# 4539d 2026-12-14: tracked fields, balanced_split salt {SALT}, strata run, "
                 "size start cell count\n")
        for u in sorted(mp):
            fh.write(f"{u}\t{mp[u]}\n")
    res = {
        "salt": SALT,
        "map_sha256": sha(MAP),
        "input_sha256": in_sha,
        "fields_per_partition": {p: sum(v == p for v in mp.values()) for p in PARTS},
        "fields_per_partition_by_condition": {
            p: dict(sorted(Counter(cond[u] for u in mp if mp[u] == p).items())) for p in PARTS},
        "start_cells_per_partition": {p: sum(sizes[u] for u in mp if mp[u] == p) for p in PARTS},
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    return res


if __name__ == "__main__":
    print(json.dumps(seal(), indent=1))
