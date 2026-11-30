"""QS6-C1 seal (Bence: "Yes, seal", 2026-11-30): balanced split by start clone (H24).

Input data/ext_qs6c1/r0_clone_map.tsv (barcode, start_cells, majority_sample), sha256 checked. Unit = barcode ID,
size = start cell count, strata = majority sample. Prints counts only, never barcode IDs.

    python experiments/qs6c1_seal.py     # writes partition_maps/partition_qs6c1_clone.tsv + results_qs6c1/c1_seal.json
"""

import csv
import hashlib
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
INP = os.path.join(HERE, "..", "data", "ext_qs6c1", "r0_clone_map.tsv")
INP_SHA256 = "7ff34eb9c35b2e275f20dfbd685635810c7c3b8f0e7a1e530f9ebee27e29bee4"
SALT = "qs6c1"
MAP = os.path.join(HERE, "partition_maps", "partition_qs6c1_clone.tsv")
OUT = os.path.join(HERE, "results_qs6c1", "c1_seal.json")
PARTS = ("train", "A", "B", "C")


def sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def seal():
    sys.path.insert(0, HERE)
    import partitions  # noqa: PLC0415

    in_sha = sha(INP)
    assert in_sha == INP_SHA256, "input sha256 mismatch"
    sizes, strata = {}, {}
    with open(INP, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            sizes[r["barcode"]] = int(r["start_cells"])
            strata[r["barcode"]] = r["majority_sample"]
    assert len(sizes) == 3961, len(sizes)
    mp = partitions.balanced_split(sizes, SALT, strata)
    os.makedirs(os.path.dirname(MAP), exist_ok=True)
    with open(MAP, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"# QS6-C1 2026-11-30: start clones, balanced_split salt {SALT}, strata majority sample, "
                 "size start cell count\n")
        for u in sorted(mp):
            fh.write(f"{u}\t{mp[u]}\n")
    big = [u for u in mp if sizes[u] >= 5]
    res = {
        "salt": SALT,
        "map_sha256": sha(MAP),
        "input_sha256": in_sha,
        "clones_per_partition": {p: sum(v == p for v in mp.values()) for p in PARTS},
        "clones_ge5_per_partition": {p: sum(mp[u] == p for u in big) for p in PARTS},
        "clones_ge5_per_partition_by_sample": {
            p: dict(sorted(Counter(strata[u] for u in big if mp[u] == p).items())) for p in PARTS},
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    return res


if __name__ == "__main__":
    print(json.dumps(seal(), indent=1))
