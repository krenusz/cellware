"""QS6-C1 R1: train-only list of start clones with >= 5 start cells (from the local R0 clone map)."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partitions  # noqa: E402

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(root, "data", "ext_qs6c1", "r0_clone_map.tsv"), sep="\t", dtype={"barcode": str})
tr = partitions.train_only("qs6c1_clone", df, "barcode")
ids = sorted(tr.loc[tr["start_cells"] >= 5, "barcode"])
assert len(ids) == 139, len(ids)
out = os.path.join(root, "experiments", "results_qs6c1", "r1_train_ge5_ids.txt")
with open(out, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(ids) + "\n")
print(len(ids))
