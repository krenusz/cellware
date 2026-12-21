"""LEAD-1216-M5D: full raw-count integrity check of the GSE226451 reference matrix.

Pre-registration: EXPERIMENT_LOG.md, section LEAD-1216-M5D. Streaming; memory is per-cell arrays plus one chunk.
Integrity only: no per-type summary, no marker, no score. Gene names are never printed or written.

    uv run python -I -X utf8 experiments/lead1216_ref_check.py selftest
    uv run python -I -X utf8 experiments/lead1216_ref_check.py slice
    uv run python -I -X utf8 experiments/lead1216_ref_check.py run
"""

import gzip
import hashlib
import json
import re
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/lead1216_ref_meta/gse226451"
MTX = DATA / "GSE226451_Mac_dev_counts.mtx.gz"
GENES = DATA / "GSE226451_Mac_dev_row_genes.tsv.gz"
META = DATA / "GSE226451_Mac_dev_column_cell_meta.tsv.gz"
OUT = ROOT / "experiments/results_lead1216/ref_counts_check_2026-12-20.json"
SIZES = {MTX.name: 2_886_971_289, GENES.name: 119_066}
META_SHA = "918901dfa46e88e67db6cebb785e95e6e8764b5b6e0989ead394ef2e1965b838"
N_CELLS = 761_529
N_KEPT = 614_972
EXCLUDED_REGIONS = ("Ganglionic eminence", "GE", "MGE", "LGE", "CGE")
CHUNK = 5_000_000
READ_ERRORS = (EOFError, OSError, zlib.error, ValueError, pd.errors.ParserError)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def kind(value):
    if not value.strip():
        return "blank"
    if re.fullmatch(r"ENS[A-Z]*G\d{6,}(\.\d+)?", value):
        return "ensembl"
    if re.fullmatch(r"\d+", value):
        return "integer"
    return "other_text"


def gene_format(path):
    """Shape of the gene file, without any of its values."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        rows = [line.rstrip("\r\n").split("\t") for line in f]
    widths = sorted({len(r) for r in rows})
    columns = []
    for i in range(max(widths)):
        values = [r[i] if i < len(r) else "" for r in rows]
        kinds = [kind(v) for v in values]
        filled = [v for v, k in zip(values, kinds) if k != "blank"]
        columns.append({
            "kind_share": {k: round(kinds.count(k) / len(kinds), 6) for k in sorted(set(kinds))},
            "kind_count": {k: kinds.count(k) for k in sorted(set(kinds))},
            "blanks": kinds.count("blank"),
            "duplicate_rows_beyond_first": len(filled) - len(set(filled)),
            "distinct_values": len(set(filled)),
        })
    return {"rows": len(rows), "column_counts_seen": widths, "columns": columns}


def read_header(f):
    first = f.readline().decode("ascii").strip()
    if not first.startswith("%%MatrixMarket matrix coordinate"):
        raise ValueError("not a coordinate MatrixMarket file")
    line = f.readline()
    while line.startswith(b"%"):
        line = f.readline()
    n_rows, n_cols, nnz = (int(x) for x in line.split())
    return first, n_rows, n_cols, nnz


def scan(path, n_meta_cells, chunk=CHUNK, max_chunks=None):
    """One pass over the matrix. Returns counts, per-cell sums and non-zero counts, and any read error."""
    total = np.zeros(n_meta_cells, dtype=np.float64)
    nonzero = np.zeros(n_meta_cells, dtype=np.int64)
    out = {"entries_read": 0, "bad_values": 0, "out_of_range_indices": 0, "explicit_zeros": 0,
           "order_breaks": 0, "max_value": 0.0, "read_error": None}
    last = -1
    raw = open(path, "rb")
    try:
        with gzip.GzipFile(fileobj=raw, mode="rb") as f:
            out["banner"], n_rows, n_cols, nnz = read_header(f)
            out.update(rows=n_rows, cols=n_cols, declared_entries=nnz)
            reader = pd.read_csv(f, sep=r"\s+", header=None, names=["r", "c", "v"], chunksize=chunk,
                                 dtype={"r": np.int64, "c": np.int64, "v": np.float64})
            for i, part in enumerate(reader):
                r, c, v = part.r.to_numpy(), part.c.to_numpy(), part.v.to_numpy()
                out["entries_read"] += len(v)
                good = np.isfinite(v) & (v >= 0) & (v == np.floor(v))
                out["bad_values"] += int((~good).sum())
                inside = (r >= 1) & (r <= n_rows) & (c >= 1) & (c <= min(n_cols, n_meta_cells))
                out["out_of_range_indices"] += int((~inside).sum())
                out["explicit_zeros"] += int((v == 0).sum())
                if good.any():
                    out["max_value"] = max(out["max_value"], float(v[good].max()))
                # column-major, strictly increasing rows: any break could hide a repeated entry
                key = c * (n_rows + 1) + r
                out["order_breaks"] += int((np.diff(key, prepend=last) <= 0).sum())
                last = key[-1]
                cc = c[inside] - 1
                total += np.bincount(cc, weights=np.nan_to_num(v[inside]), minlength=n_meta_cells)
                nonzero += np.bincount(cc[v[inside] != 0], minlength=n_meta_cells)
                if max_chunks and i + 1 >= max_chunks:
                    out["compressed_bytes_consumed"] = raw.tell()
                    break
    except READ_ERRORS as e:
        out["read_error"] = type(e).__name__
    finally:
        raw.close()
    return out, total, nonzero


def check(mtx, genes, meta, kept_mask, n_count, n_feature, chunk=CHUNK):
    fmt = gene_format(genes)
    res, total, nonzero = scan(mtx, len(n_count), chunk=chunk)
    cells = {}
    for name, mask in (("kept", kept_mask), ("dropped", ~kept_mask)):
        cells[name] = {
            "cells": int(mask.sum()),
            "sum_mismatch": int((total[mask] != n_count[mask]).sum()),
            "nonzero_mismatch": int((nonzero[mask] != n_feature[mask]).sum()),
        }
    checks = {
        "gzip_and_parse_to_end": res["read_error"] is None,
        "rows_equal_gene_entries": res.get("rows") == fmt["rows"],
        "cols_equal_metadata_cells": res.get("cols") == len(n_count),
        "entries_read_equal_declared": res["entries_read"] == res.get("declared_entries"),
        "all_values_non_negative_integers": res["read_error"] is None and res["bad_values"] == 0,
        "indices_in_range": res["out_of_range_indices"] == 0,
        "kept_cells_sum_and_nonzero_match": cells["kept"]["sum_mismatch"] == 0 and cells["kept"]["nonzero_mismatch"] == 0,
        "dropped_cells_sum_and_nonzero_match": cells["dropped"]["sum_mismatch"] == 0 and cells["dropped"]["nonzero_mismatch"] == 0,
    }
    return {"checks": checks, "all_pass": all(checks.values()), "matrix": res, "per_cell": cells, "gene_file": fmt}


def load_meta():
    if sha256_file(META) != META_SHA:
        raise SystemExit("metadata hash differs from the recorded one")
    df = pd.read_csv(META, sep="\t", usecols=["nCount_RNA", "nFeature_RNA", "refined_region"])
    kept = ~df.refined_region.isin(EXCLUDED_REGIONS).to_numpy()
    if len(df) != N_CELLS or int(kept.sum()) != N_KEPT:
        raise SystemExit("cell or kept-cell count differs from the pre-registration")
    return kept, df.nCount_RNA.to_numpy(dtype=np.float64), df.nFeature_RNA.to_numpy(dtype=np.int64)


def run():
    inputs = {}
    for path in (MTX, GENES):
        inputs[path.name] = {"bytes": path.stat().st_size, "expected_bytes": SIZES[path.name], "sha256": sha256_file(path)}
    kept, n_count, n_feature = load_meta()
    inputs[META.name] = {"sha256": META_SHA}
    result = {"step": "LEAD-1216-M5D: raw-count integrity check", "inputs": inputs}
    result.update(check(MTX, GENES, META, kept, n_count, n_feature))
    result["checks"]["byte_sizes"] = all(inputs[n]["bytes"] == s for n, s in SIZES.items())
    result["all_pass"] = all(result["checks"].values())
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=1))


def time_slice():
    start = time.time()
    res, _, _ = scan(MTX, N_CELLS, max_chunks=4)
    seconds = time.time() - start
    share = res["compressed_bytes_consumed"] / MTX.stat().st_size
    print(json.dumps({"entries": res["entries_read"], "declared_entries": res["declared_entries"], "seconds": round(seconds, 1),
                      "read_error": res["read_error"], "estimated_full_pass_minutes": round(seconds / share / 60, 1)}))


def selftest():
    # 3 genes x 4 cells, column-major
    entries = [(1, 1, 5), (3, 1, 2), (2, 2, 1), (1, 3, 4), (2, 3, 4), (3, 4, 9)]
    n_count = np.array([7, 1, 8, 9], dtype=np.float64)
    n_feature = np.array([2, 1, 2, 1])
    kept = np.array([True, True, True, False])
    banner = "%%MatrixMarket matrix coordinate integer general\n%\n"

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        genes = tmp / "g.tsv.gz"
        with gzip.open(genes, "wt", newline="") as f:
            f.write("ENSG000001\tAaa\nENSG000002\tAaa\nENSG000003\t\n")

        def mtx(rows, declared=None, name="m.mtx.gz"):
            path = tmp / name
            body = "".join(f"{r} {c} {v}\n" for r, c, v in rows)
            with gzip.open(path, "wt", newline="") as f:
                f.write(f"{banner}3 4 {declared or len(rows)}\n{body}")
            return path

        def go(path):
            return check(path, genes, None, kept, n_count, n_feature, chunk=2)

        good = go(mtx(entries))
        assert good["all_pass"], good["checks"]
        assert good["matrix"]["order_breaks"] == 0 and good["matrix"]["max_value"] == 9
        g = good["gene_file"]
        assert g["rows"] == 3 and g["columns"][0]["kind_count"] == {"ensembl": 3}
        assert g["columns"][1]["blanks"] == 1 and g["columns"][1]["duplicate_rows_beyond_first"] == 1

        frac = [(r, c, 5.5 if (r, c) == (1, 1) else v) for r, c, v in entries]
        assert not go(mtx(frac))["checks"]["all_values_non_negative_integers"]
        neg = [(r, c, -5 if (r, c) == (1, 1) else v) for r, c, v in entries]
        assert not go(mtx(neg))["checks"]["all_values_non_negative_integers"]

        swapped = sorted(((r, {1: 2, 2: 1}.get(c, c), v) for r, c, v in entries), key=lambda e: (e[1], e[0]))
        res = go(mtx(swapped))
        assert not res["checks"]["kept_cells_sum_and_nonzero_match"] and res["checks"]["dropped_cells_sum_and_nonzero_match"]
        assert res["per_cell"]["kept"] == {"cells": 3, "sum_mismatch": 2, "nonzero_mismatch": 2}

        assert not go(mtx(entries, declared=7))["checks"]["entries_read_equal_declared"]
        assert not go(mtx([(4, 1, 5)] + entries[1:]))["checks"]["indices_in_range"]

        whole = mtx(entries).read_bytes()
        cut = tmp / "cut.mtx.gz"
        cut.write_bytes(whole[:-6])
        res = go(cut)
        assert not res["all_pass"] and not res["checks"]["gzip_and_parse_to_end"]
    print("selftest PASS")


if __name__ == "__main__":
    {"run": run, "slice": time_slice, "selftest": selftest}[sys.argv[1]]()
