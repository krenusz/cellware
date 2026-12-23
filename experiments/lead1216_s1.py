"""LEAD-1216-S1, stage S1a: provenance of obs 'predictions' (code side + deposited file side), train rows only.

Pre-registered in PREREG_LEAD1216.md (R1: sealed readers). Hold-out rules: the partition map cortical_clone (unit = clones.h5ad obs index).
Every obs column except ids and covariates (OPEN_COLS) is decoded for train rows only (TrainMask, read_col_rows); A/B/C rows stay
encoded. Eligible-clone counts for A, B and C come only from the oracle (oracle_counts below, via test_oracle count).
Reads only HTTP range blocks of the GEO obs tables (no matrices), saves nothing but the results JSON.

  python -I experiments/lead1216_s1.py s1a [--recon] [--selftest]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import tokenize
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_lead1216")
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE284nnn/GSE284197/suppl/"
MERGED = GEO + "GSE284197_merged.h5ad"
CLONES = GEO + "GSE284197_clones.h5ad"
UA = {"User-Agent": "cellware-struct/1.0"}
DATASET = "cortical_clone"
REPO = "Pollen-lab/perturbTF"
SHA = "618fa1d2f2bcca7af7465b68d7b8a387692dca16"
TREE_URL = f"https://api.github.com/repos/{REPO}/git/trees/{SHA}?recursive=1"
RAW = f"https://raw.githubusercontent.com/{REPO}/{SHA}/"
SRC_EXT = (".py", ".ipynb", ".r", ".rmd", ".sh")
REFMAPS = ("preprocessing/refmap1_SCVI_initial.py", "preprocessing/refmap2_SCVI_targeted.py")
MIN_CELLS = 3
A_MIN = 501

# covariate columns (set after the recon of obs names)
COL_CLONE, COL_PRED, COL_SUP = "unique_clone", "predictions", "supervised_name"
COL_BATCH_M = None   # donor batch column in merged obs (None until recon)
COL_STAGE_M = None
COL_BATCH_C = "batch"      # donor batch, 13 levels, clones.h5ad obs (the seal strata use it)
COL_STAGE_C = "stage"      # developmental stage of the donor, 9 levels, clones.h5ad obs


def fetch(url, rng=None, tries=6):
    hdr = dict(UA)
    if rng:
        hdr["Range"] = f"bytes={rng[0]}-{rng[1]}"
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (401, 402, 403, 404):
                raise
            print(f"retry {i + 1} {url}: {e}", flush=True)
            time.sleep(5 * (i + 1))
        except Exception as e:  # noqa: BLE001
            print(f"retry {i + 1} {url}: {e}", flush=True)
            time.sleep(5 * (i + 1))
    raise RuntimeError(url)


def fetch_gh(url, tries=3):
    """GitHub fetch through curl (certificate-verifying; the python ssl store lacks this issuer chain). No verification is disabled."""
    import subprocess  # noqa: PLC0415

    for i in range(tries):
        r = subprocess.run(["curl", "-sS", "-f", "-L", "-A", UA["User-Agent"], "--max-time", "180", url], capture_output=True)
        if r.returncode == 0:
            return r.stdout
        print(f"retry {i + 1} {url}: curl {r.returncode} {r.stderr[:120]!r}", flush=True)
        time.sleep(3)
    raise RuntimeError(url)


class HttpFile(io.RawIOBase):
    """Read-only file object over HTTP range requests with a block cache (for h5py)."""

    def __init__(self, url, block=1 << 20):
        self.url, self.block, self.pos, self.cache, self.fetched = url, block, 0, {}, 0
        req = urllib.request.Request(url, headers=UA, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _blk(self, i):
        if i not in self.cache:
            a = i * self.block
            self.cache[i] = fetch(self.url, (a, min(a + self.block, self.size) - 1))
            self.fetched += len(self.cache[i])
        return self.cache[i]

    def readinto(self, b):
        n, out = len(b), bytearray()
        while len(out) < n and self.pos < self.size:
            i, o = divmod(self.pos, self.block)
            chunk = self._blk(i)[o: o + n - len(out)]
            out += chunk
            self.pos += len(chunk)
        b[: len(out)] = out
        return len(out)


# ----------------------------------------------------------------------------- h5ad obs readers
def _dec(a):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in a]


def obs_meta(h):
    """Column kinds without reading data: name -> dict(kind, dtype, n_levels)."""
    import h5py  # noqa: PLC0415

    obs = h["obs"]
    idx = obs.attrs.get("_index", "_index")
    meta = {}
    for k in obs.keys():
        if k == idx:
            continue
        node = obs[k]
        if isinstance(node, h5py.Group) and "categories" in node:
            meta[k] = {"kind": "categorical", "codes_dtype": str(node["codes"].dtype),
                       "n_levels": int(node["categories"].shape[0]),
                       "categories_dtype": str(node["categories"].dtype)}
        elif isinstance(node, h5py.Group):
            meta[k] = {"kind": "group:" + ",".join(sorted(node.keys())), "dtype": str(node["values"].dtype) if "values" in node else None}
        else:
            meta[k] = {"kind": "array", "dtype": str(node.dtype)}
    return meta, idx


OPEN_COLS = frozenset({"batch", "batch_name", "stage", "individual", "timepoint", "sex"})   # design covariates: whole column allowed
IDENT_COLS = frozenset({COL_CLONE, "species"})   # clone id and species: train rows only (read_col_rows); whole column only in oracle_counts
REFUSED_PARTS = ("A", "B", "C", "ABC", "AB", "all", "ALL", "sealed")


class TrainMask:
    """Row mask that keeps only cells whose clone is in the train partition. The only mask read_col_rows accepts."""

    def __init__(self, clone_ids, part_of, part="train"):
        if part != "train":
            raise ValueError(f"TrainMask: partition {part!r} refused (train only; A/B/C and all-cells reads go through the oracle)")
        parts = np.array([part_of.get(u) if hasattr(part_of, "get") else part_of(u) for u in clone_ids], dtype=object)  # None: not in index
        self.mask = parts == "train"
        self.n_rows = int(len(parts))
        assert not np.any(self.mask & (parts != "train")), "train mask leaks"


def _decode_node(node, sel=None):
    """Decode an obs column node; with sel (bool mask) only the selected rows are mapped to names."""
    import h5py  # noqa: PLC0415

    if isinstance(node, h5py.Group) and "categories" in node:
        codes = node["codes"][:]
        codes = codes if sel is None else codes[sel]
        cats = np.array(_dec(node["categories"][:]), dtype=object)
        out = np.where(codes >= 0, cats[np.clip(codes, 0, None)], None) if len(cats) else np.full(len(codes), None, dtype=object)
        return pd.Series(out, dtype=object)
    if isinstance(node, h5py.Group):  # nullable array
        v, m = node["values"][:], node["mask"][:]
        if sel is not None:
            v, m = v[sel], m[sel]
        return pd.Series(np.where(m, None, v), dtype=object)
    a = node[:]
    a = a if sel is None else a[sel]
    if a.dtype.kind in "SO":
        a = np.array(_dec(a), dtype=object)
    return pd.Series(a)


def _raw_col(h, k):
    """Whole column, no restriction. Private: only oracle_counts and the train-mask builders call it."""
    return _decode_node(h["obs"][k])


def read_col(h, k):
    """Whole obs column k, for design covariates only (OPEN_COLS). Clone id, species, labels, guide, barcode, sgRNA are refused
    here: read them with read_col_rows(h, k, TrainMask), which decodes train rows only."""
    if k not in OPEN_COLS:
        raise PermissionError(f"obs column {k!r}: whole-column decode refused; use read_col_rows with a TrainMask (sealed rows stay encoded)")
    return _decode_node(h["obs"][k])


def read_col_rows(h, k, tm):
    """Decode column k for train rows only; the returned Series has one entry per train row, in file order."""
    if not isinstance(tm, TrainMask):
        raise PermissionError("read_col_rows needs a TrainMask built from clone ids and the partition map")
    return _decode_node(h["obs"][k], tm.mask)


def _raw_index(h):
    """Whole obs index, no restriction. Private: only oracle_counts calls it."""
    idx = h["obs"].attrs.get("_index", "_index")
    return pd.Index(_dec(h["obs"][idx][:]))


def read_index(h, tm=None, part="train"):
    """Cell (or clone) ids of train rows only. A TrainMask is required; any other partition is a ValueError."""
    if part != "train":
        raise ValueError(f"read_index: partition {part!r} refused (train only)")
    if not isinstance(tm, TrainMask):
        raise PermissionError("read_index needs a TrainMask: whole-index reads of sealed cells are refused")
    return _raw_index(h)[tm.mask]


def build_train_mask(h, part_of, part="train", donor_rewrite=False):
    """TrainMask for the merged obs. The clone-id column is decoded in memory to decide membership and is never returned.
    donor_rewrite=True (opt-in, Amendment 4 stage 1 join): every key goes through rewrite_key before the partition lookup,
    so macaque train cells are kept; a key that does not parse raises ValueError. Default: the registered join, unchanged."""
    if part != "train":
        raise ValueError(f"build_train_mask: partition {part!r} refused (train only)")
    keys = _raw_col(h, COL_CLONE).values
    if donor_rewrite:
        keys = [rewrite_key(k) for k in keys]
    return TrainMask(keys, part_of)


def build_unit_train_mask(h, part_of, part="train"):
    """TrainMask over the clones table rows (one row per unit); the unit index is used in memory only."""
    if part != "train":
        raise ValueError(f"build_unit_train_mask: partition {part!r} refused (train only)")
    return TrainMask(_raw_index(h).values, part_of)


def train_barcode_sets(cell_ids, libs, species, tm, part="train"):
    """{lib: {species: set(16-mer)}} from TRAIN cells only. The arrays are whole-file columns; rows outside the mask are dropped
    before any barcode is parsed. Any partition other than train, or a missing TrainMask, is refused."""
    if part != "train":
        raise ValueError(f"train_barcode_sets: partition {part!r} refused (train only)")
    if not isinstance(tm, TrainMask):
        raise PermissionError("train_barcode_sets needs a TrainMask")
    if not (len(cell_ids) == len(libs) == len(species) == tm.n_rows):
        raise ValueError("train_barcode_sets: arrays must be whole-file columns aligned to the mask")
    out = {}
    for i in np.flatnonzero(tm.mask):
        out.setdefault(str(libs[i]), {}).setdefault(str(species[i]), set()).add(str(cell_ids[i]).split("-")[0])
    return out


def match_barcodes(r1_barcodes, sets, part="train"):
    """Counts of read barcodes in the train sets: {lib-independent species: n, 'no_train_cell': n}. Train sets only."""
    if part != "train":
        raise ValueError(f"match_barcodes: partition {part!r} refused (train only)")
    if not isinstance(sets, dict) or any(not isinstance(v, set) for v in sets.values()):
        raise ValueError("match_barcodes: sets must be {species: set} built by train_barcode_sets")
    out = {sp: 0 for sp in sets}
    out["no_train_cell"] = 0
    for b in r1_barcodes:
        for sp, st in sets.items():
            if b in st:
                out[sp] += 1
                break
        else:
            out["no_train_cell"] += 1
    return out


def key_names(h):
    out = {}
    for g in ("obsm", "uns", "layers", "var", "varm", "obsp", "varp"):
        if g in h:
            out[g] = sorted(h[g].keys())
    out["top_level"] = sorted(h.keys())
    return out


# ----------------------------------------------------------------------------- train-only core
def train_cells(cells, part_of):
    """Label-value work is allowed only on this subset."""
    return cells[cells["clone"].map(lambda u: part_of.get(u) == "train")]


def selftest():
    import h5py  # noqa: PLC0415

    part = {"c1": "train", "c2": "train", "c3": "A", "c4": "B", "c5": "C"}
    ids = ["c1", "c1", "c2", "c3", "c4", "c5", "zz"]
    tm = TrainMask(ids, part)
    assert list(tm.mask) == [True, True, True, False, False, False, False]    # clone outside the index is not train
    rows = pd.DataFrame({"clone": ids, "pred": list("xxyxxyx")})
    assert set(train_cells(rows, part)["clone"]) == {"c1", "c2"}, "partition restriction leaks"
    buf = io.BytesIO()
    with h5py.File(buf, "w") as h:          # same names, different code order: comparison must use decoded names
        for col, cats, codes in (("p", [b"x", b"y"], [0, 1, -1, 0, 1, 0, 1]), ("s", [b"y", b"x"], [1, 0, 0, 1, 0, 1, 0])):
            g = h.create_group("obs/" + col)
            g["categories"], g["codes"] = np.array(cats), np.array(codes, dtype="int8")
        g = h.create_group("obs/" + COL_CLONE)
        g["categories"], g["codes"] = np.array([b"c1", b"c2"]), np.array([0, 0, 1, 0, 0, 0, 1], dtype="int8")
        a, b = read_col_rows(h, "p", tm), read_col_rows(h, "s", tm)
        assert len(a) == 3 and list(a == b) == [True, True, False], "match must compare decoded names, train rows only"
        for bad in (lambda: read_col(h, "p"), lambda: read_col_rows(h, "p", tm.mask), lambda: read_col_rows(h, "p", None)):
            try:
                bad()
            except PermissionError:
                continue
            raise AssertionError("sealed rows decoded outside the oracle")
        try:
            read_col(h, COL_CLONE)
        except PermissionError:
            pass
        else:
            raise AssertionError("clone ids read whole")
    src = "a = 1\n'''\nb = 2\n'''\nc = 3\n'''\nd\n'''\ne = 5\n"
    assert string_lines(src) == {2, 3, 4, 6, 7, 8}, string_lines(src)
    red = redact({"t": "x = 'IN_ABC1/DEF3' save='q-GHI2' SCVI HM2D GW16#1 abc9"}, ["abc9"])["t"]
    assert not re.search(r"ABC1|DEF3|GHI2|abc9", red) and "SCVI" in red and "GW16" in red, red
    saved = os.path.join(OUT, "s1a_provenance.json")
    if os.path.exists(saved):
        with open(saved, encoding="utf-8") as fh:
            d = json.load(fh)
        assert redact(d) == d, "saved JSON holds an unredacted symbol"
        print("saved JSON clean")
    print("selftest ok")


# ----------------------------------------------------------------------------- saved-text redaction
ALLOW = {"SCVI", "SCANVI", "HVG", "UMAP", "STICR", "HM2D", "HM2ND", "HM2NDD7", "HMD7", "HM3RDD7", "HD0", "HD7", "PCD", "GEO", "SHA",
         "NKS", "PCA", "CSV", "PDF", "DEG", "ATAC", "RNA", "DNA", "QC", "UMI", "NOT", "AND", "FALSE", "TRUE", "NULL", "NONE", "LEAD",
         "STOP", "SEQ", "DESEQ2", "SEACELL", "CD"}
CAPS_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z][A-Z0-9]{2,}(?![a-z0-9])")


def redact(obj, names=()):
    """Replace gene / cell-type style symbols in every saved string: listed names, then any all-capitals token not in ALLOW."""
    if isinstance(obj, dict):
        return {redact(k, names): redact(v, names) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact(v, names) for v in obj]
    if not isinstance(obj, str) or obj.startswith("http") or re.fullmatch(r"[0-9a-f]{40}", obj):
        return obj
    for n in names:
        obj = re.sub(r"(?<![A-Za-z0-9])" + re.escape(n) + r"(?![A-Za-z0-9])", "[name]", obj, flags=re.I)
    return CAPS_RE.sub(lambda m: m.group(0) if m.group(0) in ALLOW or re.fullmatch(r"GW\d*|PCD\d+|[ABE]\d*", m.group(0)) else "[name]", obj)


def name_tokens(labels):
    """Symbol-like tokens from level names of the guide-target and type columns (names only, no per-cell values)."""
    toks = {t for x in labels for t in re.split(r"[^A-Za-z0-9]+", str(x)) if len(t) >= 3}
    return sorted(t for t in toks if t.upper() not in ALLOW and re.search(r"[A-Z].*[A-Z0-9]", t) and t.lower() not in ("non", "targeting"))


# ----------------------------------------------------------------------------- Task A: code provenance
CLONE_RE = re.compile(r"unique_clone|clone_barcode|clone|clonal|barcode|STICR|scLiTr|lineage", re.I)
SETUP_RE = re.compile(r"setup_anndata|prepare_query_anndata|load_query_data|from_scvi_model|SCVI\(|SCANVI\(|labels_key|batch_key|"
                      r"categorical_covariate|continuous_covariate|unlabeled_category|layer=")
LOAD_RE = re.compile(r"read_h5ad|sc\.read|read_csv|read_table|read_excel|read_loom|read_10x|pd\.read|\.merge\(|\.join\(|concat|concatenate")
WRITE_RE = re.compile(r"write_h5ad|\.write\(|\.write_|to_csv|to_pickle|saveRDS|write\.csv|write_csv|\.save\(")
ASSIGN_PRED_RE = re.compile(r"""\[\s*['"]predictions['"]\s*\]\s*=(?!=)|(?<![\w'"])predictions\s*=(?!=)""")
OBS_ASSIGN_RE = re.compile(r"""obs\[[^\]]+\]\s*=(?!=)|obs\.loc\[|\.obs\.assign|obs\.insert|\.obs\s*=(?!=)""")


def string_lines(src):
    """1-based numbers of lines inside a multi-line string literal. tokenize; parity fallback (notebook magics)."""
    try:
        out = set()
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.STRING and tok.end[0] > tok.start[0]:
                out.update(range(tok.start[0], tok.end[0] + 1))
        return out
    except (tokenize.TokenError, SyntaxError, IndentationError):
        out, open_ = set(), False
        for li, line in enumerate(src.splitlines(), 1):
            odd = (line.count("'''") + line.count('"""')) % 2 == 1
            if open_ or odd:
                out.add(li)
            open_ = open_ != odd
        return out


def iter_lines(path, text):
    """Yield (loc, text, ctype, in_str) per source line. Notebooks: loc 'cell N line M' (cells count from 1, all cells)."""
    if path.lower().endswith(".ipynb"):
        for ci, cell in enumerate(json.loads(text).get("cells", []), 1):
            src = cell.get("source", "")
            src = "".join(src) if isinstance(src, list) else src
            code = cell.get("cell_type") == "code"
            ins = string_lines(src) if code else set()
            for li, line in enumerate(src.splitlines(), 1):
                yield f"cell {ci} line {li}", line, cell.get("cell_type"), li in ins
    else:
        ins = string_lines(text) if path.lower().endswith(".py") else set()
        for li, line in enumerate(text.split("\n"), 1):
            yield f"line {li}", line.rstrip("\r"), "code", li in ins


def call_span(lines, k):
    """Full text of a call that starts on lines[k] and runs until its parentheses balance (max 15 lines)."""
    depth, parts = 0, []
    for _, line, _, _ in lines[k:k + 15]:
        code = line.split("#")[0]
        parts.append(code.strip())
        depth += code.count("(") - code.count(")")
        if depth <= 0:
            break
    return " ".join(x for x in parts if x)


def registered_keys(lines):
    """Keys passed to the reference / query model calls, split into live code and quoted-out (triple-quote) blocks."""
    rx = r"setup_anndata\(|from_scvi_model\(|load_query_data\(|prepare_query_anndata\("
    out = {}
    for label, quoted in (("live_code", False), ("quoted_out_blocks", True)):
        calls = [{"at": loc, "call": call_span(lines, k)} for k, (loc, line, ctype, instr) in enumerate(lines)
                 if ctype == "code" and instr == quoted and not line.strip().startswith("#") and re.search(rx, line)]
        joined = " ".join(c["call"] for c in calls)
        keys = {"calls": calls}
        for key in ("batch_key", "labels_key", "unlabeled_category", "categorical_covariate_keys", "continuous_covariate_keys"):
            v = sorted(set(re.findall(key + r"""\s*=\s*(\[[^\]]*\]|['"][^'"]*['"]|\w+)""", joined)))
            keys[key] = v or "not found"
        out[label] = keys
    out["clone_or_barcode_term_on_any_line"] = [
        {"at": loc, "text": line.strip()[:200]} for loc, line, ctype, instr in lines if CLONE_RE.search(line)] or "not found"
    return out


# Read by eye from the cells named below (2026-12-17); not derived by the regex scan.
MANUAL_NOTES = {
    "deposit_writer": "not found: no call in the fetched files writes a file named merged or the deposit",
    "writer_candidates_unresolved": [
        "preprocessing/qc-annot_scanpy_2D.ipynb cell 51 line 12 writes HM2D-filtered_guides.h5ad (later cells 54-55 set supervised_name and class from leiden-.4; which file state was deposited is not shown)",
        "preprocessing/refmap3_SCVI_IN.ipynb cell 57 lines 1-3 add column predictions_IN (not predictions) from HM2D_IN_query obs predictions to an object read from that group-path file and write it to a scratch path of the same file name",
        "analysis/lineage_scLiTr.ipynb cell 4 line 1 reads HM2D-filtered.h5ad (writer of that file: not found); cell 6 line 2 builds unique_clone; cell 39 line 1 writes HM2D-filtered_guides_scLiTr.h5ad",
    ],
    "clone_level_label_on_cells": "analysis/lineage_scLiTr.ipynb cell 33 lines 15-19 map a clone-clustering column (Clonal cluster) onto per-cell obs; "
                                  "a separate column, not predictions, and not among the deposited merged obs columns",
    "predictions_hit_classes": "model output: the vae_q.predict() lines (refmap1:324, refmap2:311, refmap4:291, refmap_IN-dKD_SCVI:362, refmap3 cell 43, refmap-IN cell 47). "
                               "Copy from another column: DEG-IN cell 6 line 9 (from subtype). Dtype cast: refmap3 cells 49 and 52, refmap-IN cell 52. "
                               "plot_misc3.Rmd:290 replaces missing values in predictions_IN (a different column). The remaining listed lines are plot calls (reads). No rename, merge or whole-obs replacement call on obs found in live lines of the seven fetched files that mention predictions or feed them.",
    "flow_out_of_column": "analysis/refmap_IN-dKD_SCVI.py line 97 sets supervised_name from predictions (object loaded from a query h5ad)",
    "first_link_refmap1": "preprocessing/refmap1_SCVI_initial.py line 368 writes query_HM2Dall.obs.csv; qc-annot cell 47 lines 1-3 add its columns that are absent from obs; "
                          "cell 49 writes query_HM2Dall_guides.h5ad (read again at cells 69 and 77). Cell 47 adds only columns absent from obs; the obs object itself receives clone assignment files earlier (qc-annot cell 13), and no registered key uses them",
    "first_link_refmap2": "preprocessing/refmap2_SCVI_targeted.py: no live write of obs after the predict line 311 (model save at line 304 precedes it; obs.csv and h5ad writes are commented or inside quoted-out blocks); reader of a refmap2 prediction output: not found",
    "reference_models": "registered keys appear only inside quoted-out blocks; live code loads saved models (SCVI.load and SCANVI.load, e.g. refmap1 lines 173, 239, 285; refmap2 lines 160, 226, 272) after setting obs Ident from timepoint_batch_name "
                        "(refmap1 line 188, refmap2 line 175) and labels_scanvi on the reference from type (refmap1 line 231, refmap2 line 218). The saved model registry is not checkable from the repo",
    "deposit_fingerprint": "merged obs lacks predictions_IN, Clonal cluster, leiden-.4 and gene_NKS. individual E to PCD rewrite occurs at refmap2 line 81 and refmap3 cell 46 line 4. stage, species, sex and timepoint are assigned in qc-annot, lineage, refmap1-3 files",
}


def code_provenance():
    tree = json.loads(fetch_gh(TREE_URL))
    blobs = [e for e in tree["tree"] if e["type"] == "blob" and e["path"].lower().endswith(SRC_EXT)]
    files, not_fetched = [], []
    res = {"repo": REPO, "revision": SHA, "tree_truncated": bool(tree.get("truncated")), "n_source_files_in_tree": len(blobs),
           "predictions_all_mentions": [], "predictions_writes": [], "refmap_keys": {}, "refmap_clone_terms": {},
           "h5ad_merged_writers": [], "write_calls_all": [], "registered_keys": {}, "h5ad_reads": [], "label_column_writes": [],
           "lineage_cluster_block": [], "files_with_clone_id_terms": {},
           "clone_to_obs_assign": []}
    texts = {}
    for e in blobs:
        url = RAW + urllib.parse.quote(e["path"])
        try:
            raw = fetch_gh(url)
            texts[e["path"]] = raw.decode("utf-8", "replace")
            files.append({"path": e["path"], "size": e.get("size"), "bytes_fetched": len(raw)})
        except Exception as ex:  # noqa: BLE001
            not_fetched.append({"path": e["path"], "error": repr(ex)[:150]})
    res["files_fetched"] = len(files)
    res["files_not_fetched"] = not_fetched
    for path, text in texts.items():
        try:
            lines = list(iter_lines(path, text))
        except Exception as ex:  # noqa: BLE001
            not_fetched.append({"path": path, "error": "parse " + repr(ex)[:120]})
            continue
        clone_id_n = 0
        if path in REFMAPS:
            res["registered_keys"][path] = registered_keys(lines)
        for loc, line, ctype, instr in lines:
            live = ctype == "code" and not instr and not line.strip().startswith("#")
            if path.endswith("lineage_scLiTr.ipynb") and ".ipynb_checkpoints" not in path and loc.startswith("cell 33 "):
                res["lineage_cluster_block"].append({"at": loc, "text": line.rstrip()[:220]})
            if live and ".ipynb_checkpoints" not in path:
                here = {"file": path, "at": loc, "text": line.strip()[:220]}
                if re.search(r"(read_h5ad|sc\.read)\(", line) and ".h5ad" in line:
                    res["h5ad_reads"].append(here)
                if re.search(r"""\[\s*['"](supervised_name|sgRNA_effective|num_sgRNA|Gene_target|class|unique_clone|perturbation)['"]\s*\]\s*=(?!=)""", line):
                    res["label_column_writes"].append(here)
            s = line.strip()
            commented = s.startswith("#")
            flag = ("commented" if commented else "") + ("in-triple-quote-block" if instr else "")
            rec = {"file": path, "at": loc, "ctype": ctype, "flag": flag, "text": s[:220]}
            if "predictions" in line:
                res["predictions_all_mentions"].append(rec)
                tags = [n for n, rx in (("assign", ASSIGN_PRED_RE), ("write", WRITE_RE), ("load/merge", LOAD_RE)) if rx.search(line)]
                tags += [t for t in ("rename", "copy", "map(", ".loc", "replace") if t in line]
                if tags and ctype == "code":
                    res["predictions_writes"].append({**rec, "tags": tags})
            if re.search(r"unique_clone|clone_barcode", line):
                clone_id_n += 1
            if ctype == "code" and WRITE_RE.search(line) and (re.search(r"\.h5ad|write_h5ad|\.write\(", line)):
                res["write_calls_all"].append(rec)
                if "merged" in line.lower():
                    res["h5ad_merged_writers"].append(rec)
            elif ctype == "code" and "merged" in line.lower() and re.search(r"h5ad", line):
                res["h5ad_merged_writers"].append({**rec, "note": "mentions merged + h5ad, not a write call"})
            if ctype == "code" and CLONE_RE.search(line) and (OBS_ASSIGN_RE.search(line) or re.search(r"\.map\(|transform|\.merge\(|groupby", line)):
                res["clone_to_obs_assign"].append(rec)
            if path in REFMAPS:
                if SETUP_RE.search(line) or LOAD_RE.search(line) or WRITE_RE.search(line) or OBS_ASSIGN_RE.search(line):
                    res["refmap_keys"].setdefault(path, []).append(rec)
                if CLONE_RE.search(line):
                    res["refmap_clone_terms"].setdefault(path, []).append(rec)
        if clone_id_n:
            res["files_with_clone_id_terms"][path] = clone_id_n
    res["refmap_clone_terms_found"] = {p: len(res["refmap_clone_terms"].get(p, [])) for p in REFMAPS}
    res["files"] = files
    res["manual_notes"] = MANUAL_NOTES
    return res


# ----------------------------------------------------------------------------- Tasks B and C
def load_tables():
    """Open both obs tables. Design covariates are read whole; clone ids, species and label columns for train rows only (TrainMask)."""
    import h5py  # noqa: PLC0415
    sys.path.insert(0, HERE)
    import partitions as P  # noqa: PLC0415

    fm, fc = HttpFile(MERGED), HttpFile(CLONES)
    info = {"merged": {"url": MERGED, "size": fm.size}, "clones": {"url": CLONES, "size": fc.size}}
    part_of = lambda u: P.partition_of(DATASET, u)   # noqa: E731
    with h5py.File(io.BufferedReader(fc, buffer_size=1 << 20), "r") as hc:
        cmeta, _ = obs_meta(hc)
        ckeys = key_names(hc)
        utm = build_unit_train_mask(hc, lambda u: _part_or_none(part_of, u))
        cidx = read_index(hc, utm)                                   # train units only
        ccols = {k: read_col_rows(hc, k, utm).reset_index(drop=True) for k in (COL_BATCH_C, COL_STAGE_C) if k in hc["obs"]}
    with h5py.File(io.BufferedReader(fm, buffer_size=1 << 20), "r") as hm:
        mmeta, _ = obs_meta(hm)
        mkeys = key_names(hm)
        tm = build_train_mask(hm, lambda u: _part_or_none(part_of, u))   # label columns below decode these rows only
        mcols = {"clone": read_col_rows(hm, COL_CLONE, tm).reset_index(drop=True)}
        for key, k in (("pred", COL_PRED), ("sup", COL_SUP)):
            mcols[key] = read_col_rows(hm, k, tm).reset_index(drop=True)
        levels = [x for k in ("Gene_target", "predictions", "supervised_name", "class", "sgRNA_effective")
                  if k in hm["obs"] for x in _dec(hm["obs"][k]["categories"][:])]       # level names only, for redaction
        info_names = name_tokens(levels)
        n_cells_total = int(tm.n_rows)
    info["merged"]["bytes_fetched"], info["clones"]["bytes_fetched"] = fm.fetched, fc.fetched
    info["names"] = info_names
    return info, (mmeta, mkeys, pd.DataFrame(mcols), n_cells_total), (cmeta, ckeys, cidx, ccols), part_of


def _part_or_none(part_of, u):
    try:
        return part_of(u)
    except KeyError:
        return None          # id outside the partition map


def recon():
    """Redacted structure printout: column names, kinds, level counts. No level names of label columns, no values."""
    info, (mmeta, mkeys, _, _), (cmeta, ckeys, cidx, _), _ = load_tables()
    out = {"merged_obs": {k: {kk: vv for kk, vv in v.items() if kk in ("kind", "n_levels", "dtype")} for k, v in mmeta.items()},
           "merged_keys": mkeys, "clones_obs": {k: {kk: vv for kk, vv in v.items() if kk in ("kind", "n_levels", "dtype")} for k, v in cmeta.items()},
           "clones_keys": ckeys, "n_clones_index": int(len(cidx)),
           "bytes": {"merged": info["merged"]["bytes_fetched"], "clones": info["clones"]["bytes_fetched"]}}
    print(json.dumps(redact(out, info["names"]), indent=1))


def deposit_provenance(tr, n_cells_total, mmeta, mkeys):
    """Task B, label-value statistics; tr holds train-clone cells only (decoded through a TrainMask)."""
    out = {"obs_columns": mmeta, "keys": mkeys,
           "n_cells_total": int(n_cells_total), "n_cells_in_train_clones": int(len(tr)),
           "n_train_clones_with_cells": int(tr["clone"].nunique())}
    both = tr[tr["pred"].notna() & tr["sup"].notna()]
    out["pred_vs_sup_train_cells"] = {
        "cells_both_nonnull": int(len(both)), "match": int((both["pred"] == both["sup"]).sum()),
        "mismatch": int((both["pred"] != both["sup"]).sum()),
        "fraction_match": float((both["pred"] == both["sup"]).mean()) if len(both) else None,
        "n_levels_pred": int(both["pred"].nunique()), "n_levels_sup": int(both["sup"].nunique()),
        "n_levels_union": int(len(set(both["pred"]) | set(both["sup"]))),
        "n_levels_intersection": int(len(set(both["pred"]) & set(both["sup"]))),
    }
    # clone-level all-identical check, train clones with >=3 non-null predictions
    d = tr[tr["pred"].notna()].copy()
    d = d[d.groupby("clone")["pred"].transform("size") >= MIN_CELLS]
    d["code"] = pd.factorize(d["pred"])[0]
    d = d.sort_values("clone", kind="stable").reset_index(drop=True)
    starts = np.r_[0, np.flatnonzero(d["clone"].values[1:] != d["clone"].values[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(d)])

    def frac_identical(codes):
        return float(np.mean(np.minimum.reduceat(codes, starts) == np.maximum.reduceat(codes, starts)))

    obs_frac = frac_identical(d["code"].values)
    rng = np.random.default_rng(0)
    batch = d["batch"].values
    groups = [np.flatnonzero(batch == b) for b in pd.unique(batch)]
    codes0 = d["code"].values
    perm = np.empty(1000)
    for i in range(1000):
        c = codes0.copy()
        for g in groups:
            c[g] = codes0[rng.permutation(g)]
        perm[i] = frac_identical(c)
    out["clone_level_identical_check_train"] = {
        "eligible_train_clones": int(len(starts)), "cells": int(len(d)),
        "median_clone_size_cells": float(np.median(sizes)),
        "observed_fraction_all_identical": obs_frac,
        "perm_within_donor_batch": {"n_perm": 1000, "seed": 0, "mean": float(perm.mean()),
                                    "ci95_lo": float(np.percentile(perm, 2.5)), "ci95_hi": float(np.percentile(perm, 97.5)),
                                    "n_batches": int(len(groups))},
        "descriptive_only": True,
    }
    return out


def s1a():
    sys.path.insert(0, HERE)
    os.makedirs(OUT, exist_ok=True)
    cp = code_provenance()
    info, (mmeta, mkeys, tr, n_total), (cmeta, ckeys, cidx, ccols), part_of = load_tables()
    ctab = pd.DataFrame({"clone": cidx, "batch_c": ccols[COL_BATCH_C].values})
    batch_of = dict(zip(ctab["clone"], ctab["batch_c"], strict=True))
    tr = tr.assign(batch=tr["clone"].map(batch_of))                  # donor batch via the clone's index row (train cells only)
    dp = deposit_provenance(tr, n_total, mmeta, mkeys)
    res = {"step": "LEAD-1216-S1a (train-only rerun)", "files": [
        {"url": info["merged"]["url"], "size": info["merged"]["size"], "bytes_fetched": info["merged"]["bytes_fetched"]},
        {"url": info["clones"]["url"], "size": info["clones"]["size"], "bytes_fetched": info["clones"]["bytes_fetched"]}],
        "code_provenance": cp, "deposit_provenance": dp, "clones_obs_meta": cmeta, "clones_keys": ckeys,
        "recount": "not computed here: A/B/C eligible counts come only from the oracle (lead1216_oracle.counts)",
        "exposure": ("HTTP range reads of obs ids and covariates (unique_clone, donor batch, stage) and of label columns for train-clone "
                     "rows only (TrainMask); A/B/C rows stay encoded; key names only for obsm/uns/layers/var; no matrices."),
        }
    res = redact(res, info["names"])
    assert redact(res) == res, "unredacted symbol left in output"
    path = os.path.join(OUT, "s1a_provenance_trainonly.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print("wrote", path)


# ----------------------------------------------------------------------------- oracle reader (R1 counts)
# Called only through test_oracle (`count --test lead1216_r1`). Reads obs ids and covariates only: clone key, library, species,
# donor batch, stage. No label column. Returns unit counts and covariate strata; no per-clone or per-cell value.
COL_LIB, COL_SPECIES = "batch_name", "species"
ORACLE_PARTS = {"A": ("A",), "B": ("B",), "AB": ("A", "B")}


def barcode_pattern(cell_id, libs):
    """Shape of a cell id: library names -> <lib>, A/C/G/T runs of >= 10 -> <bcN>, digit runs -> <n>, other letter runs -> <w>."""
    alt = "|".join(re.escape(x) for x in sorted(libs, key=len, reverse=True))

    def f(m):
        if m.group(1):
            return "<lib>"
        if m.group(2):
            return f"<bc{len(m.group(2))}>"
        return "<n>" if m.group(3) else "<w>"
    return re.sub(rf"({alt})|([ACGT]{{10,}})|(\d+)|([A-Za-z]+)", f, str(cell_id))


def eligible_clones(cells, index):
    """cells: DataFrame[clone, lib, species]; index: set of clone ids of the partition map. Eligible = >= MIN_CELLS cells."""
    d = cells[cells["clone"].isin(index)]
    g = d.groupby("clone").agg(n_cells=("lib", "size"), n_species=("species", "nunique"), species=("species", "first")).reset_index()
    g["species"] = g["species"].where(g["n_species"] == 1, "mixed")
    return g[g["n_cells"] >= MIN_CELLS], int(len(d)), int(len(g))


def oracle_counts(part):
    """part in A, B, AB. Eligible-clone counts (train reference and requested part), strata, species, join audit, library -> species
    map, cell-id format per library."""
    import h5py  # noqa: PLC0415
    sys.path.insert(0, HERE)
    import partitions as P  # noqa: PLC0415

    if part not in ORACLE_PARTS:
        raise ValueError(f"lead1216 oracle counts: partition {part!r} not allowed (A, B, AB only)")
    letters = ORACLE_PARTS[part]
    fm, fc = HttpFile(MERGED), HttpFile(CLONES)
    with h5py.File(io.BufferedReader(fc, buffer_size=1 << 20), "r") as hc:
        ctab = pd.DataFrame({"clone": _raw_index(hc), COL_BATCH_C: _raw_col(hc, COL_BATCH_C).values,
                             COL_STAGE_C: _raw_col(hc, COL_STAGE_C).values})
    with h5py.File(io.BufferedReader(fm, buffer_size=1 << 20), "r") as hm:
        cells = pd.DataFrame({"clone": _raw_col(hm, COL_CLONE).values, "lib": _raw_col(hm, COL_LIB).values,
                              "species": _raw_col(hm, COL_SPECIES).values})
        cell_ids = _raw_index(hm)
    index = set(ctab["clone"])

    def split(cells_):
        el, n_cells_in, n_matched = eligible_clones(cells_, index)
        el = el.merge(ctab, on="clone", how="left")
        grp = {"train": P.train_only(DATASET, el, "clone")}
        grp.update({x: P.sealed_rows(DATASET, el, "clone", x) for x in letters})          # only the requested partition is read
        return grp, n_cells_in, n_matched

    grp, n_cells_in, n_matched = split(cells)
    sel = pd.concat([grp[x] for x in letters])
    label = "+".join(letters)
    res = {"partition": part, "eligible_rule": f">= {MIN_CELLS} cells in the merged obs",
           "join_registered": {"cells": int(len(cells)), "cells_with_clone_in_index": n_cells_in, "clones_in_index": int(len(index)),
                               "clones_matched_by_cells": n_matched},
           "eligible_clones": {k: int(len(v)) for k, v in grp.items()},
           "stop_rule": {"A_min": A_MIN, "A_ge_min": bool(len(grp["A"]) >= A_MIN)} if "A" in grp else "checked on the A call",
           "strata_batch_x_stage": {label: {f"{b}|{st}": int(v) for (b, st), v in sel.groupby([COL_BATCH_C, COL_STAGE_C]).size().items()}},
           "eligible_by_species": {"train": {k: int(v) for k, v in grp["train"]["species"].value_counts().items()},
                                   label: {k: int(v) for k, v in sel["species"].value_counts().items()}},
           "eligible_by_species_x_batch": {label: {f"{sp}|{b}": int(v) for (sp, b), v in sel.groupby(["species", COL_BATCH_C]).size().items()}},
           "columns_used": {"clone_key_merged": COL_CLONE, "library_merged": COL_LIB, "species_merged": COL_SPECIES,
                            "donor_batch_clones_obs": COL_BATCH_C, "stage_clones_obs": COL_STAGE_C, "cell_id": "merged obs index"},
           "library_species_cells": {lib: {k: int(v) for k, v in sub["species"].value_counts().items()} for lib, sub in cells.groupby("lib")}}
    # human eligible clones by sequencing batch (lane group from the library name): 3rd-batch lanes, 2nd-batch lanes, both
    hc_ = cells[cells["species"] == "human"].assign(b3=lambda d: d["lib"].str.contains("_3rd_"), b2=lambda d: d["lib"].str.contains("_2nd_"))
    pc = hc_.groupby("clone").agg(n=("lib", "size"), n3=("b3", "sum"), n2=("b2", "sum"))
    def _bsplit(ids):
        q = pc[pc.index.isin(set(ids))]
        q = q[q["n"] >= MIN_CELLS]
        only3, only2 = q["n3"] >= MIN_CELLS, q["n2"] >= MIN_CELLS
        return {"eligible_human": int(len(q)), "i_ge3_in_3rd_lanes": int(only3.sum()), "ii_ge3_in_2nd_lanes": int(only2.sum()),
                "i_and_ii": int((only3 & only2).sum()), "iii_reach_3_only_by_combining": int((~only3 & ~only2).sum()),
                "span_both_batches": int(((q["n3"] > 0) & (q["n2"] > 0)).sum()),
                "span_both_and_not_i_or_ii": int(((q["n3"] > 0) & (q["n2"] > 0) & ~only3 & ~only2).sum())}
    res["human_eligible_by_batch"] = {k: _bsplit(v["clone"]) for k, v in grp.items()}
    libs = sorted(set(cells["lib"]))
    pats = pd.DataFrame({"lib": cells["lib"].values, "pat": [barcode_pattern(x, libs) for x in cell_ids]})
    own = pd.Series([lib in str(x) for lib, x in zip(cells["lib"].values, cell_ids, strict=True)])
    res["cell_id_contains_own_library_name"] = {lib: int(own[(cells["lib"] == lib).values].sum()) for lib in libs}
    res["cell_id_format"] = {lib: {"n_cells": int(len(sub)), "n_patterns": int(sub["pat"].nunique()),
                                   "top_patterns": {k: int(v) for k, v in sub["pat"].value_counts().head(4).items()}}
                             for lib, sub in pats.groupby("lib")}
    # audit only, NOT the registered join: donor spelling PCD<n> -> E<n> in the merged clone key
    agrp, _, a_matched = split(cells.assign(clone=cells["clone"].str.replace(r"PCD(?=\d+#)", "E", regex=True)))
    res["alt_join_audit_not_registered"] = {"eligible_clones": {k: int(len(v)) for k, v in agrp.items()}, "clones_matched_by_cells": a_matched,
                                           "eligible_by_species": {k: {s_: int(v) for s_, v in grp_["species"].value_counts().items()} for k, grp_ in agrp.items()}}
    res["bytes_fetched"] = {"merged": fm.fetched, "clones": fc.fetched}
    res = redact(res)
    assert redact(res) == res
    return res



# ----------------------------------------------------------------------------- Amendment 4, stage 1 (L1-L4): donor-token join
# Anchored donor-token parser: key = <barcode: ACGT only><donor token>#<rest>; donor token is GW<n> (human), PCD<n> or E<n> (macaque).
# The rewrite renames PCD<n> -> E<n> in the token only; barcode and everything after '#' stay byte-identical.
_KEY_RE = re.compile(r"^(?P<bc>[ACGT]+?)(?P<tok>GW\d+|PCD\d+|E\d+)#(?P<rest>[^#]*)$")


def parse_donor_key(key):
    """(barcode, token, rest) or None. Anchored: the token is the whole field between the ACGT barcode and '#'."""
    m = _KEY_RE.match(str(key))
    return None if m is None else (m["bc"], m["tok"], m["rest"])


def rewrite_key(key):
    """PCD<n> -> E<n> on the donor token only. Raises ValueError if the key does not parse."""
    p = parse_donor_key(key)
    if p is None:
        raise ValueError("donor key does not parse")
    bc, tok, rest = p
    return f"{bc}E{tok[3:]}#{rest}" if tok.startswith("PCD") else str(key)


def inverse_key(key):
    """E<n> -> PCD<n> on the donor token only (inverse of rewrite_key on rewritten keys)."""
    p = parse_donor_key(key)
    if p is None:
        raise ValueError("donor key does not parse")
    bc, tok, rest = p
    return f"{bc}PCD{tok[1:]}#{rest}" if re.fullmatch(r"E\d+", tok) else str(key)


def join_checks(cells, cidx, part_of, letters):
    """L2-L4 on in-memory frames. cells: DataFrame[clone, lib, species]; cidx: DataFrame[clone, batch, stage] (clones index);
    part_of: key -> 'train'/'A'/'B'/'C' or None; letters: the partitions whose counts are returned (train always).
    Returns counts only."""
    out = {}
    keys = pd.unique(cells["clone"])
    ikeys = list(cidx["clone"])
    bad_m = [k for k in keys if parse_donor_key(k) is None]
    bad_i = [k for k in ikeys if parse_donor_key(k) is None]
    out["L1_parse"] = {"merged_distinct_keys": int(len(keys)), "merged_unparsed": int(len(bad_m)),
                       "index_keys": int(len(ikeys)), "index_unparsed": int(len(bad_i))}
    if bad_m or bad_i:
        out["L1_parse"]["verdict"] = "STOP"
        return out
    out["L1_parse"]["verdict"] = "PASS"
    tok = {k: parse_donor_key(k)[1] for k in keys}
    pcd = [k for k in keys if tok[k].startswith("PCD")]
    rw = {k: rewrite_key(k) for k in keys}
    index = set(ikeys)
    # L2
    l2 = {"a_index_unique": bool(cidx["clone"].is_unique)}
    l2["b_injective_distinct_keys"] = bool(len(set(rw.values())) == len(keys))
    l2["c_barcode_and_rest_unchanged"] = bool(all(parse_donor_key(rw[k])[0] == parse_donor_key(k)[0]
                                                   and parse_donor_key(rw[k])[2] == parse_donor_key(k)[2] for k in keys)
                                              and all(len(rw[k]) == len(k) - 2 for k in pcd) and all(rw[k] == k for k in keys if k not in set(pcd)))
    l2["d_inverse_roundtrip_rewritten"] = bool(all(inverse_key(rw[k]) == k for k in pcd))
    e_direct = {k for k in keys if re.fullmatch(r"E\d+", tok[k]) and k in index}
    both = {rw[k] for k in pcd if rw[k] in index} & e_direct
    l2["e_index_entries_with_both_spellings"] = int(len(both))
    sp_of = cells.groupby("clone")["species"].agg(lambda x: tuple(sorted(set(x))))
    # f: a rewritten key matches an index entry by exact string equality, so the donor token cannot differ; check what can:
    # species of every cell joined through either spelling must agree with the token class (GW -> human, E/PCD -> macaque)
    cls = {"GW": "human", "E": "macaque", "PCD": "macaque"}
    want = {k: cls[re.match(r"[A-Z]+", tok[k])[0]] for k in keys}
    joined = cells[cells["clone"].map(lambda k: rw[k] in index)]
    donor_mismatch = int((joined["species"].values != joined["clone"].map(want).values).sum())
    sp_mismatch = int(sum(1 for k in pcd if rw[k] in index and sp_of[k] != ("macaque",)))
    l2["f_joined_cells_species_differs_from_token_class"] = donor_mismatch
    l2["f_rewritten_matched_keys_not_macaque_only"] = sp_mismatch
    unassigned = sum(1 for k in ikeys if part_of(k) is None)
    l2["g_index_entries_without_assignment"] = int(unassigned)
    um = [k for k in pcd if rw[k] not in index]
    ncell = cells["clone"].value_counts()
    l2["unmatched_rewritten_keys"] = {"distinct_keys": int(len(um)), "cells": int(sum(ncell[k] for k in um)),
                                      "by_partition": "none: an unmatched key is not in the partition map, so it has no partition"}
    l2["unmatched_unrewritten_keys"] = {"distinct_keys": int(sum(1 for k in keys if k not in set(pcd) and k not in index))}
    l2["all_pass"] = bool(l2["a_index_unique"] and l2["b_injective_distinct_keys"] and l2["c_barcode_and_rest_unchanged"]
                          and l2["d_inverse_roundtrip_rewritten"] and l2["e_index_entries_with_both_spellings"] == 0
                          and donor_mismatch == 0 and sp_mismatch == 0 and unassigned == 0)
    out["L2"] = l2
    # L3
    c = cells.assign(rk=cells["clone"].map(rw), rewritten=cells["clone"].isin(set(pcd)))
    joined_rw = c[c["rewritten"] & c["rk"].isin(index)]
    l3 = {"cells_joined_through_rewrite": int(len(joined_rw)),
          "of_which_species_not_macaque": int((joined_rw["species"] != "macaque").sum()),
          "macaque_cells_in_keys_without_pcd_token": int(((c["species"] == "macaque") & ~c["rewritten"]).sum()),
          "pcd_token_keys_cells_not_macaque_any": int((c["rewritten"] & (c["species"] != "macaque")).sum())}
    reg = c[~c["rewritten"] & c["clone"].isin(index)]
    g = reg.groupby("clone").agg(n=("lib", "size"), sp=("species", lambda x: tuple(sorted(set(x)))))
    hum = g[(g["n"] >= MIN_CELLS) & (g["sp"] == ("human",))]
    l3["human_eligible_registered"] = {k: int(sum(1 for u in hum.index if part_of(u) == k)) for k in ("train",) + tuple(letters)}
    out["L3"] = l3
    # L4
    m = c[c["rewritten"] & c["rk"].isin(index) & (c["species"] == "macaque")]
    gm = m.groupby("rk").agg(n=("lib", "size")).reset_index()
    gm = gm[gm["n"] >= MIN_CELLS].merge(cidx.rename(columns={"clone": "rk"}), on="rk", how="left")
    gm["part"] = gm["rk"].map(part_of)
    l4 = {"eligible_macaque_clones": {k: int((gm["part"] == k).sum()) for k in ("train",) + tuple(letters)}}
    sel = gm[gm["part"].isin(letters)]
    l4["eligible_macaque_clones"]["+".join(letters)] = int(len(sel))
    l4["stop_rule_A_plus_B_ge_501"] = bool(len(sel) >= A_MIN) if len(letters) == 2 else None
    l4["strata_batch_x_stage"] = {"+".join(letters): {f"{b}|{st}": int(v) for (b, st), v in sel.groupby(["batch", "stage"]).size().items()}}
    trn = gm[gm["part"] == "train"]
    l4["strata_batch_x_stage_train"] = {f"{b}|{st}": int(v) for (b, st), v in trn.groupby(["batch", "stage"]).size().items()}
    out["L4"] = l4
    return out


def apply_map_hash(res, matches):
    """Partition-map hash check as part of the stage 1 verdict: only True passes (False or None = not pass)."""
    res["partition_map_sha256_matches_HEAD"] = matches
    ok = matches is True
    if "L2" in res:
        res["L2"]["all_pass"] = bool(res["L2"]["all_pass"] and ok)
    res["all_pass"] = bool(ok and res["L1_parse"]["verdict"] == "PASS" and res.get("L2", {}).get("all_pass", False))
    return res


def oracle_join_counts(part):
    """Oracle counts for Amendment 4 stage 1. part in A, B only (one sealed partition per call; A+B is the sum of two calls)."""
    import h5py  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    sys.path.insert(0, HERE)
    import partitions as P  # noqa: PLC0415

    if part not in ORACLE_PARTS:
        raise ValueError(f"lead1216 join counts: partition {part!r} not allowed (A, B, AB only)")
    fm, fc = HttpFile(MERGED), HttpFile(CLONES)
    with h5py.File(io.BufferedReader(fc, buffer_size=1 << 20), "r") as hc:
        cidx = pd.DataFrame({"clone": _raw_index(hc), "batch": _raw_col(hc, COL_BATCH_C).values, "stage": _raw_col(hc, COL_STAGE_C).values})
    with h5py.File(io.BufferedReader(fm, buffer_size=1 << 20), "r") as hm:
        cells = pd.DataFrame({"clone": _raw_col(hm, COL_CLONE).values, "lib": _raw_col(hm, COL_LIB).values,
                              "species": _raw_col(hm, COL_SPECIES).values})
    cache = {}

    def part_of(u):
        if u not in cache:
            try:
                cache[u] = P.partition_of(DATASET, u)
            except KeyError:
                cache[u] = None
        return cache[u]

    res = join_checks(cells, cidx, part_of, ORACLE_PARTS[part])
    pm = os.path.join(HERE, "partition_maps", "partition_cortical_clone.tsv")
    try:
        head = subprocess.run(["git", "show", "HEAD:experiments/partition_maps/partition_cortical_clone.tsv"], capture_output=True, cwd=HERE, check=True).stdout
        import hashlib  # noqa: PLC0415
        matches = bool(hashlib.sha256(open(pm, "rb").read()).hexdigest() == hashlib.sha256(head).hexdigest())
    except Exception:  # noqa: BLE001
        matches = None
    apply_map_hash(res, matches)
    res["partition"] = part
    res["join"] = "PCD<n> -> E<n> on the donor token (anchored); registered join otherwise"
    res["bytes_fetched"] = {"merged": fm.fetched, "clones": fc.fetched}
    res = redact(res)
    assert redact(res) == res
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("s1a")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--recon", action="store_true", help="print obs structure (names, dtypes, level counts) only")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.recon:
        recon()
    else:
        s1a()


if __name__ == "__main__":
    main()
