"""QS6-C2-S1: train-only readout, harm check for m, and the state-beyond-growth fit.
Spec: EXPERIMENT_LOG "QS6-C2-S1 pre-registration" (commit 12eedc3). Train clones only; aggregates only.

    python -I experiments/qs6c2_s1.py --stage step0,s1a,s1b          # first run, one process
    python -I experiments/qs6c2_s1.py --stage s1c --m M --k K [--look-n N]
    python -I -B experiments/qs6c2_s1.py --selftest [--tmp DIR]      # synthetic data only
    python -I -B experiments/qs6c2_s1.py --bench                     # synthetic timing only

CHOICES holds the values fixed by "QS6-C2-S1 amendments 1-3" (2c48ed3, 37bac03, 38b3928). Real stages exit
with status 2 while any entry is None. --fetch-lists only downloads and checks the cycling list; a real run
reads it before any data file. --selftest --out FILE also writes a pass report; --fetch-lists adds the list.

Sealing, in code:
- archive members are opened only through Archives, which refuses anything outside the allow-list that
  plan_members builds from member names; arm names are neutral (arm1..arm3, d1..d3) and no archive name is
  printed or saved;
- every row of a data file is mapped to a clone ID, IDs outside the seal map are dropped, and the rest pass
  partitions.train_only("qs6c2_clone", ...) before anything is computed; no week-8 file total is formed;
- expression is read only after the outcome threshold k is set (Gate);
- S1b uses the real outcome only to fit M0; the real M1 fit exists only in stage s1c.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import gzip
import hashlib
import io
import json
import math
import os
import platform
import re
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.request
import warnings
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import partitions  # noqa: E402
import power  # noqa: E402

RAW = os.path.join(ROOT, "data", "ext_qs6c2", "raw")
OUT = os.path.join(HERE, "results_qs6c2", "am4")  # amendment 4 (2026-11-30): new folder, first run kept
DS = "qs6c2_clone"
TAR = "GSE253739_RAW.tar"
ZIP = "starcode_outputs.zip"
REF = "FeatureReference_filtered.csv"
DOWNLOADS = {
    TAR: "b2f16373839bd72683e10378b767c1e850c5d5d4abc4377b4a151ca6b144a8d3",
    ZIP: "3e67a474d8604d927cff2b24d92487a273369f014fd307affec7daa18c0c53d1",
    REF: "3dc37e37556fc938d769ac8f4b2b644d6ca8d0494b880bee79bb868bb1983516",
}
ARMS = ("arm1", "arm2", "arm3")
GSM = {"arm1": "GSM8027229", "arm2": "GSM8027230", "arm3": "GSM8027231"}
N_DAUGHTERS = 3
OFFSET, KMER, ROWLEN = 16, 70, 86
SEED = 6203
ALPHA = 0.025
MS = (3, 5)
KS = (1, 2, 3)
TARGET_DELTA = 0.06
SHRINK = 0.5
WORLD = {"growth": 1, "leak": 2, "planted": 3}
PACKAGES = ("scanpy", "anndata", "scikit-learn", "pandas", "numpy", "scipy")
STAGES = ("step0", "s1a", "s1b", "s1c")

# Fixed by amendments 1-3 (EXPERIMENT_LOG). None = still open. The comment lists accepted values.
CHOICES = {
    "half_fit": "ceil",  # "floor" | "ceil": cells in half 1 (the fit half) when the count is odd
    "half_pca": "train",  # "train": half profiles projected by the train PCA
    "half_cells_feature": "half",  # "full" | "half": log(assigned cells) in the split-half worlds
    "half_split": "per_sim",  # "per_sim" | "once"
    "planted_m0_half": "half2",  # "half2" | "half1" | "full": features behind the M0 part of the planted y
    "planted_pc_scale": "sim",  # "sim" (half-2 values of that split) | "train" (full-clone values)
    "beta_grid": [
        0.25,
        0.5,
        0.75,
        1.0,
        1.25,
        1.5,
        2.0,
        2.5,
        3.0,
        4.0,
    ],  # list of beta values tried in the m = 5 planted world
    "beta_tol": 0.01,  # largest accepted |mean delta AUC - 0.06|
    "beta_nsim": 100,  # simulations per grid value (seeds separate from the power runs)
    "fit_cells": "all_train",  # "all_train" | "analysis": cells behind scores, HVGs and PCA
    "target_sum": 10000,  # a number, or "median" (of the fit cells' totals)
    "hvg_flavor": "seurat",  # "seurat" | "cell_ranger"
    "hvg_batch": "arm",  # "none" | "arm"
    "cycle_removal": "before",  # "before" | "after" HVG selection
    "pca_fit": "cells",  # "cells" | "clone_arm_means"
    "pca_scale": "zscore",  # "center" | "zscore"
    "cycle_score": "sum",  # "sum" (S score + G2M score) | "union" (one score on both lists)
    # amendment 3: the zip fetched by the scanpy docs notebook (scverse/scanpy fabadb9, how-to/cell-cycle)
    "cycle_url": "https://www.dropbox.com/s/3dby3bjsaf5arrw/cell_cycle_vignette_files.zip?dl=1",
    "cycle_hash": "sha256:6557fe2a2761d1550d41edf61b26c6d5ec9b42b4933d56c3161164a595f145ab",  # the notebook's known_hash
    "cycle_member": "regev_lab_cell_cycle_genes.txt",  # the one member that is read
    "cycle_s_count": 43,  # the notebook code takes the first 43 lines as S
    "cycle_g2m_count": 54,  # derived: the 97 of the notebook text minus 43
    "cycle_total_count": 97,  # notebook text; checked on every fetch
    "cpm_total": "exclude_sealed",  # "all_rows" | "exclude_sealed" | "train_rows": week-4 CPM denominator
    "arm_coding": "drop_first",  # "onehot_all" | "drop_first" (the intercept is unpenalised in both)
    "std_dummies": "no",  # "yes" | "no"
    "oof_agg": "mean_auc",  # "mean_auc" (AUC per repeat, then mean) | "mean_score" (mean score, one AUC)
    "test": "boot_lower",  # "z" (delta / SE above the one-sided 0.025 value) | "boot_lower" (2.5th percentile > 0)
    "daughter_run3": "plain_only",  # "plain_only" | "allow_run3": which file is a daughter's unnumbered file
    "numbered_run3": "include",  # "include" | "exclude": run3 files among the numbered week-4 files
    "stop_rule": "when_m_is_5",  # "when_m_is_5" | "whenever_m5_fails"
    "look_se": "sqrt_n",  # "sqrt_n": SE on the look set = train SE x sqrt(train rows / look rows)
}
ALLOWED = {
    "half_fit": ("floor", "ceil"),
    "half_pca": ("train",),
    "half_cells_feature": ("full", "half"),
    "half_split": ("per_sim", "once"),
    "planted_m0_half": ("half2", "half1", "full"),
    "planted_pc_scale": ("sim", "train"),
    "fit_cells": ("all_train", "analysis"),
    "hvg_flavor": ("seurat", "cell_ranger"),
    "hvg_batch": ("none", "arm"),
    "cycle_removal": ("before", "after"),
    "pca_fit": ("cells", "clone_arm_means"),
    "pca_scale": ("center", "zscore"),
    "cycle_score": ("sum", "union"),
    "cpm_total": ("all_rows", "exclude_sealed", "train_rows"),
    "arm_coding": ("onehot_all", "drop_first"),
    "std_dummies": ("yes", "no"),
    "oof_agg": ("mean_auc", "mean_score"),
    "test": ("z", "boot_lower"),
    "daughter_run3": ("plain_only", "allow_run3"),
    "numbered_run3": ("include", "exclude"),
    "stop_rule": ("when_m_is_5", "whenever_m5_fails"),
    "look_se": ("sqrt_n",),
}

# Fixed by the pre-registration; the selftest passes smaller values.
FIXED = {
    "nsim": 200,
    "nrep": 20,
    "nfold": 5,
    "nboot": 1000,
    "n_hvg": 2000,
    "n_pc": 1,  # amendment 4: M1 = M0 + PC1 (the planted direction); was 5
    "fpr_max": 0.05,
    "leak_max": 0.02,
    "leak_excess": 0.02,
    "power_drop": 0.10,
    "unexplained_max": 0.5,
    "cycle_present_min": 0.8,
    "beta_steps": 8,
}


class Stop(Exception):
    """A pre-registered stop: the stage writes its status and nothing later runs."""

    def __init__(self, reason, info=None):
        super().__init__(reason)
        self.reason, self.info = reason, info or {}


class Refuse(Exception):
    """The run is not allowed to start (missing choice, argument or earlier result)."""


def check_choices(choices):
    missing = [k for k, v in choices.items() if v is None]
    if missing:
        raise Refuse("open choices not set: " + ", ".join(missing))
    bad = [k for k, ok in ALLOWED.items() if choices[k] not in ok]
    if choices["target_sum"] != "median" and not (
        isinstance(choices["target_sum"], (int, float)) and choices["target_sum"] > 0
    ):
        bad.append("target_sum")
    if not (isinstance(choices["beta_grid"], list) and choices["beta_grid"]):
        bad.append("beta_grid")
    if not (isinstance(choices["beta_nsim"], int) and choices["beta_nsim"] > 0):
        bad.append("beta_nsim")
    if not choices["beta_tol"] > 0:
        bad.append("beta_tol")
    counts = [choices[k] for k in ("cycle_s_count", "cycle_g2m_count", "cycle_total_count")]
    if not all(isinstance(c, int) and c > 0 for c in counts) or counts[0] + counts[1] != counts[2]:
        bad.append("cycle counts")
    algorithm, _, digest = str(choices["cycle_hash"]).rpartition(":")
    if (algorithm or "sha256") not in hashlib.algorithms_guaranteed or not re.fullmatch(
        "[0-9a-fA-F]{32,128}", digest
    ):
        bad.append("cycle_hash")
    if not (isinstance(choices["cycle_member"], str) and choices["cycle_member"]):
        bad.append("cycle_member")
    if bad:
        raise Refuse("choices with a value the code does not accept: " + ", ".join(bad))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_downloads(raw, pins=DOWNLOADS):
    for name, pin in pins.items():
        if sha256_file(os.path.join(raw, name)) != pin:
            raise RuntimeError("checksum mismatch: " + name)


# ---------------------------------------------------------------- names and members
RX_COUNT = re.compile(
    r"^sc_output_counts_[A-Za-z0-9]+_(?P<label>[A-Za-z0-9]+?)(?:_(?P<num>\d+))?"
    r"_(?P<kind>gDNA|10xcDNA)(?P<run>_run3)?_S\d+\.txt$"
)
RX_CELL = re.compile(
    r"^(?P<gsm>GSM\d+)_.+_filtered_(?P<what>features\.tsv|matrix\.mtx|barcodes\.tsv)\.gz$"
)
PARTS3 = ("features.tsv", "matrix.mtx", "barcodes.tsv")


def plan_members(tar_names, zip_names, choices):
    """The allow-list, from member names only. Returns neutral keys -> member names."""
    cells = {}
    for arm, gsm in GSM.items():
        found = collections.defaultdict(list)
        for name in tar_names:
            m = RX_CELL.match(os.path.basename(name))
            if m and m["gsm"] == gsm:
                found[m["what"]].append(name)
        if sorted(found) != sorted(PARTS3) or any(len(v) != 1 for v in found.values()):
            raise Stop("week-4 single-cell files not found as one set per sample")
        cells[arm] = {k: v[0] for k, v in found.items()}
    gdna = []
    for name in zip_names:
        if name.startswith("__MACOSX/"):
            continue
        m = RX_COUNT.match(name.rsplit("/", 1)[-1])
        if m and m["kind"] == "gDNA":
            gdna.append((name, m["label"], m["num"], bool(m["run"])))
    labels = sorted({g[1] for g in gdna})
    norm = lambda x: re.sub(r"[^a-z0-9]", "", x.lower())
    held = {arm: [norm(os.path.basename(v)) for v in cells[arm].values()] for arm in ARMS}
    first = {}
    for arm in ARMS:
        cand = [
            lab
            for lab in labels
            if any(norm(lab) in n for n in held[arm])
            and not any(norm(lab) in n for other in ARMS if other != arm for n in held[other])
        ]
        if len(cand) != 1:
            raise Stop("daughter map not determinable from names: first-round arm name")
        first[arm] = cand[0]
    parent = {}
    for lab in labels:
        up = [a for a in ARMS if lab.startswith(first[a] + "to") and len(lab) > len(first[a]) + 2]
        if len(up) > 1:
            raise Stop("daughter map not determinable from names: two possible parents")
        if up:
            parent[lab] = up[0]
    if not parent:
        raise Stop("daughter map not determinable from names: no second-round names")
    plan = {"cells": cells, "week4": {}, "numbered": {}, "week8": {}}
    for arm in ARMS:
        own = [g for g in gdna if g[1] == first[arm]]
        plain = [g[0] for g in own if g[2] is None and not g[3]]
        if len(plain) != 1:
            raise Stop("week-4 unnumbered genomic file not unique")
        plan["week4"][arm] = plain[0]
        plan["numbered"][arm] = sorted(
            g[0]
            for g in own
            if g[2] is not None and (choices["numbered_run3"] == "include" or not g[3])
        )
        daughters = sorted(lab for lab, a in parent.items() if a == arm)
        if len(daughters) != N_DAUGHTERS:
            raise Stop("a first-round arm does not have exactly three daughters")
        plan["week8"][arm] = []
        for lab in daughters:  # d1..d3 = name order
            files = [g for g in gdna if g[1] == lab and g[2] is None]
            pick = [g[0] for g in files if not g[3]]
            if not pick and choices["daughter_run3"] == "allow_run3":
                pick = [g[0] for g in files]
            if len(pick) != 1:
                raise Stop("a daughter arm lacks one unnumbered genomic count file")
            plan["week8"][arm].append(pick[0])
    return plan


class Archives:
    """The only door to the two archives."""

    def __init__(self, raw, choices):
        self.tar = tarfile.open(os.path.join(raw, TAR))
        self.zip = zipfile.ZipFile(os.path.join(raw, ZIP))
        self.plan = plan_members(self.tar.getnames(), self.zip.namelist(), choices)
        p = self.plan
        self.allow_tar = {v for d in p["cells"].values() for v in d.values()}
        self.allow_zip = set(p["week4"].values())
        for arm in ARMS:
            self.allow_zip.update(p["numbered"][arm])
            self.allow_zip.update(p["week8"][arm])
        week8_single = {"GSM80272%d" % i for i in range(32, 41)}
        assert not any(os.path.basename(n).split("_")[0] in week8_single for n in self.allow_tar)
        for n in self.allow_zip:
            assert RX_COUNT.match(n.rsplit("/", 1)[-1])["kind"] == "gDNA"
        self.opened = set()

    def cell_file(self, name):
        if name not in self.allow_tar:
            raise RuntimeError("member outside the allow-list")
        self.opened.add(name)
        return gzip.GzipFile(fileobj=self.tar.extractfile(name))

    def count_file(self, name):
        if name not in self.allow_zip:
            raise RuntimeError("member outside the allow-list")
        self.opened.add(name)
        return io.BufferedReader(self.zip.open(name))

    def close(self):
        self.tar.close()
        self.zip.close()


# ---------------------------------------------------------------- loaders
def train(df):
    return partitions.train_only("qs6c2_clone", df, unit_col="unit")


def seal_ids():
    entry = partitions.PARTITIONED[DS]
    return set(entry["fixed"] if entry.get("fixed") else partitions._fixed_from_file(DS))


class Gate:
    k = None
    expression_reads = 0


class Data:
    def __init__(self, raw, choices):
        self.choices = choices
        self.arch = Archives(raw, choices)
        self.units = seal_ids()
        self.train_units = set(train(pd.DataFrame({"unit": sorted(self.units)}))["unit"])
        self.map70, self.seq70 = {}, {}
        with open(os.path.join(raw, REF), newline="", encoding="utf-8-sig") as h:
            for r in csv.DictReader(h):
                if r["id"] in self.units:
                    s = r["sequence"].encode()
                    assert len(s) == KMER
                    self.seq70[r["id"]] = s
                    if b"N" not in s:
                        assert s not in self.map70
                        self.map70[s] = r["id"]
        assert set(self.seq70) == self.units, "seal IDs missing from the reference"
        self.sealed_windows = {self.seq70[u] for u in self.units - self.train_units}
        self._cache = {}

    def read_counts(self, name, total_mode=None, near=False):
        """One count file -> {train unit: reads} for uniquely matched units. total_mode forms a week-4 CPM
        denominator; near collects the 70-mer windows of non-zero rows that belong to no seal-map unit."""
        hits, total, windows = collections.defaultdict(list), 0, []
        with self.arch.count_file(name) as fh:
            for line in fh:
                seq, raw_count = line.rstrip(b"\r\n").split(b"\t")
                assert len(seq) == ROWLEN
                window = seq[OFFSET : OFFSET + KMER]
                unit = self.map70.get(window)
                if unit is not None:
                    hits[unit].append(raw_count)
                if (
                    total_mode == "all_rows"
                    or (total_mode == "exclude_sealed" and window not in self.sealed_windows)
                    or (total_mode == "train_rows" and unit in self.train_units)
                ):
                    total += int(raw_count)
                if near and unit is None and int(raw_count) > 0:
                    windows.append(window)
        unique = [(u, v[0]) for u, v in hits.items() if len(v) == 1]
        df = train(pd.DataFrame(unique, columns=["unit", "raw"]))
        return {u: int(v) for u, v in zip(df["unit"], df["raw"])}, total, windows

    def _features(self, arm):
        with self.arch.cell_file(self.arch.plan["cells"][arm]["features.tsv"]) as h:
            return [line.split(b"\t") for line in h.read().splitlines()]

    def calls(self, arm):
        """Train cells and their clone, from the clone-feature rows only (no expression value is kept)."""
        key = ("calls", arm)
        if key not in self._cache:
            custom = {
                i: r[0].decode() for i, r in enumerate(self._features(arm), 1) if r[2] == b"Custom"
            }
            per = collections.defaultdict(list)
            for f, c, v in self._matrix(arm):
                if f in custom:
                    v = int(v)
                    if v > 0:
                        per[c].append((v, f))
            rows = []
            for c, hit in per.items():
                hit.sort(reverse=True)
                top, second = hit[0][0], hit[1][0] if len(hit) > 1 else 0
                if top >= 2 and top >= 3 * second and custom[hit[0][1]] in self.units:
                    rows.append((custom[hit[0][1]], c))
            self._cache[key] = train(
                pd.DataFrame(sorted(rows, key=lambda r: r[1]), columns=["unit", "col"])
            )
        return self._cache[key]

    def _matrix(self, arm):
        with self.arch.cell_file(self.arch.plan["cells"][arm]["matrix.mtx"]) as h:
            line = h.readline()
            while line.startswith(b"%"):
                line = h.readline()
            expected, seen = int(line.split()[2]), 0
            for line in h:
                f, c, v = line.split()
                seen += 1
                yield int(f), int(c), v
            assert seen == expected

    def week4(self, arm):
        key = ("week4", arm)
        if key not in self._cache:
            self._cache[key] = self.read_counts(
                self.arch.plan["week4"][arm], self.choices["cpm_total"], near=True
            )
        return self._cache[key]

    def numbered(self, arm):
        seen = set()
        for name in self.arch.plan["numbered"][arm]:
            seen.update(u for u, v in self.read_counts(name)[0].items() if v > 0)
        return seen

    def week8(self, arm):
        key = ("week8", arm)
        if key not in self._cache:
            files = [self.read_counts(name)[0] for name in self.arch.plan["week8"][arm]]
            if any(set(reads) != self.train_units for reads in files):
                # amendment 1: never read as "absent"
                raise Stop("a train clone is not uniquely matched in a week-8 file")
            self._cache[key] = files
        return self._cache[key]

    def expression(self, gate):
        """Gene counts of the train clone cells (all arms), only after k is set."""
        if gate.k is None:
            raise RuntimeError("expression requested before k was chosen")
        gate.expression_reads += 1
        from scipy import sparse

        blocks, cells, genes = [], [], None
        for arm in ARMS:
            feats = self._features(arm)
            gene_row = {
                i: n
                for n, i in enumerate(
                    i for i, r in enumerate(feats, 1) if r[2] == b"Gene Expression"
                )
            }
            names = [r[1].decode() for r in feats if r[2] == b"Gene Expression"]
            assert genes is None or names == genes, "gene rows differ between samples"
            genes = names
            tab = self.calls(arm)
            where = {c: n for n, c in enumerate(tab["col"])}
            ri, ci, vals = [], [], []
            for f, c, v in self._matrix(arm):
                if c in where and f in gene_row:
                    ri.append(where[c])
                    ci.append(gene_row[f])
                    vals.append(float(v))
            blocks.append(
                sparse.csr_matrix((vals, (ri, ci)), shape=(len(tab), len(genes)), dtype=np.float32)
            )
            cells.extend((arm, u) for u in tab["unit"])
        return sparse.vstack(blocks).tocsr(), cells, genes


# ---------------------------------------------------------------- near sequences (step 0)
def within(a, b, k=8):
    """True if Levenshtein(a, b) <= k for two equal-length strings (banded DP behind a lossless pre-filter)."""
    n = len(a)
    cuts = [n * i // (k + 1) for i in range(k + 2)]
    if not any(b.find(a[s:e], max(0, s - k), e + k) >= 0 for s, e in zip(cuts, cuts[1:])):
        return False
    big, width = k + 1, 2 * k + 1
    prev = [d - k if d >= k else big for d in range(width)]
    for i in range(1, n + 1):
        cur, left = [big] * width, big
        for d in range(width):
            j = i + d - k
            if j < 0 or j > n:
                left = big
                continue
            if j == 0:
                v = i
            else:
                v = prev[d] + (a[i - 1] != b[j - 1])
                if d + 1 < width:
                    v = min(v, prev[d + 1] + 1)
                v = min(v, left + 1)
            cur[d] = left = min(v, big)
        if min(cur) > k:
            return False
        prev = cur
    return prev[k] <= k


# ---------------------------------------------------------------- expression features (scanpy, one wrapper)
def scanpy_cycle(logx, genes, s_list, g2m_list, mode):
    import anndata
    import scanpy as sc

    sc.settings.verbosity = 0
    ad = anndata.AnnData(X=logx.copy())
    ad.var_names = ["v%d" % i for i in range(len(genes))]  # no gene name ever enters scanpy
    position = {}
    for i, g in enumerate(genes):
        position.setdefault(g, "v%d" % i)  # a repeated symbol means its first row
    s_pos, g2m_pos = [position[g] for g in s_list], [position[g] for g in g2m_list]
    if mode == "sum":
        sc.tl.score_genes_cell_cycle(ad, s_genes=s_pos, g2m_genes=g2m_pos)
        return np.asarray(ad.obs["S_score"] + ad.obs["G2M_score"], float)
    sc.tl.score_genes(ad, s_pos + g2m_pos, score_name="cycle")
    return np.asarray(ad.obs["cycle"], float)


def scanpy_hvg(logx, n_top, flavor, batch):
    import anndata
    import scanpy as sc

    sc.settings.verbosity = 0
    ad = anndata.AnnData(X=logx.copy())
    if batch is not None:
        ad.obs["batch"] = pd.Categorical(batch)
    sc.pp.highly_variable_genes(
        ad, n_top_genes=n_top, flavor=flavor, batch_key=None if batch is None else "batch"
    )
    return np.flatnonzero(np.asarray(ad.var["highly_variable"]))


SCANPY = {"cycle": scanpy_cycle, "hvg": scanpy_hvg}


def scanpy_check(choices):
    """Runs on synthetic data before any real file is read: the two scanpy calls behave as used here."""
    from scipy import sparse

    rng = np.random.default_rng(SEED)
    x = rng.poisson(1.0, (300, 600)).astype(np.float32)
    x[:150, :60] += rng.poisson(6.0, (150, 60))
    genes = ["syn%d" % i for i in range(600)]
    logx = sparse.csr_matrix(np.log1p(x))
    score = scanpy_cycle(logx, genes, genes[:30], genes[30:60], choices["cycle_score"])
    assert score[:150].mean() > score[150:].mean() + 0.1, "synthetic scoring check failed"
    batch = None if choices["hvg_batch"] == "none" else np.repeat(["a", "b", "c"], 100)
    assert abs(len(scanpy_hvg(logx, 100, choices["hvg_flavor"], batch)) - 100) <= 5, (
        "synthetic HVG check failed"
    )


def list_zip_path():
    return os.path.join(
        os.environ.get("RUNNER_TEMP") or tempfile.gettempdir(), "qs6c2_cycle_list.zip"
    )


def download(url, path):
    request = urllib.request.Request(url, headers={"User-Agent": "generic-research-client"})
    with urllib.request.urlopen(request, timeout=300) as r, open(path, "wb") as f:
        for part in iter(lambda: r.read(1 << 20), b""):
            f.write(part)


def file_matches(path, pinned):
    """pinned = "algorithm:hex"; a bare hex string means sha256."""
    algorithm, _, digest = pinned.rpartition(":")
    h = hashlib.new(algorithm or "sha256")
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest() == digest.lower()


def cycle_lists(choices, path=None, fetch=download):
    """(S names, G2M names) from one member of the pinned zip. The zip goes to a temp path and is opened only
    after its checksum matches; only that member is read, in memory. No name is printed or saved."""
    path = path or list_zip_path()
    pinned, total = choices["cycle_hash"], choices["cycle_total_count"]
    if not (os.path.exists(path) and file_matches(path, pinned)):
        try:
            fetch(choices["cycle_url"], path)
        except Exception as e:  # noqa: BLE001
            raise Refuse("cycling list: download failed (%s)" % type(e).__name__) from None
    if not file_matches(path, pinned):
        raise Refuse("cycling list: checksum mismatch")
    try:
        with zipfile.ZipFile(path) as z:
            blob = z.read(choices["cycle_member"])
    except (KeyError, zipfile.BadZipFile) as e:
        raise Refuse("cycling list: the member cannot be read (%s)" % type(e).__name__) from None
    names = [x.strip() for x in blob.decode("utf-8").splitlines() if x.strip()]
    if len(names) != total:
        raise Refuse("cycling list: not exactly %d non-empty lines" % total)
    s_count = choices["cycle_s_count"]
    return names[:s_count], names[s_count:]


def expression_features(x, cells, genes, fit, lists, choices, cfg, tools):
    """Per fit cell: [cycling score, log total, log genes, mito %, state PCs]. fit = indices into cells."""
    x = x[fit]
    total = np.asarray(x.sum(1)).ravel()
    assert (total > 0).all()
    n_genes = np.asarray((x > 0).sum(1)).ravel()
    mito = np.array([g.startswith("MT-") for g in genes])
    if not mito.any():
        raise Stop("no mitochondrial-prefix gene found")
    mito_pct = 100 * np.asarray(x[:, np.flatnonzero(mito)].sum(1)).ravel() / total
    target = (
        float(np.median(total))
        if choices["target_sum"] == "median"
        else float(choices["target_sum"])
    )
    logx = x.multiply((target / total)[:, None]).tocsr().astype(np.float32)
    logx.data = np.log1p(logx.data)
    present = set(genes)
    s_list = [g for g in lists[0] if g in present]  # intersect first: no warning can name a gene
    g2m_list = [g for g in lists[1] if g in present]
    if not s_list or not g2m_list:
        raise Stop("cycling gene lists not found in the matrix")
    if len(s_list) + len(g2m_list) < cfg["cycle_present_min"] * (len(lists[0]) + len(lists[1])):
        raise Stop("fewer than 80% of the listed cycling genes are in the matrix")
    cyc = tools["cycle"](logx, genes, s_list, g2m_list, choices["cycle_score"])
    drop = set(s_list) | set(g2m_list)
    keep = np.array([g not in drop for g in genes])
    batch = None if choices["hvg_batch"] == "none" else np.array([cells[i][0] for i in fit])
    if choices["cycle_removal"] == "before":
        cand = np.flatnonzero(keep)
        hvg = cand[tools["hvg"](logx[:, cand], cfg["n_hvg"], choices["hvg_flavor"], batch)]
    else:
        hvg = tools["hvg"](logx, cfg["n_hvg"], choices["hvg_flavor"], batch)
        hvg = hvg[keep[hvg]]
    dense = np.asarray(logx[:, hvg].todense(), float)
    if choices["pca_fit"] == "cells":
        base = dense
    else:
        groups = collections.defaultdict(list)
        for n, i in enumerate(fit):
            groups[cells[i]].append(n)
        base = np.vstack([dense[v].mean(0) for _, v in sorted(groups.items())])
    mu = base.mean(0)
    sd = base.std(0) if choices["pca_scale"] == "zscore" else np.ones(base.shape[1])
    sd[sd == 0] = 1.0
    _, _, vt = np.linalg.svd((base - mu) / sd, full_matrices=False)
    v = vt[: cfg["n_pc"]]
    v = v * np.sign(v[np.arange(len(v)), np.abs(v).argmax(1)])[:, None]
    pcs = ((dense - mu) / sd) @ v.T
    counts = {
        "fit_cells": int(len(fit)),
        "hvg_used": int(len(hvg)),
        "s_genes_found": len(s_list),
        "g2m_genes_found": len(g2m_list),
        "mito_rows": int(mito.sum()),
    }
    return np.column_stack([cyc, np.log(total), np.log(n_genes), mito_pct, pcs]), counts


# ---------------------------------------------------------------- clone-arm tables
def unit_rows(data, m):
    """Train clone-arms with >= m assigned week-4 cells and non-zero week-4 reads, in fixed order."""
    rows = []
    for a, arm in enumerate(ARMS):
        n = collections.Counter(data.calls(arm)["unit"])
        reads, total, _ = data.week4(arm)
        for u in sorted(n, key=lambda x: int(x[1:])):
            if n[u] >= m and reads.get(u, 0) > 0:
                rows.append(
                    {
                        "arm": a,
                        "unit": u,
                        "ncells": n[u],
                        "logcpm": math.log1p(1e6 * reads[u] / total),
                    }
                )
    return rows


def outcome(data, rows, k):
    return np.array(
        [int(sum(d.get(r["unit"], 0) > 0 for d in data.week8(ARMS[r["arm"]])) >= k) for r in rows]
    )


def make_table(arm, unit, logcpm, cell_features):
    ids = {u: n for n, u in enumerate(dict.fromkeys(unit))}
    return {
        "arm": np.asarray(arm),
        "group": np.array([ids[u] for u in unit]),
        "logcpm": np.asarray(logcpm, float),
        "ncells": np.array([len(z) for z in cell_features]),
        "cells": cell_features,
        "full": np.vstack([z.mean(0) for z in cell_features]),
    }


def feature_tables(data, gate, lists, choices, cfg, tools, ms):
    x, cells, genes = data.expression(gate)
    out, info, cache = {}, {}, None
    for m in ms:
        rows = unit_rows(data, m)
        if choices["fit_cells"] == "analysis":
            keys = {(ARMS[r["arm"]], r["unit"]) for r in rows}
            fit = np.array([i for i, c in enumerate(cells) if c in keys])
            cache = None
        else:
            fit = np.arange(len(cells))
        if cache is None:
            cache = expression_features(x, cells, genes, fit, lists, choices, cfg, tools)
        z, counts = cache
        at = collections.defaultdict(list)
        for n, i in enumerate(fit):
            at[cells[i]].append(n)
        per = [z[at[(ARMS[r["arm"]], r["unit"])]] for r in rows]
        assert all(len(p) == r["ncells"] for p, r in zip(per, rows))
        out[m] = (
            rows,
            make_table(
                [r["arm"] for r in rows],
                [r["unit"] for r in rows],
                [r["logcpm"] for r in rows],
                per,
            ),
        )
        info[str(m)] = counts
    return out, info


# ---------------------------------------------------------------- models and statistic
def design(tab, logcells, feats, choices):
    arms = (0, 1, 2) if choices["arm_coding"] == "onehot_all" else (1, 2)
    dummies = np.column_stack([(tab["arm"] == a).astype(float) for a in arms])
    x0 = np.column_stack([dummies, tab["logcpm"], logcells, feats[:, 0], feats[:, 1:4]])
    x1 = np.column_stack([x0, feats[:, 4:]])
    scale = np.ones(x1.shape[1], bool)
    if choices["std_dummies"] == "no":
        scale[: len(arms)] = False
    return x0, x1, scale[: x0.shape[1]], scale


def fit_model(x, y, scale):
    """Standardise on the fitting rows, fit L2 logistic regression (C = 1); returns probability(new x)."""
    from sklearn.linear_model import LogisticRegression

    mu = np.where(scale, x.mean(0), 0.0)
    sd = np.where(scale, x.std(0), 1.0)
    sd[sd == 0] = 1.0
    if len(np.unique(y)) < 2:
        rate = float(np.mean(y))
        return lambda new: np.full(len(new), rate)
    model = LogisticRegression(C=1.0, max_iter=5000).fit((x - mu) / sd, y)
    return lambda new: model.predict_proba((new - mu) / sd)[:, 1]


def oof_scores(designs, y, group, seeds, cfg):
    from sklearn.model_selection import StratifiedGroupKFold

    out = [np.zeros((len(seeds), len(y))) for _ in designs]
    for r, seed in enumerate(seeds):
        folds = StratifiedGroupKFold(cfg["nfold"], shuffle=True, random_state=int(seed))
        for tr, te in folds.split(designs[0][0], y, group):
            for j, (x, scale) in enumerate(designs):
                out[j][r, te] = fit_model(x[tr], y[tr], scale)(x[te])
    return out


def weighted_auc(score, y, w):
    """score (n,), y (n,), w (b, n) row weights -> (b,) AUCs; nan where a class has no weight."""
    pos, neg = score[y == 1], score[y == 0]
    h = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
    wp, wn = w[:, y == 1], w[:, y == 0]
    den = wp.sum(1) * wn.sum(1)
    num = ((wp @ h) * wn).sum(1)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def delta_stat(y, s0, s1, group, nboot, rng, choices):
    if len(np.unique(y)) < 2:
        return {"degenerate": True, "reject": False}
    if choices["oof_agg"] == "mean_score":
        s0, s1 = s0.mean(0, keepdims=True), s1.mean(0, keepdims=True)
    one = np.ones((1, len(y)))
    auc0 = float(np.mean([weighted_auc(s, y, one)[0] for s in s0]))
    auc1 = float(np.mean([weighted_auc(s, y, one)[0] for s in s1]))
    res = {"degenerate": False, "auc_m0": auc0, "auc_m1": auc1, "delta": auc1 - auc0}
    if nboot:
        n_groups = int(group.max()) + 1
        w = rng.multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=nboot)[:, group].astype(
            float
        )
        boot = np.mean(
            [weighted_auc(b, y, w) - weighted_auc(a, y, w) for a, b in zip(s0, s1)], axis=0
        )
        boot = boot[np.isfinite(boot)]
        res["se"] = float(boot.std(ddof=1))
        res["lower_2_5"] = float(np.percentile(boot, 2.5))
        res["boot_used"] = int(len(boot))
        if choices["test"] == "z":
            res["reject"] = bool(
                res["se"] > 0 and res["delta"] / res["se"] > power.z_crit(ALPHA, True)
            )
        else:
            res["reject"] = bool(res["lower_2_5"] > 0)
    return res


# ---------------------------------------------------------------- synthetic worlds on real covariates
def split_halves(tab, rng, choices):
    f1, f2, n1, n2 = [], [], [], []
    for z in tab["cells"]:
        order = rng.permutation(len(z))
        k = len(z) // 2 if choices["half_fit"] == "floor" else (len(z) + 1) // 2
        assert 0 < k < len(z)
        f1.append(z[order[:k]].mean(0))
        f2.append(z[order[k:]].mean(0))
        n1.append(k)
        n2.append(len(z) - k)
    return np.vstack(f1), np.vstack(f2), np.array(n1), np.array(n2)


def fit_m0(tab, y, choices):
    """The real M0 fit on all train rows: the only use of the real outcome in S1b. Returns logit(features)."""
    x0, _, scale0, _ = design(tab, np.log(tab["ncells"]), tab["full"], choices)
    prob = fit_model(x0, y, scale0)

    def logit(logcells, feats):
        p = np.clip(prob(design(tab, logcells, feats, choices)[0]), 1e-12, 1 - 1e-12)
        return np.log(p / (1 - p))

    return logit


def one_sim(world, tab, m0, beta, m, sim, nboot, choices, cfg, calibration=False):
    key = [SEED, WORLD[world], m, sim, int(calibration)]
    rng = np.random.default_rng(key)
    full_cells = np.log(tab["ncells"])
    if world == "growth":
        fit_cells, fit_feats = full_cells, tab["full"]
        eta = m0(full_cells, tab["full"])
    else:
        split_rng = rng if choices["half_split"] == "per_sim" else np.random.default_rng([SEED, m])
        f1, f2, n1, n2 = split_halves(tab, split_rng, choices)
        halves = choices["half_cells_feature"] == "half"
        c1, c2 = (np.log(n1), np.log(n2)) if halves else (full_cells, full_cells)
        fit_cells, fit_feats = c1, f1
        source = "half2" if world == "leak" else choices["planted_m0_half"]
        eta = m0(*{"half1": (c1, f1), "half2": (c2, f2), "full": (full_cells, tab["full"])}[source])
        if world == "planted":
            ref = f2[:, 4] if choices["planted_pc_scale"] == "sim" else tab["full"][:, 4]
            eta = eta + beta * (f2[:, 4] - ref.mean()) / (ref.std() or 1.0)
    y = (rng.random(len(eta)) < 1 / (1 + np.exp(-eta))).astype(int)
    x0, x1, scale0, scale1 = design(tab, fit_cells, fit_feats, choices)
    if len(np.unique(y)) < 2:
        return {"degenerate": True, "reject": False}
    s0, s1 = oof_scores(
        [(x0, scale0), (x1, scale1)], y, tab["group"], rng.integers(0, 2**31 - 1, cfg["nrep"]), cfg
    )
    return delta_stat(y, s0, s1, tab["group"], nboot, rng, choices)


def run_world(world, tab, m0, beta, m, choices, cfg):
    res = [
        one_sim(world, tab, m0, beta, m, s, cfg["nboot"], choices, cfg) for s in range(cfg["nsim"])
    ]
    delta = [r["delta"] for r in res if not r["degenerate"]]
    return {
        "sims": len(res),
        "degenerate": len(res) - len(delta),
        "mean_delta": float(np.mean(delta)) if delta else None,
        "sd_delta": float(np.std(delta, ddof=1)) if len(delta) > 1 else None,
        "reject_share": float(np.mean([r["reject"] for r in res])),
    }


def calibrate_beta(tab, m0, choices, cfg, simulate=one_sim, m=5):
    """Amendment 2: go up the grid until the mean delta AUC passes the target, then bisect between the two
    bracketing values. A value within the tolerance is taken at once. The same calibration seeds at every beta."""
    table = []

    def mean_at(beta):
        res = [
            simulate("planted", tab, m0, beta, m, s, 0, choices, cfg, calibration=True)
            for s in range(choices["beta_nsim"])
        ]
        delta = [r["delta"] for r in res if not r["degenerate"]]
        mean = float(np.mean(delta)) if delta else None
        table.append({"beta": float(beta), "mean_delta": mean})
        if mean is None:
            raise Stop("beta calibration has no usable simulation", {"calibration": table})
        return mean

    def close(mean):
        return abs(mean - TARGET_DELTA) <= choices["beta_tol"]

    low = high = None
    for beta in sorted(choices["beta_grid"]):
        mean = mean_at(beta)
        if close(mean):
            return float(beta), table
        if mean > TARGET_DELTA:
            high = beta
            break
        low = beta
    if low is None or high is None:
        raise Stop("the beta target is not bracketed by the grid", {"calibration": table})
    for _ in range(cfg["beta_steps"]):
        mid = (low + high) / 2
        mean = mean_at(mid)
        if close(mean):
            return float(mid), table
        low, high = (mid, high) if mean < TARGET_DELTA else (low, mid)
    raise Stop("the bisection steps did not reach the beta tolerance", {"calibration": table})


# ---------------------------------------------------------------- decision rules (pure)
def choose_k(checks):
    """Amendment 2. checks = {k: readout_checks(...)} at one m. Admissible: 30 per side and validity. Among
    those, the minority share closest to 0.5 (largest minority count); ties go to the smaller k. None if none."""
    ok = [k for k in KS if checks[k]["gate_30_per_side"] and checks[k]["validity"]]
    if not ok:
        return None
    return min(ok, key=lambda k: (-min(checks[k]["y1"], checks[k]["y0"]), k))


def readout_checks(n, positive, k, f):
    expected = sum(
        math.comb(N_DAUGHTERS, j) * f**j * (1 - f) ** (N_DAUGHTERS - j)
        for j in range(N_DAUGHTERS - k + 1, N_DAUGHTERS + 1)
    )
    absent = (n - positive) / n if n else 0.0
    return {
        "rows": n,
        "y1": positive,
        "y0": n - positive,
        "gate_30_per_side": bool(min(positive, n - positive) >= power.MIN_SIDE),
        "expected_false_absent": expected,
        "absent_share": absent,
        "validity": bool(n and absent >= 2 * expected),
    }


def harm_decision(growth, leak, planted, unexplained, k_by_m, choices, cfg):
    """growth/leak/planted: {m: run_world summary} for the m that have a k (at least one has)."""
    fpr, have3, have5 = cfg["fpr_max"], k_by_m[3] is not None, k_by_m[5] is not None
    assert have3 or have5
    if any(leak[m]["mean_delta"] is None for m in MS if k_by_m[m] is not None):
        raise Stop("leak world has no usable simulation")
    crit = dict.fromkeys(("1_growth_fpr_m3", "2_leak_m3", "3_power_drop_m3"))  # None: not evaluated
    if have3:
        leak3 = leak[3]["mean_delta"]
        crit["1_growth_fpr_m3"] = bool(growth[3]["reject_share"] > fpr)
        crit["2_leak_m3"] = bool(
            leak3 > cfg["leak_max"]
            or (have5 and leak3 - leak[5]["mean_delta"] > cfg["leak_excess"])
            or leak[3]["reject_share"] > fpr
        )
    if have3 and have5:
        crit["3_power_drop_m3"] = bool(
            planted[3]["reject_share"] < planted[5]["reject_share"] - cfg["power_drop"]
        )
    crit["4_unexplained_zero_reads"] = bool(
        unexplained is not None and unexplained > cfg["unexplained_max"]
    )
    crit["5_no_admissible_k_m3"] = not have3
    if not have5:  # amendment 3: m stays 3, and whatever would move it to 5 stops S1
        stop = any(v for v in crit.values())
        return {
            "criteria": crit,
            "rule_m": 3,
            "m5_fails_1_or_2": None,
            "s1_stops": stop,
            "stop_reason": "m = 5 has no admissible k and a criterion that would move to m = 5 fired"
            if stop
            else None,
        }
    m = 5 if any(crit.values()) else 3
    m5_fails = bool(
        growth[5]["reject_share"] > fpr
        or leak[5]["mean_delta"] > cfg["leak_max"]
        or leak[5]["reject_share"] > fpr
    )
    stop = m5_fails and (m == 5 or choices["stop_rule"] == "whenever_m5_fails")
    return {
        "criteria": crit,
        "rule_m": m,
        "m5_fails_1_or_2": m5_fails,
        "s1_stops": stop,
        "stop_reason": "m = 5 fails criterion 1 or 2: the test is not interpretable on this design"
        if stop
        else None,
    }


# ---------------------------------------------------------------- stages
def stage_step0(ctx):
    data = ctx["data"]
    arms, zero = {}, collections.Counter()
    f_count = {m: collections.Counter() for m in MS}
    for arm in ARMS:
        n = collections.Counter(data.calls(arm)["unit"])
        reads, _, windows = data.week4(arm)
        numbered = data.numbered(arm)
        for u in sorted(n, key=lambda x: int(x[1:])):
            if u not in reads:
                zero["unmatched_clone_arms"] += 1
                continue
            for m in MS:
                if n[u] >= m:
                    f_count[m]["clone_arms"] += 1
                    cell = (
                        ("unnumbered_zero" if reads[u] == 0 else "unnumbered_nonzero")
                        + "__"
                        + ("numbered_nonzero" if u in numbered else "numbered_zero")
                    )
                    f_count[m][cell] += 1
            if 3 <= n[u] <= 4 and reads[u] == 0:
                in_numbered = u in numbered
                near = any(within(data.seq70[u], w) for w in windows)
                zero["n"] += 1
                zero["with_numbered_reads"] += in_numbered
                zero["with_near_sequence"] += near
                zero["explained_by_neither"] += not (in_numbered or near)
        arms[arm] = {
            "daughters": ["d1", "d2", "d3"],
            "numbered_week4_files": len(data.arch.plan["numbered"][arm]),
            "train_clones_with_assigned_cell": len(n),
            "train_assigned_cells": int(sum(n.values())),
        }
    f = {}
    for m, c in f_count.items():
        total = c["clone_arms"]
        zeros = c["unnumbered_zero__numbered_nonzero"] + c["unnumbered_zero__numbered_zero"]
        f[str(m)] = {
            "clone_arms": total,
            "zero_unnumbered": zeros,
            "f": zeros / total if total else None,
            "agreement": {k: v for k, v in c.items() if k != "clone_arms"},
        }
    keys = (
        "n",
        "with_numbered_reads",
        "with_near_sequence",
        "explained_by_neither",
        "unmatched_clone_arms",
    )
    check = {k: int(zero[k]) for k in keys}
    check["unexplained_share"] = check["explained_by_neither"] / check["n"] if check["n"] else None
    return {
        "train_units_in_map": len(data.train_units),
        "arms": arms,
        "zero_read_check_3_4_cells": check,
        "false_zero_rate": f,
    }


def stage_s1a(ctx):
    data, step0 = ctx["data"], ctx["prior"]["step0"]
    res = {"readout": {}, "k_by_m": {}}
    for m in MS:
        f = step0["false_zero_rate"][str(m)]["f"]
        if f is None:
            raise Stop("no clone-arm to estimate the false-zero rate", res)
        rows = unit_rows(data, m)
        checks = {k: readout_checks(len(rows), int(outcome(data, rows, k).sum()), k, f) for k in KS}
        res["readout"][str(m)] = {str(k): c for k, c in checks.items()}
        res["k_by_m"][str(m)] = choose_k(checks)
    if all(k is None for k in res["k_by_m"].values()):
        raise Stop("no admissible k at either m: readout gate or validity fails", res)
    return res


def stage_s1b(ctx):
    data, choices, cfg = ctx["data"], ctx["choices"], ctx["cfg"]
    k_by_m = {m: ctx["prior"]["s1a"]["k_by_m"][str(m)] for m in MS}
    ms = tuple(m for m in MS if k_by_m[m] is not None)
    beta_m = 5 if k_by_m[5] is not None else 3  # amendment 3
    gate = ctx["gate"]
    gate.k = k_by_m
    tables, info = feature_tables(data, gate, ctx["lists"], choices, cfg, ctx["tools"], ms)
    m0 = {}
    for m in ms:
        rows, tab = tables[m]
        y = outcome(data, rows, k_by_m[m])
        if len(np.unique(y)) < 2:
            raise Stop("one outcome class only on train")
        m0[m] = fit_m0(tab, y, choices)
    res = {
        "k_by_m": k_by_m,
        "expression": info,
        "rows": {str(m): len(tables[m][0]) for m in ms},
        "worlds": {},
    }
    out = {}
    for world in ("growth", "leak"):
        out[world] = {m: run_world(world, tables[m][1], m0[m], 0.0, m, choices, cfg) for m in ms}
        res["worlds"][world] = {str(m): v for m, v in out[world].items()}
        ctx["log"]("world done: " + world)
    try:
        beta, calibration = calibrate_beta(tables[beta_m][1], m0[beta_m], choices, cfg, m=beta_m)
    except Stop as s:
        raise Stop(s.reason, dict(res, **s.info)) from None
    ctx["log"]("beta calibrated")
    out["planted"] = {
        m: run_world("planted", tables[m][1], m0[m], beta, m, choices, cfg) for m in ms
    }
    res["worlds"]["planted"] = {str(m): v for m, v in out["planted"].items()}
    res["beta"], res["calibration"], res["beta_world_m"] = beta, calibration, beta_m
    unexplained = ctx["prior"]["step0"]["zero_read_check_3_4_cells"]["unexplained_share"]
    res["decision"] = harm_decision(
        out["growth"], out["leak"], out["planted"], unexplained, k_by_m, choices, cfg
    )
    if res["decision"]["s1_stops"]:
        raise Stop(res["decision"]["stop_reason"], res)
    return res


def stage_s1c(ctx):
    data, choices, cfg, args = ctx["data"], ctx["choices"], ctx["cfg"], ctx["args"]
    s1a, s1b = ctx["prior"]["s1a"], ctx["prior"]["s1b"]
    m, k = args.m, args.k
    if m != s1b["decision"]["rule_m"] or k != s1a["k_by_m"][str(m)]:
        raise Refuse("--m / --k differ from the S1a and S1b results")
    check = s1a["readout"][str(m)][str(k)]
    if not check["gate_30_per_side"]:
        raise Stop(
            "readout gate: fewer than 30 clone-arms on a side at the frozen m", {"readout": check}
        )
    if not check["validity"]:
        raise Stop(
            "readout validity: absence not distinguishable from instrument dropout",
            {"readout": check},
        )
    gate = ctx["gate"]
    gate.k = {m: k}
    tables, info = feature_tables(data, gate, ctx["lists"], choices, cfg, ctx["tools"], (m,))
    rows, tab = tables[m]
    y = outcome(data, rows, k)
    assert len(y) == check["rows"] and int(y.sum()) == check["y1"], "readout differs from S1a"
    x0, x1, scale0, scale1 = design(tab, np.log(tab["ncells"]), tab["full"], choices)
    s0, s1 = oof_scores(
        [(x0, scale0), (x1, scale1)], y, tab["group"], [SEED + r for r in range(cfg["nrep"])], cfg
    )
    stat = delta_stat(y, s0, s1, tab["group"], cfg["nboot"], np.random.default_rng(SEED), choices)
    res = {
        "m": m,
        "k": k,
        "rows": len(y),
        "clones": int(tab["group"].max()) + 1,
        "y1": int(y.sum()),
        "expression": info,
        "fit": stat,
        "look_n": args.look_n,
        "power": None,
    }
    if args.look_n and stat.get("se"):
        se_look = stat["se"] * math.sqrt(len(y) / args.look_n)
        p = power.z_power(SHRINK * stat["delta"], se_look, ALPHA, True)
        res["power"] = {
            "effect": SHRINK * stat["delta"],
            "se_look": se_look,
            "power": p,
            "at_least_0_8": bool(p >= power.MIN_POWER),
        }
    return res


RUNNERS = {"step0": stage_step0, "s1a": stage_s1a, "s1b": stage_s1b, "s1c": stage_s1c}
NEEDS = {"step0": (), "s1a": ("step0",), "s1b": ("step0", "s1a"), "s1c": ("step0", "s1a", "s1b")}


# ---------------------------------------------------------------- driver
def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return round(float(x), 6) if math.isfinite(x) else None
    return x


def write_json(out_dir, stage, obj):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stage + ".json"), "x", encoding="utf-8", newline="\n") as f:
        json.dump(clean(obj), f, indent=1, sort_keys=True)
        f.write("\n")


def parse_args(argv):
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage", nargs="+", help="step0 s1a s1b (comma or space separated), or s1c alone"
    )
    p.add_argument("--m", type=int, choices=MS)
    p.add_argument("--k", type=int, choices=KS)
    p.add_argument(
        "--look-n", type=int, help="clone-arms of the look set at the frozen m (for power)"
    )
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--fetch-lists", action="store_true", help="download and check the cycling list")
    p.add_argument("--out", help="selftest only: write a pass report to this new file")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--tmp")
    args = p.parse_args(argv)
    if args.stage:
        args.stage = [s for part in args.stage for s in part.split(",") if s]
    return args


def check_request(args, out_dir):
    stages = args.stage
    if (
        not stages
        or any(s not in STAGES for s in stages)
        or stages != sorted(set(stages), key=STAGES.index)
    ):
        raise Refuse("--stage takes step0, s1a, s1b in order, or s1c alone")
    if "s1c" in stages:
        if len(stages) > 1:
            raise Refuse("s1c runs alone, after m and k are logged")
        if args.m is None or args.k is None:
            raise Refuse("s1c needs --m and --k")
    prior = {}
    for stage in STAGES:
        path = os.path.join(out_dir, stage + ".json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                prior[stage] = json.load(f)
    for stage in stages:
        if stage in prior:
            raise Refuse("a result file for %s already exists" % stage)
        for need in NEEDS[stage]:
            if need not in stages and prior.get(need, {}).get("status") != "ok":
                raise Refuse("%s needs a committed %s result with status ok" % (stage, need))
    return prior


def versions():
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def run_stages(
    args, choices, cfg, raw, out_dir, lists, tools, log=lambda s: print(s, flush=True), gate=None
):
    prior = check_request(args, out_dir)
    ctx = {
        "choices": choices,
        "cfg": cfg,
        "prior": prior,
        "lists": lists,
        "tools": tools,
        "log": log,
        "args": args,
        "gate": gate or Gate(),
    }
    meta = {
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "choices": choices,
        "settings": cfg,
        "versions": versions(),
    }
    data = None
    try:
        for stage in args.stage:
            try:
                if data is None:
                    data = ctx["data"] = Data(raw, choices)
                res = dict(RUNNERS[stage](ctx), status="ok")
            except Stop as s:
                res = dict(s.info, status="stop: " + s.reason)
            res.update(meta, stage=stage)
            write_json(out_dir, stage, res)
            prior[stage] = clean(res)
            log("%s: %s" % (stage, res["status"]))
            if res["status"] != "ok":
                break
    finally:
        if data is not None:
            data.arch.close()
    return prior, data


def real_run(args):
    check_choices(CHOICES)
    check_request(args, OUT)
    warnings.filterwarnings("ignore")
    lists = cycle_lists(CHOICES)  # first, so that a dead link stops before any data file is read
    print("cycling list checked", flush=True)
    scanpy_check(CHOICES)
    print("synthetic scoring check passed", flush=True)
    verify_downloads(RAW)
    print("downloads verified", flush=True)
    run_stages(args, CHOICES, dict(FIXED), RAW, OUT, lists, SCANPY)


def fetch_lists_only():
    """Download and check the cycling list; counts only."""
    check_choices(CHOICES)
    first, second = cycle_lists(CHOICES)
    counts = {"lines": len(first) + len(second), "s": len(first), "g2m": len(second)}
    print(
        "cycling list fetched and checked: %d lines, S %d, G2M %d" % tuple(counts.values()),
        flush=True,
    )
    return counts


# ---------------------------------------------------------------- selftest (synthetic data only)
TEST_CHOICES = dict(
    CHOICES,  # amendments 1-3, with a placeholder list pin and a short beta search
    cycle_url="unused",
    cycle_hash="sha256:" + "0" * 64,
    cycle_member="unused_member",
    cycle_s_count=1,
    cycle_g2m_count=1,
    cycle_total_count=2,
    beta_grid=[0.25, 1.0, 2.0],
    beta_nsim=2,
    beta_tol=10.0,
)
# Small settings; the harm thresholds are opened so the end-to-end run reaches s1c (they are tested apart).
TEST_CFG = dict(
    FIXED,
    nsim=3,
    nrep=2,
    nboot=40,
    n_hvg=40,
    fpr_max=1.0,
    leak_max=9.0,
    leak_excess=9.0,
    power_drop=9.0,
    unexplained_max=1.0,
)
FAKE = ("zzqa", "zzqb", "zzqc")
SYN_LISTS = (["CYQ%d" % i for i in range(5)] + ["ABSENTQ"], ["CYQ%d" % i for i in range(5, 10)])


@contextlib.contextmanager
def captured(sink):
    """Everything written to the process's stdout and stderr (file descriptors too) goes into sink."""
    sys.stdout.flush()
    sys.stderr.flush()
    with tempfile.TemporaryFile(dir=sink["dir"]) as f:
        saved = os.dup(1), os.dup(2)
        streams = sys.stdout, sys.stderr
        text = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
        try:
            os.dup2(f.fileno(), 1)
            os.dup2(f.fileno(), 2)
            sys.stdout = sys.stderr = text
            yield
        finally:
            text.flush()
            sys.stdout, sys.stderr = streams
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            os.close(saved[0])
            os.close(saved[1])
            f.seek(0)
            sink["text"] = f.read().decode(errors="replace") + text.buffer.getvalue().decode(
                errors="replace"
            )


def synth(folder, variant=None, drop=()):
    """Small archives in the real name format, keyed by IDs of the committed seal map. variant: None;
    "nontrain" (week-8 rows, week-4 expression and week-4 count rows of non-train units changed); "train"
    (train week-8 rows changed); "absent" (every week-8 count empty); "dup8" (one train row twice in one
    week-8 file); "nomt" (no mitochondrial-prefix gene)."""
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(1)
    mut = np.random.default_rng(2)
    ids = sorted(seal_ids(), key=lambda x: int(x[1:]))
    extra = ["L%d" % (900000 + i) for i in range(60)]
    is_train = {u: partitions.partition_of(DS, u) == "train" for u in ids}
    seq = {u: "".join(rng.choice(list("ACGT"), 70)) for u in ids + extra}
    with open(os.path.join(folder, REF), "w", newline="\n") as f:
        f.write("id,name,read,pattern,sequence,feature_type\n")
        for u in ids + extra:
            f.write("%s,n,R2,p,%s,Custom\n" % (u, seq[u]))
    rows = ids + extra
    prefix = ["".join(rng.choice(list("ACGT"), 16)) for _ in rows]
    mito = ["XQ1", "XQ2"] if variant == "nomt" else ["MT-Q1", "MT-Q2"]
    genes = ["GQ%d" % i for i in range(80)] + mito + ["CYQ%d" % i for i in range(10)]
    members = {}
    for a, (arm, lab) in enumerate(zip(ARMS, FAKE)):
        n_cells = {u: int(rng.integers(1, 9)) for u in rows if rng.random() < 0.6}
        owners = [u for u, n in n_cells.items() for _ in range(n)] + [None] * 40
        entries = []
        for c, u in enumerate(owners, 1):
            expr = rng.poisson(0.7, len(genes))
            expr[0] += 1
            if variant == "nontrain" and u is not None and u in is_train and not is_train[u]:
                expr = expr + mut.poisson(3.0, len(genes))
            if u is not None:
                entries.append((len(genes) + rows.index(u) + 1, c, int(rng.integers(4, 20))))
            entries.extend((g + 1, c, int(v)) for g, v in enumerate(expr) if v > 0)
        feats = ["g%d\t%s\tGene Expression" % (i, g) for i, g in enumerate(genes)]
        feats += ["%s\tn\tCustom" % u for u in rows]
        mtx = ["%%MatrixMarket", "%d %d %d" % (len(feats), len(owners), len(entries))]
        mtx += ["%d %d %d" % e for e in entries]
        for what, lines in (
            ("features.tsv", feats),
            ("matrix.mtx", mtx),
            ("barcodes.tsv", ["c%d" % i for i in range(len(owners))]),
        ):
            members["%s_s_%s_wk_filtered_%s.gz" % (GSM[arm], lab, what)] = gzip.compress(
                ("\n".join(lines) + "\n").encode(), mtime=0
            )
    for g in range(32, 41):  # week-8 single-cell members: unreadable on purpose
        members["GSM80272%d_s_x_filtered_matrix.mtx.gz" % g] = b"must never be opened"
    with tarfile.open(os.path.join(folder, TAR), "w") as tar:
        for name, blob in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(blob)
            tar.addfile(info, io.BytesIO(blob))

    files = {}

    def table(counts):
        lines = ["%s%s\t%d" % (p, seq[u], counts[u]) for p, u in zip(prefix, rows)]
        return ("\n".join(lines) + "\n").encode()

    def week4_rows(counts):
        """The written week-4 table: under "nontrain" the sealed units' rows get other counts."""
        if variant != "nontrain":
            return table(counts)
        changed = {
            u: int(mut.integers(0, 5000)) if u in is_train and not is_train[u] else counts[u]
            for u in rows
        }
        return table(changed)

    s_no = 0

    def add(label, suffix, blob):
        nonlocal s_no
        s_no += 1
        files["starcode/sc_output_counts_QQ000_%s%s_S%d.txt" % (label, suffix, s_no)] = blob

    for a, lab in enumerate(FAKE):
        base = {u: int(rng.integers(1, 400)) if rng.random() > 0.15 else 0 for u in rows}
        add(lab, "_gDNA", week4_rows(base))
        add(lab, "_10xcDNA", b"must never be opened")
        for i, suffix in enumerate(("_1_gDNA", "_1_gDNA_run3", "_2_gDNA_run3")):
            add(lab, suffix, week4_rows({u: int(rng.integers(0, 3)) for u in rows}))
        for y, other in enumerate(FAKE):
            counts = {}
            for u in rows:
                counts[u] = (
                    int(rng.integers(1, 50)) if rng.random() < 0.25 + 0.5 * (base[u] > 150) else 0
                )
                new = int(mut.integers(0, 99))
                changes = variant in ("nontrain", "train")
                if changes and u in is_train and (variant == "nontrain") == (not is_train[u]):
                    counts[u] = new if variant == "nontrain" else (0 if counts[u] else 7)
                if variant == "absent":
                    counts[u] = 0
            blob = table(counts)
            if variant == "dup8" and a == 0 and y == 0:
                twice = next(i for i, u in enumerate(rows) if is_train.get(u))
                blob += blob.splitlines(keepends=True)[twice]
            add(lab + "to" + other, "_gDNA", blob)
            add(lab + "to" + other, "_1_gDNA", b"must never be opened")
            add(lab + "to" + other, "_10xcDNA", b"must never be opened")
    add("startsample", "_1_gDNA", b"must never be opened")
    add("startsample1", "_gDNA", b"must never be opened")
    files["starcode/combined_counts.txt"] = b"must never be opened"
    files["__MACOSX/starcode/._sc_output_counts_QQ000_zzqa_gDNA_S1.txt"] = b"must never be opened"
    with zipfile.ZipFile(os.path.join(folder, ZIP), "w") as z:
        for name, blob in files.items():
            if not any(d in name for d in drop):
                z.writestr(name, blob)
    return folder


def run_synth(raw, out, stages, lists=SYN_LISTS, choices=TEST_CHOICES, cfg=TEST_CFG, extra=()):
    gate = Gate()
    args = parse_args(["--stage", stages, *extra])
    prior, data = run_stages(
        args, choices, cfg, raw, out, lists, SCANPY, log=lambda s: None, gate=gate
    )
    return prior, data, gate


def read_all(folder):
    return {n: open(os.path.join(folder, n), "rb").read() for n in sorted(os.listdir(folder))}


def expect(exc, fn):
    try:
        fn()
    except exc as e:
        return str(e)
    raise AssertionError("expected " + exc.__name__)


def synth_table(n, state_signal, seed):
    rng = np.random.default_rng(seed)
    cells = []
    for _ in range(n):
        k = int(rng.integers(5, 15))
        centre = rng.normal(0, 1, 9)
        cells.append(centre + state_signal * rng.normal(0, 0.5, (k, 9)))
    arm = rng.integers(0, 3, n)
    return make_table(arm, ["L%d" % i for i in range(n)], rng.normal(0, 1, n), cells)


def selftest(tmp, report=None, fetch=False):
    t0 = time.time()
    done = []

    def ok(msg):
        done.append(msg)
        print("PASS %s (%.1f s)" % (msg, time.time() - t0), flush=True)

    warnings.filterwarnings("ignore")
    root = tempfile.mkdtemp(prefix="qs6c2_selftest_", dir=tmp)
    check_choices(TEST_CHOICES)
    expect(Refuse, lambda: check_choices(dict(TEST_CHOICES, half_fit=None)))
    expect(Refuse, lambda: check_choices(dict(TEST_CHOICES, test="other")))
    if any(v is None for v in CHOICES.values()):
        expect(Refuse, lambda: real_run(parse_args(["--stage", "step0"])))
    assert set(CHOICES) == set(TEST_CHOICES)
    ok("open or unknown choices refuse the run")
    scanpy_check(CHOICES)
    ok("the real run's synthetic scoring and HVG check passes with scanpy")

    # order and arguments
    empty = os.path.join(root, "empty")
    for argv in (
        ["--stage", "s1c"],
        ["--stage", "s1c", "--m", "3"],
        ["--stage", "s1c", "--k", "2"],
    ):
        assert "needs --m and --k" in expect(
            Refuse, lambda a=argv: check_request(parse_args(a), empty)
        )
    expect(
        Refuse, lambda: check_request(parse_args(["--stage", "s1c", "--m", "3", "--k", "2"]), empty)
    )
    expect(Refuse, lambda: check_request(parse_args(["--stage", "s1b"]), empty))
    expect(Refuse, lambda: check_request(parse_args(["--stage", "s1b,s1a"]), empty))
    expect(
        Refuse,
        lambda: check_request(parse_args(["--stage", "s1b,s1c", "--m", "3", "--k", "2"]), empty),
    )
    ok("s1c refuses without --m/--k and without earlier results; stage order enforced")

    # end to end, order of reads, allow-list, names
    raw = synth(os.path.join(root, "raw"))
    prior, data, gate = run_synth(raw, os.path.join(root, "early"), "step0,s1a")
    assert gate.expression_reads == 0 and gate.k is None
    expect(RuntimeError, lambda: data.expression(Gate()))
    ok("step0 and s1a read no expression; expression refuses before k")
    out_a = os.path.join(root, "out_a")
    heard = {"dir": root}
    with captured(heard):
        prior, data, gate = run_synth(raw, out_a, "step0,s1a,s1b")
    said = heard["text"]
    assert [prior[s]["status"] for s in ("step0", "s1a", "s1b")] == ["ok"] * 3, [
        p["status"] for p in prior.values()
    ]
    assert gate.expression_reads == 1
    m = prior["s1b"]["decision"]["rule_m"]
    k = prior["s1a"]["k_by_m"][str(m)]
    prior, data_c, _ = run_synth(
        raw, out_a, "s1c", extra=("--m", str(m), "--k", str(k), "--look-n", "90")
    )
    assert prior["s1c"]["status"] == "ok" and prior["s1c"]["power"] is not None, prior["s1c"][
        "status"
    ]
    for used in (data, data_c):
        opened = used.arch.opened
        assert opened <= used.arch.allow_tar | used.arch.allow_zip
        assert not any(
            "10xcDNA" in n or "startsample" in n or "combined" in n or "MACOSX" in n for n in opened
        )
        assert not any(re.search(r"to%s_\d+_" % x, n) for n in opened for x in FAKE)
        assert not any("GSM80272%d" % g in n for n in opened for g in range(32, 41))
    expect(RuntimeError, lambda: data.arch.count_file("starcode/combined_counts.txt"))
    for blob in read_all(out_a).values():
        got = json.loads(blob)["versions"]
        assert got == versions() and got["python"] and all(got[p] for p in PACKAGES)
    text = b"".join(read_all(out_a).values()).decode()
    assert not any(
        w in text for w in FAKE + ("CYQ", "MT-Q", "GQ1", "starcode/", "startsample", ".txt")
    )
    assert not re.search(r"\bL\d+\b", text)
    assert not any(w in said for w in ("CYQ", "MT-Q", "GQ1", "ABSENTQ")), (
        "a gene name reached the log"
    )
    ok(
        "end to end step0 to s1c with scanpy; versions in every output; allow-list held; no archive name, gene "
        "name or clone ID in "
        "the outputs, and no gene name on stdout or stderr from step0 to s1b"
    )

    # leak test and its positive control
    out_b, out_c = os.path.join(root, "out_b"), os.path.join(root, "out_c")
    for variant, out in (("nontrain", out_b), ("train", out_c)):
        alt = synth(os.path.join(root, "raw_" + variant), variant)
        assert (
            open(os.path.join(alt, ZIP), "rb").read() != open(os.path.join(raw, ZIP), "rb").read()
        )
        run_synth(alt, out, "step0,s1a,s1b")
    base = read_all(out_a)
    base.pop("s1c.json")
    got = read_all(out_b)
    s1c_args = ("--m", str(m), "--k", str(k), "--look-n", "90")
    run_synth(os.path.join(root, "raw_nontrain"), out_b, "s1c", extra=s1c_args)
    assert got == base and read_all(out_b) == read_all(out_a)
    assert read_all(out_c)["s1a.json"] != base["s1a.json"]
    leaky = dict(TEST_CHOICES, cpm_total="all_rows")
    for name, out in (("raw", "out_all_a"), ("raw_nontrain", "out_all_b")):
        run_synth(os.path.join(root, name), os.path.join(root, out), "step0,s1a,s1b", choices=leaky)
    assert (
        read_all(os.path.join(root, "out_all_a"))["s1b.json"]
        != read_all(os.path.join(root, "out_all_b"))["s1b.json"]
    ), "the week-4 count change is not visible even with every row in the denominator"
    ok(
        "leak test: changed non-train week-8 rows, week-4 expression and week-4 count rows leave all outputs "
        "byte-identical; a train change does not; with every row in the denominator the count change shows"
    )

    # worlds on synthetic covariates (tolerances fixed here: growth 0.02, planted recovery 0.03)
    cfg = dict(FIXED, nsim=24, nrep=2, nboot=0)
    tab = synth_table(150, 1.0, 7)
    y = (
        np.random.default_rng(8).random(150)
        < 1 / (1 + np.exp(-(tab["logcpm"] + tab["full"][:, 0])))
    ).astype(int)
    m0 = fit_m0(tab, y, TEST_CHOICES)
    growth = [
        one_sim("growth", tab, m0, 0.0, 5, s, 0, TEST_CHOICES, cfg)["delta"] for s in range(24)
    ]
    assert abs(np.mean(growth)) <= 0.02, np.mean(growth)
    ok("growth-only world: mean delta AUC %.4f (limit 0.02)" % np.mean(growth))
    ch = dict(
        TEST_CHOICES, beta_grid=CHOICES["beta_grid"], beta_tol=CHOICES["beta_tol"], beta_nsim=12
    )
    beta, _ = calibrate_beta(tab, m0, ch, cfg)
    planted = [one_sim("planted", tab, m0, beta, 5, s, 0, ch, cfg)["delta"] for s in range(24)]
    assert beta > 0 and abs(np.mean(planted) - TARGET_DELTA) <= 0.03, (beta, np.mean(planted))
    ok(
        "planted world: beta %.2f, mean delta AUC %.4f on fresh seeds (target 0.06 +/- 0.03)"
        % (beta, np.mean(planted))
    )

    # statistic against sklearn
    from sklearn.metrics import roc_auc_score

    r = np.random.default_rng(3)
    s, lab, w = (
        np.round(r.random(60), 1),
        r.integers(0, 2, 60),
        r.integers(0, 3, (5, 60)).astype(float),
    )
    for row, value in zip(w, weighted_auc(s, lab, w)):
        assert abs(value - roc_auc_score(lab, s, sample_weight=row)) < 1e-9
    yes = 0
    for trial in range(120):
        a = bytes(r.choice(list(b"ACGT"), 70).tolist())
        b = bytearray(a)
        for _ in range(trial % 15):
            op, at = int(r.integers(3)), int(r.integers(len(b)))
            if op == 0:
                b[at] = b"ACGT"[int(r.integers(4))]
            elif op == 1:
                del b[at]
            else:
                b.insert(at, b"ACGT"[int(r.integers(4))])
        b = (bytes(b) + bytes(r.choice(list(b"ACGT"), 70).tolist()))[:70]
        prev = list(range(71))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j - 1] + (ca != cb), prev[j] + 1, cur[j - 1] + 1))
            prev = cur
        assert within(a, b) == (prev[-1] <= 8), trial
        yes += prev[-1] <= 8
    assert 0 < yes < 120
    ok("weighted AUC equals sklearn; banded distance equals a full DP on 120 synthetic pairs")

    # the list: one member of a pinned zip (synthetic names); nothing else in the zip is read
    box = os.path.join(root, "list")
    os.makedirs(box)

    def make_zip(name, lines):
        path = os.path.join(box, name)
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("other_matrix.txt", "must never be read")
            z.writestr("list_q.txt", "\n".join(lines) + "\n")
        return path

    def pins_for(path, algorithm="sha256", **change):
        with open(path, "rb") as f:
            digest = hashlib.new(algorithm, f.read()).hexdigest()
        base = dict(TEST_CHOICES, cycle_hash=algorithm + ":" + digest, cycle_member="list_q.txt")
        return dict(base, cycle_s_count=43, cycle_g2m_count=54, cycle_total_count=97, **change)

    def served(source):
        return lambda url, path: shutil.copyfile(source, path)

    good = make_zip("good.zip", ["SYNQ%d" % i for i in range(97)])
    read, opener = [], zipfile.ZipFile.open

    def spy(self, name, *a, **kw):
        read.append(getattr(name, "filename", name))
        return opener(self, name, *a, **kw)

    zipfile.ZipFile.open = spy
    try:
        for algorithm in ("sha256", "md5"):
            target = os.path.join(box, "got_%s.zip" % algorithm)
            first, second = cycle_lists(pins_for(good, algorithm), path=target, fetch=served(good))
            assert (len(first), len(second), first[-1], second[0]) == (43, 54, "SYNQ42", "SYNQ43")
    finally:
        zipfile.ZipFile.open = opener
    assert read == ["list_q.txt", "list_q.txt"], read

    def never(url, path):
        raise AssertionError("a checked file was fetched again")

    cycle_lists(pins_for(good), path=os.path.join(box, "got_sha256.zip"), fetch=never)

    def dead(url, path):
        raise OSError("SYNQ0")

    def refused(want, choices, source=None, fetch=None):
        target = os.path.join(box, "new_%d.zip" % len(os.listdir(box)))
        said_ = expect(
            Refuse, lambda: cycle_lists(choices, path=target, fetch=fetch or served(source))
        )
        assert want in said_ and "SYNQ" not in said_, said_

    refused("checksum mismatch", dict(pins_for(good), cycle_hash="sha256:" + "0" * 64), good)
    refused("member cannot be read", pins_for(good, cycle_member="absent.txt"), good)
    refused("download failed", pins_for(good), fetch=dead)
    for n in (96, 98):
        other = make_zip("n%d.zip" % n, ["SYNQ%d" % i for i in range(n)])
        refused("not exactly 97", pins_for(other), other)
    blank = make_zip("blank.zip", ["SYNQ%d" % i for i in range(97)] + ["", "  "])
    assert (
        len(cycle_lists(pins_for(blank), path=os.path.join(box, "b.zip"), fetch=served(blank))[1])
        == 54
    )
    for change in ({"cycle_g2m_count": 53}, {"cycle_hash": "nohash"}, {"cycle_member": ""}):
        expect(Refuse, lambda c=change: check_choices(dict(pins_for(good), **c)))
    ok(
        "list: one member of a checksum-pinned zip; wrong checksum, member, line count or dead link refused"
    )

    # every stop
    names = zipfile.ZipFile(os.path.join(raw, ZIP)).namelist()
    tnames = tarfile.open(os.path.join(raw, TAR)).getnames()
    plan = lambda z=names, t=tnames: plan_members(t, z, TEST_CHOICES)
    plan()
    cut = lambda *p: [n for n in names if not any(x in n for x in p)]
    assert "no second-round" in expect(Stop, lambda: plan(cut("zzqato", "zzqbto", "zzqcto")))
    assert "first-round arm name" in expect(
        Stop, lambda: plan(t=[n.replace("zzqa", "other") for n in tnames])
    )
    assert "three daughters" in expect(Stop, lambda: plan(cut("zzqatozzqb_")))
    assert "lacks" in expect(
        Stop, lambda: plan([n for n in names if not re.search(r"zzqatozzqb_gDNA", n)])
    )
    assert "week-4 unnumbered" in expect(Stop, lambda: plan(cut("_zzqa_gDNA")))
    assert "single-cell" in expect(
        Stop, lambda: plan(t=[n for n in tnames if "GSM8027230" not in n])
    )

    def readouts(y1, f, n=100):
        return {k: readout_checks(n, y1[k], k, f) for k in KS}

    assert (
        choose_k(readouts({1: 70, 2: 55, 3: 40}, 0.0)) == 2
    )  # all admissible: closest to one half
    assert choose_k(readouts({1: 50, 2: 30, 3: 20}, 0.0)) == 1  # k = 3 has fewer than 30 on a side
    assert choose_k(readouts({1: 75, 2: 40, 3: 40}, 0.0)) == 2  # 2-versus-3 tie: the smaller k
    assert choose_k(readouts({1: 60, 2: 40, 3: 40}, 0.0)) == 1  # three-way tie: the smallest
    tied = readouts({1: 170, 2: 170, 3: 30}, 0.168, n=200)  # 1-versus-3 tie, k = 2 fails validity
    assert [tied[k]["validity"] for k in KS] == [True, False, True]
    assert all(tied[k]["gate_30_per_side"] for k in KS) and choose_k(tied) == 1
    second = readouts({1: 150, 2: 120, 3: 60}, 0.3, n=200)  # the most balanced k fails validity
    assert not second[2]["validity"] and choose_k(second) == 1
    assert choose_k(readouts({1: 90, 2: 85, 3: 80}, 0.0)) is None
    assert not readout_checks(100, 80, 2, 0.1)["gate_30_per_side"]
    assert (
        not readout_checks(100, 65, 2, 0.4)["validity"]
        and readout_checks(100, 50, 2, 0.1)["validity"]
    )

    def curve(f, at=5):
        def simulate(world, tab_, m0_, beta, m_, sim, nboot, choices_, cfg_, calibration=False):
            assert world == "planted" and calibration and m_ == at and nboot == 0
            return {"degenerate": False, "delta": f(beta)}

        return simulate

    fine = dict(ch, beta_tol=0.001, beta_nsim=2)
    got, table = calibrate_beta(None, None, fine, cfg, curve(lambda b: 0.045 * b))
    assert got == 1.3125 and [t["beta"] for t in table] == [
        0.25,
        0.5,
        0.75,
        1.0,
        1.25,
        1.5,
        1.375,
        1.3125,
    ]
    assert calibrate_beta(None, None, fine, cfg, curve(lambda b: 0.048 * b, at=3), m=3)[0] == 1.25
    got, table = calibrate_beta(None, None, fine, cfg, curve(lambda b: 0.048 * b))
    assert got == 1.25 and len(table) == 5  # a grid value within the tolerance is taken at once
    for f, want, steps in (
        (lambda b: 0.001 * b, "not bracketed", 10),
        (lambda b: 0.5 * b, "not bracketed", 1),
        (lambda b: 0.0 if b < 1.3 else 0.2, "did not reach", 6 + 8),
    ):
        try:
            calibrate_beta(None, None, fine, cfg, curve(f))
            raise AssertionError("expected a stop: " + want)
        except Stop as e:
            assert want in e.reason and len(e.info["calibration"]) == steps, (e.reason, e.info)

    def worlds(
        g=(0.01, 0.01),
        lm=(0.0, 0.0),
        lf=(0.01, 0.01),
        pw=(0.8, 0.8),
        un=0.1,
        rule="when_m_is_5",
        k3=2,
        k5=2,
    ):
        k_by_m = {3: k3, 5: k5}

        def at(**kw):  # only the m that have a k: nothing else may be read
            return {
                mm: {key: val[i] for key, val in kw.items()}
                for i, mm in enumerate(MS)
                if k_by_m[mm] is not None
            }

        return harm_decision(
            at(reject_share=g),
            at(mean_delta=lm, reject_share=lf),
            at(reject_share=pw),
            un,
            k_by_m,
            dict(TEST_CHOICES, stop_rule=rule),
            FIXED,
        )

    assert worlds()["rule_m"] == 3
    for key, kw in (
        ("1_growth_fpr_m3", {"g": (0.06, 0.01)}),
        ("2_leak_m3", {"lm": (0.021, 0.0)}),
        ("2_leak_m3", {"lm": (0.015, -0.01)}),
        ("2_leak_m3", {"lf": (0.06, 0.01)}),
        ("3_power_drop_m3", {"pw": (0.6, 0.75)}),
        ("4_unexplained_zero_reads", {"un": 0.51}),
    ):
        d = worlds(**kw)
        assert d["criteria"][key] and d["rule_m"] == 5 and not d["s1_stops"], key
    for kw in ({"g": (0.06, 0.06)}, {"lm": (0.03, 0.021)}, {"lf": (0.06, 0.06)}):
        assert worlds(**kw)["s1_stops"], kw
    assert (
        not worlds(g=(0.01, 0.06))["s1_stops"]
        and worlds(g=(0.01, 0.06), rule="whenever_m5_fails")["s1_stops"]
    )
    assert "no usable simulation" in expect(Stop, lambda: worlds(lm=(None, 0.0)))
    alone = worlds(g=(0.9, 0.01), lm=(None, 0.0), k3=None)  # nothing at m = 3 is read
    assert (
        alone["rule_m"] == 5 and alone["criteria"]["5_no_admissible_k_m3"] and not alone["s1_stops"]
    )
    assert (
        alone["criteria"]["1_growth_fpr_m3"] is None and worlds(g=(0.0, 0.06), k3=None)["s1_stops"]
    )
    quiet = worlds(
        g=(0.01, 0.9), lm=(0.015, -9.0), pw=(0.0, 0.9), k5=None
    )  # relative clauses skipped
    assert quiet["rule_m"] == 3 and not quiet["s1_stops"] and quiet["m5_fails_1_or_2"] is None
    assert (
        quiet["criteria"]["3_power_drop_m3"] is None
        and not quiet["criteria"]["5_no_admissible_k_m3"]
    )
    for key, kw in (
        ("1_growth_fpr_m3", {"g": (0.06, 0.0)}),
        ("2_leak_m3", {"lm": (0.021, 0.0)}),
        ("2_leak_m3", {"lf": (0.06, 0.0)}),
        ("4_unexplained_zero_reads", {"un": 0.51}),
    ):
        d = worlds(k5=None, **kw)
        assert d["criteria"][key] and d["rule_m"] == 3 and d["s1_stops"], key
        assert "no admissible k" in d["stop_reason"]
    assert "no usable simulation" in expect(Stop, lambda: worlds(lm=(None, 0.0), k5=None))
    ok(
        "decision rules: admissible k, readout checks, beta bracket and bisection, criteria 1-5, "
        "the m = 5 unusable branch, S1 stops"
    )

    # stops inside the driver: status written, nothing later runs
    bad = synth(os.path.join(root, "raw_stop"), drop=("zzqatozzqb_",))
    out = os.path.join(root, "out_stop")
    prior, _, gate = run_synth(bad, out, "step0,s1a,s1b")
    assert prior["step0"]["status"].startswith("stop:") and sorted(os.listdir(out)) == [
        "step0.json"
    ]
    out = os.path.join(root, "out_list")
    prior, _, _ = run_synth(raw, out, "step0,s1a,s1b", lists=(["NOPE1"], ["NOPE2"]))
    assert prior["s1b"]["status"] == "stop: cycling gene lists not found in the matrix"
    expect(
        Refuse, lambda: check_request(parse_args(["--stage", "s1c", "--m", "3", "--k", "2"]), out)
    )
    out = os.path.join(root, "out_harm")
    prior, _, _ = run_synth(raw, out, "step0,s1a,s1b", cfg=dict(TEST_CFG, fpr_max=-1.0))
    assert prior["s1b"]["status"].startswith("stop: m = 5 fails")
    s1a = json.loads(read_all(out_a)["s1a.json"])
    s1b = json.loads(read_all(out_a)["s1b.json"])
    for field, want in (("gate_30_per_side", "readout gate"), ("validity", "readout validity")):
        out = os.path.join(root, "out_" + field)
        os.makedirs(out)
        for stage, obj in (("step0", {"status": "ok"}), ("s1b", s1b)):
            write_json(out, stage, obj)
        changed = json.loads(json.dumps(s1a))
        changed["readout"][str(m)][str(k)].update(
            {"gate_30_per_side": True, "validity": True, field: False}
        )
        write_json(out, "s1a", changed)
        prior, _, gate = run_synth(raw, out, "s1c", extra=("--m", str(m), "--k", str(k)))
        assert prior["s1c"]["status"].startswith("stop: " + want) and gate.expression_reads == 0
    expect(Refuse, lambda: run_synth(raw, os.path.join(root, "out_stop"), "s1a"))
    bad_k = 1 if k != 1 else 2
    out = os.path.join(root, "out_mismatch")
    os.makedirs(out)
    for stage, obj in (("step0", {"status": "ok"}), ("s1a", s1a), ("s1b", s1b)):
        write_json(out, stage, obj)
    expect(Refuse, lambda: run_synth(raw, out, "s1c", extra=("--m", str(m), "--k", str(bad_k))))
    assert "s1c.json" not in os.listdir(out)
    expect(RuntimeError, lambda: verify_downloads(raw))
    for n, (rate, want) in enumerate(
        ((None, "no clone-arm to estimate"), (1.0, "no admissible k at either m"))
    ):
        out = os.path.join(root, "out_s1a_%d" % n)
        write_json(
            out, "step0", {"status": "ok", "false_zero_rate": {str(x): {"f": rate} for x in MS}}
        )
        prior, _, gate = run_synth(raw, out, "s1a,s1b")
        assert prior["s1a"]["status"].startswith("stop: ") and want in prior["s1a"]["status"], want
        assert sorted(os.listdir(out)) == ["s1a.json", "step0.json"] and gate.expression_reads == 0
    out = os.path.join(root, "out_absent")
    flat = synth(os.path.join(root, "raw_absent"), "absent")
    prior, _, gate = run_synth(flat, out, "step0,s1a,s1b")
    assert "no admissible k at either m" in prior["s1a"]["status"] and "s1b" not in prior
    step0 = json.loads(read_all(out_a)["step0.json"])
    for name, k_by_m, source in (
        ("one_class", {"3": 2, "5": 2}, flat),
        ("no_k5", {"3": s1a["k_by_m"]["3"], "5": None}, raw),
        ("no_k3", {"3": None, "5": s1a["k_by_m"]["5"]}, raw),
    ):
        out = os.path.join(root, "out_" + name)
        write_json(out, "step0", step0)
        write_json(out, "s1a", dict(s1a, k_by_m=k_by_m))
        prior, _, gate = run_synth(source, out, "s1b")
        status = prior["s1b"]["status"]
        if name == "one_class":
            assert status == "stop: one outcome class only on train", status
        elif name == "no_k5":
            decision = prior["s1b"]["decision"]
            assert status == "ok" and decision["rule_m"] == 3 and gate.expression_reads == 1, status
            assert list(prior["s1b"]["rows"]) == ["3"] and prior["s1b"]["beta_world_m"] == 3
            assert decision["criteria"]["3_power_drop_m3"] is None
            k3 = k_by_m["3"]
            after, _, _ = run_synth(raw, out, "s1c", extra=("--m", "3", "--k", str(k3)))
            assert after["s1c"]["status"] == "ok", after["s1c"]["status"]
        else:
            decision = prior["s1b"]["decision"]
            assert status == "ok" and decision["rule_m"] == 5, status
            assert decision["criteria"]["5_no_admissible_k_m3"] and list(prior["s1b"]["rows"]) == [
                "5"
            ]
    for variant, at, want in (
        ("dup8", "s1a", "not uniquely matched in a week-8 file"),
        ("nomt", "s1b", "no mitochondrial-prefix gene"),
    ):
        out = os.path.join(root, "out_" + variant)
        altered = synth(os.path.join(root, "raw_" + variant), variant)
        prior, _, _ = run_synth(altered, out, "step0,s1a,s1b")
        status = prior[at]["status"]
        assert status.startswith("stop: ") and want in status, status
        assert list(prior) == ["step0", "s1a", "s1b"][: 2 if at == "s1a" else 3]
    out = os.path.join(root, "out_no_k5_stop")
    write_json(out, "step0", step0)
    write_json(out, "s1a", dict(s1a, k_by_m={"3": s1a["k_by_m"]["3"], "5": None}))
    prior, _, _ = run_synth(raw, out, "s1b", cfg=dict(TEST_CFG, fpr_max=-1.0))
    assert prior["s1b"]["status"].startswith("stop: m = 5 has no admissible k"), prior["s1b"][
        "status"
    ]
    expect(
        Refuse, lambda: check_request(parse_args(["--stage", "s1c", "--m", "3", "--k", "2"]), out)
    )
    out = os.path.join(root, "out_few")
    few = (SYN_LISTS[0] + ["ABSENTQ2", "ABSENTQ3"], SYN_LISTS[1])  # 10 of 13 present
    prior, _, _ = run_synth(raw, out, "step0,s1a,s1b", lists=few)
    assert (
        prior["s1b"]["status"]
        == "stop: fewer than 80% of the listed cycling genes are in the matrix"
    )
    ok(
        "driver stops write a status and halt; s1c gates, mismatch refusal and checksum refusal fire"
    )
    print("selftest passed: %d groups, %.1f s" % (len(done), time.time() - t0))
    print(", ".join("%s %s" % item for item in versions().items()))
    listed = None
    if fetch:
        try:
            listed = fetch_lists_only()
        except Refuse:
            raise
        except Exception as e:  # noqa: BLE001  the message could quote the list: type only
            raise Refuse("cycling list: %s" % type(e).__name__) from None
    if report:
        os.makedirs(os.path.dirname(os.path.abspath(report)), exist_ok=True)
        with open(report, "x", encoding="utf-8", newline="\n") as f:
            json.dump(
                {
                    "status": "selftest passed",
                    "groups": done,
                    "seconds": round(time.time() - t0, 1),
                    "script_sha256": sha256_file(os.path.abspath(__file__)),
                    "versions": versions(),
                    "list_fetch": listed,
                },
                f,
                indent=1,
            )
            f.write("\n")
    print("work folder: " + root)


def bench():
    """Seconds per simulation at the full settings on synthetic tables of the expected train sizes."""
    warnings.filterwarnings("ignore")
    for n in (111, 74):
        tab = synth_table(n, 1.0, n)
        y = (np.random.default_rng(1).random(n) < 0.5).astype(int)
        m0 = fit_m0(tab, y, TEST_CHOICES)
        for nboot in (FIXED["nboot"], 0):
            t0 = time.time()
            for s in range(4):
                one_sim("leak", tab, m0, 0.0, 3, s, nboot, TEST_CHOICES, FIXED)
            print(
                "rows %d, nboot %d: %.3f s per simulation" % (n, nboot, (time.time() - t0) / 4),
                flush=True,
            )


def main(argv=None):
    args = parse_args(argv)
    if args.selftest:
        try:
            selftest(args.tmp, args.out, args.fetch_lists)
        except Refuse as e:
            print("refused: %s" % e)
            return 2
        return 0
    if args.bench:
        bench()
        return 0
    try:
        with contextlib.redirect_stderr(
            io.StringIO()
        ):  # library messages could carry member or gene names
            if args.fetch_lists:
                fetch_lists_only()
            else:
                real_run(args)
    except Refuse as e:
        print("refused: %s" % e)
        return 2
    except Exception as e:  # noqa: BLE001  the message may hold an archive or gene name: type and line only
        tb = e.__traceback__
        lines = []
        while tb is not None:
            if tb.tb_frame.f_code.co_filename == __file__:
                lines.append(tb.tb_lineno)
            tb = tb.tb_next
        print("error: %s at script lines %s" % (type(e).__name__, lines))
        if isinstance(e, ModuleNotFoundError):
            print("missing module: %s" % e.name)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
