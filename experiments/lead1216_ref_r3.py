"""LEAD-1216-M5R: nearest-centroid classifier built on the GSE226451 build animals, scored once on the test animals.

Rules: PREREG_LEAD1216.md (stage R3, Amendments 4 and 5) and EXPERIMENT_LOG.md, section LEAD-1216-M5R.
One cell at a time, through one transform, so a cell's values never depend on the other cells read with it.
Gene names are read only to match the gene map to the matrix rows, and never printed or written; genes are numeric GeneIDs.
The gene map holds names, so it is not in the repository: lead1216_ref_genemap.py makes it again on the runner.

    uv run python -I -X utf8 experiments/lead1216_ref_r3.py selftest
    uv run python -I -X utf8 experiments/lead1216_ref_r3.py links   # once, on the PC that holds the published supplement
    python -I -X utf8 experiments/lead1216_ref_r3.py probe  # GitHub Actions only: can this job make a tag, and only once?
    python -I -X utf8 experiments/lead1216_ref_r3.py run    # GitHub Actions only: the score is reserved by a tag
"""

import gzip
import hashlib
import inspect
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.request
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import lead1216_ref_split as split  # noqa: E402
from lead1216_ref_check import read_header, sha256_file  # noqa: E402

REF = ROOT / "data/lead1216_ref_meta"
MTX = REF / "gse226451/GSE226451_Mac_dev_counts.mtx.gz"
GENES = REF / "gse226451/GSE226451_Mac_dev_row_genes.tsv.gz"
GENE_MAP = REF / "refseq103/name_to_geneid.tsv"
GTF = REF / "refseq103/GCF_003339765.1_Mmul_10_genomic.gtf.gz"
RESULTS = ROOT / "experiments/results_lead1216"
EXCLUSIONS = RESULTS / "ref_exclusions_ids_v3.tsv"  # the GeneIDs of exclusions_v3.tsv, without names
FEASIBILITY = RESULTS / "ref_split_feasibility_2026-12-20.json"
LINKS = RESULTS / "ref_sample_animals.tsv"
D_LIST = RESULTS / "ref_genes_D_2026-12-20.txt"
D_SHA = "5ba3be4fbcc3dc9b47d27925e5ba5fdd3707a7cc750a3587e56500991244e520"
LINKS_SHA = "8a6e1f040b2988e599a3edf775f91bd17addd502fc2d32136b1978f96550d1f4"
SHA = {
    split.META: "918901dfa46e88e67db6cebb785e95e6e8764b5b6e0989ead394ef2e1965b838",
    MTX: "215543c0d6b223dc03726ee0937c5cb9ff5ca8022c49d30df4888b0b6570171f",
    GENES: "b83fb1a62f8a1e0a83df12bbe657e00c12671a14fb9af56e0b4e406c79ec5265",
    GENE_MAP: "0b8eb3ee2919f190baea8cdc5a19e965bfe3468d5d1b8a3ddee613db664e3144",
    GTF: "2fe11d44f5e3978959f73fbbbc5122dd70a124135a4643630b814e1c5c04ef74",
    EXCLUSIONS: "330d2571dae6537e5b90cdb01c43569c18af083738777ae444e14181d25afec3",
    FEASIBILITY: "d85a8b048ba5a4cadcae47ddb871710b4048fb6a80a27db47ba18fd7fc3683c8",
}
OBJECT = REF / "ref_object_r3.npz"
OUT = RESULTS / "ref_r3.json"

N_SAMPLES, N_KEPT_SAMPLES = 82, 65
N_KEPT, N_TYPES, N_MAPPED, N_EXCLUDED, N_ALLOWED = 614_972, 14, 34_093, 46, 34_047
MITO_CONTIG = "NC_005943.1"
TOP = 50
SCALE = 10_000.0
MIN_OVERLAP = 0.70
PASS_AT = Fraction(7, 10)
TAG = "lead1216-r3-scoring-started"
JOB = "lead1216_r3"  # the one job of sweep.yml that may run R3
# head of main. A job token may not tag a commit whose workflow files differ from main; the result names the real commit
TAG_COMMIT = "61242865dc12153e0fb06e327dbb31a65cb3759f"
CHUNK = 5_000_000


class Reference(NamedTuple):
    genes: np.ndarray      # D, ascending GeneIDs
    slot: np.ndarray       # for each gene of D, its place in F, or -1
    centre: np.ndarray     # build mean on F
    centroids: np.ndarray  # types x F, centred
    fallback: int
    types: tuple


def checked(row):
    """The row as int64, or a stop: GeneIDs positive and ascending, whole counts of at least 0, equal lengths."""
    ids, counts = (np.asarray(x) for x in row)
    if ids.ndim != 1 or ids.shape != counts.shape or ids.dtype.kind not in "iu" or counts.dtype.kind not in "iu":
        raise SystemExit("malformed row: shape or type")
    if any(x.size and x.max() > np.iinfo(np.int64).max for x in (ids, counts)):
        raise SystemExit("malformed row: number too large")
    ids, counts = ids.astype(np.int64), counts.astype(np.int64)
    if len(ids) and (ids[0] <= 0 or (np.diff(ids) <= 0).any() or counts.min() < 0):
        raise SystemExit("malformed row: GeneIDs or counts")
    return ids, counts


def transform(row, genes):
    """(places in genes, log1p of counts per 10,000) of one cell; the total is taken over genes. Total 0 gives nothing."""
    ids, counts = checked(row)
    place = np.searchsorted(genes, ids)
    place[place == len(genes)] = 0
    known = genes[place] == ids
    place, counts = place[known], counts[known]
    total = counts.sum(dtype=np.float64)
    if total == 0:
        return place[:0], np.zeros(0)
    return place, np.log1p(SCALE * counts / total)


def label(row, reference):
    """(type index, True if the fallback was used) of one cell."""
    place, values = transform(row, reference.genes)
    slot = reference.slot[place]
    x = -reference.centre
    x[slot[slot >= 0]] += values[slot >= 0]
    norm = np.sqrt((x * x).sum())
    if len(values) == 0 or norm == 0:
        return reference.fallback, True
    # row-wise sums, not a matrix product: equal centroids must give equal similarities, so the lowest index wins
    dots = (reference.centroids * x).sum(axis=1)
    return int(np.argmax(dots / (np.sqrt((reference.centroids ** 2).sum(axis=1)) * norm))), False


def read_cells(path, gene_ids, wanted, chunk=CHUNK):
    """Yields (cell index, (GeneIDs, counts)) for the wanted cells in file order; cells without entries come last.

    gene_ids: GeneID of each matrix row, 0 where the row has none. The other cells' entries are dropped unread by the caller.
    """
    seen = np.zeros(len(wanted), dtype=bool)
    entries, last = 0, -1
    held = None

    def cut(c, r, v):
        starts = np.flatnonzero(np.diff(c, prepend=-1))
        for a, b in zip(starts, np.append(starts, len(c))[1:], strict=True):
            ids = gene_ids[r[a:b]]
            keep = ids > 0
            order = np.argsort(ids[keep])
            seen[c[a]] = True
            yield int(c[a]), (ids[keep][order], v[a:b][keep][order])

    with gzip.open(path, "rb") as f:
        _, n_rows, n_cols, declared = read_header(f)
        if n_rows != len(gene_ids) or n_cols != len(wanted):
            raise SystemExit("matrix shape differs from the gene or cell table")
        for part in pd.read_csv(f, sep=r"\s+", header=None, names=["r", "c", "v"], chunksize=chunk, dtype=np.int64):
            r, c, v = part.r.to_numpy() - 1, part.c.to_numpy() - 1, part.v.to_numpy()
            entries += len(c)
            if r.min() < 0 or r.max() >= n_rows or c.min() < 0 or c.max() >= n_cols or v.min() < 0:
                raise SystemExit("matrix entry out of range")
            key = c * n_rows + r
            if (np.diff(key, prepend=last) <= 0).any():
                raise SystemExit("matrix entries are not in cell order")
            last = key[-1]
            use = wanted[c]
            r, c, v = r[use], c[use], v[use]
            if held is not None:
                c, r, v = (np.concatenate(pair) for pair in zip(held, (c, r, v), strict=True))
            if len(c) == 0:
                continue
            done = np.searchsorted(c, c[-1])  # the last cell may go on in the next part
            held = c[done:], r[done:], v[done:]
            yield from cut(c[:done], r[:done], v[:done])
    if entries != declared:
        raise SystemExit("matrix entries differ from the declared number")
    if held is not None:
        yield from cut(*held)
    nothing = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    for cell in np.flatnonzero(wanted & ~seen):
        yield int(cell), nothing


def choose_markers(sums, n, genes, top=TOP):
    """Sorted union over types of the top genes by mean inside minus mean outside; ties by ascending GeneID."""
    chosen = set()
    for t in range(len(n)):
        score = sums[t] / n[t] - (sums.sum(axis=0) - sums[t]) / (n.sum() - n[t])
        chosen.update(genes[np.lexsort((genes, -score))[:top]].tolist())
    return np.array(sorted(chosen), dtype=np.int64)


def build(cells, type_of, types, allowed, genes, mito, top=TOP):
    """(Reference or None, report) from the build cells. None means a registered stop."""
    n = np.zeros(len(types), dtype=np.int64)
    on_allowed, on_d = np.zeros((len(types), len(allowed))), np.zeros((len(types), len(genes)))
    empty = {"allowed": 0, "D": 0}
    share = MitoShare(genes, mito, len(types))
    for cell, row in cells:
        t = type_of[cell]
        n[t] += 1
        for name, sums, base in (("allowed", on_allowed, allowed), ("D", on_d, genes)):
            place, values = transform(row, base)
            sums[t, place] += values  # one entry per gene, so no place repeats
            empty[name] += len(values) == 0
        share.add(t, row)
    m0 = choose_markers(on_allowed, n, allowed, top)
    f = np.intersect1d(m0, genes)
    report = {
        "build_cells": int(n.sum()), "build_cells_per_type": dict(zip(types, n.tolist(), strict=True)),
        "build_cells_with_zero_total": {k: int(v) for k, v in empty.items()},
        "M0": len(m0), "M0_sha256": id_hash(m0), "F": len(f), "F_sha256": id_hash(f), "F_over_M0": len(f) / len(m0),
        "mito_share_of_M0": float(np.isin(m0, mito).mean()),
        "mito_share_of_F": float(np.isin(f, mito).mean()) if len(f) else None,
        "mito_share_of_D_totals_build": share.report(types),
    }
    if len(f) < MIN_OVERLAP * len(m0):
        return None, {**report, "stop": "overlap of M0 and D below 0.70"}
    at = np.searchsorted(genes, f)
    centre = on_d[:, at].sum(axis=0) / n.sum()
    centroids = on_d[:, at] / n[:, None] - centre
    if ((centroids ** 2).sum(axis=1) == 0).any():
        return None, {**report, "stop": "a centroid has zero norm"}
    slot = np.full(len(genes), -1, dtype=np.int64)
    slot[at] = np.arange(len(f))
    reference = Reference(genes, slot, centre, centroids, int(np.argmax(n)), tuple(types))
    return reference, {**report, "fallback_type": types[reference.fallback], "object_sha256": object_hash(reference)}


class MitoShare:
    """Share of D totals on mitochondrial genes, pooled per type. Descriptive."""

    def __init__(self, genes, mito, k):
        self.genes, self.mito = genes, np.intersect1d(mito, genes)
        self.part, self.whole = np.zeros(k, dtype=np.int64), np.zeros(k, dtype=np.int64)

    def add(self, t, row):
        ids, counts = row
        self.whole[t] += counts[np.isin(ids, self.genes, assume_unique=True)].sum()
        self.part[t] += counts[np.isin(ids, self.mito, assume_unique=True)].sum()

    def report(self, types):
        return {t: (int(p) / int(w) if w else None) for t, p, w in zip(types, self.part, self.whole, strict=True)}


def id_hash(ids):
    return hashlib.sha256("".join(f"{i}\n" for i in ids).encode("ascii")).hexdigest()


def object_hash(reference):
    """Hash of the content; a saved npz also holds file times."""
    h = hashlib.sha256()
    for name, value in reference._asdict().items():
        if isinstance(value, np.ndarray):
            h.update(f"{name} {value.dtype.str} {value.shape}\n".encode("ascii") + value.tobytes())
        else:
            h.update(f"{name} {json.dumps(value)}\n".encode())
    return h.hexdigest()


def save(reference, path):
    """Written whole or not at all."""
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as f:
        np.savez_compressed(f, **{k: np.array(v) for k, v in reference._asdict().items()})
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, path)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        arrays = [z[k] for k in ("genes", "slot", "centre", "centroids")]
        return Reference(*arrays, int(z["fallback"]), tuple(str(t) for t in z["types"]))


def label_all(cells, reference):
    """(cell, row, type index, fallback) for each cell; takes no cell table."""
    for cell, row in cells:
        yield cell, row, *label(row, reference)


def score(labelled, type_of, animal_of, reference, mito):
    """Balanced accuracy over the types of the reference, with the descriptive tables. The labels are already given."""
    k = len(reference.types)
    table, fallbacks, by_animal = np.zeros((k, k), dtype=np.int64), 0, {}
    share = MitoShare(reference.genes, mito, k)
    for cell, row, given, fell_back in labelled:
        t = type_of[cell]
        table[t, given] += 1
        fallbacks += fell_back
        hit = by_animal.setdefault(animal_of[cell], np.zeros((2, k), dtype=np.int64))
        hit[0, t] += given == t
        hit[1, t] += 1
        share.add(t, row)
    n = table.sum(axis=1)
    if (n == 0).any():
        raise SystemExit("a type has no test cell")
    recalls = np.diag(table) / n
    accuracy = sum(Fraction(int(table[t, t]), int(n[t])) for t in range(k)) / k
    return {
        "balanced_accuracy": float(accuracy), "balanced_accuracy_exact": str(accuracy), "pass": bool(accuracy >= PASS_AT),
        "recall": dict(zip(reference.types, recalls.tolist(), strict=True)),
        "recall_per_animal": {
            a: {t: (int(g) / int(m) if m else None) for t, g, m in zip(reference.types, *by_animal[a], strict=True)}
            for a in sorted(by_animal)
        },
        "confusion_rows_true_columns_given": table.tolist(), "types": list(reference.types),
        "test_cells": int(n.sum()), "fallback_cells": int(fallbacks),
        "mito_share_of_D_totals_test": share.report(reference.types),
    }


def two_builds(make_cells, *args):
    """The build side run twice in full; the two objects must be the same to the byte."""
    first, report = build(make_cells(), *args)
    again, second = build(make_cells(), *args)
    if report != second:
        raise SystemExit("two runs on the build side differ")
    return first, report


def steps(make_cells, type_of, animal_of, types, allowed, genes, mito, object_path, result, checkpoint, reserve):
    """make_cells(side) gives the cells of one side. Test cells are used only after the object is saved and the score reserved."""
    reference, result["build"] = two_builds(lambda: make_cells("build"), type_of, types, allowed, genes, mito)
    if reference is None:
        result["verdict"] = "STOP: " + result["build"]["stop"]
        return checkpoint(result)
    save(reference, object_path)
    reference = load(object_path)
    if object_hash(reference) != result["build"]["object_sha256"]:
        raise SystemExit("saved object differs from the built one")
    result["object_file_sha256"] = sha256_file(object_path)
    reserve()
    result["verdict"] = "scoring started"
    checkpoint(result)
    result["score"] = score(label_all(make_cells("test"), reference), type_of, animal_of, reference, mito)
    result["verdict"] = "PASS" if result["score"]["pass"] else "FAIL: the macaque route stops"
    checkpoint(result)


# ---------------------------------------------------------------- real inputs

def read_ids(path):
    return np.array(sorted({int(x) for x in path.read_text(encoding="ascii").split()}), dtype=np.int64)


def mito_ids(path, contig=MITO_CONTIG):
    ids = set()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith(contig + "\t") and line.split("\t", 3)[2] == "gene":
                ids.update(int(x) for x in re.findall(r'db_xref "GeneID:(\d+)"', line))
    return np.array(sorted(ids), dtype=np.int64)


def gene_sets(genes_path, map_path, exclusions_path):
    """(GeneID of each matrix row or 0, R_allowed). Excluded and unmapped rows get 0."""
    table = pd.read_csv(map_path, sep="\t", dtype=str, keep_default_na=False)
    to_id = dict(zip(table.name, table.gene_id.astype(np.int64), strict=True))
    excluded = set(pd.read_csv(exclusions_path, sep="\t", dtype=str, keep_default_na=False).gene_id.astype(np.int64))
    with gzip.open(genes_path, "rt", encoding="utf-8", newline="") as f:
        names = [line.rstrip("\r\n").split("\t")[0] for line in f]
    mapped = set(to_id.values())
    if len(to_id) != len(table) or len(mapped) != len(table) or not set(to_id) <= set(names) or len(set(names)) != len(names):
        raise SystemExit("gene map is not one-to-one with the matrix rows")
    if not excluded <= mapped:
        raise SystemExit("an excluded gene is not in the gene map")
    if [names[int(i) - 1] for i in table.row_index] != table.name.tolist():
        raise SystemExit("gene map rows do not point at their matrix rows")
    ids = np.array([to_id.get(name, 0) for name in names], dtype=np.int64)
    ids[np.isin(ids, sorted(excluded))] = 0
    return ids, np.sort(ids[ids > 0]), len(mapped), len(excluded)


def design(df, links, recorded, n_samples=N_SAMPLES, n_kept_samples=N_KEPT_SAMPLES, n_kept=N_KEPT, n_types=N_TYPES):
    """(side of each cell, type index, animal, dictionary), with the split recorded in M5S; stops on any difference."""
    animal_of_sample = dict(zip(links.samplename, links.animal, strict=True))
    sides = {name: [x["animal"] for x in recorded[name]] for name in ("build", "test")}
    side_of = {a: name for name, animals in sides.items() for a in animals}
    if len(animal_of_sample) != len(links) or set(animal_of_sample) != set(df.samplename) or len(links) != n_samples:
        raise SystemExit("sample links are not complete and one-to-one")
    half = split.N_BUILD
    sizes = len(sides["build"]), len(sides["test"]), len(side_of)
    if recorded["first_qualifying_seed"] != 0 or sizes != (half, half, 2 * half):
        raise SystemExit("split differs from M5S")
    if not set(animal_of_sample.values()) <= set(side_of):
        raise SystemExit("an animal has no side")
    kept = ~df.refined_region.isin(split.EXCLUDED_REGIONS).to_numpy()
    if df.cell_subclass[kept].isna().any():
        raise SystemExit("a kept cell has no type")
    types = sorted(df.cell_subclass[kept].unique())
    if (df.samplename[kept].nunique(), int(kept.sum()), len(types)) != (n_kept_samples, n_kept, n_types):
        raise SystemExit("cells, samples or types differ from M5S")
    animal = df.samplename.map(animal_of_sample).to_numpy()
    side = np.where(kept, pd.Series(animal).map(side_of).to_numpy(), "dropped")
    type_of = df.cell_subclass.map({t: i for i, t in enumerate(types)}).fillna(-1).to_numpy(dtype=np.int64)
    for name in ("build", "test"):
        if set(animal[side == name]) != set(sides[name]):
            raise SystemExit("an animal of the split has no kept cell")
        if np.bincount(type_of[side == name], minlength=n_types).min() < split.MIN_CELLS:
            raise SystemExit("a type has too few cells on one side")
    return side, type_of, animal, types


def links():
    """Writes the sample-to-animal pairs made by the M5S code, so that the run does not need the supplement."""
    split.check_inputs()
    sizes = pd.read_csv(split.META, sep="\t", usecols=["samplename"]).groupby("samplename").size().to_dict()
    owner = split.link_samples(split.table_s1(), sizes)
    if len(owner) != N_SAMPLES or LINKS.exists():
        raise SystemExit("sample links differ from M5S or are already written")
    write(LINKS, "samplename\tanimal\n" + "".join(f"{s}\t{owner[s]}\n" for s in sorted(owner)))
    print(len(owner), "samples", len(set(owner.values())), "animals", sha256_file(LINKS))


def write(path, text):
    """All or nothing."""
    part = path.with_name(path.name + ".part")
    with open(part, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, path)


def github(method, path, body=None, send=urllib.request.urlopen):
    """Status code of one call to the GitHub API about this repository."""
    repo, token = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GITHUB_TOKEN")
    if not repo or not token:
        raise SystemExit("no GitHub token: R3 is scored on Actions only")
    request = urllib.request.Request(f"https://api.github.com/repos/{repo}/git/{path}", method=method,
                                     data=json.dumps(body).encode() if body else None,
                                     headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})
    try:
        with send(request, timeout=60) as answer:
            return answer.status
    except urllib.error.HTTPError as e:
        return e.code
    except OSError as e:
        raise SystemExit(f"no answer from GitHub: {type(e).__name__}") from None


def make_tag(tag, send):
    return github("POST", "refs", {"ref": f"refs/tags/{tag}", "sha": TAG_COMMIT}, send)


def reserve(send=urllib.request.urlopen):
    """Makes the tag on GitHub that marks the one scoring. GitHub refuses a second one, so a second run stops here.

    Any other answer stops too. After a stop between this point and the score, only Astra and Bence decide what happens.
    """
    status = make_tag(TAG, send)
    if status != 201:
        raise SystemExit(f"scoring not reserved: {status}")


def probe(send=urllib.request.urlopen):
    """Before any download: a throwaway tag can be made once, is refused the second time, and is removed again."""
    tag = f"lead1216-r3-probe-{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    first = make_tag(tag, send)
    if first != 201:
        raise SystemExit(f"probe: tag not made: {first}")
    second, removed = make_tag(tag, send), github("DELETE", f"refs/tags/{tag}", send=send)
    if (second, removed) != (422, 204):
        raise SystemExit(f"probe: second tag {second}, removal {removed}")
    print("probe PASS")


def refuse_second(*paths):
    if any(p.exists() for p in paths):
        raise SystemExit("R3 has already been started: it is scored once")


def require_job():
    if os.environ.get("GITHUB_JOB") != JOB:
        raise SystemExit("R3 runs only in its own job on GitHub Actions")


def run():
    require_job()
    refuse_second(OUT, OBJECT)
    selftest()
    frozen = {**SHA, LINKS: LINKS_SHA, D_LIST: D_SHA}
    for path, expected in frozen.items():
        if sha256_file(path) != expected:
            raise SystemExit(f"input hash differs: {path.name}")
    gene_ids, allowed, mapped, excluded = gene_sets(GENES, GENE_MAP, EXCLUSIONS)
    genes, mito = read_ids(D_LIST), mito_ids(GTF)
    if (mapped, excluded, len(allowed)) != (N_MAPPED, N_EXCLUDED, N_ALLOWED) or not len(mito):
        raise SystemExit("gene counts differ from the registered ones")
    sides, type_of, animal_of, types = design(
        pd.read_csv(split.META, sep="\t", usecols=["samplename", "refined_region", "cell_subclass"]),
        pd.read_csv(LINKS, sep="\t", dtype=str), json.loads(FEASIBILITY.read_text(encoding="utf-8"))["4_splits"]["cell_subclass"])
    result = {
        "step": "LEAD-1216-M5R: R3 on the macaque reference", "script_sha256": sha256_file(Path(__file__)),
        "commit": os.environ.get("GITHUB_SHA"), "run_id": os.environ.get("GITHUB_RUN_ID"),
        "numpy": np.__version__, "inputs": {p.name: h for p, h in frozen.items()},
        "genes": {"allowed": len(allowed), "D": len(genes), "in_both": len(np.intersect1d(allowed, genes)),
                  "mitochondrial": len(mito)},
    }

    def make_cells(side):
        return read_cells(MTX, gene_ids, sides == side)

    def checkpoint(r):
        write(OUT, json.dumps(r, indent=1) + "\n")

    steps(make_cells, type_of, animal_of, types, allowed, genes, mito, OBJECT, result, checkpoint, reserve)
    print(json.dumps({k: result.get(k) for k in ("verdict", "object_file_sha256")}))
    if result["verdict"] != "PASS":
        raise SystemExit(1)


# ---------------------------------------------------------------- made-up data

def stops(call, *args):
    try:
        call(*args)
    except SystemExit:
        return True
    return False


def rows_of(matrix, ids):
    """Cells from a dense cells x genes table."""
    return [(i, (ids[x > 0], x[x > 0])) for i, x in enumerate(matrix)]


def write_matrix(path, matrix, declared=None, swap=False):
    """matrix: cells x rows."""
    c, r = np.nonzero(matrix)
    lines = [f"{b + 1} {a + 1} {matrix[a, b]}\n" for a, b in zip(c, r, strict=True)]
    if swap:
        lines[0], lines[1] = lines[1], lines[0]
    with gzip.open(path, "wt", newline="") as f:
        f.write("%%MatrixMarket matrix coordinate integer general\n")
        f.write(f"{matrix.shape[1]} {matrix.shape[0]} {declared or len(lines)}\n")
        f.writelines(lines)


def planted(seed=0, per_type=40, k=3, background=60, strength=30):
    """k types with 10 marker genes each over a shared background; half the cells of each type are build cells."""
    rng = np.random.default_rng(seed)
    rate = np.ones((k, 10 * k + background))
    for t in range(k):
        rate[t, 10 * t:10 * t + 10] += strength
    type_of = np.tile(np.arange(k), per_type)
    counts = rng.poisson(rate[type_of])
    animal = np.array([f"T{1 + (i // k) % 4:02d}" for i in range(len(type_of))])
    return counts, type_of, animal, np.arange(100, 100 + counts.shape[1]) * 7


def test_transform_and_label():
    ids = np.array([3, 5, 9])
    bad = [([3, 3], [1, 1]), ([5, 3], [1, 1]), ([0, 3], [1, 1]), ([3], [-1]), ([3, 5], [1]), ([3], [1.0]), ([[3]], [[1]])]
    assert all(stops(transform, (np.array(i), np.array(c)), ids) for i, c in bad)
    top = np.iinfo(np.int64).max
    for i, c in (([3], [top + 1]), ([top + 1], [1])):
        assert stops(transform, (np.array(i, dtype=np.uint64), np.array(c, dtype=np.uint64)), ids)
    assert np.allclose(transform((np.array([3, 5]), np.array([top, top])), ids)[1], np.log1p(5000))
    big = np.array([3, 5], dtype=np.uint32), np.array([2 ** 30, 2 ** 30], dtype=np.uint32)  # would overflow in 32 bits
    assert np.allclose(transform(big, ids)[1], np.log1p(5000))
    place, values = transform((np.array([5, 8, 9, 11]), np.array([1, 50, 3, 7])), ids)
    assert place.tolist() == [1, 2] and np.allclose(values, np.log1p([2500, 7500]))  # genes outside the list leave the total
    assert len(transform((np.array([8]), np.array([4])), ids)[1]) == 0

    assert list(inspect.signature(label).parameters) == ["row", "reference"]
    flat = np.zeros(2)
    same = Reference(ids, np.array([0, 1, -1]), flat, np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]]), 2, ("a", "b", "c"))
    assert label((np.array([3]), np.array([1])), same) == (1, False)                 # tied similarity: lowest index
    assert label((np.array([5]), np.array([1])), same) == (0, False)
    assert label((np.array([8]), np.array([1])), same) == (2, True)                  # zero total over D
    assert label((np.array([9]), np.array([1])), same) == (2, True)                  # counts only outside F: zero norm
    moved = same._replace(centre=np.array([0.0, 1.0]))
    assert label((np.array([9]), np.array([1])), moved)[1] is False                  # not zero after centring
    assert label((np.array([8]), np.array([1])), moved) == (2, True)                 # zero total: still the fallback
    wide = Reference(np.arange(1, 702), np.r_[np.arange(700), -1], np.zeros(700),
                     np.tile(np.random.default_rng(0).normal(size=700), (14, 1)), 0, tuple("abcdefghijklmn"))
    assert label((np.arange(1, 700, 3), np.arange(1, 700, 3)), wide)[0] in (0,)      # 14 equal centroids of full size


def test_markers():
    genes = np.array([4, 9, 20, 31])
    sums = np.array([[2.0, 2.0, 0.0, 2.0], [0.0, 0.0, 6.0, 0.0]])
    assert choose_markers(sums, np.array([2, 3]), genes, 2).tolist() == [4, 9, 20]   # ties by ascending GeneID
    # pooled over the other cells, not the mean of the other types' means
    sums = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 3.0]])
    assert choose_markers(sums, np.array([1, 1, 99]), np.array([1, 2]), 1).tolist() == [1, 2]
    score = sums[0] / 1 - (sums.sum(axis=0) - sums[0]) / 100
    assert score.tolist() == [-0.1, -0.03]


def test_reader(tmp):
    rng = np.random.default_rng(1)
    matrix = rng.poisson(0.6, size=(30, 12))
    matrix[[4, 29]] = 0
    gene_ids = rng.permutation(np.arange(1, 13)) * 10
    gene_ids[[2, 7]] = 0
    wanted = rng.random(30) < 0.6
    wanted[[4, 29, 0]] = True
    path = tmp / "m.mtx.gz"
    write_matrix(path, matrix)
    for chunk in (1, 3, 7, 1000):
        got = dict(read_cells(path, gene_ids, wanted, chunk))
        assert sorted(got) == np.flatnonzero(wanted).tolist()
        for i, (ids, counts) in got.items():
            expected = {int(g): int(v) for g, v in zip(gene_ids, matrix[i], strict=True) if g and v}
            assert dict(zip(ids.tolist(), counts.tolist(), strict=True)) == expected and (np.diff(ids) > 0).all()
    assert list(read_cells(path, gene_ids, np.zeros(30, dtype=bool), 5)) == []
    write_matrix(path, matrix, declared=int((matrix > 0).sum()) + 1)
    assert stops(lambda: list(read_cells(path, gene_ids, wanted)))
    write_matrix(path, matrix, swap=True)
    assert stops(lambda: list(read_cells(path, gene_ids, wanted)))
    assert stops(lambda: list(read_cells(path, gene_ids[:-1], wanted)))


def test_build():
    counts, type_of, animal, ids = planted()
    mito = ids[:2]
    extra = np.array([5, 10 ** 6])                          # genes of D that the reference does not have
    genes = np.union1d(ids[3:], extra)
    build_cells = np.flatnonzero(animal < "T03")
    cells = [x for x in rows_of(counts, ids) if x[0] in set(build_cells)]
    reference, report = build(cells, type_of, list("abc"), ids, genes, mito, 10)
    assert report["M0"] == 30 and report["F"] == 27 and report["fallback_type"] == "a"
    assert reference.genes.tolist() == genes.tolist() and (reference.slot >= 0).sum() == 27
    assert report["mito_share_of_M0"] == 2 / 30 and report["mito_share_of_F"] == 0

    # the same numbers from whole tables, written the long way
    on_d = np.isin(ids, genes)
    table = np.where(on_d, counts, 0)[build_cells]
    values = np.log1p(table * SCALE / table.sum(axis=1, keepdims=True))[:, np.isin(ids, genes[reference.slot >= 0])]
    centre = values.mean(axis=0)
    direct = np.array([values[type_of[build_cells] == t].mean(axis=0) - centre for t in range(3)])
    assert np.allclose(reference.centre, centre) and np.allclose(reference.centroids, direct)

    # a cell with nothing counts in every mean; the overlap and zero-norm stops
    nothing = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    only_out = ids[:1], np.array([9])                       # allowed, but outside D
    more, info = build(cells + [(0, nothing), (0, only_out)], type_of, list("abc"), ids, genes, mito, 10)
    assert info["build_cells_with_zero_total"] == {"allowed": 1, "D": 2} and info["build_cells"] == len(cells) + 2
    assert np.allclose(more.centre, reference.centre * len(cells) / (len(cells) + 2))
    few = np.union1d(ids[10:], extra)                       # one type loses all its markers: 20 of 30
    assert build(cells, type_of, list("abc"), ids, few, mito, 10)[1]["stop"].startswith("overlap")
    assert build(cells, type_of, list("abc"), ids, ids[9:], mito, 10)[0] is not None    # 21 of 30 is exactly 0.70
    alike = [(0, (ids, np.ones(len(ids), dtype=np.int64))), (1, (ids, np.ones(len(ids), dtype=np.int64)))]
    assert build(alike, type_of, list("ab"), ids, ids, mito, 10)[1]["stop"].startswith("a centroid")


def test_steps(tmp):
    counts, type_of, animal, ids = planted()
    order = []

    def go(name, table, made=rows_of, reserve=lambda: order.append("reserved")):
        log, result = [], {}

        def make(side):
            order.append(side)
            log.append(side)
            return [x for x in made(table, ids) if (animal[x[0]] < "T03") == (side == "build")]

        steps(make, type_of, animal, list("abc"), ids, ids, ids[:1], tmp / f"{name}.npz", result,
              lambda r: log.append(r["verdict"]), reserve)
        return log, result

    log, good = go("good", counts)
    assert log == ["build", "build", "scoring started", "test", "PASS"] and good["score"]["balanced_accuracy"] == 1.0
    assert good["score"]["test_cells"] == 60 and list(good["score"]["recall_per_animal"]) == ["T03", "T04"]

    assert order == ["build", "build", "reserved", "test"]

    def refused():
        raise SystemExit("scoring not reserved")

    order.clear()
    assert stops(go, "refused", counts, rows_of, refused) and order == ["build", "build"]   # no test cell was opened
    (tmp / "started.json").write_text("{}")
    assert stops(refuse_second, tmp / "started.json", tmp / "none") and refuse_second(tmp / "none") is None

    # test cells without any type signal fail, and recalls are averaged over types, not cells
    noise = np.where((animal < "T03")[:, None], counts, np.random.default_rng(5).poisson(1.0, counts.shape))
    log, bad = go("bad", noise)
    assert log[-1].startswith("FAIL") and bad["score"]["pass"] is False

    # labels use no table: each cell gets the same one alone, in another order, and whatever is done to the table
    reference = load(tmp / "good.npz")
    assert not list(tmp.glob("*.part"))
    cells = rows_of(counts, ids)
    labelled = list(label_all(cells, reference))
    by_cell = {c: (g, f) for c, _, g, f in labelled}
    assert by_cell == {c: label(row, reference) for c, row in cells}
    assert by_cell == {c: (g, f) for c, _, g, f in label_all(cells[::-1], reference)}
    table = pd.DataFrame({"type": type_of, "animal": animal})
    mixed = np.random.default_rng(2).permutation(len(cells))
    tables = [table, *(table.assign(**{c: table[c].to_numpy()[mixed]}) for c in table), *(table.drop(columns=c) for c in table)]
    for changed in tables:
        again = list(label_all(cells, reference))
        assert {c: (g, f) for c, _, g, f in again} == by_cell
        if set(changed) == set(table):
            s = score(again, changed.type, changed.animal, reference, ids[:1])
            given = np.bincount([g for g, _ in by_cell.values()], minlength=3).tolist()
            assert np.array(s["confusion_rows_true_columns_given"]).sum(axis=0).tolist() == given

    # exactly 0.70 passes, one cell less does not; a float mean of these recalls is below 0.70
    flat = [(i, cells[0][1], int(g), False) for i, g in enumerate([0] * 4 + [1] * 6 + [1] * 10 + [2] * 7 + [0] * 3)]
    truth, who = np.repeat([0, 1, 2], 10), np.full(30, "T03")
    s = score(flat, truth, who, reference, ids[:1])
    assert s["balanced_accuracy_exact"] == "7/10" and s["pass"] is True
    assert np.mean([0.4, 1.0, 0.7]) < 0.7
    s = score([*flat[:26], (26, cells[0][1], 0, False), *flat[27:]], truth, who, reference, ids[:1])
    assert s["balanced_accuracy_exact"] == "2/3" and s["pass"] is False

    uneven = [(0, rows_of(counts, ids)[0][1])] * 98 + [(1, rows_of(counts, ids)[0][1]), (2, rows_of(counts, ids)[2][1])]
    uneven = list(label_all(uneven, reference))
    s = score(uneven, type_of, animal, reference, ids[:1])
    assert s["recall"] == {"a": 1.0, "b": 0.0, "c": 1.0} and s["balanced_accuracy"] == 2 / 3 and s["pass"] is False
    assert s["recall_per_animal"]["T01"]["b"] == 0.0
    assert stops(score, uneven[:98], type_of, animal, reference, ids[:1])

    calls = iter((counts, counts + 1))
    assert stops(two_builds, lambda: rows_of(next(calls), ids), type_of, list("abc"), ids, ids, ids[:1])


def test_inputs(tmp):
    genes, table, out, gtf = tmp / "g.gz", tmp / "map.tsv", tmp / "x.tsv", tmp / "a.gtf.gz"
    with gzip.open(genes, "wt", newline="") as f:
        f.write("n1\nn2\nn3\nn4\n")
    table.write_text("row_index\tname\tgene_id\n4\tn4\t40\n1\tn1\t7\n2\tn2\t20\n", newline="\n")
    out.write_text("target_name\tgene_id\nt\t20\n", newline="\n")
    ids, allowed, mapped, excluded = gene_sets(genes, table, out)
    assert ids.tolist() == [7, 0, 0, 40] and allowed.tolist() == [7, 40] and (mapped, excluded) == (3, 1)
    out.write_text("target_name\tgene_id\nt\t21\n", newline="\n")
    assert stops(gene_sets, genes, table, out)
    out.write_text("target_name\tgene_id\nt\t40\n", newline="\n")
    for wrong in ("4\tn4\t40\n1\tn1\t40\n", "4\tn4\t40\n2\tn1\t7\n", "4\tn4\t40\n1\tn9\t7\n"):
        table.write_text("row_index\tname\tgene_id\n" + wrong, newline="\n")
        assert stops(gene_sets, genes, table, out)
    with gzip.open(gtf, "wt", newline="") as f:
        f.write('#x\nM\ts\tgene\t1\t2\t.\t+\t.\tgene_id "q"; db_xref "GeneID:12";\n'
                'M\ts\texon\t1\t2\t.\t+\t.\tdb_xref "GeneID:13";\nN\ts\tgene\t1\t2\t.\t+\t.\tdb_xref "GeneID:14";\n')
    assert mito_ids(gtf, "M").tolist() == [12]


def test_design():
    animals = [f"A{i:02d}" for i in range(12)]
    links = pd.DataFrame({"samplename": [f"s{i}" for i in range(13)], "animal": [*animals, "A00"]})
    df = pd.DataFrame([(f"s{i % 12}", "x", "ab"[(i // 12) % 2]) for i in range(12 * 8)] + [("s12", "GE", "c")] * 3,
                      columns=["samplename", "refined_region", "cell_subclass"])
    recorded = {"first_qualifying_seed": 0, "build": [{"animal": a} for a in animals[::2]],
                "test": [{"animal": a} for a in animals[1::2]]}
    size = {"n_samples": 13, "n_kept_samples": 12, "n_kept": 96, "n_types": 2}

    def go(df=df, links=links, recorded=recorded, **other):
        return design(df, links, recorded, **{**size, **other})

    side, type_of, animal, types = go()
    assert types == ["a", "b"] and (side[96:] == "dropped").all() and (type_of[96:] == -1).all() and animal[98] == "A00"
    assert side[:3].tolist() == ["build", "test", "build"] and np.bincount(type_of[side == "test"]).tolist() == [24, 24]
    assert stops(lambda: go(links=links[:-1]))                                       # a sample without an animal
    assert stops(lambda: go(links=links[:-1], n_samples=12))
    assert stops(lambda: go(links=pd.concat([links, links[:1]]), n_samples=14))      # a sample listed twice
    assert stops(lambda: go(links=links.assign(animal=[*animals, "A99"])))           # an animal without a side
    assert stops(lambda: go(recorded={**recorded, "test": recorded["build"]}))       # the same animals on both sides
    assert stops(lambda: go(recorded={**recorded, "first_qualifying_seed": 1}))
    assert stops(lambda: go(n_kept_samples=11)) and stops(lambda: go(n_types=3)) and stops(lambda: go(n_kept=95))
    assert stops(lambda: go(df=df.assign(cell_subclass=[None, *df.cell_subclass[1:]])))
    gone = df.assign(samplename=["s0" if s == "s2" else s for s in df.samplename[:-1]] + ["s2"])
    assert stops(lambda: go(df=gone, n_kept_samples=11))                             # an animal left with dropped cells only
    few = df.assign(cell_subclass=["b" if i % 2 and i < 60 else x for i, x in enumerate(df.cell_subclass)])
    assert stops(lambda: go(df=few))                                                 # under 20 cells of a type on one side


def test_reserve(tmp):
    names = ("GITHUB_REPOSITORY", "GITHUB_TOKEN", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_JOB")
    before = {n: os.environ.pop(n, None) for n in names}
    made = set()

    class Answer:
        status = 201
        __enter__ = lambda self: self  # noqa: E731
        __exit__ = lambda self, *a: None  # noqa: E731

    def server(request, timeout):
        if request.get_method() == "DELETE":
            made.remove(request.full_url.split("/git/")[1])
            answer = Answer()
            answer.status = 204
            return answer
        body = json.loads(request.data)
        ref = body["ref"]
        assert body["sha"] == TAG_COMMIT
        if ref in made:
            raise urllib.error.HTTPError(request.full_url, 422, "Reference already exists", None, None)
        made.add(ref)
        return Answer()

    try:
        assert stops(reserve, server) and not made                                   # no token: no scoring
        assert stops(require_job) and stops(run)                                     # not on Actions
        os.environ.update(dict(zip(names, ("o/r", "t", "1", "1", "run"), strict=True)))
        assert stops(require_job) and stops(run) and not made                        # another job, even with a token
        os.environ["GITHUB_JOB"] = JOB
        assert require_job() is None
        assert probe(server) is None and not made
        assert reserve(server) is None and made == {f"refs/tags/{TAG}"}
        assert stops(reserve, server)                                                # a second runner
        assert probe(server) is None and made == {f"refs/tags/{TAG}"}                # the probe leaves the real tag alone

        def lax(request, timeout):
            return Answer()

        def closed(request, timeout):
            raise urllib.error.HTTPError(request.full_url, 403, "no", None, None)

        def dead(request, timeout):
            raise urllib.error.URLError("no route")

        assert all(stops(probe, s) for s in (lax, closed, dead)) and stops(reserve, closed) and stops(reserve, dead)

        # a crash between the reservation and the score: a fresh runner, with nothing on its disk, cannot score
        made.clear()
        counts, type_of, animal, ids = planted()
        opened = []

        def runner(name, crash):
            def make(side):
                opened.append(side)
                for x in rows_of(counts, ids):
                    if (animal[x[0]] < "T03") == (side == "build"):
                        yield x
                        if side == "test" and crash:
                            raise SystemExit("killed")

            result = {}
            stopped = stops(steps, make, type_of, animal, list("abc"), ids, ids, ids[:1], tmp / f"{name}.npz", result,
                            lambda r: None, lambda: reserve(server))
            return stopped, "score" in result

        assert runner("first", True) == (True, False) and opened == ["build", "build", "test"] and len(made) == 1
        opened.clear()
        assert runner("fresh", False) == (True, False) and opened == ["build", "build"]
        Answer.status = 200
        made.clear()
        assert stops(reserve, server)
    finally:
        for n, v in before.items():
            os.environ.pop(n, None)
            if v is not None:
                os.environ[n] = v


def selftest():
    test_transform_and_label()
    test_markers()
    test_build()
    test_design()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        test_reader(tmp)
        test_steps(tmp)
        test_reserve(tmp)
        test_inputs(tmp)
    print("selftest PASS")


if __name__ == "__main__":
    {"run": run, "probe": probe, "links": links, "selftest": selftest}[sys.argv[1]]()
