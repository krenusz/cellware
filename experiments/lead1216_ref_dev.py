"""LEAD-1216-M6D: better reference classifiers, compared on the six build animals of GSE226451 only. Development, not validation.

Rules: PREREG_LEAD1216.md, Amendment 6, and EXPERIMENT_LOG.md, section LEAD-1216-M6D.
The checked parts of R3 (reader, transform, marker rule, gene sets, split) are imported and not changed.
Test-animal entries are discarded by the reader before any transform or sum. No query file is read.

    uv run python -I -X utf8 experiments/lead1216_ref_dev.py selftest
    python -I -X utf8 experiments/lead1216_ref_dev.py run             # GitHub Actions only
"""

import json
import os
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lead1216_ref_r3 as r3  # noqa: E402

OUT = r3.RESULTS / "ref_dev.json"
OBJECT = r3.REF / "ref_object_dev.npz"
JOB = "lead1216_ref_dev"

FOLDS = ("RMB05", "RMB06", "RMB08")      # held out one at a time: E62, E64, E77
NEAR = (*FOLDS, "RMB10")                 # E62 to E93
AGES = {"RMB03": "E43", "RMB05": "E62", "RMB06": "E64", "RMB08": "E77", "RMB10": "E93", "RMB12": "E110"}
NEURONS = ("Excitatory neurons", "Inhibitory neurons")
WATCHED = "CR"
R3_M0_SHA = "050e7362ba4e03b055a3d89312d7de905cada35f28d98a9dcdfbf3d17004a74b"  # the marker set of the failed run


class Config(NamedTuple):
    name: str
    model: str    # cosine or regression
    centre: str   # cells: mean over all training cells; types: plain mean of the type means
    near: bool    # train on E62 to E93 only


CONFIGS = (Config("1 R3 as run", "cosine", "cells", False), Config("2 type-centred, all ages", "cosine", "types", False),
           Config("3 type-centred, E62-E93", "cosine", "types", True), Config("4 regression, E62-E93", "regression", "", True))

MIN_CELLS = 20
BAR, GAIN, NEURON_BAR, TIE = Fraction(7, 10), Fraction(1, 20), Fraction(7, 10), Fraction(1, 100)
PENALTY = 0.01
MAX_ITER, GRADIENT_OK = 2000, 1e-4
BLOCK = 20_000


class Sums(NamedTuple):
    n: np.ndarray           # animals x types
    on_allowed: np.ndarray  # animals x types x allowed genes, sums of transformed values
    on_d: np.ndarray        # animals x types x D


class Plan(NamedTuple):
    train: np.ndarray    # indices of the training animals
    fitted: np.ndarray   # indices of the types that are fitted
    markers: np.ndarray  # M0 of this fold
    at: np.ndarray       # places in D of F = M0 and D


class Regression(NamedTuple):
    genes: np.ndarray
    slot: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    weights: np.ndarray    # types x F
    intercept: np.ndarray
    fallback: int
    types: tuple


# ---------------------------------------------------------------- training-side sums and fold plans

def sum_cells(cells, type_of, animal_index, shape, allowed, genes):
    """One pass over the build cells: sums per animal and type, from which every fold is made by adding animals."""
    s = Sums(np.zeros(shape, dtype=np.int64), np.zeros((*shape, len(allowed))), np.zeros((*shape, len(genes))))
    for cell, row in cells:
        key = animal_index[cell], type_of[cell]
        s.n[key] += 1
        for table, base in ((s.on_allowed, allowed), (s.on_d, genes)):
            place, values = r3.transform(row, base)
            table[key][place] += values
    return s


def fitted_types(n, train):
    """Types with at least MIN_CELLS cells in one training animal; the others are left out of everything."""
    return np.flatnonzero(n[sorted(train)].max(axis=0) >= MIN_CELLS)


def make_plan(s, train, allowed, genes, top=r3.TOP):
    train, fitted = np.array(sorted(train)), fitted_types(s.n, train)
    markers = r3.choose_markers(s.on_allowed[np.ix_(train, fitted)].sum(axis=0), s.n[np.ix_(train, fitted)].sum(axis=0),
                                allowed, top)
    return Plan(train, fitted, markers, np.searchsorted(genes, np.intersect1d(markers, genes)))


def overlap_ok(plan):
    return len(plan.at) >= r3.MIN_OVERLAP * len(plan.markers)


def slots(at, n_genes):
    slot = np.full(n_genes, -1, dtype=np.int64)
    slot[at] = np.arange(len(at))
    return slot


def cosine_reference(s, plan, centre, genes, types):
    """The R3 reference object, for the fitted types and training animals of a plan."""
    n = s.n[np.ix_(plan.train, plan.fitted)].sum(axis=0)
    sums = s.on_d[np.ix_(plan.train, plan.fitted, plan.at)].sum(axis=0)
    means = sums / n[:, None]
    middle = sums.sum(axis=0) / n.sum() if centre == "cells" else means.mean(axis=0)
    centroids = means - middle
    if ((centroids ** 2).sum(axis=1) == 0).any():
        return None
    return r3.Reference(genes, slots(plan.at, len(genes)), middle, centroids, int(np.argmax(n)),
                        tuple(types[t] for t in plan.fitted))


# ---------------------------------------------------------------- regression

def cell_weights(y, animal, k):
    """Each type weighs 1/k; within a type each training animal with at least MIN_CELLS of its cells weighs the same."""
    w = np.zeros(len(y))
    for t in range(k):
        sizes = np.bincount(animal[y == t])
        good = np.flatnonzero(sizes >= MIN_CELLS)
        for a in good:
            w[(y == t) & (animal == a)] = 1 / (k * len(good) * sizes[a])
    return w


def log_shares(logits):
    top = logits - logits.max(axis=1, keepdims=True)
    return top - np.log(np.exp(top).sum(axis=1, keepdims=True))


def fit_regression(x, y, w, k, penalty=PENALTY):
    """L2 multinomial regression on weighted-standardised values; the intercepts carry no penalty. None if not converged."""
    keep = w > 0
    x, y, w = x[keep], y[keep], w[keep]
    mean = w @ x
    x -= mean                      # x is already a copy
    sd = np.sqrt(sum(w[a:a + BLOCK] @ x[a:a + BLOCK] ** 2 for a in range(0, len(w), BLOCK)))
    sd[sd < 1e-12] = 1.0
    x /= sd
    p = x.shape[1]

    def objective(theta):
        weights, intercept = theta[:k * p].reshape(k, p), theta[k * p:]
        loss, by_weight, by_intercept = penalty / 2 * (weights ** 2).sum(), penalty * weights, np.zeros(k)
        for a in range(0, len(y), BLOCK):
            xb, yb, wb = x[a:a + BLOCK], y[a:a + BLOCK], w[a:a + BLOCK]
            logs = log_shares(xb @ weights.T + intercept)
            rows = np.arange(len(yb))
            loss -= wb @ logs[rows, yb]
            off = np.exp(logs)
            off[rows, yb] -= 1
            off *= wb[:, None]
            by_weight = by_weight + off.T @ xb
            by_intercept += off.sum(axis=0)
        return loss, np.r_[by_weight.ravel(), by_intercept]

    found = minimize(objective, np.zeros(k * p + k), jac=True, method="L-BFGS-B",
                     options={"maxiter": MAX_ITER, "maxfun": 2 * MAX_ITER, "gtol": 1e-6, "ftol": 1e-14, "maxcor": 20})
    loss, gradient = objective(found.x)
    info = {"iterations": int(found.nit), "loss": float(loss), "largest_gradient": float(np.abs(gradient).max()),
            "cells_with_weight": int(keep.sum())}
    if not np.isfinite(loss) or not np.isfinite(gradient).all() or info["largest_gradient"] > GRADIENT_OK:
        return None, info
    return (mean, sd, found.x[:k * p].reshape(k, p), found.x[k * p:]), info


def regression_reference(x, columns, y_all, animal, s, plan, genes, types):
    """x: cells x columns; columns: places in D of the columns; y_all, animal: of the same cells."""
    k = len(plan.fitted)
    place_of = np.full(len(types), -1)
    place_of[plan.fitted] = np.arange(k)
    use = np.isin(animal, plan.train) & (place_of[y_all] >= 0)
    y = place_of[y_all[use]]
    fit, info = fit_regression(x[np.ix_(use, np.searchsorted(columns, plan.at))], y, cell_weights(y, animal[use], k), k)
    if fit is None:
        return None, info
    n = s.n[np.ix_(plan.train, plan.fitted)].sum(axis=0)
    return Regression(genes, slots(plan.at, len(genes)), *fit, int(np.argmax(n)), tuple(types[t] for t in plan.fitted)), info


def load(path):
    """The saved object of either kind."""
    with np.load(path, allow_pickle=False) as z:
        kind = Regression if "weights" in z.files else r3.Reference
        plain = {"fallback": int, "types": lambda v: tuple(str(t) for t in v)}
        return kind(**{name: plain.get(name, np.asarray)(z[name]) for name in kind._fields})


# ---------------------------------------------------------------- labels

def row_sums(x, weights):
    """Rows x types. Each row is summed by itself, so its bits do not depend on the table (a matrix product can differ)."""
    return np.stack([(x * w).sum(axis=1) for w in weights], axis=1)


def label_table(x, empty, reference):
    """Type index within reference.types for each row of x, whose columns are the genes of F. Ties: lowest index."""
    given = np.empty(len(x), dtype=np.int64)
    for a in range(0, len(x), BLOCK):
        part = np.ascontiguousarray(x[a:a + BLOCK])
        if isinstance(reference, Regression):
            points, lost = row_sums((part - reference.mean) / reference.sd, reference.weights) + reference.intercept, False
        else:
            moved = part - reference.centre
            lost = (moved ** 2).sum(axis=1) == 0
            points = row_sums(moved, reference.centroids) / np.sqrt((reference.centroids ** 2).sum(axis=1))
        given[a:a + BLOCK] = np.where(empty[a:a + BLOCK] | lost, reference.fallback, np.argmax(points, axis=1))
    return given


def label_one(row, reference):
    """The same label for one cell alone, by the same code; this is what a later stage would use."""
    place, values = r3.transform(row, reference.genes)
    slot = reference.slot[place]
    x = np.zeros(int(reference.slot.max()) + 1)
    x[slot[slot >= 0]] = values[slot >= 0]
    return int(label_table(x[None], np.array([len(values) == 0]), reference)[0])


def feature_table(cells, row_of, n_rows, genes, columns):
    """(values at the columns, True where the D total is 0), one row per wanted cell."""
    x, empty = np.zeros((n_rows, len(columns))), np.zeros(n_rows, dtype=bool)
    slot = slots(columns, len(genes))
    for cell, row in cells:
        place, values = r3.transform(row, genes)
        to = slot[place]
        i = row_of[cell]
        x[i, to[to >= 0]] = values[to >= 0]
        empty[i] = len(values) == 0
    return x, empty


# ---------------------------------------------------------------- scores

def scored_types(n, folds, fitted_in_each_fit):
    """Types with at least MIN_CELLS cells in at least 2 held-out animals, and fitted in every fold of every configuration."""
    enough = (n[folds] >= MIN_CELLS).sum(axis=0) >= 2
    for fitted in fitted_in_each_fit:
        enough &= np.isin(np.arange(n.shape[1]), fitted)
    return np.flatnonzero(enough)


def summary(tables, scored, types, folds, animals):
    """tables: held-out animal x true type x given type. Recall is averaged over animals, then over the scored types."""
    recall, by_animal = {}, {}
    for t in scored:
        parts = {f: Fraction(int(tables[i, t, t]), int(tables[i, t].sum())) for i, f in enumerate(folds)
                 if tables[i, t].sum() >= MIN_CELLS}
        recall[types[t]] = sum(parts.values()) / len(parts)
        by_animal[types[t]] = {animals[f]: float(v) for f, v in parts.items()}
    whole = tables.sum(axis=0)
    true, given = whole.sum(axis=1), whole.sum(axis=0)
    w = types.index(WATCHED)
    return {
        "score_exact": sum(recall.values()) / len(recall), "recall_exact": recall,
        "recall_per_animal": by_animal,
        "pooled_recall": {types[t]: float(whole[t, t] / true[t]) for t in range(len(types)) if true[t]},
        "given_share": dict(zip(types, (given / given.sum()).tolist(), strict=True)),
        "true_share": dict(zip(types, (true / true.sum()).tolist(), strict=True)),
        WATCHED: {"true": int(true[w]), "given": int(given[w]), "right": int(whole[w, w])},
        "confusion_per_animal_rows_true_columns_given": tables.tolist(),
    }


def readable(report):
    out = {k: v for k, v in report.items() if not k.endswith("_exact")}
    if "score_exact" in report:
        out["score"], out["score_as_fraction"] = float(report["score_exact"]), str(report["score_exact"])
        out["recall"] = {t: float(v) for t, v in report["recall_exact"].items()}
    return out


def bars(baseline):
    """Set from configuration 1 before any other configuration is fitted."""
    return {"score": max(BAR, baseline["score_exact"] + GAIN), "each neuron recall": NEURON_BAR}


def choose(reports, bar):
    """Name of the first configuration within TIE of the best eligible one, or None. Configuration 1 is only the baseline."""
    eligible = {name: r["score_exact"] for name, r in reports.items() if name != CONFIGS[0].name and "stop" not in r
                and r["score_exact"] >= bar["score"] and all(r["recall_exact"][t] >= bar["each neuron recall"] for t in NEURONS)}
    return next((name for name, v in eligible.items() if v >= max(eligible.values()) - TIE), None)


# ---------------------------------------------------------------- the order of the step

def steps(make_cells, type_of, animal_of, types, allowed, genes, folds, near, object_path, result, checkpoint, top=r3.TOP,
          expected_markers=None):
    """make_cells(wanted) gives the wanted cells; type_of is -1 and animal_of '' for every cell that is not a build cell."""
    animals = sorted(set(animal_of) - {""})
    place = {a: i for i, a in enumerate(animals)}
    animal_index = np.array([place.get(a, -1) for a in animal_of])
    folds, near = [place[a] for a in folds], [place[a] for a in near]
    s = sum_cells(make_cells(animal_index >= 0), type_of, animal_index, (len(animals), len(types)), allowed, genes)

    # counts and the list of scored types, before any marker is chosen
    cohorts = {False: list(range(len(animals))), True: near}
    fitted = {is_near: [fitted_types(s.n, set(cohort) - {f}) for f in folds] for is_near, cohort in cohorts.items()}
    scored = scored_types(s.n, folds, [f for parts in fitted.values() for f in parts])
    result["animals"], result["types"] = animals, list(types)
    result["build_cells_per_animal_and_type"] = s.n.tolist()
    result["scored_types"] = [types[t] for t in scored]
    result["verdict"] = "started"
    checkpoint(result)
    if not {types.index(t) for t in NEURONS} <= set(scored.tolist()):
        result["verdict"] = "STOP: a neuron type cannot be scored"
        return checkpoint(result)

    def fit(config, plan, x, columns, y, who):
        if not overlap_ok(plan):
            return None, {"stop": "overlap of M0 and D below 0.70"}
        if config.model == "cosine":
            reference = cosine_reference(s, plan, config.centre, genes, types)
            return reference, {} if reference else {"stop": "a centroid has zero norm"}
        reference, info = regression_reference(x, columns, y, who, s, plan, genes, types)
        return reference, info if reference else {**info, "stop": "not converged"}

    def evaluate(config, plans, x, empty, columns, y, who):
        tables, notes = np.zeros((len(folds), len(types), len(types)), dtype=np.int64), []
        for i, (f, plan) in enumerate(zip(folds, plans, strict=True)):
            reference, info = fit(config, plan, x, columns, y, who)
            notes.append(info)
            if reference is None:
                return {"stop": info["stop"], "fits": notes}
            out = who == f
            given = plan.fitted[label_table(x[np.ix_(out, np.searchsorted(columns, plan.at))], empty[out], reference)]
            np.add.at(tables[i], (y[out], given), 1)
        return {**summary(tables, scored, types, folds, animals), "fits": notes}

    # the all-age models first, then the near-age ones: their markers are chosen only after the bars are written
    reports, full, bar = {}, {}, None
    result["plans"], result["configurations"] = {}, {}
    for is_near, cohort in cohorts.items():
        full[is_near] = make_plan(s, cohort, allowed, genes, top)
        if not is_near and expected_markers and r3.id_hash(full[is_near].markers) != expected_markers:
            raise SystemExit("the marker set of R3 is not reproduced")
        plans = [make_plan(s, set(cohort) - {f}, allowed, genes, top) for f in folds]
        result["plans"]["E62-E93" if is_near else "all ages"] = [
            {"left_out": animals[f], "train": [animals[a] for a in p.train],
             "not_fitted": [t for i, t in enumerate(types) if i not in p.fitted], "M0": len(p.markers), "F": len(p.at)}
            for f, p in zip(folds, plans, strict=True)]
        kept = np.flatnonzero(np.isin(animal_index, near if is_near else folds))    # cosine: only the cells to label
        row_of = np.full(len(animal_index), -1)
        row_of[kept] = np.arange(len(kept))
        columns = np.unique(np.concatenate([p.at for p in [full[is_near], *plans]]))
        x, empty = feature_table(make_cells(row_of >= 0), row_of, len(kept), genes, columns)
        y, who = type_of[kept], animal_index[kept]
        for config in (c for c in CONFIGS if c.near == is_near):
            reports[config.name] = evaluate(config, plans, x, empty, columns, y, who)
            result["configurations"][config.name] = readable(reports[config.name])
            if bar is None:
                if "stop" in reports[config.name]:
                    result["verdict"] = "STOP: configuration 1 cannot be scored"
                    return checkpoint(result)
                bar = bars(reports[config.name])
                result["bars_set_after_configuration_1"] = {k: float(v) for k, v in bar.items()}
            checkpoint(result)
        if not is_near:
            del x, empty, y, who      # released before the next table is made

    chosen = choose(reports, bar)
    result["chosen"] = chosen
    if chosen is None:
        result["verdict"] = "NO CANDIDATE: no configuration reaches the bars"
        return checkpoint(result)
    config = next(c for c in CONFIGS if c.name == chosen)
    plan = full[config.near]
    reference, info = fit(config, plan, x, columns, y, who)
    if reference is None:
        result["verdict"] = "STOP: final fit: " + info["stop"]
        return checkpoint(result)
    r3.save(reference, object_path)
    if r3.object_hash(load(object_path)) != r3.object_hash(reference):
        raise SystemExit("the saved object does not read back the same")
    result["final_fit"] = {**info, "train": [animals[a] for a in plan.train], "types": list(reference.types),
                           "markers": len(plan.at), "object_sha256": r3.object_hash(reference),
                           "object_file_sha256": r3.sha256_file(object_path)}
    result["verdict"] = "CANDIDATE FROZEN: development only, not validated"
    return checkpoint(result)


# ---------------------------------------------------------------- real inputs

def subtype_counts(df, type_of, animal):
    """Build cells per type, subtype and animal; a cell without a subtype is counted under 'none'."""
    names = sorted(set(animal) - {""})
    table = df.assign(animal=animal, cell_subtype=df.cell_subtype.fillna("none"))[type_of >= 0]
    table = table.groupby(["cell_subclass", "cell_subtype", "animal"]).size().unstack(fill_value=0)[names]
    return {"columns": names, "rows": [[*key, *row.tolist()] for key, row in table.iterrows()]}


def build_side(df, links, recorded, ages=AGES, **size):
    """The R3 split and its checks; everything that is not a build cell loses its type and animal here."""
    if {x["animal"]: x["age"] for x in recorded["build"]} != ages:
        raise SystemExit("build animals or ages differ from the registered ones")
    side, type_of, animal, types = r3.design(df, links, recorded, **size)
    build = side == "build"
    type_of, animal = np.where(build, type_of, -1), np.where(build, animal, "")
    return type_of, animal, types, subtype_counts(df, type_of, animal)


def run():
    if os.environ.get("GITHUB_JOB") != JOB:
        raise SystemExit("runs only in its own job on GitHub Actions")
    if OUT.exists() or OBJECT.exists():
        raise SystemExit("already run")
    selftest()
    inputs = {**r3.SHA, r3.LINKS: r3.LINKS_SHA, r3.D_LIST: r3.D_SHA}
    for path, expected in inputs.items():
        if r3.sha256_file(path) != expected:
            raise SystemExit(f"input hash differs: {path.name}")
    gene_ids, allowed, mapped, excluded = r3.gene_sets(r3.GENES, r3.GENE_MAP, r3.EXCLUSIONS)
    if (mapped, excluded, len(allowed)) != (r3.N_MAPPED, r3.N_EXCLUDED, r3.N_ALLOWED):
        raise SystemExit("gene counts differ from the registered ones")
    df = pd.read_csv(r3.split.META, sep="\t", usecols=["samplename", "refined_region", "cell_subclass", "cell_subtype"])
    recorded = json.loads(r3.FEASIBILITY.read_text(encoding="utf-8"))["4_splits"]["cell_subclass"]
    type_of, animal, types, subtypes = build_side(df, pd.read_csv(r3.LINKS, sep="\t", dtype=str), recorded)
    result = {"step": "LEAD-1216-M6D: development on the build animals, post hoc", "verdict": "counts only", "ages": AGES,
              "script_sha256": r3.sha256_file(Path(__file__)), "r3_script_sha256": r3.sha256_file(Path(r3.__file__)),
              "commit": os.environ.get("GITHUB_SHA"), "run_id": os.environ.get("GITHUB_RUN_ID"),
              "numpy": np.__version__, "scipy": scipy.__version__, "inputs": {p.name: h for p, h in inputs.items()},
              "build_cells_per_subtype": subtypes}

    def checkpoint(r):
        r3.write(OUT, json.dumps(r, indent=1) + "\n")
        print(r["verdict"], list(r.get("configurations", {})), flush=True)

    checkpoint(result)
    steps(lambda wanted: r3.read_cells(r3.MTX, gene_ids, wanted), type_of, animal, types, allowed, r3.read_ids(r3.D_LIST),
          FOLDS, NEAR, OBJECT, result, checkpoint, expected_markers=R3_M0_SHA)


# ---------------------------------------------------------------- made-up data

TYPES = [WATCHED, *NEURONS, "young only"]


def planted(seed=0, noise=False):
    """Six build animals and one test animal; CR is rare; 'young only' occurs in the first animal.
    In the youngest and oldest animals the two neuron types look exchanged, so training on all ages is worse by design."""
    rng = np.random.default_rng(seed)
    names = ["A43", "A62", "A64", "A77", "A93", "A99", "T50"]
    rate = np.ones((4, 100))
    for t in range(4):
        rate[t, 10 * t:10 * t + 10] += 12
    rate[0, 10:15] += 6
    rate[0, 20:25] += 6
    who, kind = [], []
    for a, name in enumerate(names):
        far = name in ("A43", "A99")
        for t, size in enumerate((25, 240 if far else 120, 220 if far else 110, 30 if a == 0 else 0)):
            who += [name] * size
            kind += [t] * size
    mixed = rng.permutation(len(who))
    who, kind = np.array(who)[mixed], np.array(kind)[mixed]
    looks = np.where(np.isin(who, ["A43", "A99"]), np.array([0, 2, 1, 3])[kind], kind)
    table = rng.poisson(np.ones_like(rate[kind]) if noise else rate[looks])
    test = who == "T50"
    return table, np.where(test, -1, kind), np.where(test, "", who), np.arange(1, 101) * 3


def cells_of(table, ids, wanted):
    return [(i, (ids[x > 0], x[x > 0])) for i, x in enumerate(table) if wanted[i]]


def go(tmp, name, data=None, **other):
    table, type_of, animal, ids = data or planted()
    log, result = [], {}

    def make_cells(wanted):
        log.append(np.flatnonzero(wanted))
        return cells_of(table, ids, wanted)

    steps(make_cells, type_of, animal, TYPES, ids, np.union1d(ids, [1, 1000]), ("A62", "A64", "A77"),
          ("A62", "A64", "A77", "A93"), tmp / f"{name}.npz", result, lambda r: log.append(json.loads(json.dumps(r))), top=10,
          **other)
    return result, log


def index_of(animal):
    names = sorted(set(animal) - {""})
    return np.array([names.index(a) if a else -1 for a in animal])


def test_steps(tmp):
    table, type_of, animal, ids = planted()
    result, log = go(tmp, "good")
    assert result["verdict"].startswith("CANDIDATE") and result["chosen"] == CONFIGS[2].name   # it ties with 4 and comes first
    assert result["final_fit"]["train"] == ["A62", "A64", "A77", "A93"] and result["final_fit"]["types"] == TYPES[:3]
    assert r3.object_hash(load(tmp / "good.npz")) == result["final_fit"]["object_sha256"]
    assert result["scored_types"] == TYPES[:3]                                      # the young type is not scored
    assert result["plans"]["all ages"][0]["not_fitted"] == []                  # but it is fitted when its animal is there
    assert all(p["not_fitted"] == ["young only"] for p in result["plans"]["E62-E93"])
    assert all(p["left_out"] not in p["train"] for plans in result["plans"].values() for p in plans)
    asked = [set(animal[c]) for c in log if isinstance(c, np.ndarray)]
    assert asked == [set(animal) - {""}, {"A62", "A64", "A77"}, {"A62", "A64", "A77", "A93"}]      # never the test animal
    states = [c for c in log if isinstance(c, dict)]
    assert states[0]["verdict"] == "started" and not {"plans", "configurations"} & set(states[0])   # counts before any marker
    assert list(states[1]["configurations"]) == [CONFIGS[0].name] and list(states[1]["plans"]) == ["all ages"]
    assert "bars_set_after_configuration_1" in states[1]                            # bars before any near-age marker

    # test-animal cells cannot change anything
    changed = table.copy()
    changed[animal == ""] = 7
    again, _ = go(tmp, "same", (changed, type_of, animal, ids))
    assert again["configurations"] == result["configurations"]
    assert again["final_fit"]["object_sha256"] == result["final_fit"]["object_sha256"]

    # nor can the cells of the animal left out change the model of its fold
    genes = np.union1d(ids, [1, 1000])
    changed[animal == "A62"] = table[animal == "A62"][:, ::-1]
    index = index_of(animal)
    keep = index >= 0
    columns = np.arange(len(genes))
    for near in (range(6), (1, 2, 3, 4)):
        made = []
        for t in (table, changed):
            cells = cells_of(t, ids, keep)
            s = sum_cells(cells, type_of, index, (6, 4), ids, genes)
            plan = make_plan(s, set(near) - {1}, ids, genes, 10)
            x, _ = feature_table(cells, np.cumsum(keep) - 1, int(keep.sum()), genes, columns)
            fitted, _ = regression_reference(x, columns, type_of[keep], index[keep], s, plan, genes, TYPES)
            made.append([r3.object_hash(cosine_reference(s, plan, c, genes, TYPES)) for c in ("cells", "types")]
                        + [r3.object_hash(fitted)])
        assert made[0] == made[1]

    nothing, _ = go(tmp, "noise", planted(noise=True))
    assert nothing["verdict"].startswith("NO CANDIDATE") and not (tmp / "noise.npz").exists()
    assert r3.stops(lambda: go(tmp, "wrong", expected_markers="x"))
    few = np.where((type_of == 1) & np.isin(animal, ["A62", "A64"]), "", animal)
    assert go(tmp, "few", (table, np.where(few == "", -1, type_of), few, ids))[0]["verdict"].startswith("STOP: a neuron")


def test_same_as_r3(tmp):
    """Configuration 1 on all animals is the R3 build; a table of cells and a cell alone get the same label."""
    table, type_of, animal, ids = planted(1)
    index = index_of(animal)
    keep = index >= 0
    table[np.flatnonzero(keep)[5]] = 0
    genes = np.union1d(ids[1:], [1, 1000])
    cells = cells_of(table, ids, keep)
    s = sum_cells(cells, type_of, index, (6, 4), ids, genes)
    plan = make_plan(s, range(6), ids, genes, 10)
    old, report = r3.build(cells, type_of, TYPES, ids, genes, ids[:1], 10)
    new = cosine_reference(s, plan, "cells", genes, TYPES)
    assert r3.id_hash(plan.markers) == report["M0_sha256"] and np.array_equal(old.slot, new.slot)
    assert np.allclose(old.centre, new.centre) and np.allclose(old.centroids, new.centroids) and old.fallback == new.fallback
    even = cosine_reference(s, plan, "types", genes, TYPES)
    assert np.allclose(even.centroids.mean(axis=0), 0) and np.allclose(even.centre, new.centre + new.centroids.mean(axis=0))

    columns = np.arange(len(genes))
    x, empty = feature_table(cells, np.cumsum(keep) - 1, int(keep.sum()), genes, columns)
    assert empty.sum() == 1
    fitted, info = regression_reference(x, columns, type_of[keep], index[keep], s, plan, genes, TYPES)
    assert info["largest_gradient"] <= GRADIENT_OK
    for reference in (new, even, fitted):
        together = label_table(x[:, plan.at], empty, reference)
        r3.save(reference, tmp / "one.npz")
        again = load(tmp / "one.npz")
        assert r3.object_hash(again) == r3.object_hash(reference)
        assert together.tolist() == [label_one(row, again) for _, row in cells]
        if not isinstance(reference, Regression):
            assert together.tolist() == [r3.label(row, reference)[0] for _, row in cells]


def test_near_ties():
    """Types that differ only in the last bits: the label must not depend on the other cells of the table."""
    rng = np.random.default_rng(5)
    x, one = rng.normal(size=(300, 37)), rng.normal(size=37)
    close = np.stack([one, one, one * (1 + 2e-16), one[::-1], np.nextafter(one, 9)])
    slot, empty, types = np.arange(37), np.zeros(300, dtype=bool), tuple("abcde")
    zero = np.zeros(37)
    for reference in (r3.Reference(slot, slot, zero + 0.1, close, 0, types),
                      Regression(slot, slot, zero + 0.1, zero + 1.3, close, np.zeros(5), 0, types)):
        together = label_table(x, empty, reference)
        assert len(set(together.tolist())) > 2
        assert together.tolist() == [int(label_table(x[i:i + 1], empty[:1], reference)[0]) for i in range(300)]
        assert np.array_equal(label_table(np.asfortranarray(x)[::-1], empty, reference), together[::-1])


def test_regression():
    rng = np.random.default_rng(3)
    y = np.repeat([0, 1, 2], (400, 60, 30))
    animal = np.r_[np.repeat([0, 1], (300, 100)), np.repeat([0, 1], (50, 10)), np.repeat([0, 1], (5, 25))]
    w = cell_weights(y, animal, 3)
    assert np.allclose(np.bincount(y, w), 1 / 3) and np.isclose(w.sum(), 1)
    assert np.isclose(w[(y == 0) & (animal == 0)].sum(), 1 / 6) and np.isclose(w[(y == 0) & (animal == 1)].sum(), 1 / 6)
    assert (w[(y == 1) & (animal == 1)] == 0).all() and (w[(y == 2) & (animal == 0)] == 0).all()

    x = rng.normal(size=(490, 4))
    x[:, 3] = 5.0                                                  # a constant column must not break the scaling
    x[np.arange(490), y] += 1.5
    before = x.copy()
    (mean, sd, weights, intercept), info = fit_regression(x, y, w, 3)
    assert np.array_equal(x, before) and np.allclose(weights[:, 3], 0) and info["largest_gradient"] <= GRADIENT_OK
    z = (x - mean) / sd

    def loss(b, c):
        return -(w * log_shares(z @ b.T + c)[np.arange(490), y]).sum() + PENALTY / 2 * (b ** 2).sum()

    # the objective is convex, so no small move may improve it
    assert np.isclose(loss(weights, intercept), info["loss"])
    for _ in range(50):
        assert loss(weights + 0.02 * rng.normal(size=weights.shape), intercept + 0.02 * rng.normal(size=3)) > info["loss"]
    assert fit_regression(np.full((490, 4), np.nan), y, w, 3)[0] is None


def test_scores():
    types, folds, animals = TYPES, [1, 2], ["a", "b", "c"]
    tables = np.zeros((2, 4, 4), dtype=np.int64)
    tables[0, 1, 1], tables[0, 1, 0] = 90, 10                      # 0.9 in b
    tables[1, 1, 1], tables[1, 1, 0] = 500, 500                    # 0.5 in c: the mean is 0.7, the pooled recall is not
    tables[0, 2, 2] = tables[1, 2, 2] = 20
    tables[0, 0, 0], tables[1, 0, 1] = 20, 19                      # 19 cells in c: that animal does not count
    s = summary(tables, np.array([0, 1, 2]), types, folds, animals)
    assert s["recall_exact"][types[1]] == Fraction(7, 10) and np.isclose(s["pooled_recall"][types[1]], 590 / 1100)
    assert s["recall_exact"][types[0]] == 1 and s["score_exact"] == Fraction(9, 10)
    assert s[WATCHED] == {"true": 39, "given": 530, "right": 20}

    def made(score, one=1, two=1):
        return {"score_exact": Fraction(score), "recall_exact": {NEURONS[0]: Fraction(one), NEURONS[1]: Fraction(two)}}

    one, two, three, _ = (c.name for c in CONFIGS)
    low = bars(made("0.5"))
    assert low["score"] == BAR and bars(made("0.68"))["score"] == Fraction(73, 100)
    assert choose({one: made("0.5"), two: made("0.80"), three: made("0.81")}, low) == two      # within 0.01: the earlier one
    assert choose({one: made("0.5"), two: made("0.79"), three: made("0.81")}, low) == three
    assert choose({two: made("0.9", one="0.69"), three: made("0.7")}, low) == three
    assert choose({two: made("0.69"), three: {"stop": "x"}}, low) is None
    high = bars(made("0.85"))                                      # the gain still counts, the baseline is never chosen
    assert choose({one: made("0.85"), two: made("0.88")}, high) is None
    assert choose({one: made("0.85"), two: made("0.90")}, high) == two
    assert choose({one: made("0.97"), two: made(1)}, bars(made("0.97"))) is None and choose({one: made("0.9")}, low) is None

    n = np.array([[50, 50, 50, 50], [20, 20, 19, 0], [20, 20, 20, 0], [0, 20, 5, 0]])
    assert scored_types(n, [1, 2, 3], [[0, 1, 2, 3], [0, 1, 2]]).tolist() == [0, 1]
    assert scored_types(n, [1, 2, 3], [[0, 1, 2, 3], [1]]).tolist() == [1]
    assert fitted_types(n, {3, 1}).tolist() == [0, 1]


def test_subtype_counts():
    df = pd.DataFrame({"cell_subclass": ["p", "p", "p", "q"], "cell_subtype": ["u", "u", None, "v"]})
    made = subtype_counts(df, np.array([0, 0, 0, -1]), np.array(["b", "a", "a", ""], dtype=object))
    assert made == {"columns": ["a", "b"], "rows": [["p", "none", 1, 0], ["p", "u", 1, 1]]}


def test_build_side():
    animals = [f"A{i:02d}" for i in range(12)]
    links = pd.DataFrame({"samplename": [f"s{i}" for i in range(13)], "animal": [*animals, "A00"]})
    df = pd.DataFrame([(f"s{i % 12}", "x", "ab"[(i // 12) % 2], "u") for i in range(96)] + [("s12", "GE", "c", "v")] * 3,
                      columns=["samplename", "refined_region", "cell_subclass", "cell_subtype"])
    recorded = {"first_qualifying_seed": 0, "build": [{"animal": a, "age": "E1"} for a in animals[::2]],
                "test": [{"animal": a, "age": "E2"} for a in animals[1::2]]}
    size = {"n_samples": 13, "n_kept_samples": 12, "n_kept": 96, "n_types": 2}
    type_of, animal, types, subtypes = build_side(df, links, recorded, dict.fromkeys(animals[::2], "E1"), **size)
    assert types == ["a", "b"] and set(animal) == {*animals[::2], ""} and (animal[96:] == "").all()     # dropped cells of A00
    assert ((type_of == -1) == (animal == "")).all() and (animal == "").sum() == 51
    assert subtypes == {"columns": animals[::2], "rows": [["a", "u", *[4] * 6], ["b", "u", *[4] * 6]]}
    assert r3.stops(lambda: build_side(df, links, recorded, dict.fromkeys(animals[::2], "E3"), **size))


def selftest():
    r3.selftest()
    test_regression()
    test_scores()
    test_near_ties()
    test_subtype_counts()
    test_build_side()
    with tempfile.TemporaryDirectory() as tmp:
        test_same_as_r3(Path(tmp))
        test_steps(Path(tmp))
    print("dev selftest PASS")


if __name__ == "__main__":
    {"run": run, "selftest": selftest}[sys.argv[1]]()
