"""LEAD-1216 A17. Only layout may precede committing the aggregate layout file."""
import hashlib
import io
import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, redirect_stdout
from functools import partial
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lead1216_a16 as a16  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lead1216_a16 import a12, lc, s1, tt  # noqa: E402

LIMITS = ("Exploratory, train only, few donors. Whether clone information influenced labels "
          "is unresolved. Penalties and fitted null come from the same donors. Second species "
          "in the same dataset, not an independent replication of the macaque run.")
EXPECTED = 3575
FACTORS = ("target", "donor", "stage", "library")
RUNNERS = 16  # parallel calibration jobs, for the six-hour rule


class Stop(ValueError):
    """Only fixed, non-identifying messages."""


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def pool(values, prefix, *, reference=None, minimum=20):
    """Sorted raw levels, pooled level last. Count ties follow name order."""
    counts = Counter(values)
    small = {k for k, n in counts.items() if k != reference and n < minimum}
    regular = sorted(counts.keys() - small)
    if reference is not None:
        regular.remove(reference)
        regular.insert(0, reference)
    elif small and regular and sum(counts[k] for k in small) < minimum:
        partner = min(regular, key=counts.get)
        regular.remove(partner)
        small.add(partner)
    index = {k: i for i, k in enumerate(regular)}
    index.update(dict.fromkeys(small, len(regular)))
    ids = np.array([index[k] for k in values])
    sizes = np.bincount(ids).tolist()
    ranked = sorted(range(len(sizes)), key=lambda i: -sizes[i])
    codes = [f"{prefix}{ranked.index(i)+1:02}" for i in range(len(sizes))]
    # String keys stay literal. Compound donor/stage keys use JSON pairs.
    mapping = {k if isinstance(k, str) else json.dumps(k): codes[v] for k, v in index.items()}
    table = dict(levels=codes, counts=dict(zip(codes, sizes, strict=True)),
                 pooled=codes[-1] if small else None, pooled_levels=len(small),
                 map_sha256=digest(mapping))
    return ids, table


def make_layout(units, cells):
    c = cells[cells.clone.isin(units.clone)]
    n = c.groupby("clone").size()
    before = int((n >= 3).sum())
    if before != EXPECTED:
        raise Stop("pre-species clone count mismatch")
    human = c[c.species == "human"]
    sizes = human.groupby("clone").size()
    sizes = sizes[sizes >= 3].sort_index()
    lost = before - len(sizes)
    if lost > .01 * before:
        raise Stop("species filter lost more than one percent of clones")
    u = units.set_index("clone").loc[sizes.index]
    human = human[human.clone.isin(sizes.index)]
    if u.isna().any().any() or human.lib.isna().any():
        raise Stop("missing design level")
    libs = pd.crosstab(human.clone, human.lib).sort_index(axis=1).idxmax(axis=1).loc[u.index]
    targets = u.target.astype(str)
    ref = [t for t in set(targets) if t.lower().replace("_", "-").startswith("non-target")
           or t.lower() in ("nt", "ntc", "non targeting")]
    if len(ref) != 1:
        raise Stop("expected one non-targeting reference")
    target, t = pool(targets, "T", reference=ref[0])
    donor, d = pool(list(zip(u.batch, u.stage, strict=True)), "D")
    if len(d["levels"]) < 2:
        raise Stop("fewer than two donor levels")
    # A donor absorbed into the pool also takes the pool stage, ordered last.
    stages = [(int(code == d["pooled"]), "" if code == d["pooled"] else name)
              for name, code in zip(u.stage, np.array(d["levels"])[donor], strict=True)]
    stage, s = pool(stages, "S", minimum=0)
    library, lib = pool(libs, "B")
    factors = dict(target=t, donor=d, stage=s, library=lib)
    codes = np.column_stack((target, donor, stage, library))
    triples, groups, counts = np.unique(codes[:, 1:], axis=0, return_inverse=True,
                                        return_counts=True)
    filled = [dict(donor=d["levels"][i], stage=s["levels"][j], library=lib["levels"][k],
                   clones=int(n)) for (i, j, k), n in zip(triples, counts, strict=True)]
    rows = sorted(np.column_stack((sizes.to_numpy(), codes)).tolist())
    layout = dict(before_species=before, lost=lost, clones=len(u), cells=int(sizes.sum()),
                  sizes={str(k): int(v) for k, v in sizes.value_counts().sort_index().items()},
                  coding=factors, groups=filled, layout_sha=digest(rows),
                  target_map_sha256=t["map_sha256"], limits=LIMITS)
    frame = pd.DataFrame(codes, columns=FACTORS, index=u.index)
    return layout, frame.assign(group=groups, n=sizes), human


def covariates(layout, codes):
    blocks = [np.eye(len(layout["coding"][key]["levels"]))[col, 1:]
              for key, col in zip(FACTORS, codes.T, strict=True)]
    return np.hstack(blocks)


def labelled(layout, frame, cells):
    text = cells.label.astype(str).str.strip().str.lower()
    null = cells.label.isna() | text.isin(["", "nan", "none", "na", "null"])
    ok = cells.loc[~null].sort_values("clone", kind="stable")
    kept = ok[ok.groupby("clone").clone.transform("size") >= 3]
    cc, keys = pd.factorize(kept.clone, sort=True)
    lab, names = pd.factorize(kept.label, sort=True)
    u = frame.loc[keys]
    X = covariates(layout, u[list(FACTORS)].to_numpy())
    return a16.Data(np.bincount(cc), u.donor.to_numpy(), u.group.to_numpy(), X, cc, lab,
                    len(names), u.target.to_numpy() == 0, u.n.to_numpy(), float(null.mean()))


def selected(node, tm, keep=None):
    """Unlike whole-column decoders, select rows at the HDF5 boundary."""
    if not isinstance(tm, s1.TrainMask):
        raise Stop("train mask required")
    mask = tm.mask.copy()
    if keep is not None:
        mask[mask] = keep
    if hasattr(node, "keys"):
        if "categories" in node:
            ids = node["codes"][mask]
            good = ids >= 0
            used, index = np.unique(ids[good], return_inverse=True)
            out = np.full(len(ids), None, dtype=object)
            if len(used):
                out[good] = np.asarray(s1._dec(node["categories"][used]), object)[index]
            return out
        return np.where(node["mask"][mask], None, s1._dec(node["values"][mask]))
    return s1._dec(node[mask])


def read_train(hc, hm, part_of, saved=None, labels=False):
    def safe(key):
        return s1._part_or_none(part_of, key)

    utm = s1.build_unit_train_mask(hc, safe)
    tm = s1.build_train_mask(hm, safe, donor_rewrite=False)
    u, c = hc["obs"], hm["obs"]
    units = pd.DataFrame(dict(clone=selected(u[u.attrs.get("_index", "_index")], utm),
                              batch=selected(u[s1.COL_BATCH_C], utm),
                              stage=selected(u[s1.COL_STAGE_C], utm),
                              target=selected(u[tt.COL_TARGET], utm)))
    if len(tt.P.train_only(s1.DATASET, units, "clone")) != len(units):
        raise Stop("unit mask mismatch")
    cells = pd.DataFrame(dict(clone=selected(c[s1.COL_CLONE], tm),
                              species=selected(c[s1.COL_SPECIES], tm),
                              lib=selected(c[s1.COL_LIB], tm)))
    layout, frame, human = make_layout(units, cells)
    if saved is not None and layout != saved:
        raise Stop("layout mismatch")
    if not labels:
        return layout
    if saved is None:
        raise Stop("committed layout required")
    keep = cells.index.isin(human.index)
    return labelled(layout, frame, human.assign(label=selected(c[s1.COL_PRED], tm, keep)))


def load(saved=None, labels=False):
    import h5py

    def opened(url):
        return h5py.File(io.BufferedReader(s1.HttpFile(url), buffer_size=1 << 20), "r")

    with redirect_stdout(io.StringIO()), opened(s1.CLONES) as hc, opened(s1.MERGED) as hm:
        return read_train(hc, hm, partial(tt.P.partition_of, s1.DATASET), saved, labels)


def committed(path):
    path = Path(path).resolve()
    rel = path.relative_to(HERE.parent).as_posix()
    raw = subprocess.check_output(["git", "show", "HEAD:" + rel], cwd=HERE.parent,
                                  stderr=subprocess.DEVNULL)
    saved = json.loads(raw)
    if saved != json.loads(path.read_text(encoding="utf-8")):
        raise Stop("layout differs from HEAD")
    return saved


def split(d, donors):
    rng = np.random.default_rng(0)
    tune = np.zeros(len(d.N), bool)
    for donor in range(donors):
        ids = rng.permutation(np.flatnonzero(d.animal == donor))
        tune[ids[:round(len(ids)/5)]] = True
    return np.flatnonzero(tune), np.flatnonzero(~tune)


def structure(layout, d, score):
    levels = layout["coding"]["donor"]["levels"]
    counts = np.bincount(d.animal, minlength=len(levels)).tolist()
    frequencies = sorted(np.bincount(d.lab).tolist(), reverse=True)
    return dict(N=int(d.N.sum()), K0=d.K0, n_clones=len(d.N), n_score=len(score),
                N_sha256=hashlib.sha256(d.N.astype("<i8").tobytes()).hexdigest(),
                null_share=d.null_share, layout_sha=layout["layout_sha"],
                donors=dict(zip(levels, counts, strict=True)),
                cells={f"L{i:02}": n for i, n in enumerate(frequencies, 1)})


def shuffle(job):
    d, score, l2, l3, i = job
    rng = np.random.default_rng(29261216+i)
    lab, ks = d.lab.copy(), []
    for donor in np.unique(d.animal[score]):
        take = np.isin(d.cc, score[d.animal[score] == donor])
        lab[take] = rng.permutation(lab[take])
    return a16.gains16(d, lab, score, l2, l3, ks=ks).mean(), ks


base_checks, base_tune = a16.checks, a16.tune16


def tune(d, ids, mapper=map):
    # Avoid building features for scoring clones in all 30 tuning jobs.
    N = d.N[ids]
    local = np.arange(len(ids))
    sub = a16.Data(N, d.animal[ids], d.group[ids], d.X[ids], np.repeat(local, N),
                   d.lab[np.isin(d.cc, ids)], d.K0, d.target_nt[ids], d.n_all[ids], d.null_share)
    return base_tune(sub, local, mapper)


def checks(layout, d, score, g):
    out = base_checks(d, score, g)
    out["donor"] = out.pop("animal")
    donor = layout["coding"]["donor"]
    if donor.get("pooled"):
        mask = d.animal[score] != donor["levels"].index(donor["pooled"])
        out["without_pool"] = dict(n=int(mask.sum()), G=g[mask].mean())
    targets = layout["coding"]["target"]["levels"]
    out["target"] = {}
    for i, code in enumerate(targets):
        mask = d.target_nt[score] if i == 0 else d.X[score, i-1] == 1
        out["target"][code] = dict(n=int(mask.sum()), G=g[mask].mean() if mask.sum() > 1 else None)
    return out


def group_codes(layout):
    levels = [layout["coding"][key]["levels"] for key in FACTORS[1:]]
    return np.array([[0] + [names.index(row[key]) for names, key in
                            zip(levels, FACTORS[1:], strict=True)] for row in layout["groups"]])


def with_groups(layout, d, score):
    """Record which donor-library groups occur among the scoring clones (prereg section 7)."""
    return dict(layout, score_groups=np.unique(d.group[score]).tolist())


def weights(layout, D, theta, scenario, rng):
    codes = group_codes(layout)
    donors = codes[:, 1]
    filled = np.isin(np.arange(len(codes)), layout.get("score_groups", range(len(codes))))
    n = len(D.Q)
    th = theta.copy()
    th[D.base_params:] *= {"C2": 1.5, "C3": 2.}.get(scenario, 1.)
    group = np.array([D.animal_theta(th, i) for i in donors])

    def offsets(count, jp=False):
        off = np.zeros((count, D.n_params))
        start = D.Jp0 if jp else D.J0
        off[:, start:start+len(D.pairs)] = rng.normal(0, .1 if jp else .3, (count, len(D.pairs)))
        off = np.array([D.project(o)[:D.base_params] for o in off])
        return off - off.mean(axis=0)

    if scenario in ("C4", "C5"):
        group += offsets(n, scenario == "C5")[donors]
    if scenario == "C6":
        for i in range(n):
            take = filled & (donors == i)
            if take.sum() > 1:
                group[take] += offsets(int(take.sum()))
    if scenario == "C7":
        b = covariates(layout, codes) @ th[:D.J0].reshape(D.K, D.nh)[:, 1:-1].T
        mean = np.mean([b[filled & (donors == i)].mean(axis=0)
                        for i in np.unique(donors[filled])], axis=0)
        group[:, :D.J0:D.nh] += b - mean
    return group[:, D.idx[:, :D.base_F]]


def compress(Z, y):
    """Same lexicographic order and weights as lc.compress, without structured row sorting."""
    order = np.lexsort((y, *Z.T[::-1]))
    z, labels = Z[order], y[order]
    different = (labels[1:] != labels[:-1]) | (z[1:] != z[:-1]).any(axis=1)
    first = np.r_[0, np.flatnonzero(different)+1]
    return z[first], labels[first], np.diff(np.r_[first, len(y)]).astype(float)


def basis(n):
    return lc.null_space(np.ones((1, n)))


def gibbs_m2(D, B, group, N, X, rng, sweeps, init):
    """Core systematic scan for W=0. Reuse group matrices instead of copying one per clone."""
    if B.shape[1] != D.K or B[:, :, D.cq:].any():
        raise Stop("expected pair model")
    lg = np.log(N.astype(float))
    h = np.column_stack((np.ones(len(N)), X, lg))
    H = np.einsum("nf,nkf->nk", h, B[group, :, :D.nh])
    J = B[:, :, D.cf:D.cfl].transpose(0, 2, 1)
    jp = B[:, :, D.cfl:D.cq].transpose(0, 2, 1)
    L = init.copy()
    C = np.zeros((len(N), D.K))
    scans = []
    for j in range(int(N.max())):
        ids = np.flatnonzero(N > j)
        np.add.at(C, (ids, L[ids, j]), 1.)
        groups = [(g, np.flatnonzero(group[ids] == g)) for g in np.unique(group[ids])]
        scans.append((ids, np.arange(len(ids)), groups, 1./(N[ids, None]-1), lg[ids, None]))
    for _ in range(sweeps):
        for j, (ids, rows, groups, inv, logn) in enumerate(scans):
            cm = C[ids]
            cm[rows, L[ids, j]] -= 1.
            f = cm * inv
            logits = H[ids]
            for g, ix in groups:
                fg = f[ix]
                logits[ix] += np.einsum("nl,lk->nk", fg, J[g])
                logits[ix] += np.einsum("nl,lk->nk", fg*logn[ix], jp[g])
            cs = np.cumsum(np.exp(logits - logits.max(axis=1, keepdims=True)), axis=1)
            draws = (cs < rng.random(len(ids))[:, None]*cs[:, -1:]).sum(axis=1)
            L[ids, j] = np.minimum(draws, D.K-1)
            cm[rows, L[ids, j]] += 1.
            C[ids] = cm
    return L, C


@contextmanager
def configured(layout, sets):
    """Bind A16 dependencies for this CLI process or a spawned worker. No layout in the cache."""
    donors = layout["coding"]["donor"]["levels"]
    if len(donors) < 2:
        raise Stop("fewer than two donor levels")
    a16.design.cache_clear()
    try:
        with (patch.multiple(a12, animal_basis=partial(basis, len(donors)), ANIMALS=donors,
                             LAYOUT_SHA256=layout["layout_sha"]),
              patch.multiple(a16, checks=partial(checks, layout), shuffle=shuffle, SETS=sets,
                             structure=partial(structure, layout), tune16=tune,
                             weights=partial(weights, layout)),
              patch.multiple(lc, compress=compress, gibbs=gibbs_m2)):
            yield
    finally:
        a16.design.cache_clear()


def init_worker(layout, sets):
    global worker_context
    worker_context = configured(layout, sets)
    worker_context.__enter__()


def plan(layout, reduced):
    sets = {"C1": 1000, **{f"C{i}": 250 if reduced else 500 for i in range(2, 8)}, "mixing": 100}
    codes = group_codes(layout)
    donors = codes[layout.get("score_groups", range(len(codes))), 1]
    if len(donors) == len(np.unique(donors)):
        del sets["C6"]
    return sets


def gibbs_seconds(d, ids, K):
    # Time only sampler work with zero weights and a separate synthetic seed.
    rng = np.random.default_rng(17)
    D = a16.design(K, d.X.shape[1], 1., False)
    B = np.zeros((int(d.group.max())+1, K, D.base_F))
    N = d.N[ids]
    init = lc.init_labels(N, K, rng, "uniform")
    start = perf_counter()
    lc.gibbs(D, B, d.group[ids], N, d.X[ids], rng, 20, init)
    return (perf_counter()-start) * 50


def analyse(layout, d, tune, score, mapper, workers):
    timing = {}

    def timed(fn, jobs):
        if fn is not shuffle:
            return mapper(fn, jobs)
        start = perf_counter()
        rows = list(mapper(fn, jobs))
        timing["shuffle_wall_per_set"] = (perf_counter()-start)/len(rows)
        return rows

    result = a16.analysis(d, tune, score, timed)
    # Freeze the schedule in MAIN before generating any calibration values.
    K = len(np.unique(d.lab[np.isin(d.cc, score)]))
    timing["gibbs_cpu_estimate"] = gibbs_seconds(d, score, K)
    seconds = timing["shuffle_wall_per_set"] + timing["gibbs_cpu_estimate"]/workers
    wall = seconds*4100/RUNNERS
    reduced = wall > 6*3600
    sets = plan(layout, reduced)
    timing.update(workers=workers, runners=RUNNERS, wall_4100=wall, reduced=reduced)
    return dict(result, timing=timing, sets=sets, score_groups=layout["score_groups"],
                C6_omitted="C6" not in sets)


def synthetic(n, K, donors, libs, targets):
    rng = np.random.default_rng(17)
    levels = {k: {"levels": [f"{k[0]}{i}" for i in range(size)]}
              for k, size in zip(FACTORS, (targets, donors, 3, libs), strict=True)}
    groups = [dict(donor=f"d{i % donors}", stage=f"s{i % donors % 3}", library=f"l{i}")
              for i in range(libs)]
    layout = dict(coding=levels, groups=groups, layout_sha="synthetic")
    group = np.arange(n) % libs
    codes = group_codes(layout)[group]
    codes[:, 0] = rng.integers(targets, size=n)
    N = rng.integers(3, 10, n)
    d = a16.Data(N, codes[:, 1], group, covariates(layout, codes), np.repeat(np.arange(n), N),
                 rng.integers(K, size=N.sum()), K, codes[:, 0] == 0, N, 0.)
    return layout, d


def profile_fold():
    layout, d = synthetic(2860, 11, 10, 20, 30)
    ids = np.arange(len(d.N))
    tr, te = a16.splits(ids)[0]
    with configured(layout, plan(layout, False)):
        start = perf_counter()
        D, ts, Z, y, times = a16.fit_pair(d, d.lab, tr, 1., 1.)
        test = np.isin(d.cc, te)
        for th in ts:
            lc.logp(D, th, Z[test], y[test])
        fold = perf_counter()-start
        gibbs = gibbs_seconds(d, ids, D.K)
    return dict(seconds_M2=times[0], seconds_M3=times[1], fold=fold, gibbs_estimate=gibbs,
                set_estimate=5*fold+gibbs, columns=d.X.shape[1], cells=len(d.cc))


def signal_test():
    layout, d = synthetic(300, 3, 3, 6, 3)
    rng = np.random.default_rng(16)
    ids = np.arange(len(d.N))
    N = np.full(len(ids), 3)
    lab = rng.integers(3, size=N.sum())
    d = d._replace(N=N, n_all=N, cc=np.repeat(ids, N), lab=lab)
    D = lc.Design(3, d.X.shape[1])
    th = np.zeros(D.n_params)
    th[D.W0:] = [12. if sum(t) % 3 == 0 else -6. for t in D.triples]
    L, _ = lc.gibbs(D, D.B(th)[None], ids*0, N, d.X, rng, 10, lab.reshape(-1, 3))
    with configured(layout, plan(layout, False)):
        null = a16.gains16(d, lab, ids, 1., 1.).mean()
        planted = a16.gains16(d, L.ravel(), ids, 1., 1.).mean()
    if not (null < .02 and planted > 0):
        raise Stop("synthetic check failed")
    return dict(null_G=null, planted_G=planted)


def run(cmd, *args):
    if cmd == "selftest":
        return dict(signal_test(), synthetic=True, profile=profile_fold())
    if cmd == "layout":
        return load()
    if cmd not in ("main", "structure", "summarise", "calibrate", "mixing"):
        raise Stop("unknown command")
    layout = committed(args[0])
    d = load(layout, labels=cmd != "summarise")
    if cmd != "summarise":
        tune, score = split(d, len(layout["coding"]["donor"]["levels"]))
        layout = with_groups(layout, d, score)
    sets = plan(layout, False)
    if cmd in ("calibrate", "mixing", "summarise"):
        main = json.loads(Path(args[1]).read_text(encoding="utf-8"))
        if cmd == "summarise":
            layout = dict(layout, score_groups=main["score_groups"])
        elif layout["score_groups"] != main["score_groups"]:
            raise Stop("incompatible main results")
        sets = plan(layout, main["timing"]["wall_4100"] > 6*3600)
        if main["sets"] != sets or main["layout_sha"] != layout["layout_sha"]:
            raise Stop("incompatible main results")
    with configured(layout, sets):
        if cmd == "summarise":
            return dict(a16.summarise(main, args[2]), sets=sets, C6_omitted="C6" not in sets)
        if cmd == "structure":
            tr = a16.splits(score)[0][0]
            D, _, _, _, times = a16.fit_pair(d, d.lab, tr, 1., 1.)
            timing = dict(seconds_M2=times[0], seconds_M3=times[1])
            print(json.dumps(timing))
            return dict(structure(layout, d, score), K=D.K, **timing)
        workers = os.cpu_count() or 1
        if os.name == "nt":
            workers = min(workers, 61)
        with ProcessPoolExecutor(workers, initializer=init_worker,
                                 initargs=(layout, sets)) as pool:
            if cmd == "main":
                return analyse(layout, d, tune, score, pool.map, workers)
            scenario = args[2] if cmd == "calibrate" else "mixing"
            if scenario not in sets or (cmd == "calibrate" and scenario == "mixing"):
                raise Stop("scenario outside frozen schedule")
            return a16.calibrate(d, score, main, scenario, int(args[-2]), int(args[-1]), pool.map)


if __name__ == "__main__":
    try:
        cmd, *args = sys.argv[1:]
        result = run(cmd, *args[:-1])
        text = json.dumps(dict(result, limits=LIMITS), indent=2, allow_nan=False)
        if cmd == "selftest":
            print(text)
        else:
            Path(args[-1]).write_text(text + "\n", encoding="utf-8")
    except Exception as exc:
        reason = str(exc) if isinstance(exc, (Stop, a12.FoldProblem)) else type(exc).__name__
        raise SystemExit(json.dumps(dict(error=reason, limits=LIMITS))) from None
