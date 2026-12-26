"""LEAD-1216 Amendment 16. Only selftest and summarise run without the train reader."""
import hashlib
import io
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lead1216_a12 as a12  # noqa: E402
import lead1216_core as lc  # noqa: E402
import lead1216_s1 as s1  # noqa: E402
import lead1216_traintable as tt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LIMITS = ("Exploratory, train only, 4 animals. Label provenance unresolved. "
          "Penalties and fitted null come from the same animals.")
SETS = {**{f"C{i}": 500 for i in range(2, 8)}, "C1": 1000, "mixing": 100}
INF = "Infinity"  # Strict JSON, parsed by float on input.
GROUP_AN = np.array([a12.ANIMALS.index(a) for a, _ in a12.CELLS])


class Data(NamedTuple):
    N: np.ndarray
    animal: np.ndarray
    group: np.ndarray
    X: np.ndarray
    cc: np.ndarray
    lab: np.ndarray
    K0: int
    target_nt: np.ndarray
    n_all: np.ndarray
    null_share: float


def covariates(an, lib, target):
    def one(v, n):
        return np.eye(n)[v, 1:]
    return np.hstack([one(target, 6), one(an, 4), one(a12.STAGE_OF[an], 3), one(lib, 5)])


def from_tables(units, cells, saved):
    res = tt.tables(units, cells)
    layout = tt.layout_rows(units, cells, res)
    tt.check_layout(layout, saved)
    raw = layout.to_csv(sep="\t", index=False, lineterminator="\n").encode()
    if hashlib.sha256(raw).hexdigest() != a12.LAYOUT_SHA256:
        raise ValueError("layout mismatch")

    # Freeze target and library levels before a whole level can disappear.
    targets = sorted(set(units.target.astype(str)))
    ref = next(t for t in targets if t.lower().replace("_", "-").startswith("non-target")
               or t.lower() in ("nt", "ntc", "non targeting"))
    levels = [ref] + [t for t in targets if t != ref]
    libs = sorted(set(cells.lib))
    text = cells.label.astype(str).str.strip().str.lower()
    null = cells.label.isna() | text.isin(["", "nan", "none", "na", "null"])
    ok = cells.loc[~null].sort_values("clone", kind="stable")
    kept = ok[ok.groupby("clone").clone.transform("size") >= 3]
    cc, keys = pd.factorize(kept.clone, sort=True)
    lab, names = pd.factorize(kept.label, sort=True)
    u = units.set_index("clone").loc[keys]
    an = (u.batch + "|" + u.stage).map(tt.ANIMAL).map(a12.ANIMALS.index).to_numpy()
    lib = kept.groupby("clone").lib.first().loc[keys].map(libs.index).to_numpy()
    group = np.array([a12.CELLS.index((a12.ANIMALS[a], a12.LIBS[b]))
                      for a, b in zip(an, lib, strict=True)])
    target = u.target.astype(str).map(levels.index).to_numpy()
    return Data(np.bincount(cc), an, group, covariates(an, lib, target), cc, lab,
                len(names), target == 0, u.n.to_numpy(), float(null.mean()))


def train_labels(node, tm):
    """Fetch the label rows of the train mask only. Other rows never enter an array here."""
    if not isinstance(tm, s1.TrainMask):
        raise PermissionError("TrainMask required")
    rows, codes = tm.mask, node["codes"] if "categories" in node else node
    if codes.shape != rows.shape:
        raise ValueError("label column and train mask differ in length")
    got = codes[rows]
    if codes is node:
        return np.array([x.decode() if isinstance(x, bytes) else x for x in got], dtype=object)
    names = np.array([x.decode() if isinstance(x, bytes) else x for x in node["categories"][:]],
                     dtype=object)
    return np.where(got >= 0, names[np.clip(got, 0, None)], None)


def load_real():
    import h5py

    def safe(key):
        return s1._part_or_none(lambda u: tt.P.partition_of(s1.DATASET, u), key)

    def opened(url):
        return h5py.File(io.BufferedReader(s1.HttpFile(url), buffer_size=1 << 20), "r")

    try:
        # Keep s1's HTTP retry messages out of the aggregate output.
        with redirect_stdout(io.StringIO()), opened(s1.CLONES) as hc, opened(s1.MERGED) as hm:
            utm = s1.build_unit_train_mask(hc, safe)
            units = pd.DataFrame({"clone": np.asarray(s1.read_index(hc, utm))})
            for name, col in (("batch", s1.COL_BATCH_C), ("stage", s1.COL_STAGE_C),
                              ("target", tt.COL_TARGET), ("guide", tt.COL_GUIDE)):
                units[name] = s1.read_col_rows(hc, col, utm).values
            units = tt.P.train_only(s1.DATASET, units, "clone")
            if len(units) != utm.mask.sum():
                raise ValueError("unit mask mismatch")
            tm = s1.build_train_mask(hm, safe, donor_rewrite=True)
            cols = dict(key=s1.COL_CLONE, lib=s1.COL_LIB, species=s1.COL_SPECIES,
                        cdonor=tt.COL_CELL_DONOR, cstage=s1.COL_STAGE_C)
            c = pd.DataFrame({k: s1.read_col_rows(hm, v, tm).values for k, v in cols.items()})
            c["label"] = train_labels(hm["obs"][s1.COL_PRED], tm)
        rewritten = c.key.map(lambda k: s1.parse_donor_key(k)[1].startswith("PCD"))
        c["clone"] = c.key.map(s1.rewrite_key)
        c = c[rewritten & (c.species == "macaque") & c.clone.isin(units.clone)]
        n = c.groupby("clone").size()
        u = units[units.clone.isin(n[n >= s1.MIN_CELLS].index)].copy()
        u["n"] = u.clone.map(n).astype(int)
        saved = json.loads(Path(tt.OUT + ".json").read_text(encoding="utf-8"))
        return from_tables(u, c[c.clone.isin(u.clone)], saved)
    except Exception as exc:
        raise RuntimeError(f"train load or layout check failed ({type(exc).__name__})") from None


def split(d):
    rng = np.random.default_rng(0)
    tune = np.zeros(len(d.N), bool)
    for a in range(4):
        ids = rng.permutation(np.flatnonzero(d.animal == a))
        tune[ids[:round(len(ids) / 5)]] = True
    return np.flatnonzero(tune), np.flatnonzero(~tune)


def rare_map16(labels, K0):
    m, K = lc.rare_map(labels, K0)
    counts = np.bincount(m[labels], minlength=K)
    if K >= 3 and not counts.all():
        m[counts[m] == 0] = np.argmin(np.where(counts, counts, np.inf))
        _, m = np.unique(m, return_inverse=True)
        K -= 1
    if K < 3:
        raise a12.FoldProblem("fewer than three levels")
    return m, K


@lru_cache(maxsize=3)  # Bound dense basis memory in long-lived workers.
def design(K, p, lam, drop_jp):
    D = a12.AnimalDesign(K, p, lam, 10.0)
    if drop_jp:
        keep = ~D.V[D.Jp0:D.W0].any(axis=0)
        D.V, D.Bas = D.V[:, keep], D.Bas[:, keep]
        D.scale, D.phi_pen, D.phi_w = D.scale[keep], D.phi_pen[keep], D.phi_w[keep]
        D.n_free = D.V.shape[1]
    return D


def fit_pair(d, lab, tr, lam2, lam3, drop_jp=False, *, merge=True):
    train = np.isin(d.cc, tr)
    m, K = rare_map16(lab[train], d.K0) if merge else (np.arange(d.K0), d.K0)
    D = design(K, d.X.shape[1], lam2, drop_jp)
    # Equivalent to Clones.design_cells, with the cached basis and both splits at once.
    y = m[lab]
    counts = np.zeros((len(d.N), K))
    np.add.at(counts, (d.cc, y), 1)
    cm = counts[d.cc]
    cm[np.arange(len(y)), y] -= 1
    Z = D.extend(D.features(cm, d.N[d.cc], d.X[d.cc]), d.animal[d.cc])
    z, labels, w = lc.compress(Z[train], y[train])
    theta, times = [], []
    for three, lam in enumerate((lam2, lam3)):
        if lam is None:
            break
        model = design(K, d.X.shape[1], lam, drop_jp)
        start = perf_counter()
        try:
            th = lc.fit(model, z, labels, lam, bool(three), theta[-1] if three else None,
                        maxiter=20000, w=w)  # prereg section 8
        except (RuntimeError, FloatingPointError) as exc:
            raise a12.FoldProblem(f"M{2+three} fit failed at penalty {lam}: {exc}") from exc
        times.append(perf_counter() - start)
        if not np.isfinite(th).all():
            raise a12.FoldProblem("nonfinite fit")
        theta.append(th)
    return D, theta, Z, y, times


def fold(job):
    d, lab, tr, te, l2, l3, drop = job
    D, theta, Z, y, _ = fit_pair(d, lab, tr, l2, l3, drop)
    test = np.isin(d.cc, te)
    p2, p3 = [lc.logp(D, th, Z[test], y[test]) for th in theta]
    if not np.isfinite([p2, p3]).all():
        raise a12.FoldProblem("nonfinite score")
    sums = np.bincount(d.cc[test], weights=p3 - p2, minlength=len(d.N))
    return D.K, (p2.sum(), p3.sum()), sums


def splits(ids):
    fs = lc.folds(ids, 5, 0)
    return [(np.concatenate(fs[:i] + fs[i+1:]), te) for i, te in enumerate(fs)]


def tune16(d, tune, mapper=map):
    folds = splits(tune)
    jobs = [(d, d.lab, tr, te, lam, lam, False) for lam in lc.LAM_GRID for tr, te in folds]
    rows = list(mapper(fold, jobs))
    scores = np.array([r[1] for r in rows]).reshape(-1, 5, 2).sum(axis=1)
    l2, l3 = [lc.LAM_GRID[i] for i in scores.argmax(axis=0)]
    edges = (lc.LAM_GRID[0], lc.LAM_GRID[-1])
    return dict(lam2=l2, lam3=l3, edge2=l2 in edges, edge3=l3 in edges,
                tune_K=[r[0] for r in rows[:5]], grid=lc.LAM_GRID,
                scores2=scores[:, 0].tolist(), scores3=scores[:, 1].tolist())


def gains16(data, lab, score, lam2, lam3, drop_jp=False, mapper=map, ks=None):
    jobs = [(data, lab, tr, te, lam2, lam3, drop_jp) for tr, te in splits(score)]
    rows = list(mapper(fold, jobs))
    if ks is not None:
        ks.extend(r[0] for r in rows)
    return sum(r[2] for r in rows)[score] / data.N[score]


def structure(d, score):
    counts = sorted(np.bincount(d.lab).tolist(), reverse=True)
    # Compare the entire ordered size vector without exporting a row per clone.
    return dict(N=int(d.N.sum()), K0=d.K0, n_clones=len(d.N), n_score=len(score),
                N_sha256=hashlib.sha256(d.N.astype("<i8").tobytes()).hexdigest(),
                null_share=d.null_share, layout_sha=a12.LAYOUT_SHA256,
                animals=dict(zip(a12.ANIMALS, np.bincount(d.animal, minlength=4).tolist(),
                                 strict=True)),
                cells={f"L{i:02}": n for i, n in enumerate(counts, 1)})


def shuffle(job):
    d, score, l2, l3, i = job
    rng = np.random.default_rng(29261216 + i)
    lab, ks = d.lab.copy(), []
    for a in range(4):
        take = np.isin(d.cc, score[d.animal[score] == a])
        lab[take] = rng.permutation(lab[take])
    return gains16(d, lab, score, l2, l3, ks=ks).mean(), ks


def checks(d, score, g):
    def avg(mask):
        return dict(n=int(mask.sum()), G=g[mask].mean() if mask.sum() > 1 else None)
    nt = d.target_nt[score]
    frac = d.N[score] / d.n_all[score]
    # Midranks keep ties together. Report actual inclusive upper cuts.
    ranks = (lc.stats.rankdata(frac) - 0.5) * 3 / len(g)
    groups = [ranks.astype(int) == k for k in np.unique(ranks.astype(int))]
    return dict(without3=avg(d.N[score] > 3), targeting=avg(~nt), non_targeting=avg(nt),
                animal={a: avg(d.animal[score] == i) for i, a in enumerate(a12.ANIMALS)},
                tertiles=[avg(mask) for mask in groups], fewer_groups=len(groups) < 3,
                cuts=[frac[mask].max() for mask in groups[:-1]])


def analysis(d, tune, score, mapper):
    out = structure(d, score) | tune16(d, tune, mapper)
    l2, l3 = out["lam2"], out["lam3"]
    ks, n = [], len(score)
    g = gains16(d, d.lab, score, l2, l3, mapper=mapper, ks=ks)
    se = lc.stats.sem(g)
    # Two-sided Student interval, with the clone as the unit.
    ci = g.mean() + np.array([-1, 1]) * lc.stats.t.ppf(.975, n-1) * se
    out.update(G=g.mean(), SE=se, t=lc.g_test(g)["t"], ci95=ci.tolist(),
               interval="not calibrated", K=ks, checks={},
               commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    for key, lam, drop in (("same_lambda", l2, False), ("without_jp", l3, True)):
        ks = []
        other = gains16(d, d.lab, score, l2, lam, drop, mapper, ks)
        out["checks"][key] = dict(n=n, G=other.mean(), K=ks)
    same = out["checks"]["same_lambda"]
    same["lambda"] = l2
    # A positive gain disappears if it becomes zero or negative at the common penalty.
    if out["G"] > 0 >= same["G"]:
        same["reading"] = "Gain disappears at lam2. The three-way reading is materially weaker."
    out["checks"].update(checks(d, score, g))
    vals, ks = zip(*mapper(shuffle, [(d, score, l2, l3, i) for i in range(20)]), strict=True)
    out["checks"]["shuffles"] = dict(n=n, mean=np.mean(vals), range=[min(vals), max(vals)],
                                     K=ks, net_G=g.mean()-np.mean(vals))
    return out


def weights(D, theta, scenario, rng):
    th = theta.copy()
    th[D.base_params:] *= {"C2": 1.5, "C3": 2.0}.get(scenario, 1.0)
    group = np.array([D.animal_theta(th, a) for a in GROUP_AN])
    if scenario in ("C4", "C5", "C6"):
        lib, jp = scenario == "C6", scenario == "C5"
        off = np.zeros((2 if lib else 4, D.n_params))
        start = D.Jp0 if jp else D.J0
        off[:, start:start+len(D.pairs)] = rng.normal(0, .1 if jp else .3,
                                                      (len(off), len(D.pairs)))
        off = np.array([D.project(o)[:D.base_params] for o in off])
        if lib:
            group[:2] += off
        else:
            group += (off - off.mean(axis=0))[GROUP_AN]
    if scenario == "C7":
        libs = np.array([a12.LIBS.index(b) for _, b in a12.CELLS])
        x = covariates(GROUP_AN, libs, np.zeros(5, int))
        b = x @ th[:D.J0].reshape(D.K, D.nh)[:, 1:-1].T
        group[:, :D.J0:D.nh] += b - (b[:2].mean(axis=0) + b[2:].sum(axis=0)) / 4
    return group[:, D.idx[:, :D.base_F]]


def simulate(job):
    d, theta, l2, l3, scenario, i = job
    mix = scenario == "mixing"
    rng = np.random.default_rng((30261216 if mix else 28261216 + 100000*int(scenario[1])) + i)
    D = design(d.K0, d.X.shape[1], l2, False)
    B = weights(D, theta, "C1" if mix else scenario, rng)
    L = lc.init_labels(d.N, D.K, rng, "uniform")
    result = []
    for _ in range(2 if mix else 1):
        L, _ = lc.gibbs(D, B, d.group, d.N, d.X, rng, 1000, L)
        lab = L[np.arange(L.shape[1]) < d.N[:, None]]
        try:
            g = gains16(d, lab, np.arange(len(d.N)), l2, l3)
            t, G = lc.g_test(g)["t"], g.mean()
            if not np.isfinite([t, G]).all():
                raise a12.FoldProblem("nonfinite statistic")
        except (RuntimeError, FloatingPointError):
            t, G = INF, None
        result.append(t)
    return tuple(result) if mix else (result[0], G)


def fit_generator(d, score, lam2):
    # Keep the original order of the levels, closing gaps left by tuning-only levels.
    levels, lab = np.unique(d.lab[np.isin(d.cc, score)], return_inverse=True)
    N = d.N[score]
    sub = Data(N, d.animal[score], d.group[score], d.X[score], np.repeat(np.arange(len(N)), N),
               lab, len(levels), d.target_nt[score], d.n_all[score], d.null_share)
    _, (theta,), _, _, _ = fit_pair(sub, lab, np.arange(len(N)), lam2, None, merge=False)
    return sub, theta


def calibrate(d, score, main, scenario, start, stop, mapper):
    if not 0 <= start < stop <= SETS[scenario]:
        raise ValueError("invalid set range")
    if any(main[k] != v for k, v in structure(d, score).items()):
        raise ValueError("incompatible main results")
    l2, l3 = main["lam2"], main["lam3"]
    sub, theta = fit_generator(d, score, l2)
    jobs = [(sub, theta, l2, l3, scenario, i) for i in range(start, stop)]
    rows = list(mapper(simulate, jobs))
    ts, other = zip(*rows, strict=True)
    return dict(scenario=scenario, start=start, stop=stop, lam2=l2, lam3=l3,
                layout_sha=a12.LAYOUT_SHA256, failed=sum(INF in r for r in rows), t=ts,
                **{"t2000" if scenario == "mixing" else "G": other})


def paired_check(early, later):
    delta = later.astype(float) - early.astype(float)
    diff, se = delta.mean(), lc.stats.sem(delta)
    return diff, se, bool(diff == 0 or abs(diff) < 3*se)


def summarise(main, directory):
    sets = {s: np.full(n, np.nan) for s, n in SETS.items()}
    later = np.empty(SETS["mixing"])
    for path in Path(directory).glob("*.json"):
        r = json.loads(path.read_text(encoding="utf-8"))
        if "scenario" not in r:
            continue
        s, a, b = r["scenario"], r["start"], r["stop"]
        if any(r[k] != main[k] for k in ("layout_sha", "lam2", "lam3")):
            raise ValueError("incompatible calibration")
        if not 0 <= a < b <= SETS[s] or not np.isnan(sets[s][a:b]).all():
            raise ValueError("overlap or invalid range")
        other = r["t2000" if s == "mixing" else "G"]
        if len(r["t"]) != b-a or len(other) != b-a:
            raise ValueError("wrong range length")
        sets[s][a:b] = r["t"]
        if s == "mixing":
            later[a:b] = other
        if sum(INF in pair for pair in zip(r["t"], other, strict=True)) != r["failed"]:
            raise ValueError("failure count mismatch")
    if any(np.isnan(v).any() for v in sets.values()):
        raise ValueError("missing sets")
    early = sets.pop("mixing")
    failed = ~np.isfinite(early) | ~np.isfinite(later)
    mix = dict(passed=False, failed=int(failed.sum()))
    out = dict(mixing=mix, G=main["G"], t=main["t"])
    if not failed.any():
        diff, se, mean_ok = paired_check(early, later)
        # Use the same linear percentile convention as for c95.
        q90 = np.percentile(np.r_[early, later], 90)
        a, b = early >= q90, later >= q90
        share_diff, share_se, share_ok = paired_check(a, b)
        mix.update(mean1000=early.mean(), mean2000=later.mean(), difference=diff, paired_SE=se,
                   mean_passed=mean_ok, pooled_q90=q90, share1000=a.mean(), share2000=b.mean(),
                   share_difference=share_diff, share_paired_SE=share_se, share_passed=share_ok,
                   passed=mean_ok and share_ok)
    if not mix["passed"]:
        return dict(out, reading="mixing failed, decide longer runs before calibration")
    p = {s: (1+int((v >= main["t"]).sum()))/(1+len(v)) for s, v in sets.items()}
    out.update(p=p, largest_p=max(p.values()), p_value="approximate",
               p_reason="The generating model was estimated from the scoring clones.")
    if max(p.values()) < .05 and main["G"] > 0:
        return dict(out, reading="lead")
    if p["C1"] < .05 <= max(p.values()):
        return dict(out, reading="fragile lead")
    # Linear percentile, including a possible infinite upper interpolation endpoint.
    c95 = max(np.inf if np.isinf(np.sort(v)[int(np.ceil(.95*(len(v)-1)))])
              else np.percentile(v, 95) for v in sets.values())
    return dict(out, reading="no three-way signal detected", upper95_uncalibrated=main["ci95"][1],
                c95=INF if np.isinf(c95) else c95,
                approximate_G80=INF if np.isinf(c95) else (c95+.842)*main["SE"])


def selftest(mapper):
    rng = np.random.default_rng(16)
    ids = np.arange(300)
    N = np.full(len(ids), 3)
    group = ids % 5
    lab = rng.integers(3, size=N.sum())
    d = Data(N, GROUP_AN[group], group, np.zeros((len(ids), 14)), np.repeat(ids, N),
             lab, 3, np.ones(len(ids), bool), N, 0.)
    null = gains16(d, lab, ids, 1., 1., mapper=mapper).mean()
    # Pure three-way interaction favouring label sums divisible by three.
    D = lc.Design(3, 14)
    th = np.zeros(D.n_params)
    th[D.W0:] = [12. if sum(t) % 3 == 0 else -6. for t in D.triples]
    L, _ = lc.gibbs(D, D.B(th)[None], ids*0, N, d.X, rng, 10, lab.reshape(-1, 3))
    planted = gains16(d, L.ravel(), ids, 1., 1., mapper=mapper).mean()
    assert null < .02 and planted > 0
    assert rare_map16(lab, 5)[1] == 3 and len(split(d)[0]) == 60
    assert not design(3, 14, 1., True).Bas[D.Jp0:D.W0].any()
    return dict(synthetic=True, null_G=null, planted_G=planted)


def run(cmd, *args):
    if cmd not in ("selftest", "structure", "main", "calibrate", "mixing", "summarise"):
        raise ValueError("unknown command")
    if cmd in ("calibrate", "mixing", "summarise"):
        main = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        if main["layout_sha"] != a12.LAYOUT_SHA256:
            raise ValueError("layout mismatch")
        if cmd == "summarise":
            return summarise(main, args[1])
    workers = os.cpu_count() or 1
    with ProcessPoolExecutor(min(workers, 61) if os.name == "nt" else workers) as pool:
        if cmd == "selftest":
            return selftest(pool.map)
        d = load_real()
        tune, score = split(d)
        if cmd == "structure":
            D, _, _, _, times = fit_pair(d, d.lab, splits(score)[0][0], 1., 1.)
            return dict(structure(d, score), K=D.K, seconds_M2=times[0], seconds_M3=times[1])
        if cmd == "main":
            return analysis(d, tune, score, pool.map)
        scenario = args[1] if cmd == "calibrate" else "mixing"
        return calibrate(d, score, main, scenario, int(args[-2]), int(args[-1]), pool.map)


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    try:
        result = run(command, *([] if command == "selftest" else args[:-1]))
        text = json.dumps(dict(result, limits=LIMITS), allow_nan=False, indent=2)
        if command == "selftest":
            print(text)
        else:
            Path(args[-1]).write_text(text + "\n", encoding="utf-8")
    except Exception as exc:
        reason = str(exc) if isinstance(exc, a12.FoldProblem) else type(exc).__name__
        raise SystemExit(json.dumps(dict(error=reason, limits=LIMITS))) from None
