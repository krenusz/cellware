"""LEAD-1216 A18. Training-only, post hoc checks of the frozen A17 result."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache, partial
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lead1216_a17 as a17  # noqa: E402
import numpy as np  # noqa: E402
from lead1216_a17 import Stop, a12, a16, lc  # noqa: E402
from scipy.linalg import block_diag  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.special import log_softmax, logsumexp, softmax  # noqa: E402

LIMITS = "Post hoc. " + a17.LIMITS + " No outcome identifies biological progenitor classes."
DONORS = tuple(f"D{i:02}" for i in range(1, 9))
OMISSIONS = tuple("F1_" + code for code in DONORS)
SWEEPS = (1000, 2000, 4000, 8000)
CLASSES = range(1, 13)
N0, NSETS = 200, 500
original_splits = a16.splits


def stream(*parts):
    return np.random.SeedSequence([18261226, *parts])


def subset(d, ids):
    n = d.N[ids]
    return a16.Data(n, d.animal[ids], d.group[ids], d.X[ids], np.repeat(np.arange(len(n)), n),
                    d.lab[np.isin(d.cc, ids)], d.K0, d.target_nt[ids], d.n_all[ids], d.null_share)


def omit(layout, d, code):
    """d is already the scoring set in key order. Keep baseline columns unchanged."""
    levels = layout["coding"]["donor"]["levels"]
    i = levels.index(code)
    keep = np.flatnonzero(d.animal != i)
    rank = np.full(len(d.N), -1)
    rank[keep] = np.arange(len(keep))
    folds = [(rank[tr][rank[tr] >= 0], rank[te][rank[te] >= 0])
             for tr, te in original_splits(np.arange(len(d.N)))]
    sub = subset(d, keep)
    groups = a17.group_codes(layout)[:, 1] != i
    sub = sub._replace(animal=sub.animal - (sub.animal > i),
                       group=(groups.cumsum()-1)[sub.group])
    coding = dict(layout["coding"], donor=dict(levels=[k for k in levels if k != code]))
    groups_left = [g for g in layout["groups"] if g["donor"] != code]
    reduced = dict(layout, coding=coding, groups=groups_left)
    return a17.with_groups(reduced, sub, np.arange(len(keep))), sub, folds


def band(n):
    return np.searchsorted([3, 5, 9], n)


class Bands(a12.AnimalDesign):
    """Reuse J and J' slots as the first two bands. Append two identical J bases."""
    def __init__(self, K, p):
        super().__init__(K, p, 1., 10.)
        pairs = len(self.pairs)
        self.starts = (self.J0, self.Jp0, self.n_params, self.n_params+pairs)
        idx = self.idx[:, self.cf:self.cfl] - self.J0
        self.idx = np.hstack([self.idx, idx+self.starts[2], idx+self.starts[3]])
        self.idxm = self.idx.ravel()
        self.mask = np.ones_like(self.idx, bool)
        self.F += 2*K
        v = self.V[self.J0:self.Jp0]
        v = v[:, v.any(axis=0)]
        self.V = block_diag(self.V, v, v)
        self.n_params, self.n_free = self.V.shape
        self.S = np.r_[self.S, self.S[self.J0:self.W0]]
        extra = 2*v.shape[1]
        self.scale = np.r_[self.scale, np.ones(extra)]
        self.phi_pen = np.r_[self.phi_pen, np.ones(extra, bool)]
        self.phi_w = np.r_[self.phi_w, np.zeros(extra, bool)]
        self.Bas = self.V / self.S[:, None] * self.scale

    def extend(self, Z, animal):
        # Compute shared donor offsets from f before gating the four pair blocks.
        out = super().extend(Z, animal)
        f = Z[:, self.cf:self.cfl]
        b = band(np.rint(np.exp(Z[:, self.nh-1])))[:, None]
        out[:, self.cf:self.cfl] = f*(b == 0)
        out[:, self.cfl:self.cq] = f*(b == 1)
        return np.hstack([out, f*(b == 2), f*(b == 3)])


@lru_cache(maxsize=3)
def band_design(K, p, lam, drop_jp):
    if lam != 1 or drop_jp:
        raise Stop("unexpected band penalties")
    return Bands(K, p)


def band_weights(layout, D, theta, scenario, rng):
    shared = theta.copy()
    shared[D.J0:D.W0] = 0
    B = a17.weights(layout, D, shared, scenario, rng)
    out = np.repeat(B, 4, axis=0)
    idx = D.idx[:, D.cf:D.cfl] - D.J0
    for b, start in enumerate(D.starts):
        out[b::4, :, D.cf:D.cfl] += theta[start+idx]
    return out


@contextmanager
def configured(layout, check, folds=None):
    with a17.configured(layout, {}):
        if check == "F2":
            band_design.cache_clear()
            with (patch.object(a16, "design", band_design),
                  patch.object(a16, "weights", partial(band_weights, layout))):
                yield
        elif folds is not None:
            with patch.object(a16, "splits", lambda ids: folds):
                yield
        else:
            yield


def init_worker(layout, check, folds):
    global context
    context = configured(layout, check, folds)
    context.__enter__()


def stats(g, ks=()):
    result = lc.g_test(g)
    if not np.isfinite([result["t"], result["G"]]).all():
        raise a12.FoldProblem("invalid gain")
    return dict(G=result["G"], SE=lc.stats.sem(g), t=result["t"], n=len(g), K=list(ks))


def observed(d, mapper=map):
    ks = []
    g = a16.gains16(d, d.lab, np.arange(len(d.N)), 1., 1., ks=ks, mapper=mapper)
    return stats(g, ks)


def matrices(d):
    x = np.column_stack((np.ones(len(d.N)), d.X, np.log(d.N)))
    y = np.bincount(d.cc*d.K0+d.lab, minlength=len(d.N)*d.K0).reshape(-1, d.K0)
    return x, y.astype(float)


def update_beta(x, resp, beta):
    if len(beta.T) == 1:
        return beta
    if np.all(x == x[0]):
        # Constant design has an exact intercept-only solution.
        beta = np.zeros_like(beta)
        beta[0] = np.log(np.maximum(resp.mean(axis=0), 1e-300))
        return beta

    def objective(flat):
        w = flat.reshape(beta.shape)
        logs = log_softmax(x @ w, axis=1)
        grad = x.T @ (np.exp(logs)-resp)
        grad[1:] += w[1:]
        return -(resp*logs).sum()+.5*(w[1:]**2).sum(), grad.ravel()

    opt = minimize(objective, beta.ravel(), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=25))
    # Generalised EM: a short warm-started step is enough, as long as it does not lose ground.
    return opt.x.reshape(beta.shape) if opt.fun <= objective(beta.ravel())[0] else beta


def em(x, y, C, seed, trace=None):
    rng = np.random.default_rng(seed)
    beta = np.zeros((x.shape[1], C))
    prob = rng.dirichlet(np.ones(y.shape[1]), size=C)
    previous = -np.inf
    for it in range(2001):
        logs = np.log(prob)
        joint = log_softmax(x @ beta, axis=1) + y @ logs.T
        norm = logsumexp(joint, axis=1)
        value = norm.sum() + .5*logs.sum() - .5*(beta[1:]**2).sum()
        if trace is not None:
            trace.append(value)
        if it and abs(value-previous) < 1e-8*max(1., abs(previous)):
            return value, beta, prob
        if it == 2000 or not np.isfinite(value):
            break
        previous = value
        resp = np.exp(joint-norm[:, None])
        counts = resp.T @ y + .5
        prob = counts/counts.sum(axis=1, keepdims=True)
        beta = update_beta(x, resp, beta)
    raise a12.FoldProblem("class start did not converge")


def fit_classes(x, y, C, phase, fold=0):
    best = None
    for start in range(10):
        try:
            fit = em(x, y, C, stream(3, phase, C, fold, start))
        except (a12.FoldProblem, FloatingPointError):
            continue
        if best is None or fit[0] > best[0]:
            best = fit
    if best is None:
        raise a12.FoldProblem("no converged class fit")
    return best[1:]


def conditional(x, y, model):
    """One score per clone. The class is inferred from the other cells of the clone."""
    beta, prob = model
    logs = np.log(prob)
    joint = x @ beta + y @ logs.T
    rows, labels = np.nonzero(y)
    posterior = softmax(joint[rows]-logs.T[labels], axis=1)
    p = (posterior*prob.T[labels]).sum(axis=1)
    sums = np.bincount(rows, weights=y[rows, labels]*np.log(p), minlength=len(y))
    return sums/y.sum(axis=1)


def class_fold(job):
    x, y, tr, te, C, phase, i = job
    counts = y[tr].sum(axis=0).astype(int)
    mapping, _ = a16.rare_map16(np.repeat(np.arange(len(counts)), counts), len(counts))
    # Merge rare labels first, as M3 does, so that both models see the same labels.
    y = y @ np.eye(mapping.max()+1)[mapping]
    model = fit_classes(x[tr], y[tr], C, phase, i)
    return conditional(x[te], y[te], model)


def class_cv(d, choices, phase, mapper=map):
    x, y = matrices(d)
    folds = original_splits(np.arange(len(d.N)))
    jobs = [(x, y, tr, te, c, phase, i) for c in choices for i, (tr, te) in enumerate(folds)]
    scores = {c: np.empty(len(d.N)) for c in choices}
    for job, values in zip(jobs, mapper(class_fold, jobs), strict=True):
        scores[job[4]][job[3]] = values
    return scores


def choose(d, mapper=map):
    totals = {c: float(score @ d.N) for c, score in class_cv(d, CLASSES, 1, mapper).items()}
    return max(totals, key=totals.get), totals


def m3_fold(job):
    d, tr, te = job
    D, ts, Z, y, _ = a16.fit_pair(d, d.lab, tr, 1., 1.)
    take = np.isin(d.cc, te)
    lp = lc.logp(D, ts[1], Z[take], y[take])
    return np.bincount(d.cc[take], weights=lp, minlength=len(d.N))/d.N


def class_report(tune, score, mapper):
    C, totals = choose(tune, mapper)
    jobs = [(score, tr, te) for tr, te in original_splits(np.arange(len(score.N)))]
    m3 = sum(mapper(m3_fold, jobs))
    out = dict(C=C, tuning=totals, M3=m3.mean(), M3_sum=m3 @ score.N, scores={})
    for c, g in class_cv(score, [C], 2, mapper).items():
        delta = m3 - g
        out["scores"][str(c)] = dict(mean=g.mean(), total=g @ score.N, Delta=delta.mean(),
                                      SE=lc.stats.sem(delta), guard=bool(delta.mean() <= 0))
    return out


def draw_classes(d, model, rng):
    beta, prob = model
    x = np.column_stack((np.ones(len(d.N)), d.X, np.log(d.N)))

    def draw(p):
        return np.minimum((p.cumsum(axis=1) < rng.random((len(p), 1))).sum(axis=1), p.shape[1]-1)
    classes = draw(softmax(x @ beta, axis=1))
    return draw(prob[classes[d.cc]])


def generator(d, check, C=None):
    ids = np.arange(len(d.N))
    if check.startswith("F3"):
        levels, y = np.unique(d.lab, return_inverse=True)
        sub = d._replace(K0=len(levels), lab=y)
        return sub, fit_classes(*matrices(sub), C, 3)
    return a16.fit_generator(d, ids, 1.)


def simulated_score(d, lab):
    try:
        out = observed(d._replace(lab=lab))
        return out["t"], out["G"]
    except (RuntimeError, FloatingPointError):
        return a16.INF, None


def long_chain(d, theta, rng):
    D = a16.design(d.K0, d.X.shape[1], 1., False)
    B = a16.weights(D, theta, "C1", rng)
    state = lc.init_labels(d.N, d.K0, rng, "uniform")
    valid = np.arange(state.shape[1]) < d.N[:, None]
    results = []
    previous = 0
    for end in SWEEPS:
        state, _ = a17.gibbs_m2(D, B, d.group, d.N, d.X, rng, end-previous, state)
        results.append(simulated_score(d, state[valid])[0])
        previous = end
    return results


def simulate(job):
    d, generator_fit, check, i = job
    if check == "F0":
        return long_chain(d, generator_fit, np.random.default_rng(stream(0, i)))
    if check.startswith("F3"):
        rng = np.random.default_rng(stream(3, 4, len(generator_fit[1]), i))
        return simulated_score(d, draw_classes(d, generator_fit, rng))
    size = check == "F2"
    seed = stream(2, i) if size else stream(1, int(check[-2:]), i)

    def sample(D, B, group, N, X, rng, sweeps, init):
        groups = group*4 + band(N) if size else group
        return a17.gibbs_m2(D, B, groups, N, X, rng, 8000, init)

    # A16 adds 28,361,216 to a C1 index. Supply the independent A18 seed exactly.
    index = int(seed.generate_state(1, dtype=np.uint64)[0]) - 28361216
    with patch.object(lc, "gibbs", sample):
        return a16.simulate((d, generator_fit, 1., 1., "C1", index))


def real_fold(job):
    layout, check, d, tr, te = job
    with configured(layout, check):
        return a16.fold((d, d.lab, tr, te, 1., 1., False))


def prepare(layout, d, check):
    if check in OMISSIONS:
        return omit(layout, d, check[3:])
    return layout, d, None


def real_gain(layout, d, check, mapper):
    layout, sub, folds = prepare(layout, d, check)
    folds = folds or original_splits(np.arange(len(sub.N)))
    jobs = [(layout, check, sub, tr, te) for tr, te in folds]
    rows = list(mapper(real_fold, jobs))
    return stats(sum(r[2] for r in rows)/sub.N, [r[0] for r in rows])


def profile(check):
    # One full draw and rescore, excluding generator fitting shared across the shard.
    layout, d = a17.synthetic(2859, 10, 8, 8, 30)
    layout["coding"]["donor"]["levels"] = list(DONORS)
    for i, group in enumerate(layout["groups"]):
        group["donor"] = DONORS[i]
    layout, d, folds = prepare(layout, d, check)
    with configured(layout, check, folds):
        if check.startswith("F3"):
            # Fixed synthetic generator for timing only.
            model = (np.zeros((d.X.shape[1]+2, 5)), np.full((5, 10), .1))
        else:
            d, model = generator(d, check)
        start = perf_counter()
        values = simulate((d, model, check, 0))
        return dict(seconds_per_set=perf_counter()-start, n=len(d.N), failed=a16.INF in values)


def selftest():
    layout, d = a17.synthetic(60, 4, 3, 6, 4)
    with configured(layout, "F2"):
        out = observed(d)
        assert out["n"] == 60 and len(out["K"]) == 5
    x, y = matrices(d)
    history = []
    em(x, y, 2, stream(4), history)
    assert np.min(np.diff(history)) >= -1e-8
    return dict(synthetic=True, passed=True)


def metadata(layout, main):
    if (main["layout_sha"] != layout["layout_sha"] or main["lam2"] != 1 or main["lam3"] != 1
            or sorted(layout["coding"]["donor"]["levels"]) != list(DONORS)):
        raise Stop("incompatible A17 inputs")
    return dict(layout_sha=layout["layout_sha"], lam2=1., lam3=1., main_sha=a17.digest(main))


def validate(record, meta):
    if any(record.get(k) != v for k, v in meta.items()):
        raise Stop("incompatible layout, penalties or source results")


def real(layout, tune, d, main, mapper):
    original = real_gain(layout, d, "F0", mapper)
    if not all(abs(original[k]-main[k]) <= 1e-6 for k in ("G", "t")):
        raise Stop("A17 reproduction failed")
    return dict(check="real", A17=original, F3=class_report(tune, d, mapper),
                F1={c: real_gain(layout, d, c, mapper) for c in OMISSIONS},
                F2=real_gain(layout, d, "F2", mapper))


def real_key(record):
    # Bind every shard to the observed checks without depending on file timing.
    return a17.digest({k: record[k] for k in ("A17", "F3", "F1", "F2")})


def shard(layout, d, check, start, stop, observed_record=None):
    if check not in ("F0", "F3_C", "F3_5", "F2", *OMISSIONS):
        raise Stop("unknown check")
    if not 0 <= start < stop <= (N0 if check == "F0" else NSETS):
        raise Stop("invalid range")
    result = dict(check=check, start=start, stop=stop, sets=stop-start)
    C = None
    if observed_record is not None:
        result["real_sha"] = real_key(observed_record)
        if check.startswith("F3"):
            C = observed_record["F3"]["C"] if check == "F3_C" else 5
            if check == "F3_5" and observed_record["F3"]["C"] == 5:
                raise Stop("reuse F3_C for five classes")
            result["C"] = C
    layout, sub, folds = prepare(layout, d, check)
    with configured(layout, check, folds):
        sub, model = generator(sub, check, C)
    jobs = [(sub, model, check, i) for i in range(start, stop)]
    with ProcessPoolExecutor(workers(len(jobs)), initializer=init_worker,
                             initargs=(layout, check, folds)) as pool:
        rows = list(pool.map(simulate, jobs))
    if check == "F0":
        result["t"] = rows
    else:
        result["t"], result["G"] = zip(*rows, strict=True)
    return dict(result, failed=sum(a16.INF in r for r in rows))


def collect(records, check, meta, C=None):
    n = N0 if check == "F0" else NSETS
    values = np.full((n, 4) if check == "F0" else n, np.nan)
    for r in records:
        if r.get("check") != check:
            continue
        validate(r, meta)
        a, b = r["start"], r["stop"]
        if not 0 <= a < b <= n or not np.isnan(values[a:b]).all():
            raise Stop("invalid or overlapping ranges")
        v = np.asarray(r["t"], float)
        if (v.shape != values[a:b].shape or r.get("C") != C or np.isnan(v).any()
                or np.isneginf(v).any() or r["sets"] != b-a):
            raise Stop("incompatible shard")
        if int(np.isposinf(v).reshape(b-a, -1).any(axis=1).sum()) != r["failed"]:
            raise Stop("incorrect failure count")
        values[a:b] = v
    if np.isnan(values).any():
        raise Stop("incomplete ranges")
    return values


def upper(t, observed_t):
    return (1+int((t >= observed_t).sum()))/(1+len(t))


def summarise(records, meta, main):
    values = collect(records, "F0", meta)
    late = values[:, 2:]
    # A failed member of a late pair leaves the paired comparison undefined.
    diff, se, stable = (a16.paired_check(*late.T) if np.isfinite(late).all()
                        else (None, None, False))
    p = upper(values[:, -1], main["t"])
    f0 = dict(p=p, difference=diff, paired_SE=se, passed=stable and p < .05,
              failed=int(np.isinf(values).any(axis=1).sum()))
    if not f0["passed"]:
        return dict(F0=f0, reading="A17 fails the longer-sampling check")
    if all(r.get("check") == "F0" for r in records):
        return dict(F0=f0, reading="longer sampling passed, other checks pending")
    observed_records = [r for r in records if r.get("check") == "real"]
    if len(observed_records) != 1:
        raise Stop("expected exactly one real result")
    r = observed_records[0]
    validate(r, meta)
    if any(abs(r["A17"][k]-main[k]) > 1e-6 for k in ("G", "t")):
        raise Stop("incompatible observed result")
    frozen = dict(meta, real_sha=real_key(r))
    C = r["F3"]["C"]
    if C not in CLASSES:
        raise Stop("invalid class count")
    pc = upper(collect(records, "F3_C", frozen, C), main["t"])
    if C == 5 and any(s.get("check") == "F3_5" for s in records):
        raise Stop("duplicate five-class calibration")
    p5 = pc if C == 5 else upper(collect(records, "F3_5", frozen, 5), main["t"])
    chosen = r["F3"]["scores"][str(C)]
    if pc < .05:
        reading = "fitted classes do not reproduce the gain"
    elif chosen["Delta"] <= 0:
        reading = "a few hidden clone classes are enough, known in kind"
    else:
        reading = "inconclusive"
    f3 = dict(C=C, p=pc, p5_descriptive=p5, scores=r["F3"]["scores"], reading=reading,
              limit="No outcome identifies biological progenitor classes.")
    omissions = {}
    for key in OMISSIONS:
        observed_result = r["F1"][key]
        prob = upper(collect(records, key, frozen), observed_result["t"])
        omissions[key[3:]] = dict(G=observed_result["G"], p=prob)
    lost = [code for code, row in omissions.items() if row["p"] >= .05]
    f1 = dict(omissions=omissions, lost=lost, robust=not lost,
              limit="Losing detection need not imply dependence on a donor. Power also falls.")
    p2 = upper(collect(records, "F2", frozen), r["F2"]["t"])
    gain = r["F2"]["G"]
    f2 = dict(G=gain, sign=int(np.sign(gain)), p=p2,
              reading="persists beyond size-dependent pairs" if p2 < .05 else
              "not distinguishable from size-dependent pairs")
    stands = pc < .05 and not lost and p2 < .05
    return dict(F0=f0, F3=f3, F1=f1, F2=f2, stands=stands, p_value="approximate",
                reading="three-way lead stands" if stands else "three-way lead does not stand")


def workers(n):
    return min(n, os.cpu_count() or 1, 61 if os.name == "nt" else n)


def run(cmd, layout_path, main_path, *args):
    counts = {"real": 0, "f0": 2, "sets": 4, "summarise": 1}
    if counts.get(cmd) != len(args):
        raise Stop("invalid command or arguments")
    layout, main = a17.committed(layout_path), a17.committed(main_path)
    meta = metadata(layout, main)
    if cmd == "summarise":
        records = [json.loads(p.read_text(encoding="utf-8")) for p in Path(args[0]).rglob("*.json")]
        return meta | summarise(records, meta, main)
    r = None
    if cmd == "sets":
        r = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        validate(r, meta)
        if r["check"] != "real":
            raise Stop("expected observed checks")
    d = a17.load(layout, labels=True)
    tune, score = a17.split(d, len(DONORS))
    layout = a17.with_groups(layout, d, score)
    validate(main, a17.structure(layout, d, score) | dict(score_groups=layout["score_groups"]))
    scoring = subset(d, score)
    if cmd == "real":
        with ProcessPoolExecutor(workers(60), initializer=init_worker,
                                 initargs=(layout, "F0", None)) as pool:
            return meta | real(layout, subset(d, tune), scoring, main, pool.map)
    check = "F0" if cmd == "f0" else args[1]
    if cmd == "sets" and check == "F0":
        raise Stop("use f0 for longer sampling")
    return meta | shard(layout, scoring, check, int(args[-2]), int(args[-1]), r)


if __name__ == "__main__":
    try:
        cmd, *args = sys.argv[1:]
        start = perf_counter()
        if cmd == "selftest":
            check = os.getenv("A18_PROFILE")
            out = profile(check) if check else selftest()
            out.setdefault("seconds_per_set", perf_counter()-start)
            print(json.dumps(out, allow_nan=False))
        else:
            out = run(cmd, *args[:-1])
            out.update(seconds_per_set=(perf_counter()-start)/out.get("sets", 1), limits=LIMITS)
            Path(args[-1]).write_text(json.dumps(out, allow_nan=False, indent=2)+"\n",
                                      encoding="utf-8")
            print(json.dumps(dict(seconds_per_set=out["seconds_per_set"])))
    except Exception as exc:
        reason = str(exc) if isinstance(exc, Stop) else type(exc).__name__
        raise SystemExit(json.dumps(dict(error=reason))) from None
