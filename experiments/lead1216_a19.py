"""LEAD-1216 A19. Synthetic gate and guarded training-only comparison."""

import argparse
import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from scipy.special import log_softmax, logsumexp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lead1216_a18 as a18  # noqa: E402
import numpy as np  # noqa: E402
from lead1216_a18 import Stop, a16, a17, lc, minimize, softmax  # noqa: E402

ROOT = HERE / "results_lead1216"
LAYOUT = ROOT / "a17/layout.json"
SEED = 19261227
FREQ = np.array([4136, 3433, 2463, 1993, 1987, 1914, 1535, 1137, 391, 26, 18])
WORLD = ("W0a", "W0b", "W1")
AMPLITUDE = 0.475


def load_layout(path):
    if Path(path).resolve() != LAYOUT.resolve():
        raise Stop("unregistered layout")
    raw = LAYOUT.read_bytes().replace(b"\r\n", b"\n")
    if (
        hashlib.sha256(raw).hexdigest()
        != "5cffbd593ff85feda397b222e9d1dc11d47a7db64eb1ca586e8401bf44513fe5"
    ):
        raise Stop("layout pin")
    return json.loads(raw)


def rng(*parts):
    return np.random.default_rng([SEED, *parts])


def synthetic(layout):
    r = rng(0)
    group = r.permutation(
        np.repeat(np.arange(len(layout["groups"])), [g["clones"] for g in layout["groups"]])
    )
    sizes = layout["sizes"]
    n = r.permutation(np.repeat(list(map(int, sizes)), list(sizes.values())))
    codes = a17.group_codes(layout)[group]
    target = layout["coding"]["target"]
    codes[:, 0] = r.permutation(
        np.repeat(np.arange(len(target["levels"])), [target["counts"][k] for k in target["levels"]])
    )
    cc = np.repeat(np.arange(len(n)), n)
    d = a16.Data(
        n,
        codes[:, 1],
        group,
        a17.covariates(layout, codes),
        cc,
        np.zeros_like(cc),
        11,
        codes[:, 0] == 0,
        n,
        0.0,
    )
    _, ids = a17.split(d, len(layout["coding"]["donor"]["levels"]))
    if len(ids) != 2859:
        raise Stop("split")
    return a18.subset(d, ids)


DIRECTION = np.r_[rng(3).permutation([1, -1] * 4), 0, 0, 0]


def truth(d, r):
    f = FREQ / FREQ.sum()
    beta = np.vstack([np.log(f), rng(1).normal(0, 0.24, (d.X.shape[1], 11)), np.zeros(11)])
    return beta, (1 - r) * f + r * np.eye(11)


@lru_cache(maxsize=128)
def partition(n, r, j, w):
    """Exact count sampler. Sum within sign groups, then over the three group totals."""
    theta = (1 - r) * FREQ / FREQ.sum() + r * np.eye(11)
    m = np.arange(n + 1)
    k = m[:, None]
    rest = m - k
    groups = []
    for sign in (1, -1, 0):
        mass = np.zeros((11, n + 1))
        mass[:, 0] = 1
        steps = []
        for label in np.flatnonzero(DIRECTION == sign):
            # theta^k / k! times the diagonal pair factor.
            factor = np.ones_like(mass)
            factor[:, 1:] = np.cumprod(
                theta[:, label, None] * np.exp(j * m[:-1] / (n - 1)) / m[1:], axis=1
            )
            weights = factor[:, :, None] * mass[:, rest] * (rest >= 0)
            cdf = weights.cumsum(axis=1)
            mass = cdf[:, -1, :]
            steps.append((label, cdf / mass[:, None, :]))
        groups.append((mass, steps))
    plus, minus = np.triu_indices(n + 1)
    minus -= plus
    totals = np.column_stack([plus, minus, n - plus - minus])
    s = plus - minus
    triple = (s**3 - 3 * s * (plus + minus) + 2 * s) / 6
    weights = np.exp(w * triple / ((n - 1) * (n - 2)))[None, :]
    for col, (mass, _) in enumerate(groups):
        weights = weights * mass[:, totals[:, col]]
    norm = weights.sum(axis=1)
    return norm, weights.cumsum(axis=1) / norm[:, None], totals, groups


def draw(d, r, j, w, random):
    model = truth(d, r)
    if not j and not w:
        return a18.draw_classes(d, model, random)
    prior = softmax(a18.matrices(d)[0] @ model[0], axis=1)
    counts = np.zeros((len(d.N), 11), int)
    for n in np.unique(d.N):
        ids = np.flatnonzero(d.N == n)
        norm, cdf, totals, groups = partition(int(n), r, j, w)
        prob = prior[ids] * norm

        def choose(cumulative):
            return (cumulative < random.random((len(cumulative), 1))).sum(axis=1)

        cls = choose(prob.cumsum(axis=1) / prob.sum(axis=1, keepdims=True))
        selected = totals[choose(cdf[cls])]
        for left, (_, steps) in zip(selected.T, groups, strict=True):
            for label, distribution in reversed(steps):
                num = choose(distribution[cls, :, left])
                counts[ids, label] = num
                left -= num
    # Statistics are exchangeable in the cell positions.
    return np.repeat(np.tile(np.arange(11), len(d.N)), counts.ravel())


def pilot(job):
    r, j, w, i = job
    layout = load_layout(LAYOUT)
    with a17.configured(layout, {}):
        d = synthetic(layout)
        start = perf_counter()
        d = d._replace(lab=draw(d, r, j, w, rng(2, i)))
        gains = []
        scores = []
        for tr, te in a16.splits(np.arange(len(d.N))):
            D, ts, Z, y, _ = a16.fit_pair(d, d.lab, tr, 1.0, 1.0)
            take = np.isin(d.cc, te)
            p2, p3 = [lc.logp(D, t, Z[take], y[take]) for t in ts]

            def per_clone(v, take=take, te=te):
                return np.bincount(d.cc[take], weights=v, minlength=len(d.N))[te] / d.N[te]

            gains.extend(per_clone(p3 - p2))
            scores.extend(per_clone(p3))
            del Z
        return np.mean(gains), np.mean(scores), perf_counter() - start


SWEEPS = 1000
MIX_SWEEPS = 4000
BATCH = 4
LANES = 20
MIX_REPS = 40
WORK_SECONDS = 18000
GATE = ROOT / "a19/gate"
INNER = 100
ERRORS = (RuntimeError, FloatingPointError, np.linalg.LinAlgError)


def offset(h, counts, cc, y, model):
    beta, theta = model
    logs = np.log(theta)
    rest = counts[cc].copy()
    rest[np.arange(len(y)), y] -= 1
    return np.log(softmax((h @ beta)[cc] + rest @ logs.T, axis=1) @ theta)


def group_design(x):
    """Group identical training covariates once per fold. Retain the intercept."""
    keep = np.any(x != x[0], axis=0)
    keep[0] = True  # Constant slopes can be absorbed by the unpenalised intercept.
    ux, ix = np.unique(x[:, keep], axis=0, return_inverse=True)
    ix = ix.ravel()
    groups = lc.sp.csr_matrix(
        (np.ones(len(ix)), (ix, np.arange(len(ix)))), shape=(len(ux), len(ix))
    )
    return keep, ux, ix, groups, np.bincount(ix)[:, None]


def class_loss(v, design, y, C):
    """Negative A18 penalised likelihood and gradient in unconstrained logits."""
    _, ux, ix, groups, sizes = design
    split = ux.shape[1] * C
    b = v[:split].reshape(-1, C)
    lp = log_softmax(v[split:].reshape(C, y.shape[1]), axis=1)
    prior = log_softmax(ux @ b, axis=1)
    joint = prior[ix] + y @ lp.T
    norm = logsumexp(joint, axis=1)
    value = norm.sum() + 0.5 * lp.sum() - 0.5 * (b[1:] ** 2).sum()
    resp = np.exp(joint - norm[:, None])
    gb = ux.T @ (groups @ resp - sizes * np.exp(prior))
    gb[1:] -= b[1:]
    counts = resp.T @ y + 0.5
    gl = counts - counts.sum(axis=1, keepdims=True) * np.exp(lp)
    return -value, -np.concatenate((gb.ravel(), gl.ravel()))


def direct(job):
    design, y, C, seed = job
    keep, ux = design[:2]
    # Same Dirichlet draw as A18, then one emission update at uniform priors.
    try:
        prob = np.random.default_rng(seed).dirichlet(np.ones(y.shape[1]), size=C)
        resp = softmax(y @ np.log(prob).T, axis=1)
        counts = resp.T @ y + 0.5
        logits = np.log(counts / counts.sum(axis=1, keepdims=True))
        split = ux.shape[1] * C
        opt = minimize(
            class_loss,
            np.r_[np.zeros(split), logits.ravel()],
            args=(design, y, C),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=5000, maxfun=10000, ftol=1e-11, gtol=1e-4, maxcor=20),
        )
        if not opt.success or not np.isfinite(opt.fun) or not np.isfinite(opt.x).all():
            return None
        beta = np.zeros((len(keep), C))
        beta[keep] = opt.x[:split].reshape(-1, C)
        theta = softmax(opt.x[split:].reshape(C, -1), axis=1)
        if not (theta > 0).all():
            return None
        return -opt.fun, beta, theta
    except (FloatingPointError, np.linalg.LinAlgError):
        return None


def classes(x, y, C, phase, fold, pool=None):
    design = group_design(x)
    jobs = [(design, y, C, a18.stream(3, phase, C, fold, s)) for s in range(10)]
    mapper = map if pool is None else pool.map
    fits = [v for v in mapper(direct, jobs) if v is not None]
    if not fits:
        raise a16.a12.FoldProblem("no converged class fit")
    return max(fits, key=lambda v: v[0])[1:]


def fold_inputs(d, tr, phase, fold=0, merge=True, pool=None):
    m, k = a16.rare_map16(d.lab[np.isin(d.cc, tr)], d.K0) if merge else (np.arange(d.K0), d.K0)
    y = m[d.lab]
    h, counts = a18.matrices(d._replace(lab=y, K0=k))
    model = classes(h[tr], counts[tr], 11, phase, fold, pool)
    D = a16.design(k, d.X.shape[1], 1.0, False)
    return D, y, model, offset(h, counts, d.cc, y, model)


def fit(D, z, y, w, off, three, initial=None):
    """Core.fit at unit penalty, with a fixed matrix of log predictive probabilities."""
    free = np.ones(D.n_free, bool) if three else ~D.phi_w
    basis = D.Bas[:, free]
    penalty = D.phi_pen[free].astype(float)
    start = np.zeros(free.sum()) if initial is None else D.phi(initial)[free]
    rows = np.arange(len(y))
    features = lc.sp.csr_matrix(z)
    transpose = features.T.tocsr()

    def objective(v):
        logits = features @ D.B(basis @ v).T
        logits += off
        selected = logits[rows, y]
        high = logits.max(axis=1, keepdims=True)
        logits -= high
        np.exp(logits, out=logits)
        total = logits.sum(axis=1)
        loss = -(w * (selected - high[:, 0] - np.log(total))).sum()
        logits *= (w / total)[:, None]
        logits[rows, y] -= w
        gradient = np.bincount(D.idxm, weights=(transpose @ logits).T.ravel(), minlength=D.n_params)
        pv = v * penalty
        return loss + 0.5 * pv @ pv, basis.T @ gradient + pv

    opt = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=20000, gtol=1e-4, ftol=1e-9, maxcor=30),
    )
    if not opt.success or not np.isfinite(opt.x).all():
        raise RuntimeError("offset fit failed")
    return basis @ opt.x


def fitted(d, tr, phase, fold, generate=False, pool=None):
    D, y, model, off = fold_inputs(d, tr, phase, fold, not generate, pool)
    counts = np.bincount(d.cc * D.K + y, minlength=len(d.N) * D.K).reshape(-1, D.K)
    cm = counts[d.cc]
    cm[np.arange(len(y)), y] -= 1
    Z = D.extend(D.features(cm, d.N[d.cc], d.X[d.cc]), d.animal[d.cc])
    train = np.isin(d.cc, tr)
    rows, labels, w = a17.compress(np.column_stack((Z[train], off[train])), y[train])
    z, q = rows[:, : D.F], rows[:, D.F :]
    pair = fit(D, z, labels, w, q, False)
    if generate:
        return model, a16.weights(D, pair, "C1", None)
    triple = fit(D, z, labels, w, q, True, pair)
    test = ~train

    def score(t):
        logits = Z[test] @ D.B(t).T + off[test]
        return logits[np.arange(len(logits)), y[test]] - lc.logsumexp(logits)

    return np.bincount(d.cc[test], weights=score(triple) - score(pair), minlength=len(d.N)) / d.N


def statistic(d, phase, pool=None):
    g = sum(
        fitted(d, tr, phase, i, pool=pool)
        for i, (tr, _) in enumerate(a16.splits(np.arange(len(d.N))))
    )
    result = a18.stats(g)
    return result["G"], result["t"]


def generator(d, phase, pool=None):
    levels, y = np.unique(d.lab, return_inverse=True)
    if len(levels) < 3:
        raise RuntimeError("too few levels")
    d = d._replace(lab=y, K0=len(levels))
    model, B = fitted(d, np.arange(len(d.N)), phase, 5, True, pool)
    return d, model, B


def gibbs(d, model, D, B, random, sweeps, initial=None):
    """Systematic scan. Remove the focal cell before computing every class and logit."""
    beta, theta = model
    log_theta = np.log(theta)
    N = d.N
    h = np.column_stack((np.ones(len(N)), d.X, np.log(N)))
    prior = h @ beta
    base = np.einsum("nf,nkf->nk", h, B[d.group, :, : D.nh])
    pair = B[d.group, :, D.cf : D.cfl] + np.log(N)[:, None, None] * B[d.group, :, D.cfl : D.cq]
    pair /= (N - 1)[:, None, None]
    triple = B[:, :, D.cq :]
    use_three = bool(triple.any())
    lab = random.integers(D.K, size=len(d.cc)) if initial is None else initial.copy()
    counts = np.bincount(d.cc * D.K + lab, minlength=len(N) * D.K).reshape(-1, D.K).astype(float)
    start = N.cumsum() - N
    scans = []
    for j in range(int(N.max())):
        ids = np.flatnonzero(N > j)
        scans.append((ids, start[ids] + j, prior[ids], base[ids], pair[ids]))
    for _ in range(sweeps):
        for ids, pos, class_logits, baseline, J in scans:
            counts[ids, lab[pos]] -= 1
            rest = counts[ids]
            weights = class_logits + rest @ log_theta.T
            weights -= weights.max(axis=1, keepdims=True)
            # q up to the common posterior normalizer, recomputed for all labels.
            q = np.exp(weights) @ theta
            logits = baseline + np.einsum("nkl,nl->nk", J, rest)
            if use_three:
                z = D.features(rest, N[ids], d.X[ids])[:, D.cq :]
                logits += np.einsum("nkl,nl->nk", triple[d.group[ids]], z)
            logits -= logits.max(axis=1, keepdims=True)
            cdf = np.cumsum(np.exp(logits) * q, axis=1)
            if not np.all(cdf[:, -1] > 0):
                raise FloatingPointError("invalid conditional")
            new = (cdf < random.random((len(ids), 1)) * cdf[:, -1:]).sum(axis=1)
            lab[pos] = new
            counts[ids, new] += 1
    return lab


def simulate(job):
    gen, phase, index, mixing = job
    d, model, B = gen
    D = a16.design(d.K0, d.X.shape[1], 1.0, False)
    random = rng(6, phase, index)
    try:
        y = gibbs(d, model, D, B, random, SWEEPS)
        first = statistic(d._replace(lab=y), phase + index)
        if not mixing:
            return first
        y = gibbs(d, model, D, B, random, MIX_SWEEPS - SWEEPS, y)
        return first[0], statistic(d._replace(lab=y), phase + index)[0]
    except ERRORS:
        return None


def null_batch(gen, phase, indices, pool):
    """Each worker runs a complete chain and refit with serial starts."""
    return list(pool.map(simulate, [(gen, phase, i, False) for i in indices]))


def probability(t, null):
    return (1 + sum(v >= t for v in null)) / (1 + len(null))


def called(name, g, t, null):
    if (
        g is None
        or t is None
        or len(null) != INNER
        or None in null
        or not np.isfinite([g, t, *null]).all()
    ):
        return name != "W1"
    return g > 0 and probability(t, null) < 0.05


def passed(counts):
    return counts["W0a"] <= 15 and counts["W0b"] <= 15 and counts["W1"] >= 160


def summary(rows):
    keys = {(w, i) for w in WORLD for i in range(200)}
    if len(rows) != len(keys) or {(w, i) for w, i, _ in rows} != keys:
        raise Stop("missing or duplicate outer set")
    counts = {name: sum(int(c) for w, _, c in rows if w == name) for name in WORLD}
    return dict(counts=counts, passed=passed(counts))


def pin():
    paths = [
        Path(__file__),
        HERE / "PREREG_LEAD1216_A19.md",
        *(Path(m.__file__) for m in (a16.a12, a16, a17, a18, lc)),
    ]
    return a17.digest(
        [hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths]
        + [load_layout(LAYOUT)]
    )


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, allow_nan=False)
    f = NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False)
    temp = Path(f.name)
    try:
        with f:
            f.write(payload)
        if path.exists():
            if read(path) != json.loads(payload):
                raise Stop("checkpoint conflict")
            return
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def world_data(layout, name, i, mixing=False):
    d = synthetic(layout)
    k = WORLD.index(name)
    params = ((0.18, 2.65, 0), (0.58, 0, 0), (0.18, 2.65, AMPLITUDE))[k]
    branch = 7 if mixing else 4
    lab = draw(d, *params, rng(branch, k, i))
    return d._replace(lab=lab), SEED + ((branch * 3 + k) * 200 + i) * 1000


def mix_job(job):
    layout, name, i = job
    d, phase = world_data(layout, name, i, True)
    try:
        return simulate((generator(d, phase), phase, 1, True))
    except ERRORS:
        return None


def mixing(records):
    if [r["lane"] for r in records] != list(range(MIX_REPS)):
        raise Stop("incomplete mixing")
    result = {}
    for name in WORLD:
        pairs = [r["pairs"][name] for r in records]
        if None in pairs:
            raise Stop("failed mixing replicate")
        x = np.asarray(pairs, float)
        if x.shape != (MIX_REPS, 2) or not np.isfinite(x).all():
            raise Stop("invalid mixing gains")
        diff, se, ok = a16.paired_check(*x.T)
        if not ok:
            raise Stop("mixing failed")
        result[name] = dict(delta=float(diff), se=float(se))
    return result


def check_mix(root, key):
    records = [a17.committed(root / f"lane_{i}/mix.json") for i in range(MIX_REPS)]
    if any(r["pin"] != key for r in records):
        raise Stop("stale mixing")
    return mixing(records)


def null_values(make_gen, phase, n, pool, folder, key, deadline):
    """Replay cached scores first. Compute only missing members of each fixed batch."""
    gen = None
    for i in range(1, n + 1):
        path = folder / f"null_{i}.json"
        if not path.exists():
            if perf_counter() >= deadline:
                return
            if gen is None:
                gen = make_gen()
            if perf_counter() >= deadline:
                return
            last = min(n, ((i - 1) // BATCH + 1) * BATCH)
            todo = [j for j in range(i, last + 1) if not (folder / f"null_{j}.json").exists()]
            for j, pair in zip(todo, null_batch(gen, phase, todo, pool), strict=True):
                save(folder / f"null_{j}.json", dict(pin=key, phase=phase, index=j, result=pair))
        row = read(path)
        if (row["pin"], row["phase"], row["index"]) != (key, phase, i):
            raise Stop("incompatible null")
        yield None if row["result"] is None else row["result"][1]


def null_scores(gen, phase, n, pool, folder, key, deadline):
    scores = []
    for value in null_values(lambda: gen, phase, n, pool, folder, key, deadline):
        if value is None:
            return None
        scores.append(value)
    return scores if len(scores) == n else "pending"


def decide(name, g, t, values):
    """Consume only the registered prefix. Never report a truncated p-value."""
    used = []

    def finish(reason, failed=False, call=False):
        return dict(
            G=g,
            t=t,
            null=used,
            used=len(used),
            reason=reason,
            failed=failed,
            called=(name != "W1") if failed else bool(call),
        )

    if g is None or t is None:
        if (g, t) != (None, None):
            raise Stop("invalid observed failure")
        return finish("observed_failure", failed=True)
    if not np.isfinite([g, t]).all():
        raise Stop("invalid observed statistic")
    if g <= 0:
        return finish("nonpositive_G")
    hits = 0
    iterator = iter(values)
    while len(used) < INNER:
        try:
            value = next(iterator)
        except StopIteration:
            return None
        except GeneratorFailure:
            return finish("generator_failure", failed=True)
        used.append(value)
        if value is None:
            return finish("inner_failure", failed=True)
        if not np.isfinite(value):
            raise Stop("invalid inner statistic")
        hits += int(value >= t)
        if hits == 5:
            return finish("fifth_exceedance")
    return finish("full", call=called(name, g, t, used))


class GeneratorFailure(Exception):
    pass


def outer(layout, name, i, pool, folder, key, deadline):
    d, phase = world_data(layout, name, i)
    record = dict(pin=key, world=name, index=i)
    observed = folder / "observed.json"
    if not observed.exists():
        try:
            g, t = statistic(d, phase, pool)
        except ERRORS:
            g = t = None
        save(observed, dict(record, G=g, t=t))
    obs = read(observed)
    if obs != dict(record, G=obs["G"], t=obs["t"]):
        raise Stop("stale observation")

    def make_gen():
        try:
            return generator(d, phase, pool)
        except ERRORS as exc:
            raise GeneratorFailure from exc

    values = null_values(make_gen, phase, INNER, pool, folder, key, deadline)
    outcome = decide(name, obs["G"], obs["t"], values)
    if outcome is not None:
        save(folder / "outer.json", dict(record, **outcome))


def replay(row):
    yield from row["null"]
    if row["reason"] == "generator_failure":
        raise GeneratorFailure


def lane_jobs(lane):
    return [(w, i) for i in range(lane, 200, LANES) for w in WORLD]


def progress(key, loader):
    """Replay every available record in index order, including work beyond a stop."""
    counts = dict.fromkeys(WORLD, 0)
    failures = counts.copy()
    sets = counts.copy()
    inner = counts.copy()
    reasons = {w: {} for w in WORLD}
    boundary = {}
    extra = {w: [] for w in WORLD}
    pending = set()
    for name in WORLD:
        for i in range(200):
            path = GATE / f"{name}_{i}" / "outer.json"
            if not path.exists():
                pending.add(i % LANES)
                continue
            row = loader(path)
            decision = decide(name, row["G"], row["t"], replay(row))
            if decision is None or row != dict(pin=key, world=name, index=i, **decision):
                raise Stop("invalid outer checkpoint")
            if name in boundary:
                extra[name].append(i)
                continue
            counts[name] += int(decision["called"])
            failures[name] += int(decision["failed"])
            sets[name] += 1
            inner[name] += decision["used"]
            reason = decision["reason"]
            reasons[name][reason] = reasons[name].get(reason, 0) + 1
            adverse = sets[name] - counts[name] if name == "W1" else counts[name]
            if adverse >= (41 if name == "W1" else 16):
                boundary[name] = i
    reason = "pending" if pending else "complete"
    if boundary:
        first = next(iter(boundary))
        reason = first + ("_41st_miss" if first == "W1" else "_16th_call")
    result = dict(
        pin=key,
        counts=counts,
        failures=failures,
        outer_used=sets,
        inner_used=inner,
        reasons=reasons,
        reason=reason,
        boundary=boundary,
        extra_indices=extra,
        completed={w: sets[w] + len(extra[w]) for w in WORLD},
        passed=not pending and not boundary and passed(counts),
    )
    return result, [] if boundary else sorted(pending)


def missing_mix():
    return [i for i in range(MIX_REPS) if not (GATE / f"lane_{i}/mix.json").exists()]


def status():
    missing = missing_mix()
    if missing:
        print(
            "missing mixing indices",
            missing,
            "dispatch lines",
            sorted({i % LANES + 1 for i in missing}),
        )
        return
    key = pin()
    check_mix(GATE, key)
    state, lanes = progress(key, a17.committed)
    print(state, "dispatch lines", [i + 1 for i in lanes] or "none")


def gate(path, lane, folder, workers=4, seconds=WORK_SECONDS):
    layout = load_layout(path)
    folder = Path(folder)
    if lane not in range(LANES) or folder.resolve() != GATE / f"lane_{lane}":
        raise Stop("wrong lane")
    key = pin()
    deadline = perf_counter() + seconds
    with (
        a17.configured(layout, {}),
        ProcessPoolExecutor(workers, initializer=a17.init_worker, initargs=(layout, {})) as pool,
    ):
        if missing_mix():
            # Mixing indices are independent of the number of concurrent jobs.
            for i in range(lane, MIX_REPS, LANES):
                path = GATE / f"lane_{i}/mix.json"
                if path.exists():
                    continue
                if perf_counter() >= deadline:
                    return
                jobs = [(layout, w, i) for w in WORLD]
                pairs = dict(zip(WORLD, pool.map(mix_job, jobs), strict=True))
                save(path, dict(pin=key, lane=i, pairs=pairs))
                if None in pairs.values():
                    raise Stop("mixing failure")
            return
        check_mix(GATE, key)
        state, lanes = progress(key, read)
        if lane not in lanes:
            print(state)
            return
        for name, i in lane_jobs(lane):
            sub = GATE / f"{name}_{i}"
            if (sub / "outer.json").exists():
                continue
            if perf_counter() >= deadline:
                return
            outer(layout, name, i, pool, sub, key, deadline)
            if not (sub / "outer.json").exists():
                return
            state, lanes = progress(key, read)
            if lane not in lanes:
                print(state)
                return


def collect():
    key = pin()
    mix = check_mix(GATE, key)
    state, jobs = progress(key, a17.committed)
    if jobs:
        raise Stop(f"incomplete gate, next dispatch lines {[i + 1 for i in jobs]}")
    return dict(mixing=mix, **state)


def same_summary(saved, current):
    """Allow only roundoff in the two continuous mixing diagnostics."""

    def exact(record):
        return {k: v for k, v in record.items() if k != "mixing"}

    if exact(saved) != exact(current):
        return False
    left, right = saved.get("mixing", {}), current["mixing"]
    return left.keys() == right.keys() and all(
        left[w].keys() == right[w].keys()
        and all(
            math.isclose(left[w][k], right[w][k], rel_tol=1e-10, abs_tol=1e-12)
            for k in ("delta", "se")
        )
        for w in right
    )


def real(path, workers=4, seconds=WORK_SECONDS):
    record = a17.committed(path)
    if not record["passed"] or record["pin"] != pin() or not same_summary(record, collect()):
        raise Stop("committed passing gate required")
    layout = a17.committed(LAYOUT)
    main = a17.committed(ROOT / "a17/main.json")
    d = a17.load(layout, labels=True)
    _, ids = a17.split(d, len(layout["coding"]["donor"]["levels"]))
    if len(ids) != 2859 or any(main[k] != v for k, v in a17.structure(layout, d, ids).items()):
        raise Stop("training mismatch")
    d = a18.subset(d, ids)
    phase = SEED + 5_000_000
    deadline = perf_counter() + seconds
    with (
        a17.configured(layout, {}),
        ProcessPoolExecutor(workers, initializer=a17.init_worker, initargs=(layout, {})) as pool,
    ):
        g, t = statistic(d, phase, pool)
        null = null_scores(
            generator(d, phase, pool),
            phase,
            999,
            pool,
            ROOT / "a19/real",
            record["pin"],
            deadline,
        )
        if null == "pending":
            return
        if null is None:
            raise Stop("real refit failure")
        p = probability(t, null)
        call = g > 0 and p < 0.05
        reading = (
            "a shared three-way term improves prediction beyond this fitted "
            "eleven-class-plus-pair model; exploratory evidence only"
            if call
            else "no demonstrated incremental predictive gain"
        )
        save(
            ROOT / "a19/real.json",
            dict(
                pin=record["pin"],
                G=g,
                t=t,
                p=p,
                used=len(null),
                reason="full",
                called=call,
                reading=reading,
                limits="Neither establishes or excludes a biological three-way rule. "
                "Without a call, no further three-way tests on these clones.",
            ),
        )


def time_analysis(workers, include_null=False):
    """Measure runtime on synthetic inputs without reporting any gains or calls."""
    layout = load_layout(LAYOUT)
    with (
        a17.configured(layout, {}),
        ProcessPoolExecutor(workers, initializer=a17.init_worker, initargs=(layout, {})) as pool,
    ):
        d, phase = world_data(layout, "W0a", 0, True)
        start = perf_counter()
        statistic(d, phase, pool)
        elapsed = perf_counter() - start
        print("seconds per analysis", elapsed, flush=True)
        if not include_null:
            return
        start = perf_counter()
        gen = generator(d, phase, pool)
        generation = perf_counter() - start
        print("seconds per generator", generation, flush=True)
        start = perf_counter()
        results = null_batch(gen, phase, range(2, BATCH + 2), pool)
        if None in results:
            raise Stop("timing refit failed")
        batch = perf_counter() - start
        print(
            "seconds per batch",
            batch,
            "projected full outer",
            elapsed + generation + (INNER // BATCH) * batch,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd")
    p.add_argument("args", nargs="*")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seconds", type=int, default=WORK_SECONDS)
    opts = p.parse_args()
    if opts.cmd == "gate":
        path, lane, folder = opts.args
        gate(path, int(lane), folder, opts.workers, opts.seconds)
    elif opts.cmd == "status":
        status()
    elif opts.cmd == "summary":
        report = collect()
        print(report)
        save(ROOT / "a19/summary.json", report)
    elif opts.cmd == "real":
        real(ROOT / "a19/summary.json", opts.workers, opts.seconds)
    elif opts.cmd == "benchmark":
        time_analysis(opts.workers, include_null=True)
    elif opts.cmd == "time-analysis":
        time_analysis(opts.workers)
    elif opts.cmd == "match":
        # Independent draws across replicates, common random numbers within each pair.
        with ProcessPoolExecutor(opts.workers) as pool:

            def evaluate(w, r=0.18, j=2.65):
                out = np.array(list(pool.map(pilot, [(r, j, w, i) for i in range(4)])))
                print(r, j, w, out.mean(axis=0), "G", out[:, 0], flush=True)
                return out[:, 0]

            base = evaluate(0)
            w = 0.9
            points = [(0.0, 0.0)]
            for _ in range(4):
                diff = evaluate(w) - base
                print("difference", diff.mean(), "sem", lc.stats.sem(diff), flush=True)
                points.append((w, diff.mean()))
                if abs(diff.mean() - 0.0067) < 0.00035:
                    break
                lo = max(t for t in points if t[1] < 0.0067)
                hi = min((t for t in points if t[1] >= 0.0067), default=None)
                if hi is None:
                    w = round(w * min(1.6, np.sqrt(0.0067 / max(0.0005, diff.mean()))), 3)
                else:
                    w = round(lo[0] + (hi[0] - lo[0]) * (0.0067 - lo[1]) / (hi[1] - lo[1]), 3)
            evaluate(0, 0.58, 0)
    elif opts.cmd == "pilot":
        count, first, *configs = opts.args
        with ProcessPoolExecutor(opts.workers) as pool:
            for config in configs:
                params = list(map(float, config.split(",")))
                out = np.array(
                    list(pool.map(pilot, [(*params, int(first) + i) for i in range(int(count))]))
                )
                print(
                    config,
                    out.mean(axis=0),
                    "sem",
                    lc.stats.sem(out[:, 0]),
                    "G",
                    out[:, 0],
                    flush=True,
                )
    else:
        p.error("unknown command")


if __name__ == "__main__":
    main()
