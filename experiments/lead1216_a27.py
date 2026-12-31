"""A27 synthetic. The frozen A24 score, reference with all pairs and size-dependent pairs."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import gammaln, log_softmax, logsumexp, softmax

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lead1216_a26 as a26  # noqa: E402

a19, a21, a24, a25 = a26.a19, a26.a21, a26.a24, a26.a25
a23 = a24.a23
K = a21.K
OUT = a19.ROOT / "a27"
STAGES = dict(dev=(7000, 40), gate=(8000, 200))
EFFECT = ("W1", "WX")
EXACT, FIT_DRAWS, SAMPLE_DRAWS = 6, 4000, 20000
EDGES = np.array([4, 5, 6, 10])  # clone sizes 3, 4, 5, 6-9, 10+, the bins of lead1216_traintable


def rng(*tags):
    return a19.rng(27, *tags)


def features(y, n):
    """All 66 pair statistics, then the 11 same-label ones again within each size bin."""
    pair = a21.a20.pair_stat(y, n)
    own = np.eye(len(EDGES) + 1)[np.digitize(n, EDGES)][:, :, None] * pair[:, None, a21.DIAG]
    return np.column_stack((pair, own.reshape(len(y), -1)))


@cache
def compositions(n, k=K):
    if k == 1:
        return np.array([[n]])
    return np.vstack(
        [
            np.column_stack((np.full(len(rest), m), rest))
            for m in range(n + 1)
            for rest in [compositions(n - m, k - 1)]
        ]
    )


class Pool:
    """Per clone size: every count vector (small clones) or weighted draws from the diagonal fit."""

    def __init__(self, sizes, pilot, draws, random):
        _, lp, j = pilot
        ys, base = [], []
        for n in sizes:
            if n <= EXACT:
                y = compositions(int(n))
                b = -gammaln(y + 1).sum(axis=1)
            else:
                z = a21.parts((int(n),), lp, j)[0][0]
                one = np.ones((draws, 1))
                y = a21.sample(one, np.full(draws, n), (-z[None], lp, j), random)
                same = a21.a20.pair_stat(y, y.sum(axis=1))[:, a21.DIAG] @ j
                b = np.log(len(z) / draws) - logsumexp(y @ lp.T + same[:, None] - z, axis=1)
            ys.append(y)
            base.append(b)
        self.cut = np.cumsum([0] + [len(y) for y in ys])
        self.y, self.base = np.vstack(ys).astype(float), np.concatenate(base)
        self.f = features(self.y, self.y.sum(axis=1).astype(int))

    def weights(self, lp, g):
        """Log normaliser per size and class, and each row's share of it."""
        logs = self.y @ lp.T + (self.base + self.f @ g)[:, None]
        z = np.stack([logsumexp(logs[a:b], axis=0) for a, b in self.spans()])
        return z, np.exp(logs - np.repeat(z, np.diff(self.cut), axis=0))

    def spans(self):
        return zip(self.cut[:-1], self.cut[1:], strict=True)


class Rich:
    """Joint penalised fit, started at the diagonal fit. A21 penalties, unit ridge on pairs."""

    def __init__(self, x, y, pilot, random):
        self.x, self.y = x, y.astype(float)
        n = y.sum(axis=1).astype(int)
        sizes, self.ix = np.unique(n, return_inverse=True)
        self.sizes, self.pilot, self.c = sizes, pilot, len(pilot[1])
        self.pool = Pool(sizes, pilot, FIT_DRAWS, random)
        self.f = features(y, n)
        self.total = self.f.sum(axis=0)
        self.const = gammaln(y + 1).sum()
        self.scale = np.sqrt(y.sum(axis=0) + 1)
        self.gscale = np.sqrt(self.total + 1)
        self.whiten = np.linalg.inv(np.linalg.cholesky(x.T @ x + np.eye(x.shape[1]))).T

    def start(self):
        b, lp, j = self.pilot
        g = np.zeros(self.f.shape[1])
        g[np.flatnonzero(a21.DIAG)] = j
        root = np.sqrt(self.c)
        return np.r_[
            (np.linalg.solve(self.whiten, b) / root).ravel(),
            (lp * self.scale / root).ravel(),
            g * self.gscale,
        ]

    def unpack(self, v):
        p, c, root = self.x.shape[1], self.c, np.sqrt(self.c)
        b = self.whiten @ v[: p * c].reshape(p, c) * root
        lp = log_softmax(v[p * c : (p + K) * c].reshape(c, K) * root / self.scale, axis=1)
        return b, lp, v[(p + K) * c :] / self.gscale

    def loss(self, v):
        b, lp, g = self.unpack(v)
        z, share = self.pool.weights(lp, g)
        prior = self.x @ b
        obs, norm = prior + self.y @ lp.T, prior + z[self.ix]
        a, h = logsumexp(obs, axis=1), logsumexp(norm, axis=1)
        resp, prob = np.exp(obs - a[:, None]), np.exp(norm - h[:, None])
        mass = np.zeros_like(z)
        np.add.at(mass, self.ix, prob)
        share *= np.repeat(mass, np.diff(self.pool.cut), axis=0)
        gb = self.x.T @ (resp - prob)
        gb[1:] -= b[1:]
        gl = resp.T @ self.y - share.T @ self.pool.y + 0.5
        gl -= np.exp(lp) * gl.sum(axis=1, keepdims=True)
        gg = self.total - share.sum(axis=1) @ self.pool.f - g
        val = (a - h).sum() + self.total @ g - self.const
        val += 0.5 * (lp.sum() - (b[1:] ** 2).sum() - g @ g)
        root = np.sqrt(self.c)
        return -val, -np.r_[
            (self.whiten.T @ gb * root).ravel(), (gl * root / self.scale).ravel(), gg / self.gscale
        ]

    def fit(self):
        best = a21.optimize(self.loss, [self.start()], maxiter=3000, ftol=1e-9, maxcor=20)
        return self.unpack(best.x)


def draw_sets(x, n, model, pilot, count, random):
    """Sets from the rich model: class, then a pool row, both by exact pool weights."""
    b, lp, g = model
    sizes, ix = np.unique(n, return_inverse=True)
    pool = Pool(sizes, pilot, SAMPLE_DRAWS, random)
    z, share = pool.weights(lp, g)
    prob = softmax(x @ b + z[ix], axis=1).cumsum(axis=1)
    out = np.zeros((count, len(n), K), int)
    for s, (lo, hi) in enumerate(pool.spans()):
        ids = np.flatnonzero(ix == s)
        cdf = share[lo:hi].cumsum(axis=0)
        for y in out:
            c = (prob[ids] <= random.random((len(ids), 1)) * prob[ids, -1:]).sum(axis=1)
            for k in np.unique(c):
                own = ids[c == k]
                y[own] = pool.y[
                    lo + np.searchsorted(cdf[:, k], random.random(len(own)) * cdf[-1, k])
                ]
    prob = softmax(x @ b + z[ix], axis=1)
    used = [
        1 / ((share[lo:hi] @ prob[ix == s].mean(axis=0)) ** 2).sum()
        for s, (lo, hi) in enumerate(pool.spans())
        if sizes[s] > EXACT
    ]
    return out, float(min(used, default=np.inf))


def score(job):
    x, y, seed = job
    try:
        return a23.fixed(x, y, a25.CLASSES, seed)[0]
    except a21.ERRORS:
        return None


def draw(world, d, random):
    if world in a26.WORLDS:
        return a26.WORLDS[world](d, random)
    make = a25.draw_triple if world == "WX" else a25.draw
    return make(d, a25.WORLDS[world], random)


WORLDS = (*a25.WORLDS, *a26.WORLDS)


def prepare(job):
    """The set, its reference sets, and the smallest effective number of pool draws."""
    world, stage, i = job
    seed = (WORLDS.index(world), STAGES[stage][0] + i)
    d, x = a21.layout()
    n = np.asarray(d.N)
    y = draw(world, d, rng(*seed, 0))
    try:
        pilot = a24.reference(x, y, (27, *seed))
        model = Rich(x, y, pilot, rng(*seed, 1)).fit()
    except a21.ERRORS:
        return None
    sets, ess = draw_sets(x, n, model, pilot, a24.BOOTS, rng(*seed, 2))
    return seed, x, [y, *sets], ess


def run(stage, i, workers):
    path = OUT / f"{stage}_{i}.json"
    if path.exists():
        return
    start = perf_counter()
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        ready = list(pool.map(prepare, [(w, stage, i) for w in WORLDS]))
        for world, made in zip(WORLDS, ready, strict=True):
            if made is None:
                rows.append(dict(world=world, T=None, null_T=[], ess=None))
                continue
            seed, x, sets, ess = made
            t, *null = pool.map(score, [(x, v, (27, *seed, b)) for b, v in enumerate(sets)])
            rows.append(dict(world=world, T=t, null_T=null, ess=ess))
    a19.save(path, dict(index=i, rows=rows, seconds=perf_counter() - start))


def called(row):
    """A failed fit counts against the test in every world."""
    if row["T"] is None or None in row["null_T"]:
        return row["world"] not in EFFECT
    return a24.called(row)


def passes(calls):
    return calls["W1"] >= 160 and all(calls[w] <= 15 for w in WORLDS if w not in EFFECT)


def collect(stage):
    size = STAGES[stage][1]
    rows = [r for i in range(size) for r in a19.read(OUT / f"{stage}_{i}.json")["rows"]]
    result = {}
    for w in WORLDS:
        part = [r for r in rows if r["world"] == w]
        if len(part) != size:
            raise ValueError("incomplete run")
        good = [r for r in part if r["T"] is not None and None not in r["null_T"]]
        gap = np.array([r["T"] - np.mean(r["null_T"]) for r in good])
        result[w] = dict(calls=sum(map(called, part)), failed=size - len(good))
        if len(good) > 1:
            se = gap.std(ddof=1) / np.sqrt(len(gap))
            result[w].update(gap=float(gap.mean()), se=float(se), ess=min(r["ess"] for r in good))
    if stage == "gate":
        result["passed"] = passes({w: result[w]["calls"] for w in WORLDS})
    a19.save(OUT / f"{stage}_summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    for stage, (_, size) in STAGES.items():
        job = commands.add_parser(stage)
        job.add_argument("index", type=int, choices=range(size))
        job.add_argument("--workers", type=int, default=4)
    commands.add_parser("collect").add_argument("stage", choices=STAGES)
    args = parser.parse_args()
    if args.cmd == "collect":
        print(collect(args.stage))
    else:
        run(args.cmd, args.index, args.workers)


if __name__ == "__main__":
    main()
