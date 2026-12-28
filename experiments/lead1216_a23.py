"""A23 synthetic. Stage D: does the number of founder classes cause the A22 false alarms?"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lead1216_a22 as a22  # noqa: E402

a19, a21, WORLDS = a22.a19, a22.a21, a22.WORLDS
OUT = a19.ROOT / "a23"
CLASSES, BOOTS, SETS = (4, 8, 11, 14), 7, 80


def rng(*tags):
    return a19.rng(23, *tags)


def fixed(x, y, c, seed):
    """The A22 statistic with a fixed number of classes. Returns T, the model and its AIC."""
    n = y.sum(axis=1).astype(int)
    fit = a21.Fit(x, y)
    starts = fit.starts((23, *seed), c)
    best = a21.optimize(fit.loss, starts, (c,), maxiter=3000, ftol=1e-9, maxcor=20)
    model = fit.unpack(best.x, c)
    free = (c - 1) * np.linalg.matrix_rank(x) + c * (a21.K - 1) + a21.K
    info = cross = own = 0
    for r in range(a22.DRAWS):
        s, t = a21.scores(x, a21.sample(x, n, model, rng(*seed, c, 1 + r)), model)
        info, cross, own = info + s.T @ s, cross + s.T @ t, own + t.T @ t
    s, t = a21.scores(x, y, model)
    mean, var = a22.efficient(s, t, *(m / a22.DRAWS for m in (info, cross, own)))
    stat = a22.search(mean, var, y.sum(axis=0) >= 0.01 * y.sum())
    return stat, model, float(2 * (free - fit.loss(best.x, c, True)))


def observed(job):
    x, y, c, seed = job
    try:
        return fixed(x, y, c, (*seed, 0))
    except a21.ERRORS:
        return None, None, None


def boot(job):
    x, n, model, c, seed = job
    try:
        return fixed(x, a21.sample(x, n, model, rng(*seed, c, 0)), c, seed)[0]
    except a21.ERRORS:
        return None


def diagnose(i, workers):
    path = OUT / f"D_{i}.json"
    if path.exists():
        return
    start = perf_counter()
    d, x = a21.layout()
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for k, (world, w) in enumerate(WORLDS.items()):
            seed = (k, 1000 + i)
            y = a21.a20.table(d, w, rng(*seed, 0, 0, 0))
            first = list(pool.map(observed, [(x, y, c, seed) for c in reversed(CLASSES)]))[::-1]
            jobs = [
                (x, d.N, model, c, (*seed, b))
                for c, (_, model, _) in zip(CLASSES, first, strict=True)
                if model is not None
                for b in range(1, 1 + BOOTS)
            ]
            null = iter(pool.map(boot, jobs))
            for c, (stat, model, aic) in zip(CLASSES, first, strict=True):
                vals = [next(null) for _ in range(BOOTS)] if model is not None else []
                rows.append(dict(world=world, C=c, T=stat, aic=aic, null_T=vals))
    a19.save(path, dict(index=i, rows=rows, seconds=perf_counter() - start))


def summarise(rows):
    """Gap and rate above the pooled bootstrap 95th percentile, for one option and world."""
    good = [r for r in rows if r["T"] is not None and r["null_T"] and None not in r["null_T"]]
    if len(good) < 2:
        return dict(gap=None, se=None, over=0, failed=len(rows) - len(good))
    pool = np.concatenate([r["null_T"] for r in good])
    gap = np.array([r["T"] - np.mean(r["null_T"]) for r in good])
    over = sum(r["T"] > np.quantile(pool, 0.95) for r in good)
    se = gap.std(ddof=1) / np.sqrt(len(gap))
    return dict(gap=gap.mean(), se=se, over=int(over), failed=len(rows) - len(good))


def choose(table):
    """The registered rule. Failed sets count against the option in both worlds."""
    ok = [
        c
        for c in CLASSES
        if table[c]["W0a"]["over"] + table[c]["W0a"]["failed"] <= 5
        and table[c]["W0a"]["gap"] is not None
        and table[c]["W0a"]["gap"] <= 0.15
    ]
    return max(ok, key=lambda c: (table[c]["W1"]["over"], -c)) if ok else None


def lowest_aic(rows):
    """Reported only. The bootstrap keeps the chosen number and does not choose again."""
    return min(rows, key=lambda r: np.inf if r["aic"] is None else r["aic"])


def collect():
    sets = [a19.read(OUT / f"D_{i}.json")["rows"] for i in range(SETS)]
    rows = [r for group in sets for r in group]
    table = {
        c: {w: summarise([r for r in rows if r["C"] == c and r["world"] == w]) for w in WORLDS}
        for c in CLASSES
    }
    picks = {w: [lowest_aic([r for r in g if r["world"] == w]) for g in sets] for w in WORLDS}
    aic = {w: dict(summarise(v), C=[r["C"] for r in v]) for w, v in picks.items()}
    a19.save(OUT / "D_summary.json", dict(table=table, aic=aic, chosen=choose(table)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="cmd", required=True)
    job = commands.add_parser("diagnose")
    job.add_argument("index", type=int, choices=range(SETS))
    job.add_argument("--workers", type=int, default=4)
    commands.add_parser("collect")
    args = parser.parse_args()
    if args.cmd == "diagnose":
        diagnose(args.index, args.workers)
    else:
        collect()
