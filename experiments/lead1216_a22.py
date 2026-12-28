"""A22 synthetic stage 1. A21 with nuisance information simulated from the fitted null."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lead1216_a21 as a21  # noqa: E402

a19, WORLDS = a21.a19, a21.WORLDS
OUT = a19.ROOT / "a22"
DRAWS = 20


def rng(*tags):
    return a19.rng(22, *tags)


def efficient(s, t, info, cross, own):
    """Summed three-way score and its null variance, nuisance scores projected out."""
    coef = np.linalg.solve(info + np.eye(len(info)), cross)
    mean = t.sum(axis=0) - s.sum(axis=0) @ coef
    half = coef.T @ cross
    return mean, own - half - half.T + coef.T @ info @ coef


def search(mean, var, active):
    def fun(v):
        val, grad = a21.cubic(v * active, mean, var)
        return val, grad * active

    starts = (a19.rng(21, 99, i).normal(size=a21.K) * active for i in range(20))
    return float(-a21.optimize(fun, starts).fun)


def procedure(x, y, seed):
    n = y.sum(axis=1).astype(int)
    model = a21.Fit(x, y).select((22, *seed))
    info = cross = own = 0
    for r in range(DRAWS):
        s, t = a21.scores(x, a21.sample(x, n, model, rng(*seed, 1 + r)), model)
        info, cross, own = info + s.T @ s, cross + s.T @ t, own + t.T @ t
    s, t = a21.scores(x, y, model)
    mean, var = efficient(s, t, info / DRAWS, cross / DRAWS, own / DRAWS)
    return search(mean, var, y.sum(axis=0) >= 0.01 * y.sum()), model


def bootstrap(job):
    x, n, model, seed = job
    try:
        t, fit = procedure(x, a21.sample(x, n, model, rng(*seed, 0)), seed)
        return t, len(fit[1])
    except a21.ERRORS:
        return None, None


def run(world, i, workers):
    path = OUT / f"{world}_{i}.json"
    if path.exists():
        return
    start = perf_counter()
    d, x = a21.layout()
    seed = (list(WORLDS).index(world), i)
    y = a21.a20.table(d, WORLDS[world], rng(*seed, 0, 0))
    try:
        t, model = procedure(x, y, (*seed, 0))
    except a21.ERRORS:
        t, c, draws = None, None, []
    else:
        c = len(model[1])
        jobs = [(x, d.N, model, (*seed, j)) for j in range(1, 40)]
        with ProcessPoolExecutor(workers) as pool:
            draws = list(pool.map(bootstrap, jobs))
    null = [v for v, _ in draws]
    p, call = a21.decision(world, t, null)
    failures = [j for j, v in enumerate([t, *null]) if v is None]
    result = dict(world=world, index=i, T=t, null_T=null, p=p, call=call, C=c)
    result.update(null_C=[k for _, k in draws], failures=failures, seconds=perf_counter() - start)
    a19.save(path, result)


def profile():
    """One set without and one with the effect, from a separate stream. T must be plausible."""
    d, x = a21.layout()
    for k, w in enumerate(WORLDS.values()):
        start = perf_counter()
        t, model = procedure(x, a21.a20.table(d, w, rng(98, k)), (98, k, 0))
        print("w", w, "T", t, "C", len(model[1]), "seconds", perf_counter() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="cmd", required=True)
    job = commands.add_parser("run")
    job.add_argument("world", choices=WORLDS)
    job.add_argument("index", type=int, choices=range(20))
    job.add_argument("--workers", type=int, default=4)
    commands.add_parser("collect")
    commands.add_parser("profile")
    args = parser.parse_args()
    if args.cmd == "run":
        run(args.world, args.index, args.workers)
    elif args.cmd == "collect":
        a21.OUT = OUT
        a21.collect()
    else:
        profile()
