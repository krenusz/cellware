"""A26 synthetic. False alarms of the frozen A24 test in messier no-effect worlds."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lead1216_a25 as a25  # noqa: E402

a19, a21, a24 = a25.a19, a25.a21, a25.a24
OUT = a19.ROOT / "a26"
BASE, SETS, LIMIT = a25.WORLDS["W0a"], 200, 15
SD, STEPS = 1.0, 3000
SMALL, WEAK, STRONG = 4, 1.65, 3.65
SHARE, ERROR = 0.5, 0.4
PARTNER = np.array([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 10])


def off(d, random):
    """Different-label pairs, by independence Metropolis from W0a clones."""
    n = np.asarray(d.N)
    pair = np.triu(random.normal(0, SD, (a21.K, a21.K)), 1)

    def energy(y):
        return ((y @ pair) * y).sum(axis=1) / (n - 1)

    y = a25.draw(d, BASE, random)
    e = energy(y)
    for _ in range(STEPS):
        new = a25.draw(d, BASE, random)
        f = energy(new)
        take = np.log(random.random(len(n))) < f - e
        y[take], e[take] = new[take], f[take]
    return y


def size(d, random):
    weak, strong = [a25.draw(d, (BASE[0], j, 0), random) for j in (WEAK, STRONG)]
    return np.where(np.asarray(d.N)[:, None] <= SMALL, weak, strong)


def err(d, random):
    y = a25.draw(d, BASE, random)
    rate = np.where(random.random(len(y)) < SHARE, ERROR, 0)
    rate = rate[:, None] * (PARTNER != np.arange(a21.K))
    moved = random.binomial(y, rate)
    return y - moved + moved[:, PARTNER]


WORLDS = dict(OFF=off, SIZE=size, ERR=err)


def run(i, workers):
    path = OUT / f"M_{i}.json"
    if path.exists():
        return
    start = perf_counter()
    d, x = a21.layout()
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for k, (world, make) in enumerate(WORLDS.items()):
            seed = (k, 6000 + i)
            y = make(d, a24.rng(*seed, 0))
            try:
                model = a24.reference(x, y, (*seed, 0))
            except a21.ERRORS:
                rows.append(dict(world=world, T=None, null_T=[]))
                continue
            jobs = [(x, y, d.N, model, a25.CLASSES, seed, b) for b in range(1 + a24.BOOTS)]
            t, *null = pool.map(a24.score, jobs)
            rows.append(dict(world=world, T=t, null_T=null))
    a19.save(path, dict(index=i, rows=rows, seconds=perf_counter() - start))


def failed(row):
    return row["T"] is None or None in row["null_T"]


def collect():
    rows = [r for i in range(SETS) for r in a19.read(OUT / f"M_{i}.json")["rows"]]
    result = {}
    for w in WORLDS:
        part = [r for r in rows if r["world"] == w]
        if len(part) != SETS:
            raise ValueError("incomplete run")
        good = [r for r in part if not failed(r)]
        calls = len(part) - len(good) + sum(map(a24.called, good))
        gap = [r["T"] - np.mean(r["null_T"]) for r in good]
        result[w] = dict(
            calls=calls,
            failed=len(part) - len(good),
            gap=float(np.mean(gap)) if gap else None,
            tolerated=calls <= LIMIT,
        )
    a19.save(OUT / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    job = commands.add_parser("run")
    job.add_argument("index", type=int, choices=range(SETS))
    job.add_argument("--workers", type=int, default=4)
    commands.add_parser("collect")
    args = parser.parse_args()
    if args.cmd == "run":
        run(args.index, args.workers)
    else:
        print(collect())


if __name__ == "__main__":
    main()
