"""A24 synthetic. The A22 score with few classes against reference sets from a richer model."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lead1216_a23 as a23  # noqa: E402

a19, a21, WORLDS = a23.a19, a23.a21, a23.WORLDS
OUT = a19.ROOT / "a24"
REFERENCE, SCORES, BOOTS, SETS = 14, (4, 8), 39, dict(W0a=200, W1=40)


def rng(*tags):
    return a19.rng(24, *tags)


def reference(x, y, seed):
    """The penalised fit the reference sets are drawn from."""
    fit = a21.Fit(x, y)
    starts = fit.starts((23, *seed), REFERENCE)
    best = a21.optimize(fit.loss, starts, (REFERENCE,), maxiter=3000, ftol=1e-9, maxcor=20)
    return fit.unpack(best.x, REFERENCE)


def score(job):
    """T with c classes on the data (b = 0) or on reference set b, the same set for every c."""
    x, y, n, model, c, seed, b = job
    try:
        if b:
            y = a21.sample(x, n, model, rng(*seed, b))
        return a23.fixed(x, y, c, (*seed, b))[0]
    except a21.ERRORS:
        return None


def run(i, workers):
    path = OUT / f"S_{i}.json"
    if path.exists():
        return
    start = perf_counter()
    d, x = a21.layout()
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for world in (w for w in WORLDS if i < SETS[w]):
            seed = (list(WORLDS).index(world), 3000 + i)
            y = a21.a20.table(d, WORLDS[world], rng(*seed, 0))
            try:
                model = reference(x, y, (*seed, 0))
            except a21.ERRORS:
                rows += [dict(world=world, C=c, T=None, null_T=[]) for c in SCORES]
                continue
            jobs = [(x, y, d.N, model, c, seed, b) for c in SCORES for b in range(1 + BOOTS)]
            vals = iter(pool.map(score, jobs))
            for c in SCORES:
                t, *null = (next(vals) for _ in range(1 + BOOTS))
                rows.append(dict(world=world, C=c, T=t, null_T=null))
    a19.save(path, dict(index=i, rows=rows, seconds=perf_counter() - start))


def called(row):
    """A failed fit counts against the test in both worlds."""
    if row["T"] is None or None in row["null_T"]:
        return row["world"] == "W0a"
    if len(row["null_T"]) != BOOTS:
        raise ValueError("wrong number of reference sets")
    return sum(v >= row["T"] for v in row["null_T"]) <= 1


def choose(calls):
    ok = [c for c in SCORES if calls[c]["W0a"] <= 15 and calls[c]["W1"] >= 30]
    return max(ok, key=lambda c: (calls[c]["W1"], -c)) if ok else None


def collect():
    rows = [r for i in range(SETS["W0a"]) for r in a19.read(OUT / f"S_{i}.json")["rows"]]
    calls, means = {c: {} for c in SCORES}, {c: {} for c in SCORES}
    for c in SCORES:
        for w, size in SETS.items():
            part = [r for r in rows if r["C"] == c and r["world"] == w]
            if len(part) != size:
                raise ValueError("incomplete run")
            calls[c][w] = sum(map(called, part))
            good = [r for r in part if r["T"] is not None and None not in r["null_T"]]
            if good:
                null = [sum(r["null_T"]) / BOOTS for r in good]
                means[c][w] = [sum(r["T"] for r in good) / len(good), sum(null) / len(good)]
    failed = sum(r["T"] is None or None in r["null_T"] for r in rows)
    result = dict(calls=calls, mean_T_and_reference=means, failed=failed, chosen=choose(calls))
    a19.save(OUT / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    job = commands.add_parser("run")
    job.add_argument("index", type=int, choices=range(SETS["W0a"]))
    job.add_argument("--workers", type=int, default=4)
    commands.add_parser("collect")
    args = parser.parse_args()
    if args.cmd == "run":
        run(args.index, args.workers)
    else:
        print(collect())


if __name__ == "__main__":
    main()
