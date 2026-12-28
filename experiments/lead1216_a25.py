"""A25 synthetic. Full simulated gate for the test chosen in A24."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lead1216_a24 as a24  # noqa: E402

a19, a21 = a24.a19, a24.a21
OUT = a19.ROOT / "a25"
CLASSES, TRIPLE = 8, 3.828
WORLDS = dict(
    W0a=(0.18, 2.65, 0), W0b=(0.58, 0, 0), W1=(0.18, 2.65, a19.AMPLITUDE), WX=(0.18, 2.65, 0)
)
SETS = dict(W0a=200, W0b=200, W1=200, WX=200)


def draw(d, params, random):
    lab = a19.draw(d, *params, random)
    return np.bincount(d.cc * a21.K + lab, minlength=len(d.N) * a21.K).reshape(-1, a21.K)


def draw_triple(d, params, random):
    """W0a clones reweighted by one label triple, by rejection within each clone."""
    n = np.asarray(d.N)
    scale = TRIPLE / ((n - 1) * (n - 2))
    top = (n // 3) * ((n + 1) // 3) * ((n + 2) // 3)
    out = np.zeros((len(n), a21.K), int)
    todo = np.ones(len(n), bool)
    while todo.any():
        y = draw(d, params, random)
        keep = todo & (random.random(len(n)) < np.exp(scale * (y[:, :3].prod(axis=1) - top)))
        out[keep] = y[keep]
        todo &= ~keep
    return out


def run(i, workers):
    path = OUT / f"G_{i}.json"
    if path.exists():
        return
    start = perf_counter()
    d, x = a21.layout()
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for k, (world, params) in enumerate(WORLDS.items()):
            if i >= SETS[world]:
                continue
            seed = (k, 5000 + i)
            make = draw_triple if world == "WX" else draw
            y = make(d, params, a24.rng(*seed, 0))
            try:
                model = a24.reference(x, y, (*seed, 0))
            except a21.ERRORS:
                rows.append(dict(world=world, T=None, null_T=[]))
                continue
            jobs = [(x, y, d.N, model, CLASSES, seed, b) for b in range(1 + a24.BOOTS)]
            t, *null = pool.map(a24.score, jobs)
            rows.append(dict(world=world, T=t, null_T=null))
    a19.save(path, dict(index=i, rows=rows, seconds=perf_counter() - start))


def called(row):
    if row["T"] is None or None in row["null_T"]:
        return row["world"] in ("W0a", "W0b")
    return a24.called(row)


def passes(calls):
    return calls["W0a"] <= 15 and calls["W0b"] <= 15 and calls["W1"] >= 160


def collect():
    rows = [r for i in range(200) for r in a19.read(OUT / f"G_{i}.json")["rows"]]
    calls, means = {}, {}
    for w, size in SETS.items():
        part = [r for r in rows if r["world"] == w]
        if len(part) != size:
            raise ValueError("incomplete run")
        calls[w] = sum(map(called, part))
        good = [r for r in part if r["T"] is not None and None not in r["null_T"]]
        if good:
            means[w] = [np.mean([r["T"] for r in good]), np.mean([r["null_T"] for r in good])]
    failed = sum(r["T"] is None or None in r["null_T"] for r in rows)
    means = {w: [float(v) for v in m] for w, m in means.items()}
    result = dict(calls=calls, mean_T_and_reference=means, failed=failed, passed=passes(calls))
    a19.save(OUT / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    job = commands.add_parser("run")
    job.add_argument("index", type=int, choices=range(200))
    job.add_argument("--workers", type=int, default=4)
    commands.add_parser("collect")
    args = parser.parse_args()
    if args.cmd == "run":
        run(args.index, args.workers)
    else:
        print(collect())


if __name__ == "__main__":
    main()
