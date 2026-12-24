"""Development-only two-label sampler and paired synthetic pilot."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import lead1216_a12 as a12
import lead1216_a13 as a13
import lead1216_a13_replay as replay
import lead1216_core as lc
import numpy as np

BLOCKS = 1
_scan = lc.gibbs


class Pairs:
    def __init__(self, D, Bg, group, N, X):
        # All permutations of each J, J' and W entry share a parameter index.
        _, first = np.unique(D.idx, return_index=True)
        for B in Bg:
            if not np.array_equal(B, D.B(B.ravel()[first])):
                raise ValueError("incompatible asymmetric coefficients")
        self.order = list(combinations(range(D.K), 2))
        self.rows = np.arange(len(N))
        self.grid = np.arange(N.max() + 1)
        self.logs = np.log(np.maximum(self.grid, 1))
        self.terms = {}
        logn = np.log(N)[:, None]
        z = np.column_stack((np.ones(len(N)), X, logn))
        self.u, self.v = D.pl, D.pj
        for a, b in self.order:
            diff = (Bg[:, a] - Bg[:, b])[group]
            h = (z * diff[:, : D.cf]).sum(1)
            j = (diff[:, D.cf : D.cfl] + logn * diff[:, D.cfl : D.cq]) / (N[:, None] - 1)
            w = diff[:, D.cq :] / ((N[:, None] - 1) * (N[:, None] - 2))
            self.terms[a, b] = h, j, w if w.any() else None

    def weights(self, C, a, b):
        """Unnormalized row probabilities, including multiplicity."""
        h, j, w = self.terms[a, b]
        s = (C[:, a] + C[:, b]).astype(int)
        rest = C.copy()
        rest[:, a], rest[:, b] = 0, s - 1
        # At k copies of a, the other cells are rest + k*(e_a-e_b).
        # The logit difference is quadratic in k for unordered pair features.
        base = h + (rest * j).sum(1)
        slope = j[:, a] - j[:, b]
        k = self.grid[: s.max()]
        odds = base[:, None] + slope[:, None] * k
        if w is not None:
            u, v = self.u, self.v
            d = np.zeros(C.shape[1])

            d[a], d[b] = 1, -1
            x, y = rest[:, u], rest[:, v]
            coef = w * np.where(u == v, 0.5, 1.0)
            y -= u == v
            odds += (
                (coef * x * y).sum(1)[:, None]
                + (coef * (x * d[v] + y * d[u])).sum(1)[:, None] * k
                + (coef * d[u] * d[v]).sum(1)[:, None] * k**2
            )
        left = s[:, None] - k
        odds += self.logs[np.maximum(left, 0)] - self.logs[k + 1]
        odds[left <= 0] = -np.inf
        logw = np.empty((len(C), len(k) + 1))
        logw[:, 0] = 0
        np.cumsum(odds, axis=1, out=logw[:, 1:])
        logw -= logw.max(1, keepdims=True)
        return np.exp(logw, out=logw)

    def update(self, C, rng):
        for i in rng.permutation(len(self.order)):
            a, b = self.order[i]
            p = self.weights(C, a, b)
            np.cumsum(p, axis=1, out=p)
            total = p[:, -1]
            draw = np.minimum(rng.random(len(C)) * total, np.nextafter(total, 0))
            n = (p <= draw[:, None]).sum(1)
            C[:, b] += C[:, a] - n
            C[:, a] = n


def gibbs_block(D, Bg, group, N, X, rng, sweeps, init, on_sweep=None, blocks=BLOCKS):
    if not blocks or not sweeps:
        return _scan(D, Bg, group, N, X, rng, sweeps, init, on_sweep)
    N = np.asarray(N)
    pairs = Pairs(D, Bg, np.asarray(group), N, X)
    L = init
    valid = np.arange(L.shape[1]) < N[:, None]
    rows = np.repeat(pairs.rows, N)
    labels = np.tile(np.arange(D.K), len(N))
    for t in range(1, sweeps + 1):
        L, C = _scan(D, Bg, group, N, X, rng, 1, L)
        for _ in range(blocks):
            pairs.update(C, rng)
        # Pair kernels only use counts. Exchangeability permits one uniform
        # conditional assignment after their composition, preserving padding.
        keys = rng.random(L.shape)
        keys[~valid] = 2
        L[rows, keys.argsort(1)[valid]] = np.repeat(labels, C.astype(int).ravel())
        if on_sweep is not None:
            on_sweep(t, C)
    return L, C


class Recorder:
    def __init__(self, lay):
        self.lay = lay
        self.chains = []

    def wrap(self, sampler):
        def run(*args, on_sweep=None):
            if on_sweep is None:
                return sampler(*args)
            burn = a13.WINDOW["burn"]
            trace = np.empty((args[6] - burn, len(self.lay.N), a12.K0), np.int16)
            self.chains.append(trace)

            def observe(t, C):
                if t > burn:
                    trace[t - burn - 1] = C
                on_sweep(t, C)

            return sampler(*args, on_sweep=observe)

        return run

    def report(self, batch):
        rows = []
        for i in np.flatnonzero(self.lay.group == batch):
            x = np.stack([c[:, i] for c in self.chains])
            r = lc.split_rhat(x)
            label = int(np.ptp(x, axis=(0, 1)).argmax())
            rows.append(
                dict(
                    index=int(i),
                    N=int(self.lay.N[i]),
                    batch=batch,
                    label_rhat=r.tolist(),
                    rhat=float(r.max()),
                    label=label,
                    jumps=int(np.count_nonzero(np.diff(x[:, :, label], axis=1))),
                )
            )
        return dict(
            batch=batch, clones=rows, worst_five=sorted(rows, key=lambda row: -row["rhat"])[:5]
        )


def pilot_set(lay, arm, seed, sampler=gibbs_block, recorder=None):
    with patch.object(lc, "gibbs", recorder.wrap(sampler) if recorder else sampler):
        return a13.pilot_one((lay, arm, seed))


def _dev(lay, seed, name):
    rec = Recorder(lay)
    start = perf_counter()
    with patch.object(a13, "LongPilot", replay.Observer):
        ps = pilot_set(lay, "N2", seed, _scan if name == "old" else gibbs_block, rec)
    seconds = perf_counter() - start
    r = ps.rhat()
    ess = [replay.dependence(x)[1] for x in ps.trace.transpose(2, 0, 1)]
    batch = int(r.argmax() // (len(r) // len(a12.CELLS)))
    return dict(
        rhat_max=float(r.max()),
        above_1_01=int((r > 1.01).sum()),
        min_ess=float(np.nanmin(ess)),
        seconds_per_1000_sweeps=seconds * 1000 / (500 + ps.m * ps.sweeps),
        **rec.report(batch),
    )


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return str(x) if isinstance(x, float) and not np.isfinite(x) else x


def pilot_seeds(arm):
    if arm not in a12.ARM_ID:
        raise ValueError("unknown pilot arm")
    if arm == "N2":
        return [a13.seed("pilot-n2", arm, i) for i in range(50)]
    return [a12.SEED_PILOT + 10000 * a12.ARM_ID[arm] + i for i in range(50)]


def _gate_one(args):
    lay, arm, seed = args
    if seed not in pilot_seeds(arm):
        raise ValueError("unused pilot seed")
    start = perf_counter()
    # Use the replay window but retain A12's arm definitions, including P1/P2.
    with patch.object(lc, "gibbs", gibbs_block), patch.object(lc, "PilotSet", a13.LongPilot):
        ps = a12.pilot_set(lay, arm, seed)
    return ps, perf_counter() - start


def devgate(lay, arm):
    seeds = pilot_seeds(arm)
    items = a12.pmap(_gate_one, [(lay, arm, s) for s in seeds])
    sets = [ps for ps, _ in items]
    mask = lc.label_total_mask(lc.Design(a12.K0, lay.X.shape[1]), len(a12.CELLS))
    gate = lc.pilot_gate(sets, mask)
    del gate["pass"]
    gate["dev_check1"] = gate.pop("check1_pass")
    gate["dev_check2"] = gate.pop("check2_pass")
    counts = [int(np.count_nonzero(ps.rhat() > 1.01)) for ps in sets]
    sweeps = sum(500 + ps.m * ps.sweeps for ps in sets)
    return dict(
        scope="development only",
        arm=arm,
        seeds=seeds,
        seconds_per_1000_sweeps=1000 * sum(t for _, t in items) / sweeps,
        above_1_01=sum(counts),
        seeds_affected=[s for s, n in zip(seeds, counts, strict=True) if n],
        **gate,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    dev = modes.add_parser("dev")
    dev.add_argument("seed", type=int)
    gate = modes.add_parser("devgate")
    gate.add_argument("arm", choices=a12.ARM_ID)
    for mode in (dev, gate):
        mode.add_argument("layout")
        mode.add_argument("outdir", type=Path)
    args = parser.parse_args()
    lay = a12.formal(args.layout)[0]
    if args.mode == "devgate":
        result = devgate(lay, args.arm)
        filename = f"devgate_{args.arm}.json"
    else:
        result = dict(scope="development only", seed=args.seed, arm="N2")
        with ProcessPoolExecutor(2) as pool:
            tasks = {name: pool.submit(_dev, lay, args.seed, name) for name in ("old", "new")}
            for name, task in tasks.items():
                result[name] = task.result()
        filename = f"dev_{args.seed}.json"
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / filename).write_text(
        json.dumps(clean(result), indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
