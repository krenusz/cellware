"""Development-only two-label sampler and paired synthetic pilot."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from itertools import combinations
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import lead1216_a12 as a12
import lead1216_a13 as a13
import lead1216_a13_replay as replay
import lead1216_core as lc
import numpy as np
from filelock import FileLock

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


W_ARMS = tuple(f"N{i}" for i in range(7))
W_ALPHA = 0.05 / 63
W_TAG = 0xA14DECAF


def _settings(test):
    return dict(
        test=test,
        sets=2 if test else 50,
        windows=[2, 4, 8] if test else [200, 400, 800],
        production=4 if test else 64,
        reference=2 if test else 4,
        burn=4 if test else 2200,
        classification=2,
        blocks=8 if test else 20,
        length=2 if test else 100,
        draws=99 if test else 20000,
        tag=W_TAG,
        kernel=BLOCKS,
        layout=a12.LAYOUT_SHA256,
        parent=a12.core_sha(),
        code=a12.hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
    )


def _stream(arm, i, role, c, test=False):
    return np.random.SeedSequence(W_TAG, spawn_key=(int(test), W_ARMS.index(arm), i, role, c))


def _mask():
    return lc.label_total_mask(lc.Design(a12.K0, 14), len(a12.CELLS))


def _warm_one(args):
    lay, arm, i, cfg = args
    d = lc.Design(a12.K0, lay.X.shape[1])
    rng = np.random.default_rng(pilot_seeds(arm)[i])
    _, _, ths = a12.truth(d, arm, rng)
    base = (d, np.stack([d.B(t) for t in ths]), lay.group, lay.N, lay.X)

    def start(r):
        return lc.init_labels(lay.N, a12.K0, r, "uniform")

    # Replay the observation, then discard it because every new start is uniform.
    gibbs_block(*base, rng, 500, start(rng))

    def stats(counts):
        return lc.chain_stats(d, counts.astype(float), lay.N, lay.group, len(a12.CELLS)).round(9)

    def stream(role, c):
        return np.random.default_rng(_stream(arm, i, role, c, cfg["test"]))

    b, h, r = cfg["blocks"], cfg["length"], cfg["reference"]
    burn = cfg["burn"]

    def reference(r, role):
        ps = lc.PilotSet(r, len(_mask()), sweeps=burn + b * h, burn=burn, ref0=burn + 1, pseudo=[])
        rec = Recorder(lay)
        with patch.dict(a13.WINDOW, burn=burn):
            for c in range(r):
                rng = stream(role, c)
                rec.wrap(gibbs_block)(*base, rng, ps.sweeps, start(rng), on_sweep=lambda t, C: None)
                ps.late[c] = [stats(x) for x in rec.chains.pop()]
        return ps

    _, _, mode, occ = reference(cfg["classification"], 3).late_summary()
    dense = occ < 0.95
    ps = reference(r, 0)
    late = ps.late.reshape(r, b, h, -1)
    prod = []
    for c in range(cfg["production"]):
        rng = stream(1, c)
        draws = []

        def record(t, C, draws=draws):
            if t in cfg["windows"]:
                draws.append(stats(C))

        gibbs_block(*base, rng, cfg["windows"][-1], start(rng), on_sweep=record)
        prod.append(draws)
    return dict(
        prod=np.array(prod),
        mode=mode,
        dense=dense,
        constant=np.ptp(ps.late, axis=(0, 1)) == 0,
        totals=(late[..., ~dense] != mode[~dense]).sum(-1),
        rhat=lc.split_rhat(ps.late).max(),
        mean=late.mean(2),
        square=(late**2).mean(2),
        dep=(late != mode).mean(2),
    )


def _warm_part(lay, arm, out, part, nparts, test):
    from tempfile import NamedTemporaryFile

    cfg = _settings(test)
    if not 0 <= part < nparts <= cfg["sets"]:
        raise ValueError("invalid split")
    target = out / f"warmup_{arm}_{part}_of_{nparts}.npz"
    if target.exists():
        raise FileExistsError(target)
    ids = list(range(part, cfg["sets"], nparts))
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(_warm_one, [(lay, arm, i, cfg) for i in ids]))
    out.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out, delete=False) as f:
        np.savez_compressed(
            f,
            arm=arm,
            settings=json.dumps(cfg),
            ids=ids,
            seeds=np.array(pilot_seeds(arm))[ids],
            **{k: np.stack([x[k] for x in rows]) for k in rows[0]},
        )
    try:
        target.hardlink_to(f.name)
    finally:
        Path(f.name).unlink()


def _weights(rng, n, k):
    # Counts from k independent uniform picks per row.
    picks = rng.integers(k, size=(n, k)) + k * np.arange(n)[:, None]
    return np.bincount(picks.ravel(), minlength=n * k).reshape(n, k)


def _unscaled(row):
    return row["dense"] & (
        row.get("constant", False) | (row["square"].mean((0, 1)) <= row["mean"].mean((0, 1)) ** 2)
    )


def _bootstrap(rows, labels, length, rng, B, span=2):
    """One extra coordinate carries the sparse departure count across all sets."""
    m, w, s = rows[0]["prod"].shape
    observed = np.zeros((w, s + 1))
    null = np.zeros((B, w, s + 1))
    ns = np.zeros(s)
    for row in rows:
        p, ref, sq, dep, mode = (row[k] for k in ("prod", "mean", "square", "dep", "mode"))
        r, b, _ = ref.shape
        mu = ref.mean((0, 1))
        sparse = ~row["dense"]
        dense = row["dense"] & ~_unscaled(row)
        totals = row["totals"].ravel()
        ns += m * dense
        n = r * b * length
        var = (sq.mean((0, 1)) - mu**2) * n / (n - 1)
        sd = np.sqrt(np.where(dense & (var > 0), var, 1))
        x = np.concatenate(
            [np.where(dense, p - mu, 0), ((p != mode) & sparse).sum(-1, keepdims=True)], axis=-1
        )
        y = np.concatenate(
            [np.where(dense, ref - mu, 0), dep[..., sparse].sum(-1, keepdims=True)], axis=-1
        )
        avg = x.mean(0)
        diff = avg - y.mean((0, 1))
        diff[:, :s] /= sd
        observed += m * diff
        z = np.concatenate([y, sq - 2 * mu * ref + mu**2], axis=-1)
        pairs = sum(np.roll(z, -j, axis=1) for j in range(span)) / span
        centred = pairs - pairs.mean(1, keepdims=True)
        xp = (x - avg).reshape(m, -1)
        for lo in range(0, B, 512):
            batch = min(512, B - lo)
            weights = _weights(rng, batch, m)
            dx = (weights @ xp).reshape(batch, w, -1) / np.sqrt(m * (m - 1))
            picks = rng.integers(len(totals), size=(batch, w, m))
            dx[:, :, s] = totals[picks].mean(-1) - totals.mean()
            starts = rng.integers(b, size=(batch, r, b // span)) + b * np.arange(batch * r).reshape(
                batch, r, 1
            )
            counts = np.bincount(starts.ravel(), minlength=batch * r * b).reshape(batch, r * b)
            dz = counts @ centred.reshape(r * b, -1) * (span / (r * b)) / np.sqrt(1 - span / b)
            delta = dx - dz[:, None, : s + 1]
            v = (dz[:, s + 1 :] + z[..., s + 1 :].mean((0, 1)) - dz[:, :s] ** 2) * n / (n - 1)
            scale = np.sqrt(np.where(dense & (v > 0), v, sd**2))
            delta[:, :, :s] /= scale[:, None, :]
            null[lo : lo + batch] += m * delta
    root = np.sqrt(np.maximum(ns, 1))

    def metrics(a):
        scores = a[..., :s] / root
        return np.stack(
            [abs(scores).max(-1), abs(a[..., s]), (scores[..., labels] ** 2).sum(-1)], axis=-1
        )

    output = metrics(observed), metrics(null), observed[:, :s] / root**2, ns
    if not all(np.isfinite(a).all() for a in output):
        raise ValueError("nonfinite bootstrap")
    return output


def _report(rows, labels, cfg, rng, span):
    val, null, means, ns = _bootstrap(rows, labels, cfg["length"], rng, cfg["draws"], span)
    ps = (1 + (null >= val).sum(0)) / (1 + len(null))
    result = {}
    for j, t in enumerate(cfg["windows"]):
        k = int(np.where(ns > 0, abs(means[j]), -1).argmax())
        radius = np.quantile(null[:, j, 0], 0.95) / np.sqrt(max(ns[k], 1))
        largest = (
            dict(
                index=k,
                signed_sd=means[j, k],
                absolute_sd=abs(means[j, k]),
                interval95=[means[j, k] - radius, means[j, k] + radius],
            )
            if ns.any()
            else None
        )
        result[t] = dict(
            values=dict(zip("DMQ", val[j].tolist(), strict=True)),
            p=dict(zip("DMQ", ps[j].tolist(), strict=True)),
            flags=[name for name, p in zip("DMQ", ps[j], strict=True) if p <= W_ALPHA],
            largest=largest,
            label_sd=[means[j, i] if ns[i] else None for i in np.flatnonzero(labels)],
        )
    return dict(n=ns.tolist(), windows=result)


def _decision(windows, flags, disagreement=False):
    clean = {w: not any(flags[j:]) for j, w in enumerate(windows)}
    return dict(
        clean=clean,
        settled=None if disagreement else next((w for w in windows if clean[w]), None),
        investigate=bool(flags[-1] or disagreement),
    )


def _warm_summary(out, test):
    cfg = _settings(test)
    target = out / ("warmup_test_summary.json" if test else "warmup_summary.json")
    if target.exists():
        raise FileExistsError(target)
    groups = {a: {} for a in W_ARMS}
    s = len(_mask())
    shape = (cfg["reference"], cfg["blocks"], s)
    shapes = dict(
        prod=(cfg["production"], 3, s),
        mode=(s,),
        dense=(s,),
        constant=(s,),
        totals=(*shape[:2], cfg["length"]),
        rhat=(),
        mean=shape,
        square=shape,
        dep=shape,
    )
    for path in sorted(out.glob("*.npz")):
        with np.load(path, allow_pickle=False) as f:
            arm = str(f["arm"])
            if arm not in groups or json.loads(str(f["settings"])) != cfg:
                raise ValueError("wrong settings")
            ids = f["ids"]
            if (
                ids.ndim != 1
                or ids.dtype.kind not in "iu"
                or not len(ids)
                or np.any((ids < 0) | (ids >= cfg["sets"]))
                or not np.array_equal(f["seeds"], np.array(pilot_seeds(arm))[ids])
            ):
                raise ValueError("wrong sets")
            arrays = {k: f[k] for k in shapes}
            for k, a in arrays.items():
                if a.shape != (len(ids), *shapes[k]) or not (
                    np.isfinite(a).all() or (k == "rhat" and np.all(a >= 0))
                ):
                    raise ValueError("invalid array")
            _validate(arrays)
            for j, i in enumerate(ids):
                if i in groups[arm]:
                    raise ValueError("duplicate set")
                groups[arm][i] = {k: a[j] for k, a in arrays.items()}
    if any(len(g) != cfg["sets"] for g in groups.values()):
        raise ValueError("missing sets")
    windows = cfg["windows"]
    reports = {}
    for arm, g in groups.items():
        rows = [g[i] for i in range(cfg["sets"])]
        reports[arm] = _arm_report(rows, cfg, arm)
    flags = [any(v["status"][w] != "clear" for v in reports.values()) for w in windows]
    bad = any(v["disagreement"] for v in reports.values())
    result = dict(
        scope="TEST ONLY" if test else "development only", settings=cfg, alpha=W_ALPHA, arms=reports
    )
    if not test:
        result.update(_decision(windows, flags, bad))
        result["status"] = {
            w: (
                "undetermined"
                if any(v["status"][w] == "undetermined" for v in reports.values())
                else "flagged"
                if flags[j]
                else "clear"
            )
            for j, w in enumerate(windows)
        }
    with target.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)


def _validate(a):
    if np.any(a["rhat"] < 0) or np.any(a["totals"] != np.floor(a["totals"])):
        raise ValueError("invalid R-hat or departure total")
    if np.any((a["dep"] < 0) | (a["dep"] > 1)):
        raise ValueError("departure fraction")
    if np.any(a["square"] + 1e-12 * np.maximum(1, a["square"]) < a["mean"] ** 2):
        raise ValueError("second moment")
    if (
        a["dense"].dtype != bool
        or a["constant"].dtype != bool
        or np.any(a["totals"] < 0)
        or not np.allclose(
            a["totals"].mean(-1),
            (a["dep"] * ~a["dense"][:, None, None, :]).sum(-1),
            rtol=0,
            atol=1e-10,
        )
    ):
        raise ValueError("sparse totals")


def _status(left, right):
    # Any metrics at both lengths flag the arm, even if different.
    # Across arms undetermined takes precedence over flagged.
    if bool(left) != bool(right):
        return "undetermined"
    return "flagged" if left else "clear"


def _arm_report(rows, cfg, arm):
    reports = [
        _report(rows, _mask(), cfg, np.random.default_rng(_stream(arm, 0, 2, j, cfg["test"])), span)
        for j, span in enumerate((2, 4))
    ]
    worst = float(max(x["rhat"] for x in rows))
    counts = sum(int(_unscaled(x).sum()) for x in rows)
    return dict(
        rhat_max=worst if np.isfinite(worst) else "inf",
        disagreement=worst > 1.01,
        constant_dense=counts,
        by_block={
            span * cfg["length"]: report for span, report in zip((2, 4), reports, strict=True)
        },
        status={
            w: _status(*(report["windows"][w]["flags"] for report in reports))
            for w in cfg["windows"]
        },
    )


SCENARIOS = {
    "normal": (0.02, 1),
    "skewed": (0.02, 1),
    "correlated": (0.02, 1),
    "rare001": (0.001, 1),
    "rare01": (0.01, 1),
    "rare04": (0.04, 1),
    "time7": (0.02, 7),
    "time20": (0.02, 20),
}


def _truth_sample(name, rng, n, shift=0):
    # Exact sufficient statistics for independent runs of repeated innovations.
    prob, tau = SCENARIOS[name]
    k, rem = divmod(2000, tau)
    count = 4 * k
    shape = (n, 50, 2)
    if name in ("skewed", "correlated"):

        def binary(size):
            if name == "skewed":
                return rng.binomial(size, 0.15, shape)
            a, b, c, d = rng.multinomial(size, [0.45, 0.05, 0.05, 0.45], shape[:2]).transpose(
                2, 0, 1
            )
            return np.stack([a + b, a + c], -1)

        prod = binary(64) / 64
        mu = binary(8000) / 8000
        var = mu * (1 - mu) * 8000 / 7999
    else:
        prod = rng.normal(size=shape) / 8
        avg = rng.normal(size=shape) / np.sqrt(count)
        mu = avg * (tau * count / 8000)
        ss = tau * (rng.chisquare(count - 1, shape) + count * avg**2)
        if rem:
            tail = rng.normal(size=(*shape, 4))
            mu += rem * tail.sum(-1) / 8000
            ss += rem * (tail**2).sum(-1)
        var = (ss - 8000 * mu**2) / 7999
    prod[:, :, 0] += shift
    z = ((prod - mu) / np.sqrt(var)).mean(1) * np.sqrt(3200)
    ref = tau * rng.binomial(50 * count, prob, n) + rem * rng.binomial(200, prob, n)
    events = rng.binomial(3200, prob + shift * np.sqrt(prob * (1 - prob)), n)
    return np.stack([abs(z).max(1), abs(events - ref / 125), (z * z).sum(1)], 1)


def _synthetic(name, rng):
    prob, tau = SCENARIOS[name]

    def generate(shape):
        if name == "skewed":
            x, y = rng.random((2, *shape)) < 0.15
        elif name == "correlated":
            x = rng.random(shape) < 0.5
            y = x ^ (rng.random(shape) < 0.1)
        else:
            x, y = rng.normal(size=(2, *shape))
        return np.stack([x, y, rng.random(shape) < prob], -1).astype(float)

    prod = generate((50, 64, 1))
    ref = (
        generate((50, 4, (1999 // tau) + 1))
        .repeat(tau, axis=2)[:, :, :2000]
        .reshape(50, 4, 20, 100, 3)
    )
    return [
        dict(
            prod=p,
            mode=np.zeros(3),
            dense=np.array([True, True, False]),
            mean=x.mean(2),
            square=(x * x).mean(2),
            dep=(x != 0).mean(2),
            totals=x[..., 2],
        )
        for p, x in zip(prod, ref, strict=True)
    ]


def _calibrate_one(name, trials=30, N=40000, B=20000):
    rng = np.random.default_rng(
        np.random.SeedSequence(W_TAG, spawn_key=(9, list(SCENARIOS).index(name)))
    )
    effects = [0, 0.05, 0.1, 0.2] if name == "normal" else [0]
    samples = [
        np.concatenate(
            [_truth_sample(name, rng, min(2000, N - i), effect) for i in range(0, N, 2000)]
        )
        for effect in effects
    ]
    rates = []
    hits = np.zeros((3, N, 3))
    rank = int((B + 1) * W_ALPHA)
    for _ in range(trials):
        rows = _synthetic(name, rng)
        cuts = []
        for span in (2, 4):
            null = _bootstrap(rows, np.array([True, True, False]), 100, rng, B, span)[1][:, 0]
            cuts.append(np.partition(null, -rank, axis=0)[-rank])
        cuts.append(np.minimum(*cuts))
        hits += samples[0][None, :, :] > np.array(cuts)[:, None, :]
        rates.append([[(sample > cut).mean(0) for cut in cuts] for sample in samples])
    avg = np.mean(rates, 0)
    ratios = avg[0] / W_ALPHA
    # Crossed trial and draw effects. Subtract the interaction counted twice.
    vt = np.var(np.asarray(rates)[:, 0], axis=0, ddof=1)
    vn = np.var(hits / trials, axis=1, ddof=1)
    residual = (
        trials * N * avg[0] * (1 - avg[0]) - N * (trials - 1) * vt - trials * (N - 1) * vn
    ) / ((N - 1) * (trials - 1))
    se = np.sqrt(np.maximum(0, vt / trials + vn / N - residual / (trials * N))) / W_ALPHA
    return dict(
        trial_rates=np.asarray(rates)[:, 0].tolist(),
        se=se.tolist(),
        ratios=ratios.tolist(),
        power=avg[1:].tolist(),
        accepted=bool((ratios <= 2).all()) if SCENARIOS[name][1] <= 7 else None,
    )


def _calibrate(path):
    if path.exists():
        raise FileExistsError(path)
    with ProcessPoolExecutor(4) as pool:
        results = dict(zip(SCENARIOS, pool.map(_calibrate_one, SCENARIOS), strict=True))
    with path.open("x") as f:
        json.dump(
            dict(
                order=["200", "400", "either"],
                metrics=["D", "M", "Q"],
                effects=[0.05, 0.1, 0.2],
                trials=30,
                N=40000,
                B=20000,
                results=results,
            ),
            f,
            indent=2,
            allow_nan=False,
        )


# Synthetic stages. "stage" takes an arm and zero-based job, "stage-summary"
# closes that phase (calibrate freezes the cutoff). Keep the entire run tree.
PHASES = ("pilot", "calibrate", "validate", "power-pilot", "power")


def _window(b):
    a13.require(type(b) is int and b in (200, 400, 800), "invalid burn")
    shift = b - 200
    return dict(
        burn=b,
        prod=b,
        sweeps=4200 + shift,
        ref0=3701 + shift,
        pseudo=[t + shift for t in a13.WINDOW["pseudo"]],
    )


PLAN = dict(
    settled=True,
    registration="f5bb2dd3d141fc673980de4096528b563d44531602228cb28187b7e2a65f62d2",
    warmup_sha256="f29f3b49e3b1f19c981bc691ba2cb720401e69139804f1feb049df3f40413969",
    window=_window(200),
    bases=dict(zip(PHASES, range(33261216, 38261216, 1000000), strict=True)),
    sizes=dict(zip(PHASES, a13.SIZE.values(), strict=True)),
    job=1000,
    block=100,
    grid=a13.GRID,
    nulls=a13.NULLS,
    offset=10,
    penalty=1,
    initial=500,
    test=False,
)
require = a13.require


PREREG14 = Path(__file__).with_name("PREREG_LEAD1216.md")


def _plan(test):
    if test:
        return dict(
            PLAN,
            test=True,
            bases={p: b + 10000000 for p, b in PLAN["bases"].items()},
            sizes={p: 1 if "pilot" in p else 2 for p in PHASES},
            job=1,
            block=1,
            nulls=["N1"],
            grid=a13.GRID[:1],
            initial=3,
            window=dict(sweeps=12, burn=2, prod=2, pseudo=[3, 4, 5, 6], ref0=7),
        )
    require(PLAN["settled"], "unsettled burn-in")
    # Universal newline translation gives LF before UTF-8 hashing.
    text = PREREG14.read_text(encoding="utf8")
    require(
        any(
            line.startswith("### Amendment 14:")
            and "in force" in line
            and "not in force" not in line
            and "draft" not in line.lower()
            for line in text.splitlines()
        )
        and a12.hashlib.sha256(text.encode()).hexdigest() == PLAN["registration"],
        "unregistered amendment or text mismatch",
    )
    require(
        PLAN["window"] == _window(PLAN["window"]["burn"]) and PLAN["warmup_sha256"],
        "warm-up not pinned",
    )
    return PLAN


def _warm_lock(path, cfg):
    raw = path.read_bytes()
    require(a12.hashlib.sha256(raw).hexdigest() == cfg["warmup_sha256"], "warm-up digest")
    data = json.loads(raw)
    b = data.get("settled")
    require(
        data.get("scope") == "development only"
        and data.get("settings", {}).get("test") is False
        and data.get("investigate") is False
        and cfg["window"] == _window(b)
        and set(data.get("arms", {})) == set(W_ARMS)
        and data.get("clean", {}).get(str(b)) is True,
        "invalid warm-up summary",
    )


def _arms(cfg, stage):
    return list(map(str, range(len(cfg["grid"])))) if stage.startswith("power") else cfg["nulls"]


def _seed(cfg, stage, arm, i):
    require(arm in _arms(cfg, stage) and 0 <= i < cfg["sizes"][stage], "invalid arm or set")
    j = int(arm) if stage.startswith("power") else a13.NULLS.index(arm)
    return cfg["bases"][stage] + 10000 * j + i


def _header(lay, cfg):
    import platform

    import scipy

    window = cfg["window"]
    require(
        window["burn"] == window["prod"] and (window["sweeps"] - window["burn"]) % 2 == 0,
        "pilot window",
    )
    # A12 and A13 use scalar seeds below this bound. Warm-up uses tagged spawn keys.
    old = max(a12.SEED_ARM, a12.SEED_PEN, a12.SEED_PILOT, *a13.BASE.values()) + 99999
    bases = sorted(cfg["bases"].values())
    require(
        old < bases[0]
        and bases[-1] + 99999 < W_TAG
        and max(cfg["sizes"].values()) <= 10000
        and min(np.diff(bases)) >= 100000,
        "seed overlap",
    )
    tests = Path(__file__).resolve().parents[1] / "tests"
    code = [
        Path(__file__),
        Path(replay.__file__),
        *[tests / f"test_lead1216_{x}.py" for x in ("core", "a12", "a13", "a13_replay", "a14")],
    ]
    parent = a13.header(lay)
    for key in ("code_sha256", "seeds_sha256", "config_sha256"):
        parent["parent_" + key] = parent.pop(key)
    return dict(
        parent,
        settings=cfg,
        code_sha256=a13.digest(
            [
                parent["parent_code_sha256"],
                *[
                    a12.hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest()
                    for p in code
                ],
            ]
        ),
        config_sha256=a13.digest(cfg),
        seeds_sha256=a13.digest([cfg["bases"], cfg["sizes"], 10000, cfg["nulls"], cfg["grid"]]),
        versions=dict(
            python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__
        ),
    )


def _score14(args):
    lay, cfg, stage, arm, i = args
    seed = _seed(cfg, stage, arm, i)
    with a13.generator(arm), patch.object(lc, "gibbs", gibbs_block):
        labels = a12.simulate(lay, arm, seed, sweeps=cfg["window"]["prod"])
    start = perf_counter()
    row = dict(a13.analyse(lay, labels), set=i, seed=seed)
    return row, perf_counter() - start


def _pilot14(args):
    lay, cfg, stage, arm, i = args
    seed = _seed(cfg, stage, arm, i)
    rec = Recorder(lay)

    def sampler(*args, on_sweep=None):
        if on_sweep is None:
            args = (*args[:6], cfg["initial"], args[7])
        return gibbs_block(*args, on_sweep=on_sweep)

    with patch.dict(a13.WINDOW, cfg["window"]):
        ps = pilot_set(lay, arm, seed, sampler, rec)
    r = ps.rhat()
    diag = {}
    if r.max() > 1.01:
        for batch in np.flatnonzero((r.reshape(len(a12.CELLS), -1) > 1.01).any(1)):
            indices = np.flatnonzero(lay.group == batch)
            traces = np.stack([c[:, indices] for c in rec.chains])
            ess = [
                [replay.dependence(traces[:, :, j, k])[1] for k in range(a12.K0)]
                for j in range(len(indices))
            ]
            diag[str(batch)] = dict(rec.report(int(batch)), ess=ess, counts=_pack(traces))
    return dict(
        seed=seed, set=i, rhat=float(r.max()), diagnostics=diag, stats=_pack(r, *ps.standardised())
    )


def _pack(*arrays):
    import base64
    import io

    stream = io.BytesIO()
    np.savez_compressed(stream, *arrays)
    return base64.b64encode(stream.getvalue()).decode("ascii")


class _StoredPilot:
    m = 4

    def __init__(self, row):
        import base64
        import io

        with np.load(io.BytesIO(base64.b64decode(row["stats"])), allow_pickle=False) as f:
            self.r, *self.stats = [f[k] for k in f.files]

    def rhat(self):
        return self.r

    def standardised(self):
        return self.stats


def _finish(cfg, stage, groups, c):
    test = cfg["test"]
    if "pilot" in stage:
        gates = {
            a: lc.pilot_gate([_StoredPilot(row) for row in rows], _mask())
            for a, rows in groups.items()
        }
        affected = {
            a: [row["seed"] for row in rows if float(row["rhat"]) > 1.01]
            for a, rows in groups.items()
        }
        return dict(
            gates=gates,
            affected=affected,
            passed=test or stage == "power-pilot" or all(g["pass"] for g in gates.values()),
        )
    if stage == "calibrate":
        if test:
            return dict(cutoff=0.0, passed=True)
        return a13.freeze(groups)
    if stage == "validate":
        arms = {a: a13.report(rows, c) for a, rows in groups.items()}
        return dict(arms=arms, passed=test or all(v["passed"] for v in arms.values()))
    points = [
        dict(a13.report(groups.get(a, []), c, True), pilot_pass=a in groups)
        for a in _arms(cfg, stage)
    ]
    result = dict(points=points) if test else a13.power_map(points)
    return dict(result, status="terminal")


def _files(folder):
    return sorted(folder.glob("*.json"))


def _summary_path(root, cfg, phase):
    return root / (("TEST_" if cfg["test"] else "") + phase + ".json")


def _context(root, head, stage, finished=None):
    cfg = head["settings"]
    c = 0.0
    eligible = _arms(cfg, stage)
    pins = {}
    for prior in PHASES[: PHASES.index(stage)]:
        path = _summary_path(root, cfg, prior)
        require(path.is_file(), "missing " + prior + " summary")
        pin = finished[prior]["sha256"] if finished is not None else None
        data = a13.read(path, dict(head, stage=prior, parents=pins), pin)
        require(data["passed"], prior + " failed; stop")
        require(data["inputs"] == a13.manifest(_files(root / prior)), prior + " manifest mismatch")
        pins[prior] = pin or a13.file_sha(path)
        if prior == "calibrate":
            c = data["cutoff"]
            require(np.isfinite(c) and c >= 0, "invalid cutoff")
        if prior == "power-pilot" and not cfg["test"]:
            eligible = [a for a in eligible if data["gates"][a]["pass"]]
    return dict(head, stage=stage, parents=pins), eligible, c


def _record():
    import subprocess

    path = Path(__file__).with_name("lead1216_a14_attempt.json")
    require(path.is_file(), "missing committed attempt record")
    committed = subprocess.check_output(
        ["git", "show", "HEAD:experiments/" + path.name], cwd=path.parent
    )
    require(
        committed.decode().replace("\r\n", "\n") == path.read_text(encoding="utf8"),
        "uncommitted attempt record",
    )
    return json.loads(committed)


def _valid_run_id(value):
    return isinstance(value, str) and value.isascii() and value.isdecimal()


def _run_ids(*, registered=False):
    import os

    run_id = os.getenv("GITHUB_RUN_ID")
    attempt = os.getenv("GITHUB_RUN_ATTEMPT")
    if registered:
        require(_valid_run_id(run_id), "missing or invalid GITHUB_RUN_ID")
        require(attempt == "1", "GITHUB_RUN_ATTEMPT must be explicitly 1")
    return dict(github_run_id=run_id, github_run_attempt=int(attempt) if attempt else None)


def _save_stage(path, head, **values):
    a13.save(path, head, **_run_ids(), **values)


def _authorize(record, head, root, stage, token):
    cfg = head["settings"]
    ident = record.get("attempt_id")
    require(
        type(ident) is str
        and ident.strip()
        and record.get("registration") == cfg["registration"]
        and record.get("code_sha256") == head["code_sha256"]
        and record.get("settings") == cfg,
        "attempt identity or settings mismatch",
    )
    order = ("selftest", *PHASES)
    before = order[: order.index(stage)]
    done = record["stages"]
    require(not any(x["status"] == "stopped" for x in done.values()), "attempt stopped")
    require(
        set(done) == {*before, stage}
        and done[stage]["status"] == "open"
        and all(done[p]["status"] == "passed" for p in before),
        "stage not open or missing prerequisite",
    )
    runs = done[stage]["runs"]
    seen = set()
    previous = None
    for run in runs:
        name = run.get("token")
        require(
            isinstance(name, str) and name.strip() and name not in seen, "invalid dispatch token"
        )
        if previous is not None:
            require(
                run.get("old_token") == previous
                and isinstance(run.get("reason"), str)
                and run["reason"].strip(),
                "invalid technical retry",
            )
        previous = name
        seen.add(name)
    require(token and token == previous, "unauthorized dispatch token")
    for prior in before:
        path = _summary_path(root, cfg, prior)
        require(
            path.is_file() and a13.file_sha(path) == done[prior]["sha256"],
            prior + " digest mismatch",
        )
    _run_ids(registered=True)
    return dict(head, attempt_id=ident)


def _stage(lay, out, stage, test, arm=None, job=0, token=None):
    cfg = _plan(test)
    head = _header(lay, cfg)
    root = out / ("TEST_ONLY_A14" if test else "A14")
    if test:
        head["attempt_id"] = "TEST_ONLY"
        token = "TEST_ONLY"
    else:
        _warm_lock(out / "warmup_summary.json", cfg)
        record = _record()
        head = _authorize(record, head, root, stage, token)
        runs = record["stages"][stage]["runs"]
        marker = root / "validation-stop.json"
        if marker.exists():
            require(stage == "validate" and arm is None, "validation stopped")
            a13.read(marker, dict(head, dispatch_token=token))
        # Bind each token to one dispatch across jobs sharing the run tree.
        root.mkdir(parents=True, exist_ok=True)

        def receipt_for(name):
            return root / ("dispatch_" + a13.digest([stage, name]) + ".json")

        receipt = receipt_for(token)
        binding = dict(head, stage=stage, dispatch_token=token)
        dispatch_ids = {}
        for run in runs[:-1]:
            old = run["token"]
            previous = a13.read(
                receipt_for(old), dict(binding, dispatch_token=old, github_run_attempt=1)
            )
            run_id = previous.get("github_run_id")
            require(
                _valid_run_id(run_id) and run_id not in dispatch_ids.values(),
                "invalid prior dispatch",
            )
            dispatch_ids[old] = run_id
        current = _run_ids(registered=True)
        require(current["github_run_id"] not in dispatch_ids.values(), "retry needs new dispatch")
        dispatch_ids[token] = current["github_run_id"]
        try:
            _save_stage(receipt, binding)
        except FileExistsError:
            a13.read(receipt, dict(binding, **current))

    def save(path, header, **values):
        _save_stage(path, header, dispatch_token=token, **values)

    if stage == "selftest":
        import subprocess
        import sys

        target = _summary_path(root, cfg, stage)
        require(not target.exists(), "selftests already attempted")
        root.mkdir(parents=True, exist_ok=True)
        tests = Path(__file__).resolve().parents[1] / "tests"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                *[
                    str(tests / f"test_lead1216_{x}.py")
                    for x in ("core", "a12", "a13", "a13_replay", "a14")
                ],
            ],
            check=False,
        )
        save(target, head, passed=result.returncode == 0)
        require(result.returncode == 0, "selftests failed")
        return
    if not test:
        target = root / "selftest.json"
        require(
            a13.read(target, head, record["stages"]["selftest"]["sha256"])["passed"],
            "selftest failure",
        )
        head["selftest"] = a13.file_sha(target)
    h, eligible, c = (
        _context(root, head, stage) if test else _context(root, head, stage, record["stages"])
    )
    folder = root / stage
    folder.mkdir(parents=True, exist_ok=True)
    summary = _summary_path(root, cfg, stage)
    require(not summary.exists(), "stage already closed")
    n = cfg["sizes"][stage]
    pilot = "pilot" in stage
    stride = 1 if pilot else cfg["block"]
    # Serialize only publication and snapshots on a shared tree. Separate
    # runners still require global sequencing by the dispatcher.
    lock = FileLock(root / "validation.lock") if stage == "validate" else nullcontext()

    def path(a, i):
        return folder / (("TEST_" if test else "") + f"{a}_{i:04}.json")

    def restore():
        groups = {a: {} for a in eligible}
        paths = _files(folder)
        expected = {path(a, i) for a in eligible for i in range(0, n, stride)}
        require(set(paths) <= expected, "unexpected or duplicate part")
        for p in paths:
            a, b = p.stem.removeprefix("TEST_").split("_")
            i = int(b)
            data = a13.read(p, dict(h, arm=a, start=i))
            if not test:
                dispatch = data.get("dispatch_token")
                require(
                    dispatch in dispatch_ids
                    and data.get("github_run_id") == dispatch_ids[dispatch]
                    and data.get("github_run_attempt") == 1,
                    "checkpoint dispatch receipt mismatch",
                )
            rows = data["rows"]
            if not pilot and not test:
                with patch.object(
                    a13, "seed", lambda step, arm, index: _seed(cfg, step, arm, index)
                ):
                    a13.check_rows(rows, stage, a, i)
            require(
                len(rows) == stride
                and all(
                    row["set"] == j and row["seed"] == _seed(cfg, stage, a, j)
                    for j, row in enumerate(rows, i)
                ),
                "invalid set manifest",
            )
            groups[a][i] = rows
        return groups, paths, expected

    def validation_reports(groups):
        return a13.validation_report(
            {(a, i): rows for a, blocks in groups.items() for i, rows in blocks.items()}, c
        )

    def stop_validation(a, rows):
        error = f"validation stopped {a} at {len(rows)}"
        saved = root / "validation-stop.json"
        if not saved.exists():
            snapshot, files, _ = restore()
            save(
                saved,
                h,
                arm=a,
                passed=False,
                arms=validation_reports(snapshot),
                inputs=a13.manifest(files),
            )
        raise ValueError(error + "; see " + str(saved))

    with lock:
        groups, paths, expected = restore()
        if stage == "validate":
            marker = root / "validation-stop.json"
            if marker.exists():
                require(arm is None, "validation stopped")
                stopped = a13.read(marker, h)
                require(stopped["dispatch_token"] == token, "retry after stop")
                require(stopped["inputs"] == a13.manifest(paths), "stop manifest mismatch")
            for a, blocks in groups.items():
                prefix = []
                for i, rows in sorted(blocks.items()):
                    require(
                        i == len(prefix) and not a13.impossible(prefix, c),
                        "gap or validation after stop",
                    )
                    prefix.extend(rows)
                if arm is not None and a13.impossible(prefix, c):
                    stop_validation(a, prefix)
            if arm is None and (
                marker.exists()
                or any(
                    a13.impossible([row for block in blocks.values() for row in block], c)
                    for blocks in groups.values()
                )
            ):
                reports = validation_reports(groups)
                require(
                    any(v["status"] == "failed" for v in reports.values()),
                    "stop without failed prefix",
                )
                save(summary, h, inputs=a13.manifest(paths), arms=reports, passed=False)
                raise ValueError("validation stopped; summary saved")
        if arm is None:
            require(set(paths) == expected, "missing parts")
            rows = {
                a: [row for i in sorted(blocks) for row in blocks[i]]
                for a, blocks in groups.items()
            }
            result = _finish(cfg, stage, rows, c)
            save(summary, h, inputs=a13.manifest(paths), **result)
            print(summary.name, a13.file_sha(summary))
            require(result.get("passed", True), stage + " failed; stop")
            return
    job_size = 25 if pilot else cfg["job"]
    start = job * job_size
    require(arm in eligible and 0 <= start < n, "ineligible arm or job")
    stop = min(start + job_size, n)
    todo = [i for i in range(start, stop, stride) if i not in groups[arm]]
    require(todo, "job already complete")
    prior = [row for rows in groups[arm].values() for row in rows]
    if stage == "validate":
        require(len(prior) == todo[0], "missing validation prefix")
    with ProcessPoolExecutor(4) as pool:
        for offset in range(0, len(todo), 4 if pilot else 1):
            if stage == "validate":
                require(not (root / "validation-stop.json").exists(), "validation stopped")
            batch = todo[offset : offset + (4 if pilot else 1)]
            args = [(lay, cfg, stage, arm, j) for i in batch for j in range(i, i + stride)]
            t = perf_counter()
            if pilot:
                for i, row in zip(batch, pool.map(_pilot14, args), strict=True):
                    save(path(arm, i), h, arm=arm, start=i, rows=[row], elapsed=perf_counter() - t)
            else:
                i = batch[0]
                rows, times = zip(*pool.map(_score14, args), strict=True)
                with lock:
                    if stage == "validate":
                        require(not marker.exists(), "validation stopped")
                    save(
                        path(arm, i),
                        h,
                        arm=arm,
                        start=i,
                        rows=list(rows),
                        fit_seconds=sum(times),
                        elapsed=perf_counter() - t,
                    )
                    prior.extend(rows)
                    if stage == "validate" and a13.impossible(prior, c):
                        stop_validation(arm, prior)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    dev = modes.add_parser("dev")
    dev.add_argument("seed", type=int, choices=pilot_seeds("N2"))
    gate = modes.add_parser("devgate")
    gate.add_argument("arm", choices=a12.ARM_ID)
    for mode in (dev, gate):
        mode.add_argument("layout")
        mode.add_argument("outdir", type=Path)
    warm = modes.add_parser("warmup")
    warm.add_argument("arm", choices=W_ARMS)
    warm.add_argument("layout")
    summary = modes.add_parser("warmup-summary")
    for cmd in (warm, summary):
        cmd.add_argument("outdir", type=Path)
        cmd.add_argument("--test", action="store_true", help=argparse.SUPPRESS)
    warm.add_argument("part", type=int)
    warm.add_argument("nparts", type=int)
    modes.add_parser("warmup-calibrate").add_argument("output", type=Path)
    run = modes.add_parser("stage")
    close = modes.add_parser("stage-summary")
    for command in (run, close):
        command.add_argument("phase", choices=PHASES)
        command.add_argument("layout")
        command.add_argument("outdir", type=Path)
        command.add_argument(
            "--test", action="store_true", help="TEST ONLY: smoke fixtures bypass statistical gates"
        )
    run.add_argument("arm")
    run.add_argument("job", type=int)
    selftest = modes.add_parser("stage-selftest")
    selftest.add_argument("layout")
    selftest.add_argument("outdir", type=Path)
    selftest.add_argument("--test", action="store_true", help="unregistered synthetic checks only")
    for command in (run, close, selftest):
        command.add_argument("--dispatch-token", help="latest committed token for the open stage")
    args = parser.parse_args()
    if args.mode == "warmup-calibrate":
        return _calibrate(args.output)
    if args.mode == "warmup-summary":
        return _warm_summary(args.outdir, args.test)
    lay = a12.formal(args.layout)[0]
    if args.mode == "stage-selftest":
        return _stage(lay, args.outdir, "selftest", args.test, token=args.dispatch_token)
    if args.mode == "stage":
        return _stage(
            lay, args.outdir, args.phase, args.test, args.arm, args.job, args.dispatch_token
        )
    if args.mode == "stage-summary":
        return _stage(lay, args.outdir, args.phase, args.test, token=args.dispatch_token)
    if args.mode == "warmup":
        return _warm_part(lay, args.arm, args.outdir, args.part, args.nparts, args.test)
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
