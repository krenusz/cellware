"""Diagnostic-only replay of the fixed N2 pilot."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import lead1216_a12 as a12
import lead1216_a13 as a13
import lead1216_core as lc
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

TARGET = 1.0589618111108066


class Observer(a13.LongPilot):
    def __init__(self, m, S):
        super().__init__(m, S)
        self.trace = np.empty((m, 2 * self.h, S))

    def update(self, c, t, x):
        if t > self.burn:
            self.trace[c, t - self.burn - 1] = np.round(np.asarray(x, float), 9)
        super().update(c, t, x)


def observe(args):
    # pilot_one installs LongPilot as lc.PilotSet for the duration of the call.
    with patch.object(a13, "LongPilot", Observer):
        return a13.pilot_one(args)


def identities(design):
    families = [
        ("total", [(i,) for i in range(design.K)]),
        ("scaled_pair", design.pairs),
        ("logN_scaled_pair", design.pairs),
        ("scaled_triple", design.triples),
    ]
    return [
        (family, batch, tuple(map(int, labels)))
        for batch in range(len(a12.CELLS))
        for family, indices in families
        for labels in indices
    ]


def moments(x):
    h = x.shape[1] // 2
    blocks = x.reshape(-1, h)
    delta = blocks - blocks[:, :1]
    means = blocks[:, 0] + delta.mean(1)
    variances = delta.var(1, ddof=1)
    w = variances.mean()
    b = h * (means - means[0]).var(ddof=1)
    return means, variances, w, b, ((h - 1) * w + b) / h


def direct(x):
    _, _, w, b, plus = moments(x)
    if w == 0:
        return 1.0 if b == 0 else math.inf
    return float(np.sqrt(plus / w))


def dependence(x):
    y = x[np.ptp(x, axis=1) > 0]
    y = y - y.mean(1, keepdims=True)
    denom = (y * y).sum(1)
    ac = np.full(3, np.nan)
    for i, lag in enumerate((1, 10, 100)):
        if len(y) and lag < x.shape[1]:
            ac[i] = ((y[:, :-lag] * y[:, lag:]).sum(1) / denom).mean()

    means, _, w, _, plus = moments(x)
    if plus == 0:
        return ac, math.nan
    h = x.shape[1] // 2
    centered = x.reshape(-1, h) - means[:, None]
    spectrum = np.fft.rfft(centered, n=2 * h, axis=1)
    cov = np.fft.irfft((abs(spectrum) ** 2).mean(0), n=2 * h)[:h] / h
    rho = 1 - (w - cov) / plus
    rho[0] = 1
    pairs = rho[: 2 * (h // 2)].reshape(-1, 2).sum(1)
    monotone = np.minimum.accumulate(pairs)
    return ac, x.size / max(1.0, 2 * monotone[monotone > 0].sum() - 1)


def detail(x, ac):
    means, variances, w, b, _ = moments(x)
    runs = [np.diff(np.r_[0, np.flatnonzero(np.diff(chain)) + 1, len(chain)]) for chain in x]
    z = ndtri((rankdata(x) - 0.375) / (x.size + 0.25)).reshape(x.shape)
    h = x.shape[1] // 2
    return dict(
        direct_rhat=direct(x),
        means=means.tolist(),
        variances=variances.tolist(),
        W=w,
        B=b,
        changes=[len(r) - 1 for r in runs],
        longest=[int(r.max()) for r in runs],
        ac1=ac[0],
        ac10=ac[1],
        ac100=ac[2],
        first_rhat=direct(x[:, :h]),
        second_rhat=direct(x[:, h:]),
        rank_rhat=direct(z),
    )


def worker(args):
    lay, _, seed = args
    names = identities(lc.Design(a12.K0, lay.X.shape[1]))
    ps = observe(args)
    r = ps.rhat()
    occupancy = np.empty_like(r)
    ess = np.empty_like(r)
    rows = []
    keep = set(np.argsort(-r, kind="stable")[:40])
    traces = {}
    control = None
    for i, x in enumerate(ps.trace.transpose(2, 0, 1)):
        values, counts = np.unique(x, return_counts=True)
        mode = counts.argmax()
        occupancy[i] = counts[mode] / x.size
        ac, ess[i] = dependence(x)
        if r[i] > 1.01:
            family, batch, labels = names[i]
            rows.append(
                dict(
                    seed=seed,
                    index=i,
                    family=family,
                    batch=batch,
                    labels=labels,
                    rhat=r[i],
                    mode=values[mode],
                    occupancy=occupancy[i],
                    ess=ess[i],
                    **detail(x, ac),
                )
            )
            if i in keep:
                traces[i] = x.astype(np.float32)
        elif r[i] <= 1.01 and len(values) > 1 and control is None:
            control = i
            traces[i] = x.astype(np.float32)
    del ps.trace
    return ps, occupancy, ess, rows, traces


def matches(gate, saved):
    if not abs(gate["rhat_max"] - TARGET) <= 1e-9:
        return False
    if saved is None:
        return True
    reference = saved.get("gate", saved)
    return all(
        key in reference and abs(value - reference[key]) <= 1e-9
        for key, value in gate.items()
        if not isinstance(value, bool)
    )


def write(out, seeds, items, gate, saved):
    reproduced = matches(gate, saved)
    out.mkdir(parents=True, exist_ok=True)
    rhat = np.stack([p.rhat() for p, *_ in items])
    np.savez_compressed(
        out / "rhat_all.npz",
        seeds=seeds,
        rhat=rhat,
        occupancy=np.stack([item[1] for item in items]),
        ess=np.stack([item[2] for item in items]),
    )
    rows = sorted(
        (row for item in items for row in item[3]),
        key=lambda row: (-row["rhat"], row["seed"], row["index"]),
    )
    fields = (
        "seed index family batch labels rhat mode occupancy ess direct_rhat means variances "
        "W B changes longest ac1 ac10 ac100 first_rhat second_rhat rank_rhat"
    )
    with (out / "exceed.tsv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields.split(), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    by_seed = dict(zip(seeds, items, strict=True))
    worst = [(row["seed"], row["index"]) for row in rows[:40]]
    controls = [
        (seed, i)
        for k, seed in enumerate(seeds)
        for i in items[k][4]
        if rhat[k, i] <= 1.01 and items[k][1][i] < 1
    ][:10]
    selected = worst + controls
    np.savez_compressed(
        out / "traces.npz",
        seed=np.array([s for s, _ in selected], dtype=int),
        index=np.array([i for _, i in selected], dtype=int),
        control=np.arange(len(selected)) >= len(worst),
        traces=np.asarray([by_seed[s][4][i] for s, i in selected], dtype=np.float32).reshape(
            len(selected), 4, 2 * ((a13.WINDOW["sweeps"] - a13.WINDOW["burn"]) // 2)
        ),
    )
    summary = dict(
        diagnostic_only=True,
        reproduced=reproduced,
        target=TARGET,
        gate_numbers={k: v for k, v in gate.items() if not isinstance(v, bool)},
        saved_checked=saved is not None,
        counts={str(t): int((rhat > t).sum()) for t in (1.01, 1.02, 1.05)},
        sets_affected=int((rhat > 1.01).any(1).sum()),
        by_family=Counter(row["family"] for row in rows),
        top20=[{k: row[k] for k in fields.split()[:6]} for row in rows[:20]],
        ess_estimator="Split blocks, FFT autocovariance divided by h, Geyer initial positive "
        "monotone pairs, capped at total draws. Constant statistics have undefined ESS.",
        flips="Individual flips cannot be inferred from aggregate statistics.",
        controls="Lowest eligible index in each of the first ten eligible sets.",
        indexing="Zero-based batch and labels. Consecutive halves within each chain.",
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return int(not reproduced)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout")
    parser.add_argument("out", type=Path)
    parser.add_argument("saved", nargs="?", type=Path)
    args = parser.parse_args()
    lay = a12.Layout(args.layout)
    a13.require(lay.sha == a12.LAYOUT_SHA256 and a12.LAM == 1, "layout or penalty mismatch")
    saved = json.loads(args.saved.read_text(encoding="utf-8")) if args.saved else None
    seeds = [a13.seed("pilot-n2", "N2", i) for i in range(50)]
    items = a12.pmap(worker, [(lay, "N2", seed) for seed in seeds])
    mask = lc.label_total_mask(lc.Design(a12.K0, lay.X.shape[1]), len(a12.CELLS))
    gate = lc.pilot_gate([item[0] for item in items], mask)
    return write(args.out, seeds, items, gate, saved)


if __name__ == "__main__":
    raise SystemExit(main())
