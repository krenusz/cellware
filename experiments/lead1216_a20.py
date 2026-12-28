"""LEAD-1216 A20. Best achievable three-way discrimination in the A19 synthetic worlds."""

import json
from functools import cache

import lead1216_a19 as a19
import numpy as np
import power as rules
from scipy.optimize import brentq
from scipy.special import gammaln, softmax
from scipy.stats import chi2, ncx2

R, J, W = 0.18, 2.65, a19.AMPLITUDE
K = 11
PAIRS = np.triu_indices(K)
CLONES = (500, 1000, 1500, 2000, 2859, 4000, 6402)
SETS, INFO_SETS, ALPHA, DF = 1000, 200, 0.05, 220
OUT = a19.ROOT / "a20/bound.json"


def theta():
    return (1 - R) * a19.FREQ / a19.FREQ.sum() + R * np.eye(K)


def pair_stat(y, n):
    """Sufficient statistics of the symmetric pair table, one row per clone."""
    a, b = PAIRS
    return np.where(a == b, y[:, a] * (y[:, a] - 1) / 2, y[:, a] * y[:, b]) / (n - 1)[:, None]


def triple_stat(y, n):
    s, m = y @ a19.DIRECTION, y @ np.abs(a19.DIRECTION)
    return (s**3 - 3 * s * m + 2 * s) / 6 / ((n - 1) * (n - 2))


@cache
def moments(n):
    """Exact class-conditional means of counts, pair and triple statistics at w=0."""
    m = np.arange(n + 1)
    logw = m * np.log(theta())[:, :, None] + J * m * (m - 1) / 2 / (n - 1) - gammaln(m + 1)
    f = np.exp(logw)
    count, pair = np.zeros((K, K)), np.zeros((K, len(PAIRS[0])))

    def conv(parts):
        out = np.eye(1, n + 1)[0]
        for p in parts:
            out = np.convolve(out, p)[: n + 1]
        return out

    for c in range(K):
        total = conv(f[c])[n]
        for col, (a, b) in enumerate(zip(*PAIRS, strict=True)):
            rest = conv([f[c, k] for k in range(K) if k not in (a, b)])[::-1]
            if a == b:
                count[c, a] = (f[c, a] * m) @ rest / total
                pair[c, col] = (f[c, a] * m * (m - 1) / 2) @ rest / total / (n - 1)
            else:
                pair[c, col] = (
                    np.convolve(f[c, a] * m, f[c, b] * m)[: n + 1] @ rest / total / (n - 1)
                )
    _, cdf, totals, _ = a19.partition(n, R, J, 0)
    prob = np.diff(cdf, axis=1, prepend=0)
    s, k = totals[:, 0] - totals[:, 1], totals[:, 0] + totals[:, 1]
    triple = prob @ ((s**3 - 3 * s * k + 2 * s) / 6 / ((n - 1) * (n - 2)))
    return count, pair, triple


class World:
    """Fixed clone sizes and covariates of the A19 layout."""

    def __init__(self, d):
        self.d, self.n = d, np.asarray(d.N)
        self.x = np.column_stack((np.ones(len(d.N)), d.X, np.log(d.N)))
        # Same columns as the A19 fit, without exact duplicates.
        _, keep = np.unique(self.x, axis=1, return_index=True)
        self.x = self.x[:, np.sort(keep)]
        self.log_prior = np.log(softmax(a19.a18.matrices(d)[0] @ a19.truth(d, R)[0], axis=1))
        sizes, ix = np.unique(self.n, return_inverse=True)
        z = [np.array([a19.partition(int(n), R, J, w)[0] for n in sizes])[ix] for w in (0, W)]
        prior = np.exp(self.log_prior)
        z0, z1 = [(prior * v).sum(axis=1) for v in z]
        self.shift = np.log(z1 / z0)
        self.prob = prior * z[0] / z0[:, None]
        parts = [moments(int(n)) for n in sizes]
        self.count, self.pair, self.triple = [np.array(v)[ix] for v in zip(*parts, strict=True)]

    def ratio(self, y):
        """Exact log-likelihood ratio of W1 against W0a, one value per clone."""
        return W * triple_stat(y, self.n) - self.shift

    def scores(self, y):
        """Per-clone nuisance scores and amplitude score at W0a."""
        resp = softmax(self.log_prior + y @ np.log(theta()).T, axis=1)
        cls = (resp - self.prob)[:, 1:]
        emission = resp[:, :, None] * y[:, None, :] - self.prob[:, :, None] * self.count
        pair = pair_stat(y, self.n) - np.einsum("ic,icp->ip", self.prob, self.pair)
        rows = len(y)
        nuisance = np.column_stack(
            (
                (cls[:, :, None] * self.x[:, None, :]).reshape(rows, -1),
                emission.reshape(rows, -1),
                pair,
            )
        )
        return nuisance, triple_stat(y, self.n) - (self.prob * self.triple).sum(axis=1)


def table(d, w, random):
    lab = a19.draw(d, R, J, w, random)
    return np.bincount(d.cc * K + lab, minlength=len(d.N) * K).reshape(-1, K)


def project(info, cross):
    scale = np.sqrt(np.maximum(np.diag(info), 1e-300))
    coef = np.linalg.lstsq(info / np.outer(scale, scale), cross / scale, rcond=1e-9)[0]
    return coef / scale


def power(shift):
    return rules.z_power(shift, 1.0, ALPHA, True)


def omnibus(shift, df=DF):
    return float(ncx2.sf(chi2.isf(ALPHA, df), df, shift**2))


def main():
    d = a19.synthetic(a19.load_layout(a19.LAYOUT))
    world, size = World(d), len(d.N)
    info = cross = own = 0
    for i in range(INFO_SETS):
        s, t = world.scores(table(d, 0, a19.rng(20, 0, i)))
        info, cross, own = info + s.T @ s, cross + s.T @ t, own + t @ t
    coef = project(info, cross)
    per_clone = own / INFO_SETS / size
    efficient = (own - cross @ coef) / INFO_SETS / size
    llr, score = np.zeros((2, SETS)), np.zeros((2, SETS))
    for k, w in enumerate((0, W)):
        for i in range(SETS):
            y = table(d, w, a19.rng(20, 1 + k, i))
            s, t = world.scores(y)
            llr[k, i], score[k, i] = world.ratio(y).sum(), (t - s @ coef).sum()
    unit = {"P1": (llr[1].mean() - llr[0].mean()) / llr[0].std(ddof=1) / size**0.5}
    unit["P2"] = W * efficient**0.5
    cut = rules.z_crit(ALPHA, True) * (efficient * size) ** 0.5
    out = {
        "clones_layout": size,
        "information_per_clone": {"known": per_clone, "after_nuisance": efficient},
        "power": {
            str(n): {
                "P1": power(unit["P1"] * n**0.5),
                "P2": power(unit["P2"] * n**0.5),
                "P3": omnibus(unit["P2"] * n**0.5),
            }
            for n in CLONES
        },
        "clones_for_80": {
            k: float((brentq(lambda z: power(z) - 0.8, 0, 10) / v) ** 2) for k, v in unit.items()
        },
        "simulated": {
            "P1": float((llr[1] > np.quantile(llr[0], 1 - ALPHA)).mean()),
            "P2_false_calls": float((score[0] > cut).mean()),
            "P2": float((score[1] > cut).mean()),
            "P2_own_cutoff": float((score[1] > np.quantile(score[0], 1 - ALPHA)).mean()),
            "mean_ratio_check": float(np.exp(llr[0]).mean()),
        },
    }
    a19.save(OUT, out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
