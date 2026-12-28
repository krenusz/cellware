"""A21 synthetic stage 1. Exact diagonal-pair mixture and cubic score search."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import combinations_with_replacement
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import comb, gammaln, log_softmax, logsumexp, softmax

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lead1216_a19 as a19  # noqa: E402
import lead1216_a20 as a20  # noqa: E402

K, PAIRS = a20.K, a20.PAIRS
WORLDS = {"W0a": 0.0, "W1": a19.AMPLITUDE}
OUT = a19.ROOT / "a21"
TERMS = [t for r in range(4) for t in combinations_with_replacement(range(K), r)]
TRI = np.array(TERMS[-286:]).T
DIAG = PAIRS[0] == PAIRS[1]


def matrix(f):
    """Lower triangular convolution, as a view on zero-padded coefficients."""
    length = f.shape[-1]
    return np.lib.stride_tricks.sliding_window_view(
        np.concatenate((np.zeros_like(f[..., 1:]), f), axis=-1), length, axis=-1
    )[..., ::-1]


@cache
def grid(sizes):
    n = np.array(sizes)[:, None, None]
    m = np.arange(max(sizes) + 1)
    return m, np.where(m <= n, m * np.log(n) - gammaln(m + 1), -np.inf), m * (m - 1) / 2 / (n - 1)


def parts(sizes, lp, j):
    """Scale by n^m and remove per-factor maxima. Rows batch sizes and classes."""
    m, base, pair = grid(sizes)
    logs = base[:, None] + lp[None, :, :, None] * m + pair[:, None] * j[:, None]
    shift = logs.max(axis=-1)
    f = np.exp(logs - shift[..., None]).transpose(2, 0, 1, 3).reshape(K, -1, len(m))
    pre = [np.broadcast_to((m == 0).astype(float), f.shape[1:])]
    for factor in f:
        pre.append((matrix(factor) @ pre[-1][..., None])[..., 0])
    n = np.repeat(sizes, len(lp))
    z = pre[-1][np.arange(len(n)), n]
    logz = (np.log(z) - n * np.log(n)).reshape(len(sizes), -1) + shift.sum(axis=-1)
    return logz, f, pre, n, z


def moments(sizes, lp, j):
    logz, f, pre, n, z = parts(sizes, lp, j)
    m, _, pair = grid(sizes)
    back = (m == n[:, None]).astype(float)
    marginal = np.empty_like(f)
    for k in reversed(range(K)):
        # Reverse suffix coefficients times the prefix leave label k out.
        marginal[k] = f[k] * (back[:, None, :] @ matrix(pre[k]))[:, 0, :]
        back = (back[:, None, :] @ matrix(f[k]))[:, 0, :]
    marginal = marginal.transpose(1, 0, 2).reshape(*logz.shape, K, -1) / z.reshape(
        *logz.shape, 1, 1
    )
    return logz, marginal @ m, (marginal * pair[:, None]).sum(axis=-1)


def optimize(fun, starts, args=(), **options):
    best = None
    for v in starts:
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                opt = minimize(fun, v, args=args, jac=True, method="L-BFGS-B", options=options)
        except FloatingPointError:
            continue
        if opt.success and np.isfinite(np.r_[opt.fun, opt.x, opt.jac]).all():
            if best is None or opt.fun < best.fun:
                best = opt
    if best is None:
        raise RuntimeError("no converged start")
    return best


class Fit:
    def __init__(self, x, y):
        rows, self.w = np.unique(np.column_stack((x, y)), axis=0, return_counts=True)
        self.x, self.y = rows[:, :-K], rows[:, -K:]
        n = self.y.sum(axis=1).astype(int)
        sizes, self.ix = np.unique(n, return_inverse=True)
        self.sizes = tuple(sizes)
        self.pair = self.w @ a20.pair_stat(self.y, n)[:, DIAG]
        self.scale = np.sqrt(self.w @ self.y + 1)
        self.const = self.w @ gammaln(self.y + 1).sum(axis=1)
        self.whiten = np.linalg.inv(
            np.linalg.cholesky(self.x.T @ (self.w[:, None] * self.x) + np.eye(x.shape[1]))
        ).T

    def unpack(self, v, c):
        b = v[: -(c + 1) * K].reshape(-1, c)
        lp = log_softmax(v[-(c + 1) * K : -K].reshape(c, K) * np.sqrt(c) / self.scale, axis=1)
        return self.whiten @ b * np.sqrt(c), lp, 2 * v[-K:] / self.scale

    def loss(self, v, c, raw=False):
        b, lp, j = self.unpack(v, c)
        z, mu, pair = moments(self.sizes, lp, j)
        prior = self.x @ b
        obs = prior + self.y @ lp.T
        norm = prior + z[self.ix]
        a, h = logsumexp(obs, axis=1), logsumexp(norm, axis=1)
        ll = self.w @ (a - h) + self.pair @ j - self.const
        if raw:
            return ll
        resp = self.w[:, None] * np.exp(obs - a[:, None])
        prob = self.w[:, None] * np.exp(norm - h[:, None])
        mass = np.zeros_like(z)
        np.add.at(mass, self.ix, prob)
        gb = self.x.T @ (resp - prob)
        gb[1:] -= b[1:]
        gl = resp.T @ self.y - np.einsum("sc,sck->ck", mass, mu) + 0.5
        gl -= np.exp(lp) * gl.sum(axis=1, keepdims=True)
        gj = self.pair - np.einsum("sc,sck->k", mass, pair) - j
        val = ll + 0.5 * (lp.sum() - (b[1:] ** 2).sum() - j @ j)
        return -val, -np.r_[
            (self.whiten.T @ gb * np.sqrt(c)).ravel(),
            (gl * np.sqrt(c) / self.scale).ravel(),
            2 * gj / self.scale,
        ]

    def starts(self, seed, c):
        for i in range(3):
            logits = a19.rng(21, *seed, c, i).normal(size=(c, K)) * self.scale / np.sqrt(c)
            yield np.r_[np.zeros(self.x.shape[1] * c), logits.ravel(), np.zeros(K)]

    def select(self, seed):
        models = []
        rank = np.linalg.matrix_rank(self.x)
        for c in (4, 8, 11, 14):
            best = optimize(
                self.loss, self.starts(seed, c), (c,), maxiter=3000, ftol=1e-9, maxcor=20
            )
            aic = 2 * ((c - 1) * rank + c * (K - 1) + K - self.loss(best.x, c, True))
            models.append((aic, self.unpack(best.x, c)))
        return min(models, key=lambda m: m[0])[1]


@cache
def indices(k, d):
    pos = {t: i for i, t in enumerate(TERMS)}
    t = [t for t in TERMS if (not t or t[-1] <= k) and t.count(k) == d]
    return [pos[a] for a in t], [pos[a[: len(a) - d]] for a in t]


def exact(n, lp, j):
    """Carry products of binomial counts up to degree three through the convolution."""
    z, f, _, _, total = parts((n,), lp, j)
    m = np.arange(n + 1)
    h = np.zeros((len(lp), n + 1, len(TERMS)))
    h[:, 0, 0] = 1
    for k, factor in enumerate(f):
        new = np.zeros_like(h)
        for d in range(4):
            dst, src = indices(k, d)
            new[:, :, dst] = matrix(factor * comb(m, d)) @ h[:, :, src]
        h = new
    return z[0], h[:, n, 1:] / total[:, None]


def sample(x, n, model, rng):
    b, lp, j = model
    y = np.zeros((len(n), K), int)
    for size in np.unique(n):
        ids = np.flatnonzero(n == size)
        z, f, pre, _, _ = parts((size,), lp, j)

        def choose(p):
            cdf = p.cumsum(axis=1)
            return (cdf <= rng.random((len(p), 1)) * cdf[:, -1:]).sum(axis=1)

        c = choose(softmax(x[ids] @ b + z, axis=1))
        left = n[ids].copy()
        for k in reversed(range(K)):
            rest = left[:, None] - np.arange(size + 1)
            y[ids, k] = choose(f[k, c] * pre[k][c[:, None], rest] * (rest >= 0))
            left -= y[ids, k]
    return y


def triples(y):
    a, b, c = TRI
    return (
        y[:, a]
        * (y[:, b] - (a == b))
        * (y[:, c] - (a == c).astype(int) - (b == c))
        / ((1 + (a == b)) * (1 + (a == c) + (b == c)))
    )


def scores(x, y, model):
    b, lp, j = model
    n = y.sum(axis=1).astype(int)
    sizes, ix = np.unique(n, return_inverse=True)
    z, expected = map(np.stack, zip(*(exact(s, lp, j) for s in sizes), strict=True))
    resp = softmax(x @ b + y @ lp.T, axis=1)
    prob = softmax(x @ b + z[ix], axis=1)
    cls = (resp - prob)[:, 1:, None] * x[:, None, :]
    em = resp[:, :, None] * y[:, None, :] - prob[:, :, None] * expected[ix, :, :K]
    em -= np.exp(lp) * em.sum(axis=2, keepdims=True)
    means = np.einsum("ic,ict->it", prob, expected[ix, :, K:])
    pair = a20.pair_stat(y, n) - means[:, :66] / (n - 1)[:, None]
    t = (triples(y) - means[:, 66:]) / ((n - 1) * (n - 2))[:, None]
    return np.column_stack((cls.reshape(len(y), -1), em.reshape(len(y), -1), pair)), t


def cubic(v, mean, info):
    a, b, c = TRI
    u = v[a] * v[b] * v[c]
    w = info @ u
    sd = np.sqrt(max(u @ w, 1e-300))
    value = mean @ u / sd
    weights = (mean - value * w / sd) / sd
    grad = sum(
        np.bincount(i, weights * v[j] * v[k], minlength=K)
        for i, j, k in ((a, b, c), (b, c, a), (c, a, b))
    )
    return -value, -grad


def search(residual, active):
    mean, info = residual.sum(axis=0), residual.T @ residual

    def fun(v):
        val, grad = cubic(v * active, mean, info)
        return val, grad * active

    best = optimize(fun, (a19.rng(21, 99, i).normal(size=K) * active for i in range(20)))
    return float(-best.fun), best.x / np.linalg.norm(best.x)


def procedure(x, y, seed):
    model = Fit(x, y).select(seed)
    s, t = scores(x, y, model)
    info = s.T @ s
    scale = np.sqrt(np.maximum(np.diag(info), 1e-300))
    # A20.project scales the final axis. Use a diagonal RHS to recover the full inverse.
    inv = a20.project(info, np.diag(scale)) / scale[:, None]
    stat, _ = search(t - s @ (inv @ (s.T @ t)), y.sum(axis=0) >= 0.01 * y.sum())
    return stat, model


def layout():
    d = a19.synthetic(a19.load_layout(a19.LAYOUT))
    return d, a19.a18.matrices(d)[0]


def profile():
    d, x = layout()
    y = a20.table(d, 0.0, a19.rng(21, 98))
    start = perf_counter()
    procedure(x, y, (98, 0, 0))
    print("seconds", perf_counter() - start, flush=True)


ERRORS = (RuntimeError, FloatingPointError, np.linalg.LinAlgError)


def bootstrap(job):
    x, n, model, seed = job
    try:
        y = sample(x, n, model, a19.rng(21, *seed, 0))
        t, fit = procedure(x, y, seed)
        return t, len(fit[1])
    except ERRORS:
        return None, None


def decision(world, t, null):
    if t is None or None in null:
        return None, world == "W0a"
    if len(null) != 39 or not np.isfinite([t, *null]).all():
        raise ValueError("invalid bootstrap")
    p = (1 + sum(v >= t for v in null)) / 40
    return p, p <= 0.05


def run(world, i, workers):
    path = OUT / f"{world}_{i}.json"
    if path.exists():
        return
    start = perf_counter()
    d, x = layout()
    seed = (list(WORLDS).index(world), i)
    y = a20.table(d, WORLDS[world], a19.rng(21, *seed, 0, 0))
    try:
        t, model = procedure(x, y, (*seed, 0))
    except ERRORS:
        t = c = None
        draws = []
    else:
        c = len(model[1])
        with ProcessPoolExecutor(workers) as pool:
            draws = list(pool.map(bootstrap, [(x, d.N, model, (*seed, j)) for j in range(1, 40)]))
    null = [v for v, _ in draws]
    p, call = decision(world, t, null)
    failures = [j for j, v in enumerate([t, *null]) if v is None]
    result = dict(world=world, index=i, T=t, null_T=null, p=p, call=call, C=c)
    result.update(null_C=[k for _, k in draws], failures=failures, seconds=perf_counter() - start)
    a19.save(path, result)


def collect():
    counts, failed = {}, {}
    for w in WORLDS:
        counts[w] = failed[w] = 0
        for i in range(20):
            row = a19.read(OUT / f"{w}_{i}.json")
            t, vals = row["T"], row["null_T"]
            failures = [j for j, v in enumerate([t, *vals]) if v is None]
            p, call = decision(w, t, vals)
            check = dict(world=w, index=i, p=p, call=call, failures=failures)
            if any(row[k] != v for k, v in check.items()) or len(vals) != (0 if t is None else 39):
                raise ValueError("inconsistent set")
            counts[w] += int(call)
            failed[w] += int(bool(failures))
    passed = counts["W0a"] < 4 and counts["W1"] > 10
    a19.save(OUT / "summary.json", dict(counts=counts, failed_sets=failed, passed=passed))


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
        collect()
    else:
        profile()
