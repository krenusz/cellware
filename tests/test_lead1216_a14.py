"""Synthetic checks of the development kernels."""

import json
import sys
from itertools import permutations, product
from math import comb, factorial, prod
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from scipy.special import logsumexp, softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import lead1216_a14 as m  # noqa: E402

D = m.lc.Design(3, 1)
TH = np.random.default_rng(78).normal(0, 2.4, (2, D.n_params))
BG = np.stack([D.B(t) for t in TH])


def energy(c, t, cov=0.4):
    n = sum(c)
    h = t[: D.J0].reshape(3, -1) @ [1, cov, np.log(n)]

    def features(terms):
        return np.array([prod(comb(x, term.count(i)) for i, x in enumerate(c)) for term in terms])

    j = t[D.J0 : D.Jp0] + np.log(n) * t[D.Jp0 : D.W0]
    return (
        c @ h
        + features(D.pairs) @ j / (n - 1)
        + features(D.triples) @ t[D.W0 :] / ((n - 1) * (n - 2))
    )


def target(n, g):
    states = np.array([c for c in product(range(n + 1), repeat=3) if sum(c) == n])
    mult = np.array([factorial(n) / prod(map(factorial, c)) for c in states])
    pi = softmax([energy(c, TH[g]) for c in states] + np.log(mult))
    return states, pi, mult


@pytest.mark.parametrize("n", range(3, 7))
@pytest.mark.parametrize("g", [0, 1])
def test_exact(n, g):
    states, pi, mult = target(n, g)
    size = len(pi)
    kernel = m.Pairs(D, BG, np.full(size, g), np.full(size, n), np.full((size, 1), 0.4))
    matrices = []
    for a, b in kernel.order:
        w = kernel.weights(states.astype(float), a, b)
        fixed = states[:, 3 - a - b]
        P = (fixed[:, None] == fixed) * w[:, states[:, a]] / w.sum(1, keepdims=True)
        flux = pi[:, None] * P
        np.testing.assert_allclose(flux, flux.T, atol=1e-10, rtol=0)
        np.testing.assert_allclose(pi @ P, pi, atol=1e-10, rtol=0)
        matrices.append(P)

    # Systematic scan acts on sequences. Propagate mass along one axis at
    # a time, then marginalize to counts before composing the block kernels.
    seq = np.array(list(product(range(3), repeat=n)))
    index = {tuple(c): i for i, c in enumerate(states)}
    ids = np.array([index[tuple(np.bincount(row, minlength=3))] for row in seq])
    mass = (pi / mult)[ids].reshape((3,) * n)
    for j in range(n):
        rest = np.delete(seq, j, axis=1)
        c = np.array([np.bincount(row, minlength=3) for row in rest])
        f = c / (n - 1)
        x, y = c[:, D.pl], c[:, D.pj]
        q = np.where(D.pl == D.pj, x * (x - 1) / 2, x * y) / ((n - 1) * (n - 2))
        z = np.column_stack((np.tile([1, 0.4, np.log(n)], (len(seq), 1)), f, f * np.log(n), q))
        p = softmax(z @ BG[g].T, axis=1)
        mass = mass.sum(axis=j, keepdims=True) * p[np.arange(len(seq)), seq[:, j]].reshape(
            mass.shape
        )
    after = np.bincount(ids, weights=mass.ravel())
    for p, q, r in permutations(matrices):
        np.testing.assert_allclose(after @ p @ q @ r, pi, rtol=0, atol=1e-10)


def run(n, groups, sweeps, seed=113, sampler=m.gibbs_block, B=BG, **kw):
    init = np.where(np.arange(n.max()) < n[:, None], 0, -1)
    return sampler(
        D, B, groups, n, np.full((len(n), 1), 0.4), np.random.default_rng(seed), sweeps, init, **kw
    )


def test_empirical():
    n = np.full(600, 4)
    group = np.arange(len(n)) % 2
    draws = []

    def record(t, c):
        if t > 100:
            draws.append(c.copy())

    run(n, group, 500, on_sweep=record)
    for g in range(2):
        states, pi, _ = target(4, g)
        x = np.array(draws)[:, group == g].reshape(-1, 3)
        freq = np.array([(x == s).all(1).mean() for s in states])
        # Absolute Monte Carlo allowance of 1.5 percentage points per state.
        np.testing.assert_allclose(freq, pi, atol=0.015, rtol=0)


@pytest.mark.parametrize("col", [D.cf, D.cfl, D.cq + 1])
def test_incompatible(col):
    B = BG.copy()
    B[1, 1, col] += 1
    with pytest.raises(ValueError, match="asymmetric"):
        run(np.array([4]), [1], 1, B=B)


def test_state():
    n = np.arange(3, 10)
    g = n % 2
    times = []

    def check(t, c):
        times.append(t)
        np.testing.assert_array_equal(c.sum(1), n)

    L, C = run(n, g, 19, on_sweep=check)
    assert times == list(range(1, 20))
    for row, k, c in zip(L, n, C, strict=True):
        assert np.all(row[k:] == -1)
        np.testing.assert_array_equal(np.bincount(row[:k], minlength=3), c)
    for x, y in zip(run(n, g, 19, blocks=0), run(n, g, 19, sampler=m.lc.gibbs), strict=True):
        np.testing.assert_array_equal(x, y)


def test_crossing():
    t = np.zeros(D.n_params)
    t[2 * D.nh] = -40
    for i in (0, 1):
        t[D.J0 + D.pairs.index((i, i))] = 22
    for sampler in (m.lc.gibbs, m.gibbs_block):
        trace = []
        run(
            np.array([12]),
            np.array([0]),
            150,
            sampler=sampler,
            B=D.B(t)[None],
            on_sweep=lambda _, c, trace=trace: trace.append(c[0, 1]),
        )
        if sampler is m.lc.gibbs:
            assert max(trace) == 0
        else:
            assert max(trace) == 12 and min(trace) == 0


def conditional(c, t, cov):
    s = int(c[0] + c[1])
    logp = np.array(
        [
            energy(np.array([i, s - i, int(c[2])]), t, cov) + np.log(float(comb(s, i)))
            for i in range(s + 1)
        ]
    )
    return np.exp(logp - logsumexp(logp))


@pytest.mark.parametrize("triples", [False, True])
def test_mixed_conditional(triples):
    theta = np.tile(TH[0] * 0.15, (2, 1))
    theta[1, :: D.nh][:3] += [0.5, -0.7, 0.1]
    if not triples:
        theta[:, D.W0 :] = 0
    bg = np.stack([D.B(t) for t in theta])
    copies = 20000
    c = np.repeat(np.array([[1.0, 2, 1], [0, 3, 1], [2, 1, 1], [2, 2, 1]]), copies, axis=0)
    group = np.repeat([0, 1, 0, 1], copies)
    x = np.repeat([-1.0, -1.0, 0.8, 0.8], copies)
    kernel = m.Pairs(D, bg, group, c.sum(1).astype(int), x[:, None])
    kernel.order = [(0, 1)]
    w = kernel.weights(c, 0, 1)
    kernel.update(c, np.random.default_rng(712))
    for i in range(0, len(c), copies):
        p = conditional(c[i], theta[group[i]], x[i])
        np.testing.assert_allclose(
            w[i] / w[i].sum(), np.pad(p, (0, w.shape[1] - len(p))), atol=1e-12, rtol=0
        )
        freq = np.bincount(c[i : i + copies, 0].astype(int), minlength=len(p)) / copies
        # 1.8 percentage points per state, over five worst-case standard errors.
        np.testing.assert_allclose(freq, p, atol=0.018, rtol=0)


@pytest.mark.parametrize("u", [0.0, np.nextafter(1.0, 0.0)])
def test_extreme(u):
    theta = TH[0] * 0.1
    # Strong concave interaction keeps several central states populated.
    theta[D.J0 + D.pairs.index((0, 1))] = 100.0
    c = np.array([[73.0, 0, 0], [1.0, 20, 52], [0.0, 0, 73]])
    kernel = m.Pairs(D, D.B(theta)[None], np.zeros(3, int), np.full(3, 73), np.zeros((3, 1)))
    kernel.order = [(0, 1)]
    w = kernel.weights(c, 0, 1)
    assert np.isfinite(w).all() and w[0, 0] == 0 and w[0, -1] == 0
    s = c[:, :2].sum(1)
    for row, weights in zip(c, w, strict=True):
        p = conditional(row, theta, 0.0)
        np.testing.assert_allclose(
            weights / weights.sum(), np.pad(p, (0, len(weights) - len(p))), atol=1e-11, rtol=0
        )
    rng = SimpleNamespace(permutation=lambda n: range(n), random=lambda n: np.full(n, u))
    kernel.update(c, rng)
    assert np.all(c[:, 0] <= s)
    assert np.all(w[np.arange(3), c[:, 0].astype(int)] > 0)
    np.testing.assert_array_equal(c[:, :2].sum(1), s)


def test_uniform_assignment_and_repeatability():
    n = np.full(36000, 3)

    def sample():
        return run(n, np.zeros(len(n), int), 1, B=np.zeros_like(BG))

    labels, counts = sample()
    for actual, repeat in zip((labels, counts), sample(), strict=True):
        np.testing.assert_array_equal(actual, repeat)
    rows = labels[(counts == 1).all(1)]
    assert len(rows) > 7000
    freq = [(rows == seq).all(1).mean() for seq in permutations(range(3))]
    np.testing.assert_allclose(freq, 1 / 6, atol=0.025, rtol=0)


@pytest.mark.parametrize("arm", ["N2", "P1"])
def test_devgate(monkeypatch, arm):
    lay = SimpleNamespace(X=np.zeros((1, 1)))
    expected = [
        m.a13.seed("pilot-n2", "N2", i)
        if arm == "N2"
        else m.a12.SEED_PILOT + 10000 * m.a12.ARM_ID[arm] + i
        for i in range(50)
    ]
    seen = []

    def fake(layout, a, seed):
        assert layout is lay and a == arm and m.lc.gibbs is m.gibbs_block
        seen.append(seed)
        return SimpleNamespace(
            m=4,
            sweeps=125,
            rhat=lambda: np.array([1.01, 1.02, 1.03]) if seed == expected[2] else np.ones(3),
        )

    def gate(sets, mask):
        assert len(sets) == 50 and mask.any()
        return {
            "pass": False,
            "check1_pass": False,
            "check2_pass": True,
            "rhat_max": 1.03,
            "T_cut": 0.1,
        }

    monkeypatch.setattr(m.a12, "formal", lambda path: (lay,))
    monkeypatch.setattr(m.a12, "pmap", lambda fn, args: list(map(fn, args)))
    monkeypatch.setattr(m.a12, "pilot_set", fake)
    monkeypatch.setattr(m.lc, "pilot_gate", gate)
    monkeypatch.setattr(m, "perf_counter", iter(range(100)).__next__)
    out = MagicMock()
    monkeypatch.setattr(m, "Path", lambda path: out)
    monkeypatch.setattr(sys, "argv", ["script", "devgate", arm, "fake", "out"])
    m.main()
    out.__truediv__.assert_called_once_with(f"devgate_{arm}.json")
    report = json.loads(out.__truediv__.return_value.write_text.call_args.args[0])
    assert seen == expected
    assert report == dict(
        scope="development only",
        arm=arm,
        seeds=expected,
        dev_check1=False,
        dev_check2=True,
        rhat_max=1.03,
        T_cut=0.1,
        above_1_01=2,
        seeds_affected=[expected[2]],
        seconds_per_1000_sweeps=1.0,
    )
    with pytest.raises(ValueError, match="unused"):
        m._gate_one((lay, arm, expected[-1] + 1))
