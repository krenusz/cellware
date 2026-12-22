"""LEAD-1216 estimator core: synthetic checks only (no data)."""

import itertools
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))

import lead1216_core as lc  # noqa: E402


def _theta(D, rng, w_scale):
    th = rng.normal(0, 0.5, D.n_params)
    th[D.w_slice] = rng.normal(0, w_scale, D.n_params - D.W0)
    return th


def _simulate(D, th, N, X, rng, sweeps=60):
    init = lc.init_labels(N, D.K, rng, "uniform")
    L, _ = lc.gibbs(D, D.B(th)[None], np.zeros(len(N), int), N, X, rng, sweeps, init)
    cc = np.repeat(np.arange(len(N)), N)
    lab = np.concatenate([L[i, : N[i]] for i in range(len(N))])
    return lc.Clones(cc, lab, X, D.K)


def test_conditional_matches_joint():
    rng = np.random.default_rng(1)
    D = lc.Design(4, 2)
    th = _theta(D, rng, 1.0)
    for _ in range(30):
        N = int(rng.integers(3, 9))
        x = rng.normal(size=2)
        cm = np.bincount(rng.integers(0, 4, N - 1), minlength=4).astype(float)
        Z = D.features(cm[None], np.array([N]), x[None])
        lg = (Z @ D.B(th).T)[0]
        E = np.array([D.energy(th, cm + np.eye(4)[k], x) for k in range(4)])
        assert np.allclose(lg - lg[0], E - E[0], atol=1e-10)


def test_gibbs_matches_exact():
    rng = np.random.default_rng(2)
    K, N = 3, 4
    D = lc.Design(K, 1)
    th = _theta(D, rng, 2.0)
    x = np.array([0.3])
    exact = {}
    for seq in itertools.product(range(K), repeat=N):
        n = np.bincount(seq, minlength=K)
        exact[tuple(n)] = exact.get(tuple(n), 0.0) + math.exp(D.energy(th, n.astype(float), x))
    Zs = sum(exact.values())
    R = 20000
    Nv = np.full(R, N)
    X = np.tile(x, (R, 1))
    init = lc.init_labels(Nv, K, rng, "uniform")
    _, C = lc.gibbs(D, D.B(th)[None], np.zeros(R, int), Nv, X, rng, 30, init)
    emp = {}
    for row in C.astype(int):
        emp[tuple(row)] = emp.get(tuple(row), 0) + 1
    tv = 0.5 * sum(abs(exact[k] / Zs - emp.get(k, 0) / R) for k in exact)
    assert tv < 0.02, tv


def test_sum_to_zero():
    rng = np.random.default_rng(3)
    D = lc.Design(4, 1)
    o = lc.sum_to_zero(D, rng.normal(size=D.n_params))
    assert np.allclose(lc.sum_to_zero(D, o), o)
    M = np.zeros((4, 4))
    for s, (a, b) in enumerate(D.pairs):
        M[a, b] = M[b, a] = o[D.J0 + s]
    assert np.allclose(M.sum(0), 0)


def test_rare_map():
    lab = np.array([0] * 500 + [1] * 495 + [2] * 3 + [3] * 2)
    m, K = lc.rare_map(lab, 4)
    assert K == 3 and m[2] == m[3] == 2
    m, K = lc.rare_map(np.array([0] * 995 + [1] * 5), 2)
    assert K == 2


def _synthetic(w_scale, seed, n=1200):
    rng = np.random.default_rng(seed)
    D = lc.Design(4, 1)
    th = _theta(D, rng, 0.0)
    th[D.J0 : D.W0] *= 2.0
    if w_scale:
        th[D.w_slice] = rng.normal(0, w_scale, D.n_params - D.W0)
    N = 3 + rng.poisson(3, n)
    X = rng.integers(0, 2, (n, 1)).astype(float)
    return _simulate(D, th, N, X, rng)


def test_null_and_planted():
    cl0 = _synthetic(0.0, 4)
    r0 = lc.g_test(lc.crossfit_gain(cl0, np.arange(cl0.nc), 1.0, 1.0))
    cl1 = _synthetic(4.0, 4)
    r1 = lc.g_test(lc.crossfit_gain(cl1, np.arange(cl1.nc), 1.0, 1.0))
    assert r1["reject"] and r1["G"] > 0, r1
    assert r1["G"] > r0["G"], (r0, r1)
    assert r0["p"] > 0.001, r0


def test_split_rhat():
    rng = np.random.default_rng(5)
    good = rng.normal(size=(4, 400, 3))
    assert np.nanmax(lc.split_rhat(good)) < 1.02
    bad = good + np.arange(4)[:, None, None]
    assert np.nanmin(lc.split_rhat(bad)) > 1.5


def test_compressed_fit_equals_per_cell():
    cl = _synthetic(2.0, 6, n=300)
    D, Z, y, _ = cl.design_cells(np.arange(cl.nc), np.arange(4), 4)
    a = lc.fit(D, Z, y, 0.1, three=True)
    b = lc.fit(D, Z, y, 0.1, three=True, w=np.ones(len(y)))
    assert len(lc.compress(Z, y)[1]) < len(y)
    assert np.allclose(lc.logp(D, a, Z, y), lc.logp(D, b, Z, y), atol=5e-3)


def test_tune_runs():
    cl = _synthetic(0.0, 7, n=200)
    l2, l3, sc = lc.tune(cl, np.arange(cl.nc), grid=(0.1, 10.0))
    assert l2 in (0.1, 10.0) and l3 in (0.1, 10.0)


def test_gibbs_groups_and_w_match_exact():
    """Two batch groups with W != 0: each group's chain matches its own exact distribution."""
    rng = np.random.default_rng(8)
    K, N = 3, 4
    D = lc.Design(K, 1)
    ths = [_theta(D, rng, 2.0), _theta(D, rng, 2.0)]
    x = np.array([0.3])
    R = 20000
    grp = np.repeat([0, 1], R // 2)
    Nv = np.full(R, N)
    X = np.tile(x, (R, 1))
    Bg = np.stack([D.B(t) for t in ths])
    _, C = lc.gibbs(D, Bg, grp, Nv, X, rng, 30, lc.init_labels(Nv, K, rng, "uniform"))
    for g, th in enumerate(ths):
        exact = {}
        for seq in itertools.product(range(K), repeat=N):
            n = np.bincount(seq, minlength=K)
            exact[tuple(n)] = exact.get(tuple(n), 0.0) + math.exp(D.energy(th, n.astype(float), x))
        Zs = sum(exact.values())
        emp = {}
        for row in C[grp == g].astype(int):
            emp[tuple(row)] = emp.get(tuple(row), 0) + 1
        tv = 0.5 * sum(abs(exact[k] / Zs - emp.get(k, 0) / (R // 2)) for k in exact)
        assert tv < 0.03, (g, tv)


def _explicit_centring(D, o):
    """Reference: h centred over classes per column; J, J' double-centred; W triple-centred."""
    o = np.array(o, float)
    K = D.K
    H = o[: D.J0].reshape(K, D.nh)
    o[: D.J0] = (H - H.mean(0)).ravel()
    for base in (D.J0, D.Jp0):
        M = np.zeros((K, K))
        for s, (a, b) in enumerate(D.pairs):
            M[a, b] = M[b, a] = o[base + s]
        M = M - M.mean(0, keepdims=True) - M.mean(1, keepdims=True) + M.mean()
        for s, (a, b) in enumerate(D.pairs):
            o[base + s] = M[a, b]
    A = np.zeros((K, K, K))
    for t, tr in enumerate(D.triples):
        for i, j, k in set(itertools.permutations(tr)):
            A[i, j, k] = o[D.W0 + t]
    A = (
        A
        - A.mean(0, keepdims=True)
        - A.mean(1, keepdims=True)
        - A.mean(2, keepdims=True)
        + A.mean((0, 1), keepdims=True)
        + A.mean((0, 2), keepdims=True)
        + A.mean((1, 2), keepdims=True)
        - A.mean()
    )
    for t, (a, b, c) in enumerate(D.triples):
        o[D.W0 + t] = A[a, b, c]
    return o


def test_projection_is_explicit_centring():
    rng = np.random.default_rng(9)
    for K in (3, 5):
        D = lc.Design(K, 2)
        o = rng.normal(size=D.n_params)
        assert np.allclose(D.project(o), _explicit_centring(D, o), atol=1e-10)
        assert np.allclose(D.V.T @ D.V, np.eye(D.n_free), atol=1e-10)


def test_projection_removes_confounded_directions():
    rng = np.random.default_rng(10)
    K = 4
    D = lc.Design(K, 1)
    u = rng.normal(size=(K, K))
    u = u + u.T
    o = np.zeros(D.n_params)
    for t, (a, b, c) in enumerate(D.triples):
        o[D.W0 + t] = u[a, b] + u[a, c] + u[b, c]  # pair-additive W == a J term
    r = rng.normal(size=K)
    for s, (a, b) in enumerate(D.pairs):
        o[D.J0 + s] = r[a] + r[b]  # row-additive J == an h term
    o[: D.J0] = np.tile(rng.normal(size=D.nh), K)  # class-constant h == no effect
    assert np.allclose(D.project(o), 0.0, atol=1e-10)
    # and the pair-additive W really is equivalent to a J term in the conditionals
    w_only = np.zeros(D.n_params)
    w_only[D.W0 :] = o[D.W0 :]
    j_eq = np.zeros(D.n_params)
    for s, (a, b) in enumerate(D.pairs):
        j_eq[D.J0 + s] = u[a, b]
    for _ in range(10):
        N = int(rng.integers(3, 8))
        x = rng.normal(size=1)
        n = np.bincount(rng.integers(0, K, N), minlength=K).astype(float)
        m = np.bincount(rng.integers(0, K, N), minlength=K).astype(float)
        assert np.isclose(
            D.energy(w_only, n, x) - D.energy(w_only, m, x),
            D.energy(j_eq, n, x) - D.energy(j_eq, m, x),
        )


def test_rhat_stuck_chains():
    stuck = np.zeros((4, 100, 2))
    stuck[1:, :, 0] = 1.0
    r = lc.split_rhat(stuck)
    assert np.isinf(r[0]) and r[1] == 1.0


def test_fit_raises_on_nonconvergence():
    cl = _synthetic(0.0, 11, n=100)
    D, Z, y, _ = cl.design_cells(np.arange(cl.nc), np.arange(4), 4)
    try:
        lc.fit(D, Z, y, 1.0, three=True, maxiter=2)
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError")


def test_g_test_zero_variance_is_non_rejection():
    r = lc.g_test(np.zeros(50))
    assert r["p"] == 1.0 and r["reject"] is False and r["zero_var"] is True
    r = lc.g_test(np.full(50, 0.3))
    assert r["p"] == 1.0 and r["reject"] is False


def test_chain_stats_matches_loops():
    rng = np.random.default_rng(12)
    K = 4
    D = lc.Design(K, 1)
    n = rng.integers(0, 4, size=(6, K))
    n[:, 0] += 3
    N = n.sum(1)
    batch = np.array([0, 1, 0, 1, 1, 0])
    got = lc.chain_stats(D, n, N, batch, 2).reshape(2, -1)
    want = np.zeros_like(got)
    for i in range(6):
        c = n[i]
        Ni = N[i]
        row = list(c)
        P = [c[a] * (c[a] - 1) / 2 if a == b else c[a] * c[b] for a, b in D.pairs]
        row += [v / (Ni - 1) for v in P] + [v * np.log(Ni) / (Ni - 1) for v in P]
        for tr in D.triples:
            cnt = 1.0
            for lab in set(tr):
                k = tr.count(lab)
                cnt *= math.comb(int(c[lab]), k)
            row.append(cnt / ((Ni - 1) * (Ni - 2)))
        want[batch[i]] += row
    assert np.allclose(got, want)


def _feed(ps, tr):
    for c in range(tr.shape[0]):
        for t in range(1, tr.shape[1] + 1):
            ps.update(c, t, tr[c, t - 1])


def test_pilot_streamed_rhat_equals_split_rhat():
    rng = np.random.default_rng(13)
    tr = rng.normal(size=(4, 600, 5)) + np.arange(4)[:, None, None] * 0.05
    tr[:, :, 4] = 2.0  # constant, agreeing
    ps = lc.PilotSet(4, 5, sweeps=600, burn=200, prod=200, ref0=401, pseudo=range(201, 301, 10))
    _feed(ps, tr)
    assert np.allclose(ps.rhat(), lc.split_rhat(tr[:, 200:600]))


LM30 = np.arange(30) < 10  # label-total mask for the 30-statistic toy sets


def test_pilot_gate_stationary_vs_biased():
    rng = np.random.default_rng(14)
    kw = dict(sweeps=600, burn=200, prod=200, ref0=401, pseudo=range(201, 381, 2))
    fails = 0
    for _rep in range(20):
        sets = []
        for _ in range(10):
            ps = lc.PilotSet(4, 30, **kw)
            _feed(ps, rng.normal(size=(4, 600, 30)))
            sets.append(ps)
        fails += not lc.pilot_gate(sets, LM30)["pass"]
    assert fails <= 4  # nominal false-fail ~5%
    sets = []
    for _ in range(10):
        tr = rng.normal(size=(4, 600, 30))
        tr[:, 199, 3] += 1.5  # production draw not at stationarity
        ps = lc.PilotSet(4, 30, **kw)
        _feed(ps, tr)
        sets.append(ps)
    g = lc.pilot_gate(sets, LM30)
    assert g["check1_pass"] and not g["check2_pass"]
    sets = []
    for _ in range(10):
        tr = rng.normal(size=(4, 600, 30))
        tr[:, :, 5] = 0.0
        tr[0, 199, 5] = 1.0  # constant late, differs at prod
        ps = lc.PilotSet(4, 30, **kw)
        _feed(ps, tr)
        sets.append(ps)
    g = lc.pilot_gate(sets, LM30)
    assert g["M_prod"] == 10 and not g["check2_pass"]
    sets = []  # same rare departure at production AND pseudo draws: symmetric, passes
    for _ in range(10):
        tr = rng.normal(size=(4, 600, 30))
        tr[:, :, 5] = 0.0
        tr[0, 199, 5] = 1.0
        tr[0, 200:380, 5] = (np.arange(180) % 2 == 0) * 1.0
        ps = lc.PilotSet(4, 30, **kw)
        _feed(ps, tr)
        sets.append(ps)
    g = lc.pilot_gate(sets, LM30)
    assert (
        g["M_prod"] == 10 and g["M_pseudo_q95"] == 10
    )  # every draw has the same departures: M ties, D decides
    assert g["check2_pass"] and g["T_prod"] > g["T_cut"]


def test_gate_draw_stats_match_direct():
    rng = np.random.default_rng(15)
    kw = dict(sweeps=600, burn=200, prod=200, ref0=401, pseudo=range(201, 381, 7))
    sets, trs = [], []
    for k in range(5):
        tr = rng.normal(size=(4, 600, 8)) * (1 + np.arange(8))
        tr[:, 400:, k] = 3.0  # heterogeneous constant-late masks across sets
        tr[:, 400:, 7] = np.where(
            rng.random((4, 200)) < 0.02 * (k + 1), 5.0, 3.0
        )  # sparse for k < 2, dense after
        if k % 2:
            tr[1, 199, k] = 4.0
            tr[2, 250, k] = 4.0
        ps = lc.PilotSet(4, 8, **kw)
        _feed(ps, tr)
        sets.append(ps)
        trs.append(tr)
    lm = np.zeros(8, bool)
    lm[[0, 1, 7]] = True  # label totals incl. the mixed sparse/dense statistic 7
    Dp, Dq, Mp, Mq, Qp, Qq = lc.gate_draw_stats(sets, lm)
    pseudo = list(range(201, 381, 7))

    def direct(t):
        num = np.zeros(8)
        cnt = np.zeros(8)
        dep = 0
        exp_ = 0.0
        for tr in trs:
            late = tr[:, 400:, :].reshape(-1, 8)
            for s_ in range(8):
                v, n = np.unique(late[:, s_], return_counts=True)
                occ = n.max() / len(late)
                mode = v[np.argmax(n)]
                if occ < 0.95:
                    num[s_] += (
                        (tr[:, t - 1, s_] - late[:, s_].mean()) / late[:, s_].std(ddof=1)
                    ).sum()
                    cnt[s_] += 4
                else:
                    dep += int(np.sum(tr[:, t - 1, s_] != mode))
                    exp_ += 4 * (1 - occ)
        z = np.where(cnt > 0, num / np.sqrt(np.maximum(cnt, 1)), 0.0)
        return np.max(np.abs(z[cnt > 0])), abs(dep - exp_), float(np.sum(z[lm & (cnt > 0)] ** 2))

    d, mm, qq = direct(200)
    assert np.isclose(Dp, d) and np.isclose(Mp, mm) and np.isclose(Qp, qq)
    for i, t in enumerate(pseudo):
        d, mm, qq = direct(t)
        assert np.isclose(Dq[i], d) and np.isclose(Mq[i], mm) and np.isclose(Qq[i], qq)


def test_pilot_diffuse_label_shift_caught_by_q():
    """Astra round 11: a moderate shift on many label totals at the production draw is diluted in
    the max D over many statistics but accumulates in the quadratic Q."""
    rng = np.random.default_rng(18)
    kw = dict(sweeps=600, burn=200, prod=200, ref0=401, pseudo=range(201, 381, 2))
    lm = np.arange(400) < 40
    sets = []
    for _ in range(10):
        tr = rng.normal(size=(4, 600, 400))
        tr[:, 199, :40] += 0.15
        ps = lc.PilotSet(4, 400, **kw)
        _feed(ps, tr)
        sets.append(ps)
    g = lc.pilot_gate(sets, lm)
    Dp, Dq, *_ = lc.gate_draw_stats(
        sets, lm
    )  # D alone (its own cutoff) passes: the shift is diluted in the max
    Dall = np.r_[Dp, Dq]
    uD = (Dall[None, :] >= Dall[:, None]).mean(1)
    assert uD[0] >= np.quantile(uD[1:], 0.05, method="lower")
    assert g["Q_prod"] > g["Q_pseudo_q95"] and g["u_Q_prod"] == 1 / 91
    assert g["check1_pass"] and not g["check2_pass"]


def test_pilot_too_few_departures_fails():
    """Two-sided M: a production draw sitting exactly at the mode where departures
    are expected also counts."""
    rng = np.random.default_rng(17)
    kw = dict(sweeps=600, burn=200, prod=200, ref0=401, pseudo=range(201, 381, 2))
    sets = []
    for _ in range(10):
        tr = rng.normal(size=(4, 600, 30))
        tr[:, :, 0:10] = np.where(
            rng.random((4, 600, 10)) < 0.03, 1.0, 0.0
        )  # sparse, ~3% departures everywhere
        tr[:, 199, 0:10] = 0.0  # ... except none at production
        ps = lc.PilotSet(4, 30, **kw)
        _feed(ps, tr)
        sets.append(ps)
    g = lc.pilot_gate(sets, LM30)
    assert g["frac_sparse"] > 0.3 and not g["check2_pass"]


def test_pilot_float_noise_counts_as_constant():
    rng = np.random.default_rng(16)
    tr = rng.normal(size=(4, 600, 3))
    tr[:, :, 2] = (
        1 / 3 + 1 / 5 + rng.choice([0.0, 1e-16, -1e-16], size=(4, 600))
    )  # same total, different summation order
    ps = lc.PilotSet(4, 3, sweeps=600, burn=200, prod=200, ref0=401, pseudo=range(201, 301, 10))
    _feed(ps, tr)
    dp, dq, dense, mp, mq, ex = ps.standardised()
    assert not dense[2] and mp == 0 and mq.sum() == 0 and ex == 0 and ps.rhat()[2] == 1.0
