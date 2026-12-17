"""LEAD-1216-S1 estimator core (PREREG_LEAD1216.md v5, APPROVED 2026-12-16). Opus-owned.

Exchangeable clone fate model. For a clone with N labelled cells and label counts n, the
probability of a labelled cell sequence is proportional to exp(E(n)) with

  E(n) = sum_k h_k(x) n_k + sum_{a<=b} J_ab(N) P_ab(n)/(N-1) + sum_{a<=b<=c} W_abc T_abc(n)/((N-1)(N-2))

where J_ab(N) = J_ab + J'_ab * log N (as pre-registered, log N not centred). P and T count unordered
cell pairs and triples by label multiset, using falling factorials. M2 sets W = 0; M3 frees W.

The held-out conditional P(y_i = k | rest) is proportional to exp(E(n' + e_k)), where n' is the
counts of the other cells. Its log-odds are linear in the per-cell features:
  [1, x, log N, f_l = n'_l/(N-1), f_l*log N, Q_lj/((N-1)(N-2))],
where Q_lj counts the other-cell pairs with labels {l, j}. The class weights are tied, so J is
symmetric and W is fully symmetric. The pseudo-likelihood is therefore a tied multinomial
logistic, and it is exactly consistent with the joint, which the Gibbs sampler uses.

Identification (pre-registered sum-to-zero over the label index): parameters are fitted in the
constrained subspace. Each h column sums to zero over classes; J and J' are double-centred
(row sums zero); W is triple-centred (every index sums to zero). This removes exactly the
directions confounded with lower-order terms (W's pair-additive part equals a J term; J's row
part equals an h term), so W carries only the pure three-way interaction and its ridge penalty
cannot buy pairwise capacity. The parameterisation is theta = Bas @ phi with Bas orthonormal in
the Frobenius metric of the full arrays, so the L2 penalty on phi equals the Frobenius norm of
the centred h, J, J', W arrays (h intercepts unpenalised). project() maps any offset onto the
same constraint (for the simulated batch offsets).

N is the number of labelled cells in the clone (>= 3).
"""

from itertools import combinations_with_replacement, permutations

import numpy as np
import scipy.sparse as sp
from scipy import stats
from scipy.linalg import null_space
from scipy.optimize import minimize

LAM_GRID = tuple(10.0 ** e for e in range(-3, 3))  # 1e-3 .. 1e2, 6 values (pre-registered)


def logsumexp(L, axis=1):
    """Row log-sum-exp (scipy's version has large per-call overhead at this size)."""
    m = L.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(L - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def _mult(tup):
    return len(set(permutations(tup)))


class Design:
    """Feature layout, parameter tying and the sum-to-zero basis for K labels and p clone covariates.
    theta layout: h (K x nh, class-major), J (unique pairs), J' (unique pairs), W (unique triples)."""

    def __init__(self, K, p):
        self.K, self.p = K, p
        self.pairs = list(combinations_with_replacement(range(K), 2))
        self.triples = list(combinations_with_replacement(range(K), 3))
        pidx = {pr: i for i, pr in enumerate(self.pairs)}
        tidx = {t: i for i, t in enumerate(self.triples)}
        P, T = len(self.pairs), len(self.triples)
        self.nh = 2 + p                      # intercept, covariates, log N
        self.cf = self.nh                    # f block
        self.cfl = self.cf + K               # f*log N block
        self.cq = self.cfl + K               # pair-count block
        self.F = self.cq + P
        self.J0 = K * self.nh
        self.Jp0 = self.J0 + P
        self.W0 = self.Jp0 + P
        self.n_params = self.W0 + T
        idx = np.zeros((K, self.F), dtype=np.int64)
        for k in range(K):
            idx[k, : self.nh] = k * self.nh + np.arange(self.nh)
            for l in range(K):
                s = pidx[tuple(sorted((k, l)))]
                idx[k, self.cf + l] = self.J0 + s
                idx[k, self.cfl + l] = self.Jp0 + s
            for c, (l, j) in enumerate(self.pairs):
                idx[k, self.cq + c] = self.W0 + tidx[tuple(sorted((k, l, j)))]
        self.idx = idx
        self.mask = np.ones_like(idx, bool)
        self.idxm = idx.ravel()
        self.pl = np.array([a for a, _ in self.pairs])
        self.pj = np.array([b for _, b in self.pairs])
        self.w_slice = slice(self.W0, self.n_params)
        # sum-to-zero basis, block by block, orthonormal in the Frobenius metric (S = sqrt multiplicity)
        S = np.ones(self.n_params)
        S[self.J0: self.W0] = np.sqrt(np.tile([_mult(pr) for pr in self.pairs], 2))
        S[self.W0:] = np.sqrt([_mult(t) for t in self.triples])
        self.S = S
        cols, pen, isw = [], [], []
        Qh = null_space(np.ones((1, K)))                    # K x (K-1)
        for f in range(self.nh):
            for q in range(K - 1):
                v = np.zeros(self.n_params)
                v[np.arange(K) * self.nh + f] = Qh[:, q]
                cols.append(v); pen.append(f != 0); isw.append(False)
        Cj = np.zeros((K, P))
        for a in range(K):
            for b in range(K):
                Cj[a, pidx[tuple(sorted((a, b)))]] += 1.0
        Vj = null_space(Cj / S[self.J0: self.Jp0])
        for base in (self.J0, self.Jp0):
            for q in range(Vj.shape[1]):
                v = np.zeros(self.n_params); v[base: base + P] = Vj[:, q]
                cols.append(v); pen.append(True); isw.append(False)
        Cw = np.zeros((P, T))
        for r, (a, b) in enumerate(self.pairs):
            for c in range(K):
                Cw[r, tidx[tuple(sorted((a, b, c)))]] += 1.0
        Vw = null_space(Cw / S[self.W0:])
        for q in range(Vw.shape[1]):
            v = np.zeros(self.n_params); v[self.W0:] = Vw[:, q]
            cols.append(v); pen.append(True); isw.append(True)
        self.V = np.array(cols).T                         # orthonormal in psi = S * theta
        self.Bas = self.V / S[:, None]                    # theta = Bas @ phi
        self.phi_pen = np.array(pen)
        self.phi_w = np.array(isw)
        self.n_free = self.V.shape[1]

    def phi(self, theta):
        """Coordinates of the projection of theta onto the constrained subspace."""
        return self.V.T @ (self.S * theta)

    def project(self, theta):
        """Orthogonal (Frobenius) projection onto the sum-to-zero subspace."""
        return self.Bas @ self.phi(theta)

    def B(self, theta):
        """Class-by-feature weight matrix (K, F) from the tied parameter vector."""
        return theta[self.idx]

    def features(self, cm, N, X):
        """Per-cell features from other-cell counts cm (n, K), labelled clone size N (n,), covariates X (n, p)."""
        N = np.asarray(N, float)
        lg = np.log(N)
        f = cm / (N - 1.0)[:, None]
        a, b = cm[:, self.pl], cm[:, self.pj]
        q = np.where(self.pl == self.pj, a * (a - 1.0) / 2.0, a * b) / ((N - 1.0) * (N - 2.0))[:, None]
        return np.hstack([np.ones((len(N), 1)), X, lg[:, None], f, f * lg[:, None], q])

    def energy(self, theta, n, x):
        """E(n) for one clone (test helper, not vectorised). n: counts (K,), x: covariates (p,)."""
        N = int(n.sum())
        lg = np.log(N)
        z = np.concatenate([[1.0], x, [lg]])
        e = 0.0
        for k in range(self.K):
            e += theta[k * self.nh: (k + 1) * self.nh] @ z * n[k]
        for s, (a, b) in enumerate(self.pairs):
            P = n[a] * (n[a] - 1) / 2 if a == b else n[a] * n[b]
            e += (theta[self.J0 + s] + theta[self.Jp0 + s] * lg) * P / (N - 1)
        for t, (a, b, c) in enumerate(self.triples):
            if a == b == c:
                T = n[a] * (n[a] - 1) * (n[a] - 2) / 6
            elif a == b:
                T = n[a] * (n[a] - 1) / 2 * n[c]
            elif b == c:
                T = n[a] * n[b] * (n[b] - 1) / 2
            else:
                T = n[a] * n[b] * n[c]
            e += theta[self.W0 + t] * T / ((N - 1) * (N - 2))
        return e


def sum_to_zero(D, offs):
    """Project h/J/J'/W offsets onto the pre-registered sum-to-zero constraint over the label index."""
    return D.project(np.asarray(offs, float))


def compress(Z, y):
    """Identical (feature row, label) pairs merged with integer weights; the weighted objective equals the per-cell one."""
    key = np.hstack([Z, y[:, None].astype(float)])
    u, inv = np.unique(key, axis=0, return_inverse=True)
    return u[:, :-1].copy(), u[:, -1].astype(np.int64), np.bincount(inv.ravel(), minlength=len(u)).astype(float)


def fit(D, Z, y, lam, three, theta0=None, maxiter=2000, w=None):
    """L2-penalised maximum pseudo-likelihood in the sum-to-zero subspace: summed NLL + lam/2 * ||phi_pen||^2
    (= Frobenius norm of the centred arrays, h intercepts unpenalised). M2 if three is False (W = 0).
    Rows are compressed internally (weights w if already compressed). Raises if the optimiser fails."""
    if w is None:
        Z, y, w = compress(Z, y)
    free = np.ones(D.n_free, bool) if three else ~D.phi_w
    Bf = D.Bas[:, free]
    penf = D.phi_pen[free].astype(float)
    v0 = np.zeros(free.sum()) if theta0 is None else D.phi(np.asarray(theta0, float))[free]
    ar = np.arange(len(y))
    Zs = sp.csr_matrix(Z)
    ZsT = Zs.T.tocsr()

    def obj(v):
        th = Bf @ v
        L = Zs @ D.B(th).T
        Ly = L[ar, y]
        m = L.max(axis=1, keepdims=True)
        np.subtract(L, m, out=L)
        np.exp(L, out=L)                                  # L now holds exp(L - m)
        ssum = L.sum(axis=1)
        nll = -(w * (Ly - m[:, 0] - np.log(ssum))).sum()
        L *= (w / ssum)[:, None]                          # weighted softmax
        L[ar, y] -= w
        dB = (ZsT @ L).T
        g = np.bincount(D.idxm, weights=dB.ravel(), minlength=D.n_params)
        pv = v * penf
        return nll + 0.5 * lam * pv @ pv, Bf.T @ g + lam * pv

    # tolerance validated on synthetic A-size data: |dG| = 0.0022 x SE(G), |dt| = 0.003 vs a gtol 1e-9 reference (benchmark_core.json)
    r = minimize(obj, v0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "gtol": 1e-4, "ftol": 1e-9, "maxcor": 30})
    if not r.success:
        raise RuntimeError(f"pseudo-likelihood fit did not converge: {r.message}")
    return Bf @ r.x


def logp(D, theta, Z, y):
    L = Z @ D.B(theta).T
    return L[np.arange(len(y)), y] - logsumexp(L, axis=1)


def rare_map(labels, K, min_frac=0.01):
    """Map labels 0..K-1 to merged labels: levels below min_frac of these cells merge into one 'rare'
    level placed last. A single rare level stays its own level."""
    frac = np.bincount(labels, minlength=K) / max(len(labels), 1)
    rare = frac < min_frac
    if rare.sum() <= 1:
        return np.arange(K), K
    keep = np.flatnonzero(~rare)
    m = np.full(K, len(keep))
    m[keep] = np.arange(len(keep))
    return m, len(keep) + 1


class Clones:
    """Cells grouped by clone. cell_clone: clone index per cell (0..n_clones-1); cell_label: 0..K0-1;
    X: (n_clones, p) clone covariates (no intercept, no size; lgN is added internally)."""

    def __init__(self, cell_clone, cell_label, X, K0):
        self.cc = np.asarray(cell_clone, np.int64)
        self.lab = np.asarray(cell_label, np.int64)
        self.X = np.asarray(X, float)
        self.K0 = K0
        self.nc = self.X.shape[0]
        self.N = np.bincount(self.cc, minlength=self.nc)
        assert (self.N >= 3).all(), "eligible clones need >= 3 labelled cells"
        order = np.argsort(self.cc, kind="stable")
        self.cells_of = np.split(order, np.cumsum(self.N)[:-1])

    def cells(self, clones):
        return np.concatenate([self.cells_of[c] for c in clones])

    def design_cells(self, clones, mapping, K):
        """Features Z and labels y for all cells of the given clones under a label mapping."""
        cells = self.cells(clones)
        y = mapping[self.lab[cells]]
        cc = self.cc[cells]
        C = np.zeros((self.nc, K))
        np.add.at(C, (cc, y), 1.0)
        cm = C[cc]
        cm[np.arange(len(y)), y] -= 1.0
        D = Design(K, self.X.shape[1])
        return D, D.features(cm, self.N[cc], self.X[cc]), y, cc


def folds(clones, n_folds, seed):
    perm = np.random.default_rng(seed).permutation(np.asarray(clones))
    return [perm[i::n_folds] for i in range(n_folds)]


def tune(cl, tune_clones, seed=0, n_folds=5, grid=LAM_GRID):
    """Choose lam for M2 and for M3 by clone-grouped CV on the tuning subset (held-out pseudo-loglik).
    The rare merge is learned inside each training fold."""
    fs = folds(tune_clones, n_folds, seed)
    score = {2: np.zeros(len(grid)), 3: np.zeros(len(grid))}
    for i, te in enumerate(fs):
        tr = np.concatenate([f for j, f in enumerate(fs) if j != i])
        mapping, K = rare_map(cl.lab[cl.cells(tr)], cl.K0)
        D, Z, y, _ = cl.design_cells(tr, mapping, K)
        _, Zt, yt, _ = cl.design_cells(te, mapping, K)
        Zu, yu, wu = compress(Z, y)
        for g, lam in enumerate(grid):
            for m in (2, 3):
                score[m][g] += logp(D, fit(D, Zu, yu, lam, three=(m == 3), w=wu), Zt, yt).sum()
    return float(grid[int(np.argmax(score[2]))]), float(grid[int(np.argmax(score[3]))]), score


def crossfit_gain(cl, score_clones, lam2, lam3, seed=0, n_folds=5):
    """g_c per scoring clone: within-clone mean held-out log-score gain (M3 - M2), outer clone-grouped
    cross-fitting; the rare merge is learned on each training fold."""
    score_clones = np.asarray(score_clones)
    fs = folds(score_clones, n_folds, seed)
    gsum = np.zeros(cl.nc)
    for i, te in enumerate(fs):
        tr = np.concatenate([f for j, f in enumerate(fs) if j != i])
        mapping, K = rare_map(cl.lab[cl.cells(tr)], cl.K0)
        D, Z, y, _ = cl.design_cells(tr, mapping, K)
        Zu, yu, wu = compress(Z, y)
        t2 = fit(D, Zu, yu, lam2, three=False, w=wu)                 # cold start in every fold (no cross-fold leak)
        t3 = fit(D, Zu, yu, lam3, three=True, theta0=t2, w=wu)       # same-fold M2 -> M3 warm start only
        _, Zt, yt, ct = cl.design_cells(te, mapping, K)
        np.add.at(gsum, ct, logp(D, t3, Zt, yt) - logp(D, t2, Zt, yt))
    return gsum[score_clones] / cl.N[score_clones]


def g_test(g, alpha=0.05):
    """The one pre-registered test: one-sided one-sample t-test of mean(g_c) > 0 across clones."""
    g = np.asarray(g, float)
    if np.ptp(g) == 0.0:   # zero variance (e.g. a single surviving label): no evidence, counted as non-rejection
        return {"G": float(g.mean()), "t": 0.0, "p": 1.0, "reject": False, "n": int(len(g)), "zero_var": True}
    t, p = stats.ttest_1samp(g, 0.0, alternative="greater")
    return {"G": float(g.mean()), "t": float(t), "p": float(p), "reject": bool(p < alpha and g.mean() > 0),
            "n": int(len(g))}


def p_to_z(p):
    """z = Phi^-1(1 - p), passed to power.sim_power with null_sd = 1 and alpha = 0.05."""
    return float(stats.norm.isf(np.clip(p, 1e-300, 1.0)))


def gibbs(D, Bg, group, N, X, rng, sweeps, init, on_sweep=None):
    """Systematic-scan Gibbs on cell labels for many clones at once (exact full conditionals of the joint).
    Bg: (G, K, F) weight matrices, one per batch group; group: (n_clones,) index into Bg.
    init: (n_clones, maxN) labels, -1 beyond N. Returns labels and counts after `sweeps` sweeps.
    on_sweep(t, C): optional callback after sweep t (1-based) with the current counts (pilot summaries).
    Logits are assembled from blocks (per-clone constant part, f, f*lgN, pair counts); the pair-count
    block is skipped when W = 0 in every group. Draws use the inverse CDF of the conditional."""
    N = np.asarray(N)
    X = np.asarray(X, float)
    group = np.asarray(group)
    nc, maxN = len(N), int(N.max())
    K, nh, cf, cfl, cq = D.K, D.nh, D.cf, D.cfl, D.cq
    lgN = np.log(N.astype(float))
    Z0 = np.hstack([np.ones((nc, 1)), X, lgN[:, None]])
    H = np.einsum("nf,nkf->nk", Z0, Bg[group][:, :, :nh])        # per-clone constant logits
    Bf = Bg[:, :, cf:cfl].transpose(0, 2, 1)                       # (G, K_l, K_k)
    Bfl = Bg[:, :, cfl:cq].transpose(0, 2, 1)
    Bq = Bg[:, :, cq:].transpose(0, 2, 1)                          # (G, P, K)
    use_q = bool(np.any(Bq != 0))
    single = len(Bg) == 1
    L = init.copy()
    C = np.zeros((nc, K))
    act = [np.flatnonzero(N > j) for j in range(maxN)]
    for j in range(maxN):
        np.add.at(C, (act[j], L[act[j], j]), 1.0)
    inv1 = 1.0 / (N - 1.0)
    inv2 = 1.0 / ((N - 1.0) * (N - 2.0))
    for it in range(1, sweeps + 1):
        for j in range(maxN):
            a = act[j]
            na = len(a)
            ra = np.arange(na)
            yo = L[a, j]
            cm = C[a]
            cm[ra, yo] -= 1.0
            f = cm * inv1[a, None]
            fl = f * lgN[a, None]
            if single:
                lg = H[a] + f @ Bf[0] + fl @ Bfl[0]
            else:
                ga = group[a]
                lg = H[a] + np.einsum("nl,nlk->nk", f, Bf[ga]) + np.einsum("nl,nlk->nk", fl, Bfl[ga])
            if use_q:
                u, v = cm[:, D.pl], cm[:, D.pj]
                q = np.where(D.pl == D.pj, u * (u - 1.0) / 2.0, u * v) * inv2[a, None]
                lg += (q @ Bq[0]) if single else np.einsum("np,npk->nk", q, Bq[ga])
            pr = np.exp(lg - lg.max(1, keepdims=True))
            cs = np.cumsum(pr, axis=1)
            yn = np.minimum((cs < rng.random(na)[:, None] * cs[:, -1:]).sum(1), K - 1)
            cm[ra, yn] += 1.0
            C[a] = cm
            L[a, j] = yn
        if on_sweep is not None:
            on_sweep(it, C)
    return L, C


def init_labels(N, K, rng, kind, observed=None, marg=None):
    """Gibbs starts: 'observed'; 'uniform' (labels uniform over K); 'marginal' (labels from the marginal frequencies)."""
    N = np.asarray(N)
    nc, maxN = len(N), int(N.max())
    pad = np.arange(maxN)[None, :] >= N[:, None]
    if kind == "observed":
        L = np.array(observed, np.int64, copy=True)
    elif kind == "uniform":
        L = rng.integers(0, K, size=(nc, maxN))
    elif kind == "marginal":
        L = rng.choice(K, size=(nc, maxN), p=marg)
    else:
        raise ValueError(kind)
    L[pad] = -1
    return L


def split_rhat(chains):
    """Split-R-hat per statistic. chains: (m, n, s), m chains x n draws x s statistics.
    Zero within-chain variance: 1.0 if all chains agree, inf if they are stuck on different values."""
    m, n, s = chains.shape
    h = n // 2
    x = np.concatenate([chains[:, :h], chains[:, h: 2 * h]], axis=0).astype(float)
    W = x.var(axis=1, ddof=1).mean(0)
    Bv = h * x.mean(axis=1).var(axis=0, ddof=1)
    var = (h - 1) / h * W + Bv / h
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.sqrt(var / W)
    z = W == 0
    r[z] = np.where(Bv[z] == 0, 1.0, np.inf)   # constant and identical chains: 1; stuck and disagreeing: inf
    return r


def chain_stats(D, counts, N, batch, n_batch):
    """Convergence summaries (Amendment 1): per-batch clone totals of label counts n_k, scaled pair counts
    P_ab/(N-1), log-N-weighted scaled pair counts P_ab log N/(N-1), and scaled triple counts T_abc/((N-1)(N-2)).
    counts: (n_clones, K) on a label mapping fixed across chains; returns (n_batch * S,).
    Computed from weighted moment tensors with falling-factorial corrections for repeated labels."""
    C = np.asarray(counts, float)
    N = np.asarray(N, float)
    batch = np.asarray(batch)
    K = D.K
    w2 = 1.0 / (N - 1.0)
    w3 = w2 / (N - 2.0)
    C2 = (C[:, :, None] * C[:, None, :]).reshape(len(C), K * K)
    t = np.array(D.triples)
    out = []
    for g in range(n_batch):
        m = batch == g
        Cg = C[m]
        n1 = Cg.sum(0)
        M2 = (Cg * w2[m, None]).T @ Cg                     # sum w2 C_a C_b
        M2l = (Cg * (w2 * np.log(N))[m, None]).T @ Cg
        d2, d2l = (Cg * w2[m, None]).sum(0), (Cg * (w2 * np.log(N))[m, None]).sum(0)
        P = M2[D.pl, D.pj] - np.where(D.pl == D.pj, d2[D.pl], 0.0)
        P = np.where(D.pl == D.pj, P / 2.0, P)
        Pl = M2l[D.pl, D.pj] - np.where(D.pl == D.pj, d2l[D.pl], 0.0)
        Pl = np.where(D.pl == D.pj, Pl / 2.0, Pl)
        Cw = Cg * w3[m, None]
        M3 = (C2[m].T @ Cw).reshape(K, K, K)                # sum w3 C_a C_b C_c
        Q2 = Cw.T @ Cg                                      # sum w3 C_a C_c
        q1 = Cw.sum(0)                                      # sum w3 C_a
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        e01, e12 = a == b, b == c
        T = np.where(e01 & e12, (M3[a, a, a] - 3.0 * Q2[a, a] + 2.0 * q1[a]) / 6.0,
                     np.where(e01, (M3[a, a, c] - Q2[a, c]) / 2.0,
                              np.where(e12, (M3[a, b, b] - Q2[a, b]) / 2.0, M3[a, b, c])))
        out.append(np.concatenate([n1, P, Pl, T]))
    return np.concatenate(out)


class PilotSet:
    """Streaming convergence summaries for one pilot set (Amendment 1). Sweeps are 1-based.
    Check 1: split-R-hat over sweeps burn+1 .. sweeps (two halves per chain), streamed.
    Check 2: the production draw (sweep prod) and pseudo-production draws (sweeps in `pseudo`) are compared with the
    late window ref0 .. sweeps, which is kept in float64 for this set only (A size about 69 MB) to find each
    statistic's modal value."""

    def __init__(self, m, S, sweeps=2200, burn=200, prod=200, ref0=1701, pseudo=range(401, 1201, 10), sparse_occ=0.95):
        self.m, self.S, self.sweeps, self.burn, self.prod, self.ref0 = m, S, sweeps, burn, prod, ref0
        self.sparse_occ = sparse_occ
        self.pseudo = list(pseudo)
        self.pidx = {t: i for i, t in enumerate(self.pseudo)}
        self.h = (sweeps - burn) // 2
        z = lambda *sh: np.zeros(sh)
        self.x0 = z(2 * m, S); self.s1 = z(2 * m, S); self.s2 = z(2 * m, S)
        self.const = np.ones((2 * m, S), bool)
        self.xprod = z(m, S); self.xps = z(len(self.pseudo), m, S)
        self.late = np.empty((m, sweeps - ref0 + 1, S))

    def update(self, c, t, x):
        """chain c, sweep t (1-based), statistics x (S,). Values are rounded to 9 decimals so that equal totals
        summed in a different order (float noise ~1e-16) count as equal."""
        x = np.round(np.asarray(x, np.float64), 9)
        if t == self.prod:
            self.xprod[c] = x
        if t in self.pidx:
            self.xps[self.pidx[t], c] = x
        if t > self.burn:
            k = t - self.burn - 1
            if k < 2 * self.h:
                hc = 2 * c + (k >= self.h)
                if k % self.h == 0:
                    self.x0[hc] = x
                d = x - self.x0[hc]
                self.s1[hc] += d; self.s2[hc] += d * d
                self.const[hc] &= d == 0
        if t >= self.ref0:
            self.late[c, t - self.ref0] = x

    def rhat(self):
        """Split-R-hat per statistic from the streamed moments; zero-variance rule as in split_rhat."""
        h = self.h
        mean = self.x0 + self.s1 / h
        var = np.maximum((self.s2 - self.s1 ** 2 / h) / (h - 1), 0.0)
        W = var.mean(0)
        Bv = h * mean.var(axis=0, ddof=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.sqrt(((h - 1) / h * W + Bv / h) / W)
        z = self.const.all(0)
        r[z] = np.where(np.ptp(mean[:, z], axis=0) == 0, 1.0, np.inf)
        return r

    def late_summary(self):
        """Late mean, SD, modal value and modal occupancy per statistic (pooled over chains); cached."""
        if not hasattr(self, "_ls"):
            L = self.late.reshape(-1, self.S)
            mode = np.empty(self.S); occ = np.empty(self.S)
            for s in range(self.S):
                v, n = np.unique(L[:, s], return_counts=True)
                i = int(np.argmax(n)); mode[s] = v[i]; occ[s] = n[i] / len(L)
            self._ls = (L.mean(0), L.std(0, ddof=1), mode, occ)
        return self._ls

    def standardised(self):
        """Dense statistics (modal occupancy < sparse_occ): standardised deviations of the production and pseudo
        draws from the late mean/SD, averaged over chains. Sparse statistics: departures from the late mode,
        counted at every draw the same way, and their expected count m * sum(1 - occ).
        Returns (dp (S,), dq (n_pseudo, S), dense (S,), dep_prod, dep_pseudo (n_pseudo,), dep_expected)."""
        mu, sd, mode, occ = self.late_summary()
        dense = occ < self.sparse_occ
        sdv = np.where(dense, sd, 1.0)
        dp = np.where(dense, ((self.xprod - mu) / sdv).mean(0), 0.0)
        dq = np.where(dense, ((self.xps - mu) / sdv).mean(1), 0.0)
        sp = ~dense
        ep = int(np.sum(self.xprod[:, sp] != mode[sp]))
        eq = np.sum(self.xps[:, :, sp] != mode[sp], axis=(1, 2)).astype(int)
        return dp, dq, dense, ep, eq, float(self.m * np.sum(1 - occ[sp]))


def label_total_mask(D, nb):
    """(S,) mask of the label-count totals n_k in chain_stats output (first K of each batch block)."""
    blk = D.K + 2 * len(D.pairs) + len(D.triples)
    m = np.zeros(blk * nb, bool)
    for b in range(nb):
        m[b * blk: b * blk + D.K] = True
    return m


def gate_draw_stats(sets, label_mask):
    """Production and pseudo-production draw statistics pooled over sets.
    D = max over dense statistics of |sqrt(n_s) * mean_s| (n_s = chains x sets where the statistic is dense);
    M = |departures from the late mode over sparse statistics - expected departures| (two-sided);
    Q = sum over label-total statistics (label_mask) with n_s > 0 of (sqrt(n_s) * mean_s)^2 (Astra round 11).
    Returns (D_prod, D_pseudo (n_pseudo,), M_prod, M_pseudo, Q_prod, Q_pseudo)."""
    st = [p.standardised() for p in sets]
    m = sets[0].m
    ns = m * sum(x[2] for x in st).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.where(ns > 0, m / np.sqrt(ns), 0.0)   # sum over sets of chain means x m / sqrt(n_s) = sqrt(n_s) * mean
    zp = scale * sum(x[0] for x in st)
    zq = scale * sum(x[1] for x in st)
    Dp = float(np.max(np.abs(zp)))
    Dq = np.max(np.abs(zq), axis=1)
    exp_ = sum(x[5] for x in st)
    Mp = float(abs(sum(x[3] for x in st) - exp_))
    Mq = np.abs(sum(x[4] for x in st) - exp_).astype(float)
    L = np.asarray(label_mask, bool) & (ns > 0)
    Qp = float(np.sum(zp[L] ** 2))
    Qq = np.sum(zq[:, L] ** 2, axis=1)
    return Dp, Dq, Mp, Mq, Qp, Qq


def _acf1(v):
    return float(np.corrcoef(v[:-1], v[1:])[0, 1]) if np.ptp(v) > 0 else 0.0


def pilot_gate(sets, label_mask, rhat_max=1.01, q=0.95):
    """Amendment 1 decision over all pilot sets (list of PilotSet); label_mask marks the label-count totals.
    Check 1: every R-hat <= rhat_max.
    Check 2 (empirical min-p over D, M and Q, one rule for every draw): over the production draw and the pseudo draws,
    u_X(t) = share of draws with X >= X_t for X in D, M, Q (ties count as >=, the same for every draw);
    T(t) = min(u_D, u_M, u_Q). Pass if T(prod) >= the lower empirical (1 - q) quantile of T over the pseudo draws.
    Pseudo draws are autocorrelated, so the level is approximate; lag-1 autocorrelations are reported."""
    r = np.concatenate([p.rhat() for p in sets])
    Dp, Dq, Mp, Mq, Qp, Qq = gate_draw_stats(sets, label_mask)
    u = {}
    for k, v in (("D", np.r_[Dp, Dq]), ("M", np.r_[Mp, Mq]), ("Q", np.r_[Qp, Qq])):
        u[k] = (v[None, :] >= v[:, None]).mean(1)
    T = np.minimum(np.minimum(u["D"], u["M"]), u["Q"])
    cut = float(np.quantile(T[1:], 1 - q, method="lower"))
    ok1 = bool(np.all(r <= rhat_max))
    ok2 = bool(T[0] >= cut)
    hq = lambda v: float(np.quantile(v, q, method="higher"))
    return {"pass": ok1 and ok2, "check1_pass": ok1, "rhat_max": float(np.max(r)), "check2_pass": ok2,
            "D_prod": Dp, "D_pseudo_q95": hq(Dq), "M_prod": Mp, "M_pseudo_q95": hq(Mq), "Q_prod": Qp, "Q_pseudo_q95": hq(Qq),
            "u_D_prod": float(u["D"][0]), "u_M_prod": float(u["M"][0]), "u_Q_prod": float(u["Q"][0]),
            "T_prod": float(T[0]), "T_cut": cut,
            "D_pseudo_lag1_acf": _acf1(Dq), "M_pseudo_lag1_acf": _acf1(Mq), "Q_pseudo_lag1_acf": _acf1(Qq),
            "n_label_stats": int(np.sum(np.asarray(label_mask, bool))),
            "frac_sparse": float(np.mean([~p.standardised()[2] for p in sets])), "n_stats": int(len(r) // len(sets))}
