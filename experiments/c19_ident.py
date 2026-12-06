"""C19 S0: can fates plus two kinship levels identify the coupling kappa? (pre-registered, PREREG_C19.md)

Exact Fisher information, no data, local only.

Unit (tree a): two sister pairs (A1,A2), (B1,B2); the four cross pairs are cousins.
  state s: sisters corr r1 = rho^2, cousins r2 = rho^4;  x = kappa s + sqrt(1-kappa^2) z, corr(z): sisters c1, cousins c2.
  M: logit P(f=1) = a + b s + g x.
Orthonormal components p=(sum)/2, q=(A-B)/2, dA, dB are independent for s, z and x:
  lambda_s = (1+r1+2r2, 1+r1-2r2, 1-r1, 1-r1),  lambda_z = (1+c1+2c2, 1+c1-2c2, 1-c1, 1-c1).
Given (p, q) the two pairs are independent, so P(f | x) is a 2-d sum over (p, q) of pair tables, each a 1-d sum over d.
Fisher information of theta = (a, b, g, rho, kappa, c1, c2): Gaussian x part + E_x[sum_f dP dP^T / P]
(cross term vanishes since sum_f P = 1). Derivatives by complex step.
Unit (tree b): one sister pair (A1,A2); B1, B2 are cousins of each other and of both sisters (five cousin pairs).
  Block Cholesky over the correlated (sA, sB) and (xsA, xsB) components plus independent d components.
Comparator: sister-pair unit (a, b, g, rho, kappa, c1), kappa known = submatrix without kappa.

Usage (from the repo root):  uv run python -I experiments/c19_ident.py selftest
                             uv run python -I experiments/c19_ident.py s0 experiments/results_c19/c19_s0.log [workers] [nx] [ns]
"""
import importlib.util
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("c18_ident", os.path.join(HERE, "c18_ident.py"))
C18 = importlib.util.module_from_spec(_spec)
sys.modules["c18_ident"] = C18
_spec.loader.exec_module(C18)

H = 1e-30
RANK_TOL = 1e-6
N_UNITS = 1250
NX, NS = 10, 12
S2 = np.sqrt(2.0)
NAMES = ("a", "b", "g", "rho", "kappa", "c1", "c2")
GRID_RHO, GRID_KAPPA, GRID_C1 = (0.6, 0.75, 0.9), (0.3, 0.6, 0.9), (0.2, 0.6)
R_CELLS = np.array([[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, -0.5, -0.5],
                    [1 / S2, -1 / S2, 0, 0], [0, 0, 1 / S2, -1 / S2]])  # cells (A1,A2,B1,B2) -> (p,q,dA,dB)


def sig(v):
    return 0.5 * (1 + np.tanh(v / 2))


STABLE = False  # numerical check only: complement probabilities as sigmoid(-v), no 1 - p cancellation


def sgq(v):
    """(p, 1 - p). Default path is the original one; STABLE gives the complement without cancellation."""
    if STABLE:
        return 1.0 / (1.0 + np.exp(-v)), 1.0 / (1.0 + np.exp(v))
    p = sig(v)
    return p, 1 - p


def nodes(n):
    z, w = np.polynomial.hermite_e.hermegauss(n)
    return z, w / w.sum()


# ---------------------------------------------------------------- component statistics
def stats(th, unit):
    """Per component (p, q, d) for the four-cell unit, or (p, d) for the pair: lam_s, lam_z, mu, m, v."""
    rho, kap, c1 = th[3], th[4], th[5]
    r1 = rho ** 2
    if unit:
        r2, c2 = rho ** 4, th[6]
        ls = [1 + r1 + 2 * r2, 1 + r1 - 2 * r2, 1 - r1]
        lz = [1 + c1 + 2 * c2, 1 + c1 - 2 * c2, 1 - c1]
    else:
        ls, lz = [1 + r1, 1 - r1], [1 + c1, 1 - c1]
    mu = [kap ** 2 * s + (1 - kap ** 2) * z for s, z in zip(ls, lz)]
    m = [kap * s / u for s, u in zip(ls, mu)]
    v = [s - kap ** 2 * s * s / u for s, u in zip(ls, mu)]
    return ls, lz, mu, m, v


def mult(unit):
    return (1, 1, 2) if unit else (1, 1)


# tree b: one sister pair (A1, A2); B1, B2 are cousins of each other and of both sisters (all five other pairs r2, c2).
# Components: the 2-d block (sA, sB) = ((A1+A2)/sqrt2, (B1+B2)/sqrt2) is correlated; dA, dB are independent.
def blk(r1, r2):
    return [[1 + r1, 2 * r2], [2 * r2, 1 + r2]]


def stats_b(th):
    """Block covariances Ss, Sz, Sx and the independent d components: (Ss, Sx, M, V, lamd, mud, md, vd)."""
    rho, kap, c1, c2 = th[3], th[4], th[5], th[6]
    r1, r2 = rho ** 2, rho ** 4
    ss, sz = np.array(blk(r1, r2), dtype=complex), np.array(blk(c1, c2), dtype=complex)
    sx = kap ** 2 * ss + (1 - kap ** 2) * sz
    det = sx[0, 0] * sx[1, 1] - sx[0, 1] * sx[1, 0]
    inv = np.array([[sx[1, 1], -sx[0, 1]], [-sx[1, 0], sx[0, 0]]]) / det
    mm = kap * ss @ inv
    vv = ss - kap ** 2 * ss @ inv @ ss
    ls = [1 - r1, 1 - r2]
    lz = [1 - c1, 1 - c2]
    mud = [kap ** 2 * s + (1 - kap ** 2) * z for s, z in zip(ls, lz)]
    md = [kap * s / u for s, u in zip(ls, mud)]
    vd = [s - kap ** 2 * s * s / u for s, u in zip(ls, mud)]
    return ss, sx, mm, vv, ls, mud, md, vd


def x_fisher_b(th):
    th = np.array(th, dtype=float)
    k = len(th)
    s0 = stats_b(th + 0j)
    sx0, mud0 = s0[1].real, [float(np.real(u)) for u in s0[5]]
    inv = np.linalg.inv(sx0)
    dsx, dmu = [], []
    for j in range(k):
        t = th + 0j
        t[j] += 1j * H
        s = stats_b(t)
        dsx.append(s[1].imag / H)
        dmu.append([np.imag(u) / H for u in s[5]])
    out = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            out[i, j] = 0.5 * np.trace(inv @ dsx[i] @ inv @ dsx[j])
            out[i, j] += sum(0.5 * dmu[i][c] * dmu[j][c] / mud0[c] ** 2 for c in range(2))
    return out


def unit_probs_b(th, xc, ns):
    """P(f | x), tree b, N x 16, pattern 8 fA1 + 4 fA2 + 2 fB1 + fB2. xc: N x 4 = (xsA, xsB, xdA, xdB)."""
    a, b, g = th[0], th[1], th[2]
    _, _, mm, vv, _, _, md, vd = stats_b(th)
    z, w = nodes(ns)
    l11 = np.sqrt(vv[0, 0])
    l21 = vv[1, 0] / l11
    l22 = np.sqrt(vv[1, 1] - l21 * l21)
    ma = mm[0, 0] * xc[:, 0] + mm[0, 1] * xc[:, 1]
    mb = mm[1, 0] * xc[:, 0] + mm[1, 1] * xc[:, 1]
    u1, u2 = z[:, None], z[None, :]
    sblk = [(ma[:, None, None] + l11 * u1[None]) + 0 * u2[None],
            mb[:, None, None] + l21 * u1[None] + l22 * u2[None]]
    tabs = []
    for blkno, col in ((0, 2), (1, 3)):
        sdd = md[blkno] * xc[:, col, None] + np.sqrt(vd[blkno]) * z[None, :]
        base = sblk[blkno][..., None]
        xbase = xc[:, blkno][:, None, None, None]
        dd = sdd[:, None, None, :]
        xdd = xc[:, col][:, None, None, None]
        p1, q1 = sgq(a + (b * (base + dd) + g * (xbase + xdd)) / S2)
        p2, q2 = sgq(a + (b * (base - dd) + g * (xbase - xdd)) / S2)
        tabs.append([(q1 * q2) @ w, (q1 * p2) @ w, (p1 * q2) @ w, (p1 * p2) @ w])
    ww = np.outer(w, w)
    out = np.empty((len(xc), 16), dtype=complex)
    for fa in range(4):
        for fb in range(4):
            out[:, 4 * fa + fb] = np.einsum("nij,nij,ij->n", tabs[0][fa], tabs[1][fb], ww)
    return out


def x_nodes_b(th, nx):
    z, w = nodes(nx)
    s = stats_b(np.array(th, dtype=float) + 0j)
    lx = np.linalg.cholesky(s[1].real)
    g = np.meshgrid(z, z, z, z, indexing="ij")
    wg = np.meshgrid(w, w, w, w, indexing="ij")
    blkx = lx @ np.stack([g[0].ravel(), g[1].ravel()])
    xc = np.stack([blkx[0], blkx[1], np.sqrt(float(s[5][0].real)) * g[2].ravel(),
                   np.sqrt(float(s[5][1].real)) * g[3].ravel()], axis=1)
    return xc, wg[0].ravel() * wg[1].ravel() * wg[2].ravel() * wg[3].ravel()


def x_fisher(th, unit):
    """Gaussian x part: 0.5 sum_k mult_k dmu_k dmu_k^T / mu_k^2 over independent components."""
    if unit == "b":
        return x_fisher_b(th)
    k = len(th)
    mu0 = [float(np.real(u)) for u in stats(np.array(th, dtype=float) + 0j, unit)[2]]
    dmu = np.zeros((k, len(mu0)))
    for j in range(k):
        t = np.array(th, dtype=complex)
        t[j] += 1j * H
        dmu[j] = [np.imag(u) / H for u in stats(t, unit)[2]]
    out = np.zeros((k, k))
    for i, (u, mk) in enumerate(zip(mu0, mult(unit))):
        out += 0.5 * mk * np.outer(dmu[:, i], dmu[:, i]) / u ** 2
    return out


# ---------------------------------------------------------------- fate tables P(f | x)
def unit_probs(th, xc, ns):
    """P(f | x) for the four-cell unit, array N x 16, pattern index 8 fA1 + 4 fA2 + 2 fB1 + fB2. xc: N x 4 components."""
    a, b, g = th[0], th[1], th[2]
    _, _, _, m, v = stats(th, True)
    z, w = nodes(ns)
    sd = [np.sqrt(vi) for vi in v]
    sp = m[0] * xc[:, 0, None] + sd[0] * z[None, :]
    sq = m[1] * xc[:, 1, None] + sd[1] * z[None, :]
    tabs = []
    for sgn, col in ((1, 2), (-1, 3)):
        sdd = m[2] * xc[:, col, None] + sd[2] * z[None, :]
        base = ((sp[:, :, None] + sgn * sq[:, None, :]) / 2)[..., None]
        xbase = ((xc[:, 0] + sgn * xc[:, 1]) / 2)[:, None, None, None]
        dd = (sdd / S2)[:, None, None, :]
        xdd = (xc[:, col] / S2)[:, None, None, None]
        p1, q1 = sgq(a + b * (base + dd) + g * (xbase + xdd))
        p2, q2 = sgq(a + b * (base - dd) + g * (xbase - xdd))
        tabs.append([(q1 * q2) @ w, (q1 * p2) @ w, (p1 * q2) @ w, (p1 * p2) @ w])
    ww = np.outer(w, w)
    out = np.empty((len(xc), 16), dtype=complex)
    for fa in range(4):
        for fb in range(4):
            out[:, 4 * fa + fb] = np.einsum("nij,nij,ij->n", tabs[0][fa], tabs[1][fb], ww)
    return out


def pair_probs(th, xc, ns):
    """P(f1, f2 | x) for a sister pair, N x 4, index 2 f1 + f2. th = (a, b, g, rho, kappa, c1); xc: N x 2 (p, d)."""
    a, b, g = th[0], th[1], th[2]
    _, _, _, m, v = stats(th, False)
    z, w = nodes(ns)
    sp = (m[0] * xc[:, 0, None] + np.sqrt(v[0]) * z[None, :])[:, :, None]
    sdd = (m[1] * xc[:, 1, None] + np.sqrt(v[1]) * z[None, :])[:, None, :]
    xp, xd = (xc[:, 0] / S2)[:, None, None], (xc[:, 1] / S2)[:, None, None]
    p1, q1 = sgq(a + b * (sp + sdd) / S2 + g * (xp + xd))
    p2, q2 = sgq(a + b * (sp - sdd) / S2 + g * (xp - xd))
    ww = np.outer(w, w)
    return np.stack([np.einsum("nij,ij->n", t, ww) for t in
                     (q1 * q2, q1 * p2, p1 * q2, p1 * p2)], axis=1)


def x_nodes(mu, mults, nx):
    """Product Gauss-Hermite nodes for independent components with variances mu (repeated by mults); weights."""
    z, w = nodes(nx)
    sds = [np.sqrt(u) for u, k in zip(mu, mults) for _ in range(k)]
    grids = np.meshgrid(*([z] * len(sds)), indexing="ij")
    wg = np.meshgrid(*([w] * len(sds)), indexing="ij")
    xc = np.stack([s * g.ravel() for s, g in zip(sds, grids)], axis=1)
    wx = np.ones(xc.shape[0])
    for g in wg:
        wx = wx * g.ravel()
    return xc, wx


def fate_fisher(th, unit, nx, ns, chunk=400):
    th = np.array(th, dtype=float)
    k = len(th)
    probs = {True: unit_probs, False: pair_probs, "b": unit_probs_b}[unit]
    if unit == "b":
        xc, wx = x_nodes_b(th, nx)
    else:
        xc, wx = x_nodes([float(np.real(u)) for u in stats(th + 0j, unit)[2]], mult(unit), nx)
    out = np.zeros((k, k))
    for s in range(0, len(xc), chunk):
        sl = slice(s, s + chunk)
        p0 = np.clip(probs(th + 0j, xc[sl], ns).real, 1e-300, None)
        dp = np.empty((k,) + p0.shape)
        for j in range(k):
            t = th + 0j
            t[j] += 1j * H
            dp[j] = probs(t, xc[sl], ns).imag / H
        inv = 1 / p0
        if STABLE:  # cells with P < 1e-200 carry information <= P * score^2 ~ 0; the clip would turn derivative noise into 1e+260
            inv = np.where(p0 > 1e-200, inv, 0.0)
        out += np.einsum("jnf,knf,n,nf->jk", dp, dp, wx[sl], inv)
    return out


def fisher(th, unit, nx=NX, ns=NS):
    return fate_fisher(th, unit, nx, ns) + x_fisher(th, unit)


def scaled_eigs(info):
    d = np.diag(info)
    if np.any(d <= 0):
        return np.zeros(len(d)), 0.0
    sc = info / np.sqrt(np.outer(d, d))
    ev = np.linalg.eigvalsh(sc)
    return ev, float(ev[-1] / ev[0]) if ev[0] > 0 else float("inf")


def se_of(info, idx, n):
    ev, _ = scaled_eigs(info)
    if ev[0] <= RANK_TOL:
        return float("inf")
    return float(np.sqrt(np.linalg.inv(info)[idx, idx] / n))


# ---------------------------------------------------------------- one grid point
def point(job):
    rho, kap, c1, b, g, a, nx, ns, tree = job
    th = [a, b, g, rho, kap, c1, c1 / 2]
    iu = fisher(th, True if tree == "a" else "b", nx, ns)
    ip = fisher(th[:6], False, nx, ns)
    ev, cond = scaled_eigs(iu)
    raw = np.linalg.eigvalsh(iu)
    sub = [0, 1, 2, 3, 5]
    se_k_unit = se_of(iu, 4, N_UNITS)
    se_g_unit = se_of(iu, 2, N_UNITS)
    se_g_known = se_of(ip[np.ix_(sub, sub)], 2, N_UNITS)
    ra = se_g_unit / se_g_known if se_g_known > 0 else float("nan")
    return dict(tree=tree, rho=rho, kappa=kap, c1=c1, b=b, g=g, a=a, rank_ok=bool(ev[0] > RANK_TOL),
                rank=int(np.sum(ev > RANK_TOL)), min_scaled=float(ev[0]), raw_min=float(raw[0]),
                raw_ratio=float(raw[0] / raw[-1]), se_kappa=se_k_unit, se_g=se_g_unit,
                se_g_known=se_g_known, ratio_a=ra, ratio_b=ra * np.sqrt(2.0))


def settings():
    """Grid settings with calibrated b, g, a. Returns (jobs, skipped)."""
    jobs, skipped = [], []
    for rho in GRID_RHO:
        a_i, b_cal, _ = C18.calibrate(rho)
        for kap in GRID_KAPPA:
            for c1 in GRID_C1:
                e = C18.calib_e(C18.x_corr(rho, kap, 1 - c1))
                for bb in (0.0, b_cal):
                    for gg in (0.0, None if e is None else e[1]):
                        if (bb is None) or (gg is None):
                            skipped.append((rho, kap, c1, bb, gg))
                            continue
                        if bb == 0 and gg == 0:
                            a = float(np.log(C18.P_MARG / (1 - C18.P_MARG)))
                        else:
                            sd = float(np.sqrt(bb * bb + gg * gg + 2 * bb * gg * kap))
                            a = C18.bisect(lambda t: C18.marg_logistic(t, sd), -80.0, 40.0, C18.P_MARG)
                        jobs.append((rho, kap, c1, float(bb), float(gg), float(a)))
    return jobs, skipped


# ---------------------------------------------------------------- selftest
def sigma_s(rho):
    r1, r2 = rho ** 2, rho ** 4
    return np.array([[1, r1, r2, r2], [r1, 1, r2, r2], [r2, r2, 1, r1], [r2, r2, r1, 1.0]])


def sigma_z(c1, c2):
    return np.array([[1, c1, c2, c2], [c1, 1, c2, c2], [c2, c2, 1, c1], [c2, c2, c1, 1.0]])


def sigma_x(th):
    kap = th[4]
    return kap ** 2 * sigma_s(th[3]) + (1 - kap ** 2) * sigma_z(th[5], th[6])


def selftest():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(("PASS " if cond else "FAIL ") + name + (" " + detail if detail else ""), flush=True)

    th = np.array([-0.8, 1.4, 0.9, 0.75, 0.6, 0.6, 0.3])

    # 1 pair table vs C18 conditional table (g = 0)
    a, b, rho, kap, c1 = -1.0, 1.5, 0.75, 0.6, 0.4
    x1, x2 = np.array([0.3, -1.1, 0.8]), np.array([0.5, 0.9, -0.4])
    ref = C18.cond_i(a, b, rho, kap, 1 - c1, x1, x2).T  # cells p00 p01 p10 p11 -> 2 f1 + f2
    xc = np.stack([(x1 + x2) / S2, (x1 - x2) / S2], axis=1)
    mine = pair_probs(np.array([a, b, 0.0, rho, kap, c1]) + 0j, xc, 14).real
    check("1 pair table vs C18 cond_i (g=0)", np.max(np.abs(ref - mine)) < 1e-6, f"max diff {np.max(np.abs(ref - mine)):.2e}")

    # 2 four-cell table vs brute-force 4-d integral on the full covariances
    xv = np.array([0.4, -0.7, 1.1, 0.2])
    ss, sx = sigma_s(th[3]), sigma_x(th)
    k_ = th[4] * ss @ np.linalg.inv(sx)
    mean, cov = k_ @ xv, ss - th[4] * k_ @ ss
    val, vec = np.linalg.eigh(cov)
    root = vec @ np.diag(np.sqrt(np.clip(val, 0, None)))
    z, w = nodes(14)
    grid = np.array(np.meshgrid(z, z, z, z, indexing="ij")).reshape(4, -1)
    wg = np.einsum("i,j,k,l->ijkl", w, w, w, w).ravel()
    s = mean[:, None] + root @ grid
    p = sig(th[0] + th[1] * s + th[2] * xv[:, None])
    brute = np.empty(16)
    for f in range(16):
        bits = [(f >> (3 - i)) & 1 for i in range(4)]
        brute[f] = wg @ np.prod([p[i] if bits[i] else 1 - p[i] for i in range(4)], axis=0)
    mine = unit_probs(th + 0j, (R_CELLS @ xv)[None, :], 14).real[0]
    check("2 four-cell table vs 4-d brute force", np.max(np.abs(brute - mine)) < 1e-6 and abs(mine.sum() - 1) < 1e-9,
          f"max diff {np.max(np.abs(brute - mine)):.2e}")

    # 3 Monte Carlo of the tree: fate-pattern frequencies and x correlations
    rng = np.random.default_rng(19)
    n = 2_000_000
    sv = np.linalg.cholesky(ss) @ rng.standard_normal((4, n))
    zv = np.linalg.cholesky(sigma_z(th[5], th[6])) @ rng.standard_normal((4, n))
    xv_ = th[4] * sv + np.sqrt(1 - th[4] ** 2) * zv
    fv = (rng.random((4, n)) < sig(th[0] + th[1] * sv + th[2] * xv_)).astype(int)
    freq = np.bincount(8 * fv[0] + 4 * fv[1] + 2 * fv[2] + fv[3], minlength=16) / n
    xc_, wx = x_nodes([float(np.real(u)) for u in stats(th + 0j, True)[2]], mult(True), 10)
    exact = (unit_probs(th + 0j, xc_, 12).real * wx[:, None]).sum(axis=0)
    zsc = np.abs(freq - exact) / np.sqrt(np.clip(exact * (1 - exact), 1e-12, None) / n)
    cx = np.corrcoef(xv_)
    check("3 Monte Carlo fate patterns (z < 4.5) and x correlations", zsc.max() < 4.5 and
          np.max(np.abs(cx - sx)) < 0.01, f"max z {zsc.max():.2f}, max x-corr diff {np.max(np.abs(cx - sx)):.4f}")

    # 4 Gaussian Fisher vs full-covariance formula
    full = np.zeros((7, 7))
    inv = np.linalg.inv(sx)
    d = []
    for j in range(7):
        h = 1e-6
        tp, tm = th.copy(), th.copy()
        tp[j] += h
        tm[j] -= h
        d.append((sigma_x(tp) - sigma_x(tm)) / (2 * h))
    for i in range(7):
        for j in range(7):
            full[i, j] = 0.5 * np.trace(inv @ d[i] @ inv @ d[j])
    gx = x_fisher(th, True)
    check("4 Gaussian x Fisher vs full covariance", np.max(np.abs(full - gx)) < 1e-6 * max(1, np.abs(full).max()),
          f"max diff {np.max(np.abs(full - gx)):.2e}")

    # 5 closed form at b = g = 0
    t0 = np.array([np.log(0.3 / 0.7), 0, 0, 0.75, 0.6, 0.6, 0.3])
    f0 = fate_fisher(t0, True, 6, 8)
    off = np.abs(np.delete(f0[0], 0)).max()
    check("5 closed form b=g=0: I_aa = 4*0.3*0.7, no cross information", abs(f0[0, 0] - 0.84) < 1e-9 and off < 1e-9,
          f"I_aa {f0[0, 0]:.10f}, max |I_a,.| {off:.1e}")

    # 6 complex step vs central finite difference; information equality at a few x
    xc6 = x_nodes([float(np.real(u)) for u in stats(th + 0j, True)[2]], mult(True), 4)[0][[3, 40, 200]]
    p0 = unit_probs(th + 0j, xc6, 10).real
    worst = 0.0
    for j in range(7):
        t = th + 0j
        t[j] += 1j * H
        cs = unit_probs(t, xc6, 10).imag / H
        hh = 1e-5
        tp, tm = th + 0j, th + 0j
        tp[j] += hh
        tm[j] -= hh
        fd = (unit_probs(tp, xc6, 10).real - unit_probs(tm, xc6, 10).real) / (2 * hh)
        worst = max(worst, np.abs(cs - fd).max())
    check("6a complex step vs central difference", worst < 1e-7, f"max diff {worst:.2e}")
    sub = [0, 1, 2, 4]
    hh = 1e-3

    def logp(dv):
        t = th + 0j
        for jj, dd in zip(sub, dv):
            t[jj] += dd
        return np.log(unit_probs(t, xc6, 10).real)

    hess = np.zeros((len(sub), len(sub)) + p0.shape)
    for i in range(len(sub)):
        for j in range(len(sub)):
            ei, ej = np.zeros(len(sub)), np.zeros(len(sub))
            ei[i], ej[j] = hh, hh
            hess[i, j] = (logp(ei + ej) - logp(ei - ej) - logp(-ei + ej) + logp(-ei - ej)) / (4 * hh * hh)
    neg = -np.einsum("nf,ijnf->nij", p0, hess)
    dps = []
    for j in sub:
        t = th + 0j
        t[j] += 1j * H
        dps.append(unit_probs(t, xc6, 10).imag / H)
    dps = np.array(dps)
    outer = np.einsum("jnf,knf,nf->njk", dps, dps, 1 / p0)
    check("6b information equality (-E Hessian = score outer) pointwise", np.abs(neg - outer).max() < 1e-4 * outer.max(),
          f"max diff {np.abs(neg - outer).max():.2e} of {outer.max():.2e}")

    # 7 node convergence
    a_i, b_cal, _ = C18.calibrate(0.75)
    e7 = C18.calib_e(C18.x_corr(0.75, 0.6, 0.4))
    sd = float(np.sqrt(b_cal ** 2 + e7[1] ** 2 + 2 * b_cal * e7[1] * 0.6))
    a7 = C18.bisect(lambda t: C18.marg_logistic(t, sd), -80.0, 40.0, C18.P_MARG)
    for tr in ("a", "b"):
        base = point((0.75, 0.6, 0.6, b_cal, e7[1], a7, 8, 10, tr))
        fine = point((0.75, 0.6, 0.6, b_cal, e7[1], a7, 12, 16, tr))
        dg = abs(base["se_g"] / fine["se_g"] - 1)
        dk = abs(base["se_kappa"] / fine["se_kappa"] - 1)
        check(f"7{tr} node convergence tree {tr} (8,10 vs 12,16) within 2% on SE", dg < 0.02 and dk < 0.02,
              f"SE(g) {dg:.4f}, SE(kappa) {dk:.4f}; b {b_cal:.2f}, g {e7[1]:.2f}")
    selftest_b(check)
    print("selftest", "PASS" if ok else "FAIL")
    return ok


def sigma_b(r1, r2):
    return np.array([[1, r1, r2, r2], [r1, 1, r2, r2], [r2, r2, 1, r2], [r2, r2, r2, 1.0]])


R_CELLS_B = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, -1, 0, 0], [0, 0, 1, -1]]) / S2  # cells -> (sA, sB, dA, dB)


def selftest_b(check):
    """Tree b: brute-force table, Monte Carlo, Gaussian Fisher, derivatives, closed form."""
    th = np.array([-0.8, 1.4, 0.9, 0.75, 0.6, 0.6, 0.3])
    r1, r2 = th[3] ** 2, th[3] ** 4
    ss, sz = sigma_b(r1, r2), sigma_b(th[5], th[6])
    sx = th[4] ** 2 * ss + (1 - th[4] ** 2) * sz
    xv = np.array([0.4, -0.7, 1.1, 0.2])
    k_ = th[4] * ss @ np.linalg.inv(sx)
    mean, cov = k_ @ xv, ss - th[4] * k_ @ ss
    val, vec = np.linalg.eigh(cov)
    root = vec @ np.diag(np.sqrt(np.clip(val, 0, None)))
    z, w = nodes(14)
    grid = np.array(np.meshgrid(z, z, z, z, indexing="ij")).reshape(4, -1)
    wg = np.einsum("i,j,k,l->ijkl", w, w, w, w).ravel()
    s = mean[:, None] + root @ grid
    p = sig(th[0] + th[1] * s + th[2] * xv[:, None])
    brute = np.empty(16)
    for f in range(16):
        bits = [(f >> (3 - i)) & 1 for i in range(4)]
        brute[f] = wg @ np.prod([p[i] if bits[i] else 1 - p[i] for i in range(4)], axis=0)
    mine = unit_probs_b(th + 0j, (R_CELLS_B @ xv)[None, :], 14).real[0]
    check("b2 tree b table vs 4-d brute force", np.max(np.abs(brute - mine)) < 1e-6 and abs(mine.sum() - 1) < 1e-9,
          f"max diff {np.max(np.abs(brute - mine)):.2e}")

    rng = np.random.default_rng(20)
    n = 2_000_000
    sv = np.linalg.cholesky(ss) @ rng.standard_normal((4, n))
    zv = np.linalg.cholesky(sz) @ rng.standard_normal((4, n))
    xs = th[4] * sv + np.sqrt(1 - th[4] ** 2) * zv
    fv = (rng.random((4, n)) < sig(th[0] + th[1] * sv + th[2] * xs)).astype(int)
    freq = np.bincount(8 * fv[0] + 4 * fv[1] + 2 * fv[2] + fv[3], minlength=16) / n
    xc, wx = x_nodes_b(th, 10)
    exact = (unit_probs_b(th + 0j, xc, 12).real * wx[:, None]).sum(axis=0)
    zsc = np.abs(freq - exact) / np.sqrt(np.clip(exact * (1 - exact), 1e-12, None) / n)
    check("b3 tree b Monte Carlo fate patterns and x correlations", zsc.max() < 4.5 and
          np.max(np.abs(np.corrcoef(xs) - sx)) < 0.01, f"max z {zsc.max():.2f}")

    def sxf(t):
        return t[4] ** 2 * sigma_b(t[3] ** 2, t[3] ** 4) + (1 - t[4] ** 2) * sigma_b(t[5], t[6])

    inv, d = np.linalg.inv(sx), []
    for j in range(7):
        tp, tm = th.copy(), th.copy()
        tp[j] += 1e-6
        tm[j] -= 1e-6
        d.append((sxf(tp) - sxf(tm)) / 2e-6)
    full = np.array([[0.5 * np.trace(inv @ d[i] @ inv @ d[j]) for j in range(7)] for i in range(7)])
    check("b4 tree b Gaussian x Fisher vs full covariance", np.max(np.abs(full - x_fisher_b(th))) < 1e-6 * max(1, np.abs(full).max()),
          f"max diff {np.max(np.abs(full - x_fisher_b(th))):.2e}")

    xc6 = xc[[3, 400, 5000]]
    worst = 0.0
    for j in range(7):
        t = th + 0j
        t[j] += 1j * H
        cs = unit_probs_b(t, xc6, 10).imag / H
        tp, tm = th + 0j, th + 0j
        tp[j] += 1e-5
        tm[j] -= 1e-5
        fd = (unit_probs_b(tp, xc6, 10).real - unit_probs_b(tm, xc6, 10).real) / 2e-5
        worst = max(worst, np.abs(cs - fd).max())
    check("b6 tree b complex step vs central difference", worst < 1e-7, f"max diff {worst:.2e}")

    t0 = np.array([np.log(0.3 / 0.7), 0, 0, 0.75, 0.6, 0.6, 0.3])
    f0 = fate_fisher(t0, "b", 6, 8)
    check("b5 tree b closed form b=g=0", abs(f0[0, 0] - 0.84) < 1e-9 and np.abs(np.delete(f0[0], 0)).max() < 1e-9,
          f"I_aa {f0[0, 0]:.10f}")


# ---------------------------------------------------------------- the S0 run
def fmt(r):
    return (f"rho {r['rho']:.2f} kappa {r['kappa']:.1f} c1 {r['c1']:.1f} b {r['b']:.3f} g {r['g']:.3f} | "
            f"rank {r['rank']}/7 min_scaled {r['min_scaled']:.2e} raw_min {r['raw_min']:.2e} | "
            f"SE(kappa) {r['se_kappa']:.4f} SE(g) {r['se_g']:.4f} known {r['se_g_known']:.4f} | "
            f"ratio_a {r['ratio_a']:.3f} ratio_b(extra) {r['ratio_b']:.3f}")


def run_s0(path, workers, nx, ns):
    t0 = time.time()
    jobs0, skipped = settings()
    lines = [f"C19 S0 (exact Fisher, local, no data). nodes: x {nx} per component, s {ns}. n units = {N_UNITS}.",
             f"grid points per tree {len(jobs0)}, skipped (calibration not reachable) {len(skipped)}: {skipped}",
             "cells: A-a = tree a (two sister pairs, four cross cousin pairs); A-b = tree b (one sister pair, five cousin pairs)"]
    from multiprocessing import Pool
    for tree in ("a", "b"):
        jobs = [j + (nx, ns, tree) for j in jobs0]
        with Pool(workers) as pool:
            res = pool.map(point, jobs, chunksize=1)
        lines.append("")
        lines.append(f"== cell A-{tree} ==")
        for r in res:
            lines.append(fmt(r))
        summarize(res, tree, lines)
        print(f"tree {tree} done at {time.time() - t0:.0f} s", flush=True)
    lines.append(f"elapsed {time.time() - t0:.0f} s")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def summarize(res, tree, lines):
    pos = [r for r in res if r["b"] > 0]
    bad = [r for r in pos if not r["rank_ok"]]
    good = [r for r in pos if r["rank_ok"]]
    within = [r for r in good if r["ratio_a"] <= 2.0]
    lines.append("")
    lines.append(f"SUMMARY cell A-{tree} (basis a, b>0 points: {len(pos)}); breakdowns by g are extra")
    lines.append(f"full rank: {len(good)} of {len(pos)}; rank deficient: {len(bad)}")
    for tag, sel in (("g=0", [r for r in pos if r["g"] == 0]), ("g>0", [r for r in pos if r["g"] > 0])):
        k = [r for r in sel if r["rank_ok"]]
        lines.append(f"  b>0, {tag}: {len(k)}/{len(sel)} full rank"
                     + (f"; ratio_a range {min(r['ratio_a'] for r in k):.3f} to {max(r['ratio_a'] for r in k):.3f}; "
                        f"within 2x at {sum(r['ratio_a'] <= 2 for r in k)}/{len(k)}; "
                        f"SE(kappa) range {min(r['se_kappa'] for r in k):.4f} to {max(r['se_kappa'] for r in k):.4f}" if k else ""))
    if good:
        lines.append(f"min scaled eigenvalue over full-rank b>0 points: {min(r['min_scaled'] for r in good):.3e}")
        lines.append(f"ratio_b (extra basis) range over full-rank b>0 points: "
                     f"{min(r['ratio_b'] for r in good):.3f} to {max(r['ratio_b'] for r in good):.3f}")
    if bad:
        lines.append("rank-deficient b>0 points (rho, kappa, c1, b, g, rank): " +
                     "; ".join(f"({r['rho']}, {r['kappa']}, {r['c1']}, {r['b']:.2f}, {r['g']:.2f}, {r['rank']})" for r in bad))
    if bad or (good and not within):
        verdict = "STOP (rank deficient somewhere with b>0)" if bad else "STOP (SE(g) > 2x known-kappa at every b>0 point)"
    elif len(within) == len(pos):
        verdict = "PASS (basis a)"
    else:
        verdict = "MIXED (full rank everywhere with b>0, 2x rule met at only some points); no verdict picked"
    lines.append(f"VERDICT cell A-{tree} basis a: {verdict}")


def run_check(path, workers, nx, ns):
    """Numerical check of the overflow points: complement probabilities without 1 - p cancellation (STABLE)."""
    global STABLE
    jobs0, _ = settings()
    want = [(0.6, 0.6, 0.2), (0.9, 0.3, 0.2)]
    sel = [j for j in jobs0 if (j[0], j[1], j[2]) in want and j[3] > 0 and j[4] > 0]
    ref = [j for j in jobs0 if (j[0], j[1], j[2]) == (0.75, 0.6, 0.6) and j[3] > 0 and j[4] > 0]  # unchanged-result control
    STABLE = True
    lines = ["", "NUMERICAL CHECK of the two overflow points (complement probabilities as sigmoid(-v), no 1 - p cancellation; rule unchanged)",
             "control point (rho 0.75 kappa 0.6 c1 0.6, b>0 g>0) is included to show the stable path reproduces the original result"]
    from multiprocessing import Pool
    for tree in ("a", "b"):
        with Pool(workers) as pool:
            res = pool.map(point, [j + (nx, ns, tree) for j in sel + ref], chunksize=1)
        lines.append(f"== cell A-{tree} ==")
        lines.extend(fmt(r) for r in res)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if mode == "selftest":
        sys.exit(0 if selftest() else 1)
    if mode == "s0":
        out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "results_c19", "c19_s0.log")
        wk = int(sys.argv[3]) if len(sys.argv) > 3 else 12
        run_s0(out, wk, int(sys.argv[4]) if len(sys.argv) > 4 else NX, int(sys.argv[5]) if len(sys.argv) > 5 else NS)
    if mode == "check":
        out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "results_c19", "c19_s0.log")
        run_check(out, 6, NX, NS)
