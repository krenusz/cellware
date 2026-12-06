"""C19 S1B: finite-sample check of route B (distance-tied residual exposure correlation) on trees.

PREREG_C19.md section S1B and amendment 2. Synthetic only, no data.
Model: four cells in a plane; the exposure vector x (standardised, known marginals) is Gaussian with
  corr(x_i, x_j) = kappa^2 rho^power_ij + (1 - kappa^2) exp(-d_ij / L),
power 2 for sisters, 4 for cousins; d_ij from the planar positions (amendment 2).
  tree a: cells [-u/2, u/2, w - v/2, w + v/2] (two sister pairs; four cousin pairs)
  tree b: cells [-u/2, u/2, v, w]            (one sister pair; five cousin pairs)
  |u|, |v|, |w| ~ Uniform(0, 3), angles uniform, independent.
Truth: rho 0.75, L 1, kappa in {0.3, 0.6, 0.9}. Free parameters (kappa, rho, L), fitted by ML from several starts.
Reference for the information: E:/codex_work/cw_astra_10/c19b/s0b_tree2.py (model and info there).

Fit failure (a design choice, stated here): optimiser not finite or not converged on every start, any parameter at its bound,
or the numeric Hessian not positive definite (no Wald SE).

Usage (repo root):  uv run python -I experiments/c19b_sim.py selftest
                    uv run python -I experiments/c19b_sim.py sim SHAPE KAPPA PART NSIMS OUT.json
                    uv run python -I experiments/c19b_sim.py report DIR
                    uv run python -I experiments/c19b_sim.py guard RUN_ID SWEEP_FILE
"""
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

NTREES = 1250
RHO0, L0 = 0.75, 1.0
I6, J6 = np.triu_indices(4, 1)
BOUNDS = [(1e-3, 0.999), (0.05, 0.995), (0.05, 20.0)]
STARTS = [(0.3, 0.6, 0.7), (0.6, 0.75, 1.0), (0.9, 0.9, 1.5), (0.5, 0.5, 2.0)]


def powers(shape):
    return np.array([2, 4, 4, 4, 4, 2 if shape == "a" else 4])


def distances(shape, rng, n):
    radius = 3 * rng.random((n, 3))
    ang = 2 * np.pi * rng.random((n, 3))
    vec = radius[:, :, None] * np.stack((np.cos(ang), np.sin(ang)), axis=-1)
    u, v, w = vec.transpose(1, 0, 2)
    cells = [-u / 2, u / 2]
    cells.extend([w - v / 2, w + v / 2] if shape == "a" else [v, w])
    pos = np.stack(cells, axis=1)
    return np.linalg.norm(pos[:, I6] - pos[:, J6], axis=-1)


def corr_q(th, d, power):
    """th = (kappa, rho, L) or (kappa, rho, L, m); m = sister-only shared fraction of the residual variance (S3B fit)."""
    k, rho, L = th[:3]
    if len(th) == 6:  # S6B: th = (kappa, rho, L, m_c, m_d, L_s); sister-only shared fraction m_c + m_d exp(-d/L_s)
        md = (th[3] + th[4] * np.exp(-d / th[5])) * (power == 2)
        return k * k * rho ** power + (1 - k * k) * ((1 - md) * np.exp(-d / L) + md)
    if len(th) == 5:  # S5B: th = (kappa, rho, L, m, L_s); sister-only shared fraction m exp(-d/L_s) (cousins none)
        md = th[3] * np.exp(-d / th[4]) * (power == 2)
        return k * k * rho ** power + (1 - k * k) * ((1 - md) * np.exp(-d / L) + md)
    m = th[3] if len(th) > 3 else 0.0
    return k * k * rho ** power + (1 - k * k) * ((1 - m) * np.exp(-d / L) + m * (power == 2))


def cov_of(q):
    cov = np.tile(np.eye(4), (len(q), 1, 1))
    cov[:, I6, J6] = cov[:, J6, I6] = q
    return cov


LS = L0 / 2
F1_C = 0.1 / ((LS / 3) * (1 - math.exp(-3 / LS)))  # mean over d ~ U(0, 3) of F1_C exp(-d / LS) = 0.1
BETA_AB = (0.1 * 0.9 / 0.07 ** 2 - 1) * 0.1, (0.1 * 0.9 / 0.07 ** 2 - 1) * 0.9  # Beta with mean 0.1, SD 0.07


def s4b_cov(shape, kappa, d, form, rng):
    """S4B misspecified generators (PREREG_C19 S4B); total residual variance 1 in every form.
    F1: sister shared fraction F1_C exp(-d/(L/2)) (mean 0.1 over sister pairs); F2: per-tree m ~ Beta (mean 0.1, SD 0.07);
    F3: sister-only 0.1 plus a fraction 0.05 shared by all four cells of a tree."""
    pw = powers(shape)
    sis = (pw == 2)
    e = np.exp(-d / L0)
    if form == "F1":
        md = np.where(sis, F1_C * np.exp(-d / LS), 0.0)
        res = (1 - md) * e + md * sis
    elif form == "F2":
        mt = rng.beta(*BETA_AB, size=(len(d), 1))
        res = (1 - mt) * e + mt * sis
    elif form == "F3":
        res = (1 - 0.1 - 0.05) * e + 0.1 * sis + 0.05
    else:
        raise ValueError(form)
    return cov_of(kappa * kappa * RHO0 ** pw + (1 - kappa * kappa) * res)


def simulate(shape, kappa, rng, n=NTREES, m=0.0, form=None):
    """m > 0 (S2B): a fraction m of the residual variance is shared within each sister pair only
    (residual correlation (1-m) exp(-d/L) + m for sisters, (1-m) exp(-d/L) for cousins; total residual variance unchanged)."""
    d = distances(shape, rng, n)
    pw = powers(shape)
    q = kappa * kappa * RHO0 ** pw + (1 - kappa * kappa) * ((1 - m) * np.exp(-d / L0) + m * (pw == 2))
    cov = cov_of(q) if form is None else s4b_cov(shape, kappa, d, form, rng)
    x = np.einsum("nij,nj->ni", np.linalg.cholesky(cov), rng.standard_normal((n, 4)))
    return x, d


def nll_total(th, x, d, power):
    """Total negative log likelihood (without constants)."""
    try:
        cov = cov_of(corr_q(th, d, power))
        chol = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        return 1e12
    logdet = 2 * np.log(np.diagonal(chol, axis1=1, axis2=2)).sum()
    y = np.linalg.solve(chol, x[..., None])[..., 0]
    return 0.5 * (logdet + (y * y).sum())


def num_hessian(f, th, h):
    k = len(th)
    H = np.zeros((k, k))
    for a in range(k):
        for b in range(a, k):
            def at(sa, sb):
                t = np.array(th, dtype=float)
                t[a] += sa * h[a]
                t[b] += sb * h[b]
                return f(t)
            H[a, b] = H[b, a] = (at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1)) / (4 * h[a] * h[b])
    return H


def fit(x, d, power):
    """ML fit of (kappa, rho, L) from several starts. Returns dict(kappa, rho, L, se, fail, reason)."""
    n = len(x)
    best = None
    for s in STARTS:
        r = minimize(lambda t: nll_total(t, x, d, power) / n, s, method="L-BFGS-B", bounds=BOUNDS,
                     options=dict(ftol=1e-13, gtol=1e-9, maxiter=300))
        if np.isfinite(r.fun) and r.fun < 1e11 and (best is None or r.fun < best.fun):
            best = r
    if best is None:
        return dict(kappa=float("nan"), rho=float("nan"), L=float("nan"), se=float("nan"), fail=True, reason="no finite fit")
    th = best.x
    atb = [abs(th[i] - lo) < 1e-6 or abs(th[i] - hi) < 1e-6 for i, (lo, hi) in enumerate(BOUNDS)]
    out = dict(kappa=float(th[0]), rho=float(th[1]), L=float(th[2]), se=float("nan"), fail=False, reason="")
    if not best.success and best.status != 0:
        out.update(fail=True, reason="not converged")
    if any(atb):
        out.update(fail=True, reason="at bound")
        return out
    H = num_hessian(lambda t: nll_total(t, x, d, power), th, h=np.array([2e-3, 2e-3, 5e-3]))
    try:
        np.linalg.cholesky(H)
        out["se"] = float(np.sqrt(np.linalg.inv(H)[0, 0]))
    except np.linalg.LinAlgError:
        out.update(fail=True, reason="Hessian not PD")
    return out


BOUNDS4 = [(1e-3, 0.999), (0.05, 0.995), (0.05, 20.0), (-9.0, 4.0)]  # last: logit of m
STARTS4 = [(0.3, 0.6, 0.7, -3.0), (0.6, 0.75, 1.0, -1.5), (0.9, 0.9, 1.5, -4.0), (0.5, 0.5, 2.0, 0.0)]


def expit(u):
    return 1.0 / (1.0 + math.exp(-u))


def fit_free_m(x, d, power):
    """S3B: ML with m free (logit scale, bounds [-9, 4], 4 starts). kappa's Wald SE from the numeric Hessian in
    (kappa, rho, L, m) evaluated at m_use = max(m_hat, 0.02) (central steps stay inside m >= 0; design choice, stated).
    m at its bound is not a failure (m = 0 is a true value in some cells); kappa, rho or L at a bound, a non-PD Hessian
    or no finite fit are failures."""
    n = len(x)

    def f(t):
        return nll_total((t[0], t[1], t[2], expit(t[3])), x, d, power) / n

    best = None
    for s0 in STARTS4:
        r = minimize(f, s0, method="L-BFGS-B", bounds=BOUNDS4, options=dict(ftol=1e-13, gtol=1e-9, maxiter=400))
        if np.isfinite(r.fun) and r.fun < 1e11 and (best is None or r.fun < best.fun):
            best = r
    nan = float("nan")
    if best is None:
        return dict(kappa=nan, rho=nan, L=nan, m_hat=nan, se=nan, fail=True, reason="no finite fit")
    th = best.x
    m_hat = expit(th[3])
    out = dict(kappa=float(th[0]), rho=float(th[1]), L=float(th[2]), m_hat=float(m_hat), se=nan, fail=False, reason="")
    if not best.success and best.status != 0:
        out.update(fail=True, reason="not converged")
    if any(abs(th[i] - lo) < 1e-6 or abs(th[i] - hi) < 1e-6 for i, (lo, hi) in enumerate(BOUNDS[:3])):
        out.update(fail=True, reason="at bound")
        return out
    pt = np.array([th[0], th[1], th[2], max(m_hat, 0.02)])
    H = num_hessian(lambda t: nll_total(t, x, d, power), pt, h=np.array([2e-3, 2e-3, 5e-3, 1e-2]))
    try:
        np.linalg.cholesky(H)
        out["se"] = float(np.sqrt(np.linalg.inv(H)[0, 0]))
    except np.linalg.LinAlgError:
        out.update(fail=True, reason="Hessian not PD")
    return out


BOUNDS5 = [(1e-3, 0.999), (0.05, 0.995), (0.05, 20.0), (-9.0, 4.0), (math.log(0.05), math.log(20.0))]  # logit m, log L_s
STARTS5 = [(0.3, 0.6, 0.7, -2.3, math.log(0.5)), (0.6, 0.75, 1.0, -2.3, math.log(1.0)), (0.9, 0.9, 1.5, -4.0, math.log(0.3)),
           (0.5, 0.5, 2.0, -1.0, math.log(2.0))]


def fit_decay_m(x, d, power):
    """S5B: ML with sister term m exp(-d/L_s), m (logit) and L_s (log) free, 4 starts. As fit_free_m: kappa's Wald SE from the
    numeric Hessian in (kappa, rho, L, m, L_s) at m_use = max(m_hat, 0.02) and L_s_hat; m or L_s at a bound is not a failure
    (G0 has no sister term, so m and L_s are unidentified there); kappa, rho or L at a bound, non-PD Hessian or no finite fit are failures."""
    n = len(x)

    def f(t):
        return nll_total((t[0], t[1], t[2], expit(t[3]), math.exp(t[4])), x, d, power) / n

    best = None
    for s0 in STARTS5:
        r = minimize(f, s0, method="L-BFGS-B", bounds=BOUNDS5, options=dict(ftol=1e-13, gtol=1e-9, maxiter=500))
        if np.isfinite(r.fun) and r.fun < 1e11 and (best is None or r.fun < best.fun):
            best = r
    nan = float("nan")
    if best is None:
        return dict(kappa=nan, rho=nan, L=nan, m_hat=nan, Ls_hat=nan, se=nan, fail=True, reason="no finite fit")
    th = best.x
    m_hat, ls_hat = expit(th[3]), math.exp(th[4])
    out = dict(kappa=float(th[0]), rho=float(th[1]), L=float(th[2]), m_hat=float(m_hat), Ls_hat=float(ls_hat), se=nan, fail=False, reason="")
    if not best.success and best.status != 0:
        out.update(fail=True, reason="not converged")
    if any(abs(th[i] - lo) < 1e-6 or abs(th[i] - hi) < 1e-6 for i, (lo, hi) in enumerate(BOUNDS[:3])):
        out.update(fail=True, reason="at bound")
        return out
    pt = np.array([th[0], th[1], th[2], max(m_hat, 0.02), ls_hat])
    H = num_hessian(lambda t: nll_total(t, x, d, power), pt, h=np.array([2e-3, 2e-3, 5e-3, 1e-2, 0.05 * ls_hat]))
    try:
        np.linalg.cholesky(H)
        out["se"] = float(np.sqrt(np.linalg.inv(H)[0, 0]))
    except np.linalg.LinAlgError:
        out.update(fail=True, reason="Hessian not PD")
    return out


BOUNDS6 = [(1e-3, 0.999), (0.05, 0.995), (0.05, 20.0), (-9.0, 4.0), (-9.0, 4.0), (math.log(0.05), math.log(20.0))]  # softmax logits a, b; log L_s
STARTS6 = [(0.3, 0.6, 0.7, -3.0, -3.0, math.log(0.5)), (0.6, 0.75, 1.0, -3.0, -2.3, math.log(1.0)), (0.9, 0.9, 1.5, -4.0, -4.0, math.log(0.3)),
           (0.5, 0.5, 2.0, -1.0, -3.0, math.log(2.0)), (0.6, 0.75, 1.0, -2.3, -4.0, math.log(5.0)), (0.6, 0.75, 1.0, -4.0, -1.5, math.log(0.5))]


def split_cd(a, b):
    """Softmax-type: m_c = e^a / (1 + e^a + e^b), m_d = e^b / (1 + e^a + e^b); m_c, m_d >= 0 and m_c + m_d < 1."""
    z = 1.0 + math.exp(a) + math.exp(b)
    return math.exp(a) / z, math.exp(b) / z


def fit_cd(x, d, power):
    """S6B: ML with sister term m_c + m_d exp(-d/L_s) (softmax m_c, m_d; log L_s), 6 starts. kappa's Wald SE from the numeric Hessian in
    (kappa, rho, L, m_c, m_d, L_s) at the fitted values (amendment 1), bound parameters held fixed and dropped. m_c, m_d or L_s at a bound is not a failure;
    kappa, rho or L at a bound, non-PD Hessian or no finite fit are failures."""
    n = len(x)

    def f(t):
        mc, md = split_cd(t[3], t[4])
        return nll_total((t[0], t[1], t[2], mc, md, math.exp(t[5])), x, d, power) / n

    best = None
    for s0 in STARTS6:
        r = minimize(f, s0, method="L-BFGS-B", bounds=BOUNDS6, options=dict(ftol=1e-13, gtol=1e-9, maxiter=500))
        if np.isfinite(r.fun) and r.fun < 1e11 and (best is None or r.fun < best.fun):
            best = r
    nan = float("nan")
    if best is None:
        return dict(kappa=nan, rho=nan, L=nan, mc_hat=nan, md_hat=nan, Ls_hat=nan, se=nan, fail=True, reason="no finite fit")
    th = best.x
    mc, md = split_cd(th[3], th[4])
    ls_hat = math.exp(th[5])
    out = dict(kappa=float(th[0]), rho=float(th[1]), L=float(th[2]), mc_hat=float(mc), md_hat=float(md), Ls_hat=float(ls_hat), se=nan, fail=False, reason="")
    if not best.success and best.status != 0:
        out.update(fail=True, reason="not converged")
    if any(abs(th[i] - lo) < 1e-6 or abs(th[i] - hi) < 1e-6 for i, (lo, hi) in enumerate(BOUNDS[:3])):
        out.update(fail=True, reason="at bound")
        return out
    # S6B amendment 1: Hessian at the fitted values; a parameter at a bound (m_c or m_d < 1e-3, L_s at its limit) is held fixed and dropped
    pt = np.array([th[0], th[1], th[2], mc, md, ls_hat])
    hs = np.array([2e-3, 2e-3, 5e-3, 1e-2, 1e-2, 0.05 * ls_hat])
    free = [0, 1, 2] + [i for i, bad in ((3, mc < 1e-3), (4, md < 1e-3), (5, abs(th[5] - BOUNDS6[5][0]) < 1e-6 or abs(th[5] - BOUNDS6[5][1]) < 1e-6)) if not bad]

    def fsub(u):
        t = pt.copy()
        t[free] = u
        return nll_total(t, x, d, power)

    H = num_hessian(fsub, pt[free], h=hs[free])
    out["free"] = free
    try:
        np.linalg.cholesky(H)
        out["se"] = float(np.sqrt(np.linalg.inv(H)[0, 0]))
    except np.linalg.LinAlgError:
        out.update(fail=True, reason="Hessian not PD")
    return out


# ---------------------------------------------------------------- reference information (port of s0b_tree2.py)
def ref_model(d, power, k, L=1.0):
    decay = np.exp(-d / L)
    r = RHO0 ** power
    q = k * k * r + (1 - k * k) * decay
    grad = np.stack(np.broadcast_arrays(2 * k * (r - decay), k * k * power * r / RHO0,
                                        (1 - k * k) * d / L ** 2 * decay), axis=1)
    return cov_of(q), grad


def ref_info(cov, grad):
    n = len(cov)
    deriv = np.zeros((n, 3, 4, 4))
    deriv[:, :, I6, J6] = deriv[:, :, J6, I6] = grad
    prod = np.linalg.inv(cov)[:, None] @ deriv
    return np.einsum("naij,nbji->ab", prod, prod) / (2 * n)


def rank5(verbose=True):
    """S5B selftest: information rank with (kappa, rho, L, m, L_s) free at the G1 truth (F1 generator), both shapes.
    Expected-likelihood Hessian (central steps), unit-diagonal scaling, rule: smallest scaled eigenvalue > 1e-6."""
    good = True
    for shape in ("a", "b"):
        pw = powers(shape)
        d = distances(shape, np.random.default_rng(31), 20000)
        C0 = s4b_cov(shape, 0.6, d, "F1", np.random.default_rng(0))
        th0 = [0.6, RHO0, L0, F1_C, LS]
        same = np.abs(cov_of(corr_q(th0, d, pw)) - C0).max()

        def enll(t):
            C = cov_of(corr_q(t, d, pw))
            return 0.5 * (np.linalg.slogdet(C)[1] + np.trace(np.linalg.solve(C, C0), axis1=1, axis2=2)).sum()

        H = num_hessian(enll, th0, h=np.array([1e-3, 1e-3, 1e-3, 1e-3, 1e-3])) / len(d)
        sc = H / np.sqrt(np.outer(np.diag(H), np.diag(H)))
        ev = np.linalg.eigvalsh(sc)
        se_k = float(np.sqrt(np.linalg.inv(H)[0, 0] / NTREES))
        good &= bool(ev[0] > 1e-6 and same < 1e-12)
        if verbose:
            print(("PASS " if ev[0] > 1e-6 and same < 1e-12 else "FAIL ") + f"S5B rank tree {shape} at G1 truth, 5 params free: min scaled eigenvalue {ev[0]:.3e}; "
                  f"fit covariance equals F1 generator (max diff {same:.1e}); expected SE(kappa) at {NTREES} trees {se_k:.4f}")
    if not good:
        print("RANK DEFICIENT at G1 truth: decaying sister term not identified with kappa; STOP (no sweep)")
    return good


def rank6(verbose=True):
    """S6B selftest: information rank with (kappa, rho, L, m_c, m_d, L_s) free at the G1 truth (m_c 0, m_d F1_C, L_s L/2) and at the
    mixed truth (m_c 0.05, m_d 0.1, L_s 0.5), both shapes. Expected-likelihood Hessian, unit-diagonal scaling, rule: smallest scaled eigenvalue > 1e-6."""
    good = True
    for shape in ("a", "b"):
        pw = powers(shape)
        d = distances(shape, np.random.default_rng(31), 20000)
        for name, th0 in (("G1", [0.6, RHO0, L0, 0.0, F1_C, LS]), ("mixed", [0.6, RHO0, L0, 0.05, 0.1, 0.5])):
            C0 = cov_of(corr_q(th0, d, pw))
            if name == "G1":
                same = np.abs(C0 - s4b_cov(shape, 0.6, d, "F1", np.random.default_rng(0))).max()
            else:
                same = 0.0

            def enll(t):
                C = cov_of(corr_q(t, d, pw))
                return 0.5 * (np.linalg.slogdet(C)[1] + np.trace(np.linalg.solve(C, C0), axis1=1, axis2=2)).sum()

            H = num_hessian(enll, th0, h=np.array([1e-3] * 6)) / len(d)
            sc = H / np.sqrt(np.outer(np.diag(H), np.diag(H)))
            ev = np.linalg.eigvalsh(sc)
            se_k = float(np.sqrt(np.linalg.inv(H)[0, 0] / NTREES))
            ok = bool(ev[0] > 1e-6 and same < 1e-12)
            good &= ok
            if verbose:
                print(("PASS " if ok else "FAIL ") + f"S6B rank tree {shape} at {name} truth, 6 params free: min scaled eigenvalue {ev[0]:.3e}; "
                      f"fit covariance equals generator (max diff {same:.1e}); expected SE(kappa) at {NTREES} trees {se_k:.4f}")
    if not good:
        print("RANK DEFICIENT: combined term not identified with kappa; STOP (no sweep)")
    return good


def selftest():
    ok = True

    def check(name, cond, info):
        nonlocal ok
        ok &= bool(cond)
        print(("PASS " if cond else "FAIL ") + name + " " + info)

    rng = np.random.default_rng(1)
    for shape in ("a", "b"):
        pw = powers(shape)
        d = distances(shape, rng, 20000)
        for k in (0.3, 0.6, 0.9):
            cov, grad = ref_model(d, pw, k)
            check(f"1 tree {shape} k {k}: covariance positive definite over 20000 draws",
                  np.linalg.eigvalsh(cov).min() > 0, f"min eig {np.linalg.eigvalsh(cov).min():.4f}")
            I_ref = ref_info(cov, grad)
            # (2) expected-likelihood Hessian: E nll(th) = 0.5 sum [logdet C(th) + tr(C(th)^-1 C0)], Hessian at truth = n * info
            C0 = cov

            def enll(t):
                C = cov_of(corr_q(t, d, pw))
                return 0.5 * (np.linalg.slogdet(C)[1] + np.trace(np.linalg.solve(C, C0), axis1=1, axis2=2)).sum()

            H = num_hessian(enll, [k, RHO0, L0], h=np.array([1e-3, 1e-3, 1e-3])) / len(d)
            rel = np.abs(H - I_ref).max() / np.abs(I_ref).max()
            check(f"2 tree {shape} k {k}: expected-likelihood Hessian vs reference information within 5%", rel < 0.05,
                  f"max rel diff {rel:.2e}")
        # (3) sample Hessian of nll_total on simulated data vs n * reference information
        x, ds = simulate(shape, 0.6, rng, 60000)
        H = num_hessian(lambda t: nll_total(t, x, ds, pw), [0.6, RHO0, L0], h=np.array([2e-3, 2e-3, 5e-3])) / len(x)
        cov, grad = ref_model(ds, pw, 0.6)
        I_ref = ref_info(cov, grad)
        rel = np.abs(H - I_ref).max() / np.abs(I_ref).max()
        check(f"3 tree {shape}: sample Hessian of nll_total (60000 trees) vs reference information within 5%", rel < 0.05,
              f"max rel diff {rel:.3f}")
        # (4) x moments
        corr = np.corrcoef(x.T)
        want = cov_of(corr_q((0.6, RHO0, L0), ds, pw)).mean(axis=0)
        check(f"4 tree {shape}: simulated mean correlation matches model", np.abs(corr - want).max() < 0.02,
              f"max diff {np.abs(corr - want).max():.4f}")
    # (7) S3B: information rank with m free at the grid centre (expected-likelihood Hessian, unit-diagonal scaling, rule > 1e-6)
    rank_ok = True
    for shape in ("a", "b"):
        pw = powers(shape)
        d = distances(shape, np.random.default_rng(11), 20000)
        for m0 in (0.1, 0.3):
            C0 = cov_of(corr_q((0.6, RHO0, L0, m0), d, pw))

            def enll(t):
                C = cov_of(corr_q(t, d, pw))
                return 0.5 * (np.linalg.slogdet(C)[1] + np.trace(np.linalg.solve(C, C0), axis1=1, axis2=2)).sum()

            H = num_hessian(enll, [0.6, RHO0, L0, m0], h=np.array([1e-3, 1e-3, 1e-3, 1e-3])) / len(d)
            sc = H / np.sqrt(np.outer(np.diag(H), np.diag(H)))
            ev = np.linalg.eigvalsh(sc)
            se_k = float(np.sqrt(np.linalg.inv(H)[0, 0] / NTREES))
            rank_ok &= bool(ev[0] > 1e-6)
            check(f"7 tree {shape} m {m0}: information full rank with m free", ev[0] > 1e-6,
                  f"min scaled eigenvalue {ev[0]:.3e}; expected SE(kappa) at {NTREES} trees {se_k:.4f}")
    if not rank_ok:
        print("RANK DEFICIENT with m free: m not identified; STOP (no sweep)")
    # (6) S2B generator: m = 0 equals the S1B generator (same seed); m > 0 gives the stated sister residual correlation
    for shape in ("a", "b"):
        x0, d0 = simulate(shape, 0.6, np.random.default_rng(5))
        x1, d1 = simulate(shape, 0.6, np.random.default_rng(5), m=0.0)
        check(f"6a tree {shape}: m = 0 reproduces the S1B generator exactly", np.array_equal(x0, x1) and np.array_equal(d0, d1), "")
        for m in (0.1, 0.3):
            xs, ds = simulate(shape, 0.6, np.random.default_rng(6), 80000, m=m)
            pw = powers(shape)
            cov_s = cov_of(0.36 * RHO0 ** pw + 0.64 * ((1 - m) * np.exp(-ds / L0) + m * (pw == 2)))
            # empirical sister correlation, residual-scale: compare mean empirical sister corr with model mean
            emp = (xs[:, 0] * xs[:, 1]).mean()
            want = cov_s[:, 0, 1].mean()
            # cousin pair (0,2) must be unchanged by m
            emp_c = (xs[:, 0] * xs[:, 2]).mean()
            want_c = (0.36 * RHO0 ** 4 + 0.64 * (1 - m) * np.exp(-ds[:, 1] / L0)).mean()
            ok2 = abs(emp - want) < 0.015 and abs(emp_c - want_c) < 0.015
            resid_sister = (emp - 0.36 * RHO0 ** 2) / 0.64
            check(f"6b tree {shape} m {m}: sister and cousin correlations match; implied sister residual corr {resid_sister:.3f}", ok2,
                  f"sister {emp:.4f} vs {want:.4f}; cousin {emp_c:.4f} vs {want_c:.4f}")
    # (8) S4B generators: positive definite, stated moments, and a 20-sim smoke per form with the S3B fit
    for shape in ("a", "b"):
        pw = powers(shape)
        for form in ("F1", "F2", "F3"):
            rg = np.random.default_rng(21)
            ds = distances(shape, rg, 20000)
            cv = s4b_cov(shape, 0.6, ds, form, rg)
            check(f"8a tree {shape} {form}: covariance positive definite over 20000 draws", np.linalg.eigvalsh(cv).min() > 0,
                  f"min eig {np.linalg.eigvalsh(cv).min():.4f}")
        ds = distances(shape, np.random.default_rng(22), 200000)
        md = F1_C * np.exp(-ds[:, pw == 2] / LS)
        check(f"8b tree {shape} F1: mean sister shared fraction 0.1, max {md.max():.3f}", abs(md.mean() - 0.1) < 0.002, f"mean {md.mean():.4f}")
        mb = np.random.default_rng(23).beta(*BETA_AB, 400000)
        check(f"8c tree {shape} F2: Beta mean 0.1, SD 0.07", abs(mb.mean() - 0.1) < 0.001 and abs(mb.std() - 0.07) < 0.001, f"mean {mb.mean():.4f}, SD {mb.std():.4f}")
        xs, dsx = simulate(shape, 0.6, np.random.default_rng(24), 80000, form="F3")
        want_c = (0.36 * RHO0 ** 4 + 0.64 * (0.85 * np.exp(-dsx[:, 1] / L0) + 0.05)).mean()
        check(f"8d tree {shape} F3: cousin correlation includes the 0.05 shared level", abs((xs[:, 0] * xs[:, 2]).mean() - want_c) < 0.015,
              f"{(xs[:, 0] * xs[:, 2]).mean():.4f} vs {want_c:.4f}")
    for form in ("F1", "F2", "F3"):
        r8 = run_sims("a", 0.6, 0, 20, 99, free_m=True, form=form)
        g8 = [r for r in r8 if not r["fail"]]
        check(f"8e 20-sim smoke tree a {form}, S3B fit", len(g8) >= 16,
              f"{len(g8)}/20 fits, mean kappa-hat {np.mean([r['kappa'] for r in g8]):.3f}, mean m-hat {np.mean([r['m_hat'] for r in g8]):.3f}")
    # (9) S5B: rank at G1 truth and 20-sim smoke per generator with the decaying fit
    ok &= rank5()
    for gname, kw in (("G0", dict()), ("G1", dict(form="F1")), ("G2", dict(m=0.1))):
        r9 = run_sims("a", 0.6, 0, 20, 99, free_m=True, decay=True, **kw)
        g9 = [r for r in r9 if not r["fail"]]
        check(f"9 20-sim smoke tree a {gname}, S5B fit", len(g9) >= 14,
              f"{len(g9)}/20 fits, mean kappa-hat {np.mean([r['kappa'] for r in g9]):.3f}, mean m-hat {np.mean([r['m_hat'] for r in g9]):.3f}, median L_s-hat {np.median([r['Ls_hat'] for r in g9]):.3f}")
    # (10) S6B: rank at G1 and mixed truths and 20-sim smoke per generator with the combined fit
    ok &= rank6()
    for gname, kw in (("G0", dict()), ("G1", dict(form="F1")), ("G2", dict(m=0.1)), ("G3", dict(form="F2"))):
        r10 = run_sims("a", 0.6, 0, 20, 99, free_m=True, decay="cd", **kw)
        g10 = [r for r in r10 if not r["fail"]]
        check(f"10 20-sim smoke tree a {gname}, S6B fit (informational: runs, no gate on the fit rate, S6B pre-registers none)", len(g10) >= 1,
              f"{len(g10)}/20 fits, mean kappa-hat {np.mean([r['kappa'] for r in g10]):.3f}, mean m_c-hat {np.mean([r['mc_hat'] for r in g10]):.3f}, "
              f"mean m_d-hat {np.mean([r['md_hat'] for r in g10]):.3f}, median L_s-hat {np.median([r['Ls_hat'] for r in g10]):.3f}")
    # (5) 20-sim smoke at one cell
    res = run_sims("a", 0.6, 0, 20, 99)
    res4 = run_sims("a", 0.6, 0, 20, 99, m=0.1, free_m=True)
    g4 = [r for r in res4 if not r["fail"]]
    check("5b 20-sim smoke tree a k 0.6 m 0.1, m free: fit works", len(g4) >= 18 and abs(np.mean([r["kappa"] for r in g4]) - 0.6) < 0.05,
          f"{len(g4)}/20 fits, mean kappa-hat {np.mean([r['kappa'] for r in g4]):.3f}, mean m-hat {np.mean([r['m_hat'] for r in g4]):.3f}")
    ks = np.array([r["kappa"] for r in res if not r["fail"]])
    check("5 20-sim smoke tree a k 0.6: fit works, estimates near truth",
          len(ks) >= 19 and abs(ks.mean() - 0.6) < 0.03,
          f"{len(ks)}/20 fits, mean {ks.mean():.3f}, SD {ks.std(ddof=1):.3f}")
    print("selftest", "PASS" if ok else "FAIL")
    return ok


def run_sims(shape, kappa, part, nsims, base=None, m=0.0, free_m=False, form=None, decay=False):
    pw = powers(shape)
    out = []
    for i in range(nsims):
        seed = (base if base is not None else 20261206) + 100000 * part + 1000 * int(round(kappa * 10)) + i + (7 if shape == "b" else 0) * 10 ** 7
        x, d = simulate(shape, kappa, np.random.default_rng(seed), m=m, form=form)
        r = fit_cd(x, d, pw) if decay == "cd" else (fit_decay_m(x, d, pw) if decay else (fit_free_m(x, d, pw) if free_m else fit(x, d, pw)))
        r["seed"] = seed
        out.append(r)
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def cell_stats(rows, kappa):
    n = len(rows)
    good = [r for r in rows if not r["fail"]]
    ks = np.array([r["kappa"] for r in good])
    se = np.array([r["se"] for r in good])
    cover = int(np.sum(np.abs(ks - kappa) <= 1.96 * se))
    lo, hi = wilson(cover, len(good))
    return dict(n=n, fits=len(good), fail_rate=1 - len(good) / n, sd=float(ks.std(ddof=1)) if len(ks) > 1 else float("nan"),
                bias=float(ks.mean() - kappa) if len(ks) else float("nan"), cover=cover / max(len(good), 1),
                cover_lo=lo, cover_hi=hi, mean_se=float(se.mean()) if len(se) else float("nan"))


def report(dirpath):
    lines = ["C19 S1B report (route B finite-sample check, synthetic): 1250 trees per sim; SD/bias over successful fits"]
    cells = {}
    for shape in ("a", "b"):
        for kappa in (0.3, 0.6, 0.9):
            rows = []
            for f in sorted(os.listdir(dirpath)):
                if f.startswith(f"s1b_{shape}_k{int(round(kappa * 10)):02d}_p") and f.endswith(".json"):
                    rows += json.load(open(os.path.join(dirpath, f)))["rows"]
            if not rows:
                continue
            c = cells[(shape, kappa)] = cell_stats(rows, kappa)
            lines.append(f"tree {shape} kappa {kappa}: sims {c['n']}, fits {c['fits']}, fail rate {c['fail_rate']:.3f}, "
                         f"SD {c['sd']:.4f} (mean Wald SE {c['mean_se']:.4f}), bias {c['bias']:+.4f}, "
                         f"coverage {c['cover']:.3f} (Wilson {c['cover_lo']:.3f} to {c['cover_hi']:.3f})")
    need = [cells.get((s, 0.6)) for s in ("a", "b")]
    if None in need:
        lines.append("VERDICT: incomplete (kappa 0.6 missing in a shape)")
    else:
        full = all(c["n"] >= 200 for c in need)
        ok = all(c["sd"] <= 0.05 and abs(c["bias"]) <= 0.02 and 0.90 <= c["cover"] <= 0.98 and c["fail_rate"] <= 0.05 for c in need)
        stop = all(c["sd"] > 0.05 for c in need)
        v = "PASS" if ok else ("STOP" if stop else "MIXED")
        lines.append(f"VERDICT (kappa 0.6, both shapes; point-estimate coverage): {v}" + ("" if full else " (fewer than 200 sims: incomplete)"))
        for s, c in zip(("a", "b"), need):
            lines.append(f"  tree {s}: SD<=0.05 {c['sd'] <= 0.05}; |bias|<=0.02 {abs(c['bias']) <= 0.02}; "
                         f"coverage in [0.90,0.98] {0.90 <= c['cover'] <= 0.98}; failures<=5% {c['fail_rate'] <= 0.05}")
    print("\n".join(lines))
    return lines


def s2b_cells(dirpath):
    cells = {}
    for f in sorted(os.listdir(dirpath)):
        if f.startswith("s2b_") and f.endswith(".json"):
            js = json.load(open(os.path.join(dirpath, f)))
            cells.setdefault((js["shape"], js["kappa"], js["m"]), []).extend(js["rows"])
    return cells


def s2b_status(cells, m, need=200):
    """Per m, at kappa 0.6: robust / fragile / mixed / incomplete (PREREG_C19 S2B)."""
    st = {}
    for sh in ("a", "b"):
        rr = cells.get((sh, 0.6, m))
        if not rr or len(rr) < need:
            st[sh] = None
        else:
            st[sh] = cell_stats(rr, 0.6)
    got = [c for c in st.values() if c is not None]
    if any(abs(c["bias"]) > 0.05 or c["cover"] < 0.80 for c in got):
        return "FRAGILE", st
    if len(got) < 2:
        return "incomplete", st
    if all(abs(c["bias"]) <= 0.02 and 0.90 <= c["cover"] <= 0.98 for c in got):
        return "ROBUST", st
    return "MIXED", st


def report2(dirpath):
    cells = s2b_cells(dirpath)
    lines = ["C19 S2B report (extra sister-only shared environment, original model fitted; synthetic): 1250 trees per sim"]
    for m in (0.1, 0.3):
        for sh in ("a", "b"):
            for k in (0.3, 0.6, 0.9):
                rr = cells.get((sh, k, m))
                if rr:
                    c = cell_stats(rr, k)
                    lines.append(f"m {m} tree {sh} kappa {k}: sims {c['n']}, fits {c['fits']}, fail rate {c['fail_rate']:.3f}, SD {c['sd']:.4f}, "
                                 f"bias {c['bias']:+.4f}, coverage {c['cover']:.3f} (Wilson {c['cover_lo']:.3f} to {c['cover_hi']:.3f})")
        v, _ = s2b_status(cells, m)
        lines.append(f"VERDICT m {m} (kappa 0.6; point-estimate coverage): {v}")
    print(chr(10).join(lines))
    return lines


def report3(dirpath, s1b_dir="experiments/results_c19/s1b"):
    cells = {}
    for f in sorted(os.listdir(dirpath)):
        if f.startswith("s3b_") and f.endswith(".json"):
            js = json.load(open(os.path.join(dirpath, f)))
            cells.setdefault((js["shape"], js["kappa"], js["m"]), []).extend(js["rows"])
    base = {}
    for f in sorted(os.listdir(s1b_dir)):
        if f.startswith("s1b_") and f.endswith(".json"):
            js = json.load(open(os.path.join(s1b_dir, f)))
            base.setdefault((js["shape"], js["kappa"]), []).extend(js["rows"])
    lines = ["C19 S3B report (free sister-only shared fraction m in the fit; synthetic): 1250 trees per sim; SE ratio = mean Wald SE(kappa) / S1B mean Wald SE at the same shape and kappa"]
    for m in (0.0, 0.1, 0.3):
        for sh in ("a", "b"):
            for k in (0.3, 0.6, 0.9):
                rr = cells.get((sh, k, m))
                if not rr:
                    continue
                c = cell_stats(rr, k)
                mh = np.mean([r["m_hat"] for r in rr if not r["fail"]])
                b = cell_stats(base[(sh, k)], k)["mean_se"] if (sh, k) in base else float("nan")
                lines.append(f"m {m} tree {sh} kappa {k}: sims {c['n']}, fits {c['fits']}, fail rate {c['fail_rate']:.3f}, SD {c['sd']:.4f}, "
                             f"bias {c['bias']:+.4f}, coverage {c['cover']:.3f} (Wilson {c['cover_lo']:.3f} to {c['cover_hi']:.3f}), "
                             f"mean m-hat {mh:.3f}, SE ratio {c['mean_se'] / b:.2f}")
    need = {(sh, m): cells.get((sh, 0.6, m)) for sh in ("a", "b") for m in (0.1, 0.3)}
    if any(v is None or len(v) < 200 for v in need.values()):
        lines.append("VERDICT: incomplete")
    else:
        st = {key: cell_stats(v, 0.6) for key, v in need.items()}
        rec = all(abs(c["bias"]) <= 0.02 and 0.90 <= c["cover"] <= 0.98 and c["sd"] <= 0.05 and c["fail_rate"] <= 0.05 for c in st.values())
        fail = any(abs(st[(sh, 0.1)]["bias"]) > 0.05 or st[(sh, 0.1)]["cover"] < 0.80 or st[(sh, 0.1)]["sd"] > 0.05 for sh in ("a", "b"))
        lines.append(f"VERDICT (kappa 0.6, point-estimate coverage): {'RECOVER' if rec else ('FAIL' if fail else 'MIXED')}")
    print(chr(10).join(lines))
    return lines


def report4(dirpath):
    cells = {}
    for f in sorted(os.listdir(dirpath)):
        if f.startswith("s4b_") and f.endswith(".json"):
            js = json.load(open(os.path.join(dirpath, f)))
            cells.setdefault((js["shape"], js["form"]), []).extend(js["rows"])
    lines = ["C19 S4B report (misspecified sister environment, S3B fit; kappa 0.6; synthetic): 1250 trees per sim"]
    st = {}
    for form in ("F1", "F2", "F3"):
        for sh in ("a", "b"):
            rr = cells.get((sh, form))
            if not rr:
                continue
            c = st[(sh, form)] = cell_stats(rr, 0.6)
            mh = np.mean([r["m_hat"] for r in rr if not r["fail"]])
            lines.append(f"{form} tree {sh}: sims {c['n']}, fits {c['fits']}, fail rate {c['fail_rate']:.3f}, SD {c['sd']:.4f}, bias {c['bias']:+.4f}, "
                         f"coverage {c['cover']:.3f} (Wilson {c['cover_lo']:.3f} to {c['cover_hi']:.3f}), mean m-hat {mh:.3f}")
        cs = [st.get((sh, form)) for sh in ("a", "b")]
        if None in cs or any(c["n"] < 200 for c in cs):
            lines.append(f"VERDICT {form}: incomplete")
        elif any(abs(c["bias"]) > 0.05 or c["cover"] < 0.80 for c in cs):
            lines.append(f"VERDICT {form}: BREAKS")
        elif all(abs(c["bias"]) <= 0.02 and 0.90 <= c["cover"] <= 0.98 and c["sd"] <= 0.05 and c["fail_rate"] <= 0.05 for c in cs):
            lines.append(f"VERDICT {form}: ROBUST")
        else:
            lines.append(f"VERDICT {form}: MIXED")
    print(chr(10).join(lines))
    return lines


def report5(dirpath, s1b_dir="experiments/results_c19/s1b"):
    """S5B: cells s5b_{a|b}_{g0|g1|g2}_p*.json; SE ratio vs the S1B mean Wald SE at kappa 0.6 of the same shape."""
    cells = {}
    for f in sorted(os.listdir(dirpath)):
        if f.startswith("s5b_") and f.endswith(".json"):
            js = json.load(open(os.path.join(dirpath, f)))
            cells.setdefault((js["shape"], js["gen"]), []).extend(js["rows"])
    base = {}
    for f in sorted(os.listdir(s1b_dir)):
        if f.startswith("s1b_") and f.endswith(".json"):
            js = json.load(open(os.path.join(s1b_dir, f)))
            base.setdefault((js["shape"], js["kappa"]), []).extend(js["rows"])
    lines = ["C19 S5B report (decaying sister term m exp(-d/L_s) in the fit; kappa 0.6; synthetic): 1250 trees per sim; SE ratio = mean Wald SE / S1B mean Wald SE (same shape, kappa 0.6)"]
    st = {}
    for g in ("G0", "G1", "G2"):
        for sh in ("a", "b"):
            rr = cells.get((sh, g))
            if not rr:
                continue
            c = st[(sh, g)] = cell_stats(rr, 0.6)
            good = [r for r in rr if not r["fail"]]
            mh = np.mean([r["m_hat"] for r in good])
            lh = float(np.median([r["Ls_hat"] for r in good]))
            b = cell_stats(base[(sh, 0.6)], 0.6)["mean_se"] if (sh, 0.6) in base else float("nan")
            lines.append(f"{g} tree {sh}: sims {c['n']}, fits {c['fits']}, fail rate {c['fail_rate']:.3f}, SD {c['sd']:.4f}, bias {c['bias']:+.4f}, "
                         f"coverage {c['cover']:.3f} (Wilson {c['cover_lo']:.3f} to {c['cover_hi']:.3f}), mean m-hat {mh:.3f}, "
                         f"median L_s-hat {lh:.3f}, SE ratio {c['mean_se'] / b:.2f}")
    cs = [st.get((sh, "G1")) for sh in ("a", "b")]
    if None in cs or any(c["n"] < 200 for c in cs):
        lines.append("VERDICT (G1, both shapes; point-estimate coverage): incomplete")
    elif any(abs(c["bias"]) > 0.05 or c["cover"] < 0.80 or c["sd"] > 0.05 for c in cs):
        lines.append("VERDICT (G1, both shapes; point-estimate coverage): FAIL")
    elif all(abs(c["bias"]) <= 0.02 and 0.90 <= c["cover"] <= 0.98 and c["sd"] <= 0.05 and c["fail_rate"] <= 0.05 for c in cs):
        lines.append("VERDICT (G1, both shapes; point-estimate coverage): RECOVER")
    else:
        lines.append("VERDICT (G1, both shapes; point-estimate coverage): MIXED")
    print(chr(10).join(lines))
    return lines


def diag6(outdir="experiments/results_c19/s6b_diag", nsims=20):
    """S6B diagnostic (explanatory only): G2 generator (constant sister share 0.1), tree a, kappa 0.6, 1250 trees, fixed seeds.
    Per sim: log-lik (no constants) at the truth (kappa 0.6, m_c 0.1, m_d 0, rho, L true, L_s 1), of the standard 6-start S6B fit,
    of a refit started at the truth, and of the S3B constant-m fit. TSV to outdir/diag6.tsv; summary line printed."""
    pw = powers("a")
    os.makedirs(outdir, exist_ok=True)
    a0 = math.log(0.1 / 0.9)  # softmax with b at its bound -9: m_c = e^a / (1 + e^a + e^-9) ~ 0.1

    def run6(x, d, starts):
        def f(t):
            mc, md = split_cd(t[3], t[4])
            return nll_total((t[0], t[1], t[2], mc, md, math.exp(t[5])), x, d, pw)
        best = None
        for s0 in starts:
            r = minimize(lambda t: f(t) / len(x), s0, method="L-BFGS-B", bounds=BOUNDS6, options=dict(ftol=1e-13, gtol=1e-9, maxiter=500))
            if np.isfinite(r.fun) and r.fun < 1e11 and (best is None or r.fun < best.fun):
                best = r
        mc, md = split_cd(best.x[3], best.x[4])
        return dict(ll=-f(best.x), kappa=best.x[0], mc=mc, md=md, Ls=math.exp(best.x[5]))

    rows = []
    for i in range(nsims):
        seed = 99 + 1000 * 6 + i  # run_sims seed for part 0, kappa 0.6, tree a, base 99
        x, d = simulate("a", 0.6, np.random.default_rng(seed), m=0.1)
        ll_truth = -nll_total((0.6, RHO0, L0, 0.1, 0.0, 1.0), x, d, pw)
        std = run6(x, d, STARTS6)
        ts = run6(x, d, [(0.6, RHO0, L0, a0, -9.0, 0.0)])
        best3 = None
        for s0 in STARTS4:
            r = minimize(lambda t: nll_total((t[0], t[1], t[2], expit(t[3])), x, d, pw) / len(x), s0, method="L-BFGS-B", bounds=BOUNDS4,
                         options=dict(ftol=1e-13, gtol=1e-9, maxiter=500))
            if np.isfinite(r.fun) and r.fun < 1e11 and (best3 is None or r.fun < best3.fun):
                best3 = r
        ll_const = -nll_total((best3.x[0], best3.x[1], best3.x[2], expit(best3.x[3])), x, d, pw)
        rows.append(dict(sim=i, seed=seed, ll_truth=ll_truth, ll_fit=std["ll"], ll_truthstart=ts["ll"], ll_const=ll_const,
                         kappa_fit=std["kappa"], kappa_truthstart=ts["kappa"], kappa_const=float(best3.x[0]), m_const=float(expit(best3.x[3])),
                         mc_fit=std["mc"], md_fit=std["md"], Ls_fit=std["Ls"], mc_ts=ts["mc"], md_ts=ts["md"], Ls_ts=ts["Ls"]))
    cols = list(rows[0])
    with open(os.path.join(outdir, "diag6.tsv"), "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(f"{r[c]:.6f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")
    g = lambda k: np.array([r[k] for r in rows])
    beats = int(np.sum(g("ll_truthstart") - g("ll_fit") > 0.5))
    line = (f"diag6: {nsims} sims; mean(ll_fit - ll_truth) {np.mean(g('ll_fit') - g('ll_truth')):.3f}; mean(ll_truthstart - ll_fit) {np.mean(g('ll_truthstart') - g('ll_fit')):.3f}; "
            f"truthstart beats standard fit by > 0.5 in {beats}/{nsims}; mean(ll_fit - ll_const) {np.mean(g('ll_fit') - g('ll_const')):.3f}; "
            f"mean kappa: standard {g('kappa_fit').mean():.4f}, truthstart {g('kappa_truthstart').mean():.4f}, const-m {g('kappa_const').mean():.4f}")
    print(line)
    open(os.path.join(outdir, "diag6_summary.txt"), "w").write(line + "\n")
    return rows


def report6(dirpath, s1b_dir="experiments/results_c19/s1b"):
    """S6B: cells s6b_{a|b}_{g0..g3}_p*.json; SE ratio vs the S1B mean Wald SE at kappa 0.6 of the same shape."""
    cells = {}
    for f in sorted(os.listdir(dirpath)):
        if f.startswith("s6b_") and f.endswith(".json"):
            js = json.load(open(os.path.join(dirpath, f)))
            cells.setdefault((js["shape"], js["gen"]), []).extend(js["rows"])
    base = {}
    for f in sorted(os.listdir(s1b_dir)):
        if f.startswith("s1b_") and f.endswith(".json"):
            js = json.load(open(os.path.join(s1b_dir, f)))
            base.setdefault((js["shape"], js["kappa"]), []).extend(js["rows"])
    lines = ["C19 S6B report (combined sister term m_c + m_d exp(-d/L_s) in the fit; kappa 0.6; synthetic): 1250 trees per sim; SE ratio = mean Wald SE / S1B mean Wald SE (same shape, kappa 0.6)"]
    st = {}
    for g in ("G0", "G1", "G2", "G3"):
        for sh in ("a", "b"):
            rr = cells.get((sh, g))
            if not rr:
                continue
            c = st[(sh, g)] = cell_stats(rr, 0.6)
            good = [r for r in rr if not r["fail"]]
            mc = np.mean([r["mc_hat"] for r in good])
            md = np.mean([r["md_hat"] for r in good])
            lh = float(np.median([r["Ls_hat"] for r in good]))
            b = cell_stats(base[(sh, 0.6)], 0.6)["mean_se"] if (sh, 0.6) in base else float("nan")
            lines.append(f"{g} tree {sh}: sims {c['n']}, fits {c['fits']}, fail rate {c['fail_rate']:.3f}, SD {c['sd']:.4f}, bias {c['bias']:+.4f}, "
                         f"coverage {c['cover']:.3f} (Wilson {c['cover_lo']:.3f} to {c['cover_hi']:.3f}), mean m_c-hat {mc:.3f}, mean m_d-hat {md:.3f}, "
                         f"median L_s-hat {lh:.3f}, SE ratio {c['mean_se'] / b:.2f}")
    cs = [st.get((sh, g)) for g in ("G1", "G2", "G3") for sh in ("a", "b")]
    tag = "VERDICT (G1, G2, G3, both shapes; point-estimate coverage): "
    if None in cs or any(c["n"] < 200 for c in cs):
        lines.append(tag + "incomplete")
    elif any(abs(c["bias"]) > 0.05 or c["cover"] < 0.80 for c in cs):
        lines.append(tag + "FAIL")
    elif all(abs(c["bias"]) <= 0.02 and 0.90 <= c["cover"] <= 0.98 and c["sd"] <= 0.05 and c["fail_rate"] <= 0.05 for c in cs):
        lines.append(tag + "RECOVER")
    else:
        lines.append(tag + "MIXED")
    print(chr(10).join(lines))
    return lines


def guard(run, sweep_file, poll=45, s2b=False):
    """Cancel the run once the kappa 0.6 pass rule cannot be met: after >= 100 sims in a kappa 0.6 cell,
    SD > 0.065 or failure rate > 0.10 (both clearly beyond the pre-registered limits 0.05 and 5%)."""
    import subprocess, tempfile
    def gh(*a):
        return subprocess.run(["gh", *a], capture_output=True, text=True)
    outs = {}
    for i, ln in enumerate(open(sweep_file), 1):
        if not ln.startswith("["):
            continue
        outs[str(i)] = ln[1:ln.index("]")]
    tmp, seen, rows = tempfile.mkdtemp(prefix="c19b_guard_"), set(), {}
    while True:
        r = gh("run", "view", run, "--json", "status,jobs")
        if r.returncode:
            time.sleep(60)
            continue
        info = json.loads(r.stdout)
        final = info["status"] == "completed"
        for j in [j for j in info["jobs"] if j["name"].startswith("run (")]:
            ln = j["name"][5:-1]
            if j["status"] != "completed" or ln in seen:
                continue
            d = os.path.join(tmp, ln)
            if gh("run", "download", run, "-n", f"line-{ln}", "-D", d).returncode:
                continue
            seen.add(ln)
            f = os.path.join(d, os.path.basename(outs[ln]))
            if not os.path.exists(f):
                f = os.path.join(d, outs[ln])
            if os.path.exists(f):
                js = json.load(open(f))
                rows.setdefault((js["shape"], js["kappa"], js.get("m", 0.0)), []).extend(js["rows"])
        if s2b:
            cells = rows
            if all(s2b_status(cells, m, need=100)[0] == "FRAGILE" for m in (0.1, 0.3)):
                print("S2B: fragile at both m on the kappa 0.6 cells (>= 100 sims): verdict decided, cancelling", run, flush=True)
                gh("run", "cancel", run)
                return
            if final:
                print("run finished", flush=True)
                return
            time.sleep(poll)
            continue
        for (sh, k, _m), rr in rows.items():
            if abs(k - 0.6) < 1e-9 and len(rr) >= 100:
                c = cell_stats(rr, k)
                print(f"guard tree {sh} k 0.6: {len(rr)} sims, SD {c['sd']:.4f}, fail rate {c['fail_rate']:.3f}", flush=True)
                if c["sd"] > 0.065 or c["fail_rate"] > 0.10:
                    print("kappa 0.6 pass rule cannot be met: cancelling", run, flush=True)
                    gh("run", "cancel", run)
                    return
        if final:
            print("run finished", flush=True)
            return
        time.sleep(poll)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if mode == "selftest":
        sys.exit(0 if selftest() else 1)
    if mode == "sim":
        shape, kappa, part, nsims, out = sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
        m = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
        t0 = time.time()
        free = len(sys.argv) > 8 and sys.argv[8] in ("free", "decay", "cd")
        decay = ("cd" if sys.argv[8] == "cd" else True) if len(sys.argv) > 8 and sys.argv[8] in ("decay", "cd") else False
        form = sys.argv[9] if len(sys.argv) > 9 and sys.argv[9] != "-" else None
        gen = sys.argv[10] if len(sys.argv) > 10 else None
        rows = run_sims(shape, kappa, part, nsims, m=m, free_m=free, form=form, decay=decay)
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        json.dump(dict(shape=shape, kappa=kappa, m=m, free_m=free, decay=decay, gen=gen, form=form, part=part, ntrees=NTREES, rows=rows, seconds=time.time() - t0), open(out, "w"))
        print(f"{out}: {len(rows)} sims, {sum(r['fail'] for r in rows)} failures, {time.time() - t0:.0f} s")
    if mode == "rank5":
        sys.exit(0 if rank5() else 1)
    if mode == "diag6":
        diag6()
    if mode == "rank6":
        sys.exit(0 if rank6() else 1)
    if mode == "report6":
        report6(sys.argv[2])
    if mode == "report5":
        report5(sys.argv[2])
    if mode == "guard":
        guard(sys.argv[2], sys.argv[3], s2b=len(sys.argv) > 4 and sys.argv[4] == "s2b")
    if mode == "report4":
        report4(sys.argv[2])
    if mode == "report3":
        report3(sys.argv[2])
    if mode == "report2":
        report2(sys.argv[2])
    if mode == "report":
        report(sys.argv[2])
