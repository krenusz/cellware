"""C18-S0: when do inheritance and shared surroundings give the same sister-pair fate probabilities?

PREREG_C18.md: S0, S0', Check R, S1. Theory and simulation: no data, no partition read, no download.

Serves: C18-S0 (Bence: "go on").

Models (prereg, fixed). P(f_i = 1) = logistic(a + loading * z_i), z_i standard normal, sisters independent
given (z1, z2).
  I: z_i = rho * s_m + sqrt(1 - rho^2) e_i, loading b      -> corr(z1, z2) = rho^2
  E: z_i = c * x_shared + sqrt(1 - c^2) u_i, loading g     -> corr(x1, x2) = c^2;  delta = 1 - c
I is integrated as nested quadrature over (s_m, e); E over (x1, x2) by a Cholesky pair: two different paths.

Usage (python -I experiments/c18_ident.py <mode>):
  selftest  quadrature against Monte Carlo (1e6 draws), node convergence, solver
  s0        grid, observed-exposure comparison, PASS / FAIL line
  r         Check R: fine delta grid, argmin of the S0' distance against 1 - rho^2
  selftest_b, s0b   stage S0' (amendment 1): selftest; distance map of I+ against the closest E setting
  selftest_s1       S1 (amendments 2, 3): likelihood, gradient, optimiser, a small cell
  s1 n k kappa delta out.json [sims] [workers]    one S1 cell (type I, power, kappa misspecified by +/- 0.15)
  s1boot start count out.json [workers] [B]       parametric bootstrap null check
  s1report folder   tables from the cell and bootstrap files
"""
import json
import os
import sys
import time

import numpy as np

NODES, NODES_CHECK = 120, 180
TOL = 1e-6
A = (0.0, -1.0, 1.0)
RHO = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
B = (0.25, 0.5, 1.0, 2.0, 4.0)
DELTA = (0.0, 0.1, 0.2, 0.4, 0.8)
CELLS = ("p00", "p01", "p10", "p11")


def sig(v):
    return 0.5 * (1 + np.tanh(v / 2))


def nodes(n):
    z, w = np.polynomial.hermite_e.hermegauss(n)
    return z, w / w.sum()


def cells(p1, p2, w):
    """Weighted joint cells (p00, p01, p10, p11) for conditionally independent sisters."""
    return np.array([w @ ((1 - p1) * (1 - p2)), w @ ((1 - p1) * p2), w @ (p1 * (1 - p2)), w @ (p1 * p2)])


def joint_i(a, rho, b, n=NODES):
    z, w = nodes(n)
    inner = sig(a + b * (rho * z[:, None] + np.sqrt(max(0.0, 1 - rho * rho)) * z[None, :])) @ w
    return cells(inner, inner, w)


def joint_e(a, c, g, n=NODES):
    z, w = nodes(n)
    r = c * c
    x1 = np.repeat(z, n)
    x2 = r * x1 + np.sqrt(max(0.0, 1 - r * r)) * np.tile(z, n)
    return cells(sig(a + g * x1), sig(a + g * x2), np.outer(w, w).ravel())


def marginal(p):
    return p[2] + p[3]


def concordance(p):
    return p[0] + p[3]


def bisect(f, lo, hi, target, iters=60):
    """Root of f(t) = target for monotone f on [lo, hi]; the ends are returned when the target sits on them."""
    flo, fhi = f(lo), f(hi)
    up = fhi > flo
    for end, val in ((lo, flo), (hi, fhi)):
        if abs(val - target) < 1e-13:
            return end
    assert min(flo, fhi) <= target <= max(flo, fhi), "no bracket"
    for _ in range(iters):
        mid = (lo + hi) / 2
        if (f(mid) < target) == up:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def twin(a, p, g_fixed):
    """E setting (c, g) with the marginal and sister concordance of p. At a = 0 the marginal is 0.5 for every
    g, so g is given; otherwise g is solved from the marginal."""
    if a == 0:
        g = g_fixed
    else:
        g = bisect(lambda t: marginal(joint_e(a, 0.0, t)), 0.0, 12.0, marginal(p))
    c = bisect(lambda t: concordance(joint_e(a, t, g)), 0.0, 1.0, concordance(p))
    return c, g


# ---------------------------------------------------------------- observed exposure

def line(n):
    z = np.linspace(-9, 9, n)
    w = np.exp(-z * z / 2)
    return z, w / w.sum()


def observed(a, g, delta):
    """Exposure measured. E has c = 1 - delta; its I partner is the twin that is identical when x is hidden
    (rho = c, b = g) and does not depend on x. Returns
      single  E_x |P_E(f=1|x) - P_I(f=1)|
      pair    E_x total variation between P_E(f1,f2|x1,x2) and P_I(f1,f2)
      within  E_x |P_E(10|x1,x2) - P_E(01|x1,x2)|   (always 0 under I)"""
    c = 1.0 - delta
    pi = joint_i(a, c, g)
    x, w = line(4001)
    single = float(w @ np.abs(sig(a + g * x) - marginal(pi)))
    z, w = line(801)
    r = c * c
    x1 = np.repeat(z, len(z))
    x2 = r * x1 + np.sqrt(max(0.0, 1 - r * r)) * np.tile(z, len(z))
    ww = np.outer(w, w).ravel()
    p1, p2 = sig(a + g * x1), sig(a + g * x2)
    cond = ((1 - p1) * (1 - p2), (1 - p1) * p2, p1 * (1 - p2), p1 * p2)
    pair = float(0.5 * sum(ww @ np.abs(cond[k] - pi[k]) for k in range(4)))
    within = float(ww @ np.abs(cond[2] - cond[1]))
    return single, pair, within


# ---------------------------------------------------------------- selftest

def monte(model, a, k, load, rng, n=1_000_000):
    shared = rng.standard_normal(n)
    s = np.sqrt(max(0.0, 1 - k * k))
    z1 = k * shared + s * rng.standard_normal(n)
    z2 = k * shared + s * rng.standard_normal(n)
    f1 = rng.random(n) < sig(a + load * z1)
    f2 = rng.random(n) < sig(a + load * z2)
    return np.bincount(2 * f1.astype(int) + f2.astype(int), minlength=4) / n


def selftest():
    rng = np.random.default_rng(18)
    worst = 0.0
    for model, fn in (("I", joint_i), ("E", joint_e)):
        for a, k, load in ((0.0, 0.5, 1.0), (-1.0, 0.9, 2.0), (1.0, 0.8, 4.0)):
            q = fn(a, k, load)
            m = monte(model, a, k, load, rng)
            zmax = float(np.max(np.abs(m - q) / np.sqrt(q * (1 - q) / 1e6)))
            worst = max(worst, zmax)
            print(f"mc {model} a {a:+.0f} corr_loading {k} load {load} max_z {zmax:.2f}")
            assert zmax < 3, "monte carlo disagrees"
            assert abs(q.sum() - 1) < 1e-12, "cells do not sum to 1"
    conv = max(float(np.max(np.abs(fn(a, k, load) - fn(a, k, load, NODES_CHECK))))
               for fn in (joint_i, joint_e) for a in A for k in RHO for load in B)
    print(f"nodes {NODES} vs {NODES_CHECK}: max cell change {conv:.2e}")
    assert conv < TOL, "quadrature not converged"
    c, g = twin(-1.0, joint_e(-1.0, 0.6, 1.5), None)
    assert abs(c - 0.6) < 1e-6 and abs(g - 1.5) < 1e-6, "solver"
    single, _pair, within = observed(0.0, 0.0, 0.4)
    assert single < 1e-9 and within < 1e-12, "no exposure effect must give no difference"
    print(f"selftest OK (worst Monte Carlo z {worst:.2f})")


# ---------------------------------------------------------------- S0

def s0():
    print(f"C18-S0; nodes {NODES} per dimension; tolerance {TOL:g}; concordance = P(f1 = f2)")
    print("\n(b1) exposure unobserved: E twin of each I setting (solved numerically)")
    print("    a   rho     b   marg   conc  E_c      E_g      max|dcell|")
    worst, count = 0.0, 0
    for a in A:
        for rho in RHO:
            for b in B:
                p = joint_i(a, rho, b)
                c, g = twin(a, p, b)
                d = float(np.max(np.abs(p - joint_e(a, c, g))))
                worst, count = max(worst, d), count + 1
                print(f"{a:+5.0f} {rho:5.2f} {b:5.2f} {marginal(p):6.4f} {concordance(p):6.4f} "
                      f"{c:8.6f} {g:8.6f} {d:9.1e}")
    unobserved = worst <= TOL
    print(f"settings {count}; worst max|dcell| {worst:.2e}")
    print("identity: both models are an exchangeable normal pair (corr rho^2 or c^2) through the same logistic,")
    print("so c = |rho|, g = |b| matches exactly; the grid checks the two integration paths against it.")

    print("\n(b1') a = 0: the marginal is 0.5 for every g, so the twin is not unique")
    p = joint_i(0.0, 0.75, 1.0)
    for g in (1.0, 1.5, 2.0):
        c, _ = twin(0.0, p, g)
        d = float(np.max(np.abs(p - joint_e(0.0, c, g))))
        worst = max(worst, d)
        print(f"I rho 0.75 b 1.0  ->  E c {c:.6f} g {g}  max|dcell| {d:.1e}")
    unobserved = unobserved and worst <= TOL

    print("\n(b2) exposure observed: E (c = 1 - delta) against its unobserved twin I (rho = c, b = g)")
    print("    a     g delta  E|dP(f=1|x)|  E_TV(pair|x1,x2)  E|P(10|x)-P(01|x)|")
    separates, zero_differs = True, True
    for a in (0.0, -1.0):
        for g in (0.5, 1.0, 2.0):
            for delta in DELTA:
                single, pair, within = observed(a, g, delta)
                print(f"{a:+5.0f} {g:5.2f} {delta:5.1f} {single:13.4f} {pair:17.4f} {within:19.4f}")
                if delta > 0:
                    separates &= single > TOL and pair > TOL and within > TOL
                else:
                    zero_differs &= single > TOL and pair > TOL
                    assert within < 1e-12, "within-pair term must vanish at delta 0"

    print("\nunobserved equivalence to 1e-6:", "yes" if unobserved else "no")
    print("observed, delta > 0, separates:", "yes" if separates else "no")
    print("observed, delta = 0, still equivalent:", "no" if zero_differs else "yes")
    print("  at delta = 0 P(f|x) still depends on x under E and not under I (difference between families);")
    print("  only the within-pair term vanishes. This does not match the prereg's expected 'delta = 0' branch.")
    print("STOP rule (equivalence only at delta = 0): not met; equivalence holds with exposure unobserved.")
    print("S0", "PASS" if unobserved and separates else "FAIL")


# ---------------------------------------------------------------- S0' (PREREG_C18 amendment 1)
# s_i = rho s_m + sqrt(1 - rho^2) e_i; x_i = kappa s_i + sqrt(1 - kappa^2) z_i; corr(z1, z2) = c; delta = 1 - c.
# I+: logistic(a + b s_i). E: logistic(a + g x_i). M with b fixed at 0 is E. M with free b contains I+.

NX, NS, NS_CHECK = 30, 60, 90
P_MARG, PHI = 0.3, 0.15
K_RHO = (0.3, 0.6, 0.9)
KAPPA = (0.0, 0.3, 0.6, 0.9)
STOP_AT = 0.02


def phi_of(p):
    m = marginal(p)
    return (p[3] - m * m) / (m * (1 - m))


def calib_a(rho, b):
    return bisect(lambda a: marginal(joint_i(a, rho, b)), -80.0, 40.0, P_MARG)


def calibrate(rho):
    """(a, b, phi_at_largest_b) for I+ with marginal P_MARG and sister phi PHI; a, b None if not reachable."""
    top = 40.0
    reach = phi_of(joint_i(calib_a(rho, 12.0), rho, 12.0, NODES_CHECK))
    if phi_limit(rho) < PHI:
        return None, None, reach
    b = bisect(lambda t: phi_of(joint_i(calib_a(rho, t), rho, t)), 0.0, top, PHI)
    return calib_a(rho, b), b, reach


def phi_limit(rho):
    """Sister phi as b -> infinity (threshold on s): upper bound for I+ at this rho and marginal."""
    from scipy.special import ndtri  # latent threshold for the marginal; not a power calculation
    from scipy.stats import multivariate_normal
    t = ndtri(P_MARG)
    r = rho * rho
    both = multivariate_normal.cdf([t, t], mean=[0, 0], cov=[[1, r], [r, 1]])
    return float((both - P_MARG ** 2) / (P_MARG * (1 - P_MARG)))


def x_corr(rho, kappa, delta):
    return kappa ** 2 * rho ** 2 + (1 - kappa ** 2) * (1 - delta)


def x_grid(r, n=NX):
    """Gauss-Hermite points of (x1, x2) with unit variances and correlation r, with density weights."""
    z, w = nodes(n)
    u1, u2 = np.repeat(z, n), np.tile(z, n)
    return u1, r * u1 + np.sqrt(max(0.0, 1 - r * r)) * u2, np.outer(w, w).ravel()


def s_given_x(rho, kappa, delta):
    """s | (x1, x2) is normal with mean M x and covariance V."""
    rs = np.array([[1.0, rho ** 2], [rho ** 2, 1.0]])
    r = x_corr(rho, kappa, delta)
    sx = np.array([[1.0, r], [r, 1.0]])
    k = kappa * rs
    m = k @ np.linalg.pinv(sx, rcond=1e-12)
    return m, rs - m @ k.T


def cond_i(a, b, rho, kappa, delta, x1, x2, n=NS):
    """P(f1, f2 | x1, x2) under I+, array 4 x len(x1)."""
    m, v = s_given_x(rho, kappa, delta)
    val, vec = np.linalg.eigh(v)
    root = vec @ np.diag(np.sqrt(np.clip(val, 0, None)))
    z, w = nodes(n)
    e = root @ np.vstack([np.repeat(z, n), np.tile(z, n)])
    ww = np.outer(w, w).ravel()
    out = np.empty((4, len(x1)))
    for i in range(len(x1)):
        mu = m @ np.array([x1[i], x2[i]])
        out[:, i] = cells(sig(a + b * (mu[0] + e[0])), sig(a + b * (mu[1] + e[1])), ww)
    return out


def cond_e(a, g, x1, x2):
    p1, p2 = sig(a + g * x1), sig(a + g * x2)
    return np.array([(1 - p1) * (1 - p2), (1 - p1) * p2, p1 * (1 - p2), p1 * p2])


def best_e(target, x1, x2, w, kind):
    """Closest E setting (a, g). kind 'max': largest abs cell difference over the grid; 'l1': density-weighted
    sum over cells. Several fixed starts; returns (value, params, spread of values over starts,
    largest parameter distance among starts within 1e-4 of the best)."""
    from scipy.optimize import minimize

    def loss(th):
        d = np.abs(cond_e(th[0], th[1], x1, x2) - target)
        return float(d.max()) if kind == "max" else float(w @ d.sum(axis=0))

    runs = []
    for a0 in (-2.0, -1.0, 0.0):
        for g0 in (-1.0, 0.0, 0.5, 1.0, 3.0):
            th = np.array([a0, g0])
            for _ in range(2):
                res = minimize(loss, th, method="Nelder-Mead",
                               options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 4000, "maxfev": 8000})
                th = res.x
            runs.append((float(res.fun), res.x))
    val, th = min(runs, key=lambda t: t[0])
    spread = max(v for v, _ in runs) - val
    apart = max(float(np.max(np.abs(t - th))) for v, t in runs if v - val < 1e-4)
    return val, th, spread, apart


def selftest_b():
    rng = np.random.default_rng(181)
    # kappa = 0: I+ does not depend on x and equals the S0 inheritance joint; E over x reproduces S0's E joint
    worst = 0.0
    for a, rho, b in ((0.0, 0.5, 1.0), (-1.0, 0.9, 2.0), (1.0, 0.75, 4.0)):
        x1, x2, w = x_grid(0.4, 12)
        cond = cond_i(a, b, rho, 0.0, 0.4, x1, x2, NODES)
        worst = max(worst, float(np.max(np.abs(cond - joint_i(a, rho, b)[:, None]))))
        x1, x2, w = x_grid(rho * rho, NODES)
        worst = max(worst, float(np.max(np.abs(cond_e(a, b, x1, x2) @ w - joint_i(a, rho, b)))))
    print(f"kappa 0 against S0: max cell difference {worst:.1e}")
    assert worst < TOL, "kappa 0 does not reproduce S0"
    for rho in K_RHO:
        a, b, reach = calibrate(rho)
        if b is None:
            continue
        p = joint_i(a, rho, b)
        assert abs(marginal(p) - P_MARG) < 1e-9 and abs(phi_of(p) - PHI) < 1e-9, "calibration"
        x1, x2, w = x_grid(0.7, 10)
        conv = max(float(np.max(np.abs(cond_i(a, b, rho, k, 0.2, x1, x2) - cond_i(a, b, rho, k, 0.2, x1, x2, NS_CHECK))))
                   for k in KAPPA)
        print(f"rho {rho}: a {a:.4f} b {b:.4f}; inner nodes {NS} vs {NS_CHECK}: max cell change {conv:.1e}")
        assert conv < TOL, "inner quadrature not converged"
    # Monte Carlo, two cells: E[cell], E[cell x1], E[cell x2]
    for rho, kappa, delta in ((0.6, 0.6, 0.4), (0.9, 0.9, 0.1)):
        a, b, _ = calibrate(rho)
        n = 1_000_000
        m = rng.standard_normal(n)
        s = [rho * m + np.sqrt(1 - rho ** 2) * rng.standard_normal(n) for _ in range(2)]
        sh = rng.standard_normal(n)
        c = 1 - delta
        x = [kappa * si + np.sqrt(1 - kappa ** 2) * (np.sqrt(c) * sh + np.sqrt(1 - c) * rng.standard_normal(n))
             for si in s]
        f = [rng.random(n) < sig(a + b * si) for si in s]
        cell = 2 * f[0].astype(int) + f[1].astype(int)
        x1, x2, w = x_grid(x_corr(rho, kappa, delta))
        cond = cond_i(a, b, rho, kappa, delta, x1, x2)
        zmax = 0.0
        for k in range(4):
            for mc_w, q_w in ((1.0, 1.0), (x[0], x1), (x[1], x2)):
                v = (cell == k) * mc_w
                q = float(w @ (cond[k] * q_w))
                zmax = max(zmax, abs(float(v.mean()) - q) / (float(v.std()) / np.sqrt(n)))
        print(f"mc rho {rho} kappa {kappa} delta {delta}: max_z over 12 moments {zmax:.2f}")
        assert zmax < 3, "monte carlo disagrees"
    print("selftest_b OK")


def s0b():
    print(f"C18-S0' (amendment 1); marginal {P_MARG}, I+ sister phi {PHI}; x grid {NX}x{NX} Gauss-Hermite, "
          f"inner {NS}x{NS}")
    print("max = min over (a, g) of the largest |cell difference| over all grid points and cells")
    print("L1  = min over (a, g) of the density-weighted sum over the 4 cells of |difference| (own fit)")
    print("max|x|<=3 = informative only, not in the gate: the same max over grid points with |x1|, |x2| <= 3")
    print("M with b fixed at 0 is the E model, so one fit covers both; M with free b contains I+ (distance 0).")
    ok = {}
    for rho in K_RHO:
        a, b, reach = calibrate(rho)
        if b is None:
            print(f"\nrho {rho}: NOT REACHABLE. I+ sister phi cannot reach {PHI}: limit {phi_limit(rho):.4f} as b -> inf "
                  f"(value at b = 12: {reach:.4f}). No distances for this rho.")
            continue
        ok[rho] = (a, b)
        print(f"\nrho {rho}: a {a:.5f} b {b:.5f}")
    print("\n  rho kappa delta  r_x    res_corr_s|x       max   (a, g)             L1   max|x|<=3  spread_max  par_apart")
    table, worst_spread = {}, 0.0
    for rho, (a, b) in ok.items():
        for kappa in KAPPA:
            for delta in DELTA:
                x1, x2, w = x_grid(x_corr(rho, kappa, delta))
                target = cond_i(a, b, rho, kappa, delta, x1, x2)
                dm, th, spread, apart = best_e(target, x1, x2, w, "max")
                l1, _, spread_l, _ = best_e(target, x1, x2, w, "l1")
                keep = (np.abs(x1) <= 3) & (np.abs(x2) <= 3)
                core = best_e(target[:, keep], x1[keep], x2[keep], w[keep], "max")[0]
                v = s_given_x(rho, kappa, delta)[1]
                res = v[0, 1] / np.sqrt(v[0, 0] * v[1, 1])
                table[(rho, kappa, delta)] = (dm, l1, core)
                worst_spread = max(worst_spread, spread, spread_l)
                print(f"{rho:5.1f} {kappa:5.1f} {delta:5.1f} {x_corr(rho, kappa, delta):6.3f} {res:12.3f} {dm:12.4f}"
                      f"   ({th[0]:6.3f}, {th[1]:6.3f}) {l1:8.4f} {core:11.4f} {spread:11.1e} {apart:10.1e}", flush=True)
    print(f"\nlargest spread of fitted value across the 15 starts: {worst_spread:.1e}")
    print("exact equivalence claimed: none between I+ and E (E sisters are independent given x). "
          f"Smallest max distance found: {min(t[0] for t in table.values()):.4f}")
    trivial = []
    for rho in ok:
        far = all(table[(rho, 0.9, d)][0] > STOP_AT for d in DELTA)
        far_core = all(table[(rho, 0.9, d)][2] > STOP_AT for d in DELTA)
        print(f"stop rule rho {rho}: max distance at kappa 0.9 above {STOP_AT} for every delta: {'yes' if far else 'no'}"
              f" (informative |x|<=3: {'yes' if far_core else 'no'})")
        trivial.append(far)
    if all(trivial):
        print("S0' STOP: TRIVIAL (all calibratable rho); rho 0.3 not evaluable")
    elif not any(trivial):
        print("S0' PASS on the calibratable rho; rho 0.3 not evaluable")
    else:
        print("S0' MIXED across rho: the prereg stop rule does not say how to combine; for review")


# ---------------------------------------------------------------- Check R (ridge), PREREG_C18.md

R_RHO, R_KAPPA = (0.6, 0.75, 0.9), (0.6, 0.9)
R_DELTA = tuple(i / 40 for i in range(39))  # 0 to 0.95 in steps of 0.025
R_TOL = 0.05


def r_cell(job):
    rho, kappa, delta, a, b = job
    x1, x2, w = x_grid(x_corr(rho, kappa, delta))
    target = cond_i(a, b, rho, kappa, delta, x1, x2)
    dm, th, spread, _ = best_e(target, x1, x2, w, "max")
    l1, _, spread_l, _ = best_e(target, x1, x2, w, "l1")
    keep = (np.abs(x1) <= 3) & (np.abs(x2) <= 3)
    core = best_e(target[:, keep], x1[keep], x2[keep], w[keep], "max")[0]
    return rho, kappa, delta, dm, l1, core, th, max(spread, spread_l)


def stage_r():
    from multiprocessing import Pool
    print(f"C18 Check R (ridge); marginal {P_MARG}, I+ sister phi {PHI}; x grid {NX}x{NX}, inner {NS}x{NS}; "
          "metrics as in S0'")
    jobs = []
    for rho in R_RHO:
        a, b, _ = calibrate(rho)
        if b is None:
            print(f"rho {rho}: NOT REACHABLE, phi limit {phi_limit(rho):.4f}")
            continue
        print(f"rho {rho}: a {a:.5f} b {b:.5f}")
        jobs += [(rho, kappa, delta, a, b) for kappa in R_KAPPA for delta in R_DELTA]
    with Pool(6) as pool:
        out = pool.map(r_cell, jobs, chunksize=1)
    print()
    print("  rho kappa  delta       max       L1  max|x|<=3 (informative)   (a, g)")
    for rho, kappa, delta, dm, l1, core, th, _ in out:
        print(f"{rho:5.2f} {kappa:5.1f} {delta:6.3f} {dm:9.4f} {l1:8.4f} {core:11.4f}               ({th[0]:6.3f}, {th[1]:6.3f})")
    print()
    print(f"largest spread of fitted value across the 15 starts: {max(o[7] for o in out):.1e}")
    print()
    print("  rho kappa  argmin  1-rho^2    diff  min_max  L1_at_argmin  | informative |x|<=3: argmin  value")
    verdict = []
    for rho in R_RHO:
        for kappa in R_KAPPA:
            rows = [o for o in out if o[0] == rho and o[1] == kappa]
            if not rows:
                continue
            best = min(rows, key=lambda o: o[3])
            bc = min(rows, key=lambda o: o[5])
            star = 1 - rho * rho
            print(f"{rho:5.2f} {kappa:5.1f} {best[2]:7.3f} {star:8.4f} {best[2] - star:+7.3f} {best[3]:8.4f} {best[4]:13.4f}"
                  f"  |                         {bc[2]:6.3f} {bc[5]:6.4f}")
            if kappa == 0.9:
                verdict.append(abs(best[2] - star) <= R_TOL + 1e-9)
    ok = len(verdict) == len(R_RHO) and all(verdict)
    print()
    print(f"rule: at kappa 0.9 argmin of max distance within +/- {R_TOL} of 1 - rho^2 for all three rho: "
          f"{sum(verdict)} of {len(verdict)}")
    print("CHECK R", "CONFIRMED" if ok else "NOT CONFIRMED")


# ---------------------------------------------------------------- S1 (PREREG_C18 amendments 2 and 3)
# Pair likelihood P(f1, f2 | x1, x2): s integrated out given x (the S0' conditional normal, written in the sum /
# difference basis). M: specimen fixed intercepts a_j, b, g, rho; kappa is a known design input (amendment 3);
# r_x is estimated from the x pairs. I+ is M with g = 0. LR for g = 0 against chi2(1).

S_RHO = 0.75
S_N, S_K, S_KAPPA = (500, 1250, 2500), (3, 6), (0.3, 0.6, 0.9)
S_SD_SPEC, S_SIMS, S_MIS = 0.5, 500, 0.15
NQ, W_CUT = 15, 1e-10
LEVEL, TYPE1_MAX, POWER_MIN = 0.05, 0.06, 0.8
BOOT = {"n": 1250, "k": 3, "kappa": 0.9, "delta": 0.2, "sims": 100, "B": 199}


def s_nodes(n=NQ):
    z, w = nodes(n)
    e1, e2, ww = np.repeat(z, n), np.tile(z, n), np.outer(w, w).ravel()
    keep = ww > W_CUT
    return e1[keep], e2[keep], ww[keep] / ww[keep].sum()


def rho_bounds(r, kappa):
    """rho for which s | x has non-negative variances at this r_x and assumed kappa."""
    lo = max(0.0, 1 - (1 - r) / kappa ** 2)
    hi = min(0.999 ** 2, (1 + r) / kappa ** 2 - 1)
    lo = min(lo, hi)
    return float(np.sqrt(lo)), float(np.sqrt(max(hi, 0.0)))


class Pairs:
    """One simulated or observed set: fates f (n x 2), standardised exposures x (n x 2), specimen index."""

    def __init__(self, f, x, spec, k, r=None):
        if r is None:
            x = (x - x.mean()) / x.std()
            r = float(np.clip(np.mean(x[:, 0] * x[:, 1]), -0.999, 0.999))
        self.f, self.x, self.spec, self.k, self.r = f, x, spec, k, r
        self.sgn = 2.0 * f - 1.0


def moments(rho, r, kappa):
    """Sum / difference components of s | x: mean factors, their rho derivatives, node scales and derivatives."""
    out = []
    for sign in (1.0, -1.0):
        lam, mu, dlam = 1 + sign * rho * rho, 1 + sign * r, sign * 2 * rho
        v = lam - kappa ** 2 * lam ** 2 / mu
        dv = dlam * (1 - 2 * kappa ** 2 * lam / mu)
        sd = np.sqrt(max(v, 1e-12) / 2)
        out.append((kappa * lam / mu, kappa * dlam / mu, sd, dv / (4 * sd)))
    return out


def loglik(th, d, kappa, quad, free_g, grad=True):
    """Log likelihood and gradient. th = a_1..a_k, b, (g,) rho."""
    from scipy.special import expit
    e1, e2, w = quad
    k = d.k
    a, b = th[:k], th[k]
    g = th[k + 1] if free_g else 0.0
    rho = th[-1]
    (cp, dcp, sdp, dsdp), (cm, dcm, sdm, dsdm) = moments(rho, d.r, kappa)
    x1, x2 = d.x[:, 0], d.x[:, 1]
    plus, minus = (x1 + x2) / 2, (x1 - x2) / 2
    s1 = (cp * plus + cm * minus)[:, None] + (sdp * e1 + sdm * e2)[None, :]
    s2 = (cp * plus - cm * minus)[:, None] + (sdp * e1 - sdm * e2)[None, :]
    q1 = expit(d.sgn[:, :1] * ((a[d.spec] + g * x1)[:, None] + b * s1))
    q2 = expit(d.sgn[:, 1:] * ((a[d.spec] + g * x2)[:, None] + b * s2))
    joint = q1 * q2 * w[None, :]
    lik = np.maximum(joint.sum(axis=1), 1e-300)
    value = float(np.log(lik).sum())
    if not grad:
        return value
    post = joint / lik[:, None]
    u1 = post * (d.sgn[:, :1] * (1 - q1))
    u2 = post * (d.sgn[:, 1:] * (1 - q2))
    r1, r2 = u1.sum(axis=1), u2.sum(axis=1)
    ga = np.bincount(d.spec, weights=r1 + r2, minlength=k)
    gb = float((u1 * s1).sum() + (u2 * s2).sum())
    ds1 = (dcp * plus + dcm * minus)[:, None] + (dsdp * e1 + dsdm * e2)[None, :]
    ds2 = (dcp * plus - dcm * minus)[:, None] + (dsdp * e1 - dsdm * e2)[None, :]
    gr = float(b * ((u1 * ds1).sum() + (u2 * ds2).sum()))
    tail = [gb] + ([float(r1 @ x1 + r2 @ x2)] if free_g else []) + [gr]
    return value, np.concatenate([ga, tail])


def fit(d, kappa, quad, free_g, start):
    from scipy.optimize import minimize
    lo, hi = rho_bounds(d.r, kappa)
    bounds = [(-20.0, 20.0)] * d.k + [(-15.0, 15.0)] + ([(-20.0, 20.0)] if free_g else []) + [(lo, hi)]
    start = np.array([min(max(t, l), h) for t, (l, h) in zip(start, bounds)])
    n = len(d.spec)

    def loss(th):
        v, gv = loglik(th, d, kappa, quad, free_g)
        return -v / n, -gv / n

    res = minimize(loss, start, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 500, "maxcor": 20})
    return -float(res.fun) * n, res.x


def lr_test(d, kappa, quad):
    """(LR, null theta, alternative theta). Null from two starts; alternative from the null solution, from a
    surroundings-heavy point, from a point with a negative inheritance slope and from an inheritance-heavy point
    with high rho (further modes there)."""
    a0 = [-1.2] * d.k
    null = max((fit(d, kappa, quad, False, a0 + s) for s in ([1.5, 0.75], [0.7, 0.4])), key=lambda t: t[0])
    th = null[1]
    base, b, rho = list(th[:d.k]), th[d.k], th[-1]
    starts = (base + [b, 0.0, rho], base + [0.7, 1.2, 0.75], base + [-1.5, 3.0, 0.75], base + [3.0, 0.5, 0.9])
    alt = max((fit(d, kappa, quad, True, s) for s in starts), key=lambda t: t[0])
    return 2 * (alt[0] - null[0]), null[1], alt[1]


def marg_logistic(a, sd):
    z, w = nodes(NODES)
    return float(w @ sig(a + sd * z))


def calib_e(r):
    """(a, g) of pure E with marginal P_MARG and sister phi PHI at exposure correlation r; None if not reachable."""
    def a_of(g):
        return bisect(lambda a: marg_logistic(a, g), -80.0, 40.0, P_MARG)

    def phi(g):
        x1, x2, w = x_grid(r, NODES)
        return phi_of(cond_e(a_of(g), g, x1, x2) @ w)

    if phi_limit(np.sqrt(r)) < PHI:  # the g -> inf limit (a threshold on x), exact
        return None
    g = bisect(phi, 0.0, 30.0, PHI)
    return a_of(g), g


def truth(kappa, delta):
    """Generator settings: I+ (a, b, g = 0) and M (b of I+, g of the E calibration, a reset to the marginal)."""
    a, b, _ = calibrate(S_RHO)
    e = calib_e(x_corr(S_RHO, kappa, delta))
    m = None
    if e is not None:
        g = e[1]
        sd = np.sqrt(b * b + g * g + 2 * b * g * kappa)
        m = (bisect(lambda t: marg_logistic(t, sd), -80.0, 40.0, P_MARG), b, g)
    return (a, b, 0.0), m


def simulate(rng, n, k, kappa, delta, par):
    a, b, g = par
    spec = np.repeat(np.arange(k), [len(c) for c in np.array_split(np.arange(n), k)])
    u = rng.normal(0.0, S_SD_SPEC, k)
    sm = rng.standard_normal(n)[:, None]
    s = S_RHO * sm + np.sqrt(1 - S_RHO ** 2) * rng.standard_normal((n, 2))
    c = 1 - delta
    z = np.sqrt(c) * rng.standard_normal(n)[:, None] + np.sqrt(delta) * rng.standard_normal((n, 2))
    x = kappa * s + np.sqrt(1 - kappa ** 2) * z
    f = (rng.random((n, 2)) < sig(a + u[spec][:, None] + b * s + g * x)).astype(float)
    return Pairs(f, x, spec, k)


def assumed(kappa):
    return {"true": kappa, "low": round(max(0.0, kappa - S_MIS), 4), "high": round(min(0.95, kappa + S_MIS), 4)}


def s1_sim(job):
    n, k, kappa, delta, i, pars = job
    quad = s_nodes()
    out = {}
    for t, (name, par) in enumerate(zip(("null", "M"), pars)):
        if par is None:
            continue
        rng = np.random.default_rng([18, 1, n, k, round(kappa * 100), round(delta * 100), t, i])
        d = simulate(rng, n, k, kappa, delta, par)
        for label, ka in assumed(kappa).items():
            lr, th0, th1 = lr_test(d, ka, quad)
            lo, hi = rho_bounds(d.r, ka)
            out[f"{name}_{label}"] = (float(lr), float(th1[k + 1]), float(th1[-1]),
                                      bool(min(th1[-1] - lo, hi - th1[-1]) < 1e-5))
    return out


def pool_map(fn, jobs, workers):
    if workers == 1:
        return [fn(j) for j in jobs]
    from multiprocessing import Pool
    with Pool(workers) as pool:
        return pool.map(fn, jobs, chunksize=1)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh)


def s1_cell(n, k, kappa, delta, sims, workers, path):
    t0 = time.time()
    pars = truth(kappa, delta)
    rows = pool_map(s1_sim, [(n, k, kappa, delta, i, pars) for i in range(sims)], workers)
    res = {key: {"lr": [r[key][0] for r in rows], "g": [r[key][1] for r in rows], "rho": [r[key][2] for r in rows],
                 "rho_at_bound": [r[key][3] for r in rows]} for key in rows[0]}
    write_json(path, {"n": n, "k": k, "kappa": kappa, "delta": delta, "sims": sims, "r_x": x_corr(S_RHO, kappa, delta),
                      "assumed_kappa": assumed(kappa), "truth_null": pars[0], "truth_M": pars[1],
                      "evaluable_M": pars[1] is not None, "res": res})
    print(f"cell n {n} k {k} kappa {kappa} delta {delta}: {sims} sims, {time.time() - t0:.0f} s -> {path}")


def s1_boot_sim(job):
    """One null set: observed LR, then B sets drawn from the fitted I+ with the same exposures and specimens."""
    i, B = job
    n, k, kappa, delta = (BOOT[t] for t in ("n", "k", "kappa", "delta"))
    quad = s_nodes()
    rng = np.random.default_rng([18, 2, i])
    d = simulate(rng, n, k, kappa, delta, truth(kappa, delta)[0])
    lr, th0, _ = lr_test(d, kappa, quad)
    a, b, rho = th0[:k], th0[k], th0[-1]
    (cp, _, sdp, _), (cm, _, sdm, _) = moments(rho, d.r, kappa)
    plus, minus = (d.x[:, 0] + d.x[:, 1]) / 2, (d.x[:, 0] - d.x[:, 1]) / 2
    mean = np.column_stack([cp * plus + cm * minus, cp * plus - cm * minus])
    stats = []
    for _ in range(B):
        e = rng.standard_normal((n, 2))
        s = mean + np.column_stack([sdp * e[:, 0] + sdm * e[:, 1], sdp * e[:, 0] - sdm * e[:, 1]])
        f = (rng.random((n, 2)) < sig(a[d.spec][:, None] + b * s)).astype(float)
        stats.append(float(lr_test(Pairs(f, d.x, d.spec, k, r=d.r), kappa, quad)[0]))
    p = (1 + sum(t >= lr for t in stats)) / (B + 1)
    return {"i": i, "lr": float(lr), "p": p, "boot_q95": float(np.quantile(stats, 0.95))}


def s1_boot(start, count, workers, path, B=None):
    t0 = time.time()
    B = B or BOOT["B"]
    rows = pool_map(s1_boot_sim, [(i, B) for i in range(start, start + count)], workers)
    write_json(path, {**BOOT, "B": B, "rows": rows})
    print(f"bootstrap sims {start}..{start + count - 1}, B {B}: {time.time() - t0:.0f} s -> {path}")


def wilson(x, n, z=1.959964):
    p = x / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(c - h), float(c + h)


def rate(lr, crit):
    x = int(np.sum(np.asarray(lr) > crit))
    lo, hi = wilson(x, len(lr))
    return x / len(lr), lo, hi


def s1_report(folder):
    from scipy.stats import chi2
    crit = float(chi2.isf(LEVEL, 1))
    cells_, boot = {}, []
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(folder, name), encoding="utf-8") as fh:
            o = json.load(fh)
        if "rows" in o:
            boot += o["rows"]
        else:
            cells_[(o["n"], o["k"], o["kappa"], o["delta"])] = o
    want = [(n, k, ka, de) for n in S_N for k in S_K for ka in S_KAPPA for de in DELTA]
    missing = [w for w in want if w not in cells_ or cells_[w]["sims"] != S_SIMS]
    print(f"C18-S1 (amendments 2 and 3); rho {S_RHO}; LR chi2(1) critical {crit:.4f} at {LEVEL}; "
          f"{len(want) - len(missing)} of {len(want)} cells complete; nodes {NQ} per dimension")
    print("kappa is a KNOWN design input: every power below is an UPPER BOUND.")
    if missing:
        print("MISSING cells:", missing)
    summary = {}
    for label in ("true", "low", "high"):
        title = {"true": "assumed kappa = truth", "low": f"misspecified: assumed kappa = truth - {S_MIS}",
                 "high": f"misspecified: assumed kappa = min(truth + {S_MIS}, 0.95)"}[label]
        print(f"\n== {title}")
        print("    n k kappa delta k_fit | type I   Wilson95         over  crit_cal | power(chi2) Wilson95        "
              "power used  Wilson95        read at | rho@bound null/M")
        for key in want:
            if key not in cells_:
                continue
            o = cells_[key]
            null = o["res"][f"null_{label}"]
            t1, lo, hi = rate(null["lr"], crit)
            cal = float(np.quantile(null["lr"], 1 - LEVEL))
            over = t1 > TYPE1_MAX
            line = (f"{key[0]:5d} {key[1]} {key[2]:5.1f} {key[3]:5.1f} {o['assumed_kappa'][label]:5.2f} | {t1:6.3f} "
                    f"[{lo:.3f}, {hi:.3f}] {'YES' if over else 'no ':>4} {cal:9.3f} | ")
            bound = f"{np.mean(null['rho_at_bound']):.2f}"
            if o["evaluable_M"]:
                m = o["res"][f"M_{label}"]
                p0 = rate(m["lr"], crit)
                use = rate(m["lr"], cal) if over else p0
                line += (f"{p0[0]:11.3f} [{p0[1]:.3f}, {p0[2]:.3f}] {use[0]:10.3f} [{use[1]:.3f}, {use[2]:.3f}] "
                         f"{'calibrated' if over else 'chi2':>10} | {bound}/{np.mean(m['rho_at_bound']):.2f}")
                summary[(label,) + key] = (t1, hi, use)
            else:
                line += f"{'not evaluable (g cannot reach phi ' + str(PHI) + ')':>60} | {bound}/-"
                summary[(label,) + key] = (t1, hi, None)
            print(line)
    print("\n== readout per (n, k, kappa): minimal delta with power >= 0.8 (upper bound, kappa known); dip at 0.4")
    print("    n k kappa | min delta (true)  power by delta 0/0.1/0.2/0.4/0.8      dip at 0.4 | min delta low / high")
    for n in S_N:
        for k in S_K:
            for ka in S_KAPPA:
                mins, pw = {}, []
                for label in ("true", "low", "high"):
                    got = [(de, summary.get((label, n, k, ka, de), (0, 0, None))[2]) for de in DELTA]
                    hit = [de for de, u in got if u is not None and u[0] >= POWER_MIN]
                    mins[label] = f"{hit[0]}" if hit else "none"
                    if label == "true":
                        pw = [None if u is None else u[0] for _, u in got]
                around = [v for v in (pw[2], pw[4]) if v is not None]
                if pw[3] is None or not around:
                    dip = "n/a"
                elif pw[4] is None:
                    dip = "yes (below 0.2; 0.8 n/a)" if pw[3] < pw[2] else "no (above 0.2; 0.8 n/a)"
                else:
                    dip = "yes" if pw[3] < min(around) else "no"
                shown = "/".join("n.e." if v is None else f"{v:.3f}" for v in pw)
                print(f"{n:5d} {k} {ka:5.1f} | {mins['true']:>16}  {shown:42s} {dip:10s} | {mins['low']} / {mins['high']}")
    for label in ("true", "low", "high"):
        vals = [(v[0], v[1], key[1:]) for key, v in summary.items() if key[0] == label]
        if vals:
            worst = max(vals)
            print(f"\ntype I, assumed kappa {label}: {sum(v[0] > TYPE1_MAX for v in vals)} of {len(vals)} cells above "
                  f"{TYPE1_MAX}; {sum(v[1] > TYPE1_MAX for v in vals)} with Wilson upper bound above; largest "
                  f"{worst[0]:.3f} (upper {worst[1]:.3f}) at n, k, kappa, delta {worst[2]}")
    if boot:
        x = sum(r["p"] <= LEVEL for r in boot)
        lo, hi = wilson(x, len(boot))
        ok = len(boot) == BOOT["sims"] and x / len(boot) <= TYPE1_MAX
        print(f"\nbootstrap null check {BOOT}: rejected {x} of {len(boot)} = {x / len(boot):.3f} "
              f"[{lo:.3f}, {hi:.3f}]; required <= {TYPE1_MAX}: {'PASS' if ok else 'FAIL'}")
        print(f"same sets against chi2(1): {np.mean([r['lr'] > crit for r in boot]):.3f}; "
              f"median bootstrap 95% point {np.median([r['boot_q95'] for r in boot]):.3f}")
    else:
        print("\nbootstrap null check: no result files")


def selftest_s1():
    quad, fine = s_nodes(), s_nodes(40)
    # likelihood against the S0' conditional (independent construction: eigendecomposition, 60 nodes)
    kappa, delta = 0.6, 0.4
    par = truth(kappa, delta)[0]
    d = simulate(np.random.default_rng(7), 60, 3, kappa, delta, par)
    r = x_corr(S_RHO, kappa, delta)
    d = Pairs(d.f, d.x, d.spec, 3, r=r)
    cond = cond_i(par[0], par[1], S_RHO, kappa, delta, d.x[:, 0], d.x[:, 1])
    idx = (2 * d.f[:, 0] + d.f[:, 1]).astype(int)
    ref = float(np.log(cond[idx, np.arange(60)]).sum())
    th = np.array([par[0]] * 3 + [par[1], S_RHO])
    got = loglik(th, d, kappa, quad, False, grad=False)
    print(f"likelihood against S0' conditional, 60 pairs: difference {abs(got - ref):.1e}")
    assert abs(got - ref) < 1e-4, "pair likelihood differs from S0' code"
    for kappa, delta, th in ((0.6, 0.4, [-1.0, -1.4, -0.9, 1.5, 1.3, 0.75]), (0.9, 0.1, [-2.0, -1.5, -1.8, 4.0, 3.0, 0.8])):
        d = simulate(np.random.default_rng(8), 2500, 3, kappa, delta, truth(kappa, delta)[0])
        th = np.array(th)
        th[-1] = np.clip(th[-1], *rho_bounds(d.r, kappa))
        conv = abs(loglik(th, d, kappa, quad, True, grad=False) - loglik(th, d, kappa, fine, True, grad=False))
        lo, hi = rho_bounds(d.r, kappa)
        th[-1] = np.clip(th[-1], lo + 1e-3, hi - 1e-3)
        _, gv = loglik(th, d, kappa, quad, True)
        num = np.array([(loglik(th + h, d, kappa, quad, True, grad=False)
                         - loglik(th - h, d, kappa, quad, True, grad=False)) / 2e-6 for h in np.eye(len(th)) * 1e-6])
        err = float(np.max(np.abs(gv - num) / (1 + np.abs(num))))
        print(f"kappa {kappa} delta {delta}: nodes {NQ} vs 40 loglik change (n 2500, b {th[3]}) {conv:.1e}; "
              f"gradient relative error {err:.1e}")
        assert conv < 0.05 and err < 1e-4, "quadrature or gradient"
    # generator settings
    for kappa, delta in ((0.3, 0.8), (0.6, 0.4), (0.9, 0.0)):
        null, m = truth(kappa, delta)
        if kappa == 0.3 and delta == 0.8:
            assert m is None, "kappa 0.3 delta 0.8 must be not evaluable"
            continue
        rng = np.random.default_rng(9)
        n = 1_000_000
        s = rng.standard_normal(n)
        x = kappa * s + np.sqrt(1 - kappa ** 2) * rng.standard_normal(n)
        p = float(sig(m[0] + m[1] * s + m[2] * x).mean())
        print(f"M kappa {kappa} delta {delta}: a {m[0]:.4f} b {m[1]:.4f} g {m[2]:.4f}; marginal {p:.4f}")
        assert abs(p - P_MARG) < 2e-3, "M marginal"
    # fits: LR >= 0, further starts find nothing better
    kappa, delta = 0.6, 0.4
    pars = truth(kappa, delta)
    worst_gain, rng = 0.0, np.random.default_rng(10)
    for par in pars:
        for _ in range(3):
            d = simulate(rng, 500, 3, kappa, delta, par)
            lr, th0, th1 = lr_test(d, kappa, quad)
            n1 = loglik(th0, d, kappa, quad, False, grad=False)
            a1 = loglik(th1, d, kappa, quad, True, grad=False)
            for _s in range(6):
                a = list(rng.uniform(-3, 0, 3))
                more0 = fit(d, kappa, quad, False, a + [rng.uniform(0, 4), rng.uniform(0, 1)])[0]
                more1 = fit(d, kappa, quad, True, a + [rng.uniform(-1, 4), rng.uniform(-1, 4), rng.uniform(0, 1)])[0]
                worst_gain = max(worst_gain, more0 - n1, more1 - a1)
            assert lr > -1e-5, "LR below zero"
    print(f"6 random extra starts on 6 sets: largest log likelihood gain {worst_gain:.1e}")
    assert worst_gain < 0.01, "optimiser misses a better optimum"
    # a small cell
    t0 = time.time()
    sims = 30
    rows = [s1_sim((500, 3, kappa, delta, i, pars)) for i in range(sims)]
    lr0 = np.array([r["null_true"][0] for r in rows])
    lr1 = np.array([r["M_true"][0] for r in rows])
    allr = [v[0] for r in rows for v in r.values()]
    t1, power = float(np.mean(lr0 > 3.8415)), float(np.mean(lr1 > 3.8415))
    print(f"small cell n 500 k 3 kappa {kappa} delta {delta}, {sims} sims: smallest LR {min(allr):.1e}; type I {t1:.3f}; "
          f"power {power:.3f}; mean null LR {lr0.mean():.2f}; {(time.time() - t0) / sims:.2f} s per sim")
    assert min(allr) > -1e-5, "LR below zero"
    assert t1 <= 0.2 and 0.3 < lr0.mean() < 2.2, "null far from chi2(1)"
    # bootstrap path runs
    row = s1_boot_sim((0, 3))
    assert 0 < row["p"] <= 1
    print("selftest_s1 OK")


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    simple = {"selftest": selftest, "s0": s0, "selftest_b": selftest_b, "s0b": s0b, "r": stage_r,
              "selftest_s1": selftest_s1}
    if mode == "s1":  # s1 n k kappa delta out.json [sims] [workers]
        s1_cell(int(args[0]), int(args[1]), float(args[2]), float(args[3]), int(args[5]) if len(args) > 5 else S_SIMS,
                int(args[6]) if len(args) > 6 else 4, args[4])
    elif mode == "s1boot":  # s1boot start count out.json [workers] [B]
        s1_boot(int(args[0]), int(args[1]), int(args[3]) if len(args) > 3 else 4, args[2],
                int(args[4]) if len(args) > 4 else None)
    elif mode == "s1report":  # s1report folder
        s1_report(args[0])
    else:
        simple[mode]()
