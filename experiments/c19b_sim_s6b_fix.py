"""C19 S6B optimiser re-check (variant of c19b_sim.py; the original is not edited). Synthetic only, no data.

Spec (fixed in advance, 2026-12-14): rerun the S6B design (tree a and b x G0..G3, kappa 0.6, 1250 trees, 2 parts x 100 sims,
same seeds as the original) with ONE change: the combined fit uses the nested (constant sister share) model's optimum as a
mandatory starting point, plus a fallback: if the combined final log-likelihood is below the nested optimum, keep the
nested-optimum-embedded parameters (m_c = m_hat, m_d = 0).
Violation = combined multi-start optimum (before the fallback) has total log-lik below the nested optimum by more than 1e-6.
Gate: zero violations > 1e-6; over both shapes and G1-G3: |bias| <= 0.02, coverage in [0.90, 0.98], SD <= 0.05, failures <= 5%.

Usage: python -I experiments/c19b_sim_s6b_fix.py sim SHAPE KAPPA PART NSIMS OUT.json M cd FORM GEN
       python -I experiments/c19b_sim_s6b_fix.py report DIR OUT.json
"""
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c19b_sim as B  # noqa: E402

TOL = 1e-6


def nested_opt(x, d, pw):
    """Constant-m (nested) optimum, same optimiser settings as B.fit_free_m. Returns (best_result, nll_total at optimum)."""
    n = len(x)
    f = lambda t: B.nll_total((t[0], t[1], t[2], B.expit(t[3])), x, d, pw) / n
    best = None
    for s0 in B.STARTS4:
        r = minimize(f, s0, method="L-BFGS-B", bounds=B.BOUNDS4, options=dict(ftol=1e-13, gtol=1e-9, maxiter=400))
        if np.isfinite(r.fun) and r.fun < 1e11 and (best is None or r.fun < best.fun):
            best = r
    return best


def fit_cd_fix(x, d, power):
    n = len(x)

    def f(t):
        mc, md = B.split_cd(t[3], t[4])
        return B.nll_total((t[0], t[1], t[2], mc, md, math.exp(t[5])), x, d, power) / n

    nan = float("nan")
    nest = nested_opt(x, d, power)
    if nest is None:
        return dict(kappa=nan, rho=nan, L=nan, mc_hat=nan, md_hat=nan, Ls_hat=nan, se=nan, fail=True, reason="no finite fit",
                    violation=False, fallback=False, ll_gap=nan)
    m_n = B.expit(nest.x[3])
    nll_nested = nest.fun * n
    # nested optimum embedded in the combined softmax parametrisation (md at its lower bound -9); mandatory start
    a_n = float(np.clip(math.log(m_n * (1 + math.exp(-9.0)) / (1 - m_n)), -9.0, 4.0))
    starts = list(B.STARTS6) + [(nest.x[0], nest.x[1], nest.x[2], a_n, -9.0, 0.0)]
    best = None
    for s0 in starts:
        r = minimize(f, s0, method="L-BFGS-B", bounds=B.BOUNDS6, options=dict(ftol=1e-13, gtol=1e-9, maxiter=500))
        if np.isfinite(r.fun) and r.fun < 1e11 and (best is None or r.fun < best.fun):
            best = r
    gap = (best.fun * n - nll_nested) if best is not None else nan  # > 0 means combined optimum is worse than nested
    violation = bool(best is None or gap > TOL)
    fallback = violation
    if fallback:
        th = np.array([nest.x[0], nest.x[1], nest.x[2], a_n, -9.0, 0.0])
        mc, md = float(m_n), 0.0  # exact nested parameters (m_c = m_hat, m_d = 0)
        L_s = 1.0
    else:
        th = best.x
        mc, md = B.split_cd(th[3], th[4])
        L_s = math.exp(th[5])
    out = dict(kappa=float(th[0]), rho=float(th[1]), L=float(th[2]), mc_hat=float(mc), md_hat=float(md), Ls_hat=float(L_s), se=nan,
               fail=False, reason="", violation=violation, fallback=fallback, ll_gap=float(gap))
    if not fallback and not best.success and best.status != 0:
        out.update(fail=True, reason="not converged")
    if any(abs(th[i] - lo) < 1e-6 or abs(th[i] - hi) < 1e-6 for i, (lo, hi) in enumerate(B.BOUNDS[:3])):
        out.update(fail=True, reason="at bound")
        return out
    pt = np.array([th[0], th[1], th[2], mc, md, L_s])
    hs = np.array([2e-3, 2e-3, 5e-3, 1e-2, 1e-2, 0.05 * L_s])
    lsb = False if fallback else (abs(th[5] - B.BOUNDS6[5][0]) < 1e-6 or abs(th[5] - B.BOUNDS6[5][1]) < 1e-6)
    free = [0, 1, 2] + [i for i, bad in ((3, mc < 1e-3), (4, md < 1e-3), (5, lsb or fallback)) if not bad]

    def fsub(u):
        t = pt.copy()
        t[free] = u
        return B.nll_total(t, x, d, power)

    H = B.num_hessian(fsub, pt[free], h=hs[free])
    out["free"] = free
    try:
        np.linalg.cholesky(H)
        out["se"] = float(np.sqrt(np.linalg.inv(H)[0, 0]))
    except np.linalg.LinAlgError:
        out.update(fail=True, reason="Hessian not PD")
    return out


def run_sims_fix(shape, kappa, part, nsims, m=0.0, form=None, base=None):
    pw = B.powers(shape)
    out = []
    for i in range(nsims):  # seed formula identical to B.run_sims
        seed = (base if base is not None else 20261206) + 100000 * part + 1000 * int(round(kappa * 10)) + i + (7 if shape == "b" else 0) * 10 ** 7
        x, d = B.simulate(shape, kappa, np.random.default_rng(seed), m=m, form=form)
        r = fit_cd_fix(x, d, pw)
        r["seed"] = seed
        out.append(r)
    return out


def report(dirpath, outjson, s1b_dir="experiments/results_c19/s1b", orig_dir="experiments/results_c19/s6b"):
    cells = {}
    for f in sorted(os.listdir(dirpath)):
        if f.startswith("s6b_fix_") and f.endswith(".json"):
            js = json.load(open(os.path.join(dirpath, f)))
            cells.setdefault((js["shape"], js["gen"]), []).extend(js["rows"])
    res, ok_all, complete = {}, True, True
    for g in ("G0", "G1", "G2", "G3"):
        for sh in ("a", "b"):
            rr = cells.get((sh, g))
            if not rr:
                complete = False
                continue
            c = B.cell_stats(rr, 0.6)
            viol = int(sum(r["violation"] for r in rr))
            fb = int(sum(r["fallback"] for r in rr))
            c.update(violations_gt_1e6=viol, fallback_used=fb, violations_after_fallback=0, gated=g != "G0")
            c["pass"] = bool(abs(c["bias"]) <= 0.02 and 0.90 <= c["cover"] <= 0.98 and c["sd"] <= 0.05 and c["fail_rate"] <= 0.05 and viol == 0)
            c["pass_ignoring_violations"] = bool(abs(c["bias"]) <= 0.02 and 0.90 <= c["cover"] <= 0.98 and c["sd"] <= 0.05 and c["fail_rate"] <= 0.05)
            if g != "G0":
                complete &= c["n"] >= 200
                ok_all &= c["pass"]
            res[f"{sh}_{g}"] = c
    gated = [v for k, v in res.items() if not k.endswith("G0")]
    verdict = "PASS" if (complete and len(gated) == 6 and ok_all) else ("STOP" if complete and len(gated) == 6 else "incomplete")
    verdict_novio = "PASS" if (complete and len(gated) == 6 and all(v["pass_ignoring_violations"] for v in gated)) else "STOP"
    summary = dict(description="C19 S6B optimiser re-check: combined sister-term fit with the nested optimum as mandatory start plus fallback; synthetic; kappa 0.6; 1250 trees; 200 sims per cell",
                   cells=res, verdict=verdict, verdict_ignoring_violation_criterion=verdict_novio,
                   total_violations_gt_1e6=int(sum(v["violations_gt_1e6"] for v in res.values())),
                   total_fallbacks=int(sum(v["fallback_used"] for v in res.values())),
                   note="violation = multi-start combined optimum (before fallback) below nested optimum by > 1e-6 in total log-lik; after fallback it is zero by construction")
    os.makedirs(os.path.dirname(os.path.abspath(outjson)), exist_ok=True)
    json.dump(summary, open(outjson, "w"), indent=1)
    for k, c in res.items():
        print(f"{k}: sims {c['n']}, fail {c['fail_rate']:.3f}, SD {c['sd']:.4f}, bias {c['bias']:+.4f}, cover {c['cover']:.3f}, "
              f"violations {c['violations_gt_1e6']}, fallbacks {c['fallback_used']}, pass {c['pass']}")
    print("VERDICT", verdict, "| ignoring violation criterion:", verdict_novio)
    return summary


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "sim":
        shape, kappa, part, nsims, out = sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
        m = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
        form = sys.argv[9] if len(sys.argv) > 9 and sys.argv[9] != "-" else None
        gen = sys.argv[10] if len(sys.argv) > 10 else None
        t0 = time.time()
        rows = run_sims_fix(shape, kappa, part, nsims, m=m, form=form)
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        json.dump(dict(shape=shape, kappa=kappa, m=m, gen=gen, form=form, part=part, ntrees=B.NTREES, rows=rows, seconds=time.time() - t0), open(out, "w"))
        print(f"{out}: {len(rows)} sims, {sum(r['fail'] for r in rows)} failures, {sum(r['violation'] for r in rows)} violations, {time.time() - t0:.0f} s")
    if mode == "report":
        report(sys.argv[2], sys.argv[3])
