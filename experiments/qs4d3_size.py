"""QS4-D3-P1: does the frozen T3 early-state prediction rank reprogramming success beyond early clone growth?
TRAIN ONLY (EXPERIMENT_LOG "## QS4-D3-P1"). The clone table is read only through c7s5_reprog._table
(partitions.train_only) and day-3 expression only through c7s5_reprog.features. Outputs are summaries only.

    python -I qs4d3_size.py selftest   # toy, no data
    python -I qs4d3_size.py s1         # spread and size reliability (clone table only)
    python -I qs4d3_size.py train      # frozen T3 check, partial rho, growth-proxy null, power
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import power  # noqa: E402

OUT = os.path.join(HERE, "results_qs4")
SEL = os.path.join(HERE, "selection", "C8-S1c.json")
C_T3 = 0.01
N_T3 = 227
TOL = 0.01
B_RHO = 0.59  # T3 on B (C8-S2 T3 result)
# projected C units: T3's 105 B units scaled by registry clone counts C / B (no C row read)
N_C = int(round(105 * 1634 / 1647))
FISHER_SD = float(np.sqrt(1.06))
B_GRID = np.arange(0, 6.0001, 0.25)
BOOT = 2000


# ---------------- statistic ----------------
def _resid(y, x):
    X = np.c_[np.ones(len(x)), x]
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def partial_spearman(p, y, s):
    rp, ry, rs = rankdata(p), rankdata(y), rankdata(s)
    a, b = _resid(rp, rs), _resid(ry, rs)
    d = np.sqrt((a * a).sum() * (b * b).sum())
    tiny = 1e-9 * len(rp) ** 3  # residual variance at rounding level: no information left
    return float((a * b).sum() / d) if (a * a).sum() > tiny and (b * b).sum() > tiny else 0.0


def boot_ci(fn, n, rng, reps=BOOT):
    vals = []
    for _ in range(reps):
        i = rng.integers(0, n, n)
        vals.append(fn(i))
    vals = np.array(vals, float)
    vals = vals[np.isfinite(vals)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def pct(x):
    return {str(q): float(np.percentile(x, q)) for q in (5, 25, 50, 75, 95)}


# ---------------- synthetic arms ----------------
def _sig(z):
    return 1 / (1 + np.exp(-z))


def sim(n_late, R, a, b, rng, arm="N2", c=1.0):
    """One replicate on the real late counts. Returns (prediction, fraction, observed size).
    c = the prediction's correlation with latent growth under the growth-only null."""
    n = len(n_late)
    g = rng.standard_normal(n)
    if arm == "N1":
        s = g
    else:
        s = np.sqrt(R) * g + np.sqrt(1 - R) * rng.standard_normal(n)
    z = a + b * g
    if arm == "planted":
        x = rng.standard_normal(n)
        z = z + x
        p = x + c * g + np.sqrt(1 - c * c) * rng.standard_normal(n)
    elif arm == "N1":
        p = g + rng.standard_normal(n)
    else:
        p = c * g + np.sqrt(1 - c * c) * rng.standard_normal(n)
    frac = rng.binomial(n_late, _sig(z)) / n_late
    return p, frac, s


def _solve_a(b, target_mean, rng):
    g = rng.standard_normal(20000)
    lo, hi = -10.0, 10.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if _sig(mid + b * g).mean() < target_mean:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def calibrate(n_late, R, target_rho, target_mean, rng, reps=100):
    """Smallest b on the grid whose mean simulated rho(s*, fraction) reaches target_rho (N2 calibration)."""
    if target_rho <= 0:
        return 0.0, _solve_a(0.0, target_mean, rng), []
    trace = []
    for b in B_GRID:
        a = _solve_a(b, target_mean, rng)
        m = float(np.mean([spearmanr(s, f).statistic for p, f, s in (sim(n_late, R, a, b, rng) for _ in range(reps))]))
        trace.append([float(b), m])
        if m >= target_rho:
            return float(b), a, trace
    return None, None, trace


def null_dist(n_late, R, a, b, rng, arm, reps, c=1.0):
    out = []
    for _ in range(reps):
        p, f, s = sim(n_late, R, a, b, rng, arm, c)
        out.append(partial_spearman(p, f, s))
    return np.array(out)


def fisher_cut(n):
    return power.z_crit(0.025, True) * FISHER_SD / np.sqrt(n - 4)


def arms(n_late, R, a, b, rng, c, n_rep=1000, n_planted=200):
    n = len(n_late)
    n2 = null_dist(n_late, R, a, b, rng, "N2", n_rep, c)
    q = float(np.percentile(n2, 97.5))
    n1 = null_dist(n_late, 1.0, a, b, rng, "N1", n_rep)
    pl = null_dist(n_late, R, a, b, rng, "planted", n_planted, c)
    pen = float(abs(n1.mean()))
    return {
        "N2": {"mean": float(n2.mean()), "sd": float(n2.std()), "Q975": q},
        "N1": {"mean": float(n1.mean()), "reject_rate": float((n1 > fisher_cut(n)).mean()), "penalty": pen},
        "planted": {"mean": float(pl.mean()), "reject_rate_vs_Q": float((pl > q).mean()),
                    "clears_3x_penalty": bool(pl.mean() > 3 * pen)},
    }


# ---------------- data ----------------
def _table_sizes():
    import c7s5_reprog as c5
    from c8s1_confirm import _rp_units

    tab = c5._table()
    d3 = tab[tab["day"] == "D3"]
    n_rna = d3[d3["assay"] == "RNA"].groupby("clone_id").size()
    n_atac = d3[d3["assay"] == "ATAC"].groupby("clone_id").size()
    K = _rp_units(c5._fates(tab))
    return tab, K, n_rna, n_atac


def _sizes_for(idx, n_rna, n_atac):
    r = n_rna.reindex(idx).fillna(0).to_numpy(float)
    a = n_atac.reindex(idx).fillna(0).to_numpy(float)
    return r, a


def stage_s1():
    _, K, n_rna, n_atac = _table_sizes()
    idx = K.index[K.index.isin(n_rna.index)]  # T3 units need day-3 RNA cells
    r, a = _sizes_for(idx, n_rna, n_atac)
    tot = r + a
    vals, cnt = np.unique(tot, return_counts=True)
    modal = float(cnt.max() / len(tot))
    rho = float(spearmanr(r, a).statistic)
    rng = np.random.default_rng(93)
    ci = boot_ci(lambda i: spearmanr(r[i], a[i]).statistic, len(r), rng)
    rel = lambda x: 2 * x / (1 + x) if x > 0 else 0.0  # noqa: E731
    res = {
        "stage": "s1", "units": int(len(idx)),
        "n_rna": pct(r), "n_atac": pct(a), "total": pct(tot),
        "distinct_totals": int(len(vals)), "modal_share": modal, "share_atac_zero": float((a == 0).mean()),
        "rho_RA": rho, "rho_RA_ci95": ci, "R": rel(rho), "R_lo": rel(ci[0]),
        "stop_spread": bool(modal > 0.6), "stop_reliability": bool(rho < 0.2),
    }
    res["pass"] = not (res["stop_spread"] or res["stop_reliability"])
    _write("qs4d3_s1.json", res)


def stage_train():
    import c7s5_reprog as c5
    from c7s3_carrier import fit_model
    from c8s0_scan import _fold, cv_binomial

    s1 = json.load(open(os.path.join(OUT, "qs4d3_s1.json"), encoding="utf-8"))
    if not s1.get("pass"):
        sys.exit("s1 did not pass; train stage not run")
    ref = json.load(open(SEL, encoding="utf-8"))["train"]["cv_rho"]
    tab, _, n_rna, n_atac = _table_sizes()
    from c8s1_confirm import _rp_units

    rng = np.random.default_rng(75)
    F, sizes, _, _ = c5.features("rna", tab, rng)
    K = _rp_units(c5._fates(tab).reindex(sizes.index).dropna())
    Kn = K.to_numpy()
    folds = np.array([_fold(c) for c in K.index])
    Fk = F.loc[K.index].to_numpy()
    p = cv_binomial(Fk, Kn, folds)[C_T3]
    frac = Kn[:, 0] / Kn.sum(1)
    rho = float(spearmanr(p, frac).statistic)
    check = {"n": int(len(K)), "cv_rho": rho, "ref_cv_rho": ref,
             "pass": bool(len(K) == N_T3 and abs(rho - ref) <= TOL)}
    if not check["pass"]:
        _write("qs4d3_train.json", {"stage": "train", "frozen_check": check,
                                    "verdict": "infrastructure stop: frozen T3 pipeline not reproduced; no statistic"})
        return
    r, a = _sizes_for(K.index, n_rna, n_atac)
    s = np.log(r + a)
    n = len(s)
    rng = np.random.default_rng(93)
    rp = partial_spearman(p, frac, s)
    rp_ci = boot_ci(lambda i: partial_spearman(p[i], frac[i], s[i]), n, rng)
    rho_sf = float(spearmanr(s, frac).statistic)
    rho_sf_ci = boot_ci(lambda i: spearmanr(s[i], frac[i]).statistic, n, rng)
    desc = {"rho_s_frac": rho_sf, "rho_s_frac_ci95": rho_sf_ci,
            "rho_p_s": float(spearmanr(p, s).statistic), "rho_p_frac": rho,
            "rp_rna_only": partial_spearman(p, frac, np.log(np.maximum(r, 1))),
            "rp_atac_only": partial_spearman(p, frac, np.log1p(a))}
    n_late = Kn.sum(1).astype(int)
    R = float(s1["R_lo"])
    tgt = float(max(abs(x) for x in rho_sf_ci))  # amendment 1: magnitude (a negative link calibrates too)
    b, a0, trace = calibrate(n_late, R, tgt, float(frac.mean()), rng)
    res = {"stage": "train", "frozen_check": check, "n": n, "r_p": rp, "r_p_ci95": rp_ci, "descriptors": desc,
           "calibration": {"R_lo": R, "target_rho_s_frac": tgt, "b": b, "a": a0, "trace": trace},
           "n_C_projected": N_C}
    if b is None:
        res["verdict"] = "stop: not separable (no b on the grid reaches the size-success link)"
        _write("qs4d3_train.json", res)
        return
    rho_ps_ci = boot_ci(lambda i: spearmanr(p[i], s[i]).statistic, n, rng)
    c = float(min(1.0, max(abs(x) for x in rho_ps_ci) / np.sqrt(R)))  # amendment 1: magnitude
    res["calibration"].update({"rho_p_s_ci95": rho_ps_ci, "c": c})
    res["arms_train_n"] = arms(n_late, R, a0, b, rng, c)
    q = res["arms_train_n"]["N2"]["Q975"]
    # power: pseudo-looks at the projected C n, refit model on the rest, T3's own shrink, null = N2 at that n
    stats = []
    for _ in range(200):
        te = np.sort(rng.choice(n, N_C, replace=False))
        tr = np.setdiff1d(np.arange(n), te)
        m = fit_model(Fk[tr], Kn[tr], C_T3)
        P = np.zeros((len(te), 2))
        P[:, m.classes_] = m.predict_proba(Fk[te])
        stats.append(partial_spearman(P[:, 0], frac[te], s[te]))
    shrink = B_RHO / ref
    n2c = []
    for _ in range(1000):
        sub = rng.choice(n_late, N_C, replace=False)
        pp, ff, ss = sim(sub, R, a0, b, rng, "N2", c)
        n2c.append(partial_spearman(pp, ff, ss))
    n2c = np.array(n2c)
    pw = power.sim_power([x * shrink - n2c.mean() for x in stats], float(n2c.std()))
    res["power"] = {"n_C": N_C, "shrink": shrink, "pseudo_look_r_p": pct(stats),
                    "N2_at_nC": {"mean": float(n2c.mean()), "sd": float(n2c.std()),
                                 "Q975": float(np.percentile(n2c, 97.5))},
                    "power": float(pw)}
    A = res["arms_train_n"]
    rule = {"ci_excludes_0": rp_ci[0] > 0, "beyond_growth_proxy": rp > q, "N1_ok": A["N1"]["reject_rate"] <= 0.08,
            "planted_ok": A["planted"]["reject_rate_vs_Q"] >= 0.8 and A["planted"]["clears_3x_penalty"],
            "power_ok": pw >= 0.8}
    res["rule"] = {k: bool(v) for k, v in rule.items()}
    if not rule["N1_ok"]:
        res["verdict"] = "stop: N1 failed (pipeline problem; nothing read as a result)"
    elif not rule["planted_ok"]:
        res["verdict"] = "stop: not separable (planted arm insensitive at this calibration; no rerun)"
    elif not (rule["ci_excludes_0"] and rule["beyond_growth_proxy"]):
        res["verdict"] = "stop: not beyond the growth proxy"
    elif not rule["power_ok"]:
        res["verdict"] = "stop: underpowered on C"
    else:
        res["verdict"] = "propose a look on C (Bence decides)"
    _write("qs4d3_train.json", res)


def _write(name, res):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


def selftest():
    rng = np.random.default_rng(1)
    n = N_T3
    s = rng.standard_normal(n)
    assert partial_spearman(s, s, s) == 0.0
    x = rng.standard_normal(n)
    assert abs(partial_spearman(s + 0.3 * x, s + 0.3 * rng.standard_normal(n), s)) < 0.2
    assert partial_spearman(x, x + s, s) > 0.5
    n_late = rng.integers(2, 21, n)
    b, a, _ = calibrate(n_late, 0.6, 0.3, 0.3, rng)
    assert b is not None and b > 0
    c = min(1.0, 0.3 / np.sqrt(0.6))  # toy rho(p, s) 0.3
    A = arms(n_late, 0.6, a, b, rng, c, n_rep=400, n_planted=100)
    print(json.dumps({"toy": {"R": 0.6, "target_rho": 0.3, "b": b, "c": c}, "arms": A, "N_C": N_C}, indent=1))
    assert A["N1"]["reject_rate"] <= 0.08
    assert A["N2"]["mean"] > A["N1"]["mean"]  # a noisy size control leaves a growth increment
    print("selftest OK")


if __name__ == "__main__":
    {"selftest": selftest, "s1": stage_s1, "train": stage_train}[sys.argv[1]]()
