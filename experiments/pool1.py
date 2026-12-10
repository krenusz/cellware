"""POOL1: B-first look, pooled with QS4-D3 only if needed. Written to PREREG_POOL1.md (frozen 2026-12-09,
Amendments 1 and 2). Stages: selftest, train, power. There is no look stage here (step 3 lives in test_oracle.py).

    python -I pool1.py selftest   # synthetic arms + toy reliability; train strata SIZES only (unit counts)
    python -I pool1.py train      # step 1: chspctrack train only
    python -I pool1.py power      # step 2: 2000-sim power, arm B pseudo-looks + arm C via qs4d3_size.stage_train

All data access goes through partitions.train_only. Sealed partitions are never read.
Source modules are imported, never edited: qs4d3_size, c7s3_carrier, c7s6_hspc, c7s7_confirm, partitions, power.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys

import numpy as np
from scipy.stats import combine_pvalues, rankdata, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import partitions  # noqa: E402
import power as power_mod  # noqa: E402
import qs4d3_size as q  # noqa: E402

OUT = os.path.join(HERE, "results_pool1")
SEL = os.path.join(HERE, "selection", "C7-S7c.json")
DATASET = "chspctrack"
MIN_STRATUM = 8          # train units; merge map fixed on train counts only (Amendment 1)
N_B = 121                # logged B count (QS2-R1-P1); no new B read
SHRINK_B = 0.60
SHRINK_C = 0.90
C_POWER_REF, C_POWER_TOL = 0.505, 0.05
N_NULL = 10000
N_SIMS = 2000
N_SPLIT = 200
BOOT_REL, SPLIT_BOOT = 1000, 20
SPREAD_MAX = 0.6
R_LO_MIN = 0.6
Z_ONE_SIDED_05 = power_mod.z_crit(0.05, True)   # one-sided 5% critical value from power.py


def log(msg):
    print(f"[pool1] {msg}", flush=True)


def _write(stage, res):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"pool1_{stage}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)
    log(f"{stage}: verdict = {res.get('verdict')}")
    log(f"written results_pool1/pool1_{stage}.json")


def _read_stage(stage):
    p = os.path.join(OUT, f"pool1_{stage}.json")
    if not os.path.exists(p):
        sys.exit(f"pool1_{stage}.json missing: run stage '{stage}' first")
    return json.load(open(p, encoding="utf-8"))


# ---------------- strata, ranking, merge map ----------------
def _exp(label):
    return str(label).split("|")[0]


def build_merge_map(labels, thr=MIN_STRATUM):
    """Fixed on TRAIN counts. Strata with < thr units are pooled (per experiment) into '<exp>|merged'; if that pool
    is still < thr, the experiment's strata are all pooled into '<exp>|ALL' (ranking per experiment)."""
    labels = [str(x) for x in labels]
    cnt = {}
    for x in labels:
        cnt[x] = cnt.get(x, 0) + 1
    m = {l: l for l in cnt}
    for e in sorted({_exp(l) for l in cnt}):
        ls = [l for l in cnt if _exp(l) == e]
        small = [l for l in ls if cnt[l] < thr]
        if not small:
            continue
        for l in small:
            m[l] = f"{e}|merged"
        if sum(cnt[l] for l in small) < thr:
            for l in ls:
                m[l] = f"{e}|ALL"
    return m


def apply_map(labels, m):
    """A label with no train stratum is ranked with its experiment's pooled strata ('<exp>|ALL')."""
    return np.array([m.get(str(l), f"{_exp(l)}|ALL") for l in labels], dtype=object)


def stratum_labels(cd):
    """Stratum = experiment x condition. c6.cond_onehot's cd comes from obs['cond'], which c7s7_confirm._hspc_obs
    builds as '<exp>|<cond>' already; assert it so a change in source cannot silently drop the experiment."""
    cd = np.asarray(cd, dtype=object)
    if not all("|" in str(x) for x in cd):
        raise ValueError("stratum labels must be '<experiment>|<condition>'")
    return cd


def _groups(strata):
    strata = np.asarray(strata, dtype=object)
    return [np.flatnonzero(strata == g) for g in sorted(set(strata.tolist()))]


def rank_within(v, strata):
    """Mid-ranks within stratum, scaled to [0, 1]."""
    v = np.asarray(v, float)
    out = np.empty(len(v))
    for idx in _groups(strata):
        n = len(idx)
        out[idx] = (rankdata(v[idx]) - 1) / (n - 1) if n > 1 else 0.5
    return out


def strat_stat(p, y, s, strata):
    return q.partial_spearman(rank_within(p, strata), rank_within(y, strata), rank_within(s, strata))


# ---------------- stratified simulation wrapper (qs4d3_size.sim, same draws, within-stratum ranks) ----------------
class StratSim:
    """Replaces qs4d3_size.sim while active: late counts are resampled within the merged stratum each draw, the
    stratum labels are kept, and (prediction, fraction, size) go through the same within-stratum ranking as the
    observed statistic. qs4d3_size.calibrate / null_dist / arms then run unchanged."""

    def __init__(self, strata, pool):
        self.strata = np.asarray(strata, dtype=object)
        self.groups = {str(self.strata[i[0]]): i for i in _groups(self.strata)}
        self.pool = {k: np.asarray(v) for k, v in pool.items()}
        self.allpool = np.concatenate(list(self.pool.values()))
        self.orig = None

    def __call__(self, n_late, R, a, b, rng, arm="N2", c=1.0):
        counts = np.empty(len(self.strata), dtype=int)
        for g, idx in self.groups.items():
            src = self.pool.get(g, self.allpool)
            counts[idx] = rng.choice(src, len(idx))
        p, f, s = self.orig(counts, R, a, b, rng, arm, c)
        return rank_within(p, self.strata), rank_within(f, self.strata), rank_within(s, self.strata)


@contextlib.contextmanager
def patched_sim(strat):
    orig = q.sim
    strat.orig = orig
    q.sim = strat
    try:
        yield
    finally:
        q.sim = orig


def make_pool(strata, late):
    strata = np.asarray(strata, dtype=object)
    return {str(strata[i[0]]): np.asarray(late)[i] for i in _groups(strata)}


# ---------------- reliability (log1p scale, split-half, Spearman-Brown) ----------------
def _within_spearman(a, b, groups):
    num = den = 0.0
    for idx in groups:
        if len(idx) < 3:
            continue
        ra, rb = rankdata(a[idx]), rankdata(b[idx])
        if ra.std() == 0 or rb.std() == 0:
            continue
        num += len(idx) * float(np.corrcoef(ra, rb)[0, 1])
        den += len(idx)
    return num / den if den else 0.0


def reliability(O, strata, rng, nsplit=N_SPLIT):
    """O = early cell counts per unit. Each unit's cells are split at random into two halves (coin flip per cell, the
    50% harvest makes halves exchangeable). Amendment 4: r_h is scored only on units whose first half has >= 1 cell
    (units are kept at >= 1 early cell, which forces the two halves to trade off; the first-half subset is free of
    that cut). r_h = within-stratum Spearman of log1p halves on that subset, pooled by unit count;
    R = Spearman-Brown 2 r_h / (1 + r_h) (r_h <= 0 gives 0); median over splits."""
    O = np.asarray(O, int)
    strata = np.asarray(strata, dtype=object)
    vals = []
    for _ in range(nsplit):
        h1 = rng.binomial(O, 0.5)
        s = h1 >= 1
        r = _within_spearman(np.log1p(h1[s]), np.log1p(O[s] - h1[s]), _groups(strata[s]))
        vals.append(2 * r / (1 + r) if r > 0 else 0.0)
    return float(np.median(vals))


def reliability_ci(O, strata, rng, reps=BOOT_REL, nsplit=SPLIT_BOOT):
    O = np.asarray(O, int)
    strata = np.asarray(strata, dtype=object)
    vals = []
    for _ in range(reps):
        i = rng.integers(0, len(O), len(O))
        vals.append(reliability(O[i], strata[i], rng, nsplit))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


# ---------------- toy for the reliability estimator ----------------
def toy_units(sizes, m, rng, sd=1.0):
    strata = np.repeat(np.arange(len(sizes)), sizes).astype(object)
    g = sd * rng.standard_normal(len(strata))           # latent log growth (lognormal growth, sd 1)
    X = rng.poisson(m * np.exp(g))
    O = rng.binomial(X, 0.5)                            # 50% thinning
    keep = O >= 1                                       # truncation to >= 1 early cell
    return O[keep], g[keep], strata[keep]


def true_R(O, g):
    return float(np.corrcoef(np.log1p(O), g)[0, 1] ** 2)


def tune_m(target, n=20000):
    lo, hi = np.log(0.01), np.log(1000.0)
    for _ in range(35):
        mid = (lo + hi) / 2
        O, g, _ = toy_units([n], float(np.exp(mid)), np.random.default_rng(7))
        if true_R(O, g) < target:
            lo = mid
        else:
            hi = mid
    return float(np.exp((lo + hi) / 2))


def toy_reliability_check(sizes, rng, targets=(0.3, 0.6, 0.8), reps=20, tol=0.1):
    out = {}
    for t in targets:
        m = tune_m(t)
        est, tr = [], []
        for _ in range(reps):
            O, g, st = toy_units(sizes, m, rng)
            est.append(reliability(O, st, rng, nsplit=50))
            tr.append(true_R(O, g))
        d = float(np.mean(est) - np.mean(tr))
        out[str(t)] = {"m": m, "true_R": float(np.mean(tr)), "est_R": float(np.mean(est)), "diff": d,
                       "ok": bool(abs(d) <= tol)}
    out["ok"] = all(v["ok"] for v in out.values())
    return out


# ---------------- data (train only) ----------------
def _selection():
    return json.load(open(SEL, encoding="utf-8"))


def train_strata_sizes():
    """Unit counts per (experiment x condition) stratum among train clones with >= 2 day-10 fate cells and >= 1 early
    cell (structure only, no expression). Read through partitions.train_only."""
    import c7s6_hspc as c6
    import c7s7_confirm as c7

    obs = c7._hspc_obs()
    clonal = obs[obs["clone"].notna()]
    trn = partitions.train_only(DATASET, clonal, unit_col="clone")
    K10 = c6.fate_counts(trn, 10)
    early = trn[trn["day"] <= 5].groupby("clone").size()
    units = [c for c in K10.index[K10.sum(1) >= 2] if c in early.index]
    cd = trn.groupby("clone")["cond"].first().reindex(units).fillna("unknown")
    return cd.value_counts().sort_index()


def build_train():
    """U1 as c7s7_confirm.select_hspc: train clones with >= 2 day-10 fate cells and early features. Returns dict."""
    import c7s6_hspc as c6
    import c7s7_confirm as c7

    obs = c7._hspc_obs()
    clonal = obs[obs["clone"].notna()]
    trn = partitions.train_only(DATASET, clonal, unit_col="clone")
    non = obs[obs["clone"].isna() & (obs["day"] <= 5)]
    et = trn[trn["day"] <= 5]
    cf = c7._hspc_features(et, et, non)
    cf = (cf - cf.mean()) / (cf.std() + 1e-9)
    K10 = c6.fate_counts(trn, 10)
    u1 = [c for c in K10.index[K10.sum(1) >= 2] if c in cf.index]
    _, cd = c6.cond_onehot(trn, u1, [])
    return {"units": u1, "X": cf.loc[u1].to_numpy(), "K": K10.loc[u1].to_numpy(),
            "folds": np.array([c6._fold(c) for c in u1]), "cond": stratum_labels(cd),
            "early_n": et.groupby("clone").size().reindex(u1).to_numpy(int), "FATES": list(c6.FATES)}


def p_of_F(Xtr, Ktr, Xte, F, C):
    from c7s3_carrier import fit_model

    m = fit_model(Xtr, Ktr, C)
    cls = list(m.classes_)
    if F not in cls:
        return np.full(len(Xte), 1e-6)
    return m.predict_proba(Xte)[:, cls.index(F)]


def oof_p(X, K, folds, F, C):
    p = np.zeros(len(X))
    for k in range(5):
        tr, te = folds != k, folds == k
        p[te] = p_of_F(X[tr], K[tr], X[te], F, C)
    return p


# ---------------- selftest ----------------
def condition_only_rate(strata, raw, late, R, a, b, rng, reps=400):
    """Fraction depends on the stratum only; the prediction comes from the stratum. Within-stratum ranking must remove
    it. Rejection counted as in the N1 rule (fisher_cut at n)."""
    strata = np.asarray(strata, dtype=object)   # merged: used for ranking
    groups = _groups(np.asarray(raw, dtype=object))  # raw (pre-merge): the stratum effect is drawn per raw label
    n = len(strata)
    cut = q.fisher_cut(n)
    stats = []
    for _ in range(reps):
        u = np.empty(n)
        for idx in groups:
            u[idx] = rng.standard_normal()
        g = rng.standard_normal(n)
        s = np.sqrt(R) * g + np.sqrt(1 - R) * rng.standard_normal(n)
        z = a + 1.0 * u
        p = u + 0.5 * rng.standard_normal(n)
        frac = rng.binomial(late, q._sig(z)) / late
        stats.append(strat_stat(p, frac, s, strata))
    stats = np.array(stats)
    return {"mean": float(stats.mean()), "reject_rate": float((stats > cut).mean())}


def selftest():
    rng = np.random.default_rng(2026)
    sizes = train_strata_sizes()
    log("toy reliability and synthetic arms use the train strata SIZES (unit counts per stratum) obtained via "
        "partitions.train_only('chspctrack'); no expression, no outcome, no sealed row")
    labels = stratum_labels(np.repeat(sizes.index.to_numpy(dtype=object), sizes.to_numpy(int)))
    mm = build_merge_map(labels)
    strata = apply_map(labels, mm)
    msizes = [int(len(i)) for i in _groups(strata)]
    n = len(strata)
    log(f"train units {n}, strata {len(sizes)} -> merged {len(msizes)}: {msizes}")
    res = {"stage": "selftest", "n_units": n, "strata_sizes_raw": {str(k): int(v) for k, v in sizes.items()},
           "merge_map": mm, "merged_sizes": msizes}

    toy = toy_reliability_check(msizes, rng)
    res["toy_reliability"] = toy
    log(f"toy reliability: {json.dumps(toy)}")

    # synthetic arms on the merged strata (late counts synthetic)
    late = rng.integers(2, 21, n)
    strat = StratSim(strata, make_pool(strata, late))
    R, target, mean_frac = 0.6, 0.3, 0.3
    with patched_sim(strat):
        b, a, _ = q.calibrate(late, R, target, mean_frac, rng)
        if b is None:
            res["verdict"] = "fail: toy calibration not separable"
            _write("selftest", res)
            return
        c = min(1.0, 0.3 / np.sqrt(R))
        A = q.arms(late, R, a, b, rng, c, n_rep=1000, n_planted=200)
    cond = condition_only_rate(strata, labels, late, R, a, b, rng)
    res["arms"] = {"R": R, "target_rho": target, "b": b, "a": a, "c": c, **A, "condition_only": cond}
    checks = {
        "toy_reliability": toy["ok"],
        "N1_rejection_le_0.08": A["N1"]["reject_rate"] <= 0.08,
        "planted_rejects": bool(A["planted"]["reject_rate_vs_Q"] >= 0.8 and A["planted"]["clears_3x_penalty"]),
        "condition_only_le_0.08": cond["reject_rate"] <= 0.08,
    }
    res["checks"] = {k: bool(v) for k, v in checks.items()}
    if not checks["toy_reliability"]:
        res["verdict"] = "fail: estimator unfit"
    elif not all(checks.values()):
        res["verdict"] = "fail: " + ", ".join(k for k, v in checks.items() if not v)
    else:
        res["verdict"] = "pass"
    _write("selftest", res)


# ---------------- train (step 1) ----------------
def train():
    st = _read_stage("selftest")
    if st.get("verdict") != "pass":
        _write("train", {"stage": "train", "verdict": "not run: selftest did not pass (registered stop, see pool1_selftest.json)"})
        return
    sel = _selection()
    C = float(sel["C"])
    rng = np.random.default_rng(9101)
    d = build_train()
    X, K, folds, cond, early_n, FATES = d["X"], d["K"], d["folds"], d["cond"], d["early_n"], d["FATES"]
    n = len(K)
    if n != int(sel["train"]["n"]):
        sys.exit(f"stop: U1 has {n} units, logged C7-S7c train n is {sel['train']['n']}")
    mm = build_merge_map(cond)
    if n != int(st["n_units"]) or mm != st["merge_map"]:
        sys.exit("stop: train units or merge map differ from the selftest stage")
    strata = apply_map(cond, mm)
    F = int(np.argmax(K.sum(0)))  # class with most day-10 cells (train labels)
    frac = K[:, F] / K.sum(1)
    log(f"fate class F = {FATES[F]} (index {F}), named before any r_p; n units {n}")
    res = {"stage": "train", "dataset": "expansion-culture clone set (human progenitor, c-tracked), train partition",
           "n_units": n, "F": FATES[F], "F_index": F, "C": C, "merge_map": mm, "n_B": N_B,
           "strata_sizes": {str(k): int(v) for k, v in zip(*np.unique(strata.astype(str), return_counts=True))}}

    vals, cnt = np.unique(frac, return_counts=True)
    modal = float(cnt.max() / n)
    res["spread"] = {"modal_share": modal, "distinct": int(len(vals))}
    if modal > SPREAD_MAX:
        res["verdict"] = "stop: no spread (> 60% of units share the modal fraction_F)"
        _write("train", res)
        return

    R = reliability(early_n, strata, rng)
    R_ci = reliability_ci(early_n, strata, rng)
    R_lo = R_ci[0]
    res["reliability"] = {"R": R, "R_lo": R_lo, "ci95": R_ci, "min_required": R_LO_MIN}
    if R_lo < R_LO_MIN:
        res["verdict"] = "stop: R_lo < 0.6 (size reliability too low; no r_p computed)"
        _write("train", res)
        return

    p = oof_p(X, K, folds, F, C)
    s = np.log1p(early_n)
    rp_, ry_, rs_ = rank_within(p, strata), rank_within(frac, strata), rank_within(s, strata)
    r_p = q.partial_spearman(rp_, ry_, rs_)
    r_p_ci = q.boot_ci(lambda i: q.partial_spearman(rp_[i], ry_[i], rs_[i]), n, rng)
    res["r_p"], res["r_p_ci95"] = r_p, r_p_ci
    if not r_p_ci[0] > 0:
        res["verdict"] = "stop: train r_p CI includes 0"
        _write("train", res)
        return

    rho_sf_ci = q.boot_ci(lambda i: spearmanr(rs_[i], ry_[i]).statistic, n, rng)
    rho_ps_ci = q.boot_ci(lambda i: spearmanr(rp_[i], rs_[i]).statistic, n, rng)
    tgt = float(max(abs(x) for x in rho_sf_ci))
    c = float(min(1.0, max(abs(x) for x in rho_ps_ci) / np.sqrt(R_lo)))
    res["descriptors"] = {"rho_s_frac": float(spearmanr(rs_, ry_).statistic), "rho_s_frac_ci95": rho_sf_ci,
                          "rho_p_s": float(spearmanr(rp_, rs_).statistic), "rho_p_s_ci95": rho_ps_ci,
                          "rho_p_frac": float(spearmanr(rp_, ry_).statistic)}
    late = K.sum(1).astype(int)
    strat = StratSim(strata, make_pool(strata, late))
    with patched_sim(strat):
        b, a, trace = q.calibrate(late, R_lo, tgt, float(frac.mean()), rng)
        res["calibration"] = {"R_lo": R_lo, "target_rho": tgt, "b": b, "a": a, "c": c, "trace": trace}
        if b is None:
            res["verdict"] = "stop: not separable (no b on the grid reaches the size-fraction link)"
            _write("train", res)
            return
        A = q.arms(late, R_lo, a, b, rng, c, n_rep=1000, n_planted=200)
        res["arms_train_n"] = A
        if A["N1"]["reject_rate"] > 0.08 or not (A["planted"]["reject_rate_vs_Q"] >= 0.8
                                                 and A["planted"]["clears_3x_penalty"]):
            res["verdict"] = "stop: selftest arms failed at train calibration"
            _write("train", res)
            return
        n2 = q.null_dist(late, R_lo, a, b, rng, "N2", N_NULL, c)
    k = int((n2 >= r_p).sum())
    res["N2"] = {"draws": N_NULL, "mean": float(n2.mean()), "sd": float(n2.std()),
                 "Q95": float(np.percentile(n2, 95)), "Q975": float(np.percentile(n2, 97.5)),
                 "p_vs_N2": (k + 1) / (N_NULL + 1)}
    res["params"] = {"R_lo": R_lo, "a": a, "b": b, "c": c, "F": F, "C": C, "n_units": n}
    res["verdict"] = "step 1 passed: proceed to step 2 (power)"
    _write("train", res)


# ---------------- power (step 2) ----------------
def _prop_strata(strata, n_target):
    """B-sized strata for the power null: train stratum shares scaled to n_target (largest remainder)."""
    labs, cnt = np.unique(strata.astype(str), return_counts=True)
    raw = cnt * n_target / cnt.sum()
    base = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - base))[: n_target - base.sum()]:
        base[i] += 1
    return np.repeat(labs, base).astype(object)


def run_arm_c():
    """Re-run qs4d3_size.stage_train unchanged (train re-read) and capture the 200 pseudo-look r_p."""
    n_c = q.N_C
    calls, cap = [], {}
    orig_ps, orig_cal, orig_write = q.partial_spearman, q.calibrate, q._write

    def ps(p, y, s):
        v = orig_ps(p, y, s)
        calls.append((len(p), v))
        return v

    def cal(n_late, R, target_rho, target_mean, rng, reps=100):
        cap["n_late"] = np.asarray(n_late)
        return orig_cal(n_late, R, target_rho, target_mean, rng, reps)

    def wr(name, res):
        cap["res"] = res

    q.partial_spearman, q.calibrate, q._write = ps, cal, wr
    try:
        q.stage_train()
    except SystemExit as e:
        return {"ok": False, "why": f"qs4d3_size.stage_train exited: {e}"}
    finally:
        q.partial_spearman, q.calibrate, q._write = orig_ps, orig_cal, orig_write
    res = cap.get("res", {})
    if "power" not in res:
        return {"ok": False, "why": "qs4d3_size.stage_train gave no power block: " + str(res.get("verdict"))}
    vals = [v for ln, v in calls if ln == n_c]
    if len(vals) != 1200:
        return {"ok": False, "why": f"expected 1200 n_C-sized statistic calls (200 pseudo-look + 1000 N2), got {len(vals)}"}
    rp, n2c = np.array(vals[:200]), np.array(vals[200:])
    w = res["power"]["N2_at_nC"]
    if abs(n2c.mean() - w["mean"]) > 1e-9 or abs(n2c.std() - w["sd"]) > 1e-9:
        return {"ok": False, "why": "captured N2 draws do not match qs4d3_size's N2_at_nC"}
    return {"ok": True, "res": res, "rp": rp, "n_late": cap["n_late"], "n_C": n_c}


def power():
    tr = _read_stage("train")
    if not str(tr.get("verdict", "")).startswith("step 1 passed"):
        log("train stage did not pass; power stage not run (registered stop, see pool1_train.json)")
        return
    prm = tr["params"]
    R_lo, a, b, c, F, C = prm["R_lo"], prm["a"], prm["b"], prm["c"], prm["F"], prm["C"]
    rng = np.random.default_rng(9102)
    out = {"stage": "power", "n_B": N_B, "shrink_B": SHRINK_B, "shrink_C": SHRINK_C, "sims": N_SIMS,
           "null_draws": N_NULL}

    # arm C: qs4d3_size train path, kept 200 pseudo-look r_p
    ac = run_arm_c()
    c_ok = bool(ac["ok"])
    if c_ok:
        pw_c = float(ac["res"]["power"]["power"])
        c_ok = abs(pw_c - C_POWER_REF) <= C_POWER_TOL
        out["arm_C"] = {"qs4d3_power": pw_c, "reference": C_POWER_REF, "tol": C_POWER_TOL, "reproduced": c_ok,
                        "pseudo_look_r_p": ac["res"]["power"]["pseudo_look_r_p"],
                        "N2_at_nC": ac["res"]["power"]["N2_at_nC"]}
    else:
        out["arm_C"] = {"reproduced": False, "why": ac["why"]}
    log(f"arm C reproduced: {c_ok} {out['arm_C']}")

    # arm B: data, null at n_B, 2000 pseudo-looks
    d = build_train()
    X, K, cond = d["X"], d["K"], d["cond"]
    n = len(K)
    if n != prm["n_units"] or d["FATES"][F] != tr["F"]:
        sys.exit("train unit count differs from the train stage; stop")
    strata = apply_map(cond, tr["merge_map"])
    frac = K[:, F] / K.sum(1)
    s = np.log1p(d["early_n"])
    late = K.sum(1).astype(int)

    strat_B = _prop_strata(strata, N_B)
    sB = StratSim(strat_B, make_pool(strata, late))
    with patched_sim(sB):
        n2B = q.null_dist(np.zeros(N_B, int), R_lo, a, b, rng, "N2", N_NULL, c)
    out["N2_at_nB"] = {"mean": float(n2B.mean()), "sd": float(n2B.std()), "Q95": float(np.percentile(n2B, 95))}

    statsB = np.empty(N_SIMS)
    for i in range(N_SIMS):
        te = np.sort(rng.choice(n, N_B, replace=False))
        trn = np.setdiff1d(np.arange(n), te)
        pte = p_of_F(X[trn], K[trn], X[te], F, C)
        statsB[i] = strat_stat(pte, frac[te], s[te], strata[te])
    out["arm_B_pseudo_look_r_p"] = q.pct(statsB)

    def pvals(x, null):
        null = np.sort(null)
        k = len(null) - np.searchsorted(null, x, side="left")  # count of null >= x
        return (k + 1) / (len(null) + 1)

    pB = pvals(statsB * SHRINK_B, n2B)
    powB = float((pB < 0.05).mean())
    out["power_B_alone"] = powB
    log(f"B-alone power {powB:.3f}")

    if c_ok:
        rpC = ac["rp"]
        cal = ac["res"]["calibration"]
        n_late_c = ac["n_late"]
        n2C = np.empty(N_NULL)
        for i in range(N_NULL):
            sub = rng.choice(n_late_c, ac["n_C"], replace=False)
            pp, ff, ss = q.sim(sub, cal["R_lo"], cal["a"], cal["b"], rng, "N2", cal["c"])
            n2C[i] = q.partial_spearman(pp, ff, ss)
        statsC = rng.choice(rpC, N_SIMS, replace=True) * SHRINK_C
        pC = pvals(statsC, n2C)
        # Stouffer, equal weights: Z = (zB + zC) / sqrt(2), via scipy
        Z = np.array([combine_pvalues([b_, c_], method="stouffer").statistic for b_, c_ in zip(pB, pC)])
        powP = float((Z > Z_ONE_SIDED_05).mean())
        out["N2_at_nC_10000"] = {"mean": float(n2C.mean()), "sd": float(n2C.std())}
        out["power_C_alone_p05"] = float((pC < 0.05).mean())
        out["power_pooled"] = powP
        log(f"pooled power {powP:.3f}")
    else:
        powP = None

    if powB >= 0.8:
        out["verdict"] = "look on B only (B-alone power >= 0.8); celltag_reprog:C stays sealed; needs Bence OK by name"
    elif c_ok and powP >= 0.8:
        out["verdict"] = "pooled look on B + C (pooled power >= 0.8); needs Bence OK by name"
    elif not c_ok:
        out["verdict"] = "close POOL1, no look (arm C not reproduced; B-alone power < 0.8); B and C stay sealed"
    else:
        out["verdict"] = "close POOL1, no look (B-alone and pooled power < 0.8); B and C stay sealed"
    _write("power", out)


def build_parser():
    ap = argparse.ArgumentParser(description="POOL1 (PREREG_POOL1.md)")
    ap.add_argument("stage", choices=["selftest", "train", "power"])
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    {"selftest": selftest, "train": train, "power": power}[a.stage]()


if __name__ == "__main__":
    main()
