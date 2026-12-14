"""HG-3 stage 1: endpoint-construction screen. Synthetic only, no data. Spec: experiments/PREREG_HG3.md (Stage 1).

Usage: python -I experiments/hg3_s1_endpoint.py shard START END OUT.json   (data set indices START..END-1)
       python -I experiments/hg3_s1_endpoint.py report DIR OUT.json
"""
import json
import os
import sys
import time

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

N_SETS = 5000
N_EVAL, N_POOL, N_OBS, N_FEAT, N_CAT = 200, 200, 4, 30, 7
RHO, SCALE, N_PERM, PLANT = 0.5, 0.5, 199, 0.5
SEED0 = 20261214
CRIT = dict(abs_mean_null_T_max=0.02, fpr_max=0.06, planted_mean_T_min=0.20, planted_rejection_min=0.80)
CHOICES = dict(
    n_sets=N_SETS, n_eval_clones=N_EVAL, training_pool="3 x 200 clones, separate from evaluation, one third per predictor",
    obs_per_clone=N_OBS, n_features=N_FEAT, ar1_rho=RHO, n_categories=N_CAT, logit_scale=SCALE, n_perms=N_PERM,
    p_value="(1 + #ge) / 200, upper tail, reject at p <= 0.05", plant_prob="0.5 x D percentile", seed=f"default_rng([{SEED0}, i])",
    predictors="A multinomial ridge C=1 (lbfgs, max_iter 1000); B random forest 500 trees min_samples_leaf 5; C 15-NN (sklearn, uniform weights)",
    training_rows="each clone observation is one training row (200 clones x 4 obs = 800 rows per predictor)",
    D_percentile="midrank(D) / n among the 200 evaluation clones",
    c_top="argmax of C's class-probability vector (first index on ties)",
    degenerate_T="T = 0 if either centered rank vector has zero variance",
)


def full_proba(model, X):
    p = np.zeros((len(X), N_CAT))
    p[:, model.classes_.astype(int)] = model.predict_proba(X)
    return p


def stat_T(rD, E, groups):
    """Pearson correlation of globally ranked D (rD, precomputed centered) and E (ranked globally, centered within group)."""
    rE = rankdata(E)
    cE = rE - groups["gmean_op"](rE)
    den = np.sqrt((rD @ rD) * (cE @ cE))
    return float(rD @ cE / den) if den > 0 else 0.0


def make_groups(ctop):
    idx = [np.flatnonzero(ctop == k) for k in np.unique(ctop)]
    n = len(ctop)

    def gmean_op(v):
        out = np.empty(n)
        for ix in idx:
            out[ix] = v[ix].mean()
        return out

    return dict(idx=idx, gmean_op=gmean_op)


def perm_test(rD, E, groups, rng):
    """Observed T and p over N_PERM within-category permutations of complete outcome vectors (= of E within category)."""
    t_obs = stat_T(rD, E, groups)
    ge = 0
    for _ in range(N_PERM):
        Ep = E.copy()
        for ix in groups["idx"]:
            Ep[ix] = E[rng.permutation(ix)]
        if stat_T(rD, Ep, groups) >= t_obs:
            ge += 1
    return t_obs, (1 + ge) / (N_PERM + 1)


def one_set(i):
    rng = np.random.default_rng([SEED0, i])
    idx = np.arange(N_FEAT)
    L = np.linalg.cholesky(RHO ** np.abs(idx[:, None] - idx[None, :]))
    W = rng.standard_normal((N_FEAT, N_CAT))

    def gen(nc):
        X = rng.standard_normal((nc, N_FEAT)) @ L.T
        lg = X @ W * SCALE
        pr = np.exp(lg - lg.max(1, keepdims=True))
        pr /= pr.sum(1, keepdims=True)
        u = rng.random((nc, N_OBS, 1))
        y = (u > np.cumsum(pr, 1)[:, None, :]).sum(2).clip(max=N_CAT - 1)
        return X, y

    Xe, ye = gen(N_EVAL)
    pools = [gen(N_POOL) for _ in range(3)]

    def rows(pool):
        X, y = pool
        return np.repeat(X, N_OBS, axis=0), y.reshape(-1)

    Xa, ya = rows(pools[0])
    Xb, yb = rows(pools[1])
    Xc, yc = rows(pools[2])
    mA = LogisticRegression(C=1.0, max_iter=1000).fit(Xa, ya)
    mB = RandomForestClassifier(n_estimators=500, min_samples_leaf=5, random_state=int(rng.integers(2**31)), n_jobs=1).fit(Xb, yb)
    mC = KNeighborsClassifier(n_neighbors=15).fit(Xc, yc)
    pA, pB, pC = full_proba(mA, Xe), full_proba(mB, Xe), full_proba(mC, Xe)
    D = 0.5 * np.abs(pA - pB).sum(1)
    ctop = pC.argmax(1)
    groups = make_groups(ctop)
    rD0 = rankdata(D)
    rD = rD0 - groups["gmean_op"](rD0)
    pct = rD0 / N_EVAL

    def E_of(y):
        return 1.0 - (y == ctop[:, None]).mean(1)

    # null arm: permute complete outcome vectors within C-predicted categories
    yn = ye.copy()
    for ix in groups["idx"]:
        yn[ix] = ye[rng.permutation(ix)]
    t_null, p_null = perm_test(rD, E_of(yn), groups, rng)
    # planted arm: matching outcomes replaced w.p. 0.5 x D percentile by a uniform other category
    yp = ye.copy()
    rep = (ye == ctop[:, None]) & (rng.random(ye.shape) < PLANT * pct[:, None])
    other = (ctop[:, None] + rng.integers(1, N_CAT, size=ye.shape)) % N_CAT
    yp[rep] = other[rep]
    t_pl, p_pl = perm_test(rD, E_of(yp), groups, rng)
    return dict(i=i, T_null=t_null, p_null=p_null, T_planted=t_pl, p_planted=p_pl)


def report(dirpath, outjson):
    rows = {}
    for f in sorted(os.listdir(dirpath)):
        if f.startswith("hg3_s1_") and f.endswith(".json") and f != os.path.basename(outjson):
            for r in json.load(open(os.path.join(dirpath, f)))["rows"]:
                rows[r["i"]] = r
    n = len(rows)
    complete = n == N_SETS and set(rows) == set(range(N_SETS))
    tn = np.array([r["T_null"] for r in rows.values()])
    tp = np.array([r["T_planted"] for r in rows.values()])
    fpr = float(np.mean([r["p_null"] <= 0.05 for r in rows.values()]))
    rej = float(np.mean([r["p_planted"] <= 0.05 for r in rows.values()]))
    vals = dict(mean_null_T=float(tn.mean()), null_rejection_rate=fpr, planted_mean_T=float(tp.mean()), planted_rejection_rate=rej)
    crit = dict(
        abs_mean_null_T_le_0_02=bool(abs(vals["mean_null_T"]) <= CRIT["abs_mean_null_T_max"]),
        fpr_le_0_06=bool(fpr <= CRIT["fpr_max"]),
        planted_mean_T_ge_0_20=bool(vals["planted_mean_T"] >= CRIT["planted_mean_T_min"]),
        planted_rejection_ge_0_80=bool(rej >= CRIT["planted_rejection_min"]),
    )
    verdict = ("PASS" if all(crit.values()) else "STOP") if complete else "incomplete"
    summary = dict(description="HG-3 stage 1 endpoint-construction screen, synthetic", n_sets_found=n, complete=complete,
                   values=vals, criteria=crit, criteria_thresholds=CRIT, verdict=verdict, choices=CHOICES,
                   se_mean_null_T=float(tn.std(ddof=1) / np.sqrt(n)) if n > 1 else None)
    os.makedirs(os.path.dirname(os.path.abspath(outjson)), exist_ok=True)
    json.dump(summary, open(outjson, "w"), indent=1)
    print(json.dumps(dict(n=n, values=vals, criteria=crit), indent=1))
    print("VERDICT", verdict)
    return summary


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "shard":
        a, b, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        t0 = time.time()
        rows = [one_set(i) for i in range(a, b)]
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        json.dump(dict(start=a, end=b, rows=rows, seconds=time.time() - t0), open(out, "w"))
        print(f"{out}: {len(rows)} sets, {time.time() - t0:.1f} s, {(time.time() - t0) / max(len(rows), 1):.2f} s/set")
    if mode == "report":
        report(sys.argv[2], sys.argv[3])
