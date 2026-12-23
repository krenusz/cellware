"""LEAD-1216 synthetic sample-size check at macaque clone counts. Made-up clones only: no data file is read.

Question: with 555 train and 556 confirmation clones, how large must the three-way gain be before the registered
pipeline (20% tuning, frozen lambda, fold-local rare merge, cross-fit, g_test) finds it, and does it stay quiet when
there is no three-way term? Plan and stop rules: DRAFT_LEAD1216_SIZECHECK_2026-12-22.md.

This is an exploratory screen (400 null and 100 effect sets per line). It does not replace the registered S1b and S1d.

  python -I experiments/lead1216_sizecheck.py --mixing OUT.json          # sampler check, must pass before the lines run
  python -I experiments/lead1216_sizecheck.py --list                     # the scenario x dose lines
  python -I experiments/lead1216_sizecheck.py SCENARIO DOSE OUT.json     # one line = one Actions job
  python -I experiments/lead1216_sizecheck.py --summarise DIR OUT.json   # applies the frozen rules
  python -I experiments/lead1216_sizecheck.py --selftest                 # wiring only, about a minute
"""
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.stats import binomtest, norm  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lead1216_core as lc  # noqa: E402
from power import mean_power  # noqa: E402

TRAIN = (22, 132, 196, 205)          # eligible train clones per donor (oracle counts); each donor has one stage only,
CONF = (21, 132, 192, 211)           # so the donor columns already carry stage. CONF: the same donors in the A+B union
NLIB, NGUIDE, SWEEPS, SEED0 = 10, 8, 200, 20261222
REPS_NULL, REPS_ALT, PAIR_REPS, MIN_CARRIERS = 400, 100, 40, 300
DOSES = (0, 1, 2, 3, 4)              # index into the W norm grid; 0 is the null
W_NORM = (0.0, 8.0, 16.0, 32.0, 64.0)  # Frobenius norm of the centred W array
BASE = dict(K=8, skew=False, J=1.5, off=0.3, size="mixed", W="diffuse", err="none", capture=1.0, merged=0.0)
HARD = dict(skew=True, J=3.0, size="small", err="clone")
SCEN = {
    "base": {}, "K3": dict(K=3), "K6": dict(K=6), "K12": dict(K=12), "skew": dict(skew=True), "strongJ": dict(J=3.0),
    "offsets": dict(off=0.6), "small": dict(size="small"), "W_one": dict(W="one"), "W_same": dict(W="same"),
    "err_cell": dict(err="cell"), "err_clone": dict(err="clone"), "err_library": dict(err="library"),
    "err_missing": dict(err="missing"), "capture": dict(capture=0.5), "merged": dict(merged=0.1),
    "hard": dict(HARD), "hard_K6": dict(HARD, K=6), "hard_one": dict(HARD, W="one"), "hard_offsets": dict(HARD, off=0.6),
}
# In these the clones are pairwise but the RECORDED labels need not be: a rejection is a false biological finding.
DISTORTED = {s for s, c in SCEN.items() if c.get("err", "none") != "none" or "capture" in c or "merged" in c}
PASS_SHARE = 0.8                     # share of replicates that must pass every registered gate AND the A+B test
MIX_CLONES, MIX_ALPHA = 10, 0.01     # sampler check: times the train strata, and its overall error rate


def cfg(name):
    return dict(BASE, **SCEN[name])


def truth(c, dose):
    """Fixed parameters of a scenario: pairwise part and one frozen, centred W direction of the given norm."""
    rng = np.random.default_rng(SEED0)
    fixed = len(TRAIN) - 1 + NGUIDE - 1                     # library columns are fitted, but their truth comes from off_l
    D = lc.Design(c["K"], fixed + NLIB - 1)
    K, th = D.K, np.zeros(D.n_params)
    th[np.arange(K) * D.nh] = -0.35 * np.arange(K) if c["skew"] else rng.normal(0, 0.2, K)
    for k in range(K):
        th[k * D.nh + 1: k * D.nh + 1 + fixed] = rng.normal(0, 0.2, fixed)
    for s, (a, b) in enumerate(D.pairs):
        th[D.J0 + s] = c["J"] if a == b else rng.normal(0, 0.2 * c["J"])
        th[D.Jp0 + s] = rng.normal(0, 0.1)
    w = np.zeros(D.n_params)
    if c["W"] == "diffuse":
        w[D.W0:] = rng.normal(size=len(D.triples))
    else:                                                  # one distinct triple, or one same-label triple
        w[D.W0 + D.triples.index((0, 1, 2) if c["W"] == "one" else (0, 0, 0))] = 1.0
    v = D.phi(w) * D.phi_w                                  # pure three-way part only
    return D, D.project(th) + D.Bas @ (v / np.linalg.norm(v) * W_NORM[dose])


def sizes(kind, n, rng):
    if kind == "small":                                    # about 60% of clones at the minimum of three cells
        return 3 + np.minimum(rng.geometric(0.6, n) - 1, 20)
    return 3 + np.minimum(rng.poisson(2.3, n), 20)


def lib_errors(K, rng):
    """Accuracy and favoured wrong label of each library. Drawn once per replicate: train and A+B share libraries."""
    return rng.uniform(0.76, 0.98, NLIB), rng.integers(1, K, NLIB)


def record(L, lib, c, lib_err, rng):
    """Label errors at about 87% mean accuracy. L: (n, maxN) true labels, -1 beyond the clone size."""
    K, kind = c["K"], c["err"]
    if kind == "none":
        return L
    n, m = L.shape
    near = (L + 1) % K                                     # the usual wrong label
    wrong = np.where(rng.random((n, m)) < 0.7, near, (L + rng.integers(1, K, (n, m))) % K)
    acc = np.linspace(0.77, 0.97, K)[L]
    if kind == "clone":                                    # 30% of clones are poor, all their errors go one way
        bad = rng.random(n) < 0.3
        acc = np.where(bad[:, None], 0.60, 0.98)
        wrong = np.where(bad[:, None], rng.integers(0, K, n)[:, None], wrong)
    elif kind == "library":                                # accuracy and favoured wrong label differ by library
        acc = np.broadcast_to(lib_err[0][lib][:, None], (n, m))
        wrong = (L + lib_err[1][lib][:, None]) % K
    out = np.where(rng.random((n, m)) < acc, L, wrong)
    if kind == "missing":                                  # the classifier does not know the last type
        out = np.where(L == K - 1, 0, out)
    return np.where(L < 0, -1, out)


def draw(D, th, c, strata, off_d, off_l, lib_err, rng, start="uniform"):
    """One clone set with donor and library offsets shared by all of its clones. start: sampler start, "uniform" or
    "single" (every clone begins with one label), used by the mixing check."""
    n = sum(strata)
    don = np.repeat(np.arange(len(strata)), strata)
    lib = rng.integers(0, NLIB, n)                         # libraries crossed with donors
    guide = rng.integers(0, NGUIDE, n)
    X = np.hstack([np.eye(len(strata))[don][:, 1:], np.eye(NGUIDE)[guide][:, 1:], np.eye(NLIB)[lib][:, 1:]])
    N = sizes(c["size"], n, rng)
    Nt = np.ceil(N / c["capture"]).astype(int)             # cells in the whole clone before capture
    Bg = []
    for d in range(len(strata)):
        for q in range(NLIB):
            t = th.copy()
            t[np.arange(D.K) * D.nh] += off_d[d] + off_l[q]
            Bg.append(D.B(D.project(t)))
    grp = don * NLIB + lib

    def sample():
        init = lc.init_labels(Nt, D.K, rng, "uniform")
        if start == "single":
            init = np.where(init >= 0, rng.integers(0, D.K, n)[:, None], -1)
        L, _ = lc.gibbs(D, np.stack(Bg), grp, Nt, X, rng, SWEEPS, init)
        keys = np.where(L >= 0, rng.random(L.shape), 2.0)  # random cells of the clone are the captured ones
        L = np.take_along_axis(L, np.argsort(keys, axis=1), axis=1)[:, : N.max()]
        return np.where(np.arange(N.max())[None] < N[:, None], L, -1)

    L = sample()
    if c["merged"]:                                        # two unrelated clones recorded as one
        two = (rng.random(n) < c["merged"])[:, None] & (np.arange(N.max())[None] % 2 == 1)
        L = np.where(two, sample(), L)
    L = record(L, lib, c, lib_err, rng)
    v = L >= 0
    return lc.Clones(np.repeat(np.arange(n), N), L[v], X, D.K), don


def mixing(out):
    """Does the sampler forget its start? Same truth from two opposite starts. Compares per clone: one type only,
    concentration, the share of each type (chains stuck in different types would differ here), and the products of
    two and three neighbouring types. Run before the lines; a failure means more sweeps, not a result."""
    res, total = {}, 2 * sum(2 + 3 * cfg(s)["K"] for s in SCEN)
    zmax = float(norm.isf(MIX_ALPHA / (2 * total)))        # two-sided, corrected for every comparison made here
    for i, s in enumerate(SCEN):
        c = dict(cfg(s), err="none", merged=0.0)           # capture stays: its clones are twice as large in the sampler
        for dose in (DOSES[0], DOSES[-1]):
            rng = np.random.default_rng([SEED0 + 1, i, dose])
            D, th = truth(c, dose)
            off_d, off_l = rng.normal(0, c["off"], (len(TRAIN), D.K)), rng.normal(0, c["off"], (NLIB, D.K))
            st = []
            for start in ("uniform", "single"):
                cl, _ = draw(D, th, c, [MIX_CLONES * x for x in TRAIN], off_d, off_l, None, rng, start)
                f = np.zeros((cl.nc, D.K))
                np.add.at(f, (cl.cc, cl.lab), 1.0)
                f /= f.sum(1, keepdims=True)
                f1, f2 = np.roll(f, -1, axis=1), np.roll(f, -2, axis=1)
                st.append(np.vstack([f.max(1) == 1.0, (f ** 2).sum(1), f.T, (f * f1).T, (f * f1 * f2).T]).astype(float))
            se = np.sqrt(sum(x.var(axis=1, ddof=1) / x.shape[1] for x in st))
            diff = st[0].mean(1) - st[1].mean(1)
            z = np.where(diff == 0, 0.0, diff / np.maximum(se, 1e-12))
            res[f"{s}/{dose}"] = {"diff": diff.tolist(), "z": z.tolist(), "ok": bool((np.abs(z) <= zmax).all())}
    r = {"sweeps": SWEEPS, "zmax": zmax, "ok": all(x["ok"] for x in res.values()),
         "failed": [k for k, x in res.items() if not x["ok"]], "lines": res}
    with open(out, "w") as f:
        json.dump(r, f, indent=1)
    print(json.dumps({k: r[k] for k in ("sweeps", "ok", "failed")}))
    return r["ok"]


def pair_gain(cl, clones, lam):
    """Cross-fitted gain of the pairwise model over the no-coupling model, nats per cell, clone-weighted."""
    fs, tot = lc.folds(clones, 5, 0), np.zeros(cl.nc)
    for i, te in enumerate(fs):
        tr = np.concatenate([f for j, f in enumerate(fs) if j != i])
        mp, K = lc.rare_map(cl.lab[cl.cells(tr)], cl.K0)
        D, Z, y, _ = cl.design_cells(tr, mp, K)
        _, Zt, yt, ct = cl.design_cells(te, mp, K)
        Z1, Zt1 = Z.copy(), Zt.copy()
        Z1[:, D.cf:] = Zt1[:, D.cf:] = 0.0                 # no information from the other cells
        a = lc.logp(D, lc.fit(D, Z, y, lam, three=False), Zt, yt)
        b = lc.logp(D, lc.fit(D, Z1, y, lam, three=False), Zt1, yt)
        np.add.at(tot, ct, a - b)
    return float((tot[clones] / cl.N[clones]).mean())


def one(args):
    name, dose, rep = args
    c = cfg(name)
    rng = np.random.default_rng([SEED0, sorted(SCEN).index(name), dose, rep])
    D, th = truth(c, dose)
    off_d, off_l = rng.normal(0, c["off"], (len(TRAIN), D.K)), rng.normal(0, c["off"], (NLIB, D.K))
    lib_err = lib_errors(D.K, rng)
    tr, don = draw(D, th, c, TRAIN, off_d, off_l, lib_err, rng)
    cf, _ = draw(D, th, c, CONF, off_d, off_l, lib_err, rng)
    r0 = np.random.default_rng(0)                          # registered tuning subset: 20% per donor, seed 0
    tun = np.concatenate([r0.permutation(np.flatnonzero(don == d))[: round(0.2 * s)] for d, s in enumerate(TRAIN)])
    sco = np.setdiff1d(np.arange(tr.nc), tun)
    carriers = sum(len(np.unique(tr.lab[x])) > 1 for x in tr.cells_of)
    try:
        l2, l3, _ = lc.tune(tr, tun)
        g = lc.crossfit_gain(tr, sco, l2, l3)
        h = lc.crossfit_gain(cf, np.arange(cf.nc), l2, l3)
        pg = pair_gain(cf, np.arange(cf.nc), l2) if rep < PAIR_REPS else None
    except RuntimeError as e:
        return {"rep": rep, "failed": str(e)[:80]}
    a, b = lc.g_test(g), lc.g_test(h)
    big = g[tr.N[sco] > 3]
    # registered stop S1d, by the normal approximation: 80% power at the union size with half the train gain
    pw = mean_power(a["G"] / 2, float(g.std(ddof=1)), {"u": cf.nc}, alpha=0.05) if g.std() > 0 else 0.0
    mp, _ = lc.rare_map(tr.lab, tr.K0)                     # count types that hold cells, not declared ones
    parts = {"carriers": carriers >= MIN_CARRIERS, "levels": len(np.unique(mp[tr.lab])) >= 3,
             "train": bool(a["reject"] and a["G"] > 0 and big.mean() > 0), "power": bool(pw >= 0.8)}
    return {"rep": rep, "G_train": a["G"], "G_conf": b["G"], "sd_train": float(g.std(ddof=1)),
            "sd_conf": float(h.std(ddof=1)), "reject": bool(b["reject"]),
            "carriers": int(carriers), "lam": [l2, l3], "pair_gain": pg, **{"ok_" + k: v for k, v in parts.items()},
            "ok_all": all(parts.values())}


def run(name, dose, out, reps=None, workers=None):
    t0 = time.time()
    reps = reps or (REPS_NULL if dose == 0 else REPS_ALT)
    with ProcessPoolExecutor(workers or os.cpu_count() or 1) as ex:
        rows = list(ex.map(one, [(name, dose, r) for r in range(reps)], chunksize=2))
    ok = [r for r in rows if "failed" not in r]
    mean = lambda k: float(np.mean([r[k] for r in ok])) if ok else None  # noqa: E731
    pg = [r["pair_gain"] for r in ok if r["pair_gain"] is not None]
    res = {"scenario": name, "dose": dose, "config": cfg(name), "w_norm": W_NORM[dose], "reps": reps,
           "failed": reps - len(ok), "rejects": sum(r["reject"] for r in ok), "reject_share": mean("reject"),
           "pair_gain": float(np.mean(pg)) if pg else None,
           **{k: mean(k) for k in ("G_conf", "sd_conf", "G_train", "sd_train", "carriers", "ok_carriers", "ok_levels",
                                   "ok_train", "ok_power", "ok_all")},
           "both_n": sum(r["ok_all"] and r["reject"] for r in ok),      # a failed fit counts as not passing
           "seconds": round(time.time() - t0), "rows": rows}
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f)
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "config")}))
    return res


def mde80(lines):
    """Descriptive only: A+B gain at 80% rejection of the A+B test alone, interpolated over the doses, or None."""
    for lo, hi in zip(lines, lines[1:], strict=False):
        if hi["reject_share"] >= 0.8 > lo["reject_share"]:
            f = (0.8 - lo["reject_share"]) / (hi["reject_share"] - lo["reject_share"])
            return {k: lo[k] + f * (hi[k] - lo[k]) for k in ("G_conf", "pair_gain", "w_norm")}
    return None


def ci(k, n):
    r = binomtest(k, n).proportion_ci(method="wilson")
    return [round(float(r.low), 3), round(float(r.high), 3)]


def load(rs):
    """Line results keyed by (scenario, dose). A duplicate line or an incomplete replicate list is an error."""
    by = {}
    for x in rs:
        k = (x["scenario"], x["dose"])
        if k in by or sorted(r["rep"] for r in x["rows"]) != list(range(x["reps"])):
            raise ValueError(f"duplicate or incomplete line {k}")
        by[k] = x
    return by


def summarise(by):
    """Frozen rules. by: {(scenario, dose): line result}. Any missing or failed-fit line makes the run invalid."""
    want = {(s, d) for s in SCEN for d in DOSES}
    bad = [f"{s}/{d}" for s, d in sorted(want) if (s, d) not in by or by[s, d]["failed"] > 0.01 * by[s, d]["reps"]
           or by[s, d]["reps"] != (REPS_NULL if d == 0 else REPS_ALT) or by[s, d]["config"] != cfg(s)]
    if bad:
        return {"verdict": "INVALID", "lines": bad}
    table = {}
    for s in SCEN:
        ls = [by[s, d] for d in DOSES]
        n0 = ls[0]["reps"] - ls[0]["failed"]
        p = binomtest(ls[0]["rejects"], n0, 0.05, alternative="greater").pvalue
        m, share = mde80(ls), [x["both_n"] / x["reps"] for x in ls]
        # lowest strength at which the whole registered path passes, there and at every higher strength
        d = next((d for d in DOSES[1:] if min(share[d:]) >= PASS_SHARE), None)
        w = None if d is None else ls[d]
        table[s] = {"distorted": s in DISTORTED, "false_positive_share": ls[0]["reject_share"],
                    "false_positive_ci": ci(ls[0]["rejects"], n0), "false_positive_excess": bool(p < 0.05 / len(SCEN)),
                    "full_path_share": share, "full_path_ci": [ci(x["both_n"], x["reps"]) for x in ls],
                    "carriers_share": [x["ok_carriers"] for x in ls],
                    "carriers_ci": [ci(round(x["ok_carriers"] * (x["reps"] - x["failed"])), x["reps"] - x["failed"]) for x in ls],
                    "feasible": d is not None, "dose": d, "nonmonotone": d is None and max(share[1:]) >= PASS_SHARE,
                    "train_G": w and w["G_train"], "train_G_sd_units": w and w["G_train"] / w["sd_train"],
                    "train_G_over_pair": w and (w["G_train"] / w["pair_gain"] if w["pair_gain"] > 0 else None),
                    "look_only_mde80": m}
    clean = [s for s in SCEN if s not in DISTORTED]
    if any(table[s]["false_positive_excess"] for s in clean):
        v = "STOP_TEST: the test itself rejects too often at these sizes"
    elif not any(table[s]["feasible"] or table[s]["nonmonotone"] for s in clean):
        v = "NO_POWER_IN_GRID: no scenario with correct labels passes the full path at any tested strength"
    elif any(table[s]["false_positive_excess"] for s in DISTORTED):
        v = "FIX_LABELS: name the distortions that create false three-way signal and bound them before real counting"
    elif not any(table[s]["feasible"] for s in clean):
        v = "NONMONOTONE: the full path passes at some strength but fails again at a higher one; find out why first"
    elif not any(table[s]["feasible"] for s in SCEN if s.startswith("hard")):
        v = "NARROW: feasible only under favourable conditions; measure those conditions first"
    else:
        v = "CONDITIONAL_FEASIBILITY: the full path can pass if the real train gain reaches the listed size; H26 stays open"
    return {"verdict": v, "table": table}


def selftest():
    for s in SCEN:                                         # every scenario builds, W is pure and has the stated norm
        D, th = truth(cfg(s), 2)
        ph = D.phi(th - truth(cfg(s), 0)[1])
        assert np.allclose(ph[~D.phi_w], 0) and np.isclose(np.linalg.norm(ph), W_NORM[2]), s
    rng = np.random.default_rng(1)
    for e in ("cell", "clone", "library", "missing"):
        L = rng.integers(0, 8, (4000, 5))
        L[:, 4] = -1
        o = record(L, rng.integers(0, NLIB, 4000), dict(BASE, err=e), lib_errors(8, rng), rng)
        acc = (o == L)[:, :4].mean()
        assert (o[:, 4] == -1).all() and o.max() < 8 and 0.7 < acc < 0.95, (e, acc)
    for s in ("capture", "merged"):                        # cell counts and strata are kept
        D, th = truth(cfg(s), 0)
        z = np.zeros((NLIB, D.K))
        cl, don = draw(D, th, cfg(s), TRAIN, z[:4], z, None, rng, "single" if s == "capture" else "uniform")
        assert cl.nc == 555 and cl.N.min() == 3 and np.bincount(don).tolist() == list(TRAIN), s
        assert cl.X.shape[1] == D.p == 3 + 7 + 9 and np.linalg.matrix_rank(cl.X) == D.p, s
    a, b = one(("K3", 0, 0)), one(("K3", 0, 0))
    assert a == b, "a replicate must be reproducible"
    fake = {(s, d): dict(config=cfg(s), reps=REPS_NULL if d == 0 else REPS_ALT, failed=0, rejects=20, ok_carriers=1.0,
                         both_n=[0, 10, 85, 95, 99][d], reject_share=[0.05, 0.3, 0.9, 1, 1][d], G_conf=0.002 * d,
                         G_train=0.002 * d, sd_train=0.02, pair_gain=0.1, w_norm=W_NORM[d]) for s in SCEN for d in DOSES}
    r = summarise(fake)
    assert r["verdict"].startswith("CONDITIONAL_FEASIBILITY") and r["table"]["base"]["dose"] == 2
    assert np.isclose(r["table"]["base"]["train_G_sd_units"], 0.2)
    dip = {k: dict(v, both_n=50) if k[1] == 3 else v for k, v in fake.items()}
    assert summarise(dip)["table"]["base"]["dose"] == 4, "a strength counts only if all higher ones pass too"
    f2 = dict(fake)
    f2["err_clone", 0] = dict(fake["base", 0], config=cfg("err_clone"), rejects=300)
    assert summarise(f2)["verdict"].startswith("FIX_LABELS")
    f3 = dict(fake)
    f3["base", 0] = dict(fake["base", 0], rejects=300)
    assert summarise(f3)["verdict"].startswith("STOP_TEST")
    f4 = {k: dict(v, both_n=v["reps"] // 10) for k, v in fake.items()}   # the A+B test alone rejects, the gates do not pass
    assert summarise(f4)["verdict"].startswith("NO_POWER_IN_GRID")
    f7 = {k: dict(v, both_n=60) if k[1] == 4 else v for k, v in fake.items()}   # passes at 2 and 3, fails at 4
    assert summarise(f7)["verdict"].startswith("NONMONOTONE")
    f5 = dict(fake)
    del f5["base", 1]
    assert summarise(f5)["verdict"] == "INVALID"
    f6 = {k: dict(v, both_n=0) if k[0].startswith("hard") else v for k, v in fake.items()}
    assert summarise(f6)["verdict"].startswith("NARROW")
    line = dict(scenario="base", dose=0, reps=2, rows=[{"rep": 0}, {"rep": 1}])
    assert list(load([line])) == [("base", 0)]
    for broken in ([line, line], [dict(line, rows=[{"rep": 0}, {"rep": 0}])], [dict(line, rows=[{"rep": 0}])]):
        try:
            load(broken)
        except ValueError:
            continue
        raise AssertionError("duplicate or incomplete lines must be refused")
    print("selftest OK", {k: a[k] for k in ("G_train", "G_conf", "carriers", "pair_gain")})


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["--selftest"]:
        selftest()
    elif a == ["--list"]:
        print("\n".join(f"{s} {d}" for s in SCEN for d in DOSES))
    elif len(a) == 2 and a[0] == "--mixing":
        sys.exit(not mixing(a[1]))
    elif len(a) == 3 and a[0] == "--summarise":
        rs = [json.load(open(f)) for f in glob.glob(os.path.join(a[1], "*.json"))]
        try:
            r = summarise(load([x for x in rs if "scenario" in x]))      # the sampler-check file has no scenario
        except ValueError as e:
            r = {"verdict": "INVALID", "lines": [str(e)]}
        json.dump(r, open(a[2], "w"), indent=1)
        print(json.dumps(r, indent=1))
        sys.exit(r["verdict"] == "INVALID")
    elif len(a) == 3 and a[0] in SCEN and int(a[1]) in DOSES:
        run(a[0], int(a[1]), a[2])
    else:
        sys.exit(__doc__)
