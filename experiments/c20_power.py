"""C20 S0: power gate for the real tree geometry (simulation only; positions are structure, no outcomes).

Reuses the C19 route-B generator and the S3B constant-m fit (c19b_sim.py), tree shape a (two sister pairs per quartet), with
 (1) real quartet positions in native pixels (train founders only, results_c19/c20_geom/ttt_train_geometry.csv, SHA256 checked);
 (2) a founder random effect on the latent state: x = sqrt(1-f) y + sqrt(f) b_founder, y the C19 model vector, b standard normal,
     the same for all four cells of every quartet of a founder (between-founder variance share f; unit marginal variance kept);
 (3) a founder-clustered sandwich SE for kappa (CR1: G/(G-1) times A^-1 B A^-1, scores by central differences, A the numeric
     Hessian at the S3B point m_use = max(m_hat, 0.02)).
Distances are fitted in units of 50 px (fit L bounds 0.05 to 20 = 2.5 to 1000 px); the true L in px is converted to units.
Sample size: "train" = the 64 train founders as is; "look" = 97 founders resampled with replacement (each draw is its own cluster
and gets its own founder effect). Geometry sets: frame1 (x, y), frame2 (x2, y2; quartets with blank x2 dropped).
Power = share of ALL sims with |kappa-hat / SE_sandwich| > 1.96 (a failed fit does not reject); share among fits also reported.
Gate (H19): power >= 0.8 at kappa 0.6, look size, f 0.3, L 50 px, per geometry set.

Usage (repo root):  uv run python -I experiments/c20_power.py selftest
                    uv run python -I experiments/c20_power.py sim SCEN GEOM F KAPPA LPX PART NSIMS OUT.json
                    uv run python -I experiments/c20_power.py report DIR
"""
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c19b_sim as c  # noqa: E402

GEOM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_c19", "c20_geom", "ttt_train_geometry.csv")
GEOM_SHA = "be5a3551a3a8d4b6c0b78155ac42e7abfb5938e4f84781c6462d4e75840bef68"
UNIT = 50.0  # px per fit distance unit
M0 = 0.1
NLOOK = 97


def load_geometry(path=GEOM):
    raw = open(path, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == GEOM_SHA, "geometry file SHA256 mismatch"
    rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
    q = {}
    for r in rows:
        q.setdefault(r["quartet_id"], {})[int(r["cell"])] = r
    out = {"frame1": {}, "frame2": {}}
    for qid, cc in q.items():
        assert sorted(cc) == [0, 1, 2, 3]
        fk = cc[0]["founder_key"]
        for name, (kx, ky) in (("frame1", ("x", "y")), ("frame2", ("x2", "y2"))):
            if cc[0][kx] == "":
                continue
            p = np.array([[float(cc[i][kx]), float(cc[i][ky])] for i in range(4)])
            out[name].setdefault(fk, []).append(np.linalg.norm(p[c.I6] - p[c.J6], axis=1))
    return {k: {f: np.array(v) for f, v in sorted(d.items())} for k, d in out.items()}


def draw_clusters(geo, scen, rng):
    """Returns (d_px (n, 6), cluster ids (n,))."""
    fk = list(geo)
    if scen == "train":
        sel = list(range(len(fk)))
    else:
        sel = list(rng.integers(0, len(fk), NLOOK))
    ds, cl = [], []
    for j, i in enumerate(sel):
        ds.append(geo[fk[i]])
        cl.append(np.full(len(geo[fk[i]]), j))
    return np.concatenate(ds), np.concatenate(cl)


def gen(d, kappa, Ltrue, m, f, cl, rng):
    """d in fit units; Ltrue in the same units. Draw order as c19b_sim.simulate (standard_normal((n, 4))), then founder effects."""
    pw = c.powers("a")
    q = kappa * kappa * c.RHO0 ** pw + (1 - kappa * kappa) * ((1 - m) * np.exp(-d / Ltrue) + m * (pw == 2))
    y = np.einsum("nij,nj->ni", np.linalg.cholesky(c.cov_of(q)), rng.standard_normal((len(d), 4)))
    if f > 0:
        ng = int(cl.max()) + 1
        b = rng.standard_normal(ng)[cl][:, None]
        return np.sqrt(1 - f) * y + np.sqrt(f) * b
    return y


def nll_rows(th, x, d, power):
    cov = c.cov_of(c.corr_q(th, d, power))
    chol = np.linalg.cholesky(cov)
    logdet = 2 * np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1)
    yy = np.linalg.solve(chol, x[..., None])[..., 0]
    return 0.5 * (logdet + (yy * yy).sum(axis=1))


def fit_sand(x, d, cl):
    """S3B fit (c19b fit_free_m) plus the founder-clustered sandwich SE of kappa. Returns dict with se_naive, se_sand."""
    pw = c.powers("a")
    r = c.fit_free_m(x, d, pw)
    r["se_naive"] = r.pop("se")
    r["se_sand"] = float("nan")
    if r["fail"] or not np.isfinite(r["se_naive"]):
        return r
    pt = np.array([r["kappa"], r["rho"], r["L"], max(r["m_hat"], 0.02)])
    H = c.num_hessian(lambda t: c.nll_total(t, x, d, pw), pt, h=np.array([2e-3, 2e-3, 5e-3, 1e-2]))
    h = 1e-4
    S = np.zeros((len(x), 4))
    for a in range(4):
        tp, tm = pt.copy(), pt.copy()
        tp[a] += h
        tm[a] -= h
        S[:, a] = (nll_rows(tp, x, d, pw) - nll_rows(tm, x, d, pw)) / (2 * h)
    G = int(cl.max()) + 1
    sc = np.zeros((G, 4))
    np.add.at(sc, cl, S)
    B = sc.T @ sc
    try:
        Ai = np.linalg.inv(H)
        V = Ai @ B @ Ai * G / (G - 1)
        r["se_sand"] = float(np.sqrt(V[0, 0]))
    except np.linalg.LinAlgError:
        pass
    return r


# ---- amendment 1: founder shared variance component in the fitted model -------------------------------------------------
BOUNDS_A = c.BOUNDS4 + [(0.0, 0.95)]  # (kappa, rho, L, logit m, f)
STARTS_A = [s0 + (fs,) for s0, fs in zip(c.STARTS4, (0.05, 0.2, 0.4, 0.1))]
H_A = np.array([2e-3, 2e-3, 5e-3, 1e-2, 5e-3])


def make_groups(cl):
    """Founders grouped by number of quartets: list of (quartet index array (Gn, nq), cluster ids (Gn,)). cl is contiguous."""
    G = int(cl.max()) + 1
    starts = np.searchsorted(cl, np.arange(G))
    sizes = np.diff(np.append(starts, len(cl)))
    out = []
    for nq in np.unique(sizes):
        cid = np.where(sizes == nq)[0]
        out.append((starts[cid][:, None] + np.arange(nq)[None, :], cid))
    return out, G


def nll_founders(th, x, d, power, groups, G):
    """Per-founder negative log likelihood; cov of a founder's 4*nq cells = (1-f) blockdiag(C_q) + f * ones. th = (kappa, rho, L, m, f)."""
    f = th[4]
    cov = c.cov_of(c.corr_q(th[:4], d, power))
    out = np.zeros(G)
    for idx, cid in groups:
        gn, nq = idx.shape
        big = np.zeros((gn, 4 * nq, 4 * nq))
        for j in range(nq):
            big[:, 4 * j:4 * j + 4, 4 * j:4 * j + 4] = cov[idx[:, j]]
        big = (1 - f) * big + f
        try:
            chol = np.linalg.cholesky(big)
        except np.linalg.LinAlgError:
            return np.full(G, 1e12 / G)
        xv = x[idx].reshape(gn, 4 * nq)
        y = np.linalg.solve(chol, xv[..., None])[..., 0]
        out[cid] = 0.5 * (2 * np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1) + (y * y).sum(axis=1))
    return out


def fit_sand_a(x, d, cl):
    """Amended fit: S3B model + founder variance share f (ML jointly with kappa, rho, L, m); founder-clustered sandwich SE (CR1) for kappa."""
    groups, G = make_groups(cl)
    pw = c.powers("a")
    n = len(x)
    expit = c.expit

    def nllf(t):
        return nll_founders((t[0], t[1], t[2], expit(t[3]), t[4]), x, d, pw, groups, G).sum()

    best = None
    for s0 in STARTS_A:
        r = c.minimize(lambda t: nllf(t) / n, s0, method="L-BFGS-B", bounds=BOUNDS_A, options=dict(ftol=1e-13, gtol=1e-9, maxiter=400))
        if np.isfinite(r.fun) and r.fun < 1e11 and (best is None or r.fun < best.fun):
            best = r
    nan = float("nan")
    if best is None:
        return dict(kappa=nan, rho=nan, L=nan, m_hat=nan, f_hat=nan, se_naive=nan, se_sand=nan, fail=True, reason="no finite fit")
    th = best.x
    out = dict(kappa=float(th[0]), rho=float(th[1]), L=float(th[2]), m_hat=float(expit(th[3])), f_hat=float(th[4]), se_naive=nan, se_sand=nan, fail=False, reason="")
    # reason logging (diagnostic only; no effect on the fit or on which fits count as failures)
    out.update(nonconv=bool(not best.success and best.status != 0),
               at_kappa=bool(abs(th[0] - BOUNDS_A[0][0]) < 1e-6 or abs(th[0] - BOUNDS_A[0][1]) < 1e-6),
               at_rho=bool(abs(th[1] - BOUNDS_A[1][0]) < 1e-6 or abs(th[1] - BOUNDS_A[1][1]) < 1e-6),
               at_L=bool(abs(th[2] - BOUNDS_A[2][0]) < 1e-6 or abs(th[2] - BOUNDS_A[2][1]) < 1e-6),
               f_at0=bool(th[4] < 1e-6), f_athi=bool(th[4] > BOUNDS_A[4][1] - 1e-6), nonpd=False, se_nonfinite=False)
    if not best.success and best.status != 0:
        out.update(fail=True, reason="not converged")
    if any(abs(th[i] - lo) < 1e-6 or abs(th[i] - hi) < 1e-6 for i, (lo, hi) in enumerate(c.BOUNDS[:3])):
        out.update(fail=True, reason="at bound")
    # diagnostic SE (se_sand_d) is computed for every fit with an invertible Hessian, failed or not; fail/reason and se_sand keep their meaning
    pt = np.array([th[0], th[1], th[2], max(out["m_hat"], 0.02), max(th[4], 0.02)])

    def nll_p(t):
        return nll_founders(t, x, d, pw, groups, G).sum()

    A = c.num_hessian(nll_p, pt, h=H_A)
    try:
        np.linalg.cholesky(A)
        pd = True
    except np.linalg.LinAlgError:
        pd = False
        out.update(nonpd=True)
        if not out["fail"]:
            out.update(fail=True, reason="Hessian not PD")
    S = np.zeros((G, 5))
    hh = 1e-4
    for a in range(5):
        tp, tm = pt.copy(), pt.copy()
        tp[a] += hh
        tm[a] -= hh
        S[:, a] = (nll_founders(tp, x, d, pw, groups, G) - nll_founders(tm, x, d, pw, groups, G)) / (2 * hh)
    try:
        Ai = np.linalg.inv(A)
        sn = float(np.sqrt(Ai[0, 0])) if Ai[0, 0] >= 0 else nan
        ss = float(np.sqrt((Ai @ (S.T @ S) @ Ai)[0, 0] * G / (G - 1)))
    except np.linalg.LinAlgError:
        sn = ss = nan
    out["se_sand_d"] = ss
    out["se_nonfinite"] = bool(not (np.isfinite(ss) and np.isfinite(sn)))
    if not out["fail"]:
        out["se_naive"], out["se_sand"] = sn, ss
    return out


def run_cell(geo, scen, f, kappa, lpx, part, nsims, base=20261207, amend=False):
    out = []
    for i in range(nsims):
        seed = base + 100000 * part + i + 1000 * int(round(kappa * 10)) + 10 ** 6 * int(round(f * 10)) + 10 ** 7 * (1 if scen == "look" else 0) + 10 ** 8 * int(lpx)
        rng = np.random.default_rng(seed)
        dpx, cl = draw_clusters(geo, scen, rng)
        d = dpx / UNIT
        x = gen(d, kappa, lpx / UNIT, M0, f, cl, rng)
        r = fit_sand_a(x, d, cl) if amend else fit_sand(x, d, cl)
        r["seed"] = seed
        out.append(r)
    return out


def cell_summary(rows, kappa):
    n = len(rows)
    good = [r for r in rows if not r["fail"] and np.isfinite(r["se_sand"])]
    k = np.array([r["kappa"] for r in good])
    ss = np.array([r["se_sand"] for r in good])
    sn = np.array([r["se_naive"] for r in good])
    rej = int(np.sum(k / ss > 1.96)) if len(good) else 0
    return dict(n=n, fits=len(good), fail=1 - len(good) / n, bias=float(k.mean() - kappa) if len(k) else float("nan"),
                sd=float(k.std(ddof=1)) if len(k) > 1 else float("nan"), se_sand=float(ss.mean()) if len(k) else float("nan"),
                se_naive=float(sn.mean()) if len(k) else float("nan"),
                cov_sand=float(np.mean(np.abs(k - kappa) <= 1.96 * ss)) if len(k) else float("nan"),
                cov_naive=float(np.mean(np.abs(k - kappa) <= 1.96 * sn)) if len(k) else float("nan"),
                power_all=rej / n, power_fits=rej / max(len(good), 1), se_le05=float(np.sum(ss <= 0.05)) / n)


def selftest():
    ok = True

    def check(name, cond, info):
        nonlocal ok
        ok &= bool(cond)
        print(("PASS " if cond else "FAIL ") + name + " " + info)

    geo = load_geometry()
    check("1 geometry SHA256 and structure", len(geo["frame1"]) == 64 and sum(len(v) for v in geo["frame1"].values()) == 200
          and sum(len(v) for v in geo["frame2"].values()) == 188, f"founders {len(geo['frame1'])}/{len(geo['frame2'])}, quartets "
          f"{sum(len(v) for v in geo['frame1'].values())}/{sum(len(v) for v in geo['frame2'].values())}")
    # (2) generator with f = 0 equals c19b simulate bit for bit on synthetic geometry (tree a, kappa 0.6, m 0.1)
    same = True
    for s in range(5):
        r1, r2 = np.random.default_rng(500 + s), np.random.default_rng(500 + s)
        x1, d1 = c.simulate("a", 0.6, r1, 300, m=0.1)
        d2 = c.distances("a", r2, 300)
        x2 = gen(d2, 0.6, 1.0, 0.1, 0.0, np.arange(300), r2)
        same &= bool(np.array_equal(x1, x2) and np.array_equal(d1, d2))
    check("2 f=0 synthetic: generator equals c19b simulate", same, "bitwise identical x and d over 5 seeds")
    # (3) fits equal c19b run_sims (S3B) exactly, and the naive SE is the S3B SE
    ref = c.run_sims("a", 0.6, 0, 6, 99, m=0.1, free_m=True)
    mine = []
    for i in range(6):
        seed = 99 + 100000 * 0 + 1000 * 6 + i
        rng = np.random.default_rng(seed)
        d = c.distances("a", rng, c.NTREES)
        x = gen(d, 0.6, 1.0, 0.1, 0.0, np.arange(c.NTREES), rng)
        mine.append(fit_sand(x, d, np.arange(c.NTREES)))
    eq = all((a["fail"] == b["fail"]) and (a["fail"] or (abs(a["kappa"] - b["kappa"]) < 1e-12 and abs(a["se"] - b["se_naive"]) < 1e-12)) for a, b in zip(ref, mine))
    check("3 f=0 synthetic: kappa-hat and SE equal the S3B run_sims", eq, f"{sum(not r['fail'] for r in mine)}/6 fits identical")
    ratio = np.mean([b["se_sand"] / b["se_naive"] for b in mine if not b["fail"]])
    check("4 f=0, each tree its own cluster: sandwich SE close to the naive SE", abs(ratio - 1) < 0.15, f"mean ratio {ratio:.3f}")
    # (5) S3B stored numbers at the same cell (tree a, kappa 0.6, m 0.1): mean kappa-hat and SD within MC error
    rows = []
    for p in (0, 1):
        fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_c19", "s3b", f"s3b_a_k06_m01_p{p}.json")
        if os.path.exists(fn):
            rows += json.load(open(fn))["rows"]
    if rows:
        g = [r for r in rows if not r["fail"]]
        run = []
        for i in range(60):
            rng = np.random.default_rng(777000 + i)
            d = c.distances("a", rng, c.NTREES)
            run.append(fit_sand(gen(d, 0.6, 1.0, 0.1, 0.0, np.arange(c.NTREES), rng), d, np.arange(c.NTREES)))
        gm = [r for r in run if not r["fail"]]
        km, ks = np.array([r["kappa"] for r in g]), np.array([r["kappa"] for r in gm])
        zb = (ks.mean() - km.mean()) / np.sqrt(km.var(ddof=1) / len(km) + ks.var(ddof=1) / len(ks))
        check("5 f=0 synthetic: kappa-hat mean and SD match the stored S3B cell within MC error", abs(zb) < 3 and 0.7 < ks.std(ddof=1) / km.std(ddof=1) < 1.4,
              f"stored n {len(km)} mean {km.mean():.4f} SD {km.std(ddof=1):.4f}; here n {len(ks)} mean {ks.mean():.4f} SD {ks.std(ddof=1):.4f}, z {zb:.2f}")
    # (6) founder effect: marginal variance 1 and within-founder correlation f
    rng = np.random.default_rng(3)
    dpx, cl = draw_clusters(geo["frame1"], "look", rng)
    big = np.tile(dpx / UNIT, (40, 1))
    clb = np.concatenate([cl + j * (cl.max() + 1) for j in range(40)])
    xb = gen(big, 0.3, 1.0, 0.0, 0.5, clb, np.random.default_rng(4))
    check("6 founder effect: unit variance", abs(xb.var() - 1) < 0.03, f"var {xb.var():.3f}")
    a0, a1 = xb[clb == 0], xb[clb == 1]
    first = xb[:, 0]
    pairs = [(first[clb == g][0], first[clb == g][-1]) for g in range(0, int(clb.max()) + 1) if (clb == g).sum() >= 2]
    pc = np.corrcoef(np.array(pairs).T)[0, 1]
    check("6b founder effect: cross-quartet correlation ~ f (0.5 minus decay)", 0.35 < pc < 0.6, f"corr {pc:.3f}")
    # (7) 12-sim smoke on real geometry (look size, f 0.3, L 50, kappa 0.6)
    rs = run_cell(geo["frame1"], "look", 0.3, 0.6, 50, 0, 12)
    gs = [r for r in rs if not r["fail"] and np.isfinite(r["se_sand"])]
    check("7 12-sim smoke, real geometry frame1, look, f 0.3, L 50, kappa 0.6", len(gs) >= 3,
          f"{len(gs)}/12 fits, kappa-hat mean {np.mean([r['kappa'] for r in gs]):.3f}, mean sandwich SE {np.mean([r['se_sand'] for r in gs]):.3f}, naive SE {np.mean([r['se_naive'] for r in gs]):.3f}")
    # (8) amendment 1: at f = 0 the amended fit reproduces the S3B-model kappa-hat (same data) within MC error; at f 0.3 f-hat recovers f
    for ff in (0.0, 0.3):
        ko, kn, fh = [], [], []
        for i in range(16):
            seed = 20261207 + i + 6000 + 10 ** 6 * int(round(ff * 10)) + 10 ** 7 + 10 ** 8 * 50
            rng = np.random.default_rng(seed)
            dpx, cl = draw_clusters(geo["frame1"], "look", rng)
            d = dpx / UNIT
            x = gen(d, 0.6, 1.0, M0, ff, cl, rng)
            a, o = fit_sand_a(x, d, cl), fit_sand(x, d, cl)
            if not a["fail"] and not o["fail"]:
                ko.append(o["kappa"]); kn.append(a["kappa"]); fh.append(a["f_hat"])
        ko, kn = np.array(ko), np.array(kn)
        if ff == 0.0:
            dz = (kn - ko).mean() / ((kn - ko).std(ddof=1) / np.sqrt(len(ko)))
            check("8a f=0: amended kappa-hat equals the S3B-model kappa-hat within MC error (paired)", abs(dz) < 3 and abs((kn - ko).mean()) < 0.02,
                  f"n {len(ko)}, mean diff {(kn - ko).mean():+.4f}, paired z {dz:.2f}, f-hat mean {np.mean(fh):.3f}")
        else:
            check("8b f=0.3: amended f-hat close to 0.3 and bias small", abs(np.mean(fh) - 0.3) < 0.1 and abs(kn.mean() - 0.6) < 0.1,
                  f"n {len(kn)}, f-hat mean {np.mean(fh):.3f}, kappa-hat mean {kn.mean():.3f} (S3B-model {ko.mean():.3f})")
    print("selftest", "PASS" if ok else "FAIL")
    return ok


def report(dirpath):
    cells = {}
    for fn in sorted(os.listdir(dirpath)):
        if fn.endswith(".json"):
            js = json.load(open(os.path.join(dirpath, fn)))
            cells.setdefault((js["scen"], js["geom"], js["f"], js["kappa"], js["lpx"]), []).extend(js["rows"])
    lines = ["C20 S0 power report (simulation, real train geometry; kappa-hat summaries over successful fits; power over all sims, a failed fit does not reject; "
             "SE = founder-clustered sandwich; frame1 200 quartets / frame2 188 quartets, 64 founders; look = 97 resampled founders)",
             "scen\tgeom\tf\tkappa\tL_px\tsims\tfails\tbias\tSD\tmean_SE\tmean_SE_naive\tcov\tcov_naive\tpower\tpower_fits\tSE<=0.05"]
    sm = {}
    for key in sorted(cells):
        s = sm[key] = cell_summary(cells[key], key[3])
        lines.append("\t".join(map(str, key[:2])) + f"\t{key[2]}\t{key[3]}\t{key[4]}\t{s['n']}\t{s['fail']:.3f}\t{s['bias']:+.4f}\t{s['sd']:.4f}\t{s['se_sand']:.4f}\t{s['se_naive']:.4f}\t"
                     f"{s['cov_sand']:.3f}\t{s['cov_naive']:.3f}\t{s['power_all']:.3f}\t{s['power_fits']:.3f}\t{s['se_le05']:.3f}")
    amend = "amend" in os.path.basename(os.path.abspath(dirpath))
    for geom in ("frame1", "frame2"):
        s = sm.get(("look", geom, 0.3, 0.6, 50))
        if s is None or s["n"] < 200:
            lines.append(f"GATE {geom} (look, f 0.3, L 50 px, kappa 0.6; power >= 0.8): incomplete")
        elif amend:
            ok3 = s["power_all"] >= 0.8 and abs(s["bias"]) <= 0.05 and s["cov_sand"] >= 0.90
            lines.append(f"GATE {geom} (look, f 0.3, L 50 px, kappa 0.6; power >= 0.8 and |bias| <= 0.05 and coverage >= 0.90): power {s['power_all']:.3f}, bias {s['bias']:+.4f}, "
                         f"coverage {s['cov_sand']:.3f} -> {'PASS' if ok3 else 'FAIL'}")
        else:
            lines.append(f"GATE {geom} (look, f 0.3, L 50 px, kappa 0.6; power >= 0.8): power {s['power_all']:.3f} -> {'PASS' if s['power_all'] >= 0.8 else 'FAIL'}")
    print("\n".join(lines))
    return lines


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if mode == "selftest":
        sys.exit(0 if selftest() else 1)
    if mode == "sim":
        scen, geom, f, kappa, lpx, part, nsims, out = sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8]), sys.argv[9]
        t0 = time.time()
        rows = run_cell(load_geometry()[geom], scen, f, kappa, lpx, part, nsims, amend=len(sys.argv) > 10 and sys.argv[10] == "amend")
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        json.dump(dict(scen=scen, geom=geom, f=f, kappa=kappa, lpx=lpx, part=part, rows=rows, seconds=time.time() - t0), open(out, "w"))
        print(f"{out}: {len(rows)} sims, {sum(r['fail'] for r in rows)} failures, {time.time() - t0:.0f} s")
    if mode == "report":
        report(sys.argv[2])
