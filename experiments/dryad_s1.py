"""S1 on the train partition of data/dryad_s2t5t (PREREG_DRYAD.md, amendments 1 to 3, 2026-12-04).

Lines of A, B and C families and of families without a unit are dropped from their key before any other
field is parsed; partitions.train_only("dryad_family", ...) is applied again on the result. Prints counts,
the pooled statistic and signs only; never a key, a file name or a per-family value.

Serves: dispatch "Yes, train S1" (not yet a FOCUS.json step).

Usage (python -I experiments/dryad_s1.py <mode>):
  selftest  synthetic checks only, reads no data
  s1a       train event / non-event counts
  s1b       power simulation (only after S1a passes)
  s1c       real train statistic (only after S1a and S1b pass)
"""
import collections, csv, hashlib, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

N, H, FOLDS = 100, 1000, 5
FOLD_SALT = "cellware-dryad-s1-folds"
BASE = [0, 1, 2]          # Area mean, Area slope, divisions
FULL = [0, 1, 2, 3, 4]    # + Mean2 mean, Mean2 slope
M2 = [3, 4]
COLS = ("Position", "LineageID", "Slice", "Area", "Mean2", "LastIndex", "NewBornCell")
RIDGE = 1e-6
DC_MIN, ALPHA, PERMS, MIN_SIDE, MIN_POWER = 0.01, 0.05, 1000, 30, 0.8  # DC_MIN: amendment 3
SIMS, SIM_PERMS, SIZES, DC_PLANT = 200, 199, (1614, 807), 0.03


# ---------------------------------------------------------------- data (train only)

def summarise(rows):
    """rows: {slice: (area, mean2, lastindex, newborn)} as strings. Returns (x[5], time, event)."""
    s = np.arange(1, N + 1, dtype=float)
    area = np.array([float(rows[i][0]) for i in range(1, N + 1)])
    m2 = np.array([float(rows[i][1]) for i in range(1, N + 1)])
    c = s - s.mean()
    div = sum(1 for i in range(2, N + 1) if int(float(rows[i][3])) == 1)
    x = [area.mean(), c @ area / (c @ c), float(div), m2.mean(), c @ m2 / (c @ c)]
    time, event = None, 0
    for i in sorted(k for k in rows if k > N):
        code = int(float(rows[i][2]))
        if code != 0:
            assert code in (1, 2, 3, 4), "unknown end code"
            time, event = i, int(code in (2, 3))
            break
    if time is None:
        time = max(rows)
    if time > H:
        time, event = H, 0
    return x, time, event


def load_train():
    """dict of arrays for the train families: x (n,5), time, event, table (0..3), pos (labels)."""
    import pandas as pd

    import dryad_seal
    import partitions

    unit_map = partitions._fixed_from_file("dryad_family")
    fam = {}
    for t, path in enumerate(dryad_seal.tables(), 1):
        with open(path, newline="", encoding="utf-8", errors="replace") as fh:
            r = csv.reader(fh, delimiter="\t")
            head = next(r)
            ix = {c: head.index(c) for c in COLS}
            for row in r:
                u = f"T{t}:{row[ix['Position']]}:{row[ix['LineageID']]}"
                if unit_map.get(u) != "train":
                    continue
                f = fam.setdefault(u, {"table": t - 1, "pos": row[ix["Position"]], "rows": {}})
                s = int(float(row[ix["Slice"]]))
                f["rows"][s] = tuple(row[ix[c]] for c in ("Area", "Mean2", "LastIndex", "NewBornCell"))
    df = pd.DataFrame({"unit": sorted(fam)})
    df = partitions.train_only("dryad_family", df, "unit")
    units = list(df["unit"])
    assert len(units) == sum(1 for v in unit_map.values() if v == "train"), "train count differs from map"
    got = [summarise(fam[u]["rows"]) for u in units]
    return {"x": np.array([g[0] for g in got], float), "time": np.array([g[1] for g in got], float),
            "event": np.array([g[2] for g in got], int), "table": np.array([fam[u]["table"] for u in units]),
            "pos": np.array([fam[u]["pos"] for u in units])}


# ---------------------------------------------------------------- Cox and C-index

def folds_of(table, pos):
    out = np.empty(len(table), int)
    for t in np.unique(table):
        labels = sorted(set(pos[table == t]),
                        key=lambda p: hashlib.sha256(f"{FOLD_SALT}:{t}:{p}".encode()).hexdigest())
        assert len(labels) >= FOLDS, "fewer positions than folds"
        f = {p: i % FOLDS for i, p in enumerate(labels)}
        for i in np.flatnonzero(table == t):
            out[i] = f[pos[i]]
    return out


def prepare(time, event, table):
    """Per stratum: order by falling time, tie-group ends, events per distinct time."""
    st = []
    for t in np.unique(table):
        i = np.flatnonzero(table == t)
        i = i[np.argsort(-time[i], kind="stable")]
        tt = time[i]
        end = np.flatnonzero(np.r_[tt[1:] != tt[:-1], True])
        start = np.r_[0, end[:-1] + 1]
        d = np.add.reduceat(event[i].astype(float), start)
        keep = d > 0
        st.append((i, start, end[keep], d[keep], keep))
    return st


def cox_fit(x, event, strata, iters=30):
    p = x.shape[1]
    beta = np.zeros(p)
    ev_x = x[event == 1].sum(0)

    def evaluate(b):
        w = np.exp(np.clip(x @ b, -30, 30))
        ll = ev_x @ b - 0.5 * RIDGE * b @ b
        g = ev_x - RIDGE * b
        hess = RIDGE * np.eye(p)
        for i, _start, end, d, _keep in strata:
            wi, xi = w[i], x[i]
            wx = wi[:, None] * xi
            s0 = np.cumsum(wi)[end]
            s1 = np.cumsum(wx, 0)[end]
            s2 = np.cumsum(wx[:, :, None] * xi[:, None, :], 0)[end]
            m = s1 / s0[:, None]
            ll -= d @ np.log(s0)
            g -= d @ m
            hess += np.einsum("k,kab->ab", d, s2 / s0[:, None, None] - m[:, :, None] * m[:, None, :])
        return ll, g, hess

    ll, g, hess = evaluate(beta)
    for _ in range(iters):
        step = np.linalg.solve(hess, g)
        scale = 1.0
        while True:
            new = evaluate(beta + scale * step)
            if new[0] >= ll - 1e-12 or scale < 1e-4:
                break
            scale /= 2
        beta = beta + scale * step
        done = abs(new[0] - ll) < 1e-8
        ll, g, hess = new
        if done:
            break
    return beta


def scale_within(x, table, fit):
    """Scale every column within table by the mean and sd of the rows in `fit`."""
    out = np.empty_like(x)
    for t in np.unique(table):
        m = x[fit & (table == t)]
        sd = m.std(0)
        sd[sd == 0] = 1.0
        out[table == t] = (x[table == t] - m.mean(0)) / sd
    return out


class Design:
    """Everything that does not change when features are permuted."""

    def __init__(self, time, event, table, fold):
        self.event, self.table, self.fold = event, table, fold
        self.train = []
        for k in range(FOLDS):
            fit = fold != k
            self.train.append((fit, prepare(time[fit], event[fit], table[fit])))
        a, b = [], []
        for t in np.unique(table):
            for k in range(FOLDS):
                i = np.flatnonzero((table == t) & (fold == k))
                ti, ei = time[i], event[i]
                comp = (ei[:, None] == 1) & ((ti[:, None] < ti[None, :]) | ((ti[:, None] == ti[None, :]) & (ei[None, :] == 0)))
                u, v = np.nonzero(comp)
                a.append(i[u])
                b.append(i[v])
        self.a, self.b = np.concatenate(a), np.concatenate(b)
        assert len(self.a), "no comparable pair"

    def cindex(self, x):
        eta = np.empty(len(self.event))
        for k, (fit, strata) in enumerate(self.train):
            z = scale_within(x, self.table, fit)
            beta = cox_fit(z[fit], self.event[fit], strata)
            test = self.fold == k
            eta[test] = z[test] @ beta
        d = eta[self.a] - eta[self.b]
        return (np.count_nonzero(d > 0) + 0.5 * np.count_nonzero(d == 0)) / len(d)


def permute_m2(x, table, rng):
    out = x.copy()
    for t in np.unique(table):
        i = np.flatnonzero(table == t)
        out[np.ix_(i, M2)] = x[np.ix_(rng.permutation(i), M2)]
    return out


def test_dc(x, design, table, perms, seed):
    base = design.cindex(x[:, BASE])
    dc = design.cindex(x[:, FULL]) - base
    rng = np.random.default_rng(seed)
    hits = sum(design.cindex(permute_m2(x, table, rng)[:, FULL]) - base >= dc for _ in range(perms))
    return dc, (1 + hits) / (1 + perms)


def signs(x, time, event, table):
    """Sign of the Mean2 mean coefficient of the full model fitted in each table alone."""
    out = []
    for t in np.unique(table):
        i = table == t
        z = scale_within(x[i], table[i], np.ones(i.sum(), bool))
        beta = cox_fit(z, event[i], prepare(time[i], event[i], table[i]))
        out.append("+" if beta[3] > 0 else "-")
    return out


# ---------------------------------------------------------------- S1b generator

def baseline_model(d):
    """Baseline Cox on the given data: coefficients, scaling and per-table cumulative hazard. Never printed."""
    table, time, event = d["table"], d["time"], d["event"]
    z = scale_within(d["x"], table, np.ones(len(table), bool))
    strata = prepare(time, event, table)
    beta = cox_fit(z[:, BASE], event, strata)
    eta = z[:, BASE] @ beta
    hazard = {}
    for t, (i, _start, end, dd, _keep) in zip(np.unique(table), strata):
        s0 = np.cumsum(np.exp(eta[i]))[end]
        tt = time[i][end]
        order = np.argsort(tt)
        hazard[t] = (tt[order], np.cumsum((dd / s0)[order]))
    return beta, eta, z[:, 3], hazard


def simulate(d, model, n, gamma, rng):
    """Resample families within table, draw end times from the baseline model plus gamma * Mean2 mean."""
    _beta, eta, zm, hazard = model
    table = d["table"]
    idx = []
    for t in np.unique(table):
        i = np.flatnonzero(table == t)
        idx.append(rng.choice(i, size=int(round(n * len(i) / len(table))), replace=True))
    idx = np.concatenate(idx)
    time = np.full(len(idx), float(H))
    event = np.zeros(len(idx), int)
    need = rng.exponential(size=len(idx)) / np.exp(eta[idx] + gamma * zm[idx])
    for t in np.unique(table):
        j = np.flatnonzero(table[idx] == t)
        tt, cum = hazard[t]
        k = np.searchsorted(cum, need[j])
        hit = k < len(tt)
        time[j[hit]] = tt[k[hit]]
        event[j[hit]] = 1
    return {"x": d["x"][idx], "time": time, "event": event, "table": table[idx], "pos": d["pos"][idx]}


def sim_dc(s):
    des = Design(s["time"], s["event"], s["table"], folds_of(s["table"], s["pos"]))
    return des.cindex(s["x"][:, FULL]) - des.cindex(s["x"][:, BASE])


def calibrate(d, model, n=20000, target=DC_PLANT):
    """gamma giving cross-validated dC = target in a large simulated set (common random numbers)."""
    lo, hi = 0.0, 3.0
    assert sim_dc(simulate(d, model, n, hi, np.random.default_rng(7))) > target, "effect range too small"
    for _ in range(14):
        mid = (lo + hi) / 2
        if sim_dc(simulate(d, model, n, mid, np.random.default_rng(7))) < target:
            lo = mid
        else:
            hi = mid
    return hi


def one_sim(job):
    d, model, n, gamma, k = job
    s = simulate(d, model, n, gamma, np.random.default_rng(1000 * n + k))
    des = Design(s["time"], s["event"], s["table"], folds_of(s["table"], s["pos"]))
    dc, p = test_dc(s["x"], des, s["table"], SIM_PERMS, k)
    sg = signs(s["x"], s["time"], s["event"], s["table"])
    full = p < ALPHA and dc >= DC_MIN
    return p < ALPHA, full, full and max(sg.count("+"), sg.count("-")) >= 3, dc


# ---------------------------------------------------------------- stages

def s1a(d):
    ok = True
    for t in range(4):
        e = d["event"][d["table"] == t]
        print(f"T{t + 1} train {len(e)} events {int(e.sum())} non_events {int(len(e) - e.sum())}")
    ev = int(d["event"].sum())
    non = len(d["event"]) - ev
    ok = ev >= MIN_SIDE and non >= MIN_SIDE
    print(f"ALL train {ev + non} events {ev} non_events {non}")
    print("S1a", "PASS" if ok else "FAIL")


def s1b(d):
    from multiprocessing import Pool

    model = baseline_model(d)
    gamma = calibrate(d, model)
    got = sim_dc(simulate(d, model, 20000, gamma, np.random.default_rng(7)))
    print(f"planted dC {DC_PLANT} calibrated {got:.4f} on 20000", flush=True)
    assert abs(got - DC_PLANT) < 0.002, "calibration"
    passed = True
    with Pool(int(os.environ.get("NPROC", "4"))) as pool:
        for n in SIZES:
            res = []
            for r in pool.imap(one_sim, [(d, model, n, gamma, k) for k in range(SIMS)]):
                res.append(r)
                if len(res) % 25 == 0:
                    print(f"  n {n} done {len(res)}", flush=True)
            res = np.array(res, float)
            share_p, power, with_signs, mean_dc = res.mean(0)
            print(f"n {n} sims {SIMS} power {power:.3f} share_p {share_p:.3f} with_signs {with_signs:.3f} "
                  f"mean_sim_dC {mean_dc:.4f}", flush=True)
            passed &= power >= MIN_POWER
    print("S1b", "PASS" if passed else "FAIL")


def s1c(d):
    des = Design(d["time"], d["event"], d["table"], folds_of(d["table"], d["pos"]))
    dc, p = test_dc(d["x"], des, d["table"], PERMS, 1)
    sg = signs(d["x"], d["time"], d["event"], d["table"])
    same = max(sg.count("+"), sg.count("-"))
    print(f"dC {dc:.4f} p {p:.4f} signs {' '.join(f'T{i + 1}{s}' for i, s in enumerate(sg))} same {same}/4")
    print("S1c", "PASS" if dc >= DC_MIN and p < ALPHA and same >= 3 else "FAIL")


def selftest():
    rng = np.random.default_rng(0)
    # summaries, end rules
    rows = {i: (str(10 + 2 * i), "5", "0", "1" if i in (1, 30, 60) else "0") for i in range(1, 151)}
    rows[150] = ("1", "1", "3", "0")
    x, time, event = summarise(rows)
    assert abs(x[1] - 2) < 1e-9 and x[2] == 2 and x[4] == 0 and (time, event) == (150, 1)
    rows[150] = ("1", "1", "4", "0")
    assert summarise(rows)[1:] == (150, 0)
    rows[150] = ("1", "1", "0", "0")
    rows[1200] = ("1", "1", "2", "0")
    assert summarise(rows)[1:] == (H, 0)
    # synthetic families: recovery, null, planted effect
    n = 1600
    table = np.repeat(np.arange(4), n // 4)
    pos = np.array([str(i % 25) for i in range(n)])
    feats = rng.normal(size=(n, 5)) * (1 + table[:, None])
    truth = np.array([0.5, 0.0, 0.0, 0.6, 0.0])
    z = scale_within(feats, table, np.ones(n, bool))
    raw = np.ceil(rng.exponential(size=n) * 600 / np.exp(z @ truth)) + N
    d = {"x": feats, "time": np.minimum(raw, H), "event": (raw <= H).astype(int), "table": table, "pos": pos}
    beta = cox_fit(z, d["event"], prepare(d["time"], d["event"], table))
    assert np.abs(beta - truth).max() < 0.15, "coefficient recovery"
    des = Design(d["time"], d["event"], table, folds_of(table, pos))
    dc, p = test_dc(feats, des, table, 39, 1)
    assert dc > 0.03 and p <= 0.05, "planted effect"
    null = permute_m2(feats, table, rng)
    dc0, _p0 = test_dc(null, des, table, 19, 2)
    assert abs(dc0) < 0.02, "null"
    assert signs(feats, d["time"], d["event"], table) == ["+"] * 4
    # generator: calibrated effect
    model = baseline_model(d)
    gamma = calibrate(d, model, n=4000)
    got = sim_dc(simulate(d, model, 4000, gamma, np.random.default_rng(7)))
    assert abs(got - DC_PLANT) < 0.004, "calibration"
    from multiprocessing import Pool

    with Pool(2) as pool:
        res = pool.map(one_sim, [(d, model, 400, gamma, k) for k in range(2)])
    assert len(res) == 2 and all(len(r) == 4 for r in res), "pool"
    print("selftest OK")


def main(mode):
    if mode == "selftest":
        return selftest()
    stage = {"s1a": s1a, "s1b": s1b, "s1c": s1c}[mode]
    return stage(load_train())


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except AssertionError as e:
        sys.exit(f"failed: {e}")
    except Exception as e:  # never echo a path or a field value
        sys.exit(f"failed: {type(e).__name__}")
