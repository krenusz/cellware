"""LEAD-1216 Amendment 12: synthetic test of animal-specific pair terms (PREREG_LEAD1216.md Amendment 12; test plan
DRAFT_LEAD1216_A12_TESTPLAN_2026-12-22.md, sections 2, 2b and 3). Simulated labels only: no label, type, expression or outcome
is read. The only input is a layout file (one row per train clone: size, animal, library, target code; no clone id).

M2 and M3 both get offsets on the pair terms J per animal, sum-to-zero over labels and over the 4 animals, with their own ridge
penalty. The registered optimiser lc.fit is used unchanged: it minimises NLL + lam/2 ||phi||^2, so the offset columns of the
basis are scaled by sqrt(lam / lam_off), which gives lam_off/2 ||offsets||^2 (Frobenius).

  python -I experiments/lead1216_a12.py standin OUT.tsv               # made-up layout that matches the saved count table
  python -I experiments/lead1216_a12.py time LAYOUT.tsv               # one made-up set, times only (prints no test result)
  python -I experiments/lead1216_a12.py penalty LAYOUT.tsv OUT.json   # step 1: offset penalty, before any arm
  python -I experiments/lead1216_a12.py pilot LAYOUT.tsv ARM OUT.json # step 2: registered convergence rule, once per arm
  python -I experiments/lead1216_a12.py arm LAYOUT.tsv PENALTY.json PILOT.json ARM OUT.json    # step 3: whole arm, one job
  python -I experiments/lead1216_a12.py summarise LAYOUT.tsv PENALTY.json DIR OUT.json
An arm refuses to start without its own passing pilot, runs in blocks of 100 sets and stops once it can no longer pass.
Pilot conventions: 5 groups (filled animal x library cells), all 6 labels unmerged, 4 starts (observed = one draw after 500 sweeps
of the same simulated truth, uniform, two marginal).
penalty, pilot, arm and summarise refuse any layout file whose hash is not LAYOUT_SHA256.
"""
import csv
import glob
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lead1216_core as lc  # noqa: E402

LAYOUT_SHA256 = "70468991cd68485040063bdba2dc4beb96931723402c96981cc825e486a72c8e"  # results_lead1216/a12_layout_2026-12-22.tsv
ANIMALS = ("E60", "E75", "E80-12", "E80-19")                       # fixed order (test plan, section 2)
CELLS = (("E60", "L1"), ("E60", "L2"), ("E75", "L4"), ("E80-12", "L3"), ("E80-19", "L5"))     # filled animal x library cells
STAGE_OF = np.array([0, 1, 2, 2])                                  # stage of each animal: E60, E75, E80, E80
LIBS = ("L1", "L2", "L3", "L4", "L5")
TARGETS = ("NT", "g01", "g02", "g03", "g04", "g05")
N_CLONES = {"E60": 22, "E75": 132, "E80-12": 196, "E80-19": 205}
K0, LAM, FOLDS, SWEEPS = 6, 1.0, 5, 200
PEN_GRID = (0.1, 1.0, 10.0)
BASE = np.array([0.0, 0.0, 0.0, 0.0, -3.0, -3.5])
SEED_ARM, SEED_PEN, SEED_PILOT = 25261216, 26261216, 27261216
PEN_SETS, PILOT_SETS, MAX_FAIL_SHARE, ALPHA = 100, 50, 0.01, 0.05
BLOCK = 100
_n = dict(h=0.3, J=0.3, Jp=0.0, lib=0.0, W=0.0, t3=False, sets=2000)
ARMS = {"N0": dict(_n, J=0.0), "N1": dict(_n), "N2": dict(_n, J=0.6), "N3": dict(_n, Jp=0.1), "N4": dict(_n, lib=0.3),
        "N5": dict(_n, h=0.6), "N6": dict(_n, t3=True), "P1": dict(_n, W=0.5, sets=500), "P2": dict(_n, W=1.0, sets=500)}
ARM_ID = {a: i for i, a in enumerate(ARMS)}
CONFIG = {"K0": K0, "lam": LAM, "folds": FOLDS, "sweeps": SWEEPS, "pen_grid": list(PEN_GRID), "base": BASE.tolist(), "arms": ARMS,
          "seeds": [SEED_ARM, SEED_PEN, SEED_PILOT], "block": BLOCK, "pen_sets": PEN_SETS, "pilot_sets": PILOT_SETS}


# ---------------------------------------------------------------- layout
class Layout:
    def __init__(self, path):
        with open(path, "rb") as fh:
            self.sha = hashlib.sha256(fh.read()).hexdigest()
        with open(path, encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        self.N = np.array([int(r["n"]) for r in rows])
        self.animal = np.array([ANIMALS.index(r["animal"]) for r in rows])
        self.group = np.array([CELLS.index((r["animal"], r["library"])) for r in rows])
        lib = np.array([LIBS.index(r["library"]) for r in rows])
        tgt = np.array([TARGETS.index(r["target"]) for r in rows])
        assert (self.N >= 3).all(), "clones need 3+ cells"
        got = dict(zip(ANIMALS, np.bincount(self.animal, minlength=4).tolist()))
        assert got == N_CLONES, f"clone counts per animal differ from the count table: {got}"
        one = lambda v, m: np.eye(m)[v][:, 1:]  # noqa: E731  (first level is the reference)
        # all registered columns stay: 5 target, 3 animal, 2 stage, 4 library (with intercept and log N: 16 columns, rank 11).
        # Stage is fixed by the animal but is registered as its own covariate, so it stays. No train clone spans libraries, so
        # the registered library fractions are 0/1.
        self.X = np.hstack([one(tgt, 6), one(self.animal, 4), one(STAGE_OF[self.animal], 3), one(lib, 5)])
        self.cc = np.repeat(np.arange(len(self.N)), self.N)


def standin(path):
    """Made-up layout: same clones per animal, library, size bin and target as the saved table; sizes inside the bins 6-9 and 10+
    and the pairing of size with target are invented."""
    bins = [(4, 3, 3, 5, 0), (5, 2, 0, 0, 0), (38, 27, 10, 29, 28), (57, 30, 17, 42, 50), (33, 31, 22, 51, 68)]
    tg = [(3, 2, 3, 0, 5, 2), (1, 1, 1, 0, 2, 2), (16, 41, 20, 12, 23, 20), (32, 54, 28, 20, 30, 32), (36, 60, 20, 20, 44, 25)]
    top = (9, 5, 37, 62, 73)
    rng = np.random.default_rng(12)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("n\tanimal\tlibrary\ttarget\n")
        for (an, lib), b, t, mx in zip(CELLS, bins, tg, top):
            big = np.minimum(10 + rng.geometric(0.12, b[4]) - 1, mx)
            if b[4]:
                big[0] = mx
            sizes = np.r_[np.repeat([3, 4, 5], b[:3]), rng.integers(6, 10, b[3]), big].astype(int)
            codes = rng.permutation(np.repeat(TARGETS, t))
            assert len(sizes) == len(codes)
            for n, c in zip(sizes, codes):
                fh.write(f"{n}\t{an}\t{lib}\t{c}\n")


# ---------------------------------------------------------------- model with animal-specific J
def animal_basis():
    """4 x 3 orthonormal basis of the sum-to-zero space over animals: no animal is the reference."""
    return lc.null_space(np.ones((1, 4)))


class AnimalDesign(lc.Design):
    """lc.Design plus J offsets per animal. theta = [registered theta, 3 blocks of unique pairs]; J of animal a is
    J + sum_d Q[a, d] * block_d. Every block is in the registered sum-to-zero space over labels."""

    def __init__(self, K, p, lam, lam_off):
        super().__init__(K, p)
        self.Q = animal_basis()
        P, m, F0 = len(self.pairs), self.Q.shape[1], self.F
        self.base_params, self.base_F = self.n_params, F0
        jcol = np.abs(self.V[self.J0: self.Jp0]).max(axis=0) > 1e-12
        Vj = self.V[self.J0: self.Jp0][:, jcol]
        r = Vj.shape[1]
        jidx = self.idx[:, self.cf: self.cfl] - self.J0                       # (K, K) unique-pair index
        self.idx = np.hstack([self.idx] + [self.n_params + d * P + jidx for d in range(m)])
        self.idxm = self.idx.ravel()
        self.mask = np.ones_like(self.idx, bool)
        V = np.zeros((self.n_params + m * P, self.n_free + m * r))
        V[: self.n_params, : self.n_free] = self.V
        for d in range(m):
            V[self.n_params + d * P: self.n_params + (d + 1) * P, self.n_free + d * r: self.n_free + (d + 1) * r] = Vj
        self.V = V
        self.S = np.r_[self.S, np.tile(self.S[self.J0: self.Jp0], m)]
        self.scale = np.r_[np.ones(self.n_free), np.full(m * r, np.sqrt(lam / lam_off))]
        self.phi_pen = np.r_[self.phi_pen, np.ones(m * r, bool)]
        self.phi_w = np.r_[self.phi_w, np.zeros(m * r, bool)]
        self.Bas = self.V / self.S[:, None] * self.scale
        self.n_off = m * r
        self.n_params, self.n_free, self.F = V.shape[0], V.shape[1], F0 + m * K

    def phi(self, theta):
        return (self.V.T @ (self.S * theta)) / self.scale

    def extend(self, Z, animal):
        f = Z[:, self.cf: self.cfl]
        return np.hstack([Z] + [f * self.Q[animal, d][:, None] for d in range(self.Q.shape[1])])

    def animal_theta(self, theta, a):
        """Registered-layout theta of one animal (for checks against lc.Design)."""
        th = theta[: self.base_params].copy()
        P = len(self.pairs)
        for d in range(self.Q.shape[1]):
            th[self.J0: self.Jp0] += self.Q[a, d] * theta[self.base_params + d * P: self.base_params + (d + 1) * P]
        return th


# ---------------------------------------------------------------- generator (test plan, section 2b)
def _draw(rng, sd, size, t3=False):
    return sd * rng.standard_t(3, size) / np.sqrt(3.0) if t3 else rng.normal(0.0, sd, size)


def truth(D, arm, rng):
    """Base coefficients and the 5 group weight vectors (one per filled animal x library cell). SDs are per coefficient before
    projection; animal offsets are projected over labels, then centred over the 4 animals; the two E60 library offsets (N4)
    are projected over labels only."""
    a, K, P = ARMS[arm], D.K, len(D.pairs)
    same = D.pl == D.pj
    icpt = np.arange(K) * D.nh
    th = np.zeros(D.n_params)
    th[icpt] = BASE + rng.normal(0, 0.3, K)
    for c in range(5):                                                        # target codes: the first 5 covariates
        th[icpt + 1 + c] = rng.normal(0, 0.2, K)
    th[D.J0: D.Jp0] = np.where(same, 1.0, rng.normal(0, 0.3, P))
    th[D.Jp0: D.W0] = rng.normal(0, 0.1, P)
    if a["W"]:
        th[D.W0:] = rng.normal(0, a["W"], len(D.triples))
    th = D.project(th)
    off = np.zeros((4, D.n_params))
    off[:, icpt] = rng.normal(0, a["h"], (4, K))
    if a["J"]:
        off[:, D.J0: D.Jp0] = _draw(rng, a["J"], (4, P), a["t3"])
    if a["Jp"]:
        off[:, D.Jp0: D.W0] = rng.normal(0, a["Jp"], (4, P))
    off = np.array([D.project(o) for o in off])
    off -= off.mean(axis=0)
    ths = np.array([th + off[ANIMALS.index(an)] for an, _ in CELLS])
    if a["lib"]:
        for g in (0, 1):
            o = np.zeros(D.n_params)
            o[D.J0: D.Jp0] = rng.normal(0, a["lib"], P)
            ths[g] += D.project(o)
    return th, off, ths


def simulate(lay, arm, seed, sweeps=SWEEPS):
    """Labels per cell (cells in clone order): one draw after `sweeps` sweeps from a random start."""
    rng = np.random.default_rng(seed)
    D = lc.Design(K0, lay.X.shape[1])
    _, _, ths = truth(D, arm, rng)
    Bg = np.stack([D.B(t) for t in ths])
    L, _ = lc.gibbs(D, Bg, lay.group, lay.N, lay.X, rng, sweeps, lc.init_labels(lay.N, K0, rng, "uniform"))
    return L[np.arange(L.shape[1])[None, :] < lay.N[:, None]]


# ---------------------------------------------------------------- one analysis
class FoldProblem(RuntimeError):
    pass


def fold_data(cl, tr, te, animal):
    mapping, K = lc.rare_map(cl.lab[cl.cells(tr)], cl.K0)
    D, Z, y, c = cl.design_cells(tr, mapping, K)
    _, Zt, yt, ct = cl.design_cells(te, mapping, K)
    seen = np.bincount(y, minlength=K)
    if K < 3 or (seen == 0).any():
        raise FoldProblem("fewer than 3 labels, or a fitted label without a training cell")
    inc = np.zeros((4, K), bool)
    inc[animal[c], y] = True
    # labels absent from an animal in this training fold: [animal, original labels of the merged class]
    m = np.asarray(mapping)
    absent = [[ANIMALS[a], np.flatnonzero(m == k).tolist()] for a, k in zip(*np.nonzero(~inc))]
    return D, K, Z, y, animal[c], Zt, yt, ct, absent


def _fit(D, Z, y, w, three, theta0=None):
    th = lc.fit(D, Z, y, LAM, three=three, theta0=theta0, w=w)
    if not np.isfinite(th).all():
        raise FoldProblem("a coefficient is not finite")
    return th


def gains(cl, animal, lam_off, model, folds, absent):
    """Per-clone held-out gain M3 - M2 under 'common' (registered J) or 'animal' (Amendment 12). Absent labels are added to the
    list `absent` fold by fold, so they survive a failed fit."""
    gsum = np.zeros(cl.nc)
    for i, te in enumerate(folds):
        tr = np.concatenate([f for j, f in enumerate(folds) if j != i])
        D, K, Z, y, an, Zt, yt, ct, m = fold_data(cl, tr, te, animal)
        absent += [[i] + x for x in m]
        if model == "animal":
            D = AnimalDesign(K, cl.X.shape[1], LAM, lam_off)
            Z, Zt = D.extend(Z, an), D.extend(Zt, animal[ct])
        Zu, yu, w = lc.compress(Z, y)
        t2 = _fit(D, Zu, yu, w, False)
        t3 = _fit(D, Zu, yu, w, True, t2)
        np.add.at(gsum, ct, lc.logp(D, t3, Zt, yt) - lc.logp(D, t2, Zt, yt))
    return gsum / cl.N


def analyse(lay, lab, lam_off):
    """Both models on one set. The folds are the registered ones (seed 0). A failed fit is recorded, never repaired."""
    cl = lc.Clones(lay.cc, lab, lay.X, K0)
    folds = lc.folds(np.arange(cl.nc), FOLDS, 0)
    out = {}
    for model in ("common", "animal"):
        absent = []
        try:
            r = lc.g_test(gains(cl, lay.animal, lam_off, model, folds, absent))
            if not np.isfinite([r["G"], r["t"], r["p"]]).all():
                raise FoldProblem("test statistic is not finite")
            out[model] = {"failed": False, "reject": r["reject"], "p": r["p"], "G": r["G"], "absent": absent}
        except (FoldProblem, RuntimeError) as e:
            out[model] = {"failed": True, "reject": None, "why": str(e)[:160], "absent": absent}
    return out


def penalty_scores(lay, seed):
    """Clone-weighted held-out M2 log score per offset penalty on one N1 set (None if any fit failed), and absent labels."""
    cl = lc.Clones(lay.cc, simulate(lay, "N1", seed), lay.X, K0)
    folds = lc.folds(np.arange(cl.nc), FOLDS, 0)
    s, absent = np.zeros((len(PEN_GRID), cl.nc)), []
    try:
        for i, te in enumerate(folds):
            tr = np.concatenate([f for j, f in enumerate(folds) if j != i])
            _, K, Z, y, an, Zt, yt, ct, m = fold_data(cl, tr, te, lay.animal)
            absent += [[i] + x for x in m]
            for q, lo in enumerate(PEN_GRID):
                D = AnimalDesign(K, cl.X.shape[1], LAM, lo)
                Zu, yu, w = lc.compress(D.extend(Z, an), y)
                np.add.at(s[q], ct, lc.logp(D, _fit(D, Zu, yu, w, False), D.extend(Zt, lay.animal[ct]), yt))
    except (FoldProblem, RuntimeError) as e:
        return {"score": None, "absent": absent, "why": str(e)[:160]}
    return {"score": (s / cl.N).mean(axis=1).tolist(), "absent": absent}


def choose_penalty(scores):
    """Largest mean score over the sets where every fit worked; ties favour the larger penalty."""
    m = np.mean([s for s in scores if s is not None], axis=0)
    return float(max(p for p, v in zip(PEN_GRID, m) if v == m.max())), m.tolist()


def pilot_set(lay, arm, seed):
    rng = np.random.default_rng(seed)
    D = lc.Design(K0, lay.X.shape[1])
    _, _, ths = truth(D, arm, rng)
    Bg, nb = np.stack([D.B(t) for t in ths]), len(CELLS)
    obs, _ = lc.gibbs(D, Bg, lay.group, lay.N, lay.X, rng, 500, lc.init_labels(lay.N, K0, rng, "uniform"))
    v = np.arange(obs.shape[1])[None, :] < lay.N[:, None]
    marg = np.bincount(obs[v], minlength=K0) / v.sum()
    ps = lc.PilotSet(4, (K0 + 2 * len(D.pairs) + len(D.triples)) * nb)
    starts = [lc.init_labels(lay.N, K0, rng, "observed", observed=obs), lc.init_labels(lay.N, K0, rng, "uniform"),
              lc.init_labels(lay.N, K0, rng, "marginal", marg=marg), lc.init_labels(lay.N, K0, rng, "marginal", marg=marg)]
    for c, L0 in enumerate(starts):
        lc.gibbs(D, Bg, lay.group, lay.N, lay.X, rng, ps.sweeps, L0,
                 on_sweep=lambda t, C, c=c: ps.update(c, t, lc.chain_stats(D, C, lay.N, lay.group, nb)))
    ps.late_summary()
    ps.late = None
    return ps


# ---------------------------------------------------------------- steps
def _penalty_one(a):
    return penalty_scores(*a)


def _pilot_one(a):
    return pilot_set(*a)


def _arm_one(a):
    lay, arm, i, lam_off = a
    return dict(analyse(lay, simulate(lay, arm, SEED_ARM + 10000 * ARM_ID[arm] + i), lam_off), set=i)


def pmap(fn, args):
    with ProcessPoolExecutor(os.cpu_count() or 1) as ex:
        return list(ex.map(fn, args))


def core_sha():
    """Both code files in one hash (line ends normalised), so that parts from different code cannot be pooled."""
    h = hashlib.sha256()
    for f in (os.path.abspath(__file__), lc.__file__):
        with open(f, "rb") as fh:
            h.update(fh.read().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def formal(path):
    lay = Layout(path)
    if LAYOUT_SHA256 is None or lay.sha != LAYOUT_SHA256:
        sys.exit("refused: this is not the approved layout file (LAYOUT_SHA256)")
    return lay, {"config": CONFIG, "layout_sha256": lay.sha, "code_sha256": core_sha()}


def load(path, head, step):
    with open(path, encoding="utf-8") as fh:
        r = json.load(fh)
    want = dict(json.loads(json.dumps(head)), step=step)
    if any(r.get(k) != v for k, v in want.items()):
        sys.exit(f"refused: {os.path.basename(path)} is from another step, layout, configuration or code version")
    return r


def save(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=1)


def over(arm, rows):
    """True once the new models can no longer pass this arm, whatever the remaining sets give."""
    n, null = ARMS[arm]["sets"], arm[0] == "N"
    fail = sum(r["animal"]["failed"] for r in rows)
    rej = sum(bool(r["animal"]["reject"]) for r in rows)
    return fail > MAX_FAIL_SHARE * n or (null and rej + fail > ALPHA * n)


def run_arm(lay, arm, lam_off, runner=None):
    """All sets in order, in blocks; stops after the block in which the arm can no longer pass."""
    runner = runner or (lambda args: pmap(_arm_one, args))
    rows, n = [], ARMS[arm]["sets"]
    for a in range(0, n, BLOCK):
        rows += runner([(lay, arm, i, lam_off) for i in range(a, min(a + BLOCK, n))])
        print(f"{arm} {len(rows)}/{n}", flush=True)                           # progress only, no result
        if over(arm, rows):
            break
    return rows


def power_difference(res):
    """Power of the new minus the registered models per P arm, on the same sets."""
    return {a: None if r["animal"]["rate"] is None else r["animal"]["rate"] - r["common"]["rate"]
            for a, r in res.items() if a[0] == "P"}


def verdict(arm, rows, pilot_pass):
    """Arm result from its set rows. A failed set counts as a false positive (N) or a miss (P). An arm may be incomplete only
    if it can no longer pass."""
    n, null = ARMS[arm]["sets"], arm[0] == "N"
    ids = sorted(r["set"] for r in rows)
    if len(set(ids)) != len(ids) or (ids and not 0 <= ids[0] <= ids[-1] < n):
        sys.exit(f"refused: arm {arm} has repeated or unknown sets")
    out = {"sets": len(ids), "planned": n, "complete": len(ids) == n, "pilot_pass": pilot_pass}
    for m in ("common", "animal"):
        fail = sum(r[m]["failed"] for r in rows)
        rej = sum(bool(r[m]["reject"]) for r in rows)
        out[m] = {"failed": fail, "rejected": rej, "rate": (rej + (fail if null else 0)) / len(ids) if ids else None}
    out["status"] = "fail" if over(arm, rows) or pilot_pass is False else "pass" if out["complete"] and pilot_pass else "no result"
    return out


def main(argv):
    step = argv[0]
    if step == "standin":
        return standin(argv[1])
    if step == "time":                                                        # times and set sizes only; no result is printed
        lay = Layout(argv[1])
        t = [time.time()]
        lab = simulate(lay, "N1", 1)
        t.append(time.time())
        r = analyse(lay, lab, 1.0)
        t.append(time.time())
        penalty_scores(lay, 2)
        t.append(time.time())
        pilot_set(lay, "N1", 3)
        t.append(time.time())
        return print(json.dumps({"clones": len(lay.N), "cells": int(lay.N.sum()), "failed": [r[m]["failed"] for m in r],
                                 "seconds": dict(zip(("simulate", "analyse", "penalty_set", "pilot_set"),
                                                     np.round(np.diff(t), 1).tolist()))}))
    lay, head = formal(argv[1])
    if step == "penalty":
        s = pmap(_penalty_one, [(lay, SEED_PEN + i) for i in range(PEN_SETS)])
        scores = [x["score"] for x in s]
        bad = sum(x is None for x in scores)
        if bad > MAX_FAIL_SHARE * PEN_SETS:
            save(argv[2], dict(head, step=step, status="no result", failed_sets=bad, sets=s))
            sys.exit("no penalty chosen: too many sets with a failed fit")
        lam, mean = choose_penalty(scores)
        save(argv[2], dict(head, step=step, status="ok", failed_sets=bad, lam_off=lam, mean=mean, sets=s))
    elif step == "pilot":
        arm = argv[2]
        ps = pmap(_pilot_one, [(lay, arm, SEED_PILOT + 10000 * ARM_ID[arm] + i) for i in range(PILOT_SETS)])
        gate = lc.pilot_gate(ps, lc.label_total_mask(lc.Design(K0, lay.X.shape[1]), len(CELLS)))
        save(argv[3], dict(head, step=step, arm=arm, gate=gate))
    elif step == "arm":
        pen, pil, arm = load(argv[2], head, "penalty"), load(argv[3], head, "pilot"), argv[4]
        if pen["status"] != "ok" or pil["arm"] != arm or not pil["gate"]["pass"]:
            sys.exit(f"refused: arm {arm} needs a chosen penalty and its own passing pilot")
        rows = run_arm(lay, arm, pen["lam_off"])
        save(argv[5], dict(head, step=step, arm=arm, lam_off=pen["lam_off"], rows=rows))
    elif step == "summarise":
        pen = load(argv[2], head, "penalty")
        rows, pil = {a: [] for a in ARMS}, {a: None for a in ARMS}
        for f in sorted(glob.glob(os.path.join(argv[3], "arm_*.json"))):
            r = load(f, head, "arm")
            assert r["lam_off"] == pen["lam_off"], "part run with another offset penalty"
            assert not rows[r["arm"]], "each arm runs once"
            rows[r["arm"]] = r["rows"]
        for f in sorted(glob.glob(os.path.join(argv[3], "pilot_*.json"))):
            r = load(f, head, "pilot")
            assert pil[r["arm"]] is None, "the pilot runs once per arm"
            pil[r["arm"]] = r["gate"]["pass"]
        res = {a: verdict(a, rows[a], pil[a]) for a in ARMS}
        st = [r["status"] for r in res.values()]
        final = "fail" if "fail" in st else "no result" if "no result" in st else "pass"
        save(argv[4], dict(head, step=step, lam_off=pen["lam_off"], arms=res, power_difference=power_difference(res), status=final))
        print(json.dumps({"status": final, "arms": {a: (r["status"], r["animal"], r["common"]) for a, r in res.items()}}))
        sys.exit(0 if final == "pass" else 1)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:] or [""])
