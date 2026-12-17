"""LEAD-1216 Amendment 1: synthetic validation of the S1b convergence-pilot gate at A size (no data read).

One gate = 50 synthetic pilot sets x 4 chains x 2,200 sweeps, K 11 (8 common + 3 rare labels), 10 batches with
their own baseline offsets, 1,789 clones, guide factor with 8 levels. All arms share the same chains:
  stationary    production draw at sweep 200 (the pilot as specified)                       [gating]
  prod_sweep1   production draw at sweep 1 (unconverged)                                   [gating]
  planted_bias  sweep-200 draw + 0.3 late SD on every common-label total (strong control)  [gating]
  bias_0p1      sweep-200 draw + 0.1 late SD on every common-label total                   [descriptive]
  bias_1label   sweep-200 draw + 0.3 late SD on the total of common label 0 only           [descriptive]
The planted shifts are diagnostic injections: shifting label totals in one direction breaks the fixed per-batch
cell totals, so they are not draws a sampler could produce.
Acceptance criteria (ACCEPT) are frozen in PREREG_LEAD1216.md Amendment 1 before dispatch; --summarise applies them
and exits nonzero if they fail.
Revision 1 (Astra round 11): check 2 scores D, M and the label-total quadratic Q; gates use fresh set seeds
(SET_SEED0) disjoint from the first validation, whose gates used SEED0 + 1000 * (g + 1) + i.

  python -I experiments/lead1216_gateval.py GATE OUT.json        # one gate = one Actions line
  python -I experiments/lead1216_gateval.py --summarise DIR OUT.json
"""
import copy, glob, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                                           # one BLAS thread per worker process

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lead1216_core as lc  # noqa: E402

K, P, NCL, NB, SETS, SW, DELTA, DELTA_SMALL, NRARE, BATCH_SD = 11, 8, 1789, 10, 50, 2200, 0.3, 0.1, 3, 0.3
ARMS = ["stationary", "prod_sweep1", "planted_bias", "bias_0p1", "bias_1label"]
GATING = ARMS[:3]
PROD = {"clones": NCL, "sets": SETS, "sweeps": SW}                            # frozen sizes, read before any smoke override
if os.environ.get("LEAD1216_GATEVAL_SMOKE") == "1":                        # tiny run for a wiring test only; its
    NCL, SETS, SW = 150, 4, 1800                                              # config never matches the frozen one
SEED0 = 20261216                                                              # generator (model) seed, unchanged
SET_SEED0 = SEED0 + 1_000_000                                                 # revision 1: fresh set seeds
RULE = "D_M_Q"
ACCEPT = {"gates": 30, "stationary_max_fail": 3, "prod_sweep1_min_fail": 27, "planted_bias_min_fail": 24}


def model():
    rng = np.random.default_rng(SEED0)
    D = lc.Design(K, P)
    th = np.zeros(D.n_params)
    th[np.arange(K) * D.nh] = np.r_[np.zeros(K - NRARE), -3.0, -3.5, -4.0] + rng.normal(0, 0.3, K)
    for k in range(K):
        th[k * D.nh + 1: k * D.nh + 1 + P] = rng.normal(0, 0.2, P)          # guide effects
    for s, (a, b) in enumerate(D.pairs):
        th[D.J0 + s] = 1.0 if a == b else rng.normal(0, 0.3)
        th[D.Jp0 + s] = rng.normal(0, 0.1)
    th = D.project(th)                                                        # W = 0, as the S1b null sets
    Bg = []
    for b in range(NB):                                                       # batch heterogeneity in baselines
        tb = th.copy(); tb[np.arange(K) * D.nh] += rng.normal(0, BATCH_SD, K)
        Bg.append(D.B(D.project(tb)))
    return D, th, np.stack(Bg)


D, TH, BG = model()
CONFIG = {"K": K, "clones": NCL, "batches": NB, "sets": SETS, "sweeps": SW, "delta_sd": DELTA, "delta_small_sd": DELTA_SMALL,
          "batch_sd": BATCH_SD, "seed0": SEED0, "set_seed0": SET_SEED0, "rule": RULE}
S = (K + 2 * len(D.pairs) + len(D.triples)) * NB
COMMON = np.zeros(S, bool)
for _b in range(NB):
    COMMON[_b * (S // NB): _b * (S // NB) + K - NRARE] = True               # label totals of the common labels
ONE = np.zeros(S, bool)
ONE[np.arange(NB) * (S // NB)] = True                                         # total of common label 0, every batch
LABELS = lc.label_total_mask(D, NB)                                           # every label total (Q), no selection
assert LABELS.sum() == K * NB and np.all(LABELS[COMMON])


def one_set(seed):
    rng = np.random.default_rng(seed)
    N = 3 + np.minimum(rng.poisson(2.3, NCL), 20)
    X = np.zeros((NCL, P)); X[np.arange(NCL), rng.integers(0, P, NCL)] = 1
    batch = rng.integers(0, NB, NCL)
    Bg, grp = BG, batch
    obs, _ = lc.gibbs(D, Bg, grp, N, X, rng, 500, lc.init_labels(N, K, rng, "uniform"))
    v = np.arange(obs.shape[1])[None, :] < N[:, None]
    marg = np.bincount(obs[v], minlength=K) / v.sum()
    ps = lc.PilotSet(4, S, sweeps=SW, burn=200, prod=200, ref0=1701, pseudo=range(401, 1201, 10))
    x1 = np.zeros((4, S))

    def cb(t, C, c):
        x = lc.chain_stats(D, C, N, batch, NB)
        ps.update(c, t, x)
        if t == 1:
            x1[c] = np.round(x, 9)

    starts = [lc.init_labels(N, K, rng, "observed", observed=obs), lc.init_labels(N, K, rng, "uniform"),
              lc.init_labels(N, K, rng, "marginal", marg=marg), lc.init_labels(N, K, rng, "marginal", marg=marg)]
    for c, L0 in enumerate(starts):
        lc.gibbs(D, Bg, grp, N, X, rng, SW, L0, on_sweep=lambda t, C, c=c: cb(t, C, c))
    sd = ps.late_summary()[1]
    ps.late = None                                                            # keep summaries only
    p1 = copy.copy(ps); p1.xprod = x1
    arms = [ps, p1]
    for mask, d in [(COMMON, DELTA), (COMMON, DELTA_SMALL), (ONE, DELTA)]:
        a = copy.copy(ps); a.xprod = ps.xprod + np.where(mask, d * sd, 0.0); arms.append(a)
    return arms, float(marg[K - NRARE:].sum())


def run_gate(g, out):
    t0 = time.time()
    with ProcessPoolExecutor(os.cpu_count() or 1) as ex:
        sets = list(ex.map(one_set, [SET_SEED0 + 1000 * (g + 1) + i for i in range(SETS)]))
    res = {"gate": g, "config": dict(CONFIG, n_stats=S), "rare_share": float(np.mean([s[1] for s in sets]))}
    for j, k in enumerate(ARMS):
        res[k] = lc.pilot_gate([s[0][j] for s in sets], LABELS)
    res["seconds"] = round(time.time() - t0)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(dict({k: res[k]["pass"] for k in ARMS}, gate=g, seconds=res["seconds"], rare_share=res["rare_share"])))


def cp_upper(x, n, a=0.05):
    """One-sided 95% Clopper-Pearson upper bound for x fails in n (bisection on the binomial CDF)."""
    from math import comb
    if x >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        cdf = sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(x + 1))
        lo, hi = (p, hi) if cdf > a else (lo, p)
    return round(hi, 4)


def summarise(d, out):
    rs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "g*.json")))]
    ids = sorted(r["gate"] for r in rs)
    cfg_ok = all(r["config"] == dict(CONFIG, n_stats=S, **PROD) for r in rs)   # frozen sizes even under smoke mode
    fails = {k: int(sum(not r[k]["pass"] for r in rs)) for k in ARMS}
    ok = (ids == list(range(ACCEPT["gates"])) and cfg_ok
          and fails["stationary"] <= ACCEPT["stationary_max_fail"]
          and fails["prod_sweep1"] >= ACCEPT["prod_sweep1_min_fail"] and fails["planted_bias"] >= ACCEPT["planted_bias_min_fail"])
    med = lambda k, f: float(np.median([r[k][f] for r in rs]))
    summ = {"gates": len(rs), "gate_ids_ok": ids == list(range(ACCEPT["gates"])), "config_ok": cfg_ok,
            "fails": fails, "gating_arms": GATING, "descriptive_arms": ARMS[3:], "accept": ACCEPT, "pass": bool(ok),
            "check1_fail_stationary": int(sum(not r["stationary"]["check1_pass"] for r in rs)),
            "median_D_acf1": med("stationary", "D_pseudo_lag1_acf"), "median_M_acf1": med("stationary", "M_pseudo_lag1_acf"),
            "median_Q_acf1": med("stationary", "Q_pseudo_lag1_acf"), "median_frac_sparse": med("stationary", "frac_sparse"),
            "stationary_false_fail_upper95": cp_upper(fails["stationary"], len(rs)),
            "component_min": {k: {c: int(sum(r[k]["u_" + c + "_prod"] == min(r[k]["u_D_prod"], r[k]["u_M_prod"], r[k]["u_Q_prod"])
                                              for r in rs)) for c in "DMQ"} for k in ARMS},
            "median_u": {k: {c: med(k, "u_" + c + "_prod") for c in "DMQ"} for k in ARMS},
            "median_Q": {k: med(k, "Q_prod") for k in ARMS}, "median_Q_pseudo_q95": med("stationary", "Q_pseudo_q95"),
            "median_rare_share": float(np.median([r["rare_share"] for r in rs]))}
    json.dump(summ, open(out, "w"), indent=1)
    print(json.dumps(summ))
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "--summarise":
        sys.exit(0 if summarise(sys.argv[2], sys.argv[3]) else 1)
    else:
        run_gate(int(sys.argv[1]), sys.argv[2])
