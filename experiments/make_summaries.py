"""Summaries of the robust designs on the test scenarios, and the table of the limiter study of the 39-bus system.

usage: python experiments/make_summaries.py <out_dir>

Writes, from the raw results of E4, E11 and E13:
  results/e4_summary.json    violation rate with 95 % Clopper-Pearson interval, mean objective and extreme indicators of the
                             nominal design (det) and of the robust designs of the first sample (rob<N>), 1000 test scenarios
  results/e11_summary.json   the same for the robust designs of the other samples, with paired counts against det
  results/e4_mcnemar.json    largest p-value of the McNemar tests of the robust designs of e4_summary against det
  <out_dir>/supplement/tables_s/tab_reg.tex    outcome after the bus-16 fault for each limiter hysteresis and step size
"""
import glob, json, os, sys
import numpy as np
from scipy.stats import beta, binomtest

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
R = "results"
os.makedirs(f"{OUT}/supplement/tables_s", exist_ok=True)


def load(f):
    with open(f) as fh:
        return json.load(fh)


def dump(obj, f, **k):
    with open(f, "w") as fh:
        json.dump(obj, fh, **k)


def cp_ci(k, n, a=0.05):
    """Clopper-Pearson interval of a proportion."""
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def mcnemar(a, b):
    """Discordant counts of two paired violation vectors and the exact p-value."""
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    return n10, n01, binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0


def violated(rows):
    """True where a dynamic constraint is violated (the first constraint, the headroom, is static)."""
    return np.array([max(r["c"][1:]) for r in rows]) > 1e-6


UNSMOOTHED = 2.0 + 0.036    # RoCoF limit plus the smoothing bound ln(N_t)/kappa: beyond it, the unsmoothed RoCoF violates it too

# ------------------------------------------------------------------ designs of the first training sample (seed 1000)
summ, viol = {}, {}
for tag in ("det", "rob3", "rob6", "rob12", "rob24"):
    rows = sorted((r for f in glob.glob(f"{R}/e4_test_{tag}_*.json") for r in load(f)["rows"]), key=lambda r: r["i"])
    if rows:
        train = load(f"{R}/e4_train_{tag}.json")
        rocof, nadir = [r["vals"]["isl_rocof"] for r in rows], min(r["vals"]["isl_nadir"] for r in rows)
    else:                                                  # trained and tested in E11 (N = 24)
        d = load(f"{R}/e11_{tag}_s1000.json")
        rows, train = d["rows"], dict(u=d["u"], sims=d["sims"], wall=d["wall_train"])
        rocof, nadir = [r["rocof"] for r in rows], np.nan
    v, rocof = violated(rows), np.array(rocof)
    k, n = int(v.sum()), len(rows)
    lo, hi = cp_ci(k, n)
    viol[tag] = v
    summ[tag] = dict(p=k / n, lo=lo, hi=hi, J=float(np.mean([r["J"] for r in rows])), k=k, u=train["u"], sims=train.get("sims"),
                     wall=train.get("wall"), nad=nadir, roc_max=float(rocof.max()),
                     p_unsmoothed_lower=float(np.mean(rocof > UNSMOOTHED)))
dump(summ, f"{R}/e4_summary.json", indent=1, default=float)
dump(dict(mcnemar_pmax=max(mcnemar(viol["det"], viol[t])[2] for t in viol if t != "det")), f"{R}/e4_mcnemar.json")

# ------------------------------------------------------------------ designs of the other training samples
reps = {}
for f in sorted(glob.glob(f"{R}/e11_rob*_s*.json")):
    d = load(f)
    if d["seed"] == 1000:
        continue
    v, rocof = violated(d["rows"]), np.array([r["rocof"] for r in d["rows"]])
    lo, hi = cp_ci(int(v.sum()), len(v))
    n10, n01, pv = mcnemar(viol["det"], v)
    reps.setdefault(str(d["N"]), []).append(
        dict(seed=d["seed"], p=int(v.sum()) / len(v), lo=lo, hi=hi, J=float(np.mean([r["J"] for r in d["rows"]])), u=d["u"],
             sims=d["sims"], n10=n10, n01=n01, pv=pv, roc_max=float(rocof.max()),
             p_unsmoothed_lower=float(np.mean(rocof > UNSMOOTHED))))
dump(reps, f"{R}/e11_summary.json", indent=1, default=float)

# ------------------------------------------------------------------ 39-bus system: limiter hysteresis and step size (E13)
CODE = {"loss of synchronism": "L", "recovered": "R", "prolonged limiting": "P"}
CFG = [(0.02, 5e-3), (0.02, 2.5e-3), (0.02, 1.25e-3), (0.01, 5e-3), (0.01, 2.5e-3), (0.05, 5e-3), (0.05, 2.5e-3)]
e13 = load(f"{R}/e13_ieee39_regularization.json")
lines = []
for key, label in (("initial", "initial"), ("joint (TR-SQP)", "final iterate"), ("initial, P +0.1%", "initial, $P^\\star$ +0.1\\%"),
                   ("initial, P +0.3%", "initial, $P^\\star$ +0.3\\%"), ("initial, P +1%", "initial, $P^\\star$ +1\\%"),
                   ("frequency-only", "frequency-only")):
    cells = []
    for eta, h in CFG:
        r = [r for r in e13 if r["design"] == key and abs(r["eta"] - eta) < 1e-12 and abs(r["h"] - h) < 1e-12]
        cells.append(CODE.get(r[0]["cls"], "C" if "more than" in r[0]["msg"] else "F") if r else "--")
    lines.append(label + " & " + " & ".join(cells) + " \\\\")
with open(f"{OUT}/supplement/tables_s/tab_reg.tex", "w") as fh:
    fh.write("\n".join(lines) + "\n")

for t, s in summ.items():
    print(f"{t:6s} violation {100 * s['p']:.1f} % ({100 * s['lo']:.1f} to {100 * s['hi']:.1f}), mean objective {s['J']:.4f}")
