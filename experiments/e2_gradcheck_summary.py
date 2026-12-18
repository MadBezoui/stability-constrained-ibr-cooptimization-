"""E2 (gradient check), per-function summary: norm of the central-FD gradient of every function (the reference) and the
relative error of the event-aware and of the continuous-only gradient, at each test point.

Reads results/e2_gradcheck.json (``python experiments/e2_microgrid_optimisation.py gradcheck``) and writes
results/e2_gradcheck_perfunction.json.  A large relative error of a function whose reference gradient is small
(e.g. ``fisl_zenith`` at the first point) is an absolute error that is small compared with the other functions.
"""
import json
import sys

import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else "results"
rows = json.load(open(f"{R}/e2_gradcheck.json"))["rows"]
out = []
for r in rows:
    ref = np.vstack([r["fd"]["gJ"], r["fd"]["gc"]])
    out.append(dict(u=r["u"], names=r["names"], ref=np.linalg.norm(ref, axis=1).tolist(),
                    e_ve=r["ve"]["rel_err_rows"], e_vn=r["ve_naive"]["rel_err_rows"]))
json.dump(out, open(f"{R}/e2_gradcheck_perfunction.json", "w"), indent=1)
for r in out:
    print("u =", r["u"])
    for n, a, e, v in zip(r["names"], r["ref"], r["e_ve"], r["e_vn"]):
        print(f"  {n:14s} |grad FD| = {a:9.3e}   event-aware {e:9.2e}   continuous-only {v:9.2e}")
