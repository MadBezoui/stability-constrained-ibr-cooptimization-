"""Aggregate the E19 event-sequence results: share of perturbed simulations whose event sequence is unchanged
(names and order; names, order and grid intervals) and the closest approach of an independent state event to a grid point."""
import json, sys
R = sys.argv[1] if len(sys.argv) > 1 else "results"
designs = [("local", "inertia design"), ("multistart", "reserve design"), ("rob3", "robust design, N=3"),
           ("rob6", "robust design, N=6"), ("rob12", "robust design, N=12"), ("rob24", "robust design, N=24")]
out = {}
for key, label in designs:
    d = json.load(open(f"{R}/e19_event_sequence_{key}.json"))
    K = d["K"]; rows = {}
    for e in d["eps"]:
        k = str(e); n = tot = nn = 0
        for c in d["cases"]:
            for cont in c["same"][k]:
                tot += K; n += c["same"][k][cont]; nn += c["same_names"][k][cont]
        rows[k] = dict(names=nn / tot, full=n / tot, trials=tot)
    marg = min(v for c in d["cases"] for v in c["margin_state_ms"].values() if v is not None)
    out[key] = dict(label=label, rows=rows, min_margin_ms=marg, ncases=len(d["cases"]), K=K)
json.dump(out, open(f"{R}/e19_summary.json", "w"), indent=1)
if __name__ == "__main__":
    for key, v in out.items():
        print(key, v["label"], "trials/eps", list(v["rows"].values())[0]["trials"], "min margin %.4f ms" % v["min_margin_ms"])
        for k, r in v["rows"].items():
            print("   eps %-7s names %.3f  full %.3f" % (k, r["names"], r["full"]))
