"""LaTeX table bodies for the extended tables of the manuscript's supplementary material, from results/*.json.

usage: python experiments/make_extra_tables.py <out_dir>

Writes <out_dir>/supplement/tables_s/tab_s_*.tex (rows only, ``&``-separated, ready to be \\input between \\midrule and \\bottomrule):

  tab_s_windows    E20  Level 1: errors outside / inside the +-3h windows around events
  tab_s_tcbranch   E20  Level 1: clearing time on a grid point, forward / backward / central FD
  tab_s_rich       E21  Level 3: Richardson-extrapolated FD reference for the C3 fault
  tab_s_fail       E18  Level 2: failed simulations in the optimizations
  tab_s_seq        E19  Level 2: stability of the event sequence of the final designs
  tab_s_chron      E22  Level 3: chronology of the loss of synchronism of the frequency-only design
  tab_s_e23b       E23b Level 3: simulations along the cost-descent direction from the final iterate
  tab_s_gradfun    E2   Level 2: per-function gradient check
  tab_s_designs    E4/E11 Level 2: every scenario design (all training samples)
  tab_s_data       data/checksums.json: dataset versions and SHA-256 checksums (needs the LaTeX packages url and seqsplit)
"""
import json
import os
import sys

import numpy as np

OUT = (sys.argv[1] if len(sys.argv) > 1 else "out") + "/supplement/tables_s"
R = "results"
os.makedirs(OUT, exist_ok=True)


def load(name):
    with open(f"{R}/{name}.json") as f:
        return json.load(f)


def sci(v, d=1):
    if v is None or not np.isfinite(v):
        return "--"
    if v == 0:
        return "0"
    m, e = f"{v:.{d}e}".split("e")
    return f"${m}\\cdot10^{{{int(e)}}}$"


def write(name, lines):
    with open(f"{OUT}/{name}.tex", "w") as f:
        f.write("\n".join(lines) + "\n")


PN = {"Pref": r"$P^\star$", "M": "$M$", "D": "$D$", "nq": "$n_q$", "Xl": "$X_l$", "Imax": r"$I_{\max}$", "t_c": "$t_c$"}

# ------------------------------------------------------------------------------------------------ E20
e20 = load("e20_event_windows")
hs = [4e-3, 2e-3, 1e-3]
lines = []
for p in ["Pref", "M", "D", "nq", "Xl", "Imax", "t_c"]:
    cells = []
    for h in hs:
        r = [x for x in e20["rows"] if x["param"] == p and abs(x["h"] - h) < 1e-12][0]
        cells += [sci(r["err_out"]), sci(r["err_in"])]
    lines.append(f"{PN[p]} & " + " & ".join(cells) + r" \\")
write("tab_s_windows", lines)

lines = []
for h in [2e-3, 1e-3, 4e-3]:
    for eps in [1e-6, 1e-7, 1e-8]:
        r = [x for x in e20["tc_branch"] if abs(x["h"] - h) < 1e-12 and abs(x["eps"] - eps) < 1e-15][0]
        lines.append(f"{h * 1e3:g} & {'yes' if r['on_grid'] else 'no'} & $10^{{{int(round(np.log10(eps)))}}}$ & {sci(r['err_fwd'])} & "
                     f"{sci(r['err_bwd'])} & {sci(r['err_cen'])} & {sci(r['fwd_vs_bwd'])} " + r"\\")
write("tab_s_tcbranch", lines)

# ------------------------------------------------------------------------------------------------ E21
e21 = load("e21_c3_reference")
lines = []
for r in e21["rows"]:
    name = r["param"].replace("_", r"\_")
    name = "$k_L$" if r["param"] == "kL" else f"\\texttt{{{name}}}"
    lines.append(f"{name} & {sci(r['rich_1e-06_5e-07']['out'], 2)} & {sci(r['rich_1e-07_5e-08']['out'], 2)} & "
                 f"{sci(r['cen_1e-06']['out'], 2)} & {sci(r['cen_1e-07']['out'], 2)} & {sci(r['cen_1e-08']['out'], 2)} "
                 f"& {sci(r['rich_1e-06_5e-07']['inwin'], 2)} " + r"\\")
write("tab_s_rich", lines)

# ------------------------------------------------------------------------------------------------ E18
lines = []
for tag, label in [("slsqp", "SLSQP, one start"), ("trsqp", "TR-SQP, one start"), ("ms", "SLSQP, five starts"),
                   ("rob_3_s1000", "robust design, $N=3$"), ("rob_6_s1000", "robust design, $N=6$"),
                   ("rob_12_s1000", "robust design, $N=12$"), ("rob_24_s1000", "robust design, $N=24$")]:
    d = load(f"e18_failures_{tag}")
    lines.append(f"{label} & {d['n_calls']} & {d['n_failed']} " + r"\\")
write("tab_s_fail", lines)

# ------------------------------------------------------------------------------------------------ E19
e19 = load("e19_summary")
lines = []
for key in ["local", "multistart", "rob3", "rob6", "rob12", "rob24"]:
    d = e19[key]
    cells = []
    for eps in ["0.001", "0.01", "0.1"]:
        r = d["rows"].get(eps)  # eps = 1e-3 was run for the deterministic designs only
        cells += ["--", "--"] if r is None else [f"{100 * r['names']:.0f}", f"{100 * r['full']:.0f}"]
    lab = d["label"].replace("N=", "$N=") + ("$" if "N=" in d["label"] else "")
    lines.append(f"{lab} & {d['rows']['0.01']['trials']} & " + " & ".join(cells) + f" & {d['min_margin_ms']:.3f} " + r"\\")
write("tab_s_seq", lines)

# ------------------------------------------------------------------------------------------------ E22
e22 = load("e22_loss_of_synchronism")
cfgs = []
for r in e22:
    k = (r["eta"], r["h"])
    if k not in cfgs:
        cfgs.append(k)


def cause(r):
    if r["ok"]:
        return "complete"
    return "cap" if "events" in r["msg"] else "Newton"


lines = []
for eta, h in sorted(cfgs, key=lambda c: (c[0] != 0.02, c[0], -c[1])):
    a = [r for r in e22 if r["eta"] == eta and r["h"] == h and r["cap"] == 400][0]
    b = [r for r in e22 if r["eta"] == eta and r["h"] == h and r["cap"] != 400][0]
    # first_over_pi_after_clear: seconds after the clearing instant; t_stop: absolute simulation time
    lines.append(f"{eta * 100:g} & {h * 1e3:g} & {1e3 * a['first_over_pi_after_clear']:.1f} & "
                 f"{a['t_stop']:.2f} & {a['n_events']} & {a['dev_at_stop']:.0f} & "
                 f"{cause(b)} & {b['t_stop']:.2f} & {b['n_events']} & {b['dev_at_stop']:.0f} " + r"\\")
write("tab_s_chron", lines)

# ------------------------------------------------------------------------------------------------ E23b
e23b = load("e23b_descent_direction")
T_CLEAR = 0.6  # Level-3 bus-16 fault: applied at 0.5 s, cleared after 0.1 s; last_event_t is an absolute time
lines = []
for r in e23b:
    s = r["s"]
    lines.append(f"{100 * s:g} & {r['events']} & {r['limiter_events_after_clearing']} & {r['last_event_t'] - T_CLEAR:.2f} & "
                 f"{'yes' if r['ok'] else 'no'} " + r"\\")
write("tab_s_e23b", lines)

# ------------------------------------------------------------------------------------------------ E2 per function
pf = load("e2_gradcheck_perfunction")
NAMES = {"J": "$J$", "bess_headroom": "headroom", "isl_nadir": "islanding nadir", "isl_rocof": "islanding RoCoF",
         "fisl_nadir": "fault-islanding nadir", "fisl_zenith": "fault-islanding zenith", "fisl_vrec": "bus-0 voltage",
         "pvf_vrec": "bus-2 voltage", "pvf_settle": "bus-2 settling"}
lines = []
for i, n in enumerate(pf[0]["names"]):
    cells = []
    for pt in pf:
        cells += [sci(pt["ref"][i], 1), sci(pt["e_ve"][i], 1), sci(pt["e_vn"][i], 1)]
    lines.append(f"{NAMES[n]} & " + " & ".join(cells) + r" \\")
write("tab_s_gradfun", lines)

# ------------------------------------------------------------------------------------------------ all scenario designs
e4 = load("e4_summary")
e11 = load("e11_summary")
rows = [("reserve design", "--", e4["det"])]
for n, k in [(3, "rob3"), (6, "rob6"), (12, "rob12"), (24, "rob24")]:
    rows.append((str(n), "1000", e4[k]))
for n in ["3", "12", "24"]:
    for r in e11[n]:
        rows.append((n, str(r["seed"]), r))
order = {"reserve design": 0, "3": 1, "6": 2, "12": 3, "24": 4}
rows.sort(key=lambda t: (order[t[0]], t[1]))
lines = []
for n, seed, r in rows:
    u = r["u"]
    lines.append(f"{n} & {seed} & ${u[0]:.3f}$ & {u[3]:.1f} & {100 * r['p']:.1f} ({100 * r['lo']:.1f}--{100 * r['hi']:.1f}) & "
                 f"{r['J']:.4f} & {r['roc_max']:.2f} " + r"\\")
write("tab_s_designs", lines)

# ------------------------------------------------------------------------------------------------ dataset versions
man = json.load(open("data/checksums.json"))
lines = []
for name, spec in man.items():
    ver = spec.get("commit", spec.get("version", ""))
    ver = ver[:7] if len(ver) == 40 else ver
    tname = name.replace("_", r"\_")
    if "files" in spec:
        for rel, info in spec["files"].items():
            f = rel.split("/", 1)[1]
            lines.append(f"\\texttt{{{tname}}} & \\texttt{{{ver}}} & \\path{{{f}}} & \\texttt{{\\seqsplit{{{info['sha256']}}}}} " + r"\\")
    else:
        t = spec["tree"]
        lines.append(f"\\texttt{{{tname}}} & \\texttt{{{ver}}} & \\path{{Event_Library}} ({t['n_files']} files, tree digest) & "
                     f"\\texttt{{\\seqsplit{{{t['tree_sha256']}}}}} " + r"\\")
write("tab_s_data", lines)
print("tables written to", OUT)
