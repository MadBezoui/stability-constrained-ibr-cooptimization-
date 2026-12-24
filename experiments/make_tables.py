"""LaTeX table bodies of the paper and of the supplement that compare the proposed gradients with the other methods.

usage: python experiments/make_tables.py <out_dir>     (writes <out_dir>/tables/ and <out_dir>/supplement/tables_s/)
The remaining bodies are written by e28_design_table.py (designs), make_extra_tables.py and make_summaries.py (supplement).
"""
import json, os, re, sys
import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
R = "results"
for d in ("tables", "supplement/tables_s"):
    os.makedirs(f"{OUT}/{d}", exist_ok=True)


def load(f):
    with open(f"{R}/{f}.json") as fh:
        return json.load(fh)


def sci(v, d=1):
    if v is None or not np.isfinite(v):
        return "--"
    m, e = f"{v:.{d}e}".split("e")
    return f"${m}\\cdot10^{{{int(e)}}}$"


def write(name, lines):
    txt = "\n".join(lines) + "\n"
    txt = re.sub(r"(?<=[&\s(\[])-(?=\d)", "$-$", txt)          # typographic minus signs
    txt = re.sub(r"(?<=[&\s])\+0\.0(?=\s)", "0.0", txt)        # no signed zero
    with open(f"{OUT}/{name}.tex", "w") as f:
        f.write(txt)


# ------------------------------------------------------------------ 39-bus system: cost and accuracy
timing, naive, c3 = load("e3_timing_clean"), load("e9_ieee39_naive"), load("e30_c3_sensitivities")
share = {"C1_23pct": 23, "C3_65pct": 65, "C5_84pct": 84}
lines = []
for case, pct in share.items():
    for sn, label in [("bus16_fault_line_trip", "fault"), ("gen32_trip", "trip")]:
        r = [x for x in timing if x["case"] == case and x["scenario"] == sn][0]
        e = [x for x in naive if x["case"] == case and x["scenario"] == sn]
        ea, en, mark = (e[0]["err_event_aware"], e[0]["err_continuous"], "") if e else (None, None, "")
        if case == "C3_65pct" and label == "fault":
            # central FD is itself inaccurate here: all parameters against Richardson extrapolation (E30)
            ea, en = max(q["event_aware"] for q in c3["rows"]), max(q["none"] for q in c3["rows"])
            mark = "$^\\dagger$"
        first = f"C{case[1]} ({pct}\\%) & {r['n_par']}" if label == "fault" else " & "
        if r.get("ok", True):
            lines.append(f"{first} & {label} & {r['events']} & {r['ratio']:.2f} & {r['speedup_vs_central_fd']:.1f} & "
                         f"{sci(ea)}{mark} & {sci(en)} \\\\")
        else:                                             # truncated run: timing and accuracy not meaningful
            lines.append(f"{first} & {label} & {r['events']}$^\\ast$ & -- & -- & -- & -- \\\\")
    if case != "C5_84pct":
        lines.append("\\addlinespace[2pt]")
write("tables/tab_ieee39", lines)

# ------------------------------------------------------------------ one converter: accuracy and release instant
e1 = load("e1_sensitivity")
lab = {"Pref": r"$P^\star$", "M": r"$M$", "D": r"$D$", "nq": r"$n_q$", "Xl": r"$X_\ell$", "Imax": r"$I_{\max}$",
       "t_c": r"$t_\mathrm{c}$"}
rows = [r for r in e1["rows"] if r["h"] == 2e-3]
ets = {r["param"]: r for r in e1["event_time_sens"]}
err = lambda p, m: [r for r in rows if r["param"] == p and r["method"] == m][0]["rel_err"]
write("supplement/tables_s/tab_smib",
      [f"{lab[p]} & {sci(err(p, 'event_aware'))} & {sci(err(p, 'continuous_only'))} & {ets[p]['dtau_ve']:.5f} & "
       f"{ets[p]['dtau_fd']:.5f} \\\\" for p in e1["params"]])

# ------------------------------------------------------------------ one converter: EMT cross-check
lines = []
for r in load("e5_emt")["rows"]:
    s = r["setting"]
    M, D = s[s.find("(") + 1:s.find(")")].replace("M=", "").replace("D=", "").split(",")
    lines.append(f"{s.split(' ')[0]} & {M} & {D} & {r['cct_phasor']:.3f} & {r['cct_emt']:.3f} & "
                 f"{100 * (r['cct_emt'] / r['cct_phasor'] - 1):+.1f} & {1e3 * r['rmse_f_hz']:.1f} \\\\")
write("supplement/tables_s/tab_emt", lines)

# ------------------------------------------------------------------ microgrid: solvers
ms = load("e2_multistart")
ms_sims = sum(r["sims"] for r in ms["runs"] if r["alg"] == "slsqp")
seq = load("e2_sequential")
spec = [("SLSQP, event-aware (proposed)", "e2_slsqp", None, True), ("TR-SQP, event-aware (proposed)", "e2_ve", None, True),
        ("TR-SQP, without event terms", "e2_ve_naive", None, False), ("TR-SQP, central FD", "e2_fd", None, False),
        ("COBYLA", "e2_cobyla", None, False), ("differential evolution", "e2_de", None, False),
        ("SLSQP, five starts, event-aware (proposed)", "e2_multistart", ms_sims, True),
        ("SLSQP, five starts, without event terms", "e2_ms_naive", None, False),
        ("economic dispatch only", "e2_economic", "--", False),
        ("dispatch, then controls (SLSQP)", "e2_sequential", None if seq["sims"] else seq["hist"][-1]["sims"], False)]
lines = []
for name, f, sims, ours in spec:
    d = load(f)
    u, bad = d["u"], max(d["c"]) > 1e-4
    J = f"{d['J']:.4f}"
    lines.append(("\\ours " if ours else "") + f"{name} & {J}{'$^a$' if bad else ''} & {d['sims'] if sims is None else sims} & {u[0]:.2f} & "
                 f"{u[1]:.2f} & {u[2]:.1f} & {u[3]:.1f} & {u[4]:.2f} & {u[5]:.2f} \\\\")
write("supplement/tables_s/tab_solvers", lines)

# ------------------------------------------------------------------ microgrid: moving mesh points or jump conditions
jc = load("e29_jump_conditions")
lines = []
for h in sorted({r["h"] for r in jc}, reverse=True):
    cells = []
    for pt in ("u2", "u3"):
        r = [q for q in jc if q["h"] == h and q["point"] == pt][0]
        cells += [sci(r["proposed"]), sci(r["jump"]), sci(r["none"])]
    lines.append(f"{1e3 * h:g} & " + " & ".join(cells) + " \\\\")
write("supplement/tables_s/tab_s_jump", lines)

# ------------------------------------------------------------------ 39-bus system, C3 after the fault: errors for all parameters
err = {r["param"]: r for r in c3["rows"]}
buses = [str(b) for b in c3["gfm"]]
write("supplement/tables_s/tab_s_c3all",
      [f"{l} & " + " & ".join(sci(err[f"{k}_{b}"][m]) for m in ("event_aware", "none") for b in buses) + " \\\\"
       for k, l in (("P", r"$P^\star$"), ("M", "$M$"), ("D", "$D$"), ("nq", "$n_q$"))])
print("39-bus, C3, fault: load factor", err["kL"]["event_aware"], err["kL"]["none"])
