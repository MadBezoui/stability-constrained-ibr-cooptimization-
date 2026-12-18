"""Figures (vector PDF, IEEE column widths) and LaTeX table bodies for the accompanying manuscript.

usage: python experiments/make_paper_figures.py <out_dir>
"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import beta, binomtest

OUT = sys.argv[1] if len(sys.argv) > 1 else "paper"
os.makedirs(f"{OUT}/figs", exist_ok=True); os.makedirs(f"{OUT}/tables", exist_ok=True)
R = "results"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.5, "lines.linewidth": 1.0,
    "grid.linewidth": 0.3, "grid.color": "#d9d9d9", "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False, "pdf.fonttype": 42,
    "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.015,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "legend.handlelength": 2.2, "legend.borderaxespad": 0.2, "legend.labelspacing": 0.25,
})
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#666666"
TXT_DARK = "#191919"
W1, W2 = 3.5, 7.16


def load(f):
    try:
        return json.load(open(f))
    except FileNotFoundError:
        return None


def cp_ci(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def panel(ax, s, loc="ul"):
    if loc == "ll":
        ax.text(0.03, 0.03, s, transform=ax.transAxes, ha="left", va="bottom", fontsize=8)
    else:
        ax.text(0.01, 0.98, s, transform=ax.transAxes, ha="left", va="top", fontsize=8)


def sci(v, d=1):
    if v is None or not np.isfinite(v):
        return "--"
    m, e = f"{v:.{d}e}".split("e")
    return f"${m}\\cdot10^{{{int(e)}}}$"


# ====================================================================== Level 1: trajectories
z = np.load(f"{R}/e8_smib.npz")
t = z["t"]
fig, axs = plt.subplots(1, 2, figsize=(W1, 1.5), gridspec_kw=dict(wspace=0.45))
ev = dict(zip(z["ev_name"], z["ev_t"]))
for ax in axs:
    ax.axvspan(ev["fault_on"], ev["fault_clear"], color="#eeeeee", lw=0, zorder=0)
    ax.axvline(ev["gfm_limit_off"], color=GREY, lw=0.5, ls=":")
    ax.set_xlim(0, 1.5); ax.set_xticks([0, 0.5, 1.0, 1.5])
    ax.set_xlabel("time (s)")
ax = axs[0]
ax.plot(t, z["iabs"], color=C[0], label=r"$|i|$")
ax.axhline(1.25, color=GREY, lw=0.6, ls="--")
ax.text(1.47, 1.27, r"$I_{\max}$", fontsize=6.5, color=GREY, va="bottom", ha="right")
ax.set_ylabel(r"$|i|$ (pu)")
ax.text(0.5 * (ev["fault_on"] + ev["fault_clear"]), 0.3, "fault", ha="center", fontsize=6, color=GREY, rotation=90, va="bottom")
ax.text(ev["gfm_limit_off"] + 0.03, 0.3, "limit\nrelease", ha="left", fontsize=6, color=GREY, va="bottom")
ax.set_ylim(0.2, 1.55)
panel(ax, "(a)")
ax = axs[1]
k = 25
ax.plot(t, z["SxA_tc"][:, 0], color=C[0], label="event-aware")
ax.plot(t[::k], z["FD_tc"][::k, 0], ls="none", marker="o", ms=2.4, mfc="none", mec=C[1], mew=0.7,
        label="central FD")
ax.plot(t, z["SxN_tc"][:, 0], color=C[2], ls="-.", label="continuous-only")
ax.set_ylabel(r"$\partial\delta/\partial t_c$ (rad/s)")
ax.set_ylim(-2.0, 10.8)
ax.legend(loc="upper right", ncol=1, fontsize=5.0, handlelength=1.2, labelspacing=0.15, borderpad=0.25, handletextpad=0.3, borderaxespad=0.2)
panel(ax, "(b)", "ll")
fig.savefig(f"{OUT}/figs/fig_smib.pdf"); plt.close(fig)

# ====================================================================== Level 1: accuracy table
e1 = load(f"{R}/e1_sensitivity.json")
lab = {"Pref": r"$P^\star$", "M": r"$M$", "D": r"$D$", "nq": r"$n_q$", "Xl": r"$X_\ell$", "Imax": r"$I_{\max}$",
       "t_c": r"$t_c$"}
rows = [r for r in e1["rows"] if r["h"] == 2e-3]
ets = {r["param"]: r for r in e1["event_time_sens"]}
lines = []
for pn in e1["params"]:
    a = [r for r in rows if r["param"] == pn and r["method"] == "event_aware"][0]["rel_err"]
    b = [r for r in rows if r["param"] == pn and r["method"] == "continuous_only"][0]["rel_err"]
    r = ets[pn]
    lines.append(f"{lab[pn]} & {sci(a)} & {sci(b)} & {r['dtau_ve']:.5f} & {r['dtau_fd']:.5f} \\\\")
open(f"{OUT}/tables/tab_smib.tex", "w").write("\n".join(lines) + "\n")

# ====================================================================== Level 2: convergence of the solvers
def best_feasible(hist, tol=1e-4):
    xs, ys, best = [], [], np.inf
    for h in hist:
        if h["viol"] <= tol and h["J"] < best:
            best = h["J"]
        xs.append(h["sims"]); ys.append(best if np.isfinite(best) else np.nan)
    return np.array(xs), np.array(ys)


fig, ax = plt.subplots(figsize=(W1, 2.55))
spec = [("e2_slsqp", "SLSQP, event-aware gradients", C[0], "-"),
        ("e2_ve", "TR-SQP, event-aware gradients", C[0], "--"),
        ("e2_fd", "TR-SQP, central FD", C[1], "-"),
        ("e2_cobyla", "COBYLA (derivative-free)", C[2], "-."),
        ("e2_de", "differential evolution", C[6], ":")]
for yb, txt in [(0.1190, "high-inertia basin"), (0.0829, "FFR basin")]:
    ax.axhline(yb, color=GREY, lw=0.5, ls=(0, (1, 2)))
    ax.text(9, yb - 0.0012, txt, fontsize=6.5, color=GREY, va="top")   # below the line: curves stay above
for f_, lbl, col, ls in spec:
    d = load(f"{R}/{f_}.json")
    x, y = best_feasible(d["hist"])
    x = np.maximum(x, 1)
    ax.step(x, y, where="post", color=col, ls=ls, label=lbl, lw=1.1 if ls != ":" else 1.4)
ms = load(f"{R}/e2_multistart.json"); mn = load(f"{R}/e2_ms_naive.json")
ms_sims = sum(r["sims"] for r in ms["runs"] if r["alg"] == "slsqp")
ax.plot([ms_sims], [ms["J"]], marker="*", ms=7, color=C[7], ls="none", label="5 starts, event-aware")
ax.plot([mn["sims"]], [mn["J"]], marker="D", ms=3.8, mfc="none", mec=C[5], mew=0.9, ls="none",
        label="5 starts, continuous-only")
ax.set_xscale("log"); ax.set_xlim(8, 3000); ax.set_ylim(0.075, 0.165)
ax.set_xlabel("number of simulations"); ax.set_ylabel(r"best feasible cost $J$")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=6.3, columnspacing=1.2)
fig.savefig(f"{OUT}/figs/fig_convergence.pdf"); plt.close(fig)

# ====================================================================== Level 2: directional derivatives (E14)
e14 = load(f"{R}/e14_directional_fd.json")

# ====================================================================== Level 2: co-optimization table
def fmt_u(u):
    return f"{u[1]:.2f} & {u[2]:.1f} & {u[3]:.1f} & {u[4]:.2f} & {u[5]:.2f}"


rowsT = []
MAXVIOL = {}
def addrow(name, f, sims=None, key=None):
    d = load(f"{R}/{f}.json")
    if d is None:
        return
    u = d["u"]; J = d["J"]; viol = max(0.0, max(d["c"]))
    s = d["sims"] if sims is None else sims
    rowsT.append(f"{name} & {J:.4f} & {s} & {u[0]:.2f} & {fmt_u(u)} \\\\")
    MAXVIOL[name] = viol


_ms = load(f"{R}/e2_multistart.json")
MS_SIMS = sum(r["sims"] for r in _ms["runs"] if r["alg"] == "slsqp")      # the five SLSQP starts
addrow("SLSQP, EA", "e2_slsqp")
addrow("TR-SQP, EA", "e2_ve")
addrow("TR-SQP, CO", "e2_ve_naive")
addrow("TR-SQP, FD", "e2_fd")
addrow("COBYLA", "e2_cobyla")
addrow("DE", "e2_de")
addrow("5 starts, EA", "e2_multistart", sims=MS_SIMS)
addrow("5 starts, CO", "e2_ms_naive")
addrow("Economic only", "e2_economic", sims="--")      # static dispatch: no dynamic simulation in the loop
_seq = load(f"{R}/e2_sequential.json")
addrow("Sequential", "e2_sequential", sims=_seq["hist"][-1]["sims"] if _seq and not _seq["sims"] else None)
open(f"{OUT}/tables/tab_mg.tex", "w").write("\n".join(rowsT) + "\n")
json.dump(dict(maxviol=MAXVIOL, ms_slsqp_sims=MS_SIMS), open(f"{R}/tab_mg_meta.json", "w"), indent=1)

# ====================================================================== Level 2: traces and directional-derivative test
tr = load(f"{R}/e8_microgrid_traces.json")
fig, axs = plt.subplots(1, 2, figsize=(W1, 1.6), gridspec_kw=dict(wspace=0.42))
ax = axs[0]
names = [("initial", "initial ($u_0$)", C[1], "-."), ("local", "local opt.", C[2], "--"),
         ("multistart", "multi-start opt.", C[0], "-"), ("robust12", "robust ($N=12$)", C[6], ":")]
for key, lbl, col, ls in names:
    d = tr[f"{key}|unintentional_islanding"]
    tt = np.array(d["t"])
    ax.plot(tt, d["f"], color=col, ls=ls, label=lbl, lw=1.0 if ls != ":" else 1.3)
ax.axhline(49.0, color=GREY, lw=0.6, ls="--")
ax.text(2.95, 49.03, r"$f_{\min}$", fontsize=6.5, color=GREY, ha="right", va="bottom")
ax.set_ylabel("frequency (Hz)")
ax.set_xlabel("time (s)")
ax.set_ylim(48.8, 50.12)
ax.set_xlim(0, 3.0)
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.5), fontsize=5.3, handlelength=2.0, labelspacing=0.25, borderpad=0.3)
panel(ax, "(a)", "ll")
ax = axs[1]
if e14:
    pts = []
    for r in e14:
        if r["point"] not in pts:
            pts.append(r["point"])
    cols = {pts[0]: C[0], pts[1]: C[1], pts[2]: C[6]}
    short = {pts[0]: "$u_0$", pts[1]: "test pt.", pts[2]: "multi-start"}
    for pt in pts:
        rr = [r for r in e14 if r["point"] == pt]
        eps = np.array([x["eps"] for x in rr[0]["rows"]])
        fw = np.max([[x["fwd_err"] for x in r["rows"]] for r in rr], 0)
        ce = np.max([[x["cen_err"] for x in r["rows"]] for r in rr], 0)
        ax.loglog(eps, fw, color=cols[pt], ls="--", marker="o", ms=2.0, mfc="none", mew=0.6)
        ax.loglog(eps, ce, color=cols[pt], ls="-", marker="s", ms=2.0, mew=0.6, label=short[pt])
    ax.set_xlabel(r"perturbation $\epsilon$")
    ax.set_ylabel("relative error")
    ax.set_xlim(5e-10, 2e-2); ax.set_ylim(1e-10, 1e-1)
    ax.set_xticks([1e-9, 1e-6, 1e-3]); ax.set_yticks([1e-10, 1e-7, 1e-4, 1e-1])
    ax.invert_xaxis()
    ax.legend(loc="upper right", fontsize=5.3, handlelength=1.3, labelspacing=0.2, borderpad=0.3, handletextpad=0.4)
    panel(ax, "(b)", "ll")
fig.savefig(f"{OUT}/figs/fig_mg_dyn.pdf"); plt.close(fig)

# ====================================================================== Level 2: robustness
def e4_rows(tag):
    rows = []
    for f in glob.glob(f"{R}/e4_test_{tag}_*.json"):
        rows += load(f)["rows"]
    return sorted(rows, key=lambda r: r["i"])


tags = [("det", "nominal"), ("rob3", "3"), ("rob6", "6"), ("rob12", "12"), ("rob24", "24")]
summ = {}
for tag, lbl in tags:
    rows = e4_rows(tag)
    src = "e4"
    if len(rows) < 1000 and tag != "det":
        # designs trained only in E11 with the E4 training seed 1000 (e.g. N = 24)
        d11 = load(f"{R}/e11_{tag}_s1000.json")
        if d11 is None:
            continue
        rows = [dict(i=r["i"], J=r["J"], c=r["c"], vals=dict(isl_rocof=r["rocof"], isl_nadir=np.nan)) for r in d11["rows"]]
        tr_ = dict(u=d11["u"], sims=d11["sims"], wall=d11["wall_train"])
        src = "e11"
    if len(rows) < 1000:
        continue
    dyn = np.array([max(r["c"][1:]) for r in rows])
    viol = dyn > 1e-6
    kk, n = int(viol.sum()), len(rows)
    lo, hi = cp_ci(kk, n)
    if src == "e4":
        tr_ = load(f"{R}/e4_train_{tag}.json")
    summ[tag] = dict(lbl=lbl, k=kk, n=n, p=kk / n, lo=lo, hi=hi, J=float(np.mean([r["J"] for r in rows])),
                     nad=min(r["vals"]["isl_nadir"] for r in rows), roc=np.array([r["vals"]["isl_rocof"] for r in rows]),
                     viol=viol, u=tr_["u"], sims=tr_.get("sims"), wall=tr_.get("wall"))
json.dump({k: dict(p=v["p"], lo=v["lo"], hi=v["hi"], J=v["J"], k=v["k"], u=v["u"], sims=v["sims"], wall=v["wall"],
                   nad=v["nad"], roc_max=float(v["roc"].max()),
                   p_unsmoothed_lower=float(np.mean(v["roc"] > 2.0 + 0.036)))
           for k, v in summ.items()}, open(f"{R}/e4_summary.json", "w"), indent=1, default=float)
# replications of the training (E11): other independent training samples (seeds != 1000)
reps = {}
for f in sorted(glob.glob(f"{R}/e11_rob*_s*.json")):
    d = load(f)
    if d["seed"] == 1000:
        continue
    dyn = np.array([max(r["c"][1:]) for r in d["rows"]]); v = dyn > 1e-6
    kk = int(v.sum()); lo_, hi_ = cp_ci(kk, len(v))
    a_ = summ["det"]["viol"] if "det" in summ else None
    n10, n01 = (int((a_ & ~v).sum()), int((~a_ & v).sum())) if a_ is not None else (0, 0)
    pv = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    reps.setdefault(d["N"], []).append(dict(seed=d["seed"], p=kk / len(v), lo=lo_, hi=hi_, J=float(np.mean([r["J"] for r in d["rows"]])),
                                            u=d["u"], sims=d["sims"], n10=n10, n01=n01, pv=pv,
                                            roc_max=float(max(r["rocof"] for r in d["rows"])),
                                            p_unsmoothed_lower=float(np.mean(np.array([r["rocof"] for r in d["rows"]]) > 2.036))))
if reps:
    json.dump({str(k): v for k, v in reps.items()}, open(f"{R}/e11_summary.json", "w"), indent=1, default=float)
if summ:
    fig, axs = plt.subplots(1, 2, figsize=(W1, 1.6), gridspec_kw=dict(wspace=0.45))
    ax = axs[0]
    ks = list(summ); xs = np.arange(len(ks))
    p = np.array([summ[k]["p"] for k in ks]); lo = np.array([summ[k]["lo"] for k in ks]); hi = np.array([summ[k]["hi"] for k in ks])
    ax.errorbar(xs, 100 * p, yerr=[100 * (p - lo), 100 * (hi - p)], fmt="o", ms=3, color=C[0], ecolor=C[0],
                elinewidth=0.8, capsize=2, zorder=3)
    for x_, pp in zip(xs, p):
        if x_ == 0:
            ax.text(x_ + 0.12, 100 * pp, f"{100*pp:.1f}", fontsize=5.8, va="bottom", ha="left")
        else:
            ax.text(x_ - 0.12, 100 * pp, f"{100*pp:.1f}", fontsize=5.8, va="bottom", ha="right")
    for N_, rr in reps.items():
        tag_ = f"rob{N_}"
        if tag_ not in ks:
            continue
        x0 = ks.index(tag_)
        for j, q in enumerate(sorted(rr, key=lambda q: q["seed"])):
            xx = x0 + 0.14 * (j + 1)          # to the right of the seed-1000 design
            ax.errorbar([xx], [100 * q["p"]], yerr=[[100 * (q["p"] - q["lo"])], [100 * (q["hi"] - q["p"])]], fmt="o", ms=2.6,
                        mfc="white", color=GREY, ecolor=GREY, elinewidth=0.6, capsize=1.2, mew=0.7)
    ax.set_xticks(xs); ax.set_xticklabels(["nom." if summ[k]["lbl"] == "nominal" else summ[k]["lbl"] for k in ks])
    ax.set_xlabel(r"training scenarios $N$"); ax.set_ylabel("violation probability (%)")
    ax.set_yscale("log"); ax.set_ylim(2, 150)
    ax.set_xlim(-0.6, len(ks) - 0.35)
    panel(ax, "(a)", "ll")
    ax = axs[1]
    mk = {"det": "*", "rob3": "o", "rob6": "s", "rob12": "^", "rob24": "D"}
    for k in ks:
        sz = 5.5 if k == "det" else 3.6
        ax.plot([100 * summ[k]["p"]], [summ[k]["J"]], ls="none", marker=mk[k], ms=sz, color=C[0], zorder=3,
                label="nominal" if k == "det" else f"$N={summ[k]['lbl']}$")
        N_ = None if k == "det" else int(summ[k]["lbl"])
        for q in reps.get(N_, []):
            ax.plot([100 * q["p"]], [q["J"]], ls="none", marker=mk[k], ms=sz, mfc="white", color=GREY, mew=0.7)
    ax.set_xscale("log"); ax.set_xlim(2, 150)
    ax.set_xlabel("violation probability (%)"); ax.set_ylabel(r"mean cost $J$")
    ax.legend(loc="upper right", fontsize=5.3, handlelength=1.0, labelspacing=0.2, borderpad=0.3, handletextpad=0.3)
    panel(ax, "(b)", "ll")
    fig.savefig(f"{OUT}/figs/fig_robust.pdf"); plt.close(fig)
    lines = []
    base = summ.get("det")
    pmax = 0.0
    for k in ks:
        s_ = summ[k]
        if k == "det" or base is None:
            mc = "--"
        else:
            a_, b_ = base["viol"], s_["viol"]
            n10, n01 = int((a_ & ~b_).sum()), int((~a_ & b_).sum())
            pv = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
            pmax = max(pmax, pv)
            mc = f"{n10}/{n01}"
        u = s_["u"]
        lines.append(f"{s_['lbl'].capitalize()} & {u[0]:.3f} & {u[3]:.1f} & {100*s_['p']:.1f} ({100*s_['lo']:.1f}--{100*s_['hi']:.1f}) & "
                     f"{s_['J']:.4f} & {s_['roc'].max():.2f} & {mc} \\\\")
    json.dump(dict(mcnemar_pmax=pmax), open(f"{R}/e4_mcnemar.json", "w"))
    open(f"{OUT}/tables/tab_robust.tex", "w").write("\n".join(lines) + "\n")

# ====================================================================== Level 3: IEEE 39-bus
tc = load(f"{R}/e3_timing_clean.json"); e9 = load(f"{R}/e9_ieee39_naive.json")
e8c = load(f"{R}/e8_ieee39_C3.json"); e10 = load(f"{R}/e10_ieee39_fault_opt.json"); e9b = load(f"{R}/e9b_c3_fd_eps.json"); e21 = load(f"{R}/e21_c3_reference.json")
fig, axs = plt.subplots(1, 3, figsize=(W2, 1.72), gridspec_kw=dict(wspace=0.32))
ax = axs[0]
for sn, lbl, col, mk in [("bus16_fault_line_trip", "bus-16 fault", C[0], "o"), ("gen32_trip", "gen-32 trip", C[1], "s")]:
    rr = sorted([r for r in tc if r["scenario"] == sn and r.get("ok", True)], key=lambda r: r["n_par"])
    ax.plot([r["n_par"] for r in rr], [r["speedup_vs_central_fd"] for r in rr], marker=mk, ms=3.5, color=col,
            label=f"{lbl}, vs central FD")
    ax.plot([r["n_par"] for r in rr], [r["speedup_vs_forward_fd"] for r in rr], marker=mk, ms=3.5, color=col,
            mfc="white", ls="--", label=f"{lbl}, vs forward FD")
ax.set_xlabel(r"number of parameters $k$"); ax.set_ylabel("gradient speed-up (×)")
ax.set_xlim(3, 23); ax.set_ylim(0, None)
ax.legend(loc="lower right", fontsize=5.8)
panel(ax, "(a)")
ax = axs[1]
c0 = np.load(f"{R}/e3_traj_C0_0pct_gen32_trip.npz")
ax.plot(c0["t"], 60 * c0["w"], color=GREY, ls="-.", label="C0, all synchronous")
if e8c:
    r0, r1 = e8c["res3"]["initial"], e8c["res3"]["optimised"]
    ax.plot(r0["t"], r0["f"], color=C[1], ls="--", label="C3, initial")
    ax.plot(r1["t"], r1["f"], color=C[2], ls=":", lw=1.4, label="C3, frequency-only optimum")
ax.axhline(59.6, color=GREY, lw=0.6, ls="--")
ax.text(0.15, 59.588, r"$f_{\min}$", fontsize=7, color=GREY, ha="left", va="top")
ax.set_xlabel("time (s)"); ax.set_ylabel("COI frequency (Hz)")
ax.set_xlim(0, 8); ax.set_ylim(59.4, 60.05)
ax.legend(loc="upper right", fontsize=5.8)
panel(ax, "(b)")
ax = axs[2]
e13b = load(f"{R}/e13b_initial_h_traces.json")
if e13b:
    a5, a125, fo = e13b["0.005"], e13b["0.00125"], e13b["freq_only_5ms"]
    ax.plot(a125["t"], a125["V"], color=C[0], ls="-", lw=0.6, label=r"initial, 1.25 ms")
    ax.plot(a5["t"], a5["V"], color=C[1], ls="--", label=r"initial, 5 ms")
    ax.plot(fo["t"], fo["V"], color=C[2], ls=":", lw=1.4, label=r"freq.-only, 5 ms")
    if not fo["ok"]:
        ax.plot([fo["t"][-1]], [fo["V"][-1]], marker="x", ms=5, color=C[7], mew=1.2, ls="none")
        ax.annotate("loss of synchronism", xy=(fo["t"][-1], fo["V"][-1]), xytext=(2.97, 1.085),
                    fontsize=6, color=TXT_DARK, ha="right", va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=TXT_DARK, shrinkB=3))
    ax.legend(loc="lower center", fontsize=5.2, ncol=2, frameon=False, handlelength=1.4,
              columnspacing=0.8, handletextpad=0.3, borderaxespad=0.1, labelspacing=0.15)
ax.axhline(0.9, color=GREY, lw=0.6, ls="--")
ax.axvspan(0.5, 0.6, color="#eeeeee", lw=0, zorder=0)
ax.set_xlabel("time (s)"); ax.set_ylabel("lowest load-bus voltage (pu)")
ax.set_xlim(0, 3); ax.set_ylim(-0.34, 1.15); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
panel(ax, "(c)")
fig.savefig(f"{OUT}/figs/fig_ieee39.pdf"); plt.close(fig)

lines = []
share = {"C1_23pct": "23", "C3_65pct": "65", "C5_84pct": "84"}
for case in ["C1_23pct", "C3_65pct", "C5_84pct"]:
    for sn, sl in [("bus16_fault_line_trip", "fault"), ("gen32_trip", "trip")]:
        r = [x for x in tc if x["case"] == case and x["scenario"] == sn][0]
        e = [x for x in (e9 or []) if x["case"] == case and x["scenario"] == sn]
        ea = e[0]["err_event_aware"] if e else None
        en = e[0]["err_continuous"] if e else None
        mark = ""
        if case == "C3_65pct" and sl == "fault" and e21:
            # strongly curved trajectory: central FD with the default perturbation is itself inaccurate; the reference is the
            # Richardson extrapolation of central FD (E21), pair of perturbations (1e-6, 5e-7) or (1e-7, 5e-8), whichever
            # is closer to the event-aware sensitivity per parameter; error outside the three-step event windows
            best = {}
            for q in e21["rows"]:
                best[q["param"]] = min(q["rich_1e-06_5e-07"]["out"], q["rich_1e-07_5e-08"]["out"])
            ea, mark = max(best.values()), "$^\\dagger$"
        first = f"\\multirow{{2}}{{*}}{{C{case[1]} ({share[case]}\\,\\%)}} & \\multirow{{2}}{{*}}{{{r['n_par']}}}" if sl == "fault" else " &"
        if r.get("ok", True):
            lines.append(f"{first} & {sl} & {r['events']} & {r['t_sim']:.2f} & {r['ratio']:.2f} & "
                         f"{r['speedup_vs_central_fd']:.1f} & {sci(ea)}{mark} & {sci(en)} \\\\")
        else:   # truncated run (simulation failure): timing and accuracy not meaningful
            lines.append(f"{first} & {sl} & {r['events']}$^\\ast$ & -- & -- & -- & -- & -- \\\\")
open(f"{OUT}/tables/tab_ieee39.tex", "w").write("\n".join(lines) + "\n")

# ====================================================================== Level 3: regularization study (E13)
e13 = load(f"{R}/e13_ieee39_regularization.json")
if e13:
    def code(r):
        if r["cls"] == "loss of synchronism":
            return "L"
        if r["cls"] == "recovered":
            return "R"
        if r["cls"] == "prolonged limiting":
            return "P"
        return "C" if "more than" in r["msg"] else "F"
    cfgs = [(0.02, 5e-3), (0.02, 2.5e-3), (0.02, 1.25e-3), (0.01, 5e-3), (0.01, 2.5e-3), (0.05, 5e-3), (0.05, 2.5e-3)]
    names = [("initial", "initial"), ("joint (TR-SQP)", "final iterate"), ("initial, P +0.1%", "initial, $P^\\star$ +0.1\\%"),
             ("initial, P +0.3%", "initial, $P^\\star$ +0.3\\%"), ("initial, P +1%", "initial, $P^\\star$ +1\\%"),
             ("frequency-only", "frequency-only")]
    lines = []
    for key, lbl in names:
        cells = []
        for eta, h in cfgs:
            rr = [r for r in e13 if r["design"] == key and abs(r["eta"] - eta) < 1e-12 and abs(r["h"] - h) < 1e-12]
            cells.append(code(rr[0]) if rr else "--")
        lines.append(lbl + " & " + " & ".join(cells) + " \\\\")
    open(f"{OUT}/tables/tab_reg.tex", "w").write("\n".join(lines) + "\n")

# ====================================================================== EMT cross-check
e5 = load(f"{R}/e5_emt.json")
lines = []
for r in e5["rows"]:
    s = r["setting"]
    nm = s.split(" ")[0]
    MD = s[s.find("(") + 1:s.find(")")].replace("M=", "").replace("D=", "").split(",")
    lines.append(f"{nm} & {MD[0]} & {MD[1]} & {r['cct_phasor']:.3f} & {r['cct_emt']:.3f} & "
                 f"{100*(r['cct_emt']/r['cct_phasor']-1):+.1f} & {1e3*r['rmse_f_hz']:.1f} \\\\")
open(f"{OUT}/tables/tab_emt.tex", "w").write("\n".join(lines) + "\n")
# typographic minus signs and no signed zero in all table bodies
import re
for f in glob.glob(f"{OUT}/tables/*.tex"):
    txt = open(f).read()
    txt = re.sub(r"(?<=[&\s(\[])-(?=\d)", "$-$", txt)
    txt = re.sub(r"(?<=[&\s])\+0\.0(?=\s)", "0.0", txt)
    open(f, "w").write(txt)
print("figures and tables written to", OUT)
