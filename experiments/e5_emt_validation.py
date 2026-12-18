"""E5 - Independent averaged-EMT cross-check of the phasor (RMS) model.

The EMT-level model of the Level-1 system is written independently of the phasor engine:
* dq-frame RL dynamics of the converter filter (Xf) and of the line (Rl + jXl), terminal shunt capacitor,
* a virtual-admittance GFM whose reference current (e - v)/(jXf) is saturated to Imax and tracked by an
  inner current loop (tau_i = 2 ms) - i.e. current limiting acts through the control, not as an algebraic
  switch,
* stiff integration with scipy's Radau (variable step, no event logic).
We compare trajectories and critical clearing times (CCT) for several controller settings and check that
the ranking of settings (what an optimiser relies on) is preserved.
"""
import json, sys, time
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
import os; os.makedirs("figures", exist_ok=True)
from varsens.core.hybrid_dae import Simulator
from varsens.models.smib import SMIB

WB = 2 * np.pi * 50
BSH = 0.02     # small terminal shunt capacitor present only in the EMT model (pu)
TAU_I = 0.002  # inner current-loop time constant


RD = 4.0       # passive damping resistor in series with the filter capacitor (LCL-type damping)


def emt_rhs(t, z, P, fault_on):
    d, w, Qf, idr, idi, ilr, ili, vcr, vci = z
    E = P["V0"] - P["nq"] * (Qf - P["Qref"])
    er, ei = E * np.cos(d), E * np.sin(d)
    Xl, Rl = P["Xl"], P["Rl"]
    # terminal voltage: capacitor branch (vc + RD*i_c) in parallel with optional fault impedance
    if fault_on:
        zr, zx = P["Rf"], P["Xflt"]
        # v = vc + RD*(i - il - i_f), i_f = v / Zf  ->  solve the 2x2 complex relation
        Zf = complex(zr, zx)
        v = (complex(vcr, vci) + RD * complex(idr - ilr, idi - ili)) / (1 + RD / Zf)
        i_f = v / Zf
    else:
        v = complex(vcr, vci) + RD * complex(idr - ilr, idi - ili)
        i_f = 0j
    vr, vi = v.real, v.imag
    irr, iri = (ei - vi) / P["Xf"], -(er - vr) / P["Xf"]
    mag = np.hypot(irr, iri)
    k = min(1.0, P["Imax"] / max(mag, 1e-9))
    irr, iri = k * irr, k * iri
    Pe, Qe = vr * idr + vi * idi, vi * idr - vr * idi
    dd = WB * (w - 1.0)
    dw = (P["Pref"] - Pe - P["D"] * (w - 1.0)) / P["M"]
    dQ = (Qe - Qf) / P["tau_q"]
    didr = (irr - idr) / TAU_I
    didi = (iri - idi) / TAU_I
    dilr = WB / Xl * (vr - P["Vg"] - Rl * ilr + Xl * ili)
    dili = WB / Xl * (vi - Rl * ili - Xl * ilr)
    icr, ici = idr - ilr - i_f.real, idi - ili - i_f.imag
    dvcr = WB / BSH * (icr + BSH * vci)
    dvci = WB / BSH * (ici - BSH * vcr)
    return [dd, dw, dQ, didr, didi, dilr, dili, dvcr, dvci]


def emt_sim(P, x0, y0, T=3.0):
    d, w, Qf = x0
    vr, vi, ir, ii = y0
    il = (ir - 0.0, ii - 0.0)
    z0 = [d, w, Qf, ir, ii, ir + BSH * vi, ii - BSH * vr, vr, vi]
    # consistent EMT equilibrium (the shunt capacitor exists only in this model)
    from scipy.optimize import fsolve
    z0 = fsolve(lambda z: emt_rhs(0.0, z, P, False), z0, xtol=1e-12)
    # settle the extra EMT states (capacitor) before the event
    segs = [(0.0, P["t_f"], False), (P["t_f"], P["t_f"] + P["t_c"], True), (P["t_f"] + P["t_c"], T, False)]
    ts, zs = [], []
    z = np.array(z0)
    for a, b, f in segs:
        r = solve_ivp(emt_rhs, (a, b), z, args=(P, f), method="Radau", rtol=1e-7, atol=1e-9,
                      max_step=5e-4, dense_output=False)
        ts.append(r.t); zs.append(r.y.T); z = r.y[:, -1]
    return np.concatenate(ts), np.vstack(zs)


def unstable(w, d):
    return (np.max(np.abs(w[-200:] - 1.0)) > 0.01) or (np.max(np.abs(d)) > 3.5)


def cct_phasor(m, sim, p, lo=0.02, hi=0.6, tol=4e-3):
    def stab(tc):
        pp = p.copy(); pp[m.pidx("t_c")] = tc
        tr = sim.simulate(pp, m.fault_scenario(3.0), h=2e-3)
        return tr.ok and not unstable(tr.x[:, 1], tr.x[:, 0])
    if not stab(lo):
        return lo
    if stab(hi):
        return hi
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if stab(mid) else (lo, mid)
    return 0.5 * (lo + hi)


def cct_emt(m, sim, p, lo=0.02, hi=0.6, tol=4e-3):
    P = {k: p[i] for i, k in enumerate(m.pnames)}
    x0, y0, _, _ = sim.equilibrium(p)
    x0, y0 = np.asarray(x0), np.asarray(y0)

    def stab(tc):
        PP = dict(P); PP["t_c"] = tc
        t, z = emt_sim(PP, x0, y0)
        return not unstable(z[:, 1], z[:, 0])
    if not stab(lo):
        return lo
    if stab(hi):
        return hi
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if stab(mid) else (lo, mid)
    return 0.5 * (lo + hi)


if __name__ == "__main__":
    m = SMIB(Pref=0.85, Xl=0.4)
    sim = Simulator(m)
    settings = {"S1 droop-like (M=0.5,D=50)": dict(M=0.5, D=50.0),
                "S2 VSM (M=4,D=50)": dict(M=4.0, D=50.0),
                "S3 VSM high inertia (M=10,D=50)": dict(M=10.0, D=50.0),
                "S4 VSM low damping (M=4,D=20)": dict(M=4.0, D=20.0),
                "S5 VSM (M=4,D=100)": dict(M=4.0, D=100.0)}
    rows = []
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    for k, (name, kw) in enumerate(settings.items()):
        p = m.with_params(**kw, t_c=0.12)
        t0 = time.time(); c_ph = cct_phasor(m, sim, p); t_ph = time.time() - t0
        t0 = time.time(); c_emt = cct_emt(m, sim, p); t_emt = time.time() - t0
        # trajectory comparison at a stable clearing time
        tr = sim.simulate(p, m.fault_scenario(3.0), h=2e-3)
        x0, y0, _, _ = sim.equilibrium(p)
        P = {kk: p[i] for i, kk in enumerate(m.pnames)}
        te, ze = emt_sim(P, np.asarray(x0), np.asarray(y0))
        we = np.interp(tr.t, te, ze[:, 1]); de = np.interp(tr.t, te, ze[:, 0])
        rmse_f = float(np.sqrt(np.mean((50 * (tr.x[:, 1] - we)) ** 2)))
        rmse_d = float(np.sqrt(np.mean((tr.x[:, 0] - de) ** 2)))
        nad_ph, nad_emt = float(50 * tr.x[:, 1].max()), float(50 * ze[:, 1].max())
        rows.append(dict(setting=name, cct_phasor=c_ph, cct_emt=c_emt, rmse_f_hz=rmse_f, rmse_delta_rad=rmse_d,
                         fmax_phasor=nad_ph, fmax_emt=nad_emt, t_cct_phasor=t_ph, t_cct_emt=t_emt))
        print(rows[-1], flush=True)
        if k < 3:
            ax[k].plot(tr.t, 50 * tr.x[:, 1], label="phasor (hybrid DAE)")
            ax[k].plot(te, 50 * ze[:, 1], "--", label="averaged EMT")
            ax[k].set_title(name, fontsize=9); ax[k].set_xlabel("time (s)")
    ax[0].set_ylabel("f (Hz)"); ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig("figures/fig_e5_emt_vs_phasor.png", dpi=150)
    from scipy.stats import spearmanr
    rho = spearmanr([r["cct_phasor"] for r in rows], [r["cct_emt"] for r in rows]).correlation
    json.dump(dict(rows=rows, spearman_cct=float(rho)), open("results/e5_emt.json", "w"), indent=1)
    print("Spearman rank correlation of CCT:", rho)
