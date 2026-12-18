"""E17 - Dependence on the event-location and event-detection tolerances.

Configurations: Brent tolerance on the step length xtol = 1e-13 (default), 1e-10, 1e-8, 1e-6 s with the
default detection threshold 1e-10, and detection thresholds 1e-8, 1e-6 with the default xtol.
Level 1: release instant, its sensitivities and the trajectory sensitivities against the default
         configuration, and the central-FD check of each configuration.
Level 2: objective, constraints and gradients at u0, the local and the multi-start optimum against the default
         configuration, event counts, and the central-FD gradient check of each configuration.
Level 3 (C3, bus-16 fault, h = 5 ms): classification of the initial and joint designs (as in E13).
Usage: python experiments/e17_event_tolerances.py [L1|L2|L3]   (default: all)
"""
import json, sys, time
import numpy as np

sys.path.insert(0, ".")

CONFIGS = [("default", 1e-13, 1e-10), ("xtol 1e-10", 1e-10, 1e-10), ("xtol 1e-8", 1e-8, 1e-10),
           ("xtol 1e-6", 1e-6, 1e-10), ("detect 1e-8", 1e-13, 1e-8), ("detect 1e-6", 1e-13, 1e-6)]
parts = sys.argv[1:] or ["L1", "L2", "L3"]
out = {}
try:
    out = json.load(open("results/e17_event_tolerances.json"))
except Exception:
    pass


def set_tol(sim, xtol, stol):
    sim.ev_xtol, sim.surf_tol = xtol, stol


# ---------------------------------------------------------------------------------------------- Level 1
if "L1" in parts:
    from varsens.core.hybrid_dae import Simulator
    from varsens.models.smib import SMIB
    m = SMIB(); sim = Simulator(m); p = m.p0.copy(); sc = m.fault_scenario(3.0); h = 2e-3
    names = ["Pref", "M", "D", "nq", "Xl", "Imax", "t_c"]
    idx = [m.pidx(k) for k in names]
    ref = None
    rows = []
    for lbl, xtol, stol in CONFIGS:
        set_tol(sim, xtol, stol)
        tr = sim.simulate(p, sc, h=h, sens_idx=idx)
        S = np.concatenate([tr.Sx, tr.Sy], 1)
        rel = [e for e in tr.events if e["name"] == "gfm_limit_off"][0]
        dtau = np.asarray(rel["dtau"], float)
        mask = np.ones(len(tr.t), bool)
        for e in tr.events:
            mask &= np.abs(tr.t - e["t"]) > 3 * h
        fd_err = []
        for j, i in enumerate(idx):
            eps = 1e-6 * max(abs(p[i]), 1)
            pp = p.copy(); pp[i] += eps; pm = p.copy(); pm[i] -= eps
            a = sim.simulate(pp, sc, h=h); b = sim.simulate(pm, sc, h=h)
            FD = np.concatenate([a.x - b.x, a.y - b.y], 1) / (2 * eps)
            VE = S[:, :, j]
            fd_err.append(float(np.linalg.norm((VE - FD)[mask]) / (np.linalg.norm(FD[mask]) + 1e-14)))
        if ref is None:
            ref = dict(S=S, t_rel=float(rel["t"]), dtau=dtau)
        dS = max(float(np.linalg.norm(S[:, :, j] - ref["S"][:, :, j]) / np.linalg.norm(ref["S"][:, :, j]))
                 for j in range(len(idx)))
        row = dict(config=lbl, xtol=xtol, detect=stol, n_events=len(tr.events), t_rel=float(rel["t"]),
                   dt_rel=float(rel["t"]) - ref["t_rel"],
                   ddtau_rel=float(np.max(np.abs(dtau - ref["dtau"]) / np.maximum(np.abs(ref["dtau"]), 1e-12))),
                   dS_rel=dS, fd_err_max=max(fd_err), fd_err=dict(zip(names, fd_err)))
        rows.append(row)
        print(f"L1 {lbl:12s} ev={row['n_events']} t_rel={row['t_rel']:.9f} dt={row['dt_rel']:+.1e} "
              f"d(dtau)={row['ddtau_rel']:.1e} dS={dS:.1e} FDerr={max(fd_err):.1e}", flush=True)
    out["L1"] = rows
    json.dump(out, open("results/e17_event_tolerances.json", "w"), indent=1, default=float)

# ---------------------------------------------------------------------------------------------- Level 2
if "L2" in parts:
    from varsens.cases import microgrid_problem, MG_U0
    prob = microgrid_problem(); sim = prob.sim
    _orig = sim.simulate
    last = []

    def rec_sim(*a, **k):
        tr = _orig(*a, **k)
        last.append(len(tr.events))
        return tr
    sim.simulate = rec_sim
    lb, ub = prob.lb, prob.ub
    scl = ub - lb

    def F(z, grad=None):
        last.clear()
        J, gJ, c, gc, _ = prob.evaluate(lb + scl * z, grad)
        v = np.r_[J, c]
        g = None if gJ is None else np.vstack([gJ, gc]) * scl
        return v, g, list(last)

    pts = {"u0": np.array(MG_U0),
           "local optimum": np.array(json.load(open("results/e2_slsqp.json"))["u"]),
           "multi-start optimum": np.array(json.load(open("results/e2_multistart.json"))["u"])}
    rows = []
    for name, u in pts.items():
        z = (u - lb) / scl
        ref = None
        for lbl, xtol, stol in CONFIGS:
            set_tol(sim, xtol, stol)
            v, G, nev = F(z, "ve")
            FD = np.zeros_like(G)
            eps = 1e-6
            for i in range(len(z)):
                zp = z.copy(); zp[i] += eps; zm = z.copy(); zm[i] -= eps
                FD[:, i] = (F(zp)[0] - F(zm)[0]) / (2 * eps)
            nrm = np.max(np.abs(G), axis=1, keepdims=True) + 1e-12
            fd_err = float(np.max(np.abs(FD - G) / nrm))
            if ref is None:
                ref = (v, G)
            row = dict(point=name, config=lbl, xtol=xtol, detect=stol, events=nev, v=v.tolist(),
                       dv_max=float(np.max(np.abs(v - ref[0]))),
                       dG_rel=float(np.max(np.abs(G - ref[1]) / (np.max(np.abs(ref[1]), axis=1, keepdims=True) + 1e-12))),
                       fd_err=fd_err, active=[int(k) for k in np.where(v[1:] > -1e-4)[0]])
            rows.append(row)
            print(f"L2 {name:20s} {lbl:12s} ev={nev} maxc={v[1:].max():+.2e} dv={row['dv_max']:.1e} "
                  f"dG={row['dG_rel']:.1e} FDerr={fd_err:.1e} active={row['active']}", flush=True)
            out["L2"] = rows
            json.dump(out, open("results/e17_event_tolerances.json", "w"), indent=1, default=float)

# ---------------------------------------------------------------------------------------------- Level 3
if "L3" in parts:
    from varsens.cases import ieee39_problem
    prob = ieee39_problem("C3_65pct"); m = prob.m; sim = prob.sim
    sc = prob.sc["bus16_fault_line_trip"]
    designs = {"initial": prob.p_base[prob.idx].copy(),
               "joint (TR-SQP)": np.array(json.load(open("results/e10_ieee39_fault_opt.json"))["u"])}
    ns, ng = m.ns, m.ng
    itf, itc = m.pidx("t_f"), m.pidx("t_c")
    load_buses = np.array(sorted({m.idx[l["bus"]] for l in m.net["loads"]}))
    rows = []
    for lbl, xtol, stol in CONFIGS:
        set_tol(sim, xtol, stol)
        for name, u in designs.items():
            p = prob.p_of(u)
            t0 = time.time()
            tr = sim.simulate(p, sc, h=5e-3)
            X = np.asarray(tr.x)
            Pr, M, D, nq = m.gfm_params(p)
            wts = np.r_[np.asarray(m.M_sg, float), np.asarray(M, float)]
            ang = np.c_[X[:, 0:4 * ns:4], X[:, 4 * ns:4 * ns + 3 * ng:3]]
            coi = ang @ wts / wts.sum()
            dev = float(np.max(np.abs(ang - coi[:, None])))
            t_clear = float(p[itf] + p[itc]); t = np.asarray(tr.t)
            lim = np.array([[md[3 + k] for k in range(ng)] for md in tr.modes])
            act = np.where(lim.any(1))[0]
            t_lim_last = float(t[act[-1]]) if len(act) else 0.0
            V = np.asarray(m.bus_vmag(tr.y))
            after = t >= t_clear + 0.5
            vmin_after = float(V[after][:, load_buses].min()) if after.any() else np.nan
            if dev > np.pi:
                cls = "loss of synchronism"
            elif not tr.ok:
                cls = "numerical failure"
            elif t_lim_last <= t_clear + 0.5 and vmin_after >= 0.9:
                cls = "recovered"
            else:
                cls = "prolonged limiting"
            row = dict(config=lbl, xtol=xtol, detect=stol, design=name, cls=cls, n_events=len(tr.events),
                       t_lim_last_after_clear=t_lim_last - t_clear, vmin_after=vmin_after, dev=dev, ok=bool(tr.ok),
                       msg=getattr(tr, "msg", ""), wall=time.time() - t0)
            rows.append(row)
            print(f"L3 {lbl:12s} {name:16s} {cls:20s} ev={len(tr.events)} tlim={t_lim_last - t_clear:.3f} "
                  f"vmin_after={vmin_after:.3f} dev={dev:.2f} {row['msg']}", flush=True)
            out["L3"] = rows
            json.dump(out, open("results/e17_event_tolerances.json", "w"), indent=1, default=float)
print("E17 done", parts)
