"""E13 - Level 3 (C3): dependence of the post-fault behavior on the limiter regularization and the step size.

For hysteresis eta = 1, 2, 5 % and h = 5, 2.5 ms (and 1.25 ms for eta = 2 %), the bus-16 fault is simulated for the initial design,
the frequency-only design, the jointly optimized design (E10) and the initial design with the four GFM
set-points raised by s = 0.1 ... 1 % of their ranges. Each run is classified as
  recovered            all GFM limits released within 0.5 s of clearing and load voltages >= 0.9 pu after it,
  prolonged limiting   completed, but limits active or voltages below 0.9 pu later than 0.5 s after clearing,
  loss of synchronism  some machine or GFM angle deviates from the COI angle by more than pi,
  numerical failure    the simulation stops (Newton, re-initialization or event cap) with all angles within pi.
"""
import json, sys, time
import numpy as np

sys.path.insert(0, ".")
from varsens.cases import ieee39_problem

designs = {}
out = []
CONFIGS = {0.02: (5e-3, 2.5e-3, 1.25e-3), 0.01: (5e-3, 2.5e-3), 0.05: (5e-3, 2.5e-3)}
for eta, hs in CONFIGS.items():
    prob = ieee39_problem("C3_65pct", hyst=eta)
    m = prob.m
    sc = prob.sc["bus16_fault_line_trip"]
    lb, ub = prob.lb, prob.ub
    if not designs:
        u0 = prob.p_base[prob.idx].copy()
        designs["initial"] = u0
        designs["frequency-only"] = np.array(json.load(open("results/e3_opt_C3_65pct_slsqp.json"))["u"])
        designs["joint (TR-SQP)"] = np.array(json.load(open("results/e10_ieee39_fault_opt.json"))["u"])
        iP = [k for k, n in enumerate(prob.dec) if n.startswith("P_")]
        for s in (1e-3, 2e-3, 3e-3, 5e-3, 1e-2):
            u = u0.copy(); u[iP] += s * (ub - lb)[iP]
            designs[f"initial, P +{100*s:g}%"] = u
    ns, ng, nl = m.ns, m.ng, m.nl
    itf, itc = m.pidx("t_f"), m.pidx("t_c")
    for h in hs:
        for name, u in designs.items():
            p = prob.p_of(u)
            t0 = time.time()
            tr = prob.sim.simulate(p, sc, h=h)
            wall = time.time() - t0
            X = np.asarray(tr.x)
            Pr, M, D, nq = m.gfm_params(p)
            wts = np.r_[np.asarray(m.M_sg, float), np.asarray(M, float)]
            ang = np.c_[X[:, 0:4 * ns:4], X[:, 4 * ns:4 * ns + 3 * ng:3]]
            coi = ang @ wts / wts.sum()
            dev = float(np.max(np.abs(ang - coi[:, None]))) if len(X) else np.nan
            t_clear = float(p[itf] + p[itc])
            t = np.asarray(tr.t)
            lim = np.array([[md[3 + k] for k in range(ng)] for md in tr.modes]) if ng else np.zeros((len(t), 0))
            act = np.where(lim.any(1))[0]
            t_lim_last = float(t[act[-1]]) if len(act) else 0.0
            V = np.asarray(m.bus_vmag(tr.y))
            load_buses = np.array(sorted({m.idx[l["bus"]] for l in m.net["loads"]}))
            after = t >= t_clear + 0.5
            vmin_after = float(V[after][:, load_buses].min()) if after.any() else np.nan
            vmin_post = float(V[t > t_clear + 1e-9][:, load_buses].min()) if (t > t_clear).any() else np.nan
            n_hold = sum(1 for e in tr.events if e.get("kind") == "hold")
            n_rel = sum(1 for e in tr.events if e["name"] == "limits_released")
            if dev > np.pi:
                cls = "loss of synchronism"
            elif not tr.ok:
                cls = "numerical failure"
            elif t_lim_last <= t_clear + 0.5 and vmin_after >= 0.9:
                cls = "recovered"
            else:
                cls = "prolonged limiting"
            f = 60 * np.asarray(m.coi_omega(tr.x, tr.y, p))
            settle = float(np.max(np.abs(f[t >= 7.5] - 60))) if tr.ok else np.nan
            row = dict(eta=eta, h=h, design=name, cls=cls, ok=bool(tr.ok), msg=getattr(tr, "msg", ""),
                       t_end=float(t[-1]), n_events=len(tr.events), n_hold=n_hold, n_release=n_rel, max_angle_dev=dev,
                       t_lim_last_after_clear=t_lim_last - t_clear, vmin_after=vmin_after, vmin_post=vmin_post,
                       settle=settle, wall=wall)
            out.append(row)
            print(f"eta={eta} h={h} {name:22s} {cls:20s} ev={len(tr.events):3d} hold={n_hold:3d} rel={n_rel} dev={dev:6.2f} "
                  f"tlim={t_lim_last - t_clear:5.2f} vmin_after={vmin_after:.3f} settle={settle:.4f} "
                  f"t_end={t[-1]:.2f} {getattr(tr, 'msg', '')} ({wall:.1f}s)", flush=True)
            json.dump(out, open("results/e13_ieee39_regularization.json", "w"), indent=1, default=float)
print("E13 done")
