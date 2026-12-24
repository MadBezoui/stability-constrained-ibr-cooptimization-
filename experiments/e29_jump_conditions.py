"""E29 - Microgrid: error of the trajectory sensitivities against the step size for three ways of treating events.

* proposed: discretize, then differentiate, with event instants as moving mesh points (Simulator, event_aware=True)
* jump conditions: the variational equations are integrated with the same trapezoidal steps and mesh, and the
  saltation condition of the continuous model is applied at every event,
      dtau/dp = -(s_w S(tau-) + s_p) / (s_w dw/dt(tau-)),   S_x(tau+) = S_x(tau-) + (f- - f+) dtau/dp
* no event terms: Simulator, event_aware=False

Reference: central finite differences of the computed trajectory with the same step size.  Errors are relative l2
norms over the grid points farther than 3 steps from every event, for each scaled decision.
"""
import json, sys, time
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, ".")
from varsens.cases import microgrid_problem, MG_DEC, MG_LB, MG_UB
from varsens.core.hybrid_dae import _mismatch, _set_bit


def simulate_jump(sim, p, scenario, h, sens_idx, max_cascade=6):
    """Trapezoidal simulation with the continuous-time jump conditions at events (fixed-time sensitivities)."""
    m = sim.m
    p = jnp.asarray(p, float)
    Psel = sim._psel(sens_idx)
    k = len(sens_idx)
    mode = tuple(scenario.mode0 if scenario.mode0 is not None else m.mode0)
    x, y, Sx, Sy = sim.equilibrium(p, mode, sens_idx)
    evs = sorted(((float(ev.tau(p)), np.asarray(jax.grad(ev.tau)(p)) @ np.asarray(Psel), ev) for ev in scenario.events),
                 key=lambda e: e[0])
    N = int(round(scenario.T / h))
    tg = np.arange(N + 1) * h
    X = np.zeros((N + 1, m.nx)); Y = np.zeros((N + 1, m.ny))
    SX = np.zeros((N + 1, m.nx, k)); SY = np.zeros((N + 1, m.ny, k))
    X[0], Y[0], SX[0], SY[0] = map(np.asarray, (x, y, Sx, Sy))
    log = []

    def field(fn, x, y):
        """dx/dt and dy/dt of the current mode at (x, y)."""
        fx = np.asarray(fn["f"](x, y, p))
        _, _, gx, gy = fn["jac"](x, y, p)
        return fx, -np.linalg.solve(np.asarray(gy), np.asarray(gx) @ fx)

    def jump(x, y, Sx, mode, new_mode, dtau, t, name):
        fm = np.asarray(sim._fns(mode)["f"](x, y, p))
        mode = new_mode
        log.append(dict(t=t, name=name, dtau=np.array(dtau)))
        for _ in range(max_cascade):
            fn = sim._fns(mode)
            y1, err, _ = fn["reinit_sens"](x, y, p, Sx, Psel)
            if not float(err) <= 1e-7:
                raise RuntimeError("re-initialisation failed")
            bad = _mismatch(m.surfaces, np.asarray(fn["svals"](x, y1, p)), mode, sim.surf_tol)
            y = y1
            if not bad:
                break
            sf = m.surfaces[bad[0]]
            mode = _set_bit(mode, sf.bit, 1 - mode[sf.bit])
            log.append(dict(t=t, name=sf.name, dtau=np.array(dtau)))
        fn = sim._fns(mode)
        fp = np.asarray(fn["f"](x, y, p))
        Sx = np.asarray(Sx) + np.outer(fm - fp, dtau)
        y, _, Sy = fn["reinit_sens"](x, y, p, Sx, Psel)
        return y, Sx, Sy, mode

    t, ig, ie = 0.0, 1, 0
    while ig <= N:
        timed = ie < len(evs) and evs[ie][0] <= tg[ig] + 1e-12
        t_tgt = evs[ie][0] if timed else tg[ig]
        hs = t_tgt - t
        fn = sim._fns(mode)
        if hs > 1e-11:
            x1, y1, it, err, G, Wh = fn["step_sens"](x, y, p, hs, Sx, Sy, Psel)
            bad = _mismatch(m.surfaces, np.asarray(fn["svals"](x1, y1, p)), mode, sim.surf_tol)
            if bad:
                i, hstar = sim._locate(fn, x, y, p, hs, bad)
                x, y, it, err, G, Wh = fn["step_sens"](x, y, p, hstar, Sx, Sy, Psel)
                G = np.asarray(G)
                fx, fy = field(fn, x, y)
                sx, sy, sp = (np.asarray(a) for a in fn["sgrads"][i](x, y, p))
                dtau = -(sx @ G[: m.nx] + sy @ G[m.nx:] + sp @ np.asarray(Psel)) / (sx @ fx + sy @ fy)
                t += hstar
                b = m.surfaces[i].bit
                y, Sx, Sy, mode = jump(x, y, G[: m.nx], mode, _set_bit(mode, b, 1 - mode[b]), dtau, t, m.surfaces[i].name)
                continue
            x, y, G = x1, y1, np.asarray(G)
            Sx, Sy = G[: m.nx], G[m.nx:]
        t = t_tgt
        if timed:
            ev = evs[ie][2]
            y, Sx, Sy, mode = jump(x, y, Sx, mode, tuple(ev.update(mode)), evs[ie][1], t, ev.name)
            ie += 1
            continue
        X[ig], Y[ig], SX[ig], SY[ig] = map(np.asarray, (x, y, Sx, Sy))
        ig += 1
    return tg, X, Y, SX, SY, log


def main():
    prob = microgrid_problem()
    sim, m, idx = prob.sim, prob.m, prob.idx
    span = np.array(MG_UB) - np.array(MG_LB)
    gc = json.load(open("results/e2_gradcheck.json"))
    pts = {"u2": np.array(gc["rows"][1]["u"]), "u3": np.array(gc["rows"][2]["u"])}
    sname = "unintentional_islanding"
    out = []
    for name, u in pts.items():
        p = prob.p_of(u)
        for h in (8e-3, 4e-3, 2e-3, 1e-3, 5e-4):
            t0 = time.time()
            sc = prob.sc[sname]
            tr = sim.simulate(p, sc, h=h, sens_idx=idx)
            nv = sim.simulate(p, sc, h=h, sens_idx=idx, event_aware=False)
            tg, X, Y, JX, JY, log = simulate_jump(sim, p, sc, h, idx)
            same = float(np.abs(X - tr.x).max())
            FD = np.zeros((len(tr.t), m.nx + m.ny, len(idx)))
            for j, i in enumerate(idx):
                e = 1e-6 * max(abs(p[i]), 1.0)
                a = p.copy(); a[i] += e
                b = p.copy(); b[i] -= e
                A, B = sim.simulate(a, sc, h=h), sim.simulate(b, sc, h=h)
                FD[:, :, j] = (np.c_[A.x, A.y] - np.c_[B.x, B.y]) / (2 * e)
            keep = np.ones(len(tr.t), bool)
            for ev in tr.events:
                keep &= np.abs(tr.t - ev["t"]) > 3 * h + 1e-12
            S = dict(proposed=np.concatenate([tr.Sx, tr.Sy], 1), jump=np.concatenate([JX, JY], 1),
                     none=np.concatenate([nv.Sx, nv.Sy], 1))
            row = dict(point=name, h=h, events=[(float(e["t"]), e["name"]) for e in tr.events], same_trajectory=same)
            ref = FD[keep] * span
            for key, s in S.items():
                d = s[keep] * span - ref
                row[key] = float(np.linalg.norm(d) / np.linalg.norm(ref))
                row[key + "_by_decision"] = {n: float(np.linalg.norm(d[..., j]) / (np.linalg.norm(ref[..., j]) + 1e-300))
                                             for j, n in enumerate(MG_DEC)}
            # sensitivities of the FFR instant
            row["dtau"] = {k: [float(v) for v in e["dtau"]] for k, e in
                           (("proposed", tr.events[-1]), ("jump", log[-1]))}
            out.append(row)
            print(name, h, f"proposed {row['proposed']:.1e} jump {row['jump']:.1e} none {row['none']:.1e}",
                  f"same {same:.0e}", row["events"], f"{time.time()-t0:.0f}s", flush=True)
            json.dump(out, open("results/e29_jump_conditions.json", "w"), indent=1)


if __name__ == "__main__":
    main()
