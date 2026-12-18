"""Level-3 benchmark: PNNL enhanced IEEE 39-bus system with inverter-based resources.

Network, loads, dispatch and machine data are read from the PNNL PSS/E RAW and PSLF DYD files
(validated: our power flow reproduces the published solution to 5e-6 pu).  Selected synchronous
generators are replaced by inverter-based plants of the same rating and dispatch:

* synchronous machines : classical model (E' behind X'd, inertia H from GENROU) + first-order
                         governor (R, T1 from TGOV1/HYGOV);
* GFM plants           : VSM / droop (M, D, Q-droop) with current saturation (hybrid mode);
* GFL plants           : PLL + current control with reactive-current priority limiting and
                         K_qv voltage support (WECC REEC_A style, K_qv = 2 from the PNNL DYD).

The network frame rotates at ω_s (algebraic variable) fixed by a reference unit's angle.
Modes are passed as traced integer arrays so all event combinations share one compilation.
Mode vector: [fault, line_out, gen_trip, lim_gfm_1..ng, lim_gfl_1..nl].
"""
import jax.numpy as jnp
import numpy as np

from ..core.hybrid_dae import HybridModel, Surface, TimeEvent, Scenario, _set_bit
from .gfm import WB

HYST = 0.02
from .psse_raw import read_raw, read_dyd, power_flow, ybus


class IEEE39IBR(HybridModel):
    traced_modes = True
    wb = 2 * np.pi * 60.0   # 60 Hz system (PSS/E BASFRQ)

    def __init__(self, raw, dyd, gfm_buses=(), gfl_buses=(), ref_bus=39,
                 fault_bus=16, line_out=(16, 17), trip_bus=32,
                 gfm=dict(M=4.0, D=40.0, nq=0.05, Xf=0.15, Imax=1.2, tau_q=0.05),
                 gfl=dict(Kp=0.4, Ki=20.0, tau_c=0.01, tau_v=0.02, kqv=2.0, Iqm=0.6, Imax=1.1),
                 Zf=(0.0, 0.005), H_scale=1.0, k_agc=0.01, hyst=HYST):
        self.k_agc = k_agc
        self.hyst = hyst          # relative hysteresis of the current-limit release
        net = read_raw(raw)
        gdyn, gov = read_dyd(dyd)
        V, Sg, idx, _ = power_flow(net)
        self.net, self.idx, self.Vpf, self.Sg = net, idx, V, Sg
        n = len(idx)
        self.nb = n
        gens = [g for g in net["gens"] if g["stat"]]
        self.sync = [g for g in gens if g["bus"] not in gfm_buses and g["bus"] not in gfl_buses]
        self.gfm = [g for g in gens if g["bus"] in gfm_buses]
        self.gfl = [g for g in gens if g["bus"] in gfl_buses]
        ns, ng, nl = len(self.sync), len(self.gfm), len(self.gfl)
        self.ns, self.ng, self.nl = ns, ng, nl
        sb = net["sbase"]

        # ----- base network with constant-impedance loads
        Y0, _ = ybus(net)
        Yl = np.zeros(n, complex)
        for ld in net["loads"]:
            k = idx[ld["bus"]]
            Yl[k] += (ld["P"] - 1j * ld["Q"]) / abs(V[k]) ** 2
        self.Yload = Yl
        # synchronous machines: Norton admittance 1/(jX'd) on system base
        Ysg = np.zeros(n, complex)
        self.sg_bus = np.array([idx[g["bus"]] for g in self.sync], int)
        Xd = np.array([gdyn[g["bus"]]["Lpd"] * sb / g["mbase"] for g in self.sync])
        H = np.array([gdyn[g["bus"]]["H"] * g["mbase"] / sb for g in self.sync]) * H_scale
        Rg = np.array([gov[g["bus"]]["R"] * sb / g["mbase"] for g in self.sync])
        Tg = np.array([max(gov[g["bus"]]["T1"], 0.1) for g in self.sync])
        # lead-lag (1 + s T2)/(1 + s T3) of TGOV1 / linearised HYGOV
        T3 = np.array([gov[g["bus"]]["T3"] if gov[g["bus"]]["T3"] > 1e-3 else 1.0 for g in self.sync])
        T2 = np.array([gov[g["bus"]]["T2"] if gov[g["bus"]]["T3"] > 1e-3 else 1.0 for g in self.sync])
        for k, xd in zip(self.sg_bus, Xd):
            Ysg[k] += 1.0 / (1j * xd)
        self.Ysg = Ysg
        # line-outage delta (for a fault cleared by tripping a line)
        dY = np.zeros((n, n), complex)
        if line_out is not None:
            for br in net["branches"]:
                if {br["i"], br["j"]} == set(line_out):
                    i, j = idx[br["i"]], idx[br["j"]]
                    y = 1.0 / complex(br["R"], br["X"])
                    dY[i, i] -= y + 1j * br["B"] / 2; dY[j, j] -= y + 1j * br["B"] / 2
                    dY[i, j] += y; dY[j, i] += y
        self.dY_line = dY
        self.f_bus = idx[fault_bus]
        self.trip_sg = [k for k, g in enumerate(self.sync) if g["bus"] == trip_bus]
        self.trip_gfm = [k for k, g in enumerate(self.gfm) if g["bus"] == trip_bus]
        self.trip_gfl = [k for k, g in enumerate(self.gfl) if g["bus"] == trip_bus]
        self.Zf = Zf

        # ----- initial device quantities from the power flow
        Vg = lambda g: V[idx[g["bus"]]]
        Sgen = lambda g: Sg[idx[g["bus"]]]
        Ep, d0, Pm0 = [], [], []
        for g, xd in zip(self.sync, Xd):
            v, s = Vg(g), Sgen(g)
            i = np.conj(s / v)
            e = v + 1j * xd * i
            Ep.append(abs(e)); d0.append(np.angle(e)); Pm0.append(s.real)
        self.sg = dict(E=np.array(Ep), d0=np.array(d0), Pm0=np.array(Pm0), Xd=Xd, H=H, R=Rg, Tg=Tg, T2=T2, T3=T3)
        gp = []
        for g in self.gfm:
            v, s = Vg(g), Sgen(g)
            base = g["mbase"] / sb
            Xf = gfm["Xf"] / base
            i = np.conj(s / v)
            e = v + 1j * Xf * i
            gp.append(dict(P=s.real, Q=s.imag, E=abs(e), d=np.angle(e), base=base, Xf=Xf))
        self.gfm0 = gp
        lp = []
        for g in self.gfl:
            v, s = Vg(g), Sgen(g)
            i = np.conj(s / v)
            th = np.angle(v)
            idq = i * np.exp(-1j * th)
            lp.append(dict(P=s.real, V=abs(v), th=th, id=idq.real, iq=idq.imag, base=g["mbase"] / sb))
        self.gfl0 = lp
        self.gfm_par, self.gfl_par = gfm, gfl

        # ----- parameter vector: decisions first
        names, vals = [], []
        for k, g in enumerate(self.gfm):
            b = g["bus"]; q = gp[k]
            names += [f"P_{b}", f"M_{b}", f"D_{b}", f"nq_{b}"]
            vals += [q["P"], gfm["M"] * q["base"], gfm["D"] * q["base"], gfm["nq"] / q["base"]]
        names += ["kL", "t_c", "t_f"]
        vals += [1.0, 0.1, 0.5]
        self.pnames, self.p0 = names, np.array(vals, float)
        self.n_dec = 4 * ng

        # reference unit
        self.ref = None
        for k, g in enumerate(self.sync):
            if g["bus"] == ref_bus:
                self.ref = ("sg", k)
        if self.ref is None:
            for k, g in enumerate(self.gfm):
                if g["bus"] == ref_bus:
                    self.ref = ("gfm", k)
        if self.ref is None:
            self.ref = ("sg", 0) if ns else ("gfm", 0)

        # state layout
        self.nx = 4 * ns + 3 * ng + 5 * nl + 1   # + slow secondary (AGC) state of the reference unit
        self.ny = 2 * n + 2 * ng
        self.xnames = ([f"{v}_{g['bus']}" for g in self.sync for v in ("d", "w", "Pv", "z")]
                       + [f"{v}_{g['bus']}" for g in self.gfm for v in ("d", "w", "Qf")]
                       + [f"{v}_{g['bus']}" for g in self.gfl for v in ("th", "xi", "id", "iq", "Vf")]
                       + ["agc"])
        self.ynames = [f"vr{k}" for k in range(n)] + [f"vi{k}" for k in range(n)] + \
                      [f"ig{c}_{g['bus']}" for g in self.gfm for c in ("r", "i")]
        self.mode0 = tuple([0, 0, 0] + [0] * ng + [0] * nl)
        # converter limiter bits, released together if re-initialisation fails in the current mode
        self.release_bits = tuple(range(3, 3 + ng + nl))
        self.surfaces = ([Surface(f"gfm{k}_limit", 3 + k, self._mk_sg(k)) for k in range(ng)]
                         + [Surface(f"gfl{k}_limit", 3 + ng + k, self._mk_sl(k)) for k in range(nl)])
        # constant matrices
        Ybase = Y0 + np.diag(Yl + Ysg)
        self.G0, self.B0 = jnp.asarray(Ybase.real), jnp.asarray(Ybase.imag)
        self.dGl, self.dBl = jnp.asarray(dY.real), jnp.asarray(dY.imag)
        self.Gload, self.Bload = jnp.asarray(Yl.real), jnp.asarray(Yl.imag)
        self.gfm_bus = np.array([idx[g["bus"]] for g in self.gfm], int)
        self.gfl_bus = np.array([idx[g["bus"]] for g in self.gfl], int)
        # weights for the frequency centre of inertia (sync H + GFM M/2)
        self.M_sg = 2 * H

    # ------------------------------------------------------------------ helpers
    def P(self, p):
        return {k: p[i] for i, k in enumerate(self.pnames)}

    def split_x(self, x):
        ns, ng, nl = self.ns, self.ng, self.nl
        xs = x[:4 * ns].reshape(ns, 4) if ns else jnp.zeros((0, 4))
        xg = x[4 * ns:4 * ns + 3 * ng].reshape(ng, 3) if ng else jnp.zeros((0, 3))
        xl = x[4 * ns + 3 * ng:4 * ns + 3 * ng + 5 * nl].reshape(nl, 5) if nl else jnp.zeros((0, 5))
        return xs, xg, xl

    def gfm_params(self, p):
        if not self.ng:
            return [jnp.zeros(0)] * 4
        q = p[:4 * self.ng].reshape(self.ng, 4)
        return q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    def _emf(self, xg, p):
        Pr, M, D, nq = self.gfm_params(p)
        Q0 = jnp.array([q["Q"] for q in self.gfm0])
        E0 = jnp.array([q["E"] for q in self.gfm0])
        E = E0 - nq * (xg[:, 2] - Q0)
        return E * jnp.cos(xg[:, 0]), E * jnp.sin(xg[:, 0])

    def _gfl_refs(self, xl):
        gp = self.gfl_par
        base = jnp.array([q["base"] for q in self.gfl0])
        P0 = jnp.array([q["P"] for q in self.gfl0])
        iq0 = jnp.array([q["iq"] for q in self.gfl0])
        Vr = jnp.array([q["V"] for q in self.gfl0])
        Vf = xl[:, 4]
        idr = P0 / jnp.sqrt(Vf ** 2 + 1e-4)
        iqr = iq0 - gp["Iqm"] * base * jnp.tanh(gp["kqv"] * (Vr - Vf) / gp["Iqm"])
        Imax = gp["Imax"] * base
        idcap = jnp.sqrt(Imax ** 2 - jnp.minimum(iqr ** 2, 0.99 * Imax ** 2))
        return idr, iqr, idcap

    def _mk_sg(self, k):
        def s(x, y, p, mv):
            xs, xg, xl = self.split_x(x)
            er, ei = self._emf(xg, p)
            b = self.gfm_bus[k]
            n = self.nb
            vr, vi = y[b], y[n + b]
            Xf = self.gfm0[k]["Xf"]
            irr = (ei[k] - vi) / Xf; iri = -(er[k] - vr) / Xf
            Imax = self.gfm_par["Imax"] * self.gfm0[k]["base"]
            # hysteresis (default 2 %) on release avoids Zeno sliding along the limit surface
            thr = jnp.where(mv[3 + k] == 1, (1.0 - self.hyst) * Imax, Imax)
            return irr ** 2 + iri ** 2 - thr ** 2
        return s

    def _mk_sl(self, k):
        def s(x, y, p, mv):
            xs, xg, xl = self.split_x(x)
            idr, iqr, idcap = self._gfl_refs(xl)
            thr = jnp.where(mv[3 + self.ng + k] == 1, (1.0 - self.hyst) * idcap[k], idcap[k])
            return idr[k] - thr
        return s

    def coi_omega(self, X, Y, p):
        """Centre-of-inertia frequency (pu) from sync machines and GFM virtual inertia."""
        ns, ng = self.ns, self.ng
        w, wt = [], []
        if ns:
            ws = X[:, 1:4 * ns:4]
            w.append(ws); wt.append(jnp.asarray(self.M_sg))
        if ng:
            wg = X[:, 4 * ns + 1:4 * ns + 3 * ng:3]
            Pr, M, D, nq = self.gfm_params(p)
            w.append(wg); wt.append(M)
        W = jnp.concatenate(w, axis=1); Wt = jnp.concatenate(wt)
        return W @ Wt / jnp.sum(Wt)

    def bus_vmag(self, Y):
        n = self.nb
        return jnp.sqrt(Y[:, :n] ** 2 + Y[:, n:2 * n] ** 2)

    # ------------------------------------------------------------------ DAE
    def f(self, x, y, p, mv):
        n, ns, ng, nl = self.nb, self.ns, self.ng, self.nl
        xs, xg, xl = self.split_x(x)
        vr, vi = y[:n], y[n:2 * n]
        kind, kr = self.ref
        ws = xs[kr, 1] if kind == "sg" else xg[kr, 1]   # frame rotates with the reference unit
        P = self.P(p)
        out = []
        trip = mv[2]
        if ns:
            sg = self.sg
            E, Xd = jnp.asarray(sg["E"]), jnp.asarray(sg["Xd"])
            b = self.sg_bus
            er, ei = E * jnp.cos(xs[:, 0]), E * jnp.sin(xs[:, 0])
            ir = (ei - vi[b]) / Xd; ii = -(er - vr[b]) / Xd
            Pe = er * ir + ei * ii
            # secondary balancing: the reference unit absorbs GFM set-point changes
            Pr, M, D, nq = self.gfm_params(p)
            dP = (jnp.sum(Pr) - sum(q["P"] for q in self.gfm0)) if ng else 0.0
            Pm0 = jnp.asarray(sg["Pm0"])
            if self.ref[0] == "sg":
                Pm0 = Pm0.at[self.ref[1]].add(-dP + x[-1])
            Pm0 = Pm0 * P["kL"] if False else Pm0
            on = jnp.ones(ns)
            for k in self.trip_sg:
                on = on.at[k].set(jnp.where(trip == 1, 0.0, 1.0))
            T2, T3 = jnp.asarray(sg["T2"]), jnp.asarray(sg["T3"])
            Pm = (T2 / T3) * xs[:, 2] + (1.0 - T2 / T3) * xs[:, 3]
            dd = on * self.wb * (xs[:, 1] - ws)
            if kind == "sg":   # reference angle pinned (consistent: its derivative is identically 0)
                dd = dd.at[kr].set(-(xs[kr, 0] - self.sg["d0"][kr]))
            dw = on * (Pm - Pe) / (2 * jnp.asarray(sg["H"]))
            dPv = on * (Pm0 - xs[:, 2] - (xs[:, 1] - 1.0) / jnp.asarray(sg["R"])) / jnp.asarray(sg["Tg"])
            dz = on * (xs[:, 2] - xs[:, 3]) / T3
            out.append(jnp.stack([dd, dw, dPv, dz], 1).reshape(-1))
        if ng:
            Pr, M, D, nq = self.gfm_params(p)
            b = self.gfm_bus
            igr, igi = y[2 * n:2 * n + 2 * ng:2], y[2 * n + 1:2 * n + 2 * ng:2]
            Pe = vr[b] * igr + vi[b] * igi
            Qe = vi[b] * igr - vr[b] * igi
            dd = self.wb * (xg[:, 1] - ws)
            if kind == "gfm":
                dd = dd.at[kr].set(-(xg[kr, 0] - self.gfm0[kr]["d"]))
            dw = (Pr - Pe - D * (xg[:, 1] - 1.0)) / M
            dq = (Qe - xg[:, 2]) / self.gfm_par["tau_q"]
            out.append(jnp.stack([dd, dw, dq], 1).reshape(-1))
        if nl:
            gp = self.gfl_par
            b = self.gfl_bus
            th = xl[:, 0]
            vq = -vr[b] * jnp.sin(th) + vi[b] * jnp.cos(th)
            idr, iqr, idcap = self._gfl_refs(xl)
            lim = mv[3 + ng:3 + ng + nl]
            ideff = jnp.where(lim == 1, idcap, idr)
            vm = jnp.sqrt(vr[b] ** 2 + vi[b] ** 2)
            out.append(jnp.stack([self.wb * (gp["Kp"] * vq + xl[:, 1] + 1.0 - ws),
                                  gp["Ki"] * vq,
                                  (ideff - xl[:, 2]) / gp["tau_c"],
                                  (iqr - xl[:, 3]) / gp["tau_c"],
                                  (vm - xl[:, 4]) / gp["tau_v"]], 1).reshape(-1))
        # slow secondary control: restores nominal frequency in the pre-disturbance equilibrium,
        # negligible over the simulated transient (time constant >> T)
        out.append(jnp.atleast_1d(-self.k_agc * (ws - 1.0)))
        return jnp.concatenate(out)

    def g(self, x, y, p, mv):
        n, ns, ng, nl = self.nb, self.ns, self.ng, self.nl
        xs, xg, xl = self.split_x(x)
        vr, vi = y[:n], y[n:2 * n]
        P = self.P(p)
        fault, lout, trip = mv[0], mv[1], mv[2]
        G = self.G0 + lout * self.dGl + jnp.diag((P["kL"] - 1.0) * self.Gload)
        B = self.B0 + lout * self.dBl + jnp.diag((P["kL"] - 1.0) * self.Bload)
        zr, zx = self.Zf
        gf, bf = zr / (zr ** 2 + zx ** 2), -zx / (zr ** 2 + zx ** 2)
        G = G.at[self.f_bus, self.f_bus].add(fault * gf)
        B = B.at[self.f_bus, self.f_bus].add(fault * bf)
        Ir = G @ vr - B @ vi
        Ii = B @ vr + G @ vi
        injr = jnp.zeros(n); inji = jnp.zeros(n)
        if ns:
            sg = self.sg
            E, Xd = jnp.asarray(sg["E"]), jnp.asarray(sg["Xd"])
            on = jnp.ones(ns)
            for k in self.trip_sg:
                on = on.at[k].set(jnp.where(trip == 1, 0.0, 1.0))
            # Norton source E'/(jX'd); when tripped also remove the admittance
            er, ei = E * jnp.cos(xs[:, 0]), E * jnp.sin(xs[:, 0])
            b = self.sg_bus
            injr = injr.at[b].add(on * ei / Xd)
            inji = inji.at[b].add(-on * er / Xd)
            off = 1.0 - on
            Ir = Ir.at[b].add(-off * (vi[b] / Xd))   # remove  vr*(1/jXd) contribution: Re = vi/Xd
            Ii = Ii.at[b].add(off * (vr[b] / Xd))
        res_gfm = []
        if ng:
            b = self.gfm_bus
            igr, igi = y[2 * n:2 * n + 2 * ng:2], y[2 * n + 1:2 * n + 2 * ng:2]
            injr = injr.at[b].add(igr); inji = inji.at[b].add(igi)
            er, ei = self._emf(xg, p)
            Xf = jnp.array([q["Xf"] for q in self.gfm0])
            Imax = jnp.array([self.gfm_par["Imax"] * q["base"] for q in self.gfm0])
            irr = (ei - vi[b]) / Xf; iri = -(er - vr[b]) / Xf
            mag = jnp.sqrt(irr ** 2 + iri ** 2)
            lim = mv[3:3 + ng]
            rr = jnp.where(lim == 1, igr * mag - Imax * irr, igr - irr)
            ri = jnp.where(lim == 1, igi * mag - Imax * iri, igi - iri)
            res_gfm = [jnp.stack([rr, ri], 1).reshape(-1)]
        if nl:
            b = self.gfl_bus
            th = xl[:, 0]
            onl = jnp.ones(nl)
            for k in self.trip_gfl:
                onl = onl.at[k].set(jnp.where(trip == 1, 0.0, 1.0))
            injr = injr.at[b].add(onl * (xl[:, 2] * jnp.cos(th) - xl[:, 3] * jnp.sin(th)))
            inji = inji.at[b].add(onl * (xl[:, 2] * jnp.sin(th) + xl[:, 3] * jnp.cos(th)))
        return jnp.concatenate([Ir - injr, Ii - inji] + res_gfm)

    def guess(self, p):
        n = self.nb
        V = self.Vpf
        xs = [[d, 1.0, pm, pm] for d, pm in zip(self.sg["d0"], self.sg["Pm0"])]
        xg = [[q["d"], 1.0, q["Q"]] for q in self.gfm0]
        xl = [[q["th"], 0.0, q["id"], q["iq"], q["V"]] for q in self.gfl0]
        x = np.array(sum(xs, []) + sum(xg, []) + sum(xl, []) + [0.0], float)
        ig = []
        for q in self.gfm0:
            g = self.gfm[self.gfm0.index(q)]
            v = V[self.idx[g["bus"]]]
            i = np.conj((q["P"] + 1j * q["Q"]) / v)
            ig += [i.real, i.imag]
        y = np.r_[V.real, V.imag, ig]
        return x, y

    # ------------------------------------------------------------------ scenarios
    def scenarios(self, T=5.0):
        itf, itc = self.pidx("t_f"), self.pidx("t_c")
        on = lambda p: p[itf]
        off = lambda p: p[itf] + p[itc]
        return [
            Scenario("bus16_fault_line_trip", [
                TimeEvent("fault_on", on, lambda m: _set_bit(m, 0, 1)),
                TimeEvent("fault_clear_trip_16_17", off, lambda m: _set_bit(_set_bit(m, 0, 0), 1, 1)),
            ], T),
            Scenario("gen32_trip", [
                TimeEvent("gen_trip", on, lambda m: _set_bit(m, 2, 1)),
            ], T),
        ]
