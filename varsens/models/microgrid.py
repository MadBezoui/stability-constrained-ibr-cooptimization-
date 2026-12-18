"""Level-2 benchmark: industrial microgrid with a grid-forming BESS and a grid-following PV plant.

          grid (Vg behind Zg) --[PCC breaker]-- bus0 (critical load, fault F0)
                                                 |  \\
                                               Z01   Z02
                                                 |     \\
                         GFM BESS (VSM) ------ bus1 --Z12-- bus2 ------ GFL PV (PLL + current ctrl)
                                                            (flexible load, fault F2)

States     x = [δ, ω, Q_f | θ_pll, ξ_pll, i_d, i_q, V_f]
Algebraics y = [v0r, v0i, v1r, v1i, v2r, v2i, i_gfm_r, i_gfm_i]
Modes      (fault0, fault2, breaker_open, gfm_limited, gfl_limited)
"""
import jax.numpy as jnp
import numpy as np

from ..core.hybrid_dae import HybridModel, Surface, TimeEvent, Scenario, _set_bit
from .gfm import WB, gfm_emf, gfm_current_eqs, gfm_iref_sq, vsm_rhs

DEC = ["Pref", "alpha", "M", "D", "nq", "Rffr"]            # decisions (operating + control + FFR reserve)
UNC = ["Pav", "kL", "kZg", "t_c"]                          # uncertain parameters
FIX = ["Qref", "V0", "tau_q", "Xf", "Imax", "Vg", "Rg", "Xg",
       "R01", "X01", "R02", "X02", "R12", "X12",
       "PL0", "QL0", "PL2", "QL2", "Rf", "Xflt", "t_f",
       "Kp_pll", "Ki_pll", "tau_c", "tau_v", "Imax_pv", "kqv", "Iqm", "db_ffr"]
P0 = dict(Pref=0.0, alpha=1.0, M=4.0, D=40.0, nq=0.05, Rffr=0.0, db_ffr=0.004,
          Pav=0.6, kL=1.0, kZg=1.0, t_c=0.15,
          Qref=0.0, V0=1.02, tau_q=0.05, Xf=0.15, Imax=1.2, Vg=1.0, Rg=0.01, Xg=0.10,
          R01=0.02, X01=0.06, R02=0.03, X02=0.08, R12=0.03, X12=0.08,
          PL0=0.5, QL0=0.15, PL2=0.4, QL2=0.10, Rf=0.01, Xflt=0.05, t_f=0.2,
          Kp_pll=0.4, Ki_pll=20.0, tau_c=0.01, tau_v=0.02, Imax_pv=0.75, kqv=2.0, Iqm=0.6)


def cmul(Gr, Gi, vr, vi):
    return Gr @ vr - Gi @ vi, Gi @ vr + Gr @ vi


def yser(R, X):
    d = R ** 2 + X ** 2
    return R / d, -X / d


class Microgrid(HybridModel):
    nx, ny = 8, 8
    xnames = ["delta", "omega", "Qf", "theta_pll", "xi_pll", "id", "iq", "Vf"]
    ynames = ["v0r", "v0i", "v1r", "v1i", "v2r", "v2i", "igr", "igi"]
    mode0 = (0, 0, 0, 0, 0, 0)
    B_F0, B_F2, B_BRK, B_GLIM, B_PVLIM, B_FFR = range(6)

    def __init__(self, **overrides):
        self.pnames = DEC + UNC + FIX
        d = dict(P0); d.update(overrides)
        self.p0 = np.array([d[k] for k in self.pnames], dtype=float)
        self.surfaces = [Surface("gfm_limit", self.B_GLIM, self._s_glim),
                         Surface("gfl_limit", self.B_PVLIM, self._s_pvlim),
                         Surface("ffr_trigger", self.B_FFR, self._s_ffr)]

    def P(self, p):
        return {k: p[i] for i, k in enumerate(self.pnames)}

    # ------------------------------------------------------------------ helpers
    def _ybus(self, P, mode):
        g01, b01 = yser(P["R01"], P["X01"])
        g02, b02 = yser(P["R02"], P["X02"])
        g12, b12 = yser(P["R12"], P["X12"])
        G = jnp.array([[g01 + g02, -g01, -g02], [-g01, g01 + g12, -g12], [-g02, -g12, g02 + g12]])
        B = jnp.array([[b01 + b02, -b01, -b02], [-b01, b01 + b12, -b12], [-b02, -b12, b02 + b12]])
        kL = P["kL"]
        dG = jnp.array([kL * P["PL0"], 0.0, kL * P["PL2"]])
        dB = jnp.array([-kL * P["QL0"], 0.0, -kL * P["QL2"]])
        gf, bf = yser(P["Rf"], P["Xflt"])
        if mode[self.B_F0]:
            dG = dG.at[0].add(gf); dB = dB.at[0].add(bf)
        if mode[self.B_F2]:
            dG = dG.at[2].add(gf); dB = dB.at[2].add(bf)
        if not mode[self.B_BRK]:
            gg, bg = yser(P["kZg"] * P["Rg"], P["kZg"] * P["Xg"])
            dG = dG.at[0].add(gg); dB = dB.at[0].add(bg)
        return G + jnp.diag(dG), B + jnp.diag(dB)

    def _pv_refs(self, x, P):
        Vf = x[7]
        idr = P["alpha"] * P["Pav"] / jnp.sqrt(Vf ** 2 + 1e-4)
        iqr = -P["Iqm"] * jnp.tanh(P["kqv"] * (1.0 - Vf) / P["Iqm"])
        idcap = jnp.sqrt(P["Imax_pv"] ** 2 - iqr ** 2)
        return idr, iqr, idcap

    def _s_glim(self, x, y, p, mode):
        P = self.P(p)
        er, ei = gfm_emf(x[0], x[2], P)
        return gfm_iref_sq(er, ei, y[2], y[3], P["Xf"]) - P["Imax"] ** 2

    def _s_pvlim(self, x, y, p, mode):
        idr, iqr, idcap = self._pv_refs(x, self.P(p))
        return idr - idcap

    def _s_ffr(self, x, y, p, mode):
        """Fast-frequency-response trigger (latched): fires when f < f0 (1 - db)."""
        if mode[self.B_FFR]:
            return jnp.asarray(1.0)
        P = self.P(p)
        return (1.0 - P["db_ffr"]) - x[1]

    def gfm_pq(self, y):
        return y[2] * y[6] + y[3] * y[7], y[3] * y[6] - y[2] * y[7]

    def grid_power(self, y, p, mode=(0, 0, 0, 0, 0)):
        """Active power imported from the main grid (pre-disturbance)."""
        P = self.P(p)
        gg, bg = yser(P["kZg"] * P["Rg"], P["kZg"] * P["Xg"])
        ar, ai = P["Vg"] - y[0], -y[1]
        ir, ii = gg * ar - bg * ai, bg * ar + gg * ai
        return y[0] * ir + y[1] * ii

    # ------------------------------------------------------------------ DAE
    def f(self, x, y, p, mode):
        P = self.P(p)
        Pe, Qe = self.gfm_pq(y)
        if mode[self.B_FFR]:       # step injection of the reserved FFR power (discontinuous RHS)
            P = dict(P); P["Pref"] = P["Pref"] + P["Rffr"]
        dd, dw, dq = vsm_rhs(x[0], x[1], x[2], Pe, Qe, P)
        th, xi, idd, iqq, Vf = x[3], x[4], x[5], x[6], x[7]
        vr, vi = y[4], y[5]
        vq = -vr * jnp.sin(th) + vi * jnp.cos(th)
        idr, iqr, idcap = self._pv_refs(x, P)
        ideff = idcap if mode[self.B_PVLIM] else idr
        return jnp.stack([dd, dw, dq,
                          WB * (P["Kp_pll"] * vq + xi),
                          P["Ki_pll"] * vq,
                          (ideff - idd) / P["tau_c"],
                          (iqr - iqq) / P["tau_c"],
                          (jnp.sqrt(vr ** 2 + vi ** 2) - Vf) / P["tau_v"]])

    def g(self, x, y, p, mode):
        P = self.P(p)
        vr, vi = y[0:6:2], y[1:6:2]
        G, B = self._ybus(P, mode)
        Ir, Ii = cmul(G, B, vr, vi)
        th = x[3]
        Ipr = x[5] * jnp.cos(th) - x[6] * jnp.sin(th)
        Ipi = x[5] * jnp.sin(th) + x[6] * jnp.cos(th)
        injr = jnp.array([0.0, y[6], Ipr])
        inji = jnp.array([0.0, y[7], Ipi])
        if not mode[self.B_BRK]:
            gg, bg = yser(P["kZg"] * P["Rg"], P["kZg"] * P["Xg"])
            injr = injr.at[0].add(gg * P["Vg"]); inji = inji.at[0].add(bg * P["Vg"])
        er, ei = gfm_emf(x[0], x[2], P)
        c = gfm_current_eqs(er, ei, y[2], y[3], y[6], y[7], P["Xf"], P["Imax"], mode[self.B_GLIM])
        return jnp.concatenate([Ir - injr, Ii - inji, c])

    def guess(self, p):
        return (np.array([0.05, 1.0, 0.0, 0.0, 0.0, 0.6, 0.0, 1.0]),
                np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]))

    # ------------------------------------------------------------------ scenarios
    def scenarios(self, T=3.0):
        i_tf, i_tc = self.pidx("t_f"), self.pidx("t_c")
        F0, F2, BRK = self.B_F0, self.B_F2, self.B_BRK
        on = lambda p: p[i_tf]
        off = lambda p: p[i_tf] + p[i_tc]
        return [
            Scenario("fault_islanding", [
                TimeEvent("fault0_on", on, lambda m: _set_bit(m, F0, 1)),
                TimeEvent("fault0_clear_open_pcc", off, lambda m: _set_bit(_set_bit(m, F0, 0), BRK, 1)),
            ], T),
            Scenario("unintentional_islanding", [
                TimeEvent("pcc_open", on, lambda m: _set_bit(m, BRK, 1)),
            ], T),
            Scenario("pv_bus_fault", [
                TimeEvent("fault2_on", on, lambda m: _set_bit(m, F2, 1)),
                TimeEvent("fault2_clear", off, lambda m: _set_bit(m, F2, 0)),
            ], T),
        ]
