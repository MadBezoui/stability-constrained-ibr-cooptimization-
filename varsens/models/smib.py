"""Level-1 benchmark: one grid-forming converter (VSM / droop) on an infinite bus.

    e = E∠δ --jXf-- v (terminal) --(Rl + jXl)-- Vg∠0 (infinite bus)
                    |
                 fault (Rf + jXflt) during [t_f, t_f + t_c]

States     x = [δ, ω, Q_f]
Algebraics y = [v_r, v_i, i_r, i_i]
Modes      (fault, current_limited)
"""
import jax.numpy as jnp
import numpy as np

from ..core.hybrid_dae import HybridModel, Surface, TimeEvent, Scenario, _set_bit
from .gfm import gfm_emf, gfm_current_eqs, gfm_iref_sq, vsm_rhs

PNAMES = ["Pref", "Qref", "V0", "M", "D", "nq", "tau_q", "Xf", "Imax",
          "Rl", "Xl", "Vg", "Rf", "Xflt", "t_f", "t_c"]
P0 = dict(Pref=0.8, Qref=0.0, V0=1.02, M=4.0, D=50.0, nq=0.05, tau_q=0.05, Xf=0.15,
          Imax=1.25, Rl=0.02, Xl=0.35, Vg=1.0, Rf=0.0, Xflt=0.05, t_f=0.2, t_c=0.15)


class SMIB(HybridModel):
    nx, ny = 3, 4
    xnames = ["delta", "omega", "Qf"]
    ynames = ["vr", "vi", "ir", "ii"]
    mode0 = (0, 0)  # (fault, limited)

    def __init__(self, **overrides):
        self.pnames = list(PNAMES)
        d = dict(P0); d.update(overrides)
        self.p0 = np.array([d[k] for k in self.pnames], dtype=float)
        self.surfaces = [Surface("gfm_limit", 1, self._s_lim)]

    def P(self, p):
        return {k: p[i] for i, k in enumerate(self.pnames)}

    def _s_lim(self, x, y, p, mode):
        P = self.P(p)
        er, ei = gfm_emf(x[0], x[2], P)
        return gfm_iref_sq(er, ei, y[0], y[1], P["Xf"]) - P["Imax"] ** 2

    def pq(self, y):
        vr, vi, ir, ii = y[0], y[1], y[2], y[3]
        return vr * ir + vi * ii, vi * ir - vr * ii

    def f(self, x, y, p, mode):
        P = self.P(p)
        Pe, Qe = self.pq(y)
        return jnp.stack(vsm_rhs(x[0], x[1], x[2], Pe, Qe, P))

    def g(self, x, y, p, mode):
        P = self.P(p)
        fault, lim = mode
        vr, vi, ir, ii = y[0], y[1], y[2], y[3]
        er, ei = gfm_emf(x[0], x[2], P)
        c = gfm_current_eqs(er, ei, vr, vi, ir, ii, P["Xf"], P["Imax"], lim)
        # KCL at terminal: i = (v - Vg)/Zl + v*Yf
        Zr, Zi = P["Rl"], P["Xl"]
        den = Zr ** 2 + Zi ** 2
        ar, ai = vr - P["Vg"], vi
        il_r = (ar * Zr + ai * Zi) / den
        il_i = (ai * Zr - ar * Zi) / den
        kcl_r = ir - il_r
        kcl_i = ii - il_i
        if fault:
            fr, fi = P["Rf"], P["Xflt"]
            fd = fr ** 2 + fi ** 2
            kcl_r = kcl_r - (vr * fr + vi * fi) / fd
            kcl_i = kcl_i - (vi * fr - vr * fi) / fd
        return jnp.concatenate([c, jnp.stack([kcl_r, kcl_i])])

    def guess(self, p):
        P = self.P(p)
        return np.array([0.4, 1.0, 0.0]), np.array([1.0, 0.1, P["Pref"], 0.0])

    # ---- scenarios
    def fault_scenario(self, T=3.0):
        ip_f, ip_c = self.pidx("t_f"), self.pidx("t_c")
        return Scenario("terminal_fault", [
            TimeEvent("fault_on", lambda p: p[ip_f], lambda m: _set_bit(m, 0, 1)),
            TimeEvent("fault_clear", lambda p: p[ip_f] + p[ip_c], lambda m: _set_bit(m, 0, 0)),
        ], T)
