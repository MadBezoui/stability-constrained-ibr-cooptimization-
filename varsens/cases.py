"""Problem definitions used in the experiments (Level-2 microgrid and Level-3 IEEE 39-bus)."""
import jax.numpy as jnp
import numpy as np

from .core.hybrid_dae import Simulator
from .metrics import freq_nadir_hz, freq_zenith_hz, rocof_max, integral_sq, window_min, window_max
from .models.microgrid import Microgrid
from .opt.problem import StabilityProblem, Constraint, ObjTerm
from .paths import PNNL_RAW, PNNL_DYD

# ---------------------------------------------------------------- Level 2 microgrid
MG_DEC = ["Pref", "alpha", "M", "D", "nq", "Rffr"]
MG_LB = [-0.8, 0.2, 1.0, 10.0, 0.0, 0.0]
MG_UB = [0.8, 1.0, 20.0, 100.0, 0.15, 0.6]
MG_U0 = [-0.6, 1.0, 4.0, 40.0, 0.05, 0.0]    # economic (charging) dispatch, default controller
MG_LIMITS = dict(f_min=49.0, f_max=51.0, rocof=2.0, v_rec=0.90, f_settle=0.05)


def mg_op_cost(m):
    iP = {k: m.pidx(k) for k in ["Pref", "alpha", "Pav", "M", "D", "Rffr"]}

    def cost(x0, y0, p):
        Pg = m.grid_power(y0, p)
        Pb = p[iP["Pref"]]
        curt = (1 - p[iP["alpha"]]) * p[iP["Pav"]]
        # grid energy 0.5, battery energy value 0.8 (+ degradation 0.2 Pb^2), curtailment 0.05,
        # virtual inertia/damping headroom reservation cost
        return (0.5 * Pg + 0.8 * Pb + 0.2 * Pb ** 2 + 0.05 * curt
                + 0.004 * p[iP["M"]] + 0.0004 * p[iP["D"]] + 0.05 * p[iP["Rffr"]])
    return cost


def microgrid_problem(h=2e-3, T=3.0, p_base=None, lim=MG_LIMITS, kscale=1.0, sim=None):
    """kscale multiplies every smoothing parameter kappa; sim reuses compiled kernels of another instance."""
    if sim is None:
        m = Microgrid()
        sim = Simulator(m)
    m = sim.m
    scs = m.scenarios(T)
    w = lambda X, Y, p: X[:, 1]
    v0 = lambda X, Y, p: jnp.sqrt(Y[:, 0] ** 2 + Y[:, 1] ** 2)
    v2 = lambda X, Y, p: jnp.sqrt(Y[:, 4] ** 2 + Y[:, 5] ** 2)
    itf, itc = m.pidx("t_f"), m.pidx("t_c")
    t_rec = lambda p: p[itf] + p[itc] + 0.3
    t_end = lambda p: T
    iPr, iR = m.pidx("Pref"), m.pidx("Rffr")
    cons = [
        Constraint("bess_headroom", "unintentional_islanding",
                   lambda t, X, Y, p: p[iPr] + p[iR], "le", 0.8, 0.1),
        Constraint("isl_nadir", "unintentional_islanding", freq_nadir_hz(w, kappa=400.0 * kscale), "ge", lim["f_min"], 0.5),
        Constraint("isl_rocof", "unintentional_islanding", rocof_max(w, 0.1, h, kappa=200.0 * kscale), "le", lim["rocof"], 1.0),
        Constraint("fisl_nadir", "fault_islanding", freq_nadir_hz(w, kappa=400.0 * kscale), "ge", lim["f_min"], 0.5),
        Constraint("fisl_zenith", "fault_islanding", freq_zenith_hz(w, kappa=400.0 * kscale), "le", lim["f_max"], 0.5),
        Constraint("fisl_vrec", "fault_islanding", window_min(v0, t_rec, t_end, kappa=200.0 * kscale), "ge", lim["v_rec"], 0.1),
        Constraint("pvf_vrec", "pv_bus_fault", window_min(v2, t_rec, t_end, kappa=200.0 * kscale), "ge", lim["v_rec"], 0.1),
        Constraint("pvf_settle", "pv_bus_fault",
                   window_max(lambda X, Y, p: 50 * jnp.abs(X[:, 1] - 1.0), lambda p: T - 0.5, t_end, kappa=200.0 * kscale),
                   "le", lim["f_settle"], 0.05),
    ]
    obj = [ObjTerm("isl_Jf", "unintentional_islanding", integral_sq(lambda X, Y, p: 50 * (X[:, 1] - 1.0)), 0.002)]
    prob = StabilityProblem(sim, scs, MG_DEC, MG_LB, MG_UB, mg_op_cost(m), cons, obj, p_base=p_base, h=h)
    return prob


# ---------------------------------------------------------------- Level 3 PNNL IEEE 39-bus with IBRs
RAW, DYD = PNNL_RAW, PNNL_DYD
IEEE39_CASES = {   # name: (GFM buses, GFL buses)
    "C0_0pct": ((), ()),
    "C1_23pct": ((30,), (33, 34)),
    "C2_45pct": ((30, 36), (33, 34, 38)),
    "C3_65pct": ((30, 35, 36, 37), (33, 34, 38)),
    "C4_75pct": ((30, 35, 36, 37), (32, 33, 34, 38)),
    "C5_84pct": ((30, 31, 35, 36, 37), (32, 33, 34, 38)),
}
F60 = 60.0
L39 = dict(f_min=59.6, rocof=0.25, v_rec=0.90, f_settle=0.05)


def ieee39_problem(case="C3_65pct", h=5e-3, T=8.0, lim=L39, raw=RAW, dyd=DYD, with_fault=True, hyst=0.02,
                   hold_cycles=True):
    from .models.ieee39 import IEEE39IBR
    gfm, gfl = IEEE39_CASES[case]
    m = IEEE39IBR(raw, dyd, gfm_buses=gfm, gfl_buses=gfl, hyst=hyst)
    sim = Simulator(m, hold_cycles=hold_cycles)
    scs = m.scenarios(T)
    w = lambda X, Y, p: m.coi_omega(X, Y, p)
    load_buses = np.array(sorted({m.idx[l["bus"]] for l in m.net["loads"]}))
    vload = lambda X, Y, p: jnp.min(m.bus_vmag(Y)[:, load_buses], axis=1)
    itf, itc = m.pidx("t_f"), m.pidx("t_c")
    dec = m.pnames[:m.n_dec]
    lb, ub = [], []
    for k, q in enumerate(m.gfm0):
        b = q["base"]
        lb += [0.2 * b, 1.0 * b, 10.0 * b, 0.0]
        ub += [0.95 * b, 12.0 * b, 100.0 * b, 0.15 / b]
    gfm_P = [m.pidx(f"P_{g['bus']}") for g in m.gfm]
    gfm_M = [m.pidx(f"M_{g['bus']}") for g in m.gfm]
    gfm_D = [m.pidx(f"D_{g['bus']}") for g in m.gfm]
    P0 = sum(q["P"] for q in m.gfm0)

    def cost(x0, y0, p):
        # GFM-backed energy (BESS/renewable) 0.2/pu, reference (synchronous equivalent) 1.0/pu,
        # inertia/damping headroom reservation
        Pg = sum(p[i] for i in gfm_P)
        return (0.2 * Pg + 1.0 * (-(Pg - P0)) + 0.002 * sum(p[i] for i in gfm_M)
                + 0.0002 * sum(p[i] for i in gfm_D))

    cons = [
        Constraint("trip_nadir", "gen32_trip", freq_nadir_hz(w, kappa=200.0, f0=F60), "ge", lim["f_min"], 0.1),
        Constraint("trip_rocof", "gen32_trip", rocof_max(w, 0.5, h, kappa=200.0, f0=F60), "le", lim["rocof"], 0.5),
        Constraint("fault_vrec", "bus16_fault_line_trip",
                   window_min(vload, lambda p: p[itf] + p[itc] + 0.5, lambda p: T), "ge", lim["v_rec"], 0.05),
        Constraint("fault_settle", "bus16_fault_line_trip",
                   window_max(lambda X, Y, p: F60 * jnp.abs(w(X, Y, p) - 1.0), lambda p: T - 0.5, lambda p: T),
                   "le", lim["f_settle"], 0.05),
    ]
    if not with_fault:
        cons = cons[:2]
    prob = StabilityProblem(sim, scs, dec, lb, ub, cost, cons, [], h=h)
    return prob
