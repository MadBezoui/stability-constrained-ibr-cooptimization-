"""Stability-constrained optimisation problem built on the sensitivity engine.

    min_u  C_op(u) + sum_k rho_k J_k(u)
    s.t.   c_j(u) = indicator_j(u, scenario_j) vs. limit  <= 0     for every scenario
           lb <= u <= ub

Gradients are obtained in one of four ways ("grad" argument):
    "ve"        event-aware variational equations (proposed)
    "ve_naive"  variational equations without event-time terms (continuous sensitivities)
    "fd"        central finite differences (2n extra simulations per scenario)
    None        no gradient
"""
import time
from dataclasses import dataclass, field
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from ..metrics import evaluate


@dataclass
class Constraint:
    name: str
    scenario: str
    metric: Callable          # metric(t, X, Y, p)
    sense: str                # "ge" (value >= limit) or "le"
    limit: float
    scale: float = 1.0


@dataclass
class ObjTerm:
    name: str
    scenario: str
    metric: Callable
    weight: float


class StabilityProblem:
    def __init__(self, sim, scenarios, dec_names, lb, ub, op_cost, constraints, obj_terms=(),
                 p_base=None, h=2e-3, fail_penalty=5.0):
        self.sim, self.m = sim, sim.m
        self.sc = {s.name: s for s in scenarios}
        self.dec = list(dec_names)
        self.idx = [self.m.pidx(n) for n in self.dec]
        self.lb, self.ub = np.asarray(lb, float), np.asarray(ub, float)
        self.op_cost = op_cost            # op_cost(x0, y0, p) -> scalar (jax)
        self.cons = list(constraints)
        self.obj = list(obj_terms)
        self.p_base = np.array(self.m.p0 if p_base is None else p_base, float)
        self.h = h
        self.fail_penalty = fail_penalty
        self.n_sims = 0
        self.n_sens_sims = 0
        self.wall = 0.0

    def p_of(self, u):
        p = self.p_base.copy()
        p[self.idx] = u
        return p

    # ------------------------------------------------------------------ single evaluation
    def _eval(self, u, grad):
        p = self.p_of(u)
        sens = self.idx if grad in ("ve", "ve_naive") else None
        x0, y0, Sx0, Sy0 = self.sim.equilibrium(p, sens_idx=sens)
        C = float(self.op_cost(x0, y0, jnp.asarray(p)))
        gC = None
        if sens is not None:
            gx, gy, gp = jax.grad(self.op_cost, argnums=(0, 1, 2))(x0, y0, jnp.asarray(p))
            gC = np.asarray(gx) @ np.asarray(Sx0) + np.asarray(gy) @ np.asarray(Sy0) + np.asarray(gp)[self.idx]
        need = sorted({c.scenario for c in self.cons} | {o.scenario for o in self.obj})
        vals, grads, ok = {}, {}, {}
        for sname in need:
            tr = self.sim.simulate(p, self.sc[sname], h=self.h, sens_idx=sens,
                                   event_aware=(grad != "ve_naive"), init=(x0, y0, Sx0, Sy0))
            self.n_sims += 1
            if sens is not None:
                self.n_sens_sims += 1
            ok[sname] = tr.ok
            mets = {c.name: c.metric for c in self.cons if c.scenario == sname}
            mets.update({o.name: o.metric for o in self.obj if o.scenario == sname})
            if tr.ok:
                v, g = evaluate(mets, tr, p, sens)
            else:
                v = {k: np.nan for k in mets}; g = {k: np.zeros(len(self.idx)) for k in mets}
            vals.update(v); grads.update(g)
        J = C + sum(o.weight * vals[o.name] for o in self.obj if ok[o.scenario])
        c = []
        for cn in self.cons:
            v = vals[cn.name]
            if not ok[cn.scenario] or not np.isfinite(v):
                c.append(self.fail_penalty)
            elif cn.sense == "ge":
                c.append((cn.limit - v) / cn.scale)
            else:
                c.append((v - cn.limit) / cn.scale)
        c = np.array(c)
        gJ = gc = None
        if sens is not None:
            gJ = gC + sum(o.weight * grads[o.name] for o in self.obj)
            gc = np.array([(-grads[cn.name] if cn.sense == "ge" else grads[cn.name]) / cn.scale
                           for cn in self.cons])
        return J, gJ, c, gc, vals

    def evaluate(self, u, grad="ve", fd_eps=1e-5):
        t0 = time.time()
        if grad in ("ve", "ve_naive", None):
            out = self._eval(u, grad)
        elif grad == "fd":
            J, _, c, _, vals = self._eval(u, None)
            n = len(u)
            gJ = np.zeros(n); gc = np.zeros((len(c), n))
            for i in range(n):
                e = fd_eps * max(abs(u[i]), 1.0)
                up = u.copy(); up[i] += e
                um = u.copy(); um[i] -= e
                Jp, _, cp, _, _ = self._eval(up, None)
                Jm, _, cm, _, _ = self._eval(um, None)
                gJ[i] = (Jp - Jm) / (2 * e); gc[:, i] = (cp - cm) / (2 * e)
            out = (J, gJ, c, gc, vals)
        else:
            raise ValueError(grad)
        self.wall += time.time() - t0
        return out
