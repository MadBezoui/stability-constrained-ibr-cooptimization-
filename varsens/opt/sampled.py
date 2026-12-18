"""Scenario-based robust formulation.

Expected operating cost over training samples ξ_s, with every dynamic constraint enforced for every
sample (sample-based approximation of the chance constraint Pr{c(u, ξ) <= 0} >= 1 - ε).
"""
import numpy as np


class SampledProblem:
    def __init__(self, make_problem, xi_names, xi_samples):
        import copy
        self.subs = []
        base = make_problem()          # one Simulator (one set of compiled kernels) shared by all samples
        for xi in xi_samples:
            pr = copy.copy(base)
            pr.p_base = base.p_base.copy()
            pr.n_sims = pr.n_sens_sims = 0
            pr.wall = 0.0
            for n, v in zip(xi_names, xi):
                pr.p_base[pr.m.pidx(n)] = v
            self.subs.append(pr)
        s0 = self.subs[0]
        self.lb, self.ub, self.dec = s0.lb, s0.ub, s0.dec
        self.cons_names = [f"{c.name}@{k}" for k in range(len(self.subs)) for c in s0.cons]

    @property
    def n_sims(self):
        return sum(s.n_sims for s in self.subs)

    @property
    def n_sens_sims(self):
        return sum(s.n_sens_sims for s in self.subs)

    def evaluate(self, u, grad="ve"):
        Js, gJs, cs, gcs, vals = [], [], [], [], {}
        for k, s in enumerate(self.subs):
            J, gJ, c, gc, v = s.evaluate(u, grad)
            Js.append(J); cs.append(c)
            if gJ is not None:
                gJs.append(gJ); gcs.append(gc)
            for kk, vv in v.items():
                vals.setdefault(kk, []).append(vv)
        vals = {k: float(np.nanmin(v)) if "nadir" in k or "vrec" in k else float(np.nanmax(v)) for k, v in vals.items()}
        J = float(np.mean(Js))
        c = np.concatenate(cs)
        if gJs:
            return J, np.mean(gJs, 0), c, np.vstack(gcs), vals
        return J, None, c, None, vals
