"""Trust-region SQP with an elastic (l1) QP subproblem, and baselines."""
import time

import numpy as np
from scipy.optimize import minimize, differential_evolution, nnls


def _qp(g, B, c, A, lo, hi, nu):
    """min g'd + 0.5 d'Bd + nu*sum(s)  s.t. c + A d <= s, s >= 0, lo <= d <= hi."""
    n, m = len(g), len(c)

    def obj(v):
        d, s = v[:n], v[n:]
        return g @ d + 0.5 * d @ B @ d + nu * s.sum()

    def jac(v):
        d = v[:n]
        return np.r_[g + B @ d, nu * np.ones(m)]

    cons = [{"type": "ineq", "fun": lambda v: v[n:] - c - A @ v[:n],
             "jac": lambda v: np.c_[-A, np.eye(m)]}]
    s0 = np.maximum(c, 0.0)
    bnds = list(zip(lo, hi)) + [(0, None)] * m
    r = minimize(obj, np.r_[np.zeros(n), s0], jac=jac, bounds=bnds, constraints=cons,
                 method="SLSQP", options=dict(maxiter=200, ftol=1e-12))
    return r.x[:n]


def trsqp(prob, u0, grad="ve", maxit=30, delta0=0.2, nu=10.0, tol=1e-4, verbose=True):
    """Trust-region SQP in scaled variables z = (u - lb)/(ub - lb) in [0, 1]."""
    lb, ub = prob.lb, prob.ub
    sc = ub - lb
    z = (np.asarray(u0, float) - lb) / sc
    t0 = time.time()
    s0, n0 = prob.n_sims, prob.n_sens_sims
    J, gJ, c, gc, vals = prob.evaluate(lb + sc * z, grad)
    gJ, gc = gJ * sc, gc * sc
    n = len(z)
    B = np.eye(n) * max(1e-3, np.linalg.norm(gJ))
    delta = delta0
    hist = []

    def merit(J, c):
        return J + nu * np.maximum(c, 0).sum()

    for it in range(maxit):
        hist.append(dict(it=it, J=J, viol=float(np.maximum(c, 0).max()), sims=prob.n_sims - s0,
                         sens_sims=prob.n_sens_sims - n0, time=time.time() - t0, delta=delta,
                         u=(lb + sc * z).tolist(), vals=dict(vals)))
        if verbose:
            print(f"[{grad}] it {it:2d} J={J:.5f} viol={hist[-1]['viol']:.2e} Δ={delta:.3g} sims={hist[-1]['sims']}")
        lo = np.maximum(-delta, -z); hi = np.minimum(delta, 1 - z)
        d = _qp(gJ, B, c, gc, lo, hi, nu)
        pred = merit(J, c) - (J + gJ @ d + 0.5 * d @ B @ d + nu * np.maximum(c + gc @ d, 0).sum())
        if pred <= 1e-10 or np.max(np.abs(d)) < tol:
            if verbose:
                print(f"[{grad}] converged (pred={pred:.2e}, |d|={np.max(np.abs(d)):.1e})")
            break
        zn = z + d
        Jn, gJn, cn, gcn, valsn = prob.evaluate(lb + sc * zn, grad)
        gJn, gcn = gJn * sc, gcn * sc
        ared = merit(J, c) - merit(Jn, cn)
        rho = ared / pred
        if rho > 0.1:
            # damped BFGS on the gradient of the l1 merit's smooth part (objective + active constraints)
            # multiplier estimate from the QP stationarity condition on near-active constraints
            act = np.where(c + gc @ d > -1e-4)[0]
            lam = np.zeros(len(c))
            if len(act):
                lam_a, _ = nnls(gc[act].T, -(gJ + B @ d))
                lam[act] = lam_a
            gL = gJ + gc.T @ lam
            gLn = gJn + gcn.T @ lam
            sv, yv = d, gLn - gL
            sBs = sv @ B @ sv
            if sv @ yv < 0.2 * sBs:
                th = 0.8 * sBs / (sBs - sv @ yv)
                yv = th * yv + (1 - th) * B @ sv
            B = B - np.outer(B @ sv, B @ sv) / sBs + np.outer(yv, yv) / (sv @ yv)
            z, J, gJ, c, gc, vals = zn, Jn, gJn, cn, gcn, valsn
        if rho < 0.25:
            delta = max(0.25 * np.max(np.abs(d)), 1e-4)
        elif rho > 0.75 and np.max(np.abs(d)) > 0.9 * delta:
            delta = min(2 * delta, 1.0)
        if delta < tol:
            break
    u = lb + sc * z
    hist.append(dict(it=len(hist), J=J, viol=float(np.maximum(c, 0).max()), sims=prob.n_sims - s0,
                     sens_sims=prob.n_sens_sims - n0, time=time.time() - t0, delta=delta,
                     u=u.tolist(), vals=dict(vals)))
    return u, hist


def cobyla(prob, u0, maxfun=200, verbose=True):
    lb, ub = prob.lb, prob.ub
    sc = ub - lb
    cache = {}
    t0 = time.time(); s0 = prob.n_sims
    hist = []

    def ev(z):
        k = tuple(np.round(z, 12))
        if k not in cache:
            J, _, c, _, vals = prob.evaluate(lb + sc * np.clip(z, 0, 1), None)
            cache[k] = (J, c)
            hist.append(dict(J=J, viol=float(np.maximum(c, 0).max()), sims=prob.n_sims - s0,
                             time=time.time() - t0, u=(lb + sc * np.clip(z, 0, 1)).tolist()))
        return cache[k]

    cons = [{"type": "ineq", "fun": lambda z: -ev(z)[1]},
            {"type": "ineq", "fun": lambda z: z}, {"type": "ineq", "fun": lambda z: 1 - z}]
    r = minimize(lambda z: ev(z)[0], (np.asarray(u0) - lb) / sc, method="COBYLA", constraints=cons,
                 options=dict(maxiter=maxfun, rhobeg=0.2, tol=1e-4))
    return lb + sc * np.clip(r.x, 0, 1), hist


def de(prob, maxevals=300, seed=0, nu=10.0):
    lb, ub = prob.lb, prob.ub
    t0 = time.time(); s0 = prob.n_sims
    hist = []

    def f(u):
        J, _, c, _, _ = prob.evaluate(np.asarray(u), None)
        v = J + nu * np.maximum(c, 0).sum()
        hist.append(dict(J=J, viol=float(np.maximum(c, 0).max()), merit=v, sims=prob.n_sims - s0,
                         time=time.time() - t0, u=list(u)))
        return v

    n = len(lb)
    popsize = 6
    maxiter = max(1, maxevals // (popsize * n) - 1)
    r = differential_evolution(f, list(zip(lb, ub)), maxiter=maxiter, popsize=popsize, seed=seed,
                               polish=False, tol=1e-8, init="sobol")
    return r.x, hist


def slsqp(prob, u0, grad="ve", maxit=60, verbose=True):
    """Off-the-shelf SLSQP driven by the same gradients (reference implementation)."""
    lb, ub = prob.lb, prob.ub
    sc = ub - lb
    cache = {}
    t0 = time.time(); s0 = prob.n_sims
    hist = []

    def ev(z):
        k = tuple(np.round(z, 14))
        if k not in cache:
            J, gJ, c, gc, vals = prob.evaluate(lb + sc * np.clip(z, 0, 1), grad)
            cache[k] = (J, gJ * sc, c, gc * sc)
            hist.append(dict(J=J, viol=float(np.maximum(c, 0).max()), sims=prob.n_sims - s0,
                             time=time.time() - t0, u=(lb + sc * np.clip(z, 0, 1)).tolist()))
            if verbose:
                print(f"[slsqp-{grad}] J={J:.5f} viol={hist[-1]['viol']:.2e} sims={hist[-1]['sims']}")
        return cache[k]

    cons = [{"type": "ineq", "fun": lambda z: -ev(z)[2], "jac": lambda z: -ev(z)[3]}]
    r = minimize(lambda z: ev(z)[0], (np.asarray(u0) - lb) / sc, jac=lambda z: ev(z)[1],
                 bounds=[(0, 1)] * len(lb), constraints=cons, method="SLSQP",
                 options=dict(maxiter=maxit, ftol=1e-7))
    return lb + sc * np.clip(r.x, 0, 1), hist
