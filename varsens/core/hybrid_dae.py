"""Hybrid index-1 DAE description and event-aware trajectory-sensitivity integrator.

The model is

    x' = f(x, y, p, z)          (differential states)
    0  = g(x, y, p, z)          (algebraic network / controller equations)
    z+ = h(z-, e)               (discrete mode update at events)

Events are either *time events* whose instant tau_e(p) may depend on the
parameters (e.g. fault-clearing time), or *state events* triggered when a
switching function s_k(x, y, p, z) changes sign (e.g. converter current limit).

Time stepping uses the trapezoidal rule on a fixed global grid with event
instants inserted as extra break points.  Sensitivities S = d[x;y]/dp are the
exact derivatives of the *discrete* trajectory: each step is differentiated
with the implicit-function theorem (no differentiation through Newton), and
the dependence of step lengths on event instants is carried explicitly.  At an
event instant tau this reproduces, in the limit h -> 0, the classical
saltation-matrix jump condition

    S_x(tau+) = S_x(tau-) + (f(tau-) - f(tau+)) * dtau/dp,
    dtau/dp   = -(s_x S_x + s_y S_y + s_p) / (ds/dt)          (state events),

and for algebraic variables the consistent re-initialisation
S_y(tau+) = -g_y^{-1}(g_x S_x(tau+) + g_p) in the new mode.

Setting ``event_aware=False`` drops every dtau/dp term (all event instants are
treated as parameter-independent), which is the "continuous sensitivity"
ablation used to isolate the effect of the event terms.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

jax.config.update("jax_enable_x64", True)

Mode = tuple


@dataclass
class Surface:
    """State-event switching surface.  Mode bit ``bit`` should equal (s > 0)."""
    name: str
    bit: int
    fn: Callable  # fn(x, y, p, mode) -> scalar


@dataclass
class TimeEvent:
    """Time event at tau(p); ``update`` maps the mode tuple to the new mode."""
    name: str
    tau: Callable  # tau(p) -> scalar (jax-differentiable)
    update: Callable  # update(mode) -> mode


@dataclass
class Scenario:
    name: str
    events: Sequence[TimeEvent]
    T: float
    mode0: Mode | None = None


class HybridModel:
    """Base class.  Subclasses define nx, ny, pnames, p0, f, g, surfaces, mode0."""
    nx: int
    ny: int
    pnames: list
    p0: np.ndarray
    surfaces: list
    mode0: Mode
    xnames: list
    ynames: list

    def f(self, x, y, p, mode):
        raise NotImplementedError

    def g(self, x, y, p, mode):
        raise NotImplementedError

    def guess(self, p):
        raise NotImplementedError

    def pidx(self, name):
        return self.pnames.index(name)

    def with_params(self, **kw):
        p = np.array(self.p0, dtype=float)
        for k, v in kw.items():
            p[self.pidx(k)] = v
        return p


@dataclass
class Trajectory:
    t: np.ndarray            # regular grid times (N,)
    x: np.ndarray            # (N, nx)
    y: np.ndarray            # (N, ny)
    Sx: np.ndarray | None    # (N, nx, k)
    Sy: np.ndarray | None    # (N, ny, k)
    modes: list              # mode at each grid point (after the point)
    events: list             # list of dicts (t, name, dtau, mode)
    n_steps: int = 0
    n_newton: int = 0
    ok: bool = True
    msg: str = ""
    sens_idx: Sequence[int] | None = None


class Simulator:
    """Event-aware trapezoidal integrator with forward trajectory sensitivities."""

    def __init__(self, model: HybridModel, newton_tol=1e-10, max_newton=30, hold_cycles=False,
                 ev_xtol=1e-13, ev_rtol=1e-14, surf_tol=None):
        self.m = model
        self.tol = newton_tol
        self.maxit = max_newton
        # event location (Brent on the step length) and detection tolerances
        self.ev_xtol, self.ev_rtol = ev_xtol, ev_rtol
        self.surf_tol = SURF_TOL if surf_tol is None else surf_tol
        # If re-initialisation at an event instant cycles (a bit toggles back to a mode already
        # visited, i.e. no consistent mode exists), hold that bit at 1 (limit engaged) until the next
        # grid point, where it is re-evaluated: a sampled limiter.  No effect on runs without cycles.
        self.hold_cycles = hold_cycles
        self._cache = {}

    # ------------------------------------------------------------------ jit helpers
    def _fns(self, mode):
        """Jitted kernels for a mode.  Models with ``traced_modes = True`` receive the mode as a
        traced integer array (one compilation for all modes); otherwise the mode is static."""
        traced = getattr(self.m, "traced_modes", False)
        if not hasattr(self, "_kern"):
            self._kern = self._build(traced)
        key = mode
        if key in self._cache:
            return self._cache[key]
        K = self._kern
        mv = jnp.asarray(mode, dtype=jnp.int32) if traced else mode
        from functools import partial
        fns = {k: (partial(v, mv=mv) if callable(v) else v) for k, v in K.items() if k != "sgrads"}
        fns["sgrads"] = [partial(gk, mv=mv) for gk in K["sgrads"]]
        self._cache[key] = fns
        return fns

    def _build(self, traced):
        m = self.m
        nx, ny = m.nx, m.ny
        tol, maxit = self.tol, self.maxit
        jit = (lambda fn: jax.jit(fn)) if traced else (lambda fn: jax.jit(fn, static_argnames="mv"))

        def f(x, y, p, mv):
            return m.f(x, y, p, mv)

        def g(x, y, p, mv):
            return m.g(x, y, p, mv)

        def resid(w, xn, yn, p, h, mv):
            x, y = w[:nx], w[nx:]
            fx0 = f(xn, yn, p, mv)
            return jnp.concatenate([x - xn - 0.5 * h * (fx0 + f(x, y, p, mv)), g(x, y, p, mv)])

        Rw = jax.jacfwd(resid, argnums=0)

        def newton(w0, xn, yn, p, h, mv):
            def cond(c):
                w, it, err = c
                return jnp.logical_and(err > tol, it < maxit)

            def body(c):
                w, it, err = c
                dw = jnp.linalg.solve(Rw(w, xn, yn, p, h, mv), resid(w, xn, yn, p, h, mv))
                w = w - dw
                err = jnp.max(jnp.abs(resid(w, xn, yn, p, h, mv)))
                return (w, it + 1, err)

            err0 = jnp.max(jnp.abs(resid(w0, xn, yn, p, h, mv)))
            return jax.lax.while_loop(cond, body, (w0, 0, err0))

        def step(xn, yn, p, h, mv):
            w0 = jnp.concatenate([xn + h * f(xn, yn, p, mv), yn])
            w, it, err = newton(w0, xn, yn, p, h, mv)
            return w[:nx], w[nx:], it, err

        def step_sens(xn, yn, p, h, Sxn, Syn, Psel, mv):
            w0 = jnp.concatenate([xn + h * f(xn, yn, p, mv), yn])
            w, it, err = newton(w0, xn, yn, p, h, mv)
            J = Rw(w, xn, yn, p, h, mv)
            Rxn = jax.jacfwd(resid, argnums=1)(w, xn, yn, p, h, mv)
            Ryn = jax.jacfwd(resid, argnums=2)(w, xn, yn, p, h, mv)
            Rp = jax.jacfwd(resid, argnums=3)(w, xn, yn, p, h, mv) @ Psel
            Rh = jax.jacfwd(resid, argnums=4)(w, xn, yn, p, h, mv)
            rhs = Rxn @ Sxn + Ryn @ Syn + Rp
            G = -jnp.linalg.solve(J, rhs)
            Wh = -jnp.linalg.solve(J, Rh)
            return w[:nx], w[nx:], it, err, G, Wh

        def gy_newton(x, y0, p, mv):
            gy = jax.jacfwd(g, argnums=1)

            def cond(c):
                y, it, err = c
                return jnp.logical_and(err > tol, it < 4 * maxit)

            alphas = jnp.array([1.0, 0.5, 0.25, 0.1, 0.03])

            def body(c):
                y, it, err = c
                dy = jnp.linalg.solve(gy(x, y, p, mv), g(x, y, p, mv))
                # backtracking: pick the step length with the smallest residual
                errs = jax.vmap(lambda a: jnp.max(jnp.abs(g(x, y - a * dy, p, mv))))(alphas)
                errs = jnp.where(jnp.isfinite(errs), errs, jnp.inf)
                a = alphas[jnp.argmin(errs)]
                y = y - a * dy
                return (y, it + 1, jnp.min(errs))

            return jax.lax.while_loop(cond, body, (y0, 0, jnp.max(jnp.abs(g(x, y0, p, mv)))))

        def reinit(x, y0, p, mv):
            y, it, err = gy_newton(x, y0, p, mv)
            return y, err

        def reinit_sens(x, y0, p, Sx, Psel, mv):
            y, it, err = gy_newton(x, y0, p, mv)
            gx = jax.jacfwd(g, argnums=0)(x, y, p, mv)
            gy = jax.jacfwd(g, argnums=1)(x, y, p, mv)
            gp = jax.jacfwd(g, argnums=2)(x, y, p, mv) @ Psel
            Sy = -jnp.linalg.solve(gy, gx @ Sx + gp)
            return y, err, Sy

        surfs = m.surfaces

        def svals(x, y, p, mv):
            if not surfs:
                return jnp.zeros((0,))
            return jnp.stack([s.fn(x, y, p, mv) for s in surfs])

        def sgrad_k(k):
            def fn(x, y, p, mv):
                return surfs[k].fn(x, y, p, mv)
            gfn = jax.grad(fn, argnums=(0, 1, 2))
            return jit(lambda x, y, p, mv: gfn(x, y, p, mv))

        def F(w, p, mv):
            return jnp.concatenate([f(w[:nx], w[nx:], p, mv), g(w[:nx], w[nx:], p, mv)])

        def equilibrium(w0, p, mv):
            JF = jax.jacfwd(F, argnums=0)

            def cond(c):
                w, it, err = c
                return jnp.logical_and(err > tol, it < 60)

            def body(c):
                w, it, err = c
                w = w - jnp.linalg.solve(JF(w, p, mv), F(w, p, mv))
                return (w, it + 1, jnp.max(jnp.abs(F(w, p, mv))))

            return jax.lax.while_loop(cond, body, (w0, 0, jnp.max(jnp.abs(F(w0, p, mv)))))

        def equilibrium_sens(w, p, Psel, mv):
            JF = jax.jacfwd(F, argnums=0)(w, p, mv)
            Fp = jax.jacfwd(F, argnums=1)(w, p, mv) @ Psel
            return -jnp.linalg.solve(JF, Fp)

        def jac_full(x, y, p, mv):
            return (jax.jacfwd(f, 0)(x, y, p, mv), jax.jacfwd(f, 1)(x, y, p, mv),
                    jax.jacfwd(g, 0)(x, y, p, mv), jax.jacfwd(g, 1)(x, y, p, mv))

        return dict(step=jit(step), step_sens=jit(step_sens), reinit=jit(reinit),
                    reinit_sens=jit(reinit_sens), svals=jit(svals),
                    sgrads=[sgrad_k(k) for k in range(len(surfs))],
                    equilibrium=jit(equilibrium), equilibrium_sens=jit(equilibrium_sens),
                    f=jit(f), g=jit(g), jac=jit(jac_full))

    # ------------------------------------------------------------------ equilibrium
    def equilibrium(self, p, mode=None, sens_idx=None, guess=None):
        m = self.m
        mode = m.mode0 if mode is None else mode
        fn = self._fns(mode)
        p = jnp.asarray(p, dtype=float)
        x0, y0 = m.guess(np.asarray(p)) if guess is None else guess
        w, it, err = fn["equilibrium"](jnp.concatenate([jnp.asarray(x0), jnp.asarray(y0)]), p)
        if not np.isfinite(float(err)) or float(err) > 1e-8:
            raise RuntimeError(f"equilibrium failed (residual {float(err):.2e})")
        x, y = w[: m.nx], w[m.nx:]
        if sens_idx is None:
            return x, y, None, None
        Psel = self._psel(sens_idx)
        S = fn["equilibrium_sens"](w, p, Psel)
        return x, y, S[: m.nx], S[m.nx:]

    def _psel(self, sens_idx):
        n = len(self.m.pnames)
        P = np.zeros((n, len(sens_idx)))
        for j, i in enumerate(sens_idx):
            P[i, j] = 1.0
        return jnp.asarray(P)

    # ------------------------------------------------------------------ simulate
    def simulate(self, p, scenario: Scenario, h=2e-3, sens_idx=None, event_aware=True,
                 init=None, max_cascade=6, max_events=400):
        m = self.m
        p = jnp.asarray(p, dtype=float)
        sens = sens_idx is not None
        k = len(sens_idx) if sens else 0
        Psel = self._psel(sens_idx) if sens else None
        mode = tuple(scenario.mode0 if scenario.mode0 is not None else m.mode0)

        if init is None:
            x, y, Sx, Sy = self.equilibrium(p, mode, sens_idx)
        else:
            x, y, Sx, Sy = init
        dt_cur = np.zeros(k)  # d t_current / dp

        # time events
        evs = []
        for ev in scenario.events:
            tau = float(ev.tau(p))
            if sens and event_aware:
                dtau = np.asarray(jax.grad(ev.tau)(p)) @ np.asarray(Psel)
            else:
                dtau = np.zeros(k)
            evs.append((tau, dtau, ev))
        evs.sort(key=lambda e: e[0])

        N = int(round(scenario.T / h))
        tgrid = np.arange(N + 1) * h
        X = np.zeros((N + 1, m.nx)); Y = np.zeros((N + 1, m.ny))
        SX = np.zeros((N + 1, m.nx, k)) if sens else None
        SY = np.zeros((N + 1, m.ny, k)) if sens else None
        modes = [None] * (N + 1)
        X[0], Y[0] = np.asarray(x), np.asarray(y)
        if sens:
            SX[0], SY[0] = np.asarray(Sx), np.asarray(Sy)
        modes[0] = mode
        events_log = []
        traj = Trajectory(tgrid, X, Y, SX, SY, modes, events_log, sens_idx=sens_idx)

        held = set()  # surfaces whose bit is held until the next grid point (see hold_cycles)

        def cascade(x, y, Sx, Sy, mode, t, dtv, why):
            """Re-initialise algebraics in ``mode`` and resolve instantaneous mode cascades."""
            y_pre = y
            seen = {tuple(mode)}
            released = False
            for _ in range(max_cascade + (2 * len(m.surfaces) if self.hold_cycles else 0)):
                fn = self._fns(mode)
                starts = [y, y_pre, jnp.asarray(m.guess(np.asarray(p))[1])]
                for y_start in starts:
                    if sens:
                        y_new, err, Sy = fn["reinit_sens"](x, y_start, p, Sx, Psel)
                    else:
                        y_new, err = fn["reinit"](x, y_start, p)
                    if np.isfinite(float(err)) and float(err) <= 1e-7:
                        break
                else:
                    rb = getattr(m, "release_bits", ())
                    if rb and not released and any(mode[b] for b in rb):
                        # no consistent algebraic point with the current limiter bits (e.g. after a topology
                        # change): release every converter limit once and let the cascade re-engage the
                        # limits that are needed
                        released = True
                        mode = tuple(0 if i in rb else v for i, v in enumerate(mode))
                        seen.add(tuple(mode))
                        events_log.append(dict(t=t, name="limits_released", dtau=dtv.copy(), mode=mode,
                                               kind="cascade"))
                        continue
                    raise RuntimeError(f"re-initialisation failed at t={t:.4f} ({why})")
                y = y_new
                if not m.surfaces:
                    return y, Sy, mode
                s = np.asarray(fn["svals"](x, y, p))
                bad = [i for i in _mismatch(m.surfaces, s, mode, self.surf_tol) if i not in held]
                if not bad:
                    return y, Sy, mode
                i = bad[0]
                sf = m.surfaces[i]
                new_mode = _set_bit(mode, sf.bit, 1 - mode[sf.bit])
                if self.hold_cycles and tuple(new_mode) in seen:
                    held.add(i)
                    events_log.append(dict(t=t, name=sf.name + "_hold", dtau=dtv.copy(), mode=mode, kind="hold"))
                    if mode[sf.bit] == 1:
                        continue          # keep the limit engaged; y is already consistent with mode
                    new_mode = _set_bit(mode, sf.bit, 1)
                mode = new_mode
                seen.add(tuple(mode))
                events_log.append(dict(t=t, name=sf.name + ("_on" if mode[sf.bit] else "_off"),
                                       dtau=dtv.copy(), mode=mode, kind="cascade"))
            raise RuntimeError("mode cascade did not settle (chattering)")

        t = 0.0
        ig = 1  # next grid index
        ie = 0  # next time event
        n_steps = 0
        n_newton = 0
        try:
            while ig <= N:
                t_grid = tgrid[ig]
                if ie < len(evs) and evs[ie][0] <= t_grid + 1e-12:
                    t_tgt, dt_tgt, kind = evs[ie][0], evs[ie][1], "time"
                else:
                    t_tgt, dt_tgt, kind = t_grid, np.zeros(k), "grid"
                hstep = t_tgt - t
                fn = self._fns(mode)
                if hstep > 1e-11:
                    if sens:
                        x1, y1, it, err, G, Wh = fn["step_sens"](x, y, p, hstep, Sx, Sy, Psel)
                    else:
                        x1, y1, it, err = fn["step"](x, y, p, hstep)
                    n_steps += 1; n_newton += int(it)
                    if not np.isfinite(float(err)) or float(err) > 1e-6:
                        raise RuntimeError(f"Newton failed at t={t:.4f}")
                    # state-event detection
                    hit = None
                    if m.surfaces:
                        s1 = np.asarray(fn["svals"](x1, y1, p))
                        bad = [i for i in _mismatch(m.surfaces, s1, mode, self.surf_tol) if i not in held]
                        if bad:
                            hit = self._locate(fn, x, y, p, hstep, bad)
                    if hit is not None:
                        i_s, hstar = hit
                        sf = m.surfaces[i_s]
                        if sens:
                            x1, y1, it, err, G, Wh = fn["step_sens"](x, y, p, hstar, Sx, Sy, Psel)
                            G, Wh = np.asarray(G), np.asarray(Wh)
                            if event_aware:
                                sx, sy, sp = fn["sgrads"][i_s](x1, y1, p)
                                sw = np.concatenate([np.asarray(sx), np.asarray(sy)])
                                sp = np.asarray(sp) @ np.asarray(Psel)
                                denom = sw @ Wh
                                dtau = dt_cur - (sw @ G + sp) / denom
                            else:
                                dtau = np.zeros(k)
                            Sw = G + np.outer(Wh, dtau - dt_cur)
                            Sx, Sy = Sw[: m.nx], Sw[m.nx:]
                        else:
                            x1, y1, it, err = fn["step"](x, y, p, hstar)
                            dtau = np.zeros(k)
                        n_steps += 1
                        t = t + hstar
                        dt_cur = dtau
                        x, y = x1, y1
                        mode = _set_bit(mode, sf.bit, 1 - mode[sf.bit])
                        events_log.append(dict(t=t, name=sf.name + ("_on" if mode[sf.bit] else "_off"),
                                               dtau=np.array(dtau), mode=mode, kind="state"))
                        if len(events_log) > max_events:
                            raise RuntimeError(f"more than {max_events} events (mode chattering) at t={t:.4f}")
                        y, Sy, mode = cascade(x, y, Sx, Sy, mode, t, dt_cur, sf.name)
                        continue
                    if sens:
                        G, Wh = np.asarray(G), np.asarray(Wh)
                        Sw = G + np.outer(Wh, dt_tgt - dt_cur)
                        Sx, Sy = Sw[: m.nx], Sw[m.nx:]
                    x, y = x1, y1
                elif sens and np.any(dt_tgt != dt_cur):
                    # zero-length step between an event instant tau(p) and a fixed grid point
                    # that coincide: x(t_grid) = x(tau) + f(tau+) (t_grid - tau)
                    fx = np.asarray(fn["f"](x, y, p))
                    Sx = np.asarray(Sx) + np.outer(fx, dt_tgt - dt_cur)
                    y, _, Sy = fn["reinit_sens"](x, y, p, Sx, Psel)
                t = t_tgt
                dt_cur = dt_tgt
                if kind == "time":
                    ev = evs[ie][2]
                    ie += 1
                    mode = tuple(ev.update(mode))
                    events_log.append(dict(t=t, name=ev.name, dtau=np.array(dt_tgt), mode=mode, kind="time"))
                    y, Sy, mode = cascade(x, y, Sx, Sy, mode, t, dt_cur, ev.name)
                    if abs(t - t_grid) < 1e-12:
                        # event exactly on a grid point: record post-event state there
                        pass
                    continue
                if held:
                    held.clear()
                    s_g = np.asarray(self._fns(mode)["svals"](x, y, p))
                    if _mismatch(m.surfaces, s_g, mode, self.surf_tol):
                        y, Sy, mode = cascade(x, y, Sx, Sy, mode, t, dt_cur, "hold_release")
                X[ig], Y[ig] = np.asarray(x), np.asarray(y)
                if sens:
                    SX[ig], SY[ig] = np.asarray(Sx), np.asarray(Sy)
                modes[ig] = mode
                ig += 1
        except RuntimeError as e:
            traj.ok = False
            traj.msg = str(e)
            # truncate
            traj.t, traj.x, traj.y = tgrid[:ig], X[:ig], Y[:ig]
            if sens:
                traj.Sx, traj.Sy = SX[:ig], SY[:ig]
            traj.modes = modes[:ig]
        traj.n_steps, traj.n_newton = n_steps, n_newton
        return traj

    def _locate(self, fn, x, y, p, h, bad):
        """Find the earliest crossing among the mismatched surfaces within (0, h]."""
        best = None
        for i in bad:
            def phi(hh, i=i):
                if hh <= 0.0:
                    return float(fn["svals"](x, y, p)[i])
                x1, y1, _, _ = fn["step"](x, y, p, hh)
                return float(fn["svals"](x1, y1, p)[i])
            a, b = 0.0, h
            fa, fb = phi(a), phi(b)
            if fa == 0.0 or np.sign(fa) == np.sign(fb):
                # grazing / numerical noise: event at end of step
                hs = h
            else:
                hs = brentq(phi, a, b, xtol=self.ev_xtol, rtol=self.ev_rtol, maxiter=200)
            if best is None or hs < best[1]:
                best = (i, hs)
        return best


def _set_bit(mode, bit, val):
    mode = list(mode)
    mode[bit] = int(val)
    return tuple(mode)


SURF_TOL = 1e-10


def _mismatch(surfaces, s, mode, tol=SURF_TOL):
    """Surfaces whose sign disagrees with the mode bit by more than ``tol``."""
    out = []
    for i, sf in enumerate(surfaces):
        on = bool(mode[sf.bit])
        if (not on and s[i] > tol) or (on and s[i] < -tol):
            out.append(i)
    return out
