"""Stability indicators and their gradients via trajectory sensitivities.

Every indicator is a JAX function m(t, X, Y, p) of the sampled trajectory on the fixed time grid.
Its total derivative with respect to the selected parameters is obtained by the chain rule

    dm/dp = sum_k (dm/dX_k) S_x,k + (dm/dY_k) S_y,k + dm/dp,

so a single sensitivity-augmented simulation yields gradients of all indicators at once.
Non-smooth max/min operators are replaced by log-sum-exp smoothing.
"""
import jax
import jax.numpy as jnp
import numpy as np

F0 = 50.0


def smax(z, kappa):
    m = jnp.max(z)
    return m + jnp.log(jnp.sum(jnp.exp(kappa * (z - m)))) / kappa


def smin(z, kappa):
    return -smax(-z, kappa)


def evaluate(metrics: dict, traj, p, sens_idx=None):
    """Evaluate a dict of metric functions; return values and (optionally) gradients."""
    t = jnp.asarray(traj.t); X = jnp.asarray(traj.x); Y = jnp.asarray(traj.y)
    p = jnp.asarray(p)
    vals, grads = {}, {}
    for name, fn in metrics.items():
        v = float(fn(t, X, Y, p))
        vals[name] = v
        if sens_idx is not None and traj.Sx is not None:
            gX, gY, gp = jax.grad(fn, argnums=(1, 2, 3))(t, X, Y, p)
            g = (np.einsum("ki,kij->j", np.asarray(gX), traj.Sx)
                 + np.einsum("ki,kij->j", np.asarray(gY), traj.Sy)
                 + np.asarray(gp)[list(sens_idx)])
            grads[name] = g
    return vals, grads


# ------------------------------------------------------------------ indicator factories
def freq_nadir_hz(omega_fn, kappa=400.0, t0=0.0, f0=F0):
    """Smoothed minimum frequency (Hz) after t0."""
    def m(t, X, Y, p):
        w = omega_fn(X, Y, p)
        mask = t >= t0
        return smin(jnp.where(mask, f0 * w, 1e3), kappa)
    return m


def freq_zenith_hz(omega_fn, kappa=400.0, t0=0.0, f0=F0):
    def m(t, X, Y, p):
        w = omega_fn(X, Y, p)
        return smax(jnp.where(t >= t0, f0 * w, -1e3), kappa)
    return m


def rocof_max(omega_fn, window=0.1, h=2e-3, kappa=200.0, f0=F0):
    """Max |df/dt| (Hz/s) measured over a sliding window (relay-style RoCoF)."""
    k = int(round(window / h))

    def m(t, X, Y, p):
        f = f0 * omega_fn(X, Y, p)
        r = (f[k:] - f[:-k]) / window
        return smax(jnp.abs(r), kappa)
    return m


def integral_sq(signal_fn, ref=0.0, t0=0.0):
    """J = ∫ (s(t) - ref)^2 dt (trapezoidal)."""
    def m(t, X, Y, p):
        s = signal_fn(X, Y, p)
        e = jnp.where(t >= t0, (s - ref) ** 2, 0.0)
        return jnp.trapezoid(e, t)
    return m


def window_min(signal_fn, t_start, t_end, kappa=200.0):
    """Smoothed min of a signal over a window, the window may depend on p (e.g. fault clearing)."""
    def m(t, X, Y, p):
        s = signal_fn(X, Y, p)
        ts, te = t_start(p), t_end(p)
        mask = (t >= ts) & (t <= te)
        return smin(jnp.where(mask, s, 1e3), kappa)
    return m


def window_max(signal_fn, t_start, t_end, kappa=200.0):
    def m(t, X, Y, p):
        s = signal_fn(X, Y, p)
        mask = (t >= t_start(p)) & (t <= t_end(p))
        return smax(jnp.where(mask, s, -1e3), kappa)
    return m
