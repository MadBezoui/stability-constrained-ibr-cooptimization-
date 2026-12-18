"""Stability indicators: smoothing bounds and the chain rule that turns trajectory sensitivities into gradients."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from varsens.metrics import (evaluate, freq_nadir_hz, freq_zenith_hz, integral_sq, rocof_max, smax, smin,
                             window_max, window_min)


@pytest.mark.parametrize("kappa", [50.0, 200.0, 1000.0])
def test_log_sum_exp_bounds(kappa):
    """max(z) <= smax(z) <= max(z) + ln(n)/kappa, and the mirrored statement for smin."""
    rng = np.random.default_rng(0)
    for n in (5, 100, 1500):
        z = jnp.asarray(rng.normal(size=n))
        up = float(smax(z, kappa))
        lo = float(smin(z, kappa))
        assert float(z.max()) <= up <= float(z.max()) + np.log(n) / kappa + 1e-12
        assert float(z.min()) - np.log(n) / kappa - 1e-12 <= lo <= float(z.min())


def test_smax_is_stable_for_large_values():
    z = jnp.array([1e3, 1e3 + 1.0, -1e3])
    assert np.isfinite(float(smax(z, 400.0)))
    assert abs(float(smax(z, 400.0)) - (1e3 + 1.0)) < 1e-2


def _frequency_ramp(a=0.01, T=2.0, h=2e-3):
    t = np.arange(0, T + h / 2, h)
    w = 1.0 + a * t                                 # per-unit speed, linear ramp
    X = np.stack([np.zeros_like(t), w], 1)
    Y = np.zeros((len(t), 1))
    return t, X, Y, h


def test_rocof_of_a_frequency_ramp():
    a = 0.01
    t, X, Y, h = _frequency_ramp(a)
    m = rocof_max(lambda X, Y, p: X[:, 1], window=0.1, h=h, kappa=2000.0)
    val = float(m(jnp.asarray(t), jnp.asarray(X), jnp.asarray(Y), jnp.zeros(1)))
    assert val == pytest.approx(50.0 * a, abs=np.log(len(t)) / 2000.0)


def test_nadir_zenith_and_windows():
    t, X, Y, h = _frequency_ramp()
    X[:, 1] = 1.0 + 0.004 * np.sin(2 * np.pi * 0.5 * t)
    tj, Xj, Yj, p = jnp.asarray(t), jnp.asarray(X), jnp.asarray(Y), jnp.zeros(1)
    w = lambda X, Y, p: X[:, 1]
    kap = 4000.0
    tol = np.log(len(t)) / kap
    assert float(freq_nadir_hz(w, kappa=kap)(tj, Xj, Yj, p)) == pytest.approx(50 * X[:, 1].min(), abs=tol)
    assert float(freq_zenith_hz(w, kappa=kap)(tj, Xj, Yj, p)) == pytest.approx(50 * X[:, 1].max(), abs=tol)
    # nadir after t0 ignores the earlier part of the record
    late = t >= 1.0
    assert float(freq_nadir_hz(w, kappa=kap, t0=1.0)(tj, Xj, Yj, p)) == pytest.approx(50 * X[late, 1].min(), abs=tol)
    # windows may depend on the parameters (fault-clearing time)
    lo, hi = (lambda p: 0.5), (lambda p: 1.0)
    inside = (t >= 0.5) & (t <= 1.0)
    assert float(window_min(w, lo, hi, kappa=kap)(tj, Xj, Yj, p)) == pytest.approx(X[inside, 1].min(), abs=tol)
    assert float(window_max(w, lo, hi, kappa=kap)(tj, Xj, Yj, p)) == pytest.approx(X[inside, 1].max(), abs=tol)


def test_integral_of_a_square():
    t = np.linspace(0.0, 2.0, 1001)
    X = np.stack([3.0 * np.ones_like(t)], 1)
    val = float(integral_sq(lambda X, Y, p: X[:, 0])(jnp.asarray(t), jnp.asarray(X), jnp.zeros((len(t), 1)), jnp.zeros(1)))
    assert val == pytest.approx(9.0 * 2.0, rel=1e-12)


def test_chain_rule_reproduces_the_total_derivative():
    """For a synthetic trajectory x(t; p), y(t; p) with known sensitivities, ``evaluate`` returns the same gradient
    as differentiating the composed function p -> metric(t, x(p), y(p), p) directly."""
    t = jnp.linspace(0.0, 1.0, 201)

    def traj(p):
        X = jnp.stack([p[0] * t + p[2], p[1] * t ** 2 + jnp.sin(p[0]) * t], 1)
        Y = jnp.stack([p[0] + p[1] * t + 0.5 * p[0] * p[1]], 1)
        return X, Y

    def metric(t, X, Y, p):
        s = X[:, 0] + 2.0 * X[:, 1] - Y[:, 0] + p[2]            # explicit dependence on p[2] as well
        return jnp.trapezoid(s ** 2 + jnp.cos(p[1]) * s, t)

    p = jnp.array([0.7, -0.3, 0.2])
    sens_idx = [0, 1, 2]
    X, Y = traj(p)
    Jx = jax.jacobian(lambda q: traj(q)[0])(p)                  # (N, nx, np)
    Jy = jax.jacobian(lambda q: traj(q)[1])(p)
    tr = SimpleNamespace(t=np.asarray(t), x=np.asarray(X), y=np.asarray(Y),
                         Sx=np.asarray(Jx)[:, :, sens_idx], Sy=np.asarray(Jy)[:, :, sens_idx])
    vals, grads = evaluate({"m": metric}, tr, np.asarray(p), sens_idx=sens_idx)
    ref = jax.grad(lambda q: metric(t, *traj(q), q))(p)
    assert vals["m"] == pytest.approx(float(metric(t, X, Y, p)), rel=1e-12)
    np.testing.assert_allclose(grads["m"], np.asarray(ref), rtol=1e-10, atol=1e-12)

    # selecting a subset of the parameters returns the matching components
    sub = [2, 0]
    tr_sub = SimpleNamespace(t=tr.t, x=tr.x, y=tr.y, Sx=tr.Sx[:, :, sub], Sy=tr.Sy[:, :, sub])
    _, g_sub = evaluate({"m": metric}, tr_sub, np.asarray(p), sens_idx=sub)
    np.testing.assert_allclose(g_sub["m"], np.asarray(ref)[sub], rtol=1e-10, atol=1e-12)
