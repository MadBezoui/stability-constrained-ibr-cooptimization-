"""A scalar system with a switched source: closed-form one-sided derivatives at an event on a grid point.

    x' = a x + y,   0 = y - b(mode),   b = b0 (before t_f), bm (from t_f), bp (from t_f + t_c)

The clearing instant t_f + t_c is a grid point.  With c = 1 + a h / 2 and d = 1 - a h / 2, the trapezoidal solution has

    d x_m / d t_c       = f-/(c d) - f+,       d x_{m+1} / d t_c       = f-/d^2 - (c/d) f+       (event before or at t_m)
    d x_m / d t_c       = 0,                   d x_{m+1} / d t_c       = (c/d) f- - f+/d^2       (event after t_m)

with f-/+ = a x_m + bm/bp.  The recursion must return the first pair, and the two derivatives at t_{m+1} differ by
(f- + f+) (a h)^2 / (4 d^2) = O(h^2).  These formulas are derived in the supplementary material (Section S1.4).
"""
import jax.numpy as jnp
import numpy as np
import pytest

from varsens.core.hybrid_dae import HybridModel, Scenario, Simulator, TimeEvent, _set_bit

T_CLEAR = 0.5  # = t_f + t_c


class ScalarSwitch(HybridModel):
    nx, ny = 1, 1
    xnames, ynames = ["x"], ["y"]
    mode0 = (0,)

    def __init__(self):
        self.pnames = ["a", "b0", "bm", "bp", "t_f", "t_c"]
        self.p0 = np.array([-1.7, 0.3, 0.8, -0.5, 0.23, 0.27])
        self.surfaces = []

    def f(self, x, y, p, mode):
        return jnp.stack([p[0] * x[0] + y[0]])

    def g(self, x, y, p, mode):
        m = mode[0]
        b = p[1] + (p[2] - p[1]) * (m >= 1) + (p[3] - p[2]) * (m >= 2)
        return jnp.stack([y[0] - b])

    def guess(self, p):
        return np.array([0.0]), np.array([0.0])

    def scenario(self, T=1.0):
        return Scenario("switch", [TimeEvent("on", lambda p: p[4], lambda m: _set_bit(m, 0, 1)),
                                   TimeEvent("clear", lambda p: p[4] + p[5], lambda m: _set_bit(m, 0, 2))], T)


@pytest.fixture(scope="module")
def toy():
    m = ScalarSwitch()
    return dict(model=m, sim=Simulator(m), p=m.p0.copy(), sc=m.scenario())


def closed_forms(p, h, x_m):
    a = p[0]
    c, d = 1 + a * h / 2, 1 - a * h / 2
    fm, fp = a * x_m + p[2], a * x_m + p[3]
    left = (fm / (c * d) - fp, fm / d ** 2 - c / d * fp)
    right = (0.0, c / d * fm - fp / d ** 2)
    return left, right, (fm + fp) * (a * h) ** 2 / (4 * d ** 2)


def one_sided_fd(toy, h, eps=1e-7):
    sim, p, sc = toy["sim"], toy["p"], toy["sc"]
    x = lambda tc: sim.simulate(np.r_[p[:5], tc], sc, h=h).x[:, 0]
    x0 = x(p[5])
    return (x0 - x(p[5] - eps)) / eps, (x(p[5] + eps) - x0) / eps  # event moved before / after the grid point


@pytest.mark.parametrize("h", [0.1, 0.05])
def test_recursion_returns_the_left_branch(toy, h):
    tr = toy["sim"].simulate(toy["p"], toy["sc"], h=h, sens_idx=[5])
    assert tr.ok
    k = int(round(T_CLEAR / h))
    assert abs(tr.t[k] - T_CLEAR) < 1e-12
    left, right, gap = closed_forms(toy["p"], h, tr.x[k, 0])
    S = tr.Sx[:, 0, 0]
    assert abs(S[k] - left[0]) < 1e-9 and abs(S[k + 1] - left[1]) < 1e-9
    assert abs((S[k + 1] - right[1]) - gap) < 1e-9
    assert abs(tr.Sy[k + 1, 0, 0]) < 1e-12  # y = bp after clearing: no sensitivity to t_c


@pytest.mark.parametrize("h", [0.1, 0.05])
def test_closed_forms_match_finite_differences_on_both_sides(toy, h):
    tr = toy["sim"].simulate(toy["p"], toy["sc"], h=h, sens_idx=[5])
    k = int(round(T_CLEAR / h))
    left, right, _ = closed_forms(toy["p"], h, tr.x[k, 0])
    back, fwd = one_sided_fd(toy, h)
    assert abs(back[k] - left[0]) < 1e-5 and abs(back[k + 1] - left[1]) < 1e-5
    assert abs(fwd[k] - right[0]) < 1e-5 and abs(fwd[k + 1] - right[1]) < 1e-5


def test_one_sided_derivatives_differ_by_order_h_squared(toy):
    gaps = []
    for h in [0.1, 0.05, 0.025]:
        tr = toy["sim"].simulate(toy["p"], toy["sc"], h=h, sens_idx=[5])
        k = int(round(T_CLEAR / h))
        _, fwd = one_sided_fd(toy, h)
        gaps.append(abs(tr.Sx[k + 1, 0, 0] - fwd[k + 1]))
    assert 3.5 < gaps[0] / gaps[1] < 4.5 and 3.5 < gaps[1] / gaps[2] < 4.5
