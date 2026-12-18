"""The optimizers on a problem with a known solution:  min (u0-0.9)^2 + (u1-0.8)^2  s.t.  u0 + u1 <= 1.

The solution is the projection of (0.9, 0.8) on the constraint line, u* = (0.55, 0.45), with J* = 0.245."""
import numpy as np
import pytest

from varsens.opt.trsqp import cobyla, de, slsqp, trsqp

U_STAR = np.array([0.55, 0.45])
J_STAR = 0.245


class Toy:
    lb = np.zeros(2)
    ub = np.ones(2)

    def __init__(self):
        self.n_sims = 0
        self.n_sens_sims = 0

    def evaluate(self, u, grad="ve"):
        u = np.asarray(u, float)
        self.n_sims += 1
        J = (u[0] - 0.9) ** 2 + (u[1] - 0.8) ** 2
        c = np.array([u[0] + u[1] - 1.0])
        if grad is None:
            return J, None, c, None, {}
        self.n_sens_sims += 1
        gJ = 2.0 * (u - np.array([0.9, 0.8]))
        gc = np.array([[1.0, 1.0]])
        return J, gJ, c, gc, {}


def test_trust_region_sqp_finds_the_constrained_minimum():
    prob = Toy()
    u, hist = trsqp(prob, np.array([0.1, 0.1]), grad="ve", verbose=False)
    np.testing.assert_allclose(u, U_STAR, atol=2e-3)
    assert hist[-1]["J"] == pytest.approx(J_STAR, abs=1e-3)
    assert hist[-1]["viol"] < 1e-3
    assert hist[-1]["sims"] == prob.n_sims                     # the history counts every simulation


def test_slsqp_driven_by_the_same_gradients():
    prob = Toy()
    u, hist = slsqp(prob, np.array([0.9, 0.9]), grad="ve", verbose=False)
    np.testing.assert_allclose(u, U_STAR, atol=1e-4)
    assert hist[-1]["viol"] < 1e-6


def test_derivative_free_baselines_get_close():
    u, _ = cobyla(Toy(), np.array([0.1, 0.1]), maxfun=300, verbose=False)
    np.testing.assert_allclose(u, U_STAR, atol=5e-2)
    u, hist = de(Toy(), maxevals=600, seed=0)
    assert np.all(u >= 0) and np.all(u <= 1)
    assert min(h["J"] for h in hist if h["viol"] <= 1e-2) < J_STAR + 5e-2


def test_bounds_are_respected():
    class Shifted(Toy):
        def evaluate(self, u, grad="ve"):                     # unconstrained optimum outside the box
            J, gJ, c, gc, v = super().evaluate(u, grad)
            return J + 5.0 * u[0], (None if gJ is None else gJ + np.array([5.0, 0.0])), c, gc, v
    u, _ = trsqp(Shifted(), np.array([0.5, 0.5]), grad="ve", verbose=False)
    assert np.all(u >= -1e-12) and np.all(u <= 1 + 1e-12)
    assert u[0] == pytest.approx(0.0, abs=1e-6)
