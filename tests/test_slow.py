"""Longer check at Level 2 (about three minutes on one core, dominated by JIT compilation).

Run with ``pytest --slow`` (or ``VARSENS_SLOW=1 pytest``)."""
import numpy as np
import pytest

pytestmark = pytest.mark.slow


def test_microgrid_gradients_agree_with_central_fd():
    """Objective and constraint gradients of the Level-2 problem: event-aware VE vs central FD (3 scenarios, 6 decisions)."""
    from varsens.cases import MG_U0, microgrid_problem
    prob = microgrid_problem()
    u = np.array(MG_U0, float)
    _, gJ, _, gc, _ = prob.evaluate(u, "ve")
    n_sens = prob.n_sens_sims
    _, gJf, _, gcf, _ = prob.evaluate(u, "fd")
    G, F = np.vstack([gJ, gc]), np.vstack([gJf, gcf])
    err = np.linalg.norm(G - F, axis=1) / (np.linalg.norm(F, axis=1) + 1e-12)
    assert err.max() < 1e-3, err
    assert n_sens == 3                                    # one sensitivity run per scenario for all 6 decisions
    assert prob.n_sims - 3 >= 2 * 6 * 3                   # central FD needs 2 runs per decision and scenario
