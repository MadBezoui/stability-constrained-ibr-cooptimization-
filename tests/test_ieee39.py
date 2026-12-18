"""Level 3: IEEE 39-bus with inverter-based resources.  Needs the PNNL files (``python data/fetch_data.py``);
skipped otherwise.  About half a minute on one core, mostly JIT compilation."""
from pathlib import Path

import numpy as np
import pytest

from varsens.paths import PNNL_RAW

pytestmark = pytest.mark.skipif(not Path(PNNL_RAW).exists(), reason="PNNL IEEE-39 files not downloaded (python data/fetch_data.py)")


def test_ieee39_gen_trip_runs_and_gradient_matches_fd():
    """C1 (23 % IBR) generator-trip scenario on a short horizon: the run completes and two sensitivities match FD."""
    from varsens.cases import ieee39_problem
    h = 5e-3
    prob = ieee39_problem("C1_23pct", h=h, T=2.0, with_fault=False)
    m, sim, p = prob.m, prob.sim, prob.p_base
    sc = [s for s in m.scenarios(2.0) if s.name == "gen32_trip"][0]
    sel = prob.idx[:2]
    tr = sim.simulate(p, sc, h=h, sens_idx=sel)
    assert tr.ok
    f = 60.0 * np.asarray(m.coi_omega(tr.x, tr.y, p))
    assert 58.5 < f.min() < 60.0                           # the trip lowers the frequency, but the grid survives
    mask = np.ones(len(tr.t), bool)
    for e in tr.events:
        mask &= np.abs(tr.t - e["t"]) > 3 * h
    for j, i in enumerate(sel):
        eps = 1e-6 * max(abs(p[i]), 1.0)
        pp = p.copy(); pp[i] += eps
        pm = p.copy(); pm[i] -= eps
        a, b = sim.simulate(pp, sc, h=h), sim.simulate(pm, sc, h=h)
        fd = np.concatenate([a.x - b.x, a.y - b.y], 1) / (2 * eps)
        ve = np.concatenate([tr.Sx[:, :, j], tr.Sy[:, :, j]], 1)
        assert np.linalg.norm((ve - fd)[mask]) / (np.linalg.norm(fd[mask]) + 1e-14) < 1e-4
