"""Level-1 checks: event-aware trajectory sensitivities against finite differences of the same discrete
trajectory, and the properties of the event terms that the method relies on.

Tolerances are about one order of magnitude above the values observed with the pinned environment
(see ``results/e1_sensitivity.json`` and ``results/e20_event_windows.json``)."""
import numpy as np
import pytest

NAMES = ["Pref", "M", "D", "nq", "Xl", "Imax", "t_c"]
H = 4e-3          # grid step used by the fast tests (the experiments also use 2 ms and 1 ms)
REL = 1e-6        # finite-difference step, relative to max(|p|, 1)


def _stack(tr):
    return np.concatenate([tr.x, tr.y], 1)


def _ve(tr, j):
    return np.concatenate([tr.Sx[:, :, j], tr.Sy[:, :, j]], 1)


def _fd(smib, i, h, kind="central", eps_rel=REL):
    m, sim, p, sc = smib["model"], smib["sim"], smib["p"], smib["scenario"]
    eps = eps_rel * max(abs(p[i]), 1.0)
    pp = p.copy(); pp[i] += eps
    pm = p.copy(); pm[i] -= eps
    a = _stack(sim.simulate(pp, sc, h=h))
    b = _stack(sim.simulate(pm, sc, h=h))
    if kind == "central":
        return (a - b) / (2 * eps)
    base = _stack(sim.simulate(p, sc, h=h))
    return (a - base) / eps if kind == "forward" else (base - b) / eps


def _rel(a, b, mask):
    return float(np.linalg.norm((a - b)[mask]) / (np.linalg.norm(b[mask]) + 1e-14))


@pytest.fixture(scope="module")
def run_h4(smib):
    m, sim, p, sc = smib["model"], smib["sim"], smib["p"], smib["scenario"]
    idx = [m.pidx(k) for k in NAMES]
    tr = sim.simulate(p, sc, h=H, sens_idx=idx, event_aware=True)
    tr0 = sim.simulate(p, sc, h=H, sens_idx=idx, event_aware=False)
    mask = np.ones(len(tr.t), bool)
    for e in tr.events:
        mask &= np.abs(tr.t - e["t"]) > 3 * H
    return dict(idx=idx, tr=tr, tr_blind=tr0, mask=mask)


def test_event_sequence(run_h4):
    """Nominal Level-1 scenario: fault, current limit on, clearing, current limit off (in that order)."""
    names = [e["name"] for e in run_h4["tr"].events]
    assert names[0] == "fault_on"
    assert "fault_clear" in names
    assert "gfm_limit_on" in names and "gfm_limit_off" in names
    times = [e["t"] for e in run_h4["tr"].events]
    assert times == sorted(times)


@pytest.mark.parametrize("j,name", list(enumerate(NAMES)))
def test_event_aware_matches_central_fd(smib, run_h4, j, name):
    """Outside +-3h windows around the events the sensitivities agree with central FD to about 1e-6."""
    i = run_h4["idx"][j]
    fd = _fd(smib, i, H)
    err = _rel(_ve(run_h4["tr"], j), fd, run_h4["mask"])
    assert err < 2e-6, f"{name}: relative error {err:.2e}"


def test_continuous_only_misses_the_clearing_time(smib, run_h4):
    """Without the event terms, dx/dt_c is (numerically) zero: the clearing instant is only felt through the event."""
    j = NAMES.index("t_c")
    S = _ve(run_h4["tr_blind"], j)
    assert np.abs(S).max() < 1e-12
    fd = _fd(smib, run_h4["idx"][j], H)
    assert np.abs(fd[run_h4["mask"]]).max() > 1e-2     # the true sensitivity is not small


def test_event_terms_improve_accuracy(smib, run_h4):
    """Dropping the event terms costs accuracy for every parameter that acts through an event: by about four
    orders of magnitude for the current limit and the set-point, and completely for the clearing time."""
    for name in ["Pref", "M", "D", "Imax", "t_c"]:
        j = NAMES.index(name)
        fd = _fd(smib, run_h4["idx"][j], H)
        e_aware = _rel(_ve(run_h4["tr"], j), fd, run_h4["mask"])
        e_blind = _rel(_ve(run_h4["tr_blind"], j), fd, run_h4["mask"])
        assert e_aware < 1e-2 * e_blind, (name, e_aware, e_blind)
        if name == "t_c":
            assert e_blind > 0.5


def test_release_instant_sensitivity(smib, run_h4):
    """d tau / d p of the state event 'current limit off' against a finite difference of the located instant."""
    m, sim, p, sc = smib["model"], smib["sim"], smib["p"], smib["scenario"]
    tr = run_h4["tr"]
    ev = [e for e in tr.events if e["name"] == "gfm_limit_off"][0]
    for j, name in enumerate(NAMES):
        i = run_h4["idx"][j]
        if name == "t_c":
            continue
        eps = 1e-6 * max(abs(p[i]), 1.0)

        def when(q):
            t = sim.simulate(q, sc, h=H).events
            return [e["t"] for e in t if e["name"] == "gfm_limit_off"][0]

        pp = p.copy(); pp[i] += eps
        pm = p.copy(); pm[i] -= eps
        fd = (when(pp) - when(pm)) / (2 * eps)
        assert abs(ev["dtau"][j] - fd) < 1e-4 * max(1.0, abs(fd)), (name, ev["dtau"][j], fd)


def test_clearing_on_grid_returns_the_left_derivative(smib):
    """If the clearing instant coincides with a grid point (t_f + t_c = 0.35 s, h = 2 ms) the recursion returns
    the backward (left) one-sided derivative: forward and central differences are visibly off, backward is not."""
    m, sim, p, sc = smib["model"], smib["sim"], smib["p"], smib["scenario"]
    h = 2e-3
    it = m.pidx("t_c")
    tr = sim.simulate(p, sc, h=h, sens_idx=[it], event_aware=True)
    tclear = p[m.pidx("t_f")] + p[it]
    assert abs(tclear / h - round(tclear / h)) < 1e-9
    ve = _ve(tr, 0)
    keep = np.abs(tr.t - tclear) > 0.5 * h
    eps = 1e-8
    pp = p.copy(); pp[it] += eps
    pm = p.copy(); pm[it] -= eps
    base = _stack(sim.simulate(p, sc, h=h))
    a = _stack(sim.simulate(pp, sc, h=h))
    b = _stack(sim.simulate(pm, sc, h=h))
    bwd, fwd = (base - b) / eps, (a - base) / eps
    assert _rel(ve, bwd, keep) < 5e-6
    assert _rel(ve, fwd, keep) > 1e-5
    assert _rel(ve, bwd, keep) < _rel(ve, fwd, keep)
