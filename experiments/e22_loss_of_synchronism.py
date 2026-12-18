"""E22 - Level 3 (C3): chronology of the post-fault behavior of the frequency-only design.

For the frequency-only design and each (eta, h) configuration of the regularization study (E13) the bus-16 fault is simulated
  (a) with the default event cap (400 events) and
  (b) with the cap raised to CAP2 events.
Reported for each run: the instant at which some machine or GFM angle first deviates from the COI angle by
more than pi (the synchronism criterion of E13) relative to the clearing instant, the instant and the
message at which the simulation stops, the number of events, and the largest angle deviation at the stop.
Purpose: show the order of the events (criterion exceeded -> simulation stops) and that the loss of
synchronism does not depend on the event cap.
"""
import json, sys, time
import numpy as np

sys.path.insert(0, ".")
from varsens.cases import ieee39_problem

CAP2 = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
CONFIGS = [(0.02, 5e-3), (0.02, 2.5e-3), (0.02, 1.25e-3), (0.01, 5e-3), (0.01, 2.5e-3), (0.05, 5e-3), (0.05, 2.5e-3)]
out = []
u_freq = None
for eta, h in CONFIGS:
    prob = ieee39_problem("C3_65pct", hyst=eta)
    m = prob.m
    sc = prob.sc["bus16_fault_line_trip"]
    if u_freq is None:
        u_freq = np.array(json.load(open("results/e3_opt_C3_65pct_slsqp.json"))["u"])
    p = prob.p_of(u_freq)
    ns, ng = m.ns, m.ng
    itf, itc = m.pidx("t_f"), m.pidx("t_c")
    t_clear = float(p[itf] + p[itc])
    Pr, M, D, nq = m.gfm_params(p)
    wts = np.r_[np.asarray(m.M_sg, float), np.asarray(M, float)]
    for cap in (400, CAP2):
        t0 = time.time()
        tr = prob.sim.simulate(p, sc, h=h, max_events=cap)
        wall = time.time() - t0
        X = np.asarray(tr.x)
        t = np.asarray(tr.t)
        ang = np.c_[X[:, 0:4 * ns:4], X[:, 4 * ns:4 * ns + 3 * ng:3]]
        coi = ang @ wts / wts.sum()
        dev_t = np.max(np.abs(ang - coi[:, None]), axis=1)
        over = np.where(dev_t > np.pi)[0]
        t_first = float(t[over[0]]) if len(over) else None
        who = int(np.argmax(np.abs(ang[over[0]] - coi[over[0]]))) if len(over) else None
        n_before = int(sum(1 for e in tr.events if t_first is not None and e["t"] <= t_first))
        row = dict(eta=eta, h=h, cap=cap, ok=bool(tr.ok), msg=getattr(tr, "msg", ""), t_clear=t_clear,
                   t_stop=float(t[-1]), n_events=len(tr.events), dev_at_stop=float(dev_t[-1]),
                   dev_max=float(dev_t.max()), t_first_over_pi=t_first,
                   first_over_pi_after_clear=None if t_first is None else t_first - t_clear,
                   n_events_before_first_over_pi=n_before, machine_index=who, wall=wall)
        out.append(row)
        print(f"eta={eta} h={h*1e3:.2f}ms cap={cap:5d} ok={tr.ok} stop={t[-1]:.3f}s ev={len(tr.events)} "
              f"first>pi: {None if t_first is None else round(t_first - t_clear, 3)} s after clearing "
              f"(events before: {n_before}) dev_at_stop={dev_t[-1]:.2f} rad  msg={getattr(tr, 'msg', '')} ({wall:.0f}s)", flush=True)
        json.dump(out, open("results/e22_loss_of_synchronism.json", "w"), indent=1, default=float)
print("E22 done")
