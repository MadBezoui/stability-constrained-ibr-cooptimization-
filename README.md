# Event-aware trajectory sensitivities for inverter-dominated power systems

Code, data pointers and reproduction scripts for **event-aware trajectory sensitivities** of hybrid
differential-algebraic models and their use in **stability-constrained co-optimization** of grid-forming (GFM) and
grid-following (GFL) converters.

The code accompanies the manuscript *Event-Aware Trajectory Sensitivities for Robust Stability-Constrained
Co-Optimization of Inverter-Dominated Power Systems* by Y. Touhami, M. Bezoui and A. Guidoum.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25391080.svg)](https://doi.org/10.5281/zenodo.25391080)

Every release is archived on Zenodo with its own DOI. Release v1.0.0 is
[10.5281/zenodo.25391080](https://doi.org/10.5281/zenodo.25391080); its Zenodo page lists the later versions. Publication
details will be added here once the manuscript is published.

## What this repository contains

- **A sensitivity-augmented simulator** (`varsens/core/hybrid_dae.py`) for index-1 hybrid DAEs
  `x' = f(x, y, p, z)`, `0 = g(x, y, p, z)` whose events switch the mode `z` without resetting the differential state.
  It integrates with the trapezoidal rule, inserts event instants as parameter-dependent mesh points and propagates
  forward sensitivities that are exact derivatives of the *computed* trajectory wherever it is differentiable
  (one-sided derivatives otherwise). Time events (fault clearing) and state events (current limiting, converter
  release with hysteresis, fast-frequency-response triggers) are handled, including event cascades and consistent
  re-initialization of the algebraic variables. Jacobians come from JAX automatic differentiation.
  `event_aware=False` drops every event-time term, which is the "continuous-only" ablation used in the study.
- **Three benchmark levels**, which the manuscript calls one converter, the microgrid and the 39-bus system
  1. *Level 1*: one GFM converter on an infinite bus with a fault and a current limit (`varsens/models/smib.py`).
  2. *Level 2*: an illustrative three-bus microgrid with a grid-forming battery (with a fast-frequency-response
     reserve) and a grid-following PV plant, with three contingencies: unintentional islanding, a fault followed by
     islanding, and a fault at the PV bus (`varsens/models/microgrid.py`).
  3. *Level 3*: the PNNL enhanced IEEE 39-bus system with up to 84 % inverter-based generation, used as a numerical
     stress test (`varsens/models/ieee39.py`, PSS/E RAW + PSLF DYD reader in `varsens/models/psse_raw.py`).
- **Stability indicators and constraints** (`varsens/metrics.py`): smoothed frequency nadir and zenith, windowed
  RoCoF, voltage recovery, settling band and frequency-deviation integrals, with gradients assembled from a single
  sensitivity run by the chain rule.
- **Optimizers** (`varsens/opt`): a trust-region SQP with an elastic QP, SLSQP driven by the same gradients, and the
  COBYLA and differential-evolution baselines; a scenario-program wrapper for the uncertainty-aware designs.
- **Experiments** (`experiments/`) and **all raw results** (`results/`) behind the tables and figures of the
  manuscript.
- **Data provenance** (`data/`): pinned versions and SHA-256 checksums of the third-party datasets, and a script that
  downloads them. The datasets themselves are not redistributed (see [Data](#data)).

## Headline results

All numbers come from the files in `results/`; the script that produced each one is listed under
[Reproducing the results](#reproducing-the-results).

| Question | Result | Source |
|---|---|---|
| Are the sensitivities correct? | Level 1: relative error against central finite differences (FD) of the same discrete trajectory 8e-8 at h = 4 ms and at most 1.6e-5 at h = 2 ms, where the clearing instant falls on a grid point and the method returns the left one-sided derivative (backward FD agrees to 5e-7). Without event terms the clearing-time sensitivity is missed entirely (relative error 1.0). | `e1_sensitivity.json`, `e20_event_windows.json` |
| Do they survive many events? | Level 3, case C3 with the bus-16 fault, 86 events: relative error below 5e-6 for all 17 parameters, against Richardson-extrapolated FD. Without event terms, the errors are 0.33 to 0.93. | `e30_c3_sensitivities.json` |
| How do they compare with classical jump conditions? | Level 2, five step sizes from 0.5 to 8 ms: relative error at most 3e-8 at every step, against 3e-8 to 1e-5 for the jump conditions of the continuous model, whose error shrinks with the step. Without event terms, the error is 0.025 at one test point and 0.19 at the other, whatever the step. | `e29_jump_conditions.json` |
| What does a sensitivity cost? | 1.5 to 2.2 plain simulations for all parameters at once on the 39-bus runs that complete (up to 84 % IBR), i.e. a speed-up of 5 to 23 over central FD for 5 to 21 parameters. | `e3_timing_clean.json` |
| Does it speed up co-optimization? | Level 2, inertia design (local optimum, J = 0.11899): 48 simulations (SLSQP) or 87 (trust-region SQP) with event-aware gradients, against 1131 for the same trust-region SQP with central FD. COBYLA reaches it in 309 simulations; differential evolution needs 1920 and ends at J = 0.1106. | `e2_*.json` |
| Do event terms change the optimum? | From five starts, event-aware gradients find the reserve design, J = 0.0829, 30 % below the inertia design; without event terms, none of the five starts does. | `e2_multistart.json` |
| Do scenario designs help? | Violation probability on 1000 independent Monte Carlo samples: 68 % for the nominal design (the reserve design); 4.5 to 17 % for robust designs trained on twelve samples, depending on the training sample (four training seeds). The improvement is not monotone in the number of training samples. | `e4_summary.json`, `e11_summary.json` |
| What goes wrong at Level 3? | A frequency-only design loses synchronism after the bus-16 fault at every step size and limiter regularization tested; the fault-constrained optimization stalls (KKT residual 1.0), and the post-fault limiter cycling is not converged under step refinement. Level 3 is therefore reported as a numerical stress test. | `e13`, `e16`, `e22`, `e23` |

## Installation

Python 3.13 and the package versions in `requirements.txt` were used for every reported result (JAX 0.12.1 in 64-bit
mode, NumPy 2.5.3, SciPy 1.18.1). A GPU is not needed.

```bash
git clone https://github.com/MadBezoui/stability-constrained-ibr-cooptimization-.git
cd stability-constrained-ibr-cooptimization-
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
source env.sh        # single-threaded XLA/BLAS, as used for the reported timings
python -m pytest     # about one minute on one core (two with the PNNL files)
```

`pip install -e .` makes `varsens` importable from anywhere. The scripts in `experiments/` are meant to be run from
the repository root (`python experiments/<script>.py`).

## Quick start

```python
import numpy as np
from varsens.core.hybrid_dae import Simulator
from varsens.metrics import evaluate, freq_nadir_hz
from varsens.models.smib import SMIB

m = SMIB()                                   # GFM converter on an infinite bus (Level 1)
sim = Simulator(m)
p = m.p0.copy()
sc = m.fault_scenario(T=3.0)                 # fault at t_f = 0.2 s, cleared after t_c = 0.15 s
idx = [m.pidx(k) for k in ("M", "D", "Imax", "t_c")]

tr = sim.simulate(p, sc, h=2e-3, sens_idx=idx)        # trajectory and sensitivities in one run
print([(e["name"], round(float(e["t"]), 4)) for e in tr.events])
print(tr.x.shape, tr.Sx.shape)               # (N+1, n_x) and (N+1, n_x, n_params): dx/dp along the trajectory

nadir = freq_nadir_hz(lambda X, Y, p: X[:, 1], kappa=400.0)       # smoothed frequency nadir in Hz
vals, grads = evaluate({"nadir_Hz": nadir}, tr, p, sens_idx=idx)
print(vals["nadir_Hz"], grads["nadir_Hz"])   # value and d(nadir)/d(M, D, Imax, t_c)

tr_blind = sim.simulate(p, sc, h=2e-3, sens_idx=idx, event_aware=False)   # ablation: no event terms
```

New models subclass `HybridModel` (`varsens/core/hybrid_dae.py`): provide `f`, `g`, the switching surfaces and the
scenario's time events as JAX-differentiable functions; no Jacobian is written by hand.

## Repository layout

```
varsens/                 the library
  core/hybrid_dae.py     hybrid DAE description, event location, event-aware sensitivity integrator
  models/                smib.py, microgrid.py, ieee39.py, gfm.py (GFM equations), psse_raw.py (PSS/E reader)
  metrics.py             smoothed stability indicators and gradient assembly
  opt/                   problem.py (constraints, scenarios), trsqp.py (TR-SQP, SLSQP, COBYLA, DE), sampled.py
  uncertainty/data.py    empirical forecast-error pools used by the scenario programs
  cases.py               problem definitions: Level-2 microgrid and Level-3 IEEE 39-bus cases
  paths.py               locations of the input data
experiments/             one script per experiment (E1 ... E30), plus figure (fig_*.py) and table generation
results/                 raw outputs of every experiment (JSON/NPZ/CSV) used in the manuscript
data/                    fetch_data.py, checksums.json and a README on the third-party datasets
tests/                   pytest suite
env.sh                   thread settings used for the reported timings
```

## Reproducing the results

`results/` holds the outputs of the original runs, so the tables and figures can be regenerated without recomputing
anything:

```bash
python experiments/make_summaries.py out           # summaries of the robust designs (results/e4_summary.json, e11_summary.json)
for f in worked_example level1 gradcheck landscape responses robust level3_sens level3; do
    python experiments/fig_$f.py out               # figures (LaTeX with helvet and sfmath is needed)
done
python experiments/e28_design_table.py out         # table of the microgrid designs
python experiments/make_tables.py out              # tables comparing the gradients and the solvers
python experiments/make_extra_tables.py out        # further tables of the supplement
```

The figures go to `out/figs`, the tables of the paper to `out/tables` and those of the supplement to
`out/supplement/tables_s`. The figure of the 39-bus network reads the PNNL files (see below); all others need only
`results/`.

To recompute, fetch the data first and build the uncertainty pools:

```bash
python data/fetch_data.py                          # PNNL IEEE-39, RTS-GMLC, OPSD (checksum-verified)
python data/fetch_data.py pmu_lbnl                 # only needed by E6
python experiments/build_uncertainty_data.py       # results/uncertainty_data.npz (E4, E11, E16, E18, E19)
```

Every experiment is a stand-alone script that writes `results/<name>.json`. Several of them start from designs stored
by earlier ones (E4, E11, E12, E14, E16-E19 from `e2_multistart.json`; E13, E15, E16, E22, E23 from
`e3_opt_C3_65pct_slsqp.json` and `e10_ieee39_fault_opt.json`), so recompute in the order below.

| ID | Command (from the repository root) | What it shows |
|---|---|---|
| E1 | `python experiments/e1_sensitivity_validation.py` | Level 1: event-aware vs continuous-only sensitivities against central FD, step-size refinement |
| E12b | `python experiments/e12b_smib_h.py` | Level 1: convergence of the discrete quantities as h is refined |
| E20 | `python experiments/e20_event_windows.py` | Level 1: errors inside and outside the event windows; one-sided derivative when clearing falls on a grid point |
| E5 | `python experiments/e5_emt_validation.py` | Level 1: cross-check of the phasor model against an independent averaged EMT model |
| E2 | `python experiments/e2_microgrid_optimisation.py <method>` with `ve`, `fd`, `ve_naive`, `slsqp`, `cobyla`, `de`, `multistart`, `ms_naive`, `sequential`, `economic`, `gradcheck` (then `python experiments/e2_gradcheck_summary.py`) | Level 2: co-optimization with event-aware, FD and continuous-only gradients, baselines, ablations, gradient check |
| E14 | `python experiments/e14_directional_fd.py` | Level 2: directional-derivative test over perturbation sizes |
| E16 | `python experiments/e16_kkt.py` | KKT residuals of the reported designs |
| E17 | `python experiments/e17_event_tolerances.py [L1 L2 L3]` | Dependence on event-location and detection tolerances |
| E12 | `python experiments/e12_mg_h_kappa.py A` and `B` | Level 2: dependence of the designs on the step size and the smoothing parameter |
| E18 | `python experiments/e18_failure_counts.py slsqp\|trsqp\|ms\|rob <N> <seed>` | Failed simulations in the Level-2 optimizations |
| E19 | `python experiments/e19_event_sequence.py` then `python experiments/e19_summary.py` | Is the event sequence of the final designs stable under perturbation? |
| E24 | `python experiments/e24_design_landscape.py <worker> <n_workers>`, then `merge`, `refine <worker> <n_workers>` and `merge` | Level 2: best objective for each inertia and FFR reserve |
| E25 | `python experiments/e25_multistart_paths.py ve` and `ve_naive` | Level 2: iterates of the multi-start runs with and without event terms |
| E26 | `python experiments/e26_indicator_slices.py` | Level 2: nadir and RoCoF along the inertia, with the slopes given by each gradient |
| E29 | `python experiments/e29_jump_conditions.py` | Level 2: moving mesh points against the jump conditions of the continuous model, for five step sizes |
| E4 | `python experiments/e4_robust.py train det`, `train rob <N>`, `test <tag> <i0> <i1>` | Nominal and scenario designs; out-of-sample test on 1000 Monte Carlo samples (two chunks of 500) |
| E11 | `python experiments/e11_robust_replications.py <N> <seed>` | Scenario designs over independent training samples |
| E28 | `python experiments/e28_design_table.py` | Level 2: all designs and their response to islanding |
| E7 | `python experiments/e7_small_signal.py` | Eigenvalues of the reduced Jacobian before and after optimization |
| E6 | `python experiments/e6_pmu_plausibility.py` | Plausibility of the simulated disturbances against PMU events (needs `pmu_lbnl`) |
| E3 | `python experiments/e3_ieee39.py opt C3_65pct slsqp` (frequency-only design, E3b); `python experiments/e3_timing_clean.py` (cost of a sensitivity run); `python experiments/e3c_c0_traj.py` (all-synchronous reference) | Level 3: cost, frequency-only optimization |
| E9, E9b | `python experiments/e9_ieee39_naive.py`, `python experiments/e9b_c3_fd_eps.py` | Level 3: continuous-only sensitivities; dependence of central FD on its step |
| E21 | `python experiments/e21_c3_reference.py` | Level 3: Richardson-extrapolated FD reference for the C3 fault |
| E30 | `python experiments/e30_c3_sensitivities.py <worker> <n_workers>`, then `merge` | Level 3: sensitivities through the limiter events after the fault, for all parameters |
| E10 | `python experiments/e10_ieee39_fault_opt.py [trsqp\|slsqp]` | Level 3: co-optimization with both contingencies (stalls) |
| E15 | `python experiments/e15_fail_penalty.py <1\|5\|20>` | Level 3: the failure penalty does not change the iterates |
| E13, E13b, E13c | `python experiments/e13_ieee39_regularization.py`, `e13b_initial_h_traces.py`, `e13c_freqonly_trace.py` | Level 3: post-fault behavior vs limiter hysteresis and step size |
| E22 | `python experiments/e22_loss_of_synchronism.py [cap]` | Level 3: chronology of the frequency-only design after the fault |
| E27 | `python experiments/e27_c3_angles.py` | Level 3: angles after the fault, initial and frequency-only designs |
| E23, E23b | `python experiments/e23_final_iterate_failures.py [K]`, `python experiments/e23b_descent_direction.py` | Level 3: failures near the stalled final iterate |
| E8, E8b, E8c | `python experiments/e8_paper_traces.py`, `e8b_mg_power.py`, `e8c_ieee39_C3.py` | Time-domain traces for the figures |

`results/` contains the corresponding outputs; the `wall` field of several result files records the
wall-clock time (single core of a 2.3 GHz Intel Xeon, including JIT compilation; other jobs sometimes shared the
machine, so the values are indicative). Level-1 experiments take minutes, the Level-2 and Level-3 optimizations
3 to 20 minutes each, and the out-of-sample tests and replications up to about an hour.

## Data

The repository contains no third-party dataset; its only third-party content is the set of bus coordinates used to draw
the 39-bus network (`data/layout/`, from pandapower, BSD 3-clause). `python data/fetch_data.py` downloads the pinned
versions of the datasets from their original hosts into `data/raw/` and verifies SHA-256 checksums
(`python data/fetch_data.py --check` only verifies).

| Dataset | Used for | Version | License |
|---|---|---|---|
| [PNNL enhanced IEEE 39-bus system](https://github.com/pnnltestsystem/Enhanced-IEEE-39-Bus-System-with-Inverter-based-Resources-on-Multi-Time-Scale-Platforms) | Level-3 network and machine data | commit `f187cc4` | none declared by the authors |
| [RTS-GMLC](https://github.com/GridMod/RTS-GMLC) | PV forecast-error pool | commit `3ece0d3` | none declared by the authors |
| [Open Power System Data, time series](https://doi.org/10.25832/time_series/2020-10-06) | load forecast-error pool | 2020-10-06 | CC BY 4.0 |
| [LBNL PMU event library](https://github.com/LBNL-ETA/pmu_event_library) | plausibility check (E6 only) | commit `87765a5` | BSD-style, see its `license.txt` |

Because two of the repositories declare no license, their files are fetched rather than copied, and the derived
forecast-error pools (`results/uncertainty_data.npz`) are rebuilt locally by `experiments/build_uncertainty_data.py`.
See [`data/README.md`](data/README.md) for details, including how to point the code to another location with
`VARSENS_DATA`.

## Tests

```bash
python -m pytest             # Level-1 sensitivities vs FD, scalar switched-source example, metrics, optimizers, data checks (about 1 minute)
python -m pytest --slow      # adds the Level-2 gradient check (about 3 minutes, dominated by compilation)
```

With the PNNL files present, the default suite also runs a short IEEE-39 simulation with sensitivities (about half a
minute). The tests that need the PNNL files are skipped until `python data/fetch_data.py` has been run.

## Scope and limitations

- The sensitivities cover hybrid DAEs whose events do not reset the differential state, with isolated, transversal
  events, a fixed event sequence, consistent re-initialization and nonsingular `g_y`. They are exact derivatives of the
  computed trajectory where it is differentiable. At a coincidence of an event with a grid point they return a
  one-sided derivative, and they do not follow changes of the event sequence or of cascade and failure branches.
  Convergence to the saltation conditions as h goes to zero is a consistency property, not a statement at fixed h.
- The phasor (RMS) models are cross-checked against an averaged EMT model only at Level 1. Multi-converter EMT or
  hardware-in-the-loop validation and other load models have not been done.
- Level 3 is a numerical stress test: the post-fault limiter dynamics of several current-limited GFMs do not converge
  under step refinement, the frequency-only design loses synchronism after the fault, and the fault-constrained
  optimization stalls. The Level-2 microgrid is illustrative.
- The uncertainty-aware designs are scenario programs validated empirically on independent Monte Carlo samples; no
  probabilistic guarantee is claimed, and the outcome depends strongly on the training sample.
- Results were produced on one x86-64 machine with the pinned library versions. Other platforms may differ in the last
  digits, and quantities that hinge on thresholds (for instance event counts of limiter cycling at Level 3) may differ more.

## Citation

Please cite the manuscript and the archived release that you used:

> Touhami, Y., Bezoui, M., Guidoum, A. (2026). *Event-aware trajectory sensitivities for inverter-dominated power
> systems: code, data and reproduction scripts* (v1.1.0) [Software]. Zenodo.

The DOI of each version is on the [Zenodo page](https://doi.org/10.5281/zenodo.25391080) of the project.

The same metadata are in [`CITATION.cff`](CITATION.cff); GitHub's "Cite this repository" button uses it.

## License

The code and the results in this repository are released under the [MIT License](LICENSE). Third-party datasets keep
their own terms (see [Data](#data)); they are not part of this repository. The bus coordinates in `data/layout/` are
covered by the license file next to them.
