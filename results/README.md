# Results

Raw outputs of the experiments, as produced by the scripts in `../experiments/` (JSON, NPZ and one CSV). They are the
inputs of the scripts `experiments/fig_*.py` and `experiments/make_*.py`, which regenerate the figures and tables of the
manuscript without recomputation.

| Files | Script | Content |
|---|---|---|
| `e1_sensitivity.json`, `e12b_smib_h.json`, `e20_event_windows.json`, `e8_smib.npz` | `e1`, `e12b`, `e20`, `e8` | Level 1: sensitivity errors, step-size refinement, event windows, one-sided derivative at a grid point |
| `e5_emt.json` | `e5` | averaged-EMT cross-check |
| `e2_<method>.json`, `e2_gradcheck_perfunction.json` | `e2`, `e2_gradcheck_summary` | Level 2 co-optimization: `ve`, `fd`, `ve_naive`, `slsqp`, `cobyla`, `de`, `multistart`, `ms_naive`, `sequential`, `economic`; gradient check and its per-function summary |
| `e4_train_*.json`, `e4_test_*.json`, `e4_summary.json`, `e4_mcnemar.json` | `e4`, `make_summaries` | nominal and scenario designs (training), out-of-sample violation counts (two chunks of 500 samples) and their summary |
| `e11_*.json` | `e11`, `make_summaries` | scenario designs over further training samples (`rob<N>_s<seed>`) and `e11_summary.json` |
| `e12_mg_h_kappa_*.json`, `e14_directional_fd.json`, `e16_kkt.json`, `e17_event_tolerances.json` | `e12`, `e14`, `e16`, `e17` | numerical-settings studies and optimality residuals |
| `e18_failures_*.json`, `e19_event_sequence_*.json`, `e19_summary.json` | `e18`, `e19` | failed simulations and event-sequence stability of the final designs |
| `e24_design_landscape.json`, `e25_paths_*.json`, `e26_indicator_slices.json`, `e28_design_table.json`, `e29_jump_conditions.json` | `e24`, `e25`, `e26`, `e28`, `e29` | Level 2: map of the best objective, solver iterates, indicators along the inertia, comparison of the designs, moving mesh points against jump conditions |
| `e6_pmu_summary.json`, `e6_pmu_events.csv`, `e7_small_signal.json` | `e6`, `e7` | PMU plausibility check, eigenvalues |
| `e3_opt_*.json`, `e3_timing_clean.json`, `e3_traj_*.npz`, `e3c_c0_traj.json`, `e9_ieee39_naive.json`, `e9b_c3_fd_eps.json`, `e21_c3_reference.json` | `e3`, `e3_timing_clean`, `e3c`, `e9`, `e9b`, `e21` | Level 3: accuracy, cost, frequency-only design, Richardson reference |
| `e27_c3_angles.json`, `e30_c3_sensitivities.json` | `e27`, `e30` | Level 3: angles after the fault; sensitivities through the limiter events |
| `e10_ieee39_fault_opt.json`, `e15_penalty_*.json`, `e13_*.json`, `e13b_*.json`, `e22_*.json`, `e23*.json`, `e8_ieee39_C3.json`, `e8_microgrid_traces.json` | `e10`, `e15`, `e13*`, `e22`, `e23*`, `e8*` | Level 3 fault-constrained optimization and post-fault behavior; time-domain traces |

## Names of the designs

| In the manuscript | In the result files |
|---|---|
| initial design | `initial` (`e8`, `e27`) |
| inertia design (microgrid) | `local` (`e8`, `e19`); reached by `e2_slsqp`, `e2_ve`, `e2_fd`, `e2_ve_naive`, `e2_cobyla` and `e2_ms_naive` |
| reserve design, the nominal design of the microgrid | `multistart` (`e2`, `e8`, `e19`), `det` (`e4`) |
| robust designs with N scenarios | `rob<N>` (`e4`, `e11`, `e19`), `robust12` (`e8`) |
| dispatch, then controls; economic dispatch only | `e2_sequential`; `e2_economic` |
| frequency-only design (39-bus system) | `e3_opt_C3_65pct_slsqp`, `optimised` (`e8_ieee39_C3`), `frequency_only` (`e27`) |

In the gradient options, `ve` stands for event-aware gradients, `ve_naive` for gradients without event terms and `fd` for
central finite differences.

## File not tracked

`uncertainty_data.npz` is not tracked: it is derived from third-party data and is rebuilt by
`experiments/build_uncertainty_data.py` (see `../data/README.md`).

## Notes on reproducibility of the stored runs

- `e2_ve.json`, `e2_ve_naive.json` and `e2_fd.json` were produced with the final version of the code. A re-run of the
  multi-start experiment with the final code (`e2_multistart.json`) gave the same best design (differences below 2e-10
  in the decisions, J = 0.0829030) and identical SLSQP runs (282 simulations); one of the five trust-region runs took
  126 instead of 93 simulations (870 simulations in total instead of 837). The stored file is kept because the
  experiments that start from the multi-start design (E4, E11, E12, E14, E16-E19) used it.
- `e18_failures_*.json` re-run the optimizations of `e2` and `e4`/`e11` with a counter wrapped around the simulator.
  They end at the same designs as the stored ones (differences below 2e-8 in the decisions), but for the scenario
  designs with N = 12 and N = 24 the number of simulations differs from the `sims` field of `e4_train_*.json` and
  `e11_*.json` (1728 against 540, and 1008 against 1080): the SLSQP iteration path is sensitive to rounding when many
  decisions sit at their bounds, while the final design is not.
