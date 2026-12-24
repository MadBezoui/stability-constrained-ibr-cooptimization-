# Data

This repository does not redistribute the datasets behind the experiments. The experiments read four public datasets,
which are fetched from their original hosts at pinned versions and verified against SHA-256 checksums.

```bash
python data/fetch_data.py                  # pnnl39, rtsgmlc, opsd   (needed by every experiment except E6)
python data/fetch_data.py pmu_lbnl         # LBNL PMU event library  (E6 only)
python data/fetch_data.py --check          # verify what is already in data/raw, download nothing
python experiments/build_uncertainty_data.py   # derive results/uncertainty_data.npz from the raw files
```

Files go to `data/raw/` by default. Use `--dest DIR` or the environment variable `VARSENS_DATA=DIR` to keep them elsewhere;
`varsens/paths.py` reads the same variable. The script uses only the Python standard library. If a file does not match
its checksum it is deleted and the script exits with an error.

`data/checksums.json` is the manifest: for each dataset it records the source repository or URL, the commit or version,
the access date, the license as found at that date, and the SHA-256 and size of every file used.

| Dataset | Source and version | Files used | License |
|---|---|---|---|
| `pnnl39` | [pnnltestsystem/Enhanced-IEEE-39-Bus-System-with-Inverter-based-Resources-on-Multi-Time-Scale-Platforms](https://github.com/pnnltestsystem/Enhanced-IEEE-39-Bus-System-with-Inverter-based-Resources-on-Multi-Time-Scale-Platforms), commit `f187cc4980bff013f2582a2c1caaa4ab1bec6abc` | `PSLF/IEEE39bus_original_Modified_v34.raw`, `PSLF/IEEE39_2.dyd` | none declared in the repository |
| `rtsgmlc` | [GridMod/RTS-GMLC](https://github.com/GridMod/RTS-GMLC), commit `3ece0d3725c844056132393ee252b3083dd4eab4` | `RTS_Data/timeseries_data_files/PV/DAY_AHEAD_pv.csv`, `.../REAL_TIME_pv.csv`, `RTS_Data/SourceData/gen.csv` | none declared in the repository |
| `opsd` | [Open Power System Data, time series, 2020-10-06](https://doi.org/10.25832/time_series/2020-10-06), `time_series_60min_singleindex.csv` | German load, actual and day-ahead forecast (ENTSO-E Transparency Platform) | CC BY 4.0 |
| `pmu_lbnl` | [LBNL-ETA/pmu_event_library](https://github.com/LBNL-ETA/pmu_event_library), commit `87765a5daef19e4a5809c0db18500e95ebb2db81` | `Event_Library/` (256 files), `license.txt` | BSD-style license in `license.txt` |

Where a dataset declares no license, its files are not copied into this repository; only the commit, the file names and
the checksums are. Please consult the original repositories for their terms.

## Network layout

`layout/ieee39_layout.json` holds the bus coordinates used to draw the 39-bus network (`experiments/fig_level3_sens.py`).
They are the coordinates of `case39` in [pandapower](https://github.com/e2nIEE/pandapower) 2.14.11, rounded, with buses
numbered from 1 to 39; the BSD 3-clause license of pandapower is in `layout/LICENSE-pandapower.txt`. They play no role in
the simulations.

## Derived data

`experiments/build_uncertainty_data.py` writes `results/uncertainty_data.npz` (not tracked by git), used by the
scenario-based experiments (E4, E11, E16, E18, E19):

| Key | Content |
|---|---|
| `pv_err` | PV forecast errors: real-time output (hourly mean of the 5-minute values) minus day-ahead output of the RTS-GMLC PV plants, divided by plant capacity, for daytime hours (day-ahead output above 5 % of capacity) |
| `load_err` | relative load forecast errors, (actual - forecast) / forecast, of the German day-ahead load forecast |
| `pv_profile` | mean normalized real-time PV profile over the plants, for reference |

The grid-strength variation (log-normal, sigma = 0.25) and the clearing-time range (uniform over 0.10 to 0.20 s) are
assumptions, not data; see `varsens/uncertainty/data.py`. The pools were rebuilt from freshly downloaded files and are
identical to the ones used for the reported results.

## Mirrors and offline use

- `VARSENS_PMU_ZIP_URL` sets the archive URL used for `pmu_lbnl` (a mirror, or a `file://` URL of a local copy of the
  repository archive at the pinned commit). The contents are checked against the pinned tree digest in either case.
- For the other datasets, place the files under `data/raw/<dataset>/` with the names shown by `--check`.
