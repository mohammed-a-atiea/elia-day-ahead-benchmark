# Belgium solar / wind / load, hourly, 2020-09-30 to 2026-10-25 — dataset card

Built by `build_dataset.py` from the Elia extract supplied as
`elia_solar_wind_load_hourly_2020-09-30_to_2026-10-25-6adbaf1d.csv`.
Output: `data/elia_aligned_hourly.csv` (53,185 rows).

## Columns

| column | source | notes |
|---|---|---|
| `load_mw` | Elia `ods001` `totalload` | total Belgian load, MW |
| `wind_onshore_mw` | Elia `ods031` `measured`, 4 onshore series summed | MW |
| `wind_offshore_mw` | Elia `ods031` `measured`, Offshore/Federal/Elia | clipped at 0 (see below) |
| `pv_mw` | Elia `ods032` `measured`, `region = Belgium` | MW |
| `wind_mw` | derived | onshore + clipped offshore |
| `wind_mw_raw` | derived | onshore + raw offshore (negatives kept) |
| `cap_wind_total_mw`, `cap_wind_on_mw`, `cap_wind_off_mw`, `cap_pv_mw` | Elia `monitoredcapacity` via API | monthly values, time-interpolated to hourly |
| `era5_ws100_on*`, `era5_ws100_off` | Open-Meteo ERA5 archive, `wind_speed_100m` | 4 onshore points + 1 North Sea point (51.55N 3.0E) |
| `local_time`, `hour_local`, `dow_local`, `doy` | derived | Europe/Brussels clock |
| `cos_zenith`, `ghi_clear_wm2` | NOAA solar geometry, Haurwitz clear sky | instantaneous at hour start |
| `ghi_clear_hourly_wm2` | derived | 15-min clear-sky GHI averaged to the hour |
| `poa_clear_hourly_wm2` | derived | clear-sky plane-of-array, 35 deg tilt, south, Erbs diffuse split |
| `poa_clear_max_hourly_wm2` | derived | max over 35 deg E / S / W tilts and horizontal, hourly mean |
| `net_load_mw` | derived | load - wind - pv |

## Coverage and gaps

- 53,185 hourly stamps, 2020-09-30 22:00 UTC to 2026-10-25 22:00 UTC, no missing or duplicate stamps.
- `load_mw`: 1 empty cell (2021-10-31 00:00 UTC), linearly interpolated over time and excluded from all test scoring.
- `pv_mw`: 0 empty cells in the delivered hourly file. (The supplier note reports 638 for the 15-minute file; they are not present here.)
- `wind_offshore_mw`: 2,979 negative rows (min -30.9 MW, median -11.4 MW), Elia upscaling noise around zero. Clipped at 0 for the wind target; `wind_mw_raw` keeps them so the decision is reversible. Total wind minimum goes from -23.3 MW raw to 0.0 MW clipped.
- Resolution: hourly, UTC. Elia publishes 15-minute; the hourly file is the mean of four quarters.

## Models and splits

24-hour-ahead, rolling origin, hourly. Every feature at time t uses only data from t-24 or earlier:
calendar (local hour, day of week, day of year, sine/cosine), lags 24/25/26/48/72/168 h,
and 24 h / 168 h rolling statistics of the series shifted by 24 h. No year and no row index is a feature.

- train 2020-10-09 to 2024-09-30 (34,871 rows)
- validation 2024-10-01 to 2025-09-30 (8,760 rows) — used only to pick the ridge penalty
- test 2025-10-01 to 2026-10-25 (9,359 rows)

Models per target: persistence (value at t-24), ridge (alpha by validation), MLP (64,32, early stopping on a 10% tail of train, no shuffling, seed 42).

## Scripts

- `build_dataset.py` — assembles the file above and writes `dataset_report.json`
- `run_pipeline.py` — models, metrics, `results_table.csv`, `preds.pkl`
- `feasibility.py` — physical screens, `feasibility.json`, `env_wind.csv`
- `figures.py` — `/downloads/figs/fig1..fig4`
