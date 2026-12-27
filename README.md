# Reproducibility archive

Manuscript: "What day-ahead forecasting is worth: an open benchmark for solar, wind and load on the
Belgian grid, and why forecast information mattered more than model choice".

Repository: https://github.com/mohammed-a-atiea/elia-day-ahead-benchmark (public). This archive holds
107 entries: 102 files and 5 directories. A DOI will be minted when the archive is deposited with
Zenodo; until then the repository URL is the stable pointer.

This archive contains the code that produced every number, table and figure in the manuscript, the
assembled hourly dataset, the result tables the manuscript was built from, and the figures.

## What is here

    code/       every script, in the order described below
    data/       elia_aligned_hourly.csv (53,185 rows, UTC hourly), DATASET_CARD.md, dataset_report.json,
                da_entsoe_be.json (the hourly Belgian day-ahead price series, 17,399 rows, 2025-01-01 to
                2026-12-26, aggregated from the quarter-hourly exports of document A44)
    data/extracts/  the downloaded source extracts every table depends on, so that no table requires a
                re-download: imbprices.csv and imbprices_val.csv (Elia ods134, marginal incremental and
                decremental prices, 15 min), weather_nwp.json (Open-Meteo previous-runs archive, the ten
                previous_day1 fields, 2024-02-01 to 2026-10-25), weather_centroid.json,
                weather_prevday1.json and the five era5_*.json reanalysis extracts (Open-Meteo archive
                API at the centroid and at four onshore points), and capacity_monthly.csv and
                capacity_wind_split_monthly.csv (Elia monitored capacity)
    results/    the CSV that each table was generated from
    figures/    the published figures, PNG (600 dpi for line art) and SVG
    env.txt     the Python and library versions used
    references.bib

## Environment

Python 3.10, numpy, pandas, scikit-learn and matplotlib at the versions in env.txt, plus python-docx for
the manuscript build. No deep-learning framework is installed and none was used: the multi-task network
is written directly in NumPy (mtlib.py), and the recurrent control reported in Section 7 is a gated
recurrent layer written directly in NumPy as well (gru_np.py), with its analytic gradients checked
against finite differences before use.

## Licence and redistribution

Elia measurements and prices are published under the Elia Open Data Licence: datasets ods001 (load),
ods031 (wind), ods032 and its continuation ods209 (solar), ods134 (imbalance prices) and the monitored
capacity fields of the same datasets. The extracts of ods134 and of the capacity series are redistributed
here under that licence, unmodified apart from the column selection and the UTC timestamp alignment
described in the manuscript. The weather extracts are Open-Meteo output, redistributed under the
Open-Meteo licence terms (CC-BY 4.0 attribution to Open-Meteo.com and the underlying ECMWF/ERA5 data).
The day-ahead price series in data/da_entsoe_be.json is derived from the Belgian day-ahead auction as
published through the ENTSO-E transparency platform (document A44, bidding zone BZN|BE).

## Data acquisition

All measurements are public and keyless. Elia open data portal, datasets ods001 (load), ods031 (wind),
ods032 (solar to 2026-10-25, continuing as ods209) and ods134 (imbalance prices), under the Elia Open
Data Licence. Weather comes from the Open-Meteo previous-runs archive at the Belgian centroid
(50.494 N, 4.495 E), fields with the previous_day1 suffix, which is the value predicted 24 hours before
the valid time. build_dataset.py rebuilds the aligned file from the raw JSON extracts; the extracts
themselves are not redistributed here because they are large, and the endpoint and parameter list are
recorded in Section 4.8 of the manuscript.

## Scripts, in the order they are used

| Step | Script | Produces |
| --- | --- | --- |
| 1 | build_dataset.py | data/elia_aligned_hourly.csv, data/dataset_report.json, Tables 1-2 |
| 2 | run_pipeline.py | results/results_table.csv, Table 3 (splits) and the first baseline set |
| 3 | baselines2.py | results/baselines2.csv, Table 4 (persistence 24 h and 168 h, ridge, MLP, gradient boosting) and the net-load covariance decomposition |
| 4 | run_physics.py | results/physics_results.csv, Table 5 |
| 5 | mt_seeds.py | results/mt_seeds.csv and preds_mt/ (10 seeds, 18 cells) |
| 6 | mt_analyse.py | results/mt_seeds_summary.csv, Table 6 and its bootstrap intervals; its interval columns come from 2,000 draws on a single stream and are superseded by mt_stats.py, which produces the intervals reported in the paper |
| 7 | run_weather.py | results/weather_baseline.csv, weather_honest.csv, weather_perfect.csv, the weather columns of Table 7 |
| 8 | run_nwp.py | results/nwp_short_base.csv, nwp_short_nwp.csv, Table 7 |
| 9 | feasibility.py | results/feasibility.json, Table 8 |
| 10 | dispatch_full.py | results/dispatch_full.csv, Table 9 |
| 11 | quantile_cost.py | results/quantile_cost.csv, quantile_tau_sweep.csv, tau_hourly.csv, Table 10 and the settlement-implied level |
| 12 | rolling_quantile.py | results/rolling_tau.csv, the rolling-selection paragraph (realised prices) |
| 13 | covariance.py | results/netload_covariance.csv, the covariance paragraph |
| 14 | pv_sensitivity.py, pv_adjust.py | results/pv_tilt_sensitivity.csv, subsection 5.2.1 |
| 15 | figures_paper.py | figures for Figures 2 to 7 |
| 16 | fig_framework4.py | Figure 1 (PNG 600 dpi, SVG, PDF) |
| 17 | mt_stats.py | results/mt_stats.csv, Table 6b (block lengths 24/72/168/336 h, p-values, Holm correction) |
| 18 | gru_np.py, gru_run.py | results/gru_short_nwp_seed0.csv, _seed1.csv, _seed2.csv, the recurrent control reported in Section 7 (one run per seed, ~20-60 s per target); the seed-0 file reproduces results/gru_short_nwp.csv, the earlier single run, to every printed digit |
| 19 | wind_inverse_sensitivity.py | results/wind_inverse_sensitivity.csv and results/wind_inverse_mlp_seeds.csv, the wind-inverse identifiability discussion of Section 4.5.1 (one run per treatment and seed; the two CSVs tabulate those runs) |
| 20 | qh_full.py | results/qh_full.csv, the quarter-hourly settlement sensitivity reported in Section 7 |
| 21 | pv_reconcile.py | results/pv_ceiling_reconciliation.csv, the ceiling/mask reconciliation of Section 5.2.1 against Table 5 |
| 22 | dispatch_cost.py | results/dispatch_cost.csv, dispatch_asymmetry.csv, dispatch_timing.csv, the price-asymmetry and error-timing decompositions |
| 23 | run_multitask.py, multitask_np.py, nwp_mt.py, wx_mt.py | results/multitask_np.csv, multitask_physics.csv, nwp_multitask.csv, weather_multitask.csv, the single-run multi-task controls that precede the ten-seed protocol of Table 6 |

## Seeds

Fixed seeds are used throughout: seed 42 for the single-run tables, seeds 0 to 9 for the ten-seed
multi-task experiment in Table 6, and seeds 0, 1 and 2 for the three-seed recurrent control in Section 7. The bootstrap uses the generator seed 7 throughout: mt_analyse.py
draws 2,000 replicates at a 168-hour block length for the intervals first reported, and mt_stats.py
recomputes the 168-hour intervals with 1,000 replicates and adds the 24, 72 and 336-hour lengths, the
two-sided p-values and the Holm correction across the 18 cells that Table 6b reports. Table 6 and
Table 6b therefore agree cell by cell.

## Running it

No script contains an absolute path. `code/config.py` resolves the data, result and figure
directories from the location of the repository, and every script imports from it, so a fresh
clone runs where it stands:

    python code/build_dataset.py     # needs data/raw/, see "What is not included"
    python code/run_pipeline.py
    python code/baselines2.py
    ...
    python code/qh_full.py

and the full order is the table of scripts above. mt_seeds.py takes a time budget in seconds and is
resumable: it appends each finished (experiment, seed) pair to results/mt_seeds.csv and skips it on a
later run, so the ten-seed experiment can be completed in several sittings.

### What regenerates from this archive, and what does not

The result tables every manuscript table was generated from are shipped in `results/`, and
`code/tables.py` (in the manuscript repository) turns them into the manuscript's tables directly, so
every number in the paper is reproducible from this archive alone.

Re-running the modelling chain from scratch is a different matter. Three things are needed that the
archive does not ship, because they are large or are derived:

  - the four raw quarter-hourly Elia measurement extracts, for `build_dataset.py`;
  - the two quarter-hourly ENTSO-E A44 price exports for the Belgian zone, 2025 and 2026, for
    `qh_full.py`, to be placed in `data/raw/entsoe_a44_BE_2025.csv` and `_2026.csv` (the archive
    ships the hourly series derived from them in `data/da_entsoe_be.json`);
  - the quarter-hourly wind and PV series that `qh_full.py` reads, to be placed in
    `data/raw/wind_q.csv` and `data/raw/pv_q.csv`, in the columns the script reads (`datetime`,
    `offshoreonshore`, `measured` for wind; `datetime`, `measured` for PV); they are the 15-minute
    Elia extracts listed above, before the hourly averaging;
  - the intermediate prediction files that later steps consume (`results/preds_mt/`,
    `results/baselines2_preds.npz`), which are written by the earlier steps in the order above and
    are not shipped.

## Weather archive and its provenance

The NWP series is the Open-Meteo previous-runs forecast product at 50.494 N, 4.495 E, fields with
the `previous_day1` suffix (value predicted 24 hours before valid time). The exact request, the
field list with its units and non-null counts, the retrieval metadata and the SHA-256 of the
archived response are in `code/nwp_provenance.json`; the response is
`data/extracts/weather_nwp.json`; and `code/fetch_nwp.py` re-issues the request and compares the
fresh response field by field against the archive. No model identifier was requested or recorded,
so the archive is the default previous-runs chain and nothing more.

## Licence

Two licences, stated in LICENSE and LICENSE-CODE.

  - The code in `code/` is released under the MIT licence (LICENSE-CODE).
  - The assembled dataset, the downloaded extracts, the result tables and the figures are released
    under CC BY 4.0 (LICENSE), which is the Creative Commons Attribution 4.0 International legal
    code.

Neither licence adds anything to the third-party terms that apply to the redistributed material:
the Elia measurements and prices stay under the Elia Open Data Licence, the Open-Meteo extracts
under CC-BY 4.0 with attribution to Open-Meteo.com and the underlying ECMWF/ERA5 data, and the
day-ahead price series derives from the ENTSO-E transparency platform.

## What is not included

The raw quarter-hourly Elia measurement extracts, which are large and from which the assembled file is
built: load.csv (15 MB), wind.csv (23 MB), pv_old.csv (24 MB) and pv_new.csv (9.3 MB). Every table can
be regenerated from the assembled hourly file and the extracts in data/extracts/ without them; only a
from-scratch rebuild of the aligned dataset needs them, and build_dataset.py names the exact dataset,
field and aggregation for each. Also excluded: the DOCX/PDF build artefacts. The day-ahead price series is used in its realised form: the two source files
are quarter-hourly exports of the Belgian day-ahead auction (document A44, bidding zone BZN|BE) for 2025
and 2026, and the archive ships the hourly series derived from them rather than the exports.

## Day-ahead price

`code/da_price.py` is the single entry point for the day-ahead price. It fetches the Belgian
day-ahead series from the ENTSO-E transparency API (document A44, bidding zone 10YBE----------2),
validates coverage and plausibility, caches it at `data/da_entsoe_be.json` (the path `code/config.py`
defines), and exposes it
it through `rate(index)`, which returns an hourly array when a token or a cache is present and the
documented constant of 80 EUR/MWh otherwise. `dispatch_full.py` and `quantile_cost.py` both call
`rate()`, so a realised series replaces the constant without any other change; the constant sweep in
`dispatch_full.py` runs only on the constant path and is skipped when a realised series is in use.

Exercise the path without a key: `python code/da_price.py --stub`.
With a key: `python code/da_price.py --token <TOKEN>` (fetches, validates, caches), then re-run
`dispatch_full.py` and `quantile_cost.py`.
