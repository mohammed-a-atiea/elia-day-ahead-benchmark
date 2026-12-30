# Day-ahead forecasting benchmark: Belgian system, 2020-2026

Code, data and results for the manuscript *A conditional gain from multi-task learning under
physics-guided targets, and why forecast accuracy does not rank settlement cost*.

Every table and figure in the paper is produced by a script in `code/` from a file in `results/`.
Nothing takes an absolute path: `code/config.py` resolves the directories from the location of the
tree, so a fresh clone runs without editing. The mapping from artefact to script is in the table
below, and `code/table_map.py` prints it from the header line of each table file.

## Two generations, and which one produces what

The tree carries two generations of scripts and the difference matters when reading it.

The **current pipeline** is the gate-closure work: `build_features.py` assembles the feature file,
`baselines_clean.py` and `mlp_baselines_std.py` fit the single-target baselines, `phys_table.py` and
`phys_learners.py` the physics-guided arms, `mt_gate.py` the multi-task grid, `settlement_full.py`
and `settlement_gate.py` the settlement, and the `tables_*.py` scripts turn the result files into
the table fragments the manuscript includes. These produce every number in Sections 5 and 6.

The **earlier pipeline** is the V4 work still used for the dataset and the descriptive tables:
`build_dataset.py` builds the assembled hourly file from the Elia extracts, `tables.py` produces the
data-source, coverage, split and feasibility tables, and `figures_paper.py` produces the dataset and
forecast figures. Those scripts are kept because their artefacts are still in the paper; they are
not superseded.

## Tables

| Artefact | Script | Reads |
|---|---|---|
| Table 1, data sources | `code/tables.py` | `data/DATASET_CARD.md`, `data/dataset_report.json` |
| Table 2, coverage | `code/tables.py` | `data/dataset_report.json`, `data/nwp_gate.csv`, `data/nwp_gate_provenance.jsonl` |
| Table 2b, feature anchors | `code/tables.py` | `data/features.csv.gz` |
| Table 2c, input availability against the gate | `code/tables.py` | the protocol of Sections 3, 4.1 and 4.9 (no result file) |
| Table 3, splits | `code/tables.py` | `data/features.csv.gz`, `results/baselines_clean_load.csv` |
| Table 4, baselines | `code/tables_v8_std.py` | `results/baselines_v8_std.csv` |
| Table 5, 5b, physics-guided | `code/tables_v8.py` | `results/phys_table.csv`, `results/mt_gate_rescored.csv` |
| Table 5c, ceiling sensitivity | `code/tables_v8.py` | `results/ceiling_sensitivity.csv` |
| Table 6, multi-task grid | `code/tables_v8.py` | `results/mt_gate_rescored.csv` |
| Table 6b, bootstrap | `code/tables_v8.py` | `results/mt_bootstrap_2d_corrected.csv` |
| Table 6c, block-length intervals | `code/tables_v8.py` | `results/mt_bootstrap_2d_block24.csv`, `results/mt_bootstrap_2d_block168.csv`, `results/mt_bootstrap_2d_block336.csv` |
| Table 7, with and without weather | `code/tables_v8_std.py` | `results/baselines_v8_std.csv`, `results/boosting_components.csv` |
| Table 8, feasibility screens | `code/tables.py` | `results/feasibility.json` |
| Table 9, settlement | `code/tables_v8.py` | `results/settlement_gate_two_stage.csv`, `results/settlement_boosting.csv` |
| Table 10, ramp and calm hours | `code/tables_v8.py` | `results/ramp_cost_denominator.csv` |
| Table 11, spatial input | `code/tables_v8.py` | `results/spatial_wind_ridge_union.csv`, `results/spatial_wind_nn_union.csv` |
| Table 12, spread regimes | `code/tables_v8.py` | `results/settlement_regimes.csv` |
| Table 12b, rank correlation by regime | `code/table11b.py` | `results/settlement_regimes.csv`, and `results/settlement_gate_two_stage.csv` for the whole-block values it prints beside the table |
| not part of the paper: `v8_tab12.tex`, the quarter-hourly settlement table from an earlier version | `code/tables_v8.py` | `results/qh_gate.csv` |

`code/tables.py` also writes `tab4_earlier.tex` and `tab7_earlier.tex`, the earlier pipeline's
versions of Tables 4 and 7. The paper does not use them; its Tables 4 and 7 are the ones
`code/tables_v8_std.py` writes.

`code/tables_v8.py` also writes `v8_tab12.tex`, the quarter-hourly settlement sensitivity that
Section 5.6 discusses in the text but that is not printed as a table. The fragment file names predate
the last renumbering and are not table numbers: Table 10 is `v8_tab12_ramp.tex`, Table 11 is
`v8_tab_spatial.tex`, Table 12 is `v8_tab_regimes.tex` and Table 12b is `v8_tab11b.tex`. The mapping
in `code/table_map.py` is the authority.

## Figures

| Artefact | Script | Reads |
|---|---|---|
| Figure 1, design | `code/fig1_v8.py` | none (schematic) |
| Figure 2, dataset | `code/figures_paper.py` | `data/elia_aligned_hourly.csv` |
| Figure 3, test period | `code/figures_paper.py` | `results/test_preds.csv` |
| Figure 4, wind controls | `code/fig3_v8.py` | `results/baselines_clean_wind.csv`, `results/weather_controls.csv` |
| Figure 5, feasibility panels (a), (b) | `code/figs_v8.py` | `data/elia_aligned_hourly.csv`, `data/features.csv.gz` |
| Figure 6, ramp and variability panels (a), (b) | `code/figs_v8.py` | same |
| Figure 7, rank divergence | `code/figs_cost_v8.py` | `results/settlement_gate_two_stage.csv` |
| Figure 8, cost against the bound | `code/figs_cost_v8.py` | `results/settlement_gate_two_stage.csv` |

## Result files and their producers

The scripts in the previous two tables turn result files into fragments and figures. The result
files themselves come from the runs below, which are named here so that every script in `code/`
appears somewhere a reader can find it.

| Result file | Script | What it produces | Read by |
|---|---|---|---|
| `results/feasibility.json` | `code/feasibility.py` | physical feasibility screens on the assembled hourly file | Table 8 |
| `results/ceiling_sensitivity.csv` | `code/ceiling_sensitivity.py` | the photovoltaic result under four clear-sky envelope definitions | Table 5c |
| `results/ramp_cost_denominator.csv` | `code/ramp_cost_denominator.py` | hours, spread and error by ramp and calm regime, with the cost per MWh of error | Table 10 |
| `results/mt_gate_rescored.csv` | `code/rescore_phys.py` | the multi-task grid rescored against the target units the paper reports | Tables 5, 5b, 6 |
| `results/spatial_wind_ridge_union.csv` | `code/spatial_wind.py` | spatial wind input, ridge arms | Table 11 |
| `results/spatial_wind_nn_union.csv` | `code/spatial_wind_nn.py` | neural confirmation of the spatial wind result, same net and budget | Table 11 |
| `results/spatial_bootstrap.csv` | `code/spatial_bootstrap.py` | paired seed and moving-block intervals for the spatial wind differences | the spatial paragraph of Section 5.7 |
| `results/spatial_preds_*.npz` | `code/spatial_wind.py`, `code/spatial_wind_nn.py` | the test-period predictions the spatial bootstrap resamples | `code/spatial_bootstrap.py` |
| `results/wind_inverse_reconstruction.json` | `code/wind_inverse_reconstruction.py` | observed power through the curve and back, with the domain counts | the reconstruction sentence of Section 5.2 |
| `results/settlement_regimes_decomp.csv` | `code/regimes_decomp.py` | bias part and demeaned part of the schedule-dependent term by regime | Table 12 |
| `results/weather_controls.csv` | `code/weather_controls.py` | lagged and target-hour observed weather controls on the short window | Figure 4 |
| `results/baselines_gate_*.csv`, `results/test_preds_gate_*.csv` | `code/run_baselines.py` | single-target baselines at the gate-closure origin | the gate-closure arms the settlement scripts read |
| `results/qh_gate.csv`, `results/qh_gate_decomp.csv` | `code/qh_gate.py` | quarter-hourly sensitivity at the gate-closure origin, single imbalance price | the quarter-hourly paragraph of Section 5.6 |
| none, prints its result | `code/envelope_exact.py` | the hour-by-hour envelope arithmetic behind the reported photovoltaic gain | the megawatt gain quoted with Table 5 |

## Reproducing

```
export ENTSOE_TOKEN=...             # Transparency Platform web API token, for the line below only
python3 code/fetch_day_ahead_prices.py  # day-ahead prices, fetched rather than redistributed
python3 code/build_dataset.py        # assembled hourly file from the Elia extracts
python3 code/build_features.py       # feature file at the gate-closure origin
python3 code/baselines_clean.py all  # single-target baselines
python3 code/mlp_baselines_std.py load|wind|pv
python3 code/phys_table.py           # physics-guided arms
python3 code/mt_gate.py              # multi-task grid
python3 code/bootstrap_2d.py         # two-dimensional bootstrap
python3 code/settlement_full.py      # settlement at realised prices
for m in base_low base_high excl incl_low incl_high; do python3 code/wind_inverse_sensitivity.py $m; done
for s in 43 44; do MLPSEED=$s python3 code/wind_inverse_sensitivity.py base_low; done
python3 code/wind_inverse_tabulate.py  # the two wind-inverse tables
python3 code/tables.py                # Tables 1, 2, 2b, 3, 8, and the earlier-pipeline 4 and 7
python3 code/tables_v8_std.py         # Tables 4 and 7
python3 code/tables_v8.py             # Tables 5, 5b, 5c, 6, 6b, 6c, 9, 10, 11
python3 code/table11b.py              # Table 12b, and the whole-block correlations the text quotes
python3 code/table_map.py             # the mapping above, read from the table files
python3 code/fig1_v8.py; python3 code/figures_paper.py; python3 code/fig3_v8.py; python3 code/figs_v8.py; python3 code/figs_cost_v8.py  # Figures 1 to 8

Dependencies: the exact versions that ran are pinned in `code/environment.txt` (Python 3.10.12,
numpy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, matplotlib 3.10.9). scikit-learn is needed by
`tables_v8_std.py` and `ceiling_sensitivity.py`; without it Tables 4, 7 and 5c cannot be produced,
although the other eleven can.
```

The manuscript source is in `manuscript/`: `main.tex`, the fragments in
`manuscript/tables/`, the figures in `manuscript/figures/`, and `BUILD.md`, which gives the build
command. The built PDF is not in the tree. The table and figure scripts write their output into `manuscript/tables/`
and `manuscript/figures/`, which they create if absent, so a fresh clone regenerates the fragments
and figures without editing anything. The build is `pdflatex` twice, single column, with no
shell-escape or external tool requirement.

## What is in the tree, and what is not

In: the scripts above, the result files every table is generated from, the multi-task prediction
arrays under `results/mt_preds/` that the bootstrap reads, the feature file and the assembled hourly
file, the Elia price extracts, the single-runs forecast archive `data/nwp_gate.csv` with its request
log `data/nwp_gate_provenance.jsonl`, the Elia day-ahead forecast pulls under
`data/raw/elia_forecast/` that `build_elia_reference.py` reads so the operator reference builds with
no network, and the correction log.

Out: the four raw quarter-hourly Elia measurement extracts. They are large and are redistributed by
Elia under its own licence, so they are not shipped. The assembled hourly file
`data/elia_aligned_hourly.csv` ships instead, and a reader who wants to rebuild it from source needs
the portal extract placed at `data/raw/<name>.csv`, which is the path `build_dataset.py` reads.
Out as well: the day-ahead prices, `data/drive_a.csv`, `data/drive_b.csv` and
`data/da_entsoe_be.json`. They are third-party data that this repository does not redistribute;
`code/fetch_day_ahead_prices.py` rebuilds all three from the Transparency Platform under its own
terms, and the settlement tables need that download first. Also out: the intermediate prediction
dumps that no shipped script reads, and the diagnostic scripts used while checking the pipeline,
which produce nothing the paper reports. The one prediction dump that is shipped,
`results/test_preds.csv`, is there because Figure 3 is drawn from it.

The settlement numbers in Tables 9, 10 and 11 and Figures 7 and 8 come from the gate-closure path:
`settlement_gate.py`, `settle_boosting.py`, `spread_regimes.py` and the spatial runs write
`results/settlement_gate_two_stage.csv`, `results/settlement_boosting.csv`,
`results/settlement_regimes.csv` and the two spatial union files, and `tables_v8.py` and
`figs_cost_v8.py` turn them into the table fragments and the two figures. The earlier generation's
settlement script is not shipped, and the tables it produced are not part of the paper.

## Data and licences

Measurements and imbalance prices: Elia open data (ods001, ods031, ods032, ods134) under the Elia
Open Data Licence. Day-ahead prices: the ENTSO-E Transparency Platform, document A44 for the Belgian
bidding zone, published under Article 12.1(d) of Regulation (EU) 543/2013. The prices belong to the
power exchange that publishes them, and they are not on ENTSO-E's list of data available for free
re-use, so they are not redistributed here: anyone reproducing the settlement tables obtains them
from the Transparency Platform under its terms, and `code/fetch_day_ahead_prices.py` performs that
download and writes the three files the settlement path reads. Weather: Open-Meteo single-runs
forecast and reanalysis, redistributed under CC BY 4.0 with attribution to Open-Meteo and to ECMWF.
Code under the MIT licence (`LICENSE-CODE`); assembled data, Elia extracts, result tables and figures
under CC BY 4.0 (`LICENSE`). `CORRECTIONS.md` records what changed between versions.
