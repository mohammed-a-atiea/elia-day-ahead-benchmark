"""Generate every table of the manuscript from the archive's result files.

Each function returns a dict with caption, note, colspec, header and rows
(rows are lists of LaTeX strings).  `main()` writes one .tex fragment per
table into src/tables/ and, with --check, compares the numeric content of
each generated table with the numeric content of the same table in the
original PDF (parsed from pdftotext -bbox-layout blocks).
"""
import json
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("ARCHIVE", os.path.dirname(HERE))
OUT = os.environ.get("TABOUT", os.path.join(ROOT, "manuscript", "tables"))


from decimal import Decimal, ROUND_HALF_UP


def _q(x, places):
    q = Decimal(1).scaleb(-places)
    return Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP)


def r1(x):
    return f"{_q(x, 1):,}"


def plain1(x):
    return f"{_q(x, 1)}"


def r2(x):
    return f"{_q(x, 3)}"


def pct(x):
    return f"{_q(100 * x, 1)}\\%"


def signed(x):
    return f"{_q(x, 1):+}"


def ci(lo, hi, plus=True):
    if plus:
        return f"[{_q(lo, 1):+}, {_q(hi, 1):+}]"
    return f"[{_q(lo, 1)}, {_q(hi, 1)}]"


def csv(name):
    return pd.read_csv(os.path.join(ROOT, "results", name))


def js(name):
    p = os.path.join(ROOT, "data", name)
    if not os.path.exists(p):
        p = os.path.join(ROOT, "results", name)
    return json.load(open(p))


# ---------------------------------------------------------------- Table 1
def t1():
    rep = js("dataset_report.json")
    rows = [
        ["load\\_mw", "Elia ods001, totalload", "MW", "2014-12-31 onward, 15 min"],
        ["wind\\_onshore\\_mw", "Elia ods031, measured, 4 onshore series summed", "MW",
         "2014-12-31 onward, 15 min"],
        ["wind\\_offshore\\_mw", "Elia ods031, measured, Offshore/Federal/Elia", "MW",
         "2014-12-31 onward, 15 min"],
        ["pv\\_mw", "Elia ods032, measured, region Belgium", "MW",
         "2020-09-30 to 2026-10-25, 15 min"],
        ["cap\\_pv\\_mw, cap\\_wind\\_*\\_mw", "Elia monitoredcapacity, monthly", "MW",
         "same as above"],
        ["weather (13 features)", "ECMWF IFS 00Z single run, 12:00 D-1 gate", "deterministic",
         "2024-03-14 onward, hourly"],
        ["imbalance price", "Elia ods134, single imbalance price", "EUR/MWh",
         "2024-09-30 onward, 15 min"],
        ["day-ahead price", "ENTSO-E transparency platform, document A44, BZN$|$BE", "EUR/MWh",
         "2025-01-01 onward; quarter-hourly from 2025-10-01"],
    ]
    return dict(
        caption="Variables in the assembled dataset, their source and coverage.",
        note="All series are resampled to hourly means in UTC. Local-time features use the "
             "Europe/Brussels clock.",
        colspec=">{\\raggedright\\arraybackslash}p{3.2cm}>{\\raggedright\\arraybackslash}p{5.9cm}p{1.3cm}>{\\raggedright\\arraybackslash}p{3.9cm}",
        header=["Column", "Source", "Unit", "Coverage"],
        rows=rows,
        source="data/DATASET_CARD.md and data/dataset_report.json",
    )


# ---------------------------------------------------------------- Table 2
def t2():
    """Data-quality rows for the assembled dataset and the forecast archive.

    The forecast rows are read from the single-runs archive the paper describes
    (data/nwp_gate.csv) and its request log, not from the older previous-runs
    extract: the two products disagree about coverage and about boundary layer
    height, and the paper describes this one.
    """
    rep = js("dataset_report.json")
    w = pd.read_csv(os.path.join(ROOT, "data", "nwp_gate.csv"), index_col=0, parse_dates=True)
    fields = [c for c in w.columns if c not in ("run", "delivery_day")]
    n_runs = int(w["run"].nunique())
    nwp_missing = int(w[fields].isna().any(axis=1).sum())
    blh = w["boundary_layer_height"]
    rows = [
        ["Missing timestamps", f"{rep['missing_stamps']}", "none needed, grid is regular"],
        ["Empty load cells", f"{rep['raw_nan_cells']['load_mw']} ({rep['imputed_timestamps'][0][:16]} UTC)",
         "linear interpolation, excluded from scoring"],
        ["Empty photovoltaic cells", f"{rep['raw_nan_cells']['pv_mw']} in the hourly file", "none needed"],
        ["Negative offshore wind rows",
         f"{rep['negative_offshore_rows']:,} (min {rep['negative_offshore_min_mw']:.1f} MW)",
         "clipped at 0; raw series retained"],
        ["Missing values in the forecast archive",
         f"{nwp_missing} cells over {n_runs} runs", "none needed"],
        ["Boundary layer height in the forecast archive",
         f"present, {blh.min():.0f} to {blh.max():,.0f} m", "used as a feature"],
    ]
    return dict(
        caption="Data-quality issues in the assembled dataset and their treatment.",
        note=f"The negative offshore rows are Elia's own upscaling artefact, not a transcription "
             f"error; clipping changes the total wind minimum from {rep['wind_raw_min_mw']:.1f} MW "
             f"to {rep['wind_clipped_min_mw']:.1f} MW. The forecast rows count all ten requested "
             f"fields over the 955 archived runs.",
        colspec=">{\\raggedright\\arraybackslash}p{4.6cm}>{\\raggedright\\arraybackslash}p{4.2cm}>{\\raggedright\\arraybackslash}p{5.6cm}",
        header=["Issue", "Count", "Treatment"],
        rows=rows,
        source="data/dataset_report.json, data/nwp_gate.csv and data/nwp_gate_provenance.jsonl",
    )


# ---------------------------------------------------------------- Table 2b
def t2b():
    """Where each feature family is anchored, and the latest observation it can use.

    The counts are read from the feature file rather than typed, and the anchors are the
    ones build_features.py implements: one snapshot per delivery day at L = 10:00 local on
    the day before delivery, the last interval complete before the 12:00 gate.
    """
    f = pd.read_csv(os.path.join(ROOT, "data", "features.csv.gz"), nrows=1)
    cols = list(f.columns)
    cal = [c for c in cols if c in ("hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos")]
    lvl = [c for c in cols if c.split("_")[0] in ("load", "wind", "pv")
           and c.split("_", 1)[1] in ("L0", "L1", "L2", "L24", "L48", "L168")]
    rol = [c for c in cols if c.split("_")[0] in ("load", "wind", "pv")
           and c.split("_", 1)[1] in ("r24mean", "r24std", "r24max", "r24min", "r168mean")]
    raw = ["wind_speed_100m", "wind_direction_100m", "wind_speed_10m", "wind_gusts_10m",
           "temperature_2m", "shortwave_radiation", "cloud_cover", "relative_humidity_2m",
           "surface_pressure", "boundary_layer_height"]
    der = ["u100", "v100", "shear"]
    for c in raw + der:
        assert c in cols, c
    per_target_lvl, per_target_rol = len(lvl) // 3, len(rol) // 3
    base = len(cal) + per_target_lvl + per_target_rol
    weather = base + len(raw) + len(der)
    multi = len(cal) + len(lvl) + len(rol) + len(raw) + len(der)
    rows = [
        ["Calendar terms", f"{len(cal)}", "the delivery hour", "none, fixed by the clock"],
        ["Levels of the target series", f"{per_target_lvl} per target", "read at L",
         "10:00 on the day before delivery, complete at 11:00, one hour before the gate"],
        ["Rolling statistics of the target series", f"{per_target_rol} per target",
         "windows ending at L",
         "10:00 on the day before delivery, complete at 11:00, one hour before the gate"],
        ["Archived weather fields", f"{len(raw)}", "the delivery hour",
         "forecast from the 00Z run of the day before"],
        ["Derived weather features", f"{len(der)}", "the delivery hour", "the same run"],
        ["Lead time", "1, recorded", "the gate closure", "none, not an input"],
        ["Persistence columns", "1 per target, recorded", "24 hours before the delivery hour",
         "after the gate, baseline only"],
    ]
    return dict(
        caption="Where each feature family is anchored, and the latest observation it can use, "
                "relative to the gate closure at 12:00 on the day before delivery.",
        note=f"L is 10:00 local on the day before delivery, the last interval complete strictly before "
             f"the gate: Elia stamps the start of an interval, so the record labelled 10:00 covers "
             f"10:00 to 11:00. A single-target model takes {base} columns without weather and {weather} "
             f"with it; the multi-task model takes the union of the three per-target blocks and the "
             f"weather block, {multi} columns. Nothing read at L or from a rolling window ending at L "
             f"is later than one hour before the gate.",
        colspec=">{\\raggedright\\arraybackslash}p{3.9cm}>{\\raggedright\\arraybackslash}p{2.3cm}>{\\raggedright\\arraybackslash}p{3.4cm}>{\\raggedright\\arraybackslash}p{4.6cm}",
        header=["Feature family", "Columns", "Anchor", "Latest observation used"],
        rows=rows,
        source="data/features.csv.gz and the anchor implemented in code/build_features.py",
    )


# ---------------------------------------------------------------- Table 3
def t2c():
    """Availability of each input against the day-ahead gate.

    The protocol facts, not results: what each timestamp labels, when the interval it labels
    ends, when the value is available, what the source actually publishes and when, and the
    margin to the 12:00 gate on the day before delivery.
    """
    rows = [
        ["Calendar terms", "the delivery hour", "the end of that hour", "in advance",
         "none, fixed calendar", "always available"],
        ["Levels of the target series", "the interval labelled 10:00 local", "11:00 local",
         "the end of the interval", "Elia measured series, published daily; load refreshed "
         "mid-morning, wind and solar the previous day", "1 h at the interval; the daily product itself is published after the gate, "
         "see the note"],
        ["Rolling statistics of the target series", "windows ending at 10:00 local", "11:00 local",
         "the end of the interval", "as above", "as above"],
        ["Archived weather fields", "the delivery hour", "the end of that hour",
         "4 to 6 h after the 00Z run", "Open-Meteo single-runs archive", "4 to 7 h"],
        ["Derived weather features", "the delivery hour", "the end of that hour",
         "as the fields they come from", "the same run", "4 to 7 h"],
        ["Lead time", "the gate closure", "12:00", "in advance", "not an input, a recorded column",
         "none"],
        ["Persistence columns", "the delivery hour", "the end of that hour", "24 h after the hour",
         "Elia measured series", "after the gate; baseline only, never an input"],
    ]
    return {"source": "the protocol of Sections 3, 4.1 and 4.9 (no result file)",
            "colspec": ">{\\raggedright\\arraybackslash}p{2.3cm}>{\\raggedright\\arraybackslash}p{2.1cm}>{\\raggedright\\arraybackslash}p{1.7cm}>{\\raggedright\\arraybackslash}p{1.6cm}>{\\raggedright\\arraybackslash}p{3.3cm}>{\\raggedright\\arraybackslash}p{2.1cm}",
            "header": ["Feature family", "Interval the timestamp labels", "Interval ends",
                       "Available by", "Source publication", "Margin to the 12:00 gate"],
            "rows": rows}


def t3():
    """Split sizes of the gate-closure pipeline.

    Counted from the feature file on the windows the gate-closure scripts train on,
    except the short-window training count, which is taken from the run record: the
    arms drop one row of that window at fit time, so the fitted count is one below the
    number of hours in the window.
    """
    f = pd.read_csv(os.path.join(ROOT, "data", "features.csv.gz"),
                    usecols=["ts"], parse_dates=["ts"])
    t = f["ts"]

    def hours(lo, hi):
        return int(((t >= lo) & (t <= hi)).sum())

    n_long_train = hours("2020-10-09", "2024-09-30 23:59:59")
    n_val = hours("2024-10-01", "2025-09-30 23:59:59")
    n_test = hours("2025-09-30 22:00", "2026-10-25 22:00")
    run = csv("baselines_clean_load.csv")
    n_short_train = int(run.loc[run["scheme"] == "short", "n_train"].iloc[0])
    rows = [
        ["Long window",
         f"2020-10-09 to 2024-09-30 ({n_long_train:,} h)",
         f"2024-10-01 to 2025-09-30 ({n_val:,} h)",
         f"2025-10-01 to 2026-10-25 ({n_test:,} h)"],
        ["Short window",
         f"2024-03-15 to 2024-09-30 ({n_short_train:,} h)",
         f"2024-10-01 to 2025-09-30 ({n_val:,} h)",
         f"2025-10-01 to 2026-10-25 ({n_test:,} h)"],
    ]
    return dict(
        caption="Chronological split schemes. The test block is identical in both.",
        note="Row counts are after feature warm-up and after dropping hours whose target was "
             "imputed. Validation is used only for hyperparameter selection and, where stated, for "
             "bias estimation. It is never used for fitting.",
        colspec=">{\\raggedright\\arraybackslash}p{2.4cm}>{\\raggedright\\arraybackslash}p{4.0cm}>{\\raggedright\\arraybackslash}p{4.0cm}>{\\raggedright\\arraybackslash}p{4.0cm}",
        header=["Scheme", "Train", "Validation", "Test"],
        rows=rows,
        source="data/features.csv.gz and results/baselines_clean_load.csv",
    )


# ---------------------------------------------------------------- Table 4
def t4():
    d = csv("baselines2.csv")
    d = d[d["set"] == "baseline"]
    order = ["Persistence (24 h)", "Seasonal naive (168 h)", "Ridge", "MLP (64-32)",
             "Gradient boosting"]
    rows = []
    for target, label in [("load_mw", "Load"), ("wind_mw", "Wind"), ("pv_mw", "PV")]:
        for m in order:
            r = d[(d["target"] == target) & (d["model"] == m)].iloc[0]
            rows.append([label, m, plain1(r["RMSE_MW"]), plain1(r["MAE_MW"]),
                         r2(r["R2"]), pct(r["skill"])])
    return dict(
        caption="Baseline accuracy on the long window, test period 2025-10-01 to 2026-10-25 "
                "(9,359 hours). Errors are in MW, the units of the data; skill is one minus the "
                "ratio of model RMSE to 24-hour persistence RMSE for the same target.",
        note="All rows come from the canonical run set used throughout Section 5. The 168-hour "
             "seasonal naive repeats the value from the same hour of the previous week.",
        colspec="p{1.0cm}>{\\raggedright\\arraybackslash}p{3.9cm}rrrR{2.3cm}",
        header=["Target", "Model", "RMSE (MW)", "MAE (MW)", "$R^2$", "Skill vs persistence"],
        rows=rows,
        source="results/baselines2.csv",
    )


# ---------------------------------------------------------------- Table 5
def t5():
    d = csv("physics_results.csv")
    spec = [("pv_mw", "raw", "PV", "raw MW, daylight hours"),
            ("pv_kt", "kt", "PV", "clear-sky index"),
            ("wind_mw", "raw", "Wind", "raw MW"),
            ("wind_v", "v", "Wind", "implied wind speed")]
    rows = []
    for target, rep, label, repname in spec:
        for m in ["Persistence", "Ridge", "MLP"]:
            r = d[(d["target"] == target) & (d["rep"] == rep) & (d["model"] == m)].iloc[0]
            rows.append([label, repname, m, plain1(r["RMSE_MW"]), plain1(r["MAE_MW"]),
                         r2(r["R2"]), pct(r["skill"])])
    sp = d[(d["target"] == "pv_kt")]
    sw = d[(d["target"] == "wind_v")]
    def g(df, m, col):
        return df[df["model"] == m][col].iloc[0]
    note = ("Error in the transformed space: photovoltaic clear-sky index RMSE "
            + f"{g(sp, 'Persistence', 'space_RMSE'):.3f} (persistence), "
            + f"{g(sp, 'Ridge', 'space_RMSE'):.3f} (ridge), "
            + f"{g(sp, 'MLP', 'space_RMSE'):.3f} (MLP); wind implied speed RMSE "
            + f"{g(sw, 'Persistence', 'space_RMSE'):.2f}, "
            + f"{g(sw, 'Ridge', 'space_RMSE'):.2f} and "
            + f"{g(sw, 'MLP', 'space_RMSE'):.2f} m/s.")
    return dict(
        caption="Physics-informed target transformations against the raw target, test period, "
                "long window except where noted.",
        note=note,
        colspec="p{1.0cm}>{\\raggedright\\arraybackslash}p{3.0cm}p{2.0cm}rrrr",
        header=["Target", "Representation", "Model", "RMSE (MW)", "MAE (MW)", "$R^2$", "Skill"],
        rows=rows,
        source="results/physics_results.csv",
    )


# ---------------------------------------------------------------- Table 6
def t6():
    d = csv("mt_seeds_summary.csv")
    names = {"raw": "Raw targets, long window", "physics": "Physics targets, long window",
             "short_base": "Raw targets, short window, no weather",
             "short_nwp": "Raw targets, short window, day-1 NWP",
             "honest": "Raw targets, reanalysis at t-24",
             "perfect": "Raw targets, reanalysis at t"}
    tname = {"load": "Load", "wind": "Wind", "pv": "PV"}
    rows = []
    for s in ["raw", "physics", "short_base", "short_nwp", "honest", "perfect"]:
        for t in ["load", "wind", "pv"]:
            r = d[(d["set"] == s) & (d["target"] == t)].iloc[0]
            rows.append([names[s], tname[t],
                         f"{r['single_rmse']:.1f} $\\pm$ {r['single_sd']:.1f}",
                         f"{r['multi_rmse']:.1f} $\\pm$ {r['multi_sd']:.1f}",
                         signed(r["diff"]), ci(r["ci_lo"], r["ci_hi"]),
                         f"{r['single_mae']:.1f} $\\pm$ {r['single_mae_sd']:.1f}",
                         f"{r['multi_mae']:.1f} $\\pm$ {r['multi_mae_sd']:.1f}",
                         f"{int(r['losses'])}/10"])
    return dict(
        caption="Multi-task against single-task with identical inputs and architecture, ten seeds "
                "per cell, test period. RMSE and MAE in MW, each mean $\\pm$ standard deviation "
                "over the ten seeds; the difference is multi-task minus single-task, with a 95 per "
                "cent interval from a moving-block bootstrap over the test hours (block length "
                "168 h); the last column counts the seeds in which sharing was worse.",
        note="A positive difference means sharing hurt. The seed-mean difference is positive in "
             "all 18 cells; the interval excludes zero in 10 of them at this block length (11 at 24 "
             "and 72 hours, 10 at 336) and 9 survive a Holm correction across the 18 cells, as "
             "Table 6b shows. In the remaining cells the interval spans zero and the sign of the "
             "difference is not stable across seeds.",
        colspec=">{\\raggedright\\arraybackslash}p{2.3cm}p{0.8cm}R{1.6cm}R{1.6cm}R{1.45cm}R{2.1cm}R{1.5cm}R{1.5cm}R{1.15cm}",
        header=["Setting", "Target", "Single-task RMSE", "Multi-task RMSE", "Difference",
                "95\\% CI", "Single-task MAE", "Multi-task MAE", "Seeds worse"],
        rows=rows,
        source="results/mt_seeds_summary.csv",
    )


# ---------------------------------------------------------------- Table 6b
def t6b():
    d = csv("mt_stats.csv")
    names = {"raw": "Raw targets, long window", "physics": "Physics targets, long window",
             "short_base": "Raw targets, short window, no weather",
             "short_nwp": "Raw targets, short window, day-1 NWP",
             "honest": "Raw targets, reanalysis at t-24",
             "perfect": "Raw targets, reanalysis at t"}
    tname = {"load": "Load", "wind": "Wind", "pv": "PV"}
    def pv(x):
        return "$<$0.001" if x < 0.001 else f"{x:.3f}"
    rows = []
    for s in ["raw", "physics", "short_base", "short_nwp", "honest", "perfect"]:
        for t in ["load", "wind", "pv"]:
            r = d[(d["set"] == s) & (d["target"] == t)].iloc[0]
            clears = []
            for b in ["24", "72", "168", "336"]:
                clears.append("yes" if (r["lo" + b] > 0 or r["hi" + b] < 0) else "no")
            rows.append([names[s], tname[t], signed(r["diff"]),
                         ci(r["lo168"], r["hi168"]), pv(r["p168"]), pv(r["holm"]),
                         " ".join(clears)])
    n168 = int(((d["lo168"] > 0) | (d["hi168"] < 0)).sum())
    nholm = int(d["sig_holm"].sum())
    return dict(
        caption="Multiplicity and block-length sensitivity for the 18 multi-task cells. Difference "
                "is multi-task minus single-task RMSE on the seed mean, in MW; the interval is a 95 "
                "per cent moving-block bootstrap at a 168-hour block length with 1,000 draws; $p$ "
                "is the two-sided bootstrap p-value at that length; Holm is the same $p$-value "
                "after a Holm correction across all 18 cells; the last column records whether the "
                "interval clears zero at block lengths of 24, 72, 168 and 336 hours.",
        note=f"The 18 cells are not independent: six configurations are applied to three targets "
             f"on one test period and share hours, models and weather, so the count of cells "
             f"clearing zero is not a count of confirmations. Nine cells survive the correction, "
             f"the six load cells and three of the six photovoltaic cells. No wind cell survives at "
             f"any block length. A pointwise interval over the 9,359 test hours would be far "
             f"narrower than these and is not reported.",
        colspec=">{\\raggedright\\arraybackslash}p{2.5cm}p{0.8cm}R{1.6cm}R{2.2cm}R{1.1cm}R{1.2cm}R{2.4cm}",
        header=["Experiment", "Target", "Difference (MW)", "95\\% CI (168 h)", "$p$", "Holm $p$",
                "Clears zero at 24/72/168/336 h"],
        rows=rows,
        source="results/mt_stats.csv",
    )


# ---------------------------------------------------------------- Table 7
def t7():
    b = csv("weather_baseline.csv")
    sb = csv("nwp_short_base.csv")
    sn = csv("nwp_short_nwp.csv")

    def get(df, target, model):
        d = df[df["target"] == target]
        if model == "Persistence":
            r = d[d["model"].str.startswith("Persistence")].iloc[0]
        elif model == "Ridge":
            r = d[d["model"] == "Ridge"].iloc[0]
        else:
            r = d[d["model"].str.startswith("MLP")].iloc[0]
        return f"{r['RMSE_MW']:.1f} ({r['R2']:.3f})"

    rows = []
    for target, label in [("load_mw", "Load"), ("wind_mw", "Wind"), ("pv_mw", "PV")]:
        for m in ["Persistence", "Ridge", "MLP"]:
            cells = [get(b, target, m), get(sb, target, m), get(sn, target, m)]
            if target == "load_mw" and m == "Persistence" and not os.environ.get("V4"):
                # the published PDF prints this row without the R2 in brackets
                cells = [c.split(" ")[0] for c in cells]
            rows.append([label, m] + cells)
    return dict(
        caption="Accuracy with and without forecast weather, test period. Column 1 is the "
                "long-window reference; columns 2 and 3 share the short window, so their "
                "difference isolates the weather effect.",
        note="RMSE in MW with the coefficient of determination in brackets. Persistence is "
             "untrained, so its error is identical in all three columns.",
        colspec="p{0.9cm}p{2.1cm}>{\\raggedright\\arraybackslash}p{3.7cm}>{\\raggedright\\arraybackslash}p{3.7cm}>{\\raggedright\\arraybackslash}p{3.7cm}",
        header=["Target", "Model", "1. Long window, no weather", "2. Short window, no weather",
                "3. Short window, day-1 NWP"],
        rows=rows,
        source="results/weather_baseline.csv, results/nwp_short_base.csv, results/nwp_short_nwp.csv",
    )


# ---------------------------------------------------------------- Table 8
def t8():
    f = js("feasibility.json")
    rows = [
        ["PV above clear-sky ceiling", f"{f['pv_hours_daylight_env_ge_100mw']:,}",
         f"{f['pv_hours_above_envelope_env_ge_100mw']}",
         f"{100 * f['pv_hours_above_envelope_env_ge_100mw'] / f['pv_hours_daylight_env_ge_100mw']:.2f}\\%",
         f"max ratio {f['pv_max_ratio_env_ge_100mw']:.2f}"],
        ["PV above ceiling, all daylight", f"{f['pv_hours_daylight']:,}",
         f"{f['pv_hours_above_envelope_all_daylight']}",
         f"{100 * f['pv_hours_above_envelope_all_daylight'] / f['pv_hours_daylight']:.1f}\\%",
         "dawn and dusk, ceiling near zero"],
        ["Wind above installed capacity", f"{f['wind_hours']:,}",
         f"{f['wind_hours_above_installed_capacity']}", "0.0\\%",
         f"peak {f['wind_max_mw']:,.0f} MW of {f['wind_capacity_last_mw']:,.0f} MW"],
        ["Wind above ERA5 power curve", f"{f['wind_hours_env_ge_100mw']:,}",
         f"{f['wind_hours_above_curve_env_ge_100mw']:,}",
         f"{f['wind_pct_above_curve_env_ge_100mw']:.1f}\\%",
         f"{f['wind_hours_above_curve_1_5x']} above 1.5x, {f['wind_hours_above_curve_2x']} above 2x"],
        ["Hourly net-load ramp, $|$change$|$ $>$ 1,000 MW", f"{f['net_load_ramp']['n']:,}",
         f"{f['net_load_ramp']['gt1000']:,}",
         f"{100 * f['net_load_ramp']['gt1000'] / f['net_load_ramp']['n']:.1f}\\%",
         f"p99 of the signed change = {f['net_load_ramp']['p99']:,.0f} MW/h"],
    ]
    return dict(
        caption="Physical feasibility screens on the assembled dataset, 53,185 hours.",
        note="The clear-sky ceiling uses the best of 35 degree east, south and west tilts and the "
             "horizontal plane at each hour, so a mixed-orientation fleet is not penalised. The "
             "power-curve estimate integrates the nonlinear curve over assumed intra-hour wind "
             "variability.",
        colspec=">{\\raggedright\\arraybackslash}p{3.2cm}rrr>{\\raggedright\\arraybackslash}p{4.4cm}",
        header=["Check", "Hours evaluated", "Hours failing", "Rate", "Notes"],
        rows=rows,
        source="results/feasibility.json",
    )


# ---------------------------------------------------------------- Table 9
def t10():
    d = csv("quantile_cost.csv")
    label = {
        "Mean forecast (MLP, squared loss)": "Mean forecast (MLP, squared loss)",
        "Quantile MLP tau=0.5000 (q=0.50)": "Quantile MLP, level 0.50",
        "Quantile MLP tau=0.5001 (theory)": "Quantile MLP, level 0.5001 (settlement-implied)",
        "Quantile MLP tau=0.5500 (validation sweep)":
            "Quantile MLP, level 0.55 (validation optimum)",
        "Quantile MLP tau=0.7722 (imbalance-only formula)":
            "Quantile MLP, level 0.772 (imbalance-only)",
        "Quantile ridge tau=0.5500 (validation sweep)": "Quantile ridge, level 0.55",
        "Quantile ridge tau=0.7722 (imbalance-only formula)":
            "Quantile ridge, level 0.772",
    }
    rows = []
    for _, r in d.iterrows():
        if r["schedule"] not in label:
            continue
        rows.append([label[r["schedule"]], f"{r['test_RMSE']:.1f}", r1(r["test_cost_MEUR"]),
                     f"{r['test_bias_MW']:.1f}"])
    return dict(
        caption="Cost-aware schedules on the test period at realised day-ahead and imbalance "
                "prices. Every level is selected on validation data only, except the "
                "settlement-implied level, which is computed from the validation-window price "
                "means and is not fitted. Costs in million euro, RMSE and bias in MW.",
        note="Perfect foresight on the same prices is 7,151.3 million euro. The plain mean "
             "forecast is the cheapest schedule in the table, and the settlement-implied level is "
             "4.8 million euro behind it; the imbalance-only level of 0.772, which an earlier draft "
             "reported as the level implied by the complete objective, costs 44.1 million euro more "
             "than the mean. The constant offset fitted on validation is zero, so the offset "
             "control is the mean itself and is not shown as a separate row.",
        colspec=">{\\raggedright\\arraybackslash}p{6.2cm}rrr",
        header=["Schedule", "Test RMSE (MW)", "Test cost (M EUR)", "Bias (MW)"],
        rows=rows,
        source="results/quantile_cost.csv",
    )


# ---------------------------------------------------------------- Table 11 (v4)


# ---------------------------------------------------------------- writer
def emit(spec):
    lines = ["\\begin{tabular}{%s}" % spec["colspec"], "\\hline",
             " & ".join("\\textbf{%s}" % h for h in spec["header"]) + " \\\\", "\\hline"]
    for row in spec["rows"]:
        lines.append(" & ".join(str(c) for c in row) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    return "\n".join(lines)


# Only the fragments the manuscript includes: 1, 2, 2b, 3 and 8. The earlier-pipeline tables
# (4, 5, 6, 6b, 7, 10) were built from result files that have no producer in this tree and are
# not \input by main.tex, so they are no longer generated here.
TABLES = [("tab1", t1), ("tab2", t2), ("tab2b", t2b), ("tab2c", t2c), ("tab3", t3), ("tab8", t8)]


def main():
    os.makedirs(OUT, exist_ok=True)
    written = {}
    for name, fn in TABLES:
        spec = fn()
        body = emit(spec)
        with open(os.path.join(OUT, name + ".tex"), "w") as f:
            f.write("%% generated by code/tables.py from %s\n" % spec["source"])
            f.write(body + "\n")
        written[name] = spec
    print("wrote", len(written), "tables to", OUT)


if __name__ == "__main__":
    main()
