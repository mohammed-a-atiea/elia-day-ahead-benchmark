import os
"""Sweep the rebuilt PDF for every string the rebuild superseded.

Each entry is a literal that described the pre-rebuild result. The sweep prints the count in the
extracted text of the built PDF so that a clean run is evidence, not an assurance.
"""
import re, subprocess, sys

PDF = f"{G}/manuscript/main.pdf"
txt = subprocess.run(["pdftotext", PDF, "-"], capture_output=True, text=True).stdout
flat = re.sub(r"\s+", " ", txt)

SUPERSEDED = [
    # settlement accounting
    ("355.5", "old oracle gap"), ("78.9", "old spread across schedules"), ("54.2", "old spread"),
    ("123.3", "old cost of being wrong"), ("7,424.6", "old mean-forecast cost"),
    ("7,286.4", "old bill total"), ("7,151.3", "old perfect-foresight bound"),
    ("1.1 per cent", "old spread share"), ("4.8 per cent", "old oracle share"),
    ("0.900", "old rank correlation"), ("minus 0.300", "old rank correlation"),
    ("one crossing", "old single crossing"), ("single crossing", "old single crossing"),
    ("five schedules", "old five-model set"), ("five principal schedules", "old five-model set"),
    ("five models", "old five-model set"),
    # quarter-hourly
    ("6.3 to 6.9", "old quarter-hourly move"), ("0.09 per cent", "old quarter-hourly share"),
    # multi-task
    ("18 cells", "old eighteen-cell grid"), ("all 18", "old eighteen-cell grid"),
    ("10 of them at this block length", "old resolution count"),
    ("Nine cells survive", "old Holm correction claim"),
    ("six load cells", "old Holm correction claim"),
    ("failed outright", "old multi-task verdict"),
    # physics
    ("50.4 MW", "old PV gain"), ("110.9 MW", "old network gain"), ("67.0 MW", "old MLP degradation"),
    ("two learners of three", "old learner split"), ("learner-dependent", "old learner split"),
    ("1,142.6", "old PV ridge"), ("1,092.2", "old PV ridge transformed"),
    ("1,194 to 772", "old wind weather effect"), ("0.180 to 0.658", "old R2 pair"),
    ("1,196.3", "old trunk wind"),
    # quantile
    ("0.5001", "withdrawn quantile level"), ("4.8 million euro", "withdrawn quantile gain"),
    ("39 million", "withdrawn quantile comparison"),
    # dates and counts
    ("February 2024", "old archive start"), ("1 February 2024", "old archive start"),
    ("eight months", "old training length"), ("9,359", "old block length"), ("389.96", "old block length"),
    ("previous-runs archive", "old product name"), ("previous-runs service", "old product name"),
    # terminology
    ("physics-informed", "old term"), ("Physics-informed", "old term"),
    # Table 7 and the weather claim at the pre-gate origin
    ("1,194.4", "old Table 7 wind, short window"), ("771.7", "old Table 7 wind with weather"),
    ("855.3", "old Table 7 PV, short window"), ("669.7", "old Table 7 PV with weather"),
    ("1,206.9 to 771.7", "old weather claim"), ("reduction of 35.4 per cent", "old weather claim"),
    ("closes 35 per cent", "old weather claim"), ("795.7", "old perfect-weather reference"),
    ("1,176.7", "old lagged control"), ("1,179.1", "old lagged control"),
    ("1,429.1", "old persistence, wind"), ("1,276.5", "old Table 7 MLP wind"),
    ("1,291.7", "old Table 7 MLP wind with weather"), ("793.2", "old Table 7 MLP wind with weather"),
    ("827.9", "old Table 7 PV ridge"), ("854.3", "old Table 7 PV MLP"), ("907.6", "old Table 7 PV MLP"),
    ("674.6", "old Table 7 PV MLP with weather"), ("398.8", "old Table 7 load MLP"),
    ("572.7", "old Table 7 load MLP"), ("682.8", "old Table 7 load MLP with weather"),
    ("473.1", "old Table 7 load ridge"), ("491.1", "old Table 7 load ridge"),
    ("498.7", "old Table 7 load ridge with weather"),
    ("732.9", "old persistence, load"), ("950.7", "old persistence, PV"),
    # Table 4 at the pre-gate origin
    ("388.7", "old Table 4 boosting, load"), ("1,085.7", "old Table 4 boosting, PV"),
    ("1,261.3", "old Table 4 boosting, wind"), ("640.3", "old Table 4 seasonal naive, load"),
    ("1,760.9", "old Table 4 seasonal naive, wind"), ("1,230.3", "old Table 4 seasonal naive, PV"),
    ("508.0", "old Table 4 MAE, load persistence"), ("1,061.3", "old Table 4 MAE, wind persistence"),
    ("444.6", "old Table 4 MAE, PV persistence"), ("0.914", "old Table 4 R2, load MLP"),
    ("0.918", "old Table 4 R2, load boosting"),
    # multi-task and interval wording superseded by the gate
    ("169 MW of error on photovoltaic", "old multi-task claim without the block distinction"),
    ("interaction interval", "old interval wording"),
    # audit of build 9e98e8f6, 27 December 2026
    ("Section 4.5.1", "dead section reference"), ("largely agree", "old intro clause"),
    ("about twice", "old ramp claim"), ("nine positive-spread", "old month count"),
    ("one to two per cent", "old model-dependent range"), ("85 to 117", "untraceable range"),
    ("30 to 65 MW", "old comparison"), ("factor of 10.8", "untraceable factor"),
    ("incremental price", "old two-price rule"), ("decremental price", "old two-price rule"),
    ("marginal incremental price when the schedule is short", "old two-price rule"),
    ("51.49", "old decremental price"), ("6,982.9", "old worked example"),
    ("5,917.5", "old worked example"), ("3,468.3", "old worked example"),
    ("0.731 million", "old worked example"), ("0.141 million", "old worked example"),
    ("7,151.3", "old perfect-foresight bound"), ("7,507", "old Figure 8 bar"),
    ("390.04", "old block label"), ("(c) Hourly", "old Figure 6 panel letter"),
    ("quantile ridge", "withdrawn quantile model"), ("default previous-runs chain", "old provenance claim"),
    ("previous-runs forecast service", "old provenance claim"),
    # second audit, 27 December 2026
    ("11 fields", "old weather count"), ("12 weather features", "old weather count"), ("5,985", "old GRU count"),
    ("four forecast families", "old family count"),
    ("a known asymmetric loss", "withdrawn asymmetry claim"), ("10.3 per cent", "old index gain"),
    ("12 per cent of the error itself", "unnamed denominator"), ("Two of the five baselines are new and", "unnamed new baselines"),
    ("36.5 MW for ridge", "recomputed Table 5b value"), ("52.8 MW better", "recomputed Table 5b value"),
    ("single-seed", "old MLP configuration"), ("466.0 MW on load and", "old MLP comparison"),
    ("1,640.8", "old MLP wind"), ("2,221.9", "old MLP wind, short"), ("924.8", "old MLP wind with weather"),
    ("1,124.0", "old MLP PV"), ("1,258.5", "old MLP PV, short"), ("683.8", "old MLP PV with weather"),
    ("590.5", "old MLP load, short"), ("785.5", "old MLP load with weather"),
    ("555.2 MW on load, and a standardised-target", "old configuration note"),
    # section references that no longer resolve
    ("mean forecast of Section 5.7", "dangling reference"),
    ("Section 5.7", "possible dangling reference"),
]

bad = 0
print("%-42s %-28s %s" % ("literal", "what it was", "count"))
print("-" * 88)
for lit, why in SUPERSEDED:
    n = flat.count(lit)
    if n:
        bad += n
    print("%-42s %-28s %d" % (lit[:42], why[:28], n))
print("-" * 88)
print("total superseded hits:", bad)
