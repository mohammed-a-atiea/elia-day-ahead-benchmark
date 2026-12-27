# Corrections

What changed between versions of this manuscript, and why. Each statement below was checked
against the build it describes, and each superseded string was searched for in the source of that
version, so that an entry here means the change is in the document rather than intended.

## V4 to V7

These rounds corrected the first draft against the comments it drew before submission. The
corrections that survived into V8 are:

- The weather input was described as a previous-runs archive; it is a forecast product, and later
  a named single run of the ECMWF IFS model, read at lead times of 12 to 35 hours.
- The record was described as six years of open data; the phrase had been dropped from the
  abstract in V5 and was restored.
- The identifiability check on the wind inverse was added, with its count, its convention for the
  one zero-output hour and its sensitivity to that treatment.
- The two capacity figures were kept distinct: 5,838.1 MW installed at the hour of peak output and
  5,990.7 MW the record maximum used as the Table 8 denominator.
- The intra-hour price dispersion figure was corrected to 11.73 euro per MWh, and the claim that
  the photovoltaic transformation helped two learners of three was replaced by the measurement
  across three learners and six cells.
- The false claim in the abstract about the photovoltaic transformation was removed.
- The multi-task training budget was corrected from 40 epochs to 200.
- The licence and the data and code availability statement were added, with the repository link
  and the statement that no DOI had been minted yet.

## V8

V8 is a rebuild rather than a revision. The evaluation origin moved to a single gate closure at
12:00 on the day before delivery, every model was re-run from the feature layer, and every table
was regenerated from the new results by a named script.

**Settlement.** Elia settles a deviation at one imbalance price, and V8 measures that rule. The
earlier specification, which charged the marginal incremental price when a schedule was short and
credited the marginal decremental price when it was long, was withdrawn together with the results
computed under it, including the quantile analysis that depended on it. The settlement identity in
Section 5.6 is exact under one price, the objective is affine in the schedule, and the three
worked examples in Section 4.8 were recomputed at the new origin.

**Accuracy and cost.** The ranking divergence, the regime split and the quarter-hourly sensitivity
were recomputed at the new origin. The pre-declared set of six schedules was fixed before the
settlement runs; gradient boosting was added afterwards as a costed row outside the ranking, and
Table 9 says so in its note.

**Preprocessing.** One rule applies to the neural networks: inputs and targets standardised on the
training block, and every perceptron arm the mean of three seeds while every shared-trunk arm is
the mean of ten. The boosted trees split on feature ranks and are invariant to input scaling, so
only their target is standardised. An earlier state of the tree had the baseline tables fitted on
megawatt targets and single seeds while the physics tables standardised the target, which made two
tables disagree about the same learner. The megawatt-target variant was measured before it was
dropped, and it was more favourable to the paper on load and on photovoltaic production; Section
4.5 reports both numbers and the reason for the rule.

**Tables 4 and 7.** Both had been carried over from the previous origin, and both were regenerated.
Table 4 gained the two baselines the paper discusses, the 168-hour seasonal naive and
gradient-boosted trees. Table 7 gained three rows for gradient boosting in its third column, the arm
that is costed in Table 9. The two weather controls, a lagged observation and observed weather at
the target hour, are reported in the prose of Section 5.4 and drawn in Figure 4; they are not rows
of Table 7.

## Two build defects worth recording

Both of these reached a compiled PDF and were found by reading the printed page against the
results, not by any check inside the build.

**Figures wired to stale filenames.** Figures 7 and 8 were regenerated at the gate-closure origin
and written as `fig7_rank_divergence.png` and `fig8_cost_decomposition.png`, while the document
still included `fig4_rank_divergence.png` and `fig6_cost_decomposition.png`. The build therefore
printed the pre-gate settlement run beside a Table 9 computed at the gate: five bars against six
schedules, a bound annotated 7,151.3 against 7,152.6, and persistence at cost rank 5 where the
table put it at rank 1. The fix was to include the regenerated files. A regenerated artefact whose
filename changes is not wired until the document that includes it is checked, and no build log
shows that.

**The weather block is thirteen columns.** Sections 4.2 and 4.9 stated that boundary layer height
was empty at every archived hour and was therefore dropped, which made the weather block twelve
features and the input matrix twenty-nine columns, the width the GRU parameter count of 5,985 was
derived from. That was true of the retired Open-Meteo request and false of the archive that ships
with V8, which carries the field at all 52,992 hours, from 10 to 3,275 m. The matrix is 30 columns:
6 calendar terms, 11 lag terms and 13 weather features, and the GRU has 6,081 parameters on 30
inputs. The paper states the width that the feature builder prints rather than the width that an
earlier version assumed.

## Checks

Every table comes from a result file produced by a named script, and the mapping from table to
script is compiled from the first line of each table file and checked against the tree by
`table_map.py`, which prints the mapping that the Data and code availability section carries. The
script holds its list of tables, so a renumbered table would need adding to it. Superseded strings are swept against
the extracted text of the built PDF by a script that prints a count for each, so a clean sweep is a
count rather than an assurance. The result tables are shipped with the scripts that generate them,
so that a printed value can be recomputed from the archive rather than taken on trust.

## Open at this version

The title is not settled. The manuscript carries a placeholder at line 37 of `main.tex`, with three
candidate titles recorded as comments above it, and the choice is with the author. Everything else
in this document was checked against the build described above.
